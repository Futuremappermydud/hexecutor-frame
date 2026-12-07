#!/usr/bin/env python3
"""Fetch and convert rigged WebXR/OpenXR .glb hand meshes to FRHMESH1 runtime binaries.

Default preset (--fetch) downloads the MIT-licensed WebXR `generic-hand` meshes
from https://github.com/immersive-web/webxr-input-profiles (left.glb / right.glb,
~1,159 welded watertight vertices and 2,314 triangles per hand, 25 standard WebXR
joints) with no account registration required.

Usage:
    # One-command fetch + convert (MIT WebXR generic-hand):
    python3 samples/hand-tracking/tools/export_glb_hand.py \
        --fetch --output-dir depth-runtime/models/hand-mesh

    # Or convert local .glb files:
    python3 samples/hand-tracking/tools/export_glb_hand.py \
        --left left.glb --right right.glb --output-dir /path/to/hand-mesh
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import urllib.request

import numpy as np

SOURCES = {
    'webxr': {
        'left': 'https://cdn.jsdelivr.net/npm/@webxr-input-profiles/assets@latest/dist/profiles/generic-hand/left.glb',
        'right': 'https://cdn.jsdelivr.net/npm/@webxr-input-profiles/assets@latest/dist/profiles/generic-hand/right.glb',
        'license': 'MIT License',
        'upstream': 'https://github.com/immersive-web/webxr-input-profiles (packages/assets/profiles/generic-hand)',
    },
    'babylon': {
        'left': 'https://assets.babylonjs.com/core/HandMeshes/l_hand_rhs.glb',
        'right': 'https://assets.babylonjs.com/core/HandMeshes/r_hand_rhs.glb',
        'license': 'CC BY 4.0',
        'upstream': 'https://github.com/BabylonJS/Assets (HandMeshes/l_hand_rhs.glb, r_hand_rhs.glb)',
    },
}

# Canonical 21 rest joints (MediaPipe/NIR order) -> accepted glTF joint name aliases.
JOINT21_ALIASES: tuple[tuple[str, ...], ...] = (
    ('wrist', 'l_wrist', 'r_wrist'),
    # Thumb: CMC, MCP, IP, TIP
    ('thumb-metacarpal', 'thumb_metacarpal', 'l_thumb1', 'r_thumb1'),
    ('thumb-phalanx-proximal', 'thumb_phalanx_proximal', 'l_thumb2', 'r_thumb2'),
    ('thumb-phalanx-distal', 'thumb_phalanx_distal', 'l_thumb3', 'r_thumb3'),
    ('thumb-tip', 'thumb_tip', 'l_thumb_tip', 'r_thumb_tip', 'l_thumb_null', 'r_thumb_null'),
    # Index: MCP, PIP, DIP, TIP
    ('index-finger-phalanx-proximal', 'index_finger_phalanx_proximal', 'l_index1', 'r_index1'),
    ('index-finger-phalanx-intermediate', 'index_finger_phalanx_intermediate', 'l_index2', 'r_index2'),
    ('index-finger-phalanx-distal', 'index_finger_phalanx_distal', 'l_index3', 'r_index3'),
    ('index-finger-tip', 'index_finger_tip', 'l_index_tip', 'r_index_tip', 'l_index_null', 'r_index_null'),
    # Middle: MCP, PIP, DIP, TIP
    ('middle-finger-phalanx-proximal', 'middle_finger_phalanx_proximal', 'l_middle1', 'r_middle1'),
    ('middle-finger-phalanx-intermediate', 'middle_finger_phalanx_intermediate', 'l_middle2', 'r_middle2'),
    ('middle-finger-phalanx-distal', 'middle_finger_phalanx_distal', 'l_middle3', 'r_middle3'),
    ('middle-finger-tip', 'middle_finger_tip', 'l_middle_tip', 'r_middle_tip', 'l_middle_null', 'r_middle_null'),
    # Ring: MCP, PIP, DIP, TIP
    ('ring-finger-phalanx-proximal', 'ring_finger_phalanx_proximal', 'l_ring1', 'r_ring1'),
    ('ring-finger-phalanx-intermediate', 'ring_finger_phalanx_intermediate', 'l_ring2', 'r_ring2'),
    ('ring-finger-phalanx-distal', 'ring_finger_phalanx_distal', 'l_ring3', 'r_ring3'),
    ('ring-finger-tip', 'ring_finger_tip', 'l_ring_tip', 'r_ring_tip', 'l_ring_null', 'r_ring_null'),
    # Pinky: MCP, PIP, DIP, TIP
    ('pinky-finger-phalanx-proximal', 'pinky_finger_phalanx_proximal', 'little-finger-phalanx-proximal', 'little_finger_phalanx_proximal', 'l_pinky1', 'r_pinky1'),
    ('pinky-finger-phalanx-intermediate', 'pinky_finger_phalanx_intermediate', 'little-finger-phalanx-intermediate', 'little_finger_phalanx_intermediate', 'l_pinky2', 'r_pinky2'),
    ('pinky-finger-phalanx-distal', 'pinky_finger_phalanx_distal', 'little-finger-phalanx-distal', 'little_finger_phalanx_distal', 'l_pinky3', 'r_pinky3'),
    ('pinky-finger-tip', 'pinky_finger_tip', 'little-finger-tip', 'little_finger_tip', 'l_pinky_tip', 'r_pinky_tip', 'l_pinky_null', 'r_pinky_null'),
)

# Map glTF joint name -> our 16 skinning bones:
# 0=Palm, 1-3=Thumb, 4-6=Index, 7-9=Middle, 10-12=Ring, 13-15=Pinky.
JOINT_NAME_TO_BONE: dict[str, int] = {
    'wrist': 0, 'palm': 0, 'l_wrist': 0, 'r_wrist': 0,
    'index-finger-metacarpal': 0, 'middle-finger-metacarpal': 0,
    'ring-finger-metacarpal': 0, 'pinky-finger-metacarpal': 0, 'little-finger-metacarpal': 0,
    'index_finger_metacarpal': 0, 'middle_finger_metacarpal': 0,
    'ring_finger_metacarpal': 0, 'pinky_finger_metacarpal': 0, 'little_finger_metacarpal': 0,
    'l_index0': 0, 'r_index0': 0, 'l_middle0': 0, 'r_middle0': 0,
    'l_ring0': 0, 'r_ring0': 0, 'l_pinky0': 0, 'r_pinky0': 0,
    'thumb-metacarpal': 1, 'thumb_metacarpal': 1, 'l_thumb1': 1, 'r_thumb1': 1, 'l_thumb0': 1, 'r_thumb0': 1,
    'thumb-phalanx-proximal': 2, 'thumb_phalanx_proximal': 2, 'l_thumb2': 2, 'r_thumb2': 2,
    'thumb-phalanx-distal': 3, 'thumb_phalanx_distal': 3, 'l_thumb3': 3, 'r_thumb3': 3,
    'thumb-tip': 3, 'thumb_tip': 3, 'l_thumb_tip': 3, 'r_thumb_tip': 3,
    'index-finger-phalanx-proximal': 4, 'index_finger_phalanx_proximal': 4, 'l_index1': 4, 'r_index1': 4,
    'index-finger-phalanx-intermediate': 5, 'index_finger_phalanx_intermediate': 5, 'l_index2': 5, 'r_index2': 5,
    'index-finger-phalanx-distal': 6, 'index_finger_phalanx_distal': 6, 'l_index3': 6, 'r_index3': 6,
    'index-finger-tip': 6, 'index_finger_tip': 6, 'l_index_tip': 6, 'r_index_tip': 6,
    'middle-finger-phalanx-proximal': 7, 'middle_finger_phalanx_proximal': 7, 'l_middle1': 7, 'r_middle1': 7,
    'middle-finger-phalanx-intermediate': 8, 'middle_finger_phalanx_intermediate': 8, 'l_middle2': 8, 'r_middle2': 8,
    'middle-finger-phalanx-distal': 9, 'middle_finger_phalanx_distal': 9, 'l_middle3': 9, 'r_middle3': 9,
    'middle-finger-tip': 9, 'middle_finger_tip': 9, 'l_middle_tip': 9, 'r_middle_tip': 9,
    'ring-finger-phalanx-proximal': 10, 'ring_finger_phalanx_proximal': 10, 'l_ring1': 10, 'r_ring1': 10,
    'ring-finger-phalanx-intermediate': 11, 'ring_finger_phalanx_intermediate': 11, 'l_ring2': 11, 'r_ring2': 11,
    'ring-finger-phalanx-distal': 12, 'ring_finger_phalanx_distal': 12, 'l_ring3': 12, 'r_ring3': 12,
    'ring-finger-tip': 12, 'ring_finger_tip': 12, 'l_ring_tip': 12, 'r_ring_tip': 12,
    'pinky-finger-phalanx-proximal': 13, 'pinky_finger_phalanx_proximal': 13, 'little-finger-phalanx-proximal': 13, 'little_finger_phalanx_proximal': 13, 'l_pinky1': 13, 'r_pinky1': 13,
    'pinky-finger-phalanx-intermediate': 14, 'pinky_finger_phalanx_intermediate': 14, 'little-finger-phalanx-intermediate': 14, 'little_finger_phalanx_intermediate': 14, 'l_pinky2': 14, 'r_pinky2': 14,
    'pinky-finger-phalanx-distal': 15, 'pinky_finger_phalanx_distal': 15, 'little-finger-phalanx-distal': 15, 'little_finger_phalanx_distal': 15, 'l_pinky3': 15, 'r_pinky3': 15,
    'pinky-finger-tip': 15, 'pinky_finger_tip': 15, 'little-finger-tip': 15, 'little_finger_tip': 15, 'l_pinky_tip': 15, 'r_pinky_tip': 15,
}


def _norm_name(name: str) -> str:
    n = name.strip().lower()
    if n.endswith(('_l', '_r')) and len(n) > 2:
        n = n[:-2]
    # Normalize BabylonJS-style names (e.g. index_proxphalanx -> index_finger_phalanx_proximal).
    n = n.replace('proxphalanx', 'finger_phalanx_proximal')
    n = n.replace('intphalanx', 'finger_phalanx_intermediate')
    n = n.replace('distphalanx', 'finger_phalanx_distal')
    if n.startswith('thumb_finger_'):
        n = 'thumb_' + n[len('thumb_finger_'):]
    for finger in ('index', 'middle', 'ring', 'pinky', 'little'):
        if n == f'{finger}_tip':
            n = f'{finger}_finger_tip'
        elif n == f'{finger}_metacarpal':
            n = f'{finger}_finger_metacarpal'
    for prefix in ('xr_hand_', 'hand_', 'b_l_', 'b_r_'):
        if n.startswith(prefix) and n not in JOINT_NAME_TO_BONE:
            stripped = n[len(prefix):]
            if stripped in JOINT_NAME_TO_BONE:
                return stripped
    return n


def download_file(url: str, dest: Path) -> None:
    if shutil.which('curl'):
        subprocess.check_call(['curl', '-fsSL', url, '-o', str(dest)])
        return
    with urllib.request.urlopen(url, timeout=30) as resp:
        dest.write_bytes(resp.read())


def parse_glb(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    if len(data) < 20:
        raise ValueError(f'File too small to be a GLB: {path}')
    magic, version, _ = struct.unpack_from('<4sII', data, 0)
    if magic != b'glTF' or version != 2:
        raise ValueError(f'Expected glTF 2.0 GLB in {path}')
    json_len, json_type = struct.unpack_from('<I4s', data, 12)
    if json_type != b'JSON':
        raise ValueError(f'Missing JSON chunk in {path}')
    gltf = json.loads(data[20:20 + json_len].decode('utf-8'))
    off = 20 + json_len
    bin_len, bin_type = struct.unpack_from('<I4s', data, off)
    if bin_type != b'BIN\x00':
        raise ValueError(f'Missing BIN chunk in {path}')
    blob = data[off + 8:off + 8 + bin_len]
    return gltf, blob


def read_accessor(gltf: dict, blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf['accessors'][acc_idx]
    bv = gltf['bufferViews'][acc['bufferView']]
    comp_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    type_cnt = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[acc['type']]
    dtype = comp_map[acc['componentType']]
    start = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = bv.get('byteStride', 0)
    elem_bytes = np.dtype(dtype).itemsize * type_cnt
    count = acc['count']
    if stride and stride != elem_bytes:
        out = np.empty((count, type_cnt), dtype=dtype)
        for i in range(count):
            out[i] = np.frombuffer(blob, dtype=dtype, count=type_cnt, offset=start + i * stride)
    else:
        out = np.frombuffer(blob, dtype=dtype, count=count * type_cnt, offset=start).reshape(count, type_cnt)
    arr = out.copy()
    if acc.get('normalized', False):
        if dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        elif dtype == np.uint16:
            arr = arr.astype(np.float32) / 65535.0
    return arr


def _node_local_matrix(node: dict) -> np.ndarray:
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    if 'scale' in node:
        sx, sy, sz = node['scale']
        m = m @ np.diag([sx, sy, sz, 1.0])
    if 'rotation' in node:
        x, y, z, w = node['rotation']
        r = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        m = r @ m
    if 'translation' in node:
        t = np.eye(4, dtype=np.float64)
        t[:3, 3] = node['translation']
        m = t @ m
    return m


def compute_node_world_matrices(gltf: dict) -> list[np.ndarray]:
    nodes = gltf.get('nodes', [])
    parents: dict[int, int] = {}
    for pi, nd in enumerate(nodes):
        for ch in nd.get('children', []):
            parents[ch] = pi
    cache: dict[int, np.ndarray] = {}

    def world(idx: int) -> np.ndarray:
        if idx not in cache:
            local = _node_local_matrix(nodes[idx])
            cache[idx] = (world(parents[idx]) @ local) if idx in parents else local
        return cache[idx]

    return [world(i) for i in range(len(nodes))]


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return float(np.sum(np.einsum('ij,ij->i', v0, np.cross(v1, v2))) / 6.0)


def weld_vertices(
    verts: np.ndarray,
    faces: np.ndarray,
    weights16: np.ndarray,
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weld identical UV-seam vertices so normals and inverted-hull outlines are seamless."""
    keys = np.round(verts / tol).astype(np.int64)
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    # Preserve deterministic vertex ordering by first appearance.
    order = np.argsort(first_idx)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    welded_idx = remap[inv]

    nw = len(order)
    w_verts = np.zeros((nw, 3), dtype=np.float64)
    w_weights = np.zeros((nw, 16), dtype=np.float64)
    counts = np.zeros(nw, dtype=np.float64)
    for old_i, new_i in enumerate(welded_idx):
        w_verts[new_i] += verts[old_i]
        w_weights[new_i] += weights16[old_i]
        counts[new_i] += 1.0
    w_verts /= counts[:, None]
    w_weights /= counts[:, None]

    new_faces = welded_idx[faces].astype(np.uint32)
    valid = (new_faces[:, 0] != new_faces[:, 1]) & (new_faces[:, 1] != new_faces[:, 2]) & (new_faces[:, 2] != new_faces[:, 0])
    return w_verts.astype(np.float32), new_faces[valid], w_weights.astype(np.float32)


def close_boundary_loops(
    verts: np.ndarray,
    faces: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    half_edges: set[tuple[int, int]] = set()
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        half_edges.add((ia, ib))
        half_edges.add((ib, ic))
        half_edges.add((ic, ia))

    boundary = [(a, b) for (a, b) in half_edges if (b, a) not in half_edges]
    if not boundary:
        return verts, faces, weights

    next_v: dict[int, int] = {b: a for (a, b) in boundary}
    visited: set[int] = set()
    new_verts = [verts]
    new_weights = [weights]
    cap_faces: list[tuple[int, int, int]] = []
    next_idx = verts.shape[0]

    for start in list(next_v):
        if start in visited:
            continue
        loop: list[int] = []
        cur = start
        while cur not in visited and cur in next_v:
            visited.add(cur)
            loop.append(cur)
            cur = next_v[cur]
        if len(loop) < 3 or cur != start:
            continue
        idx_arr = np.array(loop, dtype=np.int64)
        center = np.mean(verts[idx_arr], axis=0, keepdims=True).astype(verts.dtype)
        w_center = np.mean(weights[idx_arr], axis=0, keepdims=True).astype(weights.dtype)
        w_sum = float(np.sum(w_center))
        if w_sum > 1e-7:
            w_center /= w_sum
        new_verts.append(center)
        new_weights.append(w_center)
        for k in range(len(loop)):
            cap_faces.append((loop[k], loop[(k + 1) % len(loop)], next_idx))
        next_idx += 1

    if not cap_faces:
        return verts, faces, weights
    return np.vstack(new_verts), np.vstack([faces, np.array(cap_faces, dtype=np.uint32)]), np.vstack(new_weights)


def loop_subdivide(
    verts: np.ndarray,
    faces: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nv = verts.shape[0]
    edge_opposites: dict[tuple[int, int], list[int]] = defaultdict(list)
    neighbors: list[set[int]] = [set() for _ in range(nv)]
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        for u, v, opp in ((ia, ib, ic), (ib, ic, ia), (ic, ia, ib)):
            key = (u, v) if u < v else (v, u)
            edge_opposites[key].append(opp)
            neighbors[u].add(v)
            neighbors[v].add(u)

    even_v = np.zeros_like(verts)
    even_w = np.zeros_like(weights)
    for i in range(nv):
        nbrs = list(neighbors[i])
        n = len(nbrs)
        if n < 3:
            even_v[i] = verts[i]
            even_w[i] = weights[i]
            continue
        beta = (3.0 / 16.0) if n == 3 else (3.0 / (8.0 * n))
        self_w = 1.0 - n * beta
        even_v[i] = self_w * verts[i] + beta * np.sum(verts[nbrs], axis=0)
        even_w[i] = self_w * weights[i] + beta * np.sum(weights[nbrs], axis=0)

    edge_to_idx: dict[tuple[int, int], int] = {}
    odd_v = np.zeros((len(edge_opposites), 3), dtype=verts.dtype)
    odd_w = np.zeros((len(edge_opposites), weights.shape[1]), dtype=weights.dtype)
    for idx, ((u, v), opps) in enumerate(edge_opposites.items()):
        edge_to_idx[(u, v)] = nv + idx
        if len(opps) == 2:
            o0, o1 = opps
            odd_v[idx] = 0.375 * (verts[u] + verts[v]) + 0.125 * (verts[o0] + verts[o1])
            odd_w[idx] = 0.375 * (weights[u] + weights[v]) + 0.125 * (weights[o0] + weights[o1])
        else:
            odd_v[idx] = 0.5 * (verts[u] + verts[v])
            odd_w[idx] = 0.5 * (weights[u] + weights[v])

    new_faces = np.empty((faces.shape[0] * 4, 3), dtype=np.uint32)
    for fi, (a, b, c) in enumerate(faces):
        ia, ib, ic = int(a), int(b), int(c)
        ab = edge_to_idx[(ia, ib) if ia < ib else (ib, ia)]
        bc = edge_to_idx[(ib, ic) if ib < ic else (ic, ib)]
        ca = edge_to_idx[(ic, ia) if ic < ia else (ia, ic)]
        base = fi * 4
        new_faces[base + 0] = (ia, ab, ca)
        new_faces[base + 1] = (ab, ib, bc)
        new_faces[base + 2] = (ca, bc, ic)
        new_faces[base + 3] = (ab, bc, ca)

    return np.vstack([even_v, odd_v]), new_faces, np.vstack([even_w, odd_w])


def convert_glb_to_hmesh(glb_path: Path, out_path: Path, is_right: bool, subdiv: int) -> None:
    gltf, blob = parse_glb(glb_path)
    if not gltf.get('meshes') or not gltf.get('skins'):
        raise ValueError(f'Expected skinned mesh in {glb_path}')

    world_mats = compute_node_world_matrices(gltf)
    # Locate the skinned mesh node (falls back to mesh 0 / skin 0).
    mesh_idx, skin_idx, mesh_node_idx = 0, 0, -1
    for ni, nd in enumerate(gltf.get('nodes', [])):
        if 'mesh' in nd and 'skin' in nd:
            mesh_idx, skin_idx, mesh_node_idx = nd['mesh'], nd['skin'], ni
            break

    prim = gltf['meshes'][mesh_idx]['primitives'][0]
    attrs = prim['attributes']
    pos = read_accessor(gltf, blob, attrs['POSITION']).astype(np.float64)
    if 'indices' in prim:
        faces = read_accessor(gltf, blob, prim['indices']).reshape(-1, 3).astype(np.uint32)
    else:
        faces = np.arange(len(pos), dtype=np.uint32).reshape(-1, 3)
    j_indices = read_accessor(gltf, blob, attrs['JOINTS_0']).astype(np.int64)
    j_weights = read_accessor(gltf, blob, attrs['WEIGHTS_0']).astype(np.float64)

    skin = gltf['skins'][skin_idx]
    skin_nodes = skin['joints']
    joint_names = [_norm_name(gltf['nodes'][ni].get('name', '')) for ni in skin_nodes]

    # Bind-pose joint positions in mesh bind space from inverseBindMatrices (or node world transforms).
    if 'inverseBindMatrices' in skin:
        ibm = read_accessor(gltf, blob, skin['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1).astype(np.float64)
        joint_pos = np.array([np.linalg.inv(m)[:3, 3] for m in ibm], dtype=np.float64)
    else:
        mesh_inv = np.linalg.inv(world_mats[mesh_node_idx]) if mesh_node_idx >= 0 else np.eye(4)
        joint_pos = np.array([(mesh_inv @ world_mats[ni])[:3, 3] for ni in skin_nodes], dtype=np.float64)

    # Also build node-name lookup across ALL nodes (some rigs place fingertip nodes outside skin.joints).
    all_node_pos: dict[str, np.ndarray] = {}
    mesh_inv = np.linalg.inv(world_mats[mesh_node_idx]) if mesh_node_idx >= 0 else np.eye(4)
    for ni, nd in enumerate(gltf.get('nodes', [])):
        nm = _norm_name(nd.get('name', ''))
        if nm:
            all_node_pos[nm] = (mesh_inv @ world_mats[ni])[:3, 3]
    for nm, jp in zip(joint_names, joint_pos):
        all_node_pos[nm] = jp

    # Resolve the 21 MediaPipe/NIR rest joints.
    joints21 = np.zeros((21, 3), dtype=np.float32)
    missing: list[int] = []
    for j21, aliases in enumerate(JOINT21_ALIASES):
        found = None
        for alias in aliases:
            if alias in all_node_pos:
                found = all_node_pos[alias]
                break
        if found is None:
            missing.append(j21)
        else:
            joints21[j21] = found.astype(np.float32)

    # Allow missing fingertip joints to extrapolate cleanly along distal phalanx (0.75x intermediate->distal).
    for j21 in missing:
        if j21 in (4, 8, 12, 16, 20):
            joints21[j21] = joints21[j21 - 1] + 0.75 * (joints21[j21 - 1] - joints21[j21 - 2])
        else:
            raise ValueError(f'Missing required joint {j21} ({JOINT21_ALIASES[j21][0]}) in {glb_path}; found {joint_names}')

    # Map skin joint indices to our 16 skinning bones.
    skin_to_bone = np.zeros(len(joint_names), dtype=np.int64)
    for si, nm in enumerate(joint_names):
        if nm in JOINT_NAME_TO_BONE:
            skin_to_bone[si] = JOINT_NAME_TO_BONE[nm]
        else:
            # Fallback heuristic by finger substring.
            b = 0
            for f_idx, tok in enumerate(('thumb', 'index', 'middle', 'ring', 'pinky')):
                if tok in nm:
                    if 'distal' in nm or 'tip' in nm or nm.endswith('3'):
                        b = 1 + 3 * f_idx + 2
                    elif 'inter' in nm or nm.endswith('2'):
                        b = 1 + 3 * f_idx + 1
                    elif 'prox' in nm or nm.endswith('1') or (f_idx == 0 and 'meta' in nm):
                        b = 1 + 3 * f_idx
            skin_to_bone[si] = b

    weights16 = np.zeros((len(pos), 16), dtype=np.float64)
    for k in range(j_indices.shape[1]):
        bones = skin_to_bone[np.clip(j_indices[:, k], 0, len(skin_to_bone) - 1)]
        w = np.maximum(j_weights[:, k], 0.0)
        np.add.at(weights16, (np.arange(len(pos)), bones), w)
    row_sums = weights16.sum(axis=1, keepdims=True)
    zero_rows = row_sums[:, 0] <= 1e-7
    weights16[~zero_rows] /= row_sums[~zero_rows]
    weights16[zero_rows, 0] = 1.0

    verts_f, faces_u, weights_f = weld_vertices(pos, faces, weights16)
    verts_f, faces_u, weights_f = close_boundary_loops(verts_f, faces_u, weights_f)
    if signed_volume(verts_f.astype(np.float64), faces_u) < 0.0:
        faces_u = faces_u[:, [0, 2, 1]].copy()
    for _ in range(max(0, subdiv)):
        verts_f, faces_u, weights_f = loop_subdivide(verts_f, faces_u, weights_f)

    # Compress to top-4 bone influences per vertex.
    nv = verts_f.shape[0]
    bone_indices = np.zeros((nv, 4), dtype=np.uint8)
    bone_weights = np.zeros((nv, 4), dtype=np.float32)
    for i in range(nv):
        w = np.maximum(weights_f[i], 0.0)
        order = np.argsort(-w)[:4]
        top_w = w[order]
        total = float(np.sum(top_w))
        if total > 1e-7:
            top_w /= total
        else:
            order = np.array([0, 0, 0, 0], dtype=np.int64)
            top_w = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        bone_indices[i] = order.astype(np.uint8)
        bone_weights[i] = top_w.astype(np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack('<8s5I', b'FRHMESH1', 1, 1 if is_right else 0, nv, faces_u.shape[0], 0)
    with out_path.open('wb') as out:
        out.write(header)
        out.write(np.ascontiguousarray(joints21, dtype='<f4').tobytes())
        out.write(np.ascontiguousarray(verts_f, dtype='<f4').tobytes())
        out.write(np.ascontiguousarray(faces_u, dtype='<u4').tobytes())
        out.write(np.ascontiguousarray(bone_indices, dtype='u1').tobytes())
        out.write(np.ascontiguousarray(bone_weights, dtype='<f4').tobytes())
    print(f'Wrote {out_path} ({nv} verts, {faces_u.shape[0]} tris, subdiv={subdiv})')


def main() -> None:
    parser = argparse.ArgumentParser(description='Fetch/convert WebXR/OpenXR .glb hand meshes to FRHMESH1.')
    parser.add_argument('--fetch', action='store_true', help='Download open-licensed left/right .glb hand meshes')
    parser.add_argument('--source', choices=tuple(SOURCES), default='webxr',
                        help='Preset source for --fetch (default: webxr MIT generic-hand)')
    parser.add_argument('--left', type=Path, help='Local left hand .glb path')
    parser.add_argument('--right', type=Path, help='Local right hand .glb path')
    parser.add_argument('--output-dir', type=Path, required=True, help='Destination directory for hand_{left,right}.hmesh')
    parser.add_argument('--subdiv', type=int, default=0, choices=(0, 1),
                        help='Optional Loop subdivision rounds (0=native ~1.2kv/2.3kt, 1=smooth ~4.6kv/9.2kt)')
    args = parser.parse_args()

    if args.fetch:
        info = SOURCES[args.source]
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            left_glb = td_path / 'left.glb'
            right_glb = td_path / 'right.glb'
            print(f"Downloading {args.source} hand meshes ({info['license']}) from {info['upstream']}...")
            download_file(info['left'], left_glb)
            download_file(info['right'], right_glb)
            convert_glb_to_hmesh(left_glb, args.output_dir / 'hand_left.hmesh', is_right=False, subdiv=args.subdiv)
            convert_glb_to_hmesh(right_glb, args.output_dir / 'hand_right.hmesh', is_right=True, subdiv=args.subdiv)
        notice = args.output_dir / 'NOTICE.txt'
        notice.write_text(
            f"Hand meshes converted from {info['upstream']}\n"
            f"Left URL:  {info['left']}\n"
            f"Right URL: {info['right']}\n"
            f"License:   {info['license']}\n",
            encoding='utf-8',
        )
        return

    if not args.left and not args.right:
        parser.error('Specify --fetch or at least one of --left / --right')
    if args.left:
        convert_glb_to_hmesh(args.left, args.output_dir / 'hand_left.hmesh', is_right=False, subdiv=args.subdiv)
    if args.right:
        convert_glb_to_hmesh(args.right, args.output_dir / 'hand_right.hmesh', is_right=True, subdiv=args.subdiv)


if __name__ == '__main__':
    main()
