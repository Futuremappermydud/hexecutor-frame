#!/usr/bin/env python3
"""Convert official MPI-IS MANO .pkl models to runtime FRHMESH1 binary meshes.

Official MANO models (MANO_LEFT.pkl / MANO_RIGHT.pkl) are licensed by MPI-IS for
non-commercial research use (https://mano.is.tue.mpg.de/) and cannot be
redistributed in Git; keep exported .hmesh files local alongside your model
directory (auto-discovered by frame_nir_hand_viewer or passed via --mano-dir).

Usage:
    python3 samples/hand-tracking/tools/export_mano_mesh.py \
        --left /path/to/MANO_LEFT.pkl \
        --right /path/to/MANO_RIGHT.pkl \
        --output-dir /path/to/local/mano-meshes [--subdiv 1]
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import pickle
import struct
from typing import Any

import numpy as np

# Canonical MANO fingertip vertex indices (Thumb, Index, Middle, Ring, Pinky).
MANO_TIP_VERTICES = (744, 320, 443, 554, 671)

# Map our 16 bone indices (0=Palm, 1-3=Thumb, 4-6=Index, 7-9=Middle, 10-12=Ring, 13-15=Pinky)
# to MANO's 16 joint indices (0=Wrist, 1-3=Index, 4-6=Middle, 7-9=Pinky, 10-12=Ring, 13-15=Thumb).
OUR_BONE_TO_MANO_JOINT = (0, 13, 14, 15, 1, 2, 3, 4, 5, 6, 10, 11, 12, 7, 8, 9)


class _ChumpyStub:
    """Minimal stand-in so official MANO .pkl files load without legacy chumpy."""

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _SparseStub:
    """Minimal stand-in for scipy.sparse csc_matrix if scipy is absent."""

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _ManoUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith('chumpy'):
            return _ChumpyStub
        if module.startswith('scipy.sparse'):
            try:
                return super().find_class(module, name)
            except Exception:
                return _SparseStub
        return super().find_class(module, name)


def _to_ndarray(obj: Any) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return obj
    if hasattr(obj, 'toarray'):
        return np.asarray(obj.toarray())
    if isinstance(obj, _ChumpyStub):
        for attr in ('x', 'r', '_x'):
            if hasattr(obj, attr):
                return _to_ndarray(getattr(obj, attr))
        raise ValueError(f'Unsupported chumpy object attributes: {list(obj.__dict__)}')
    if isinstance(obj, _SparseStub):
        data = np.asarray(obj.__dict__['data'], dtype=np.float64)
        indices = np.asarray(obj.__dict__['indices'], dtype=np.int64)
        indptr = np.asarray(obj.__dict__['indptr'], dtype=np.int64)
        shape = tuple(obj.__dict__['_shape'])
        dense = np.zeros(shape, dtype=np.float64)
        if len(indptr) == shape[1] + 1:
            for col in range(shape[1]):
                start, end = indptr[col], indptr[col + 1]
                dense[indices[start:end], col] = data[start:end]
        elif len(indptr) == shape[0] + 1:
            for row in range(shape[0]):
                start, end = indptr[row], indptr[row + 1]
                dense[row, indices[start:end]] = data[start:end]
        else:
            raise ValueError(f'Unrecognized sparse indptr shape {indptr.shape} for {shape}')
        return dense
    return np.asarray(obj)


def load_mano_pkl(path: Path) -> dict[str, Any]:
    with path.open('rb') as handle:
        data = _ManoUnpickler(handle, encoding='latin1').load()
    if not isinstance(data, dict):
        raise ValueError(f'Expected dict in {path}, got {type(data).__name__}')
    return data


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return float(np.sum(np.einsum('ij,ij->i', v0, np.cross(v1, v2))) / 6.0)


def close_boundary_loops(
    verts: np.ndarray,
    faces: np.ndarray,
    weights: np.ndarray,
    posedirs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Cap open boundary loops (e.g. MANO's 16-edge wrist opening) for watertight rendering."""
    half_edges: set[tuple[int, int]] = set()
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        half_edges.add((ia, ib))
        half_edges.add((ib, ic))
        half_edges.add((ic, ia))

    # Boundary half-edges have no opposite twin (b, a). Cap triangles need the reverse (b, a).
    boundary = [(a, b) for (a, b) in half_edges if (b, a) not in half_edges]
    if not boundary:
        return verts, faces, weights, posedirs

    next_v: dict[int, int] = {}
    for a, b in boundary:
        next_v[b] = a  # Traverse reversed loop so cap triangles close with consistent winding.

    visited: set[int] = set()
    new_verts = [verts]
    new_weights = [weights]
    new_posedirs = [posedirs] if posedirs is not None else None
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
        if new_posedirs is not None and posedirs is not None:
            new_posedirs.append(np.zeros((1, 3, posedirs.shape[2]), dtype=posedirs.dtype))
        for k in range(len(loop)):
            cap_faces.append((loop[k], loop[(k + 1) % len(loop)], next_idx))
        next_idx += 1

    if not cap_faces:
        return verts, faces, weights, posedirs

    verts_out = np.vstack(new_verts)
    weights_out = np.vstack(new_weights)
    faces_out = np.vstack([faces, np.array(cap_faces, dtype=np.uint32)])
    posedirs_out = np.concatenate(new_posedirs, axis=0) if new_posedirs is not None else None
    return verts_out, faces_out, weights_out, posedirs_out


def loop_subdivide(
    verts: np.ndarray,
    faces: np.ndarray,
    weights: np.ndarray,
    posedirs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """One level of Loop triangle subdivision (smooths vertices, weights, and optional posedirs)."""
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

    # 1. Even (original) vertices.
    even_v = np.zeros_like(verts)
    even_w = np.zeros_like(weights)
    even_p = np.zeros_like(posedirs) if posedirs is not None else None
    for i in range(nv):
        nbrs = list(neighbors[i])
        n = len(nbrs)
        if n < 3:
            even_v[i] = verts[i]
            even_w[i] = weights[i]
            if even_p is not None and posedirs is not None:
                even_p[i] = posedirs[i]
            continue
        beta = (3.0 / 16.0) if n == 3 else (3.0 / (8.0 * n))
        self_w = 1.0 - n * beta
        even_v[i] = self_w * verts[i] + beta * np.sum(verts[nbrs], axis=0)
        even_w[i] = self_w * weights[i] + beta * np.sum(weights[nbrs], axis=0)
        if even_p is not None and posedirs is not None:
            even_p[i] = self_w * posedirs[i] + beta * np.sum(posedirs[nbrs], axis=0)

    # 2. Odd (edge) vertices.
    edge_to_idx: dict[tuple[int, int], int] = {}
    odd_v = np.zeros((len(edge_opposites), 3), dtype=verts.dtype)
    odd_w = np.zeros((len(edge_opposites), weights.shape[1]), dtype=weights.dtype)
    odd_p = np.zeros((len(edge_opposites), 3, posedirs.shape[2]), dtype=posedirs.dtype) if posedirs is not None else None

    for idx, ((u, v), opps) in enumerate(edge_opposites.items()):
        edge_to_idx[(u, v)] = nv + idx
        if len(opps) == 2:
            o0, o1 = opps
            odd_v[idx] = 0.375 * (verts[u] + verts[v]) + 0.125 * (verts[o0] + verts[o1])
            odd_w[idx] = 0.375 * (weights[u] + weights[v]) + 0.125 * (weights[o0] + weights[o1])
            if odd_p is not None and posedirs is not None:
                odd_p[idx] = 0.375 * (posedirs[u] + posedirs[v]) + 0.125 * (posedirs[o0] + posedirs[o1])
        else:
            odd_v[idx] = 0.5 * (verts[u] + verts[v])
            odd_w[idx] = 0.5 * (weights[u] + weights[v])
            if odd_p is not None and posedirs is not None:
                odd_p[idx] = 0.5 * (posedirs[u] + posedirs[v])

    # 3. Four child triangles per parent triangle, preserving CCW winding.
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

    verts_out = np.vstack([even_v, odd_v])
    weights_out = np.vstack([even_w, odd_w])
    posedirs_out = np.concatenate([even_p, odd_p], axis=0) if (even_p is not None and odd_p is not None) else None
    return verts_out, new_faces, weights_out, posedirs_out


def export_one(
    pkl_path: Path,
    out_path: Path,
    is_right: bool,
    include_posedirs: bool,
    cap_wrist: bool,
    subdiv: int,
) -> None:
    raw = load_mano_pkl(pkl_path)
    verts = _to_ndarray(raw['v_template']).astype(np.float32)
    faces = _to_ndarray(raw['f']).astype(np.uint32)
    weights_mano = _to_ndarray(raw['weights']).astype(np.float32)
    j_reg = _to_ndarray(raw['J_regressor']).astype(np.float64)

    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f'Unexpected v_template shape: {verts.shape}')
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f'Unexpected f shape: {faces.shape}')
    if weights_mano.shape != (verts.shape[0], 16):
        raise ValueError(f'Unexpected weights shape: {weights_mano.shape}')

    # Compute 16 MANO joints and assemble 21 MediaPipe/NIR rest joints before any cap/subdivision.
    j_mano = (j_reg @ verts.astype(np.float64)).astype(np.float32)
    joints21 = np.zeros((21, 3), dtype=np.float32)
    joints21[0] = j_mano[0]
    finger_mano_joints = (
        (13, 14, 15),  # Thumb
        (1, 2, 3),     # Index
        (4, 5, 6),     # Middle
        (10, 11, 12),  # Ring
        (7, 8, 9),     # Pinky
    )
    for f_idx, mj in enumerate(finger_mano_joints):
        base = 1 + 4 * f_idx
        joints21[base + 0] = j_mano[mj[0]]
        joints21[base + 1] = j_mano[mj[1]]
        joints21[base + 2] = j_mano[mj[2]]
        tip_v = MANO_TIP_VERTICES[f_idx]
        if tip_v < verts.shape[0]:
            joints21[base + 3] = verts[tip_v]
        else:
            joints21[base + 3] = joints21[base + 2] + 0.75 * (joints21[base + 2] - joints21[base + 1])

    # Permute weights and posedirs into our 16-bone order.
    weights_ours = weights_mano[:, list(OUR_BONE_TO_MANO_JOINT)]
    posedirs_ours = None
    if include_posedirs and 'posedirs' in raw:
        pd = _to_ndarray(raw['posedirs']).astype(np.float32)
        if pd.shape == (verts.shape[0], 3, 135):
            pd_blocks = pd.reshape(verts.shape[0], 3, 15, 9)
            mano_block_indices = [OUR_BONE_TO_MANO_JOINT[b] - 1 for b in range(1, 16)]
            posedirs_ours = np.ascontiguousarray(pd_blocks[:, :, mano_block_indices, :].reshape(verts.shape[0], 3, 135))

    if cap_wrist:
        verts, faces, weights_ours, posedirs_ours = close_boundary_loops(verts, faces, weights_ours, posedirs_ours)

    # Ensure outward CCW triangle winding (verified after wrist capping so volume is closed).
    if signed_volume(verts.astype(np.float64), faces) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()

    for _ in range(max(0, subdiv)):
        verts, faces, weights_ours, posedirs_ours = loop_subdivide(verts, faces, weights_ours, posedirs_ours)

    num_verts = verts.shape[0]
    bone_indices = np.zeros((num_verts, 4), dtype=np.uint8)
    bone_weights = np.zeros((num_verts, 4), dtype=np.float32)
    for i in range(num_verts):
        w = np.maximum(weights_ours[i], 0.0)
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
    header = struct.pack(
        '<8s5I',
        b'FRHMESH1',
        1,
        1 if is_right else 0,
        num_verts,
        faces.shape[0],
        1 if posedirs_ours is not None else 0,
    )
    with out_path.open('wb') as out:
        out.write(header)
        out.write(np.ascontiguousarray(joints21, dtype='<f4').tobytes())
        out.write(np.ascontiguousarray(verts, dtype='<f4').tobytes())
        out.write(np.ascontiguousarray(faces, dtype='<u4').tobytes())
        out.write(np.ascontiguousarray(bone_indices, dtype='u1').tobytes())
        out.write(np.ascontiguousarray(bone_weights, dtype='<f4').tobytes())
        if posedirs_ours is not None:
            out.write(np.ascontiguousarray(posedirs_ours, dtype='<f4').tobytes())
    print(
        f'Wrote {out_path} ({num_verts} verts, {faces.shape[0]} tris, '
        f'subdiv={subdiv}, posedirs={posedirs_ours is not None})'
    )


def main() -> None:
    parser = argparse.ArgumentParser(description='Export official MANO .pkl models to FRHMESH1 runtime binaries.')
    parser.add_argument('--left', type=Path, help='Path to MANO_LEFT.pkl')
    parser.add_argument('--right', type=Path, help='Path to MANO_RIGHT.pkl')
    parser.add_argument('--output-dir', type=Path, required=True, help='Destination directory for mano_{left,right}.hmesh')
    parser.add_argument('--subdiv', type=int, default=0, choices=(0, 1),
                        help='Loop subdivision rounds (0=native 779v/1554t MANO, 1=smooth ~3.1kv/6.2kt MANO)')
    parser.add_argument('--keep-open-wrist', action='store_true',
                        help='Do not cap open wrist boundary loop (default caps wrist for watertight outline rendering)')
    parser.add_argument('--no-posedirs', action='store_true', help='Omit pose blendshapes (smaller file, pure DQS)')
    args = parser.parse_args()

    if not args.left and not args.right:
        parser.error('Specify at least one of --left or --right')
    if args.left:
        export_one(args.left, args.output_dir / 'mano_left.hmesh', is_right=False,
                   include_posedirs=not args.no_posedirs, cap_wrist=not args.keep_open_wrist, subdiv=args.subdiv)
    if args.right:
        export_one(args.right, args.output_dir / 'mano_right.hmesh', is_right=True,
                   include_posedirs=not args.no_posedirs, cap_wrist=not args.keep_open_wrist, subdiv=args.subdiv)


if __name__ == '__main__':
    main()
