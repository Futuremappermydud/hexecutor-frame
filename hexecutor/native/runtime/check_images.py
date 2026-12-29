#!/usr/bin/env python3
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check what went into the guest DSP images, then write GUEST_LINK_AUDIT beside them.

usage: check_images.py BUILD_DIR   (build_guest.sh runs this on hexecutor/native/build/guest)

It fails unless
- the link maps name only the objects that build_guest.sh compiled, and no library archive;
- those objects were compiled from release-pinned files and the compiler's own headers;
- the images have no undefined symbols;
- no function can reach itself through direct calls, as a memcpy compiled into a call to memcpy would;
- the third-party runtime files match SHA256SUMS.
pack_guest_dsp.sh refuses images whose digests are not in the audit.
"""
import hashlib
import re
import sys
from pathlib import Path

RUNTIME = Path(__file__).resolve().parent
NATIVE = RUNTIME.parent
IMAGES = {'engine_guest': ('engine', 'runtime'), 'bootstrap_guest': ('boot',)}
AUDIT = 'GUEST_LINK_AUDIT'


def fail(message):
    sys.exit(f'guest image check failed: {message}')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_upstream():
    listed = {}
    for line in (RUNTIME / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        listed[name] = digest
    present = {str(p.relative_to(RUNTIME)) for d in ('musl', 'llvm') for p in (RUNTIME / d).rglob('*') if p.is_file()}
    if present != set(listed):
        fail(f'SHA256SUMS and the runtime files differ: {sorted(present ^ set(listed))}')
    for name, digest in listed.items():
        if sha256(RUNTIME / name) != digest:
            fail(f'{name} is not the upstream file in SHA256SUMS')


def linked_objects(build, image):
    """Every input file in the link map, each of which must be one of this build's objects."""
    text = (build / f'{image}.map').read_text()
    if re.search(r'\.(a|so|lib)\b\s*[(\[]', text):
        fail(f'{image} links a library')
    objects = []
    for path in re.findall(r'^LOAD\s+([^\s\[]+)', text, re.M):
        path = NATIVE / path
        if path.parent != build / 'obj' or path.name.split('_')[0] not in IMAGES[image] or not path.is_file():
            fail(f'{image} links {path}')
        objects.append(path.name)
    if not objects or sorted(objects) != sorted(p.name for kind in IMAGES[image] for p in (build / 'obj').glob(f'{kind}_*.o')):
        fail(f'the link map of {image} does not list the objects that were built')
    return sorted(objects)


def check_sources(build, name):
    """The compiler's dependency list: our files, or headers that ship inside clang."""
    base = RUNTIME if name.startswith('runtime_') else NATIVE # where each was compiled
    rule = (build / 'obj' / name).with_suffix('.d').read_text().replace('\\\n', ' ')
    for path in rule.split(':', 1)[1].split():
        if re.fullmatch(r'/sdk/tools/[^:]*/lib/clang/[0-9.]+/include/[\w.]+', path):
            continue
        source = (base / path).resolve()
        # Keep in sync with the source pins checked by prepare_guest_release.sh.
        pinned = source.is_relative_to(NATIVE) or source == NATIVE.parent / 'benchmarks/hmx_power.h'
        if path.startswith('/') or not pinned or not source.is_file():
            fail(f'{name} was compiled from {path}')


def check_symbols(build, image):
    undefined = [line for line in (build / f'{image}.nm').read_text().splitlines() if re.search(r'\s[UuWwVv]\s', line)]
    if undefined:
        fail(f'{image} has undefined or weak symbols: {undefined}')


def check_recursion(build, image):
    """Direct calls and jumps between functions must form no cycle. A branch to the start of its own function
    counts as recursion. Returns the number of functions."""
    calls, current = {}, None
    for line in (build / f'{image}.dis').read_text().splitlines():
        if label := re.match(r'[0-9a-f]+ <(.+)>:$', line):
            current = label[1]
            calls.setdefault(current, set())
        elif current:
            for indirect, target, offset in re.findall(r'\b(?:call|jump)(?:(r)\b|(?::n?t)? 0x[0-9a-f]+ <([^>+]+)(\+0x[0-9a-f]+)?>)', line):
                if not indirect and (target != current or not offset):
                    calls[current].add(target)
    if not any(calls.values()):
        fail(f'no calls found in the disassembly of {image}')
    done, active = set(), []

    def visit(name):
        if name in active:
            fail(f'{image} can recurse: {" -> ".join(active[active.index(name):] + [name])}')
        if name in done:
            return
        active.append(name)
        for target in sorted(calls.get(name, ())):
            visit(target)
        active.pop()
        done.add(name)

    for name in calls:
        visit(name)
    return len(calls)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build = Path(sys.argv[1]).resolve()
    (build / AUDIT).unlink(missing_ok=True)
    check_upstream()
    digests, details = [], []
    for image in IMAGES:
        objects = linked_objects(build, image)
        for name in objects:
            check_sources(build, name)
        check_symbols(build, image)
        functions = check_recursion(build, image)
        digests.append(f'{image}.elf sha256={sha256(build / f"{image}.elf")}')
        details.append(f'{image}: {len(objects)} objects, no libraries, no undefined symbols, no recursion in {functions} functions')
        details += [f'  {name}' for name in objects]
    toolchain = re.search(r'^# Linker from (.+)$', (build / 'engine_guest.map').read_text(), re.M)
    details.append(f'linker: {toolchain[1] if toolchain else "unknown"}')
    (build / AUDIT).write_text('\n'.join(['guest-link-audit 1', *digests, *details]) + '\n')
    print('\n'.join(line for line in [*digests, *details] if not line.startswith('  ')))


if __name__ == '__main__':
    main()
