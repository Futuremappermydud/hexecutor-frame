# hexecutor license

hexecutor is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option)
any later version (`LGPL-3.0-or-later`).

hexecutor is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU Lesser General Public License for
more details.

- [COPYING.LESSER](COPYING.LESSER): the GNU Lesser General Public License, version 3.
- [COPYING](COPYING): the GNU General Public License, version 3, which the LGPL incorporates.

Source files carry `SPDX-License-Identifier: LGPL-3.0-or-later`, apart from the exceptions below.

## Exceptions

- `device/kmod/` (the `cdsp_mem`, `cdsp_bw`, `cdsp_noc` and `cdsp_nocclk` kernel modules and their scripts) is
  `GPL-2.0`, as its SPDX headers and `MODULE_LICENSE("GPL")` say. A module is combined with the Linux kernel,
  which is GPLv2-only, so it cannot be LGPLv3.
- `native/runtime/musl/` holds unmodified files from [musl](https://musl.libc.org/) 1.2.5. They are under the MIT
  license ([COPYRIGHT](native/runtime/musl/COPYRIGHT)). The `exp` and `pow` files are copyright Arm Limited (MIT).
  The `sin`, `cos` and `rem_pio2` files carry a Sun Microsystems notice, which must be preserved.
- `native/runtime/llvm/` holds unmodified files from [LLVM](https://github.com/llvm/llvm-project) 19.1.7 compiler-rt,
  under `Apache-2.0 WITH LLVM-exception` ([LICENSE.TXT](native/runtime/llvm/LICENSE.TXT)).
- Model weights, captures and other data are not covered. Each model keeps its own terms; see the model
  component that documents it.

## Using hexecutor from other programs

The LGPL lets a program under any license, including MIT or proprietary, use hexecutor as a library. When that
program is distributed together with hexecutor (LGPLv3 section 4), its distributor must:

- link hexecutor as a separate, replaceable shared library (for example `libhexecutor_et.so`, built with
  `-DHEXECUTOR_ET_SHARED=ON` from `hexecutor/executorch`), or else supply the program's object files so that it
  can be relinked against a modified hexecutor;
- say that the program uses hexecutor and that hexecutor is under the LGPL, and ship `COPYING` and
  `COPYING.LESSER` with it;
- provide hexecutor's corresponding source (the version that was shipped, including any changes to it);
- not forbid the user from modifying hexecutor or reverse engineering to debug such modifications.

Changes to hexecutor itself remain under the LGPL.

## DSP programs

What a built DSP image contains depends on the script that built it.

- **Guest images** (`engine_guest.elf` and `bootstrap_guest.elf` from `build-scripts/build_guest.sh`) link no library
  from the Qualcomm Hexagon Tools. They use the sources in `native/`, [hmx_power.h](benchmarks/hmx_power.h)
  and the musl and LLVM files
  listed above. [native/runtime/NOTICE](native/runtime/NOTICE) gives the origins and notices. Release bundles ship it
  with both license texts as `RUNTIME_LICENSES`.
- **Kernel-module images** (for example `engine.elf` and `bootstrap.elf` from `build-scripts/build_tensor.sh`) statically
  link the runtime libraries (`libc`, `libm`, `libhexagon`) of the Hexagon Tools used to compile them. Those
  libraries are not covered by this license. Anyone distributing these images is responsible for complying with the
  Hexagon Tools' redistribution terms.

The standalone loader target in [native/Makefile](native/Makefile) assembles [qd_loader.S](native/qd_loader.S)
and links only that object using [qd_link.ld](native/qd_link.ld). Both sources carry LGPL-3.0-or-later.
A build with Clang and LLD 14 reproduced the tested loader byte for byte (SHA-256
`828ca0638750a6d8b69b3aaa536cb6c23508ce821b2333e270b455c321414572`).
Confirm the provenance of the actual file being distributed and supply its terms as `LOADER_LICENSE`.

The HMX power header documents a sequence recovered from stock QuRT firmware. Review its provenance
separately before distributing the engine. The link audit checks libraries and does not establish rights
to embedded data.
