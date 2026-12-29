# Guest DSP runtime

The guest DSP images link no library from the Hexagon Tools. This directory supplies the C library functions and compiler helpers they need. [build_guest.sh](../../build-scripts/build_guest.sh) compiles it into `engine_guest.elf`. The bootstrap needs none of it. Compiling still uses the headers inside the toolchain's clang, for the DSP intrinsics and `stdint.h`. The images from the other DSP build scripts, such as [build_tensor.sh](../../build-scripts/build_tensor.sh), still link the Hexagon Tools' libraries.

| Files | Supplies | Origin | License |
| --- | --- | --- | --- |
| `hx_runtime.c` | `fabs`, `fabsf`, `floorf`, `ceilf`, `roundf`, `lrintf`, `fmaxf`, `fminf`, `memcmp`; `sqrt` and `sqrtf` as calls into `llvm/` | Original | LGPL-3.0-or-later |
| `hx_mathf.c` | `expf`, `logf`, `sinf`, `cosf` | Original | LGPL-3.0-or-later |
| `include/` | The few C library headers the sources include | Original | LGPL-3.0-or-later |
| `musl/sin.c`, `cos.c`, `__sin.c`, `__cos.c`, `__rem_pio2*.c` | `sin`, `cos` | musl 1.2.5, from FreeBSD | Sun Microsystems notice in each file |
| `musl/pow*.c`, `exp_data.*`, `exp2f_data.*`, `pow*_data.h` | `pow`, `powf` | musl 1.2.5, from Arm | MIT |
| `musl/floor.c`, `scalbn.c`, `__math_*.c`, `libm.h` | `floor`, `scalbn` and shared helpers | musl 1.2.5 | MIT, [COPYRIGHT](musl/COPYRIGHT) |
| `llvm/dfdiv.S`, `dfsqrt.S`, `sfsqrt_opt.S` | Double division, double and float square root | LLVM 19.1.7 compiler-rt | Apache-2.0 WITH LLVM-exception, [LICENSE.TXT](llvm/LICENSE.TXT) |
| `llvm/divsi3.S`, `udivsi3.S`, `umodsi3.S`, `udivdi3.S` | Integer division and remainder | LLVM 19.1.7 compiler-rt | Same |
| `llvm/memcpy_likely_aligned.S` | The copy helper the compiler calls | LLVM 19.1.7 compiler-rt | Same |

`memcpy` and `memset` are in [engine.c](../tensor/engine.c). [NOTICE](NOTICE) gives the exact upstream releases and reproduces their notices. Release bundles ship it with both license texts as `RUNTIME_LICENSES`.

`expf`, `logf`, `sinf` and `cosf` are original single-precision code because the double-precision versions cost about twice the cycles. The [validation notes](../../../docs/hexecutor/validation.md#guest-runtime) list where results differ from the previous library.

## Verify

Every file in `musl/` and `llvm/` is byte-identical to upstream. `SHA256SUMS` records them:

```sh
cd hexecutor/native/runtime
sha256sum -c SHA256SUMS
```

`build_guest.sh` runs [check_images.py](check_images.py) after linking. It verifies `SHA256SUMS`, and it checks from the link maps that only our own object files went into the images. It writes `hexecutor/native/build/guest/GUEST_LINK_AUDIT` only if every check passes. The [release scripts](../../../docs/hexecutor/install.md#publishing-a-release) refuse images without a matching audit.

## Update an upstream file

1. Download the upstream release and check it against its published checksum or commit. Copy the file without editing it. Put any adaptation in `hx_runtime.c` or `include/`.
2. Keep all files from one project at one release. Update the release, checksum or commit in `NOTICE` and the table above. Compare the copyright notices in the files with `NOTICE`, and replace `musl/COPYRIGHT` or `llvm/LICENSE.TXT` with the copy from the same release.
3. Compare every file with the unpacked release using `cmp`, then rewrite the checksums from this directory:

   ```sh
   find musl llvm -type f | LC_ALL=C sort | xargs sha256sum > SHA256SUMS
   ```

4. Commit, rebuild with `build_guest.sh`, and repeat the [guest runtime checks](../../../docs/hexecutor/validation.md#guest-runtime).
