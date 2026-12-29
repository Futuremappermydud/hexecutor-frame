/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* The compiler's own header, plus an HVX v73 conversion that its LLVM 19 copy leaves out. */
#ifndef HX_RUNTIME_HVX_PROTOS_H
#define HX_RUNTIME_HVX_PROTOS_H

#include_next <hvx_hexagon_protos.h>

#ifndef Q6_Vsf_equals_Vw
#define Q6_Vsf_equals_Vw(Vu) __BUILTIN_VECTOR_WRAP(__builtin_HEXAGON_V6_vconv_sf_w)(Vu)
#endif

#endif
