/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* Included ahead of the guest runtime's C sources so that test_guest_math can call them beside libm. */
#define ceilf hxr_ceilf
#define cos hxr_cos
#define cosf hxr_cosf
#define expf hxr_expf
#define fabs hxr_fabs
#define fabsf hxr_fabsf
#define floor hxr_floor
#define floorf hxr_floorf
#define fmaxf hxr_fmaxf
#define fminf hxr_fminf
#define logf hxr_logf
#define lrintf hxr_lrintf
#define memcmp hxr_memcmp
#define pow hxr_pow
#define powf hxr_powf
#define roundf hxr_roundf
#define scalbn hxr_scalbn
#define sin hxr_sin
#define sinf hxr_sinf
#define sqrt hxr_sqrt
#define sqrtf hxr_sqrtf
