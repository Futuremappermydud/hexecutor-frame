/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* The part of <math.h> that the guest engine and its runtime use. The guest build has no C library:
 * hx_runtime.c, musl/ and llvm/ define all of these. */
#ifndef HX_RUNTIME_MATH_H
#define HX_RUNTIME_MATH_H

typedef float float_t;
typedef double double_t;

#undef INFINITY /* some <float.h> versions define these two */
#undef NAN
#define INFINITY __builtin_inff()
#define NAN __builtin_nanf("")
#define M_PI_2 1.57079632679489661923

float ceilf(float);
float cosf(float);
float expf(float);
float fabsf(float);
float floorf(float);
float fmaxf(float, float);
float fminf(float, float);
float logf(float);
long lrintf(float);
float powf(float, float);
float roundf(float);
float sinf(float);
float sqrtf(float);

double cos(double);
double fabs(double);
double floor(double);
double pow(double, double);
double scalbn(double, int);
double sin(double);
double sqrt(double);

#endif
