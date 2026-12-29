/* SPDX-License-Identifier: LGPL-3.0-or-later */
/* The part of <string.h> that the guest engine uses. tensor/engine.c defines memcpy and memset. */
#ifndef HX_RUNTIME_STRING_H
#define HX_RUNTIME_STRING_H

#include <stddef.h>

int memcmp(const void *, const void *, size_t);
void *memcpy(void *__restrict, const void *__restrict, size_t);
void *memset(void *, int, size_t);

#endif
