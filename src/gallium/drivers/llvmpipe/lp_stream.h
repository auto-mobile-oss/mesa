/*
 * Copyright 2026 The simee authors
 * SPDX-License-Identifier: MIT
 */

/*
 * Writing whole cache lines of a color buffer, which is mostly not in the
 * cache.  An ordinary store reads the line from memory first; a streaming
 * one does not.  The rows of a tile are far apart, so the hardware does not
 * prefetch them either.
 *
 * Call lp_stream_end() before another thread may look at what was written.
 */

#ifndef LP_STREAM_H
#define LP_STREAM_H

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "util/detect.h"
#include "util/macros.h"

#if DETECT_ARCH_X86_64
#include <emmintrin.h>
#define LP_STREAM 1
#else
#define LP_STREAM 0
#endif

/* Can rows of this many bytes be streamed: are they whole cache lines? */
static inline bool
lp_stream_check(const void *dst, unsigned stride, unsigned bytes)
{
   return LP_STREAM && (((uintptr_t)dst | stride | bytes) & 63) == 0;
}


static inline void
lp_stream_end(void)
{
#if LP_STREAM
   _mm_sfence();
#endif
}


static ALWAYS_INLINE void
lp_stream_copy_row(void *restrict dst, const void *restrict src,
                   unsigned bytes, bool stream)
{
#if LP_STREAM
   if (stream) {
      __m128i *d = (__m128i *)dst;
      const __m128i *s = (const __m128i *)src;

      for (unsigned i = 0; i < bytes / 16; i += 4) {
         const __m128i a = _mm_loadu_si128(&s[i + 0]);
         const __m128i b = _mm_loadu_si128(&s[i + 1]);
         const __m128i c = _mm_loadu_si128(&s[i + 2]);
         const __m128i e = _mm_loadu_si128(&s[i + 3]);
         _mm_stream_si128(&d[i + 0], a);
         _mm_stream_si128(&d[i + 1], b);
         _mm_stream_si128(&d[i + 2], c);
         _mm_stream_si128(&d[i + 3], e);
      }
      return;
   }
#endif
   memcpy(dst, src, bytes);
}


/* Copy rows of a texture to a color buffer. */
static inline void
lp_stream_copy(uint8_t *restrict dst, unsigned dst_stride,
               const uint8_t *restrict src, unsigned src_stride,
               unsigned bytes, unsigned height)
{
   const bool stream = lp_stream_check(dst, dst_stride, bytes);
   const unsigned ahead = 4;

   for (unsigned y = 0; y < height; y++) {
#if defined(__GNUC__)
      if (y + ahead < height) {
         for (unsigned i = 0; i < bytes; i += 64)
            __builtin_prefetch(src + (size_t)ahead * src_stride + i);
      }
#endif
      lp_stream_copy_row(dst, src, bytes, stream);
      dst += dst_stride;
      src += src_stride;
   }
   if (stream)
      lp_stream_end();
}


/* Fill rows with one 32-bit pixel. */
static inline void
lp_stream_fill(uint8_t *dst, unsigned stride, unsigned width, unsigned height,
               uint32_t pixel)
{
#if LP_STREAM
   if (lp_stream_check(dst, stride, width * 4)) {
      const __m128i p = _mm_set1_epi32(pixel);

      for (unsigned y = 0; y < height; y++, dst += stride) {
         for (unsigned i = 0; i < width * 4; i += 16)
            _mm_stream_si128((__m128i *)&dst[i], p);
      }
      lp_stream_end();
      return;
   }
#endif
   for (unsigned y = 0; y < height; y++, dst += stride) {
      uint32_t *restrict row = (uint32_t *)dst;
      for (unsigned x = 0; x < width; x++)
         row[x] = pixel;
   }
}

#endif
