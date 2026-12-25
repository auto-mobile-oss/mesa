/**************************************************************************
 *
 * Copyright 2010-2021 VMware, Inc.
 * All Rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sub license, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT. IN NO EVENT SHALL
 * THE COPYRIGHT HOLDERS, AUTHORS AND/OR ITS SUPPLIERS BE LIABLE FOR ANY CLAIM,
 * DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
 * OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
 * USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * The above copyright notice and this permission notice (including the
 * next paragraph) shall be included in all copies or substantial portions
 * of the Software.
 *
 **************************************************************************/


#include "util/detect.h"

#include "util/u_math.h"
#include "util/u_cpu_detect.h"
#include "util/u_pack_color.h"
#include "util/u_rect.h"
#include "util/u_sse.h"

#include "lp_jit.h"
#include "lp_rast.h"
#include "lp_debug.h"
#include "lp_state_fs.h"
#include "lp_linear_priv.h"
#include "lp_stretch.h"
#include "lp_filter.h"

#if UTIL_SSE2_INTRINSICS

#if DETECT_ARCH_X86_64 && defined(__GNUC__)
#include <immintrin.h>
#define EXACT_AVX2 1
#endif

#define FIXED16_SHIFT  16
#define FIXED16_ONE    (1<<16)
#define FIXED16_HALF   (1<<15)

/*
 * Color tolerance.  Allow 1 bit of error in 8 bit unorm colors.
 */
#define FIXED16_TOL (FIXED16_ONE >> 7)

/*
 * Tolerance for texture coordinate derivatives when doing linear filtering.
 *
 * (Note that extra care needs to be taken when doing linear filtering as
 * coordinates may snap up to neighbour texels inside the tile).
 */
#define FIXED16_TOL_DERIV (FIXED16_TOL / TILE_SIZE)


static inline int
float_to_fixed16(float f)
{
   return f * (float)FIXED16_ONE;
}


static inline int
fixed16_frac(int x)
{
   return x & (FIXED16_ONE - 1);
}


static inline int
fixed16_approx(int x, int y, int tol)
{
   return y - tol <= x && x <= y + tol;
}

/* set alpha channel of rgba value to 0xff. */
static inline uint32_t
rgbx(uint32_t src_val)
{
   return src_val | 0xff000000;
}

/* swap red/blue channels of a 32-bit rgba value. */
static inline uint32_t
rb_swap(uint32_t src_val)
{
   uint32_t dst_val = src_val & 0xff00ff00;
   dst_val |= (src_val & 0xff) << 16;
   dst_val |= (src_val & 0xff0000) >> 16;
   return dst_val;
}

/* swap red/blue channels and set alpha to 0xff
 * of a 32-bit rgbx value. */
static inline uint32_t
rbx_swap(uint32_t src_val)
{
   uint32_t dst_val = 0xff000000;
   dst_val |= src_val & 0xff00;
   dst_val |= (src_val & 0xff) << 16;
   dst_val |= (src_val & 0xff0000) >> 16;
   return dst_val;
}

/* set alpha channel of 128-bit 4xrgba values to 0xff. */
static inline __m128i
rgbx_128(const __m128i src_val)
{
   const __m128i mask = _mm_set1_epi32(0xff000000);
   __m128i bgrx = _mm_or_si128(src_val, mask);
   return bgrx;
}

/* swap red/blue channels of a 128-bit 4xrgba value. */
/* ssse3 could use pshufb */
static inline __m128i
rb_swap_128(const __m128i src_val)
{
   const __m128i mask = _mm_set1_epi32(0xff00ff00);
   const __m128i mask_r = _mm_set1_epi32(0xff);

   __m128i rgba = _mm_and_si128(src_val, mask);
   __m128i r = _mm_srli_epi32(src_val, 16);
   __m128i b = _mm_and_si128(src_val, mask_r);
   r = _mm_and_si128(r, mask_r);
   b = _mm_slli_epi32(b, 16);
   rgba = _mm_or_si128(rgba, r);
   rgba = _mm_or_si128(rgba, b);
   return rgba;
}

/* swap red/blue channels and set alpha to 0xff
 * of a 128-bit 4xrgbx value. */
static inline __m128i
rbx_swap_128(const __m128i src_val)
{
   const __m128i mask_a = _mm_set1_epi32(0xff000000);
   const __m128i mask_g = _mm_set1_epi32(0xff00);
   const __m128i mask_r = _mm_set1_epi32(0xff);

   __m128i rgbx = _mm_and_si128(src_val, mask_g);
   __m128i r = _mm_srli_epi32(src_val, 16);
   __m128i b = _mm_and_si128(src_val, mask_r);
   r = _mm_and_si128(r, mask_r);
   b = _mm_slli_epi32(b, 16);
   rgbx = _mm_or_si128(rgbx, mask_a);
   rgbx = _mm_or_si128(rgbx, r);
   rgbx = _mm_or_si128(rgbx, b);
   return rgbx;
}

/*
 * Unstretched blit of a bgra texture.
 */
static const uint32_t *
fetch_memcpy_bgra(struct lp_linear_elem *elem)
{
   struct lp_linear_sampler *samp = (struct lp_linear_sampler *)elem;
   const struct lp_jit_texture *texture = samp->texture;
   const uint32_t *src_row =
      (const uint32_t *)((const uint8_t *)texture->base +
                         (samp->t >> FIXED16_SHIFT) * texture->row_stride[0]);
   const int s     = samp->s;
   const int width = samp->width;
   const uint32_t *row;

   src_row = &src_row[s >> FIXED16_SHIFT];

   if (((uintptr_t)src_row & 0xf) == 0) {
      /* The source texels are already aligned. Return them */
      row = src_row;
   } else {
      memcpy(samp->row, src_row, width * sizeof *row);
      row = samp->row;
   }

   samp->t += samp->dtdy;
   return row;
}

/**
 * Fetch and stretch one row.
 */
static inline const uint32_t *
fetch_and_stretch_bgra_row(struct lp_linear_sampler *samp,
                           int y)
{
   const struct lp_jit_texture *texture = samp->texture;
   const uint32_t *data = (const uint32_t *)texture->base;
   const int stride = texture->row_stride[0] / sizeof(uint32_t);
   const int width = samp->width;

   /*
    * Search the stretched row cache first.
    */

   if (y == samp->stretched_row_y[0]) {
      samp->stretched_row_index = 1;
      return samp->stretched_row[0];
   }

   if (y == samp->stretched_row_y[1]) {
      samp->stretched_row_index = 0;
      return samp->stretched_row[1];
   }

   /*
    * Replace one entry.
    */

   const uint32_t * restrict src_row = data + y * stride;
   uint32_t * restrict dst_row = samp->stretched_row[samp->stretched_row_index];

   if (fixed16_frac(samp->s) == 0 &&
       samp->dsdx == FIXED16_ONE) { // TODO: could be relaxed
      /*
       * 1:1 blit on the x direction.
       */
      src_row += samp->s >> FIXED16_SHIFT;

      if (((uintptr_t)src_row & 0xf) == 0) {
         /* The source texture is already aligned. Return it */
         return src_row;
      }

      /* Copy the source texture */
      for (int i = 0; i < width; i += 4) {
         __m128i src = _mm_loadu_si128((const __m128i *)&src_row[i]);
         *(__m128i *)&dst_row[i] = src;
      }
   } else {
      util_sse2_stretch_row_8unorm((__m128i *)dst_row,
                                   align(width, 4),
                                   src_row, samp->s, samp->dsdx);
   }

   samp->stretched_row_y[samp->stretched_row_index] = y;
   samp->stretched_row_index ^= 1;

   return dst_row;
}


/* Maximise only as we fetch unscaled pixels linearly into a size-64
 * temporary.  For minimise, we will want to either have a bigger
 * temporary or fetch sparsely.
 */
static const uint32_t *
fetch_axis_aligned_linear_bgra(struct lp_linear_elem *elem)
{
   struct lp_linear_sampler *samp = (struct lp_linear_sampler *)elem;
   const int width = samp->width;
   uint32_t * restrict row = samp->row;
   const int y = samp->t >> FIXED16_SHIFT;
   const int w = (samp->t >> 8) & 0xff;

   samp->t += samp->dtdy;

   const uint32_t * restrict src_row0 = fetch_and_stretch_bgra_row(samp, y);

   if (w == 0) {
      return src_row0;
   }

   const uint32_t * restrict src_row1 = fetch_and_stretch_bgra_row(samp, y + 1);

   __m128i wt = _mm_set1_epi16(w);

   /* Combine the two rows using a constant weight.
    */
   for (int i = 0; i < width; i += 4) {
      __m128i srca = _mm_load_si128((const __m128i *)&src_row0[i]);
      __m128i srcb = _mm_load_si128((const __m128i *)&src_row1[i]);

      *(__m128i *)&row[i] = util_sse2_lerp_epi8_fixed88(srca, srcb, &wt, &wt);
   }

   return row;
}


/* Non-axis-aligned version.  Don't try to take advantage of
 * maximize.
 */
static const uint32_t *
fetch_linear_bgra(struct lp_linear_elem *elem)
{
   struct lp_linear_sampler *samp = (struct lp_linear_sampler *)elem;
   const struct lp_jit_texture *texture = samp->texture;
   const int stride     = texture->row_stride[0] / sizeof(uint32_t);
   const uint32_t *data  = (const uint32_t *)texture->base;
   const int dsdx  = samp->dsdx;
   const int dtdx  = samp->dtdx;
   const int width = samp->width;
   uint32_t *row   = samp->row;
   int s = samp->s;
   int t = samp->t;

   for (int i = 0; i < width; i += 4) {
      union m128i si0, si1, si2, si3, ws, wt;
      __m128i si02, si13;

      for (int j = 0; j < 4; j++) {
         const uint32_t *src = data + (t >> 16) * stride + (s >> 16);

         si0.ui[j] = src[0];
         si1.ui[j] = src[1];
         si2.ui[j] = src[stride + 0];
         si3.ui[j] = src[stride + 1];

         ws.ui[j] = (s>>8) & 0xff;
         wt.ui[j] = (t>>8) & 0xff;

         s += dsdx;
         t += dtdx;
      }

      ws.m = _mm_or_si128(ws.m, _mm_slli_epi32(ws.m, 16));
      ws.m = _mm_or_si128(ws.m, _mm_slli_epi32(ws.m, 8));

      wt.m = _mm_or_si128(wt.m, _mm_slli_epi32(wt.m, 16));
      wt.m = _mm_or_si128(wt.m, _mm_slli_epi32(wt.m, 8));

      si02 = util_sse2_lerp_epi8_fixed08(si0.m, si2.m, wt.m);
      si13 = util_sse2_lerp_epi8_fixed08(si1.m, si3.m, wt.m);

      *(__m128i *)&row[i] = util_sse2_lerp_epi8_fixed08(si02, si13, ws.m);
   }

   samp->s += samp->dsdy;
   samp->t += samp->dtdy;
   return row;
}


/* Clamped, non-axis-aligned version.  Don't try to take advantage of
 * maximize.
 */
static const uint32_t *
fetch_clamp_linear_bgra(struct lp_linear_elem *elem)
{
   struct lp_linear_sampler *samp = (struct lp_linear_sampler *)elem;
   const struct lp_jit_texture *texture = samp->texture;
   const uint32_t *data  = (const uint32_t *)texture->base;
   const int stride     = texture->row_stride[0] / sizeof(uint32_t);
   const int tex_height = texture->height - 1;
   const int tex_width  = texture->width - 1;
   const int dsdx  = samp->dsdx;
   const int dtdx  = samp->dtdx;
   const int width = samp->width;
   uint32_t *row   = samp->row;
   int s = samp->s;
   int t = samp->t;

   /* width, height, stride (in pixels) must be smaller than 32768 */
   __m128i dsdx4, dtdx4, s4, t4, stride4, w4, h4, zero, one;
   s4 = _mm_set1_epi32(s);
   t4 = _mm_set1_epi32(t);
   s4 = _mm_add_epi32(s4, _mm_set_epi32(3*dsdx, 2*dsdx, dsdx, 0));
   t4 =  _mm_add_epi32(t4, _mm_set_epi32(3*dtdx, 2*dtdx, dtdx, 0));
   dsdx4 = _mm_set1_epi32(4*dsdx);
   dtdx4 = _mm_set1_epi32(4*dtdx);
   stride4 = _mm_set1_epi32(stride);
   w4 = _mm_set1_epi32(tex_width);
   h4 = _mm_set1_epi32(tex_height);
   zero = _mm_setzero_si128();
   one = _mm_set1_epi32(1);

   for (int i = 0; i < width; i += 4) {
      union m128i addr[4];
      __m128i ws, wt, wsl, wsh, wtl, wth;
      __m128i s4s, t4s, cs0, cs1, ct0, ct1, tmp, si[4];

      s4s = _mm_srli_epi32(s4, 16);
      t4s = _mm_srli_epi32(t4, 16);
      cs0 = _mm_min_epi16(_mm_max_epi16(s4s, zero), w4);
      cs1 = _mm_add_epi16(s4s, one);
      cs1 = _mm_min_epi16(_mm_max_epi16(cs1, zero), w4);
      ct0 = _mm_min_epi16(_mm_max_epi16(t4s, zero), h4);
      ct1 = _mm_add_epi16(t4s, one);
      ct1 = _mm_min_epi16(_mm_max_epi16(ct1, zero), h4);
      tmp = _mm_madd_epi16(ct0, stride4);
      addr[0].m = _mm_add_epi32(tmp, cs0);
      addr[1].m = _mm_add_epi32(tmp, cs1);
      tmp = _mm_madd_epi16(ct1, stride4);
      addr[2].m = _mm_add_epi32(tmp, cs0);
      addr[3].m = _mm_add_epi32(tmp, cs1);

      for (int j = 0; j < 4; j++) {
         __m128i ld1, ld2, ld3;
         si[j] = _mm_cvtsi32_si128(data[addr[j].ui[0]]);
         ld1 = _mm_cvtsi32_si128(data[addr[j].ui[1]]);
         si[j] = _mm_unpacklo_epi32(si[j], ld1);
         ld2 = _mm_cvtsi32_si128(data[addr[j].ui[2]]);
         ld3 = _mm_cvtsi32_si128(data[addr[j].ui[3]]);
         ld2 = _mm_unpacklo_epi32(ld2, ld3);
         si[j] =  _mm_unpacklo_epi64(si[j], ld2);
      }

      ws = _mm_srli_epi32(s4, 8);
      ws = _mm_and_si128(ws, _mm_set1_epi32(0xFF));
      wt = _mm_srli_epi32(t4, 8);
      wt = _mm_and_si128(wt, _mm_set1_epi32(0xFF));

      s4 = _mm_add_epi32(s4, dsdx4);
      t4 = _mm_add_epi32(t4, dtdx4);

#if 0
/* scalar code for reference */
      for (int j = 0; j < 4; j++) {
         int s0 = s >> FIXED16_SHIFT;
         int t0 = t >> FIXED16_SHIFT;
         int cs0 = CLAMP(s0    , 0, tex_width);
         int cs1 = CLAMP(s0 + 1, 0, tex_width);
         int ct0 = CLAMP(t0    , 0, tex_height);
         int ct1 = CLAMP(t0 + 1, 0, tex_height);

         si0.ui[j] = data[ct0 * stride + cs0];
         si1.ui[j] = data[ct0 * stride + cs1];
         si2.ui[j] = data[ct1 * stride + cs0];
         si3.ui[j] = data[ct1 * stride + cs1];

         ws.ui[j] = (s>>8) & 0xff;
         wt.ui[j] = (t>>8) & 0xff;

         s += dsdx;
         t += dtdx;
      }
#endif

      ws = _mm_or_si128(ws, _mm_slli_epi32(ws, 16));
      wsl = _mm_shuffle_epi32(ws, _MM_SHUFFLE(1,1,0,0));
      wsh = _mm_shuffle_epi32(ws, _MM_SHUFFLE(3,3,2,2));

      wt = _mm_or_si128(wt, _mm_slli_epi32(wt, 16));
      wtl = _mm_shuffle_epi32(wt, _MM_SHUFFLE(1,1,0,0));
      wth = _mm_shuffle_epi32(wt, _MM_SHUFFLE(3,3,2,2));

      *(__m128i *)&row[i] = util_sse2_lerp_2d_epi8_fixed88(si[0], si[2],
                                                           &si[1], &si[3],
                                                           &wtl, &wth,
                                                           &wsl, &wsh);
   }

   samp->s += samp->dsdy;
   samp->t += samp->dtdy;

   return row;
}

/* don't generate bgra 128-bits or memcpy ops they have their own path */
#define FETCH_TYPE bgra
#define OP
#define NO_MEMCPY
#include "lp_linear_sampler_tmp.h"

#define FETCH_TYPE bgrx
#define OP rgbx
#define OP128 rgbx_128
#include "lp_linear_sampler_tmp.h"

#define FETCH_TYPE bgra_swapped
#define OP rb_swap
#define OP128 rb_swap_128
#include "lp_linear_sampler_tmp.h"

#define FETCH_TYPE bgrx_swapped
#define OP rbx_swap
#define OP128 rbx_swap_128
#include "lp_linear_sampler_tmp.h"

/*
 * Bilinear filtering for texture handles: axis aligned, CLAMP_TO_EDGE.
 *
 * The bilinear functions above truncate the weights and both lerps, up to
 * 4/255 away from the general path (lp_build_sample_image_linear() in
 * lp_bld_sample_aos.c).  This does the general path's arithmetic: texel
 * coordinates from floats at each position, rounded to 1/256 texel, then
 * the rounding lerps of lp_build_lerp_simple(), along s first.  The results
 * are equal, except that the general path may fuse its multiply-adds, which
 * moves a weight by 1/256 where it was about to round the other way.
 */

/* Texel coordinates in 1/256 texel, less the half-texel offset, at four
 * positions in row y.  Interpolates in the general path's order.
 */
static ALWAYS_INLINE __m128i
exact_round4(__m128 a)
{
   /* Round to nearest even: adding 1.5 * 2^23 leaves the integer in the low
    * mantissa bits, for up to the 16384 texels lp_linear_init_sampler()
    * admits.  sse2neon's _mm_cvtps_epi32() reads the rounding mode each time.
    */
   a = _mm_add_ps(a, _mm_set1_ps(12582912.0f));
   return _mm_sub_epi32(_mm_castps_si128(a), _mm_set1_epi32(0x4b400000 + 128));
}


static ALWAYS_INLINE __m128i
exact_coord4(const struct lp_linear_coord *coord, __m128 x4, int y)
{
   __m128 a = _mm_set1_ps(coord->a0);

   a = _mm_add_ps(a, _mm_mul_ps(_mm_set1_ps(coord->dadx), x4));
   a = _mm_add_ps(a, _mm_set1_ps(coord->dady * (float)y));
   a = _mm_mul_ps(a, _mm_set1_ps(coord->scale));
   a = _mm_min_ps(_mm_max_ps(a, _mm_set1_ps(coord->min)),
                  _mm_set1_ps(coord->max));
   return exact_round4(a);
}


static inline int
exact_coord(const struct lp_linear_coord *coord, int x, int y)
{
   return _mm_cvtsi128_si32(exact_coord4(coord, _mm_set1_ps((float)x), y));
}


/* t of the next row. */
static ALWAYS_INLINE int
exact_next_t(struct lp_linear_sampler *samp)
{
   if (samp->exact.rows)
      return *samp->exact.rows++;
   return exact_coord(&samp->exact.t, samp->exact.x, samp->exact.y++);
}


/* Does the coordinate's min..max change it here? */
static inline bool
exact_is_clamped(const struct lp_linear_coord *coord, int x, int y)
{
   struct lp_linear_coord free = *coord;
   free.min = -1e30f;
   free.max = 1e30f;
   return exact_coord(coord, x, y) != exact_coord(&free, x, y);
}


/* (1-w)*a + w*b on 8 x i16, w in 0..256, like lp_build_lerp_simple(). */
static ALWAYS_INLINE __m128i
exact_lerp_epi16(__m128i w, __m128i a, __m128i b)
{
   __m128i res = _mm_mullo_epi16(_mm_sub_epi16(b, a), w);
   const __m128i is_odd = _mm_and_si128(_mm_srli_epi16(res, 8),
                                        _mm_set1_epi16(1));

   res = _mm_add_epi16(res, _mm_set1_epi16(0x7f));
   res = _mm_add_epi16(res, is_odd);
   res = _mm_srli_epi16(res, 8);
   /* add_epi8, so a negative res wraps in the low byte and needs no mask */
   return _mm_add_epi8(res, a);
}


static ALWAYS_INLINE __m128i
exact_lerp_epi8(__m128i a, __m128i b, __m128i w_lo, __m128i w_hi)
{
   const __m128i zero = _mm_setzero_si128();

   return _mm_packus_epi16(exact_lerp_epi16(w_lo, _mm_unpacklo_epi8(a, zero),
                                            _mm_unpacklo_epi8(b, zero)),
                           exact_lerp_epi16(w_hi, _mm_unpackhi_epi8(a, zero),
                                            _mm_unpackhi_epi8(b, zero)));
}


#ifdef EXACT_AVX2
#define TARGET_AVX2 __attribute__((target("avx2")))

/* exact_lerp_epi16() on 16 x i16. */
static ALWAYS_INLINE TARGET_AVX2 __m256i
exact_lerp_epi16_avx2(__m256i w, __m256i a, __m256i b)
{
   __m256i res = _mm256_mullo_epi16(_mm256_sub_epi16(b, a), w);
   const __m256i is_odd = _mm256_and_si256(_mm256_srli_epi16(res, 8),
                                           _mm256_set1_epi16(1));

   res = _mm256_add_epi16(res, _mm256_set1_epi16(0x7f));
   res = _mm256_add_epi16(res, is_odd);
   res = _mm256_srli_epi16(res, 8);
   return _mm256_add_epi8(res, a);
}


/* exact_lerp_epi8() on 8 pixels.  Unpacks within each half, so w_lo is for
 * pixels 0, 1, 4 and 5.
 */
static ALWAYS_INLINE TARGET_AVX2 __m256i
exact_lerp_epi8_avx2(__m256i a, __m256i b, __m256i w_lo, __m256i w_hi)
{
   const __m256i zero = _mm256_setzero_si256();

   return _mm256_packus_epi16(
      exact_lerp_epi16_avx2(w_lo, _mm256_unpacklo_epi8(a, zero),
                            _mm256_unpacklo_epi8(b, zero)),
      exact_lerp_epi16_avx2(w_hi, _mm256_unpackhi_epi8(a, zero),
                            _mm256_unpackhi_epi8(b, zero)));
}


/* A texel and its right neighbour at two columns, one in each half. */
static ALWAYS_INLINE TARGET_AVX2 __m256i
exact_pairs_avx2(const uint32_t *src, int32_t lo, int32_t hi)
{
   return _mm256_inserti128_si256(
      _mm256_castsi128_si256(_mm_loadl_epi64((const __m128i *)&src[lo])),
      _mm_loadl_epi64((const __m128i *)&src[hi]), 1);
}


/* The loops of exact_stretch_row() and exact_row(), for as many whole groups
 * of 8 pixels as there are.  Return the number of pixels done.
 */
static TARGET_AVX2 int
exact_stretch_avx2(uint32_t *restrict dst, const uint32_t *restrict src,
                   const int32_t *column, const uint16_t *weight, int width)
{
   int i;

   for (i = 0; i + 8 <= width; i += 8) {
      const __m256i p0 = exact_pairs_avx2(src, column[i + 0], column[i + 4]);
      const __m256i p1 = exact_pairs_avx2(src, column[i + 1], column[i + 5]);
      const __m256i p2 = exact_pairs_avx2(src, column[i + 2], column[i + 6]);
      const __m256i p3 = exact_pairs_avx2(src, column[i + 3], column[i + 7]);
      const __m256i p01 = _mm256_unpacklo_epi32(p0, p1);
      const __m256i p23 = _mm256_unpacklo_epi32(p2, p3);
      const __m256i w0 =
         _mm256_loadu_si256((const __m256i *)&weight[i * 4]);
      const __m256i w1 =
         _mm256_loadu_si256((const __m256i *)&weight[i * 4 + 16]);

      _mm256_storeu_si256((__m256i *)&dst[i],
                          exact_lerp_epi8_avx2(
                             _mm256_unpacklo_epi64(p01, p23),
                             _mm256_unpackhi_epi64(p01, p23),
                             _mm256_permute2x128_si256(w0, w1, 0x20),
                             _mm256_permute2x128_si256(w0, w1, 0x31)));
   }
   return i;
}


static TARGET_AVX2 int
exact_blend_avx2(uint32_t *restrict dst, const uint32_t *src0,
                 const uint32_t *src1, int weight, int width,
                 bool swap_rb, bool set_alpha)
{
   const __m256i w = _mm256_set1_epi16(weight);
   const __m256i alpha = _mm256_set1_epi32(set_alpha ? 0xff000000 : 0);
   const __m256i order = swap_rb ?
      _mm256_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
                       2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15) :
      _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                       0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
   int i;

   for (i = 0; i + 8 <= width; i += 8) {
      const __m256i a = _mm256_loadu_si256((const __m256i *)&src0[i]);
      const __m256i b = _mm256_loadu_si256((const __m256i *)&src1[i]);
      const __m256i texels =
         _mm256_shuffle_epi8(exact_lerp_epi8_avx2(a, b, w, w), order);
      _mm256_storeu_si256((__m256i *)&dst[i],
                          _mm256_or_si256(texels, alpha));
   }
   return i;
}
#endif


/* Horizontally filtered texture row y, from the cache or replacing the
 * cached row that is not "keep".  Not always aligned.
 */
static inline const uint32_t *
exact_stretch_row(struct lp_linear_sampler *samp, int y, int keep)
{
   if (samp->exact.first_column >= 0)
      return (const uint32_t *)((const uint8_t *)samp->texture->base +
                                (size_t)y * samp->texture->row_stride[0]) +
             samp->exact.first_column;

   if (y == samp->stretched_row_y[0])
      return samp->stretched_row[0];
   if (y == samp->stretched_row_y[1])
      return samp->stretched_row[1];

   const uint32_t * restrict src =
      (const uint32_t *)((const uint8_t *)samp->texture->base +
                         (size_t)y * samp->texture->row_stride[0]);
   const int32_t *column = samp->exact.column;
   const uint16_t *weight = samp->exact.weight;
   const int width = samp->width;
   const int slot = samp->stretched_row_y[0] == keep ? 1 : 0;
   uint32_t * restrict dst = samp->stretched_row[slot];
   int i = 0;

#ifdef EXACT_AVX2
   if (samp->exact.avx2)
      i = exact_stretch_avx2(dst, src, column, weight, width);
#endif

   for (; i < width; i += 4) {
      const __m128i p0 = _mm_loadl_epi64((const __m128i *)&src[column[i + 0]]);
      const __m128i p1 = _mm_loadl_epi64((const __m128i *)&src[column[i + 1]]);
      const __m128i p2 = _mm_loadl_epi64((const __m128i *)&src[column[i + 2]]);
      const __m128i p3 = _mm_loadl_epi64((const __m128i *)&src[column[i + 3]]);
      const __m128i p01 = _mm_unpacklo_epi32(p0, p1);
      const __m128i p23 = _mm_unpacklo_epi32(p2, p3);
      const __m128i *w = (const __m128i *)&weight[i * 4];

      _mm_store_si128((__m128i *)&dst[i],
                      exact_lerp_epi8(_mm_unpacklo_epi64(p01, p23),
                                      _mm_unpackhi_epi64(p01, p23),
                                      _mm_load_si128(&w[0]),
                                      _mm_load_si128(&w[1])));
   }

   samp->stretched_row_y[slot] = y;
   return dst;
}


static ALWAYS_INLINE __m128i
exact_output(__m128i texels, bool swap_rb, bool set_alpha)
{
   if (swap_rb)
      texels = rb_swap_128(texels);
   return set_alpha ? rgbx_128(texels) : texels;
}


static ALWAYS_INLINE const uint32_t *
exact_row(struct lp_linear_sampler *samp, bool swap_rb, bool set_alpha)
{
   const int width = samp->width;
   const int last = samp->texture->height - 1;
   const int t = exact_next_t(samp);
   const int y0 = CLAMP(t >> 8, 0, last);
   const int y1 = CLAMP((t >> 8) + 1, 0, last);
   const bool one_row = (t & 0xff) == 0 || y0 == y1;
   const uint32_t *src0 = exact_stretch_row(samp, y0, y1);

   /* Rows of the cache are aligned, as the caller needs. */
   if (one_row && !swap_rb && !set_alpha && samp->exact.first_column < 0)
      return src0;

   const uint32_t *src1 = one_row ? NULL : exact_stretch_row(samp, y1, y0);
   const __m128i w = _mm_set1_epi16(t & 0xff);
   uint32_t * restrict row = samp->row;

   if (src1) {
      int i = 0;

#ifdef EXACT_AVX2
      if (samp->exact.avx2)
         i = exact_blend_avx2(row, src0, src1, t & 0xff, width,
                              swap_rb, set_alpha);
#endif

      for (; i < width; i += 4) {
         const __m128i a = _mm_loadu_si128((const __m128i *)&src0[i]);
         const __m128i b = _mm_loadu_si128((const __m128i *)&src1[i]);
         _mm_store_si128((__m128i *)&row[i],
                         exact_output(exact_lerp_epi8(a, b, w, w),
                                      swap_rb, set_alpha));
      }
   } else {
      for (int i = 0; i < width; i += 4) {
         const __m128i a = _mm_loadu_si128((const __m128i *)&src0[i]);
         _mm_store_si128((__m128i *)&row[i],
                         exact_output(a, swap_rb, set_alpha));
      }
   }

   return row;
}


static const uint32_t *
fetch_exact(struct lp_linear_elem *elem)
{
   struct lp_linear_sampler *samp = (struct lp_linear_sampler *)elem;

   if (samp->exact.swap_rb)
      return samp->exact.set_alpha ? exact_row(samp, true, true) :
                                     exact_row(samp, true, false);
   return samp->exact.set_alpha ? exact_row(samp, false, true) :
                                  exact_row(samp, false, false);
}


/* Bytes to pixels with that value in all four channels. */
static ALWAYS_INLINE void
expand_mask(uint32_t *restrict dst, const uint8_t *restrict src, int width)
{
   for (int i = 0; i < width; i += 16) {
      const __m128i m = _mm_loadu_si128((const __m128i *)&src[i]);
      const __m128i lo = _mm_unpacklo_epi8(m, m);
      const __m128i hi = _mm_unpackhi_epi8(m, m);
      __m128i *d = (__m128i *)&dst[i];
      _mm_store_si128(&d[0], _mm_unpacklo_epi16(lo, lo));
      _mm_store_si128(&d[1], _mm_unpackhi_epi16(lo, lo));
      _mm_store_si128(&d[2], _mm_unpacklo_epi16(hi, hi));
      _mm_store_si128(&d[3], _mm_unpackhi_epi16(hi, hi));
   }
}


/* A row of a mask, NEAREST. */
static const uint32_t *
fetch_mask(struct lp_linear_elem *elem)
{
   struct lp_linear_sampler *samp = (struct lp_linear_sampler *)elem;
   const uint8_t *src = (const uint8_t *)samp->texture->base +
                        (size_t)(samp->t >> FIXED16_SHIFT) *
                        samp->texture->row_stride[0];
   alignas(16) uint8_t bytes[64];

   if (samp->dsdx == FIXED16_ONE) {
      const int s = samp->s >> FIXED16_SHIFT;

      /* Read 16 at a time where the row has them: a load of bytes that
       * smaller stores just wrote waits for the stores.
       */
      if (s + align(samp->width, 16) <= samp->texture->row_stride[0]) {
         expand_mask(samp->row, &src[s], samp->width);
         samp->t += samp->dtdy;
         return samp->row;
      }
      memset(bytes, 0, sizeof bytes);
      memcpy(bytes, &src[s], samp->width);
   } else {
      memset(bytes, 0, sizeof bytes);
      int s = samp->s;
      for (int i = 0; i < samp->width; i++, s += samp->dsdx)
         bytes[i] = src[s >> FIXED16_SHIFT];
   }
   expand_mask(samp->row, bytes, samp->width);
   samp->t += samp->dtdy;
   return samp->row;
}


/* The texels at 4 columns and their right neighbours, filtered, as 4 x i32.
 * Builds the vectors in registers: loading them from an array that was just
 * filled one by one waits for those stores.
 */
static ALWAYS_INLINE __m128i
exact_mask4(const uint8_t *restrict src, const int32_t *column,
            const uint16_t *weight)
{
   uint16_t pair[4];
   for (unsigned j = 0; j < 4; j++)
      memcpy(&pair[j], &src[column[j]], sizeof pair[j]);

   __m128i p = _mm_cvtsi32_si128(pair[0]);
   p = _mm_insert_epi16(p, pair[1], 2);
   p = _mm_insert_epi16(p, pair[2], 4);
   p = _mm_insert_epi16(p, pair[3], 6);

   /* Each weight is there 4 times. */
   const __m128i *w = (const __m128i *)weight;
   const __m128i w4 =
      _mm_packs_epi32(_mm_srli_epi64(_mm_load_si128(&w[0]), 48),
                      _mm_srli_epi64(_mm_load_si128(&w[1]), 48));

   return exact_lerp_epi16(w4, _mm_and_si128(p, _mm_set1_epi32(0xff)),
                           _mm_srli_epi32(p, 8));
}


/* exact_stretch_row() for a mask: 64 bytes a row, in the same cache. */
static inline const uint8_t *
exact_stretch_mask(struct lp_linear_sampler *samp, int y, int keep)
{
   if (y == samp->stretched_row_y[0])
      return (const uint8_t *)samp->stretched_row[0];
   if (y == samp->stretched_row_y[1])
      return (const uint8_t *)samp->stretched_row[1];

   const uint8_t * restrict src = (const uint8_t *)samp->texture->base +
                                  (size_t)y * samp->texture->row_stride[0];
   const int32_t *column = samp->exact.column;
   const uint16_t *weight = samp->exact.weight;
   const int slot = samp->stretched_row_y[0] == keep ? 1 : 0;
   uint8_t * restrict dst = (uint8_t *)samp->stretched_row[slot];

   if (samp->exact.first_column >= 0) {
      memcpy(dst, &src[samp->exact.first_column], samp->width);
   } else {
      for (int i = 0; i < samp->width; i += 16) {
         __m128i q[4];

         /* The columns are set for multiples of 4 pixels. */
         for (int j = 0; j < 4; j++) {
            const int x = i + j * 4;
            q[j] = x < samp->width ?
               exact_mask4(src, &column[x], &weight[x * 4]) :
               _mm_setzero_si128();
         }
         _mm_store_si128((__m128i *)&dst[i],
                         _mm_packus_epi16(_mm_packs_epi32(q[0], q[1]),
                                          _mm_packs_epi32(q[2], q[3])));
      }
   }

   samp->stretched_row_y[slot] = y;
   return dst;
}


/* fetch_exact() for a mask. */
static const uint32_t *
fetch_exact_mask(struct lp_linear_elem *elem)
{
   struct lp_linear_sampler *samp = (struct lp_linear_sampler *)elem;
   const int last = samp->texture->height - 1;
   const int t = exact_next_t(samp);
   const int y0 = CLAMP(t >> 8, 0, last);
   const int y1 = CLAMP((t >> 8) + 1, 0, last);
   const uint8_t *src = exact_stretch_mask(samp, y0, y1);
   alignas(16) uint8_t bytes[64];

   if ((t & 0xff) != 0 && y0 != y1) {
      const uint8_t *src1 = exact_stretch_mask(samp, y1, y0);
      const __m128i w = _mm_set1_epi16(t & 0xff);

      for (int i = 0; i < samp->width; i += 16) {
         const __m128i a = _mm_load_si128((const __m128i *)&src[i]);
         const __m128i b = _mm_load_si128((const __m128i *)&src1[i]);
         _mm_store_si128((__m128i *)&bytes[i], exact_lerp_epi8(a, b, w, w));
      }
      src = bytes;
   }

   expand_mask(samp->row, src, samp->width);
   return samp->row;
}


/* Set up fetch_exact(): the columns and their weights are the same on every
 * row.
 */
static void
init_exact(struct lp_linear_sampler *samp, const struct lp_linear_coord *s,
           const float *texel_s, enum pipe_format format, bool rgba_order)
{
   /* Always a texel and its right neighbour, both inside the texture:
    * clamping moves the pair and puts all the weight on one of them.
    */
   const __m128i last = _mm_set1_epi32(samp->texture->width - 2);
   __m128i whole = _mm_set1_epi32(-1);
   __m128i next = _mm_setzero_si128();

   for (int i = 0; i < samp->width; i += 4) {
      const __m128i x4 = _mm_add_epi32(_mm_set1_epi32(samp->exact.x + i),
                                       _mm_setr_epi32(0, 1, 2, 3));
      const __m128i s4 = texel_s ?
         exact_round4(_mm_loadu_ps(&texel_s[i])) :
         exact_coord4(s, _mm_cvtepi32_ps(x4), samp->exact.y);
      __m128i column = _mm_srai_epi32(s4, 8);
      __m128i w = _mm_and_si128(s4, _mm_set1_epi32(0xff));
      const __m128i above = _mm_cmpgt_epi32(column, last);
      const __m128i outside =
         _mm_or_si128(above, _mm_cmplt_epi32(column, _mm_setzero_si128()));

      column = _mm_or_si128(_mm_andnot_si128(outside, column),
                            _mm_and_si128(above, last));
      w = _mm_or_si128(_mm_andnot_si128(outside, w),
                       _mm_and_si128(above, _mm_set1_epi32(256)));

      /* Is each one texel, with no weight on another, and the one after the
       * pixel before it?
       */
      const __m128i texel = _mm_add_epi32(column, _mm_srli_epi32(w, 8));
      if (i == 0)
         next = _mm_add_epi32(_mm_shuffle_epi32(texel, 0),
                              _mm_setr_epi32(0, 1, 2, 3));
      whole = _mm_and_si128(whole, _mm_cmpeq_epi32(texel, next));
      whole = _mm_and_si128(whole,
                            _mm_cmpeq_epi32(_mm_and_si128(w, _mm_set1_epi32(0xff)),
                                            _mm_setzero_si128()));
      next = _mm_add_epi32(next, _mm_set1_epi32(4));

      w = _mm_or_si128(w, _mm_slli_epi32(w, 16));

      _mm_store_si128((__m128i *)&samp->exact.column[i], column);
      _mm_store_si128((__m128i *)&samp->exact.weight[i * 4],
                      _mm_unpacklo_epi32(w, w));
      _mm_store_si128((__m128i *)&samp->exact.weight[i * 4 + 8],
                      _mm_unpackhi_epi32(w, w));
   }

   const bool bgr = format == PIPE_FORMAT_B8G8R8A8_UNORM ||
                    format == PIPE_FORMAT_B8G8R8X8_UNORM;
   const bool x8 = format == PIPE_FORMAT_B8G8R8X8_UNORM ||
                   format == PIPE_FORMAT_R8G8B8X8_UNORM;
   samp->exact.swap_rb = bgr == rgba_order;
   samp->exact.set_alpha = x8;
   samp->exact.avx2 = util_get_cpu_caps()->has_avx2;
   samp->exact.first_column = _mm_movemask_epi8(whole) == 0xffff ?
      samp->exact.column[0] + (samp->exact.weight[0] >> 8) : -1;
   samp->stretched_row_y[0] = -1;
   samp->stretched_row_y[1] = -1;
   samp->base.fetch = format == PIPE_FORMAT_R8_UNORM ? fetch_exact_mask :
                                                       fetch_exact;
}


/* Is LINEAR an unscaled copy: do all weights round to 0, and is each pixel
 * one texel from the last?  (sampler_is_nearest() allows 1/128 texel, which
 * can be 2/255 off.)  The coordinates are linear where they aren't clamped, so
 * the ends of a row and a column tell.  If so, make samp fetch those texels.
 */
static bool
exact_is_nearest(struct lp_linear_sampler *samp,
                 const struct lp_linear_coord *s, int height)
{
   const struct lp_linear_coord *t = &samp->exact.t;
   const int x0 = samp->exact.x, x1 = x0 + samp->width - 1;
   const int y0 = samp->exact.y, y1 = y0 + height - 1;
   const int s0 = exact_coord(s, x0, y0);
   const int t0 = exact_coord(t, x0, y0);

   if (exact_is_clamped(s, x0, y0) || exact_is_clamped(s, x1, y0) ||
       exact_is_clamped(t, x0, y0) || exact_is_clamped(t, x0, y1))
      return false;

   if ((s0 & 0xff) != 0 || (t0 & 0xff) != 0 ||
       exact_coord(s, x1, y0) - s0 != (samp->width - 1) * 256 ||
       exact_coord(t, x0, y1) - t0 != (height - 1) * 256)
      return false;

   samp->s = s0 * 256 + FIXED16_HALF;
   samp->t = t0 * 256 + FIXED16_HALF;
   samp->dsdx = FIXED16_ONE;
   samp->dtdy = FIXED16_ONE;
   return true;
}


static bool
sampler_is_nearest(const struct lp_linear_sampler *samp,
                   const struct lp_sampler_static_state *sampler_state,
                   bool minify)
{
   unsigned img_filter;

   if (minify)
      img_filter = sampler_state->sampler_state.min_img_filter;
   else
      img_filter = sampler_state->sampler_state.mag_img_filter;

   /* Is it obviously nearest?
    */
   if (img_filter == PIPE_TEX_FILTER_NEAREST)
      return true;

   /* Otherwise look for linear samplers which devolve to nearest.
    */

   /* Needs to be axis aligned.
    */
   if (!samp->axis_aligned)
      return false;

   if (0) {
      /* For maximizing shaders, revert to nearest
       */
      if (samp->dsdx < -FIXED16_HALF && samp->dsdx < FIXED16_HALF &&
          samp->dtdy < -FIXED16_HALF && samp->dtdy < FIXED16_HALF)
         return true;

      /* For severely minimising shaders, revert to nearest:
       */
      if ((samp->dsdx < 2 * FIXED16_ONE || samp->dsdx > 2 * FIXED16_ONE) &&
          (samp->dtdy < 2 * FIXED16_ONE || samp->dtdy > 2 * FIXED16_ONE))
         return true;
   }

   /*
    * Must be near a pixel center:
    */
   if (!fixed16_approx(fixed16_frac(samp->s), FIXED16_HALF, FIXED16_TOL) ||
       !fixed16_approx(fixed16_frac(samp->t), FIXED16_HALF, FIXED16_TOL))
      return false;

   /*
    * Must make a full step between pixels:
    */
   if (!fixed16_approx(samp->dsdx, FIXED16_ONE, FIXED16_TOL_DERIV) ||
       !fixed16_approx(samp->dtdy, FIXED16_ONE, FIXED16_TOL_DERIV))
      return false;

   /* Treat it as nearest!
    */
   return true;
}


/* Are n texel coordinates in 16.16, from a in steps of d, all clear of the
 * boundary between two texels?
 */
static bool
nearest_is_clear(int a, int d, int n)
{
   /* More than the fixed point coordinates are off by after 64 steps. */
   const int margin = FIXED16_ONE / 256;

   if (d == 0 || d == FIXED16_ONE || d == -FIXED16_ONE)
      n = 1;
   for (int i = 0; i < n; i++, a += d) {
      const int frac = fixed16_frac(a);
      if (frac < margin || frac > FIXED16_ONE - margin)
         return false;
   }
   return true;
}


/* Does NEAREST take the texels that the general path does, for certain? */
static bool
nearest_is_exact(const struct lp_linear_sampler *samp, int height)
{
   if (samp->axis_aligned)
      return nearest_is_clear(samp->s, samp->dsdx, samp->width) &&
             nearest_is_clear(samp->t, samp->dtdy, height);
   if (samp->dsdx == 0 && samp->dtdy == 0)
      return nearest_is_clear(samp->s, samp->dsdy, height) &&
             nearest_is_clear(samp->t, samp->dtdx, samp->width);
   return false;
}


/* Does clamping the texel coordinate dadx * x + dady * y + a0 to min..max
 * leave every pixel of the rectangle on the texel it is on?
 */
static bool
subset_is_noop(float dadx, float dady, float a0, int x0, int y0,
               int width, int height, float min, float max)
{
   for (unsigned i = 0; i < 4; i++) {
      const float a = dadx * (float)(x0 + (i & 1 ? width - 1 : 0)) +
                      dady * (float)(y0 + (i & 2 ? height - 1 : 0)) + a0;
      if (floorf(a) != floorf(CLAMP(a, min, max)))
         return false;
   }
   return true;
}


/* The general path's arithmetic: to float, times the color, and back with
 * the rounding of lp_build_conv().
 */
static ALWAYS_INLINE __m128i
tint4(__m128i texels, __m128 color)
{
   const __m128 from_unorm = _mm_set1_ps(1.0f / 255.0f);
   const __m128 to_unorm = _mm_set1_ps(255.0f);
   /* as in exact_coord4() */
   const __m128 round = _mm_set1_ps(12582912.0f);
   const __m128i round_bits = _mm_set1_epi32(0x4b400000);
   const __m128i zero = _mm_setzero_si128();
   const __m128i lo = _mm_unpacklo_epi8(texels, zero);
   const __m128i hi = _mm_unpackhi_epi8(texels, zero);
   __m128i p[4] = {
      _mm_unpacklo_epi16(lo, zero), _mm_unpackhi_epi16(lo, zero),
      _mm_unpacklo_epi16(hi, zero), _mm_unpackhi_epi16(hi, zero),
   };

   for (unsigned j = 0; j < 4; j++) {
      __m128 f = _mm_mul_ps(_mm_cvtepi32_ps(p[j]), from_unorm);
      f = _mm_mul_ps(_mm_mul_ps(f, color), to_unorm);
      p[j] = _mm_sub_epi32(_mm_castps_si128(_mm_add_ps(f, round)),
                           round_bits);
   }
   return _mm_packus_epi16(_mm_packs_epi32(p[0], p[1]),
                           _mm_packs_epi32(p[2], p[3]));
}


static const uint32_t *
fetch_tint(struct lp_linear_elem *elem)
{
   struct lp_linear_tint *tint = (struct lp_linear_tint *)elem;
   const uint32_t *texels = tint->texels->fetch(tint->texels);
   const __m128 color = _mm_loadu_ps(tint->color);

   for (int i = 0; i < tint->width; i += 4) {
      const __m128i t = _mm_loadu_si128((const __m128i *)&texels[i]);
      _mm_store_si128((__m128i *)&tint->row[i], tint4(t, color));
   }
   return tint->row;
}


/* Most of a mask is all or nothing. */
static const uint32_t *
fetch_tint_mask(struct lp_linear_elem *elem)
{
   struct lp_linear_tint *tint = (struct lp_linear_tint *)elem;
   const uint32_t *texels = tint->texels->fetch(tint->texels);
   const __m128 color = _mm_loadu_ps(tint->color);
   const __m128i white = _mm_set1_epi32(tint->white);
   const __m128i zero = _mm_setzero_si128();
   const __m128i ones = _mm_cmpeq_epi32(zero, zero);

   for (int i = 0; i < tint->width; i += 4) {
      const __m128i t = _mm_load_si128((const __m128i *)&texels[i]);
      const __m128i is_ones = _mm_cmpeq_epi32(t, ones);
      const __m128i flat = _mm_or_si128(is_ones, _mm_cmpeq_epi32(t, zero));
      _mm_store_si128((__m128i *)&tint->row[i],
                      _mm_movemask_epi8(flat) == 0xffff ?
                      _mm_and_si128(is_ones, white) : tint4(t, color));
   }
   return tint->row;
}


/* If elem is that sampler and only hands out one row of the texture after the
 * other, return the first one and how far apart they are, or else NULL.
 */
const uint8_t *
lp_linear_get_rows(const struct lp_linear_elem *elem,
                   const struct lp_linear_sampler *samp, unsigned *stride)
{
   if (elem != &samp->base || elem->fetch != fetch_memcpy_bgra ||
       samp->dtdy != FIXED16_ONE)
      return NULL;

   *stride = samp->texture->row_stride[0];
   return (const uint8_t *)samp->texture->base +
          (size_t)(samp->t >> FIXED16_SHIFT) * *stride +
          (size_t)(samp->s >> FIXED16_SHIFT) * 4;
}


/* Returns false if the color is not in 0..1. */
bool
lp_linear_init_tint(struct lp_linear_tint *tint,
                    struct lp_linear_elem *texels, int width,
                    const float color[4], bool rgba_order, bool mask)
{
   for (unsigned i = 0; i < 4; i++) {
      if (!(color[i] >= 0.0f && color[i] <= 1.0f))
         return false;
      tint->color[rgba_order || i == 3 ? i : 2 - i] = color[i];
   }
   tint->texels = texels;
   tint->width = width;
   tint->white = _mm_cvtsi128_si32(tint4(_mm_set1_epi32(~0),
                                         _mm_loadu_ps(tint->color)));
   tint->base.fetch = mask ? fetch_tint_mask : fetch_tint;
   return true;
}


/* The shader's arithmetic, lp_filter.h, in its order, and then the general
 * path's conversion to 8 bits.
 */
static ALWAYS_INLINE __m128i
filter4(__m128i texels, const struct lp_linear_tint *tint)
{
   const __m128 color = _mm_loadu_ps(tint->color);
   const __m128 constant = _mm_set1_ps(tint->constant);
   const __m128 of_alpha = _mm_set1_ps(tint->of_alpha);
   const __m128 of_texel = _mm_set1_ps(tint->of_texel);
   const __m128 from_unorm = _mm_set1_ps(1.0f / 255.0f);
   const __m128 to_unorm = _mm_set1_ps(255.0f);
   /* as in exact_coord4() */
   const __m128 round = _mm_set1_ps(12582912.0f);
   const __m128i round_bits = _mm_set1_epi32(0x4b400000);
   const __m128i zero = _mm_setzero_si128();
   const __m128i lo = _mm_unpacklo_epi8(texels, zero);
   const __m128i hi = _mm_unpackhi_epi8(texels, zero);
   __m128i p[4] = {
      _mm_unpacklo_epi16(lo, zero), _mm_unpackhi_epi16(lo, zero),
      _mm_unpacklo_epi16(hi, zero), _mm_unpackhi_epi16(hi, zero),
   };

   for (unsigned j = 0; j < 4; j++) {
      const __m128 t = _mm_mul_ps(_mm_cvtepi32_ps(p[j]), from_unorm);
      const __m128 a = _mm_shuffle_ps(t, t, _MM_SHUFFLE(3, 3, 3, 3));
      __m128 f = _mm_mul_ps(color, _mm_add_ps(constant,
                                              _mm_mul_ps(of_alpha, a)));
      f = _mm_add_ps(f, _mm_mul_ps(t, of_texel));
      f = _mm_min_ps(_mm_max_ps(f, _mm_setzero_ps()), _mm_set1_ps(1.0f));
      f = _mm_mul_ps(f, to_unorm);
      p[j] = _mm_sub_epi32(_mm_castps_si128(_mm_add_ps(f, round)),
                           round_bits);
   }
   return _mm_packus_epi16(_mm_packs_epi32(p[0], p[1]),
                           _mm_packs_epi32(p[2], p[3]));
}


/* Much of an icon is clear. */
static const uint32_t *
fetch_filter(struct lp_linear_elem *elem)
{
   struct lp_linear_tint *tint = (struct lp_linear_tint *)elem;
   const uint32_t *texels = tint->texels->fetch(tint->texels);
   const __m128i clear = _mm_set1_epi32(tint->clear);

   for (int i = 0; i < tint->width; i += 4) {
      const __m128i t = _mm_loadu_si128((const __m128i *)&texels[i]);
      const __m128i is_clear = _mm_cmpeq_epi32(t, _mm_setzero_si128());
      _mm_store_si128((__m128i *)&tint->row[i],
                      _mm_movemask_epi8(is_clear) == 0xffff ?
                      clear : filter4(t, tint));
   }
   return tint->row;
}


/* Returns false if a uniform is not an ordinary number, or if it would make
 * the difference between a filtered texel and the general path's, at most
 * 1/255, more than twice as large.
 */
bool
lp_linear_init_filter(struct lp_linear_tint *tint,
                      struct lp_linear_elem *texels, int width,
                      const float *uniforms, bool rgba_order)
{
   const float *color = &uniforms[LP_FILTER_COLOR];
   const float *factors = &uniforms[LP_FILTER_FACTORS];

   tint->constant = factors[0];
   tint->of_alpha = factors[2];
   tint->of_texel = factors[1] + factors[3] * color[3];
   for (unsigned i = 0; i < 4; i++) {
      /* NaN fails too. */
      if (!(fabsf(color[i]) <= 1024.0f && fabsf(factors[i]) <= 1024.0f &&
            fabsf(color[i] * tint->of_alpha) + fabsf(tint->of_texel) <= 2.0f))
         return false;
      tint->color[rgba_order || i == 3 ? i : 2 - i] = color[i];
   }
   tint->texels = texels;
   tint->width = width;
   tint->clear = _mm_cvtsi128_si32(filter4(_mm_setzero_si128(), tint));
   tint->base.fetch = fetch_filter;
   return true;
}


/* One axis of the stretch effect: see lp_stretch.h.  In the shader's order. */
static float
stretch(const float *uniforms, unsigned axis, float coord)
{
   const float distance = uniforms[LP_STRETCH_DISTANCE + axis];
   const float stretched = uniforms[LP_STRETCH_STRETCHED + axis];
   const float inverse = uniforms[LP_STRETCH_INVERSE_DISTANCE + axis];
   const float difference = uniforms[LP_STRETCH_DIFFERENCE + axis];
   const float amount = uniforms[LP_STRETCH_AMOUNT + axis];
   const float size = uniforms[LP_STRETCH_SIZE + axis];
   const float k = uniforms[LP_STRETCH_K];
   const float p = coord + uniforms[LP_STRETCH_SCROLL + axis];

   if (amount > 0.0f) {
      if (!(distance >= p))
         return difference + p;
      const float d = distance - p;
      const float e = (1.0f - k) + d * inverse * k;
      return stretched - d / (1.0f + amount * e);
   }
   if (amount < 0.0f) {
      const float end = size - distance;
      if (!(p >= end))
         return p - difference;
      const float d = p - end;
      const float e = (1.0f - k) + d * inverse * k;
      return size - (stretched - d / (1.0f - amount * e));
   }
   return p;
}


/* A sampler for a texture handle that is read at these texel coordinates, in
 * 1/256 texel: of each column, up to a multiple of 4, and of each row.
 */
static bool
init_texels(struct lp_linear_sampler *samp,
            const struct lp_sampler_static_state *sampler_state,
            const struct lp_jit_texture *texture,
            int x0, int y0, int width, int height,
            float texel[2][64], bool rgba_order)
{
   for (unsigned axis = 0; axis < 2; axis++) {
      const int count = axis ? height : align(width, 4);

      for (int i = 0; i < count; i++) {
         /* NaN fails too. */
         if (!(fabsf(texel[axis][i]) <= 16384.0f * 256.0f))
            return false;
      }
   }

   for (int i = 0; i < height; i++)
      samp->exact.row_t[i] =
         _mm_cvtsi128_si32(exact_round4(_mm_set1_ps(texel[1][i])));
   samp->exact.rows = samp->exact.row_t;
   samp->exact.x = x0;
   samp->exact.y = y0;
   samp->texture = texture;
   samp->width = width;
   init_exact(samp, NULL, texel[0], sampler_state->texture_state.format,
              rgba_order);
   return true;
}


/*
 * A sampler for a texture handle whose texcoord the stretch effect warps.
 * Works out the texel coordinate of each column and row.  a0, dadx and dady
 * are those of the texcoord.
 */
bool
lp_linear_init_stretch(struct lp_linear_sampler *samp,
                       const struct lp_sampler_static_state *sampler_state,
                       const struct lp_jit_texture *texture,
                       int x0, int y0, int width, int height,
                       float oow,
                       const float *a0,
                       const float *dadx,
                       const float *dady,
                       const float *uniforms,
                       bool rgba_order)
{
   const float *matrix = &uniforms[LP_STRETCH_MATRIX];
   alignas(16) float texel[2][64];

   if (sampler_state->sampler_state.min_img_filter != PIPE_TEX_FILTER_LINEAR ||
       texture->width < 2 || width > 64 || height > 64)
      return false;

   /* s must depend on x alone, and t on y. */
   if (dady[0] != 0.0f || dadx[1] != 0.0f ||
       matrix[1] != 0.0f || matrix[4] != 0.0f)
      return false;

   for (unsigned axis = 0; axis < 2; axis++) {
      const int start = axis ? y0 : x0;
      const int count = axis ? height : align(width, 4);
      const float step = axis ? dady[1] : dadx[0];
      const float scale = matrix[axis * 5];
      const float offset = matrix[8 + axis];
      const float size = axis ? texture->height : texture->width;

      for (int i = 0; i < count; i++) {
         const float coord = (a0[axis] + step * (float)(start + i)) * oow;
         texel[axis][i] = (scale * stretch(uniforms, axis, coord) + offset) *
                          (size * 256.0f);
      }
   }

   return init_texels(samp, sampler_state, texture, x0, y0, width, height,
                      texel, rgba_order);
}


/* The sums of five bytes, over 5 and rounded.  There are no ties. */
static ALWAYS_INLINE __m128i
fifth_epu16(__m128i sum)
{
   sum = _mm_add_epi16(sum, _mm_set1_epi16(2));
   return _mm_srli_epi16(_mm_mulhi_epu16(sum, _mm_set1_epi16((short)52429)),
                         2);
}


static const uint32_t *
fetch_blur(struct lp_linear_elem *elem)
{
   struct lp_linear_blur *blur = (struct lp_linear_blur *)elem;
   const __m128i zero = _mm_setzero_si128();
   const uint32_t *rows[LP_BLUR_TAPS];

   for (unsigned j = 0; j < LP_BLUR_TAPS; j++)
      rows[j] = blur->samp[j].base.fetch(&blur->samp[j].base);

   for (int i = 0; i < blur->width; i += 4) {
      __m128i lo = zero, hi = zero;
      for (unsigned j = 0; j < LP_BLUR_TAPS; j++) {
         const __m128i t = _mm_load_si128((const __m128i *)&rows[j][i]);
         lo = _mm_add_epi16(lo, _mm_unpacklo_epi8(t, zero));
         hi = _mm_add_epi16(hi, _mm_unpackhi_epi8(t, zero));
      }
      _mm_store_si128((__m128i *)&blur->row[i],
                      rgbx_128(_mm_packus_epi16(fifth_epu16(lo),
                                                fifth_epu16(hi))));
   }
   return blur->row;
}


/*
 * A pass of Android's blur, lp_blur.h.  a0, dadx and dady are those of the
 * texcoord.  Returns NULL if it can't be done here.
 */
struct lp_linear_elem *
lp_linear_init_blur(struct lp_linear_blur *blur,
                    const struct lp_sampler_static_state *sampler_state,
                    const struct lp_jit_texture *texture,
                    int x0, int y0, int width, int height,
                    float oow,
                    const float *a0,
                    const float *dadx,
                    const float *dady,
                    const float *uniforms,
                    bool rgba_order)
{
   const float *matrix = &uniforms[LP_BLUR_MATRIX];

   if (sampler_state->sampler_state.min_img_filter != PIPE_TEX_FILTER_LINEAR ||
       texture->width < 2 || width > 64 || height > 64)
      return NULL;

   /* s must depend on x alone, and t on y. */
   if (dady[0] != 0.0f || dadx[1] != 0.0f ||
       matrix[1] != 0.0f || matrix[4] != 0.0f)
      return NULL;

   for (unsigned j = 0; j < LP_BLUR_TAPS; j++) {
      alignas(16) float texel[2][64];

      for (unsigned axis = 0; axis < 2; axis++) {
         const int start = axis ? y0 : x0;
         const int count = axis ? height : align(width, 4);
         const float step = axis ? dady[1] : dadx[0];
         const float scale = matrix[axis * 5];
         const float offset = matrix[8 + axis];
         const float size = axis ? texture->height : texture->width;
         const float o = lp_blur_taps[j][axis] * uniforms[LP_BLUR_OFFSET];

         for (int i = 0; i < count; i++) {
            const float coord = (a0[axis] + step * (float)(start + i)) * oow;
            texel[axis][i] = (scale * (coord + o) + offset) *
                             (size * 256.0f);
         }
      }
      if (!init_texels(&blur->samp[j], sampler_state, texture,
                       x0, y0, width, height, texel, rgba_order))
         return NULL;
   }

   blur->width = width;
   blur->base.fetch = fetch_blur;
   return &blur->base;
}


static const uint32_t *
fetch_mix(struct lp_linear_elem *elem)
{
   struct lp_linear_blur *blur = (struct lp_linear_blur *)elem;
   const uint32_t *a = blur->samp[0].base.fetch(&blur->samp[0].base);
   const uint32_t *b = blur->samp[1].base.fetch(&blur->samp[1].base);
   const __m128i zero = _mm_setzero_si128();
   const __m128i half = _mm_set1_epi32(8192);
   const __m128i w = _mm_set1_epi32(blur->mix | (16384 - blur->mix) << 16);

   for (int i = 0; i < blur->width; i += 4) {
      const __m128i ta = _mm_load_si128((const __m128i *)&a[i]);
      const __m128i tb = _mm_load_si128((const __m128i *)&b[i]);
      const __m128i lo = _mm_unpacklo_epi8(ta, tb);
      const __m128i hi = _mm_unpackhi_epi8(ta, tb);
      __m128i p[4] = {
         _mm_unpacklo_epi8(lo, zero), _mm_unpackhi_epi8(lo, zero),
         _mm_unpacklo_epi8(hi, zero), _mm_unpackhi_epi8(hi, zero),
      };

      for (unsigned j = 0; j < 4; j++)
         p[j] = _mm_srli_epi32(_mm_add_epi32(_mm_madd_epi16(p[j], w), half),
                               14);
      _mm_store_si128((__m128i *)&blur->row[i],
                      rgbx_128(_mm_packus_epi16(_mm_packs_epi32(p[0], p[1]),
                                                _mm_packs_epi32(p[2], p[3]))));
   }
   return blur->row;
}


/*
 * The mix at the end of Android's blur: mix of textures[0], the rest of
 * textures[1].  a0, dadx and dady are those of the two texcoords.  Returns
 * NULL if it can't be done here.
 */
struct lp_linear_elem *
lp_linear_init_mix(struct lp_linear_blur *blur,
                   const struct lp_linear_texture *textures[2],
                   int x0, int y0, int width, int height,
                   float oow,
                   const float *a0[2],
                   const float *dadx[2],
                   const float *dady[2],
                   float mix,
                   bool rgba_order)
{
   if (!(mix >= 0.0f && mix <= 1.0f) || width > 64 || height > 64)
      return NULL;

   for (unsigned j = 0; j < 2; j++) {
      const struct lp_jit_texture *texture = &textures[j]->tex;
      const struct lp_sampler_static_state *sampler_state = &textures[j]->samp;
      alignas(16) float texel[2][64];

      if (sampler_state->sampler_state.min_img_filter !=
          PIPE_TEX_FILTER_LINEAR || texture->width < 2 ||
          dady[j][0] != 0.0f || dadx[j][1] != 0.0f)
         return NULL;

      for (unsigned axis = 0; axis < 2; axis++) {
         const int start = axis ? y0 : x0;
         const int count = axis ? height : align(width, 4);
         const float step = axis ? dady[j][1] : dadx[j][0];
         const float size = axis ? texture->height : texture->width;

         for (int i = 0; i < count; i++)
            texel[axis][i] = (a0[j][axis] + step * (float)(start + i)) * oow *
                             (size * 256.0f);
      }
      if (!init_texels(&blur->samp[j], sampler_state, texture,
                       x0, y0, width, height, texel, rgba_order))
         return NULL;
   }

   /* All of one of them, as when the blur has faded in? */
   if (mix == 0.0f || mix == 1.0f) {
      struct lp_linear_sampler *samp = &blur->samp[mix == 0.0f];
      samp->exact.set_alpha = true;
      return &samp->base;
   }

   blur->width = width;
   blur->mix = lroundf(mix * 16384.0f);
   blur->base.fetch = fetch_mix;
   return &blur->base;
}


/* XXX: Lots of static-state parameters being passed in here but very
 * little info is extracted from each one.  Consolidate it all down to
 * something succinct in the prepare phase?
 *
 * exact: texture handles, which must match the general path.
 * subset: with exact, NULL or what to clamp the texcoord to: min s, min t,
 * max s, max t.
 */
bool
lp_linear_init_sampler(struct lp_linear_sampler *samp,
                       const struct lp_tgsi_texture_info *info,
                       const struct lp_sampler_static_state *sampler_state,
                       const struct lp_jit_texture *texture,
                       int x0, int y0, int width, int height,
                       const float (*a0)[4],
                       const float (*dadx)[4],
                       const float (*dady)[4],
                       bool rgba_order,
                       bool exact,
                       const float *subset)
{
   const struct lp_tgsi_channel_info *schan = &info->coord[0];
   const struct lp_tgsi_channel_info *tchan = &info->coord[1];

   assert(schan->file == TGSI_FILE_INPUT);
   assert(tchan->file == TGSI_FILE_INPUT);

   float w0   =   a0[0][3];

   int foo = 1;
   float s0   =   a0[schan->u.index+foo][schan->swizzle];
   float dsdx = dadx[schan->u.index+foo][schan->swizzle];
   float dsdy = dady[schan->u.index+foo][schan->swizzle];

   float t0   =   a0[tchan->u.index+foo][tchan->swizzle];
   float dtdx = dadx[tchan->u.index+foo][tchan->swizzle];
   float dtdy = dady[tchan->u.index+foo][tchan->swizzle];

   int mins, mint, maxs, maxt;
   float oow = 1.0f / w0;
   float width_oow = texture->width * oow;
   float height_oow = texture->height * oow;
   float fdsdx = dsdx * width_oow;
   float fdsdy = dsdy * width_oow;
   float fdtdx = dtdx * height_oow;
   float fdtdy = dtdy * height_oow;
   int fetch_width;
   int fetch_height;
   bool minify;
   bool need_wrap;
   bool is_nearest;

   /* 16.16 fixed point can't hold every texel coordinate, so check them in
    * float over all the positions fetched (four pixels at a time), with room
    * for the stepping.  lp_linear_init_interp() has refused coordinates
    * outside [0,1], but lets NaN through.
    */
   {
      const float limit = 16384.0f;
      const float xs[2] = { (float)x0, (float)(x0 + align(width, 4)) };
      const float ys[2] = { (float)y0, (float)(y0 + height) };
      const float s_span = fabsf(fdsdx) * (xs[1] - xs[0]) +
                           fabsf(fdsdy) * (ys[1] - ys[0]);
      const float t_span = fabsf(fdtdx) * (xs[1] - xs[0]) +
                           fabsf(fdtdy) * (ys[1] - ys[0]);

      if (!(s_span <= limit) || !(t_span <= limit))
         return false;

      for (unsigned i = 0; i < 2; i++) {
         for (unsigned j = 0; j < 2; j++) {
            const float s = fdsdx * xs[i] + fdsdy * ys[j] + s0 * width_oow;
            const float t = fdtdx * xs[i] + fdtdy * ys[j] + t0 * height_oow;

            if (!(fabsf(s) <= limit) || !(fabsf(t) <= limit))
               return false;
         }
      }
   }

   /* Texel coordinates. */
   float bounds[4] = { -1e30f, -1e30f, 1e30f, 1e30f };
   if (subset) {
      for (unsigned i = 0; i < 4; i++) {
         bounds[i] = subset[i] * (float)(i & 1 ? texture->height :
                                                 texture->width);
         if (!(fabsf(bounds[i]) <= 16384.0f))
            return false;
      }
      if (bounds[0] > bounds[2] || bounds[1] > bounds[3])
         return false;

      /* The nearest samplers don't clamp to it, so it must not matter. */
      if (sampler_state->sampler_state.min_img_filter !=
          PIPE_TEX_FILTER_LINEAR &&
          !(subset_is_noop(fdsdx, fdsdy, s0 * width_oow, x0, y0,
                           width, height, bounds[0], bounds[2]) &&
            subset_is_noop(fdtdx, fdtdy, t0 * height_oow, x0, y0,
                           width, height, bounds[1], bounds[3])))
         return false;
   }

   samp->texture = texture;
   samp->width = width;

   samp->s = float_to_fixed16(fdsdx * x0 +
                              fdsdy * y0 +
                              s0 * width_oow);

   samp->t = float_to_fixed16(fdtdx * x0 +
                              fdtdy * y0 +
                              t0 * height_oow);

   samp->dsdx = float_to_fixed16(fdsdx);
   samp->dsdy = float_to_fixed16(fdsdy);
   samp->dtdx = float_to_fixed16(fdtdx);
   samp->dtdy = float_to_fixed16(fdtdy);


   samp->axis_aligned = (samp->dsdy == 0 &&
                         samp->dtdx == 0); // TODO: could be relaxed

   {
      int dsdx = samp->dsdx >= 0 ? samp->dsdx : -samp->dsdx;
      int dsdy = samp->dsdy >= 0 ? samp->dsdy : -samp->dsdy;
      int dtdx = samp->dtdx >= 0 ? samp->dtdx : -samp->dtdx;
      int dtdy = samp->dtdy >= 0 ? samp->dtdy : -samp->dtdy;
      int rho = MAX4(dsdx, dsdy, dtdx, dtdy);

      minify = (rho > FIXED16_ONE);
   }

   if (exact &&
       sampler_state->sampler_state.min_img_filter == PIPE_TEX_FILTER_LINEAR) {
      const struct lp_linear_coord s =
         { s0, dsdx, dsdy, width_oow * 256.0f,
           bounds[0] * 256.0f, bounds[2] * 256.0f };

      samp->exact.t = (struct lp_linear_coord)
         { t0, dtdx, dtdy, height_oow * 256.0f,
           bounds[1] * 256.0f, bounds[3] * 256.0f };
      samp->exact.x = x0;
      samp->exact.y = y0;

      if (!samp->axis_aligned)
         return false;
      if (!exact_is_nearest(samp, &s, height)) {
         if (texture->width < 2)   /* init_exact() pairs up columns */
            return false;
         samp->exact.rows = NULL;
         init_exact(samp, &s, NULL, sampler_state->texture_state.format,
                    rgba_order);
         return true;
      }
      is_nearest = true;
   } else {
      is_nearest = sampler_is_nearest(samp, sampler_state, minify);
      if (exact && !(is_nearest && nearest_is_exact(samp, height)))
         return false;
   }

   if (!is_nearest) {
      samp->s -= FIXED16_HALF;
      samp->t -= FIXED16_HALF;
   }

   /* Check for clamping.  This rarely happens as we're rejecting interpolants
    * which fall outside the 0..1 range.
    */

   if (is_nearest) {
      /* Nearest fetch routines don't employ SSE and always operate one pixel
       * at a time.
       */
      fetch_width = width - 1;
   } else {
      /* Linear fetch routines employ SSE, and always fetch groups of four
       * texels.
       */
      fetch_width = align(width, 4) - 1;
   }
   fetch_height = height - 1;

   if (samp->axis_aligned) {
      int s0 = samp->s;
      int s1 = samp->s + fetch_width  * samp->dsdx;
      int t0 = samp->t;
      int t1 = samp->t + fetch_height * samp->dtdy;

      mins = MIN2(s0, s1);
      mint = MIN2(t0, t1);
      maxs = MAX2(s0, s1);
      maxt = MAX2(t0, t1);
   } else {
      int s0 = samp->s;
      int s1 = samp->s + fetch_width  * samp->dsdx;
      int s2 = samp->s + fetch_height * samp->dsdy;
      int s3 = samp->s + fetch_width  * samp->dsdx + fetch_height * samp->dsdy;
      int t0 = samp->t;
      int t1 = samp->t + fetch_width  * samp->dtdx;
      int t2 = samp->t + fetch_height * samp->dtdy;
      int t3 = samp->t + fetch_width  * samp->dtdx + fetch_height * samp->dtdy;

      mins = MIN4(s0, s1, s2, s3);
      mint = MIN4(t0, t1, t2, t3);
      maxs = MAX4(s0, s1, s2, s3);
      maxt = MAX4(t0, t1, t2, t3);
   }

   if (is_nearest) {
      need_wrap = (mins < 0 ||
                   mint < 0 ||
                   maxs >= (texture->width  << FIXED16_SHIFT) ||
                   maxt >= (texture->height << FIXED16_SHIFT));
   } else {
      need_wrap = (mins < 0 ||
                   mint < 0 ||
                   maxs + FIXED16_ONE >= (texture->width  << FIXED16_SHIFT) ||
                   maxt + FIXED16_ONE >= (texture->height << FIXED16_SHIFT));
   }

   if (0 && need_wrap) {
      debug_printf("%u x %u %s\n",
                   texture->width, texture->height,
                   is_nearest ? "nearest" : "linear");
      debug_printf("mins = %f\n", mins*1.0f/FIXED16_ONE);
      debug_printf("mint = %f\n", mint*1.0f/FIXED16_ONE);
      debug_printf("maxs = %f\n", maxs*1.0f/FIXED16_ONE);
      debug_printf("maxt = %f\n", maxt*1.0f/FIXED16_ONE);
      debug_printf("\n");
   }

   /* We accept any mode below, but we only implement clamping.
    */
   if (need_wrap &&
       (sampler_state->sampler_state.wrap_s != PIPE_TEX_WRAP_CLAMP_TO_EDGE ||
        sampler_state->sampler_state.wrap_t != PIPE_TEX_WRAP_CLAMP_TO_EDGE)) {
       return false;
   }

   if (is_nearest) {
      switch (sampler_state->texture_state.format) {
      case PIPE_FORMAT_B8G8R8A8_UNORM:
         if (rgba_order) {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_bgra_swapped;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_bgra_swapped;
            else if (samp->dsdx != FIXED16_ONE) // TODO: could be relaxed
               samp->base.fetch = fetch_axis_aligned_bgra_swapped;
            else
               samp->base.fetch = fetch_memcpy_bgra_swapped;
         } else {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_bgra;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_bgra;
            else if (samp->dsdx != FIXED16_ONE) // TODO: could be relaxed
               samp->base.fetch = fetch_axis_aligned_bgra;
            else
               samp->base.fetch = fetch_memcpy_bgra;
         }
         return true;
      case PIPE_FORMAT_B8G8R8X8_UNORM:
         if (rgba_order) {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_bgrx_swapped;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_bgrx_swapped;
            else if (samp->dsdx != FIXED16_ONE) // TODO: could be relaxed
               samp->base.fetch = fetch_axis_aligned_bgrx_swapped;
            else
               samp->base.fetch = fetch_memcpy_bgrx_swapped;
         } else {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_bgrx;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_bgrx;
            else if (samp->dsdx != FIXED16_ONE) // TODO: could be relaxed
               samp->base.fetch = fetch_axis_aligned_bgrx;
            else
               samp->base.fetch = fetch_memcpy_bgrx;
         }
         return true;
      case PIPE_FORMAT_R8G8B8A8_UNORM:
         if (!rgba_order) {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_bgra_swapped;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_bgra_swapped;
            else if (samp->dsdx != FIXED16_ONE) // TODO: could be relaxed
               samp->base.fetch = fetch_axis_aligned_bgra_swapped;
            else
               samp->base.fetch = fetch_memcpy_bgra_swapped;
         } else {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_bgra;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_bgra;
            else if (samp->dsdx != FIXED16_ONE) // TODO: could be relaxed
               samp->base.fetch = fetch_axis_aligned_bgra;
            else
               samp->base.fetch = fetch_memcpy_bgra;
         }
         return true;
      case PIPE_FORMAT_R8G8B8X8_UNORM:
         if (!rgba_order) {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_bgrx_swapped;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_bgrx_swapped;
            else if (samp->dsdx != FIXED16_ONE) // TODO: could be relaxed
               samp->base.fetch = fetch_axis_aligned_bgrx_swapped;
            else
               samp->base.fetch = fetch_memcpy_bgrx_swapped;
         } else {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_bgrx;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_bgrx;
            else if (samp->dsdx != FIXED16_ONE) // TODO: could be relaxed
               samp->base.fetch = fetch_axis_aligned_bgrx;
            else
               samp->base.fetch = fetch_memcpy_bgrx;
         }
         return true;
      case PIPE_FORMAT_R8_UNORM:
         if (need_wrap || !samp->axis_aligned)
            FAIL("mask clamped or not axis aligned");
         samp->base.fetch = fetch_mask;
         return true;
      default:
         break;
      }

      FAIL("unknown format for nearest");
   } else {
      samp->stretched_row_y[0] = -1;
      samp->stretched_row_y[1] = -1;
      samp->stretched_row_index = 0;

      switch (sampler_state->texture_state.format) {
      case PIPE_FORMAT_B8G8R8A8_UNORM:
         if (rgba_order) {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_linear_bgra_swapped;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_linear_bgra_swapped;
            else
               samp->base.fetch = fetch_axis_aligned_linear_bgra_swapped;
         } else {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_linear_bgra;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_linear_bgra;
            else
               samp->base.fetch = fetch_axis_aligned_linear_bgra;
         }
         return true;
      case PIPE_FORMAT_B8G8R8X8_UNORM:
         if (rgba_order) {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_linear_bgrx_swapped;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_linear_bgrx_swapped;
            else
               samp->base.fetch = fetch_axis_aligned_linear_bgrx_swapped;
         } else {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_linear_bgrx;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_linear_bgrx;
            else
               samp->base.fetch = fetch_axis_aligned_linear_bgrx;
         }
         return true;
      case PIPE_FORMAT_R8G8B8A8_UNORM:
         if (!rgba_order) {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_linear_bgra_swapped;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_linear_bgra_swapped;
            else
               samp->base.fetch = fetch_axis_aligned_linear_bgra_swapped;
         } else {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_linear_bgra;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_linear_bgra;
            else
               samp->base.fetch = fetch_axis_aligned_linear_bgra;
         }
         return true;
      case PIPE_FORMAT_R8G8B8X8_UNORM:
         if (!rgba_order) {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_linear_bgrx_swapped;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_linear_bgrx_swapped;
            else
               samp->base.fetch = fetch_axis_aligned_linear_bgrx_swapped;
         } else {
            if (need_wrap)
               samp->base.fetch = fetch_clamp_linear_bgrx;
            else if (!samp->axis_aligned)
               samp->base.fetch = fetch_linear_bgrx;
            else
               samp->base.fetch = fetch_axis_aligned_linear_bgrx;
         }
         return true;
      default:
         break;
      }

      FAIL("unknown format");
   }
}


static const uint32_t *
fetch_noop(struct lp_linear_elem *elem)
{
   struct lp_linear_sampler *samp = (struct lp_linear_sampler *)elem;
   return samp->row;
}


void
lp_linear_init_noop_sampler(struct lp_linear_sampler *samp)
{
   samp->base.fetch = fetch_noop;
}


/*
 * Check the given sampler and texture info for linear path compatibility.
 * mask: the shader reads just the red of an 8-bit texture.
 */
bool
lp_linear_check_sampler(const struct lp_sampler_static_state *sampler,
                        const struct lp_tgsi_texture_info *tex, bool mask)
{
   if (tex->modifier != LP_BLD_TEX_MODIFIER_NONE)
      return false;

   if (tex->target != TGSI_TEXTURE_2D)
      return false;

   if (tex->coord[0].file != TGSI_FILE_INPUT ||
       tex->coord[1].file != TGSI_FILE_INPUT)
      return false;

   /* These are the only sampling modes we support at the moment.
    *
    * Actually we'll accept any mode as we're failing on any
    * interpolant which exceeds 0..1.  Clamping is applied only to
    * avoid invalid reads.
    */
   if (!is_nearest_sampler(sampler) &&
       !is_linear_sampler(sampler))
      return false;

   /* These are the only texture formats we support at the moment
    */
   if (mask) {
      if (sampler->texture_state.format != PIPE_FORMAT_R8_UNORM)
         return false;
   } else if (
       sampler->texture_state.format != PIPE_FORMAT_B8G8R8A8_UNORM &&
       sampler->texture_state.format != PIPE_FORMAT_B8G8R8X8_UNORM &&
       sampler->texture_state.format != PIPE_FORMAT_R8G8B8A8_UNORM &&
       sampler->texture_state.format != PIPE_FORMAT_R8G8B8X8_UNORM)
      return false;

   /* We don't support sampler view swizzling on the linear path */
   if (sampler->texture_state.swizzle_r != PIPE_SWIZZLE_X ||
       sampler->texture_state.swizzle_g != PIPE_SWIZZLE_Y ||
       sampler->texture_state.swizzle_b != PIPE_SWIZZLE_Z ||
       sampler->texture_state.swizzle_a != PIPE_SWIZZLE_W) {
      return false;
   }

   return true;
}

#else  // UTIL_SSE2_INTRINSICS

bool
lp_linear_check_sampler(const struct lp_sampler_static_state *sampler,
                        const struct lp_tgsi_texture_info *tex, bool mask)
{
   return false;
}

#endif  // UTIL_SSE2_INTRINSICS
