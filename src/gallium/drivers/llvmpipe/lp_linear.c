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


/* For debugging (LP_DEBUG=linear), shade areas of run-time fallback
 * purple.  Keep blending active so we can see more of what's going
 * on.
 */
static bool
linear_fallback(const struct lp_rast_state *state,
                unsigned x, unsigned y,
                unsigned width, unsigned height,
                uint8_t *color,
                unsigned stride)
{
   unsigned col = 0x808000ff;
   int i;

   for (y = 0; y < height; y++) {
      for (i = 0; i < 64; i++) {
         *((uint32_t *)(color + y*stride) + x + i) = col;
      }
   }

   return true;
}


/* Only on x86-64: elsewhere the generated code is faster, as finding out that
 * all of a vector is clear or opaque takes longer than blending it.
 */
#if DETECT_ARCH_X86_64 && defined(__GNUC__)
#include <immintrin.h>
#define LINEAR_OVER 1

/* Is it src + dst * (1 - src alpha) on 8-bit RGBA? */
static bool
is_over(const struct lp_fragment_shader_variant_key *key)
{
   const struct pipe_rt_blend_state *rt = &key->blend.rt[0];

   return !key->blend.logicop_enable && !key->alpha.enabled &&
          rt->blend_enable && rt->colormask == 0xf &&
          rt->rgb_func == PIPE_BLEND_ADD &&
          rt->rgb_src_factor == PIPE_BLENDFACTOR_ONE &&
          rt->rgb_dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA &&
          rt->alpha_func == PIPE_BLEND_ADD &&
          rt->alpha_src_factor == PIPE_BLENDFACTOR_ONE &&
          rt->alpha_dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA &&
          (key->cbuf_format[0] == PIPE_FORMAT_R8G8B8A8_UNORM ||
           key->cbuf_format[0] == PIPE_FORMAT_B8G8R8A8_UNORM);
}


/* dst * (1 - src alpha) of 2 pixels, as lp_build_mul_norm() rounds it. */
static ALWAYS_INLINE __m128i
over_epi16(__m128i s, __m128i d)
{
   __m128i a = _mm_shufflehi_epi16(_mm_shufflelo_epi16(s, 0xff), 0xff);
   a = _mm_sub_epi16(_mm_set1_epi16(0xff), a);
   d = _mm_add_epi16(_mm_mullo_epi16(d, a), _mm_set1_epi16(0x80));
   return _mm_srli_epi16(_mm_add_epi16(d, _mm_srli_epi16(d, 8)), 8);
}


/* Blend 4 pixels.  Most of a layer is all clear or all opaque. */
static ALWAYS_INLINE void
over4(uint32_t *dst, __m128i s)
{
   const __m128i zero = _mm_setzero_si128();

   if (_mm_movemask_epi8(_mm_cmpeq_epi32(s, zero)) == 0xffff)
      return;

   const __m128i ones = _mm_cmpeq_epi8(s, _mm_set1_epi8(-1));
   if ((_mm_movemask_epi8(ones) & 0x8888) != 0x8888) {
      const __m128i d = _mm_loadu_si128((const __m128i *)dst);
      const __m128i lo = over_epi16(_mm_unpacklo_epi8(s, zero),
                                    _mm_unpacklo_epi8(d, zero));
      const __m128i hi = over_epi16(_mm_unpackhi_epi8(s, zero),
                                    _mm_unpackhi_epi8(d, zero));
      s = _mm_adds_epu8(s, _mm_packus_epi16(lo, hi));
   }
   _mm_storeu_si128((__m128i *)dst, s);
}


#define TARGET_AVX2 __attribute__((target("avx2")))

static ALWAYS_INLINE TARGET_AVX2 __m256i
over_epi16_avx2(__m256i s, __m256i d)
{
   __m256i a = _mm256_shufflehi_epi16(_mm256_shufflelo_epi16(s, 0xff), 0xff);
   a = _mm256_sub_epi16(_mm256_set1_epi16(0xff), a);
   d = _mm256_add_epi16(_mm256_mullo_epi16(d, a), _mm256_set1_epi16(0x80));
   return _mm256_srli_epi16(_mm256_add_epi16(d, _mm256_srli_epi16(d, 8)), 8);
}


/* Whole groups of 8 pixels.  Returns the number of pixels done. */
static TARGET_AVX2 unsigned
over_row_avx2(uint32_t *restrict dst, const uint32_t *restrict src,
              unsigned width)
{
   const __m256i zero = _mm256_setzero_si256();
   const __m256i alpha = _mm256_set1_epi32(0xff000000);
   unsigned x;

   for (x = 0; x + 8 <= width; x += 8) {
      __m256i s = _mm256_loadu_si256((const __m256i *)&src[x]);

      if (_mm256_testz_si256(s, s))
         continue;
      if (!_mm256_testc_si256(s, alpha)) {
         const __m256i d = _mm256_loadu_si256((const __m256i *)&dst[x]);
         const __m256i lo = over_epi16_avx2(_mm256_unpacklo_epi8(s, zero),
                                            _mm256_unpacklo_epi8(d, zero));
         const __m256i hi = over_epi16_avx2(_mm256_unpackhi_epi8(s, zero),
                                            _mm256_unpackhi_epi8(d, zero));
         s = _mm256_adds_epu8(s, _mm256_packus_epi16(lo, hi));
      }
      _mm256_storeu_si256((__m256i *)&dst[x], s);
   }
   return x;
}


static void
over_row(uint32_t *restrict dst, const uint32_t *restrict src,
         unsigned width, bool avx2)
{
   unsigned x = avx2 ? over_row_avx2(dst, src, width) : 0;

   for (; x + 4 <= width; x += 4)
      over4(&dst[x], _mm_loadu_si128((const __m128i *)&src[x]));

   if (x < width) {
      alignas(16) uint32_t s[4] = {0}, d[4] = {0};
      memcpy(s, &src[x], (width - x) * 4);
      memcpy(d, &dst[x], (width - x) * 4);
      over4(d, _mm_load_si128((const __m128i *)s));
      memcpy(&dst[x], d, (width - x) * 4);
   }
}
#endif /* LINEAR_OVER */


/* The texels of Android's blur, or NULL. */
static struct lp_linear_elem *
init_blur(const struct lp_rast_state *state, struct lp_linear_blur *blur,
          int x, int y, int width, int height, float oow,
          const float (*a0)[4], const float (*dadx)[4],
          const float (*dady)[4], bool rgba_order)
{
   const struct lp_fragment_shader *shader = state->variant->shader;
   const struct lp_jit_buffer *uniforms = &state->jit_resources.constants[0];
   const unsigned input = shader->info.tex[0].coord[0].u.index + 1;

   if (shader->linear_blur) {
      if (uniforms->num_elements < LP_BLUR_NUM_UNIFORMS)
         return NULL;
      return lp_linear_init_blur(blur, &state->linear.samp,
                                 &state->linear.tex, x, y, width, height, oow,
                                 a0[input], dadx[input], dady[input],
                                 uniforms->f, rgba_order);
   }

   const unsigned input2 = shader->linear_coord2 + 1;
   if (!state->linear2.ok ||
       uniforms->num_elements < LP_BLUR_MIX_NUM_UNIFORMS)
      return NULL;
   return lp_linear_init_mix(blur,
                             (const struct lp_linear_texture *[2])
                                { &state->linear, &state->linear2 },
                             x, y, width, height, oow,
                             (const float *[2]) { a0[input], a0[input2] },
                             (const float *[2]) { dadx[input], dadx[input2] },
                             (const float *[2]) { dady[input], dady[input2] },
                             uniforms->f[LP_BLUR_MIX], rgba_order);
}


/* Copy rows of a texture to a color buffer.  The rows of a tile are far
 * apart, so the hardware does not prefetch them.
 */
static void
copy_rows(uint8_t *restrict dst, unsigned dst_stride,
          const uint8_t *restrict src, unsigned src_stride,
          unsigned bytes, unsigned height)
{
   for (unsigned y = 0; y < height; y++) {
#if defined(__GNUC__)
      const unsigned ahead = 4;
      if (y + ahead < height) {
         for (unsigned i = 0; i < bytes; i += 64) {
            __builtin_prefetch(src + (size_t)ahead * src_stride + i);
            __builtin_prefetch(dst + (size_t)ahead * dst_stride + i, 1);
         }
      }
#endif
      memcpy(dst, src, bytes);
      dst += dst_stride;
      src += src_stride;
   }
}


/*
 * Run our configurable linear shader pipeline:
 * x,y is the surface position of the linear region, width, height is the size.
 * Return TRUE for success, FALSE otherwise.
 */
static bool
lp_fs_linear_run(const struct lp_rast_state *state,
                 unsigned x, unsigned y,
                 unsigned width, unsigned height,
                 const float (*a0)[4],
                 const float (*dadx)[4],
                 const float (*dady)[4],
                 uint8_t *color,
                 unsigned stride)
{
   const struct lp_fragment_shader_variant *variant = state->variant;
   const bool handles = variant->shader->is_handle_copy;
   const struct lp_tgsi_info *info = &variant->shader->info;
   const struct lp_fragment_shader_variant_key *key = &variant->key;
   bool rgba_order = (key->cbuf_format[0] == PIPE_FORMAT_R8G8B8A8_UNORM ||
                      key->cbuf_format[0] == PIPE_FORMAT_R8G8B8X8_UNORM);
   /* The shader can read past the end of the buffer, and gets zeros there. */
   uint8_t constants[LP_MAX_LINEAR_CONSTANTS * 4] = {0};

   LP_DBG(DEBUG_RAST, "%s\n", __func__);

   if (handles && !state->linear.ok) {
      if (LP_DEBUG & DEBUG_LINEAR2)
         debug_printf("  -- texture handles not linear\n");
      goto fail;
   }

   /* Require constant w in these rectangles:
    */
   if (dadx[0][3] != 0.0f ||
       dady[0][3] != 0.0f) {
      if (LP_DEBUG & DEBUG_LINEAR2)
         debug_printf("  -- w not constant\n");
      goto fail;
   }

   if (handles && variant->shader->linear_noperspective && a0[0][3] != 1.0f) {
      if (LP_DEBUG & DEBUG_LINEAR2)
         debug_printf("  -- noperspective and w not 1\n");
      goto fail;
   }

   /* All of the constant buffer is converted, whatever the shader reads. */
   if (state->jit_resources.constants[0].num_elements > ARRAY_SIZE(constants)) {
      if (LP_DEBUG & DEBUG_LINEAR2)
         debug_printf("  -- too many constants\n");
      goto fail;
   }

   /* XXX: Per statechange:
    */
   int nr_consts = state->jit_resources.constants[0].num_elements;

   /* A copy reads none, but lavapipe can leave another pipeline's push
    * constants bound.
    */
   if (handles)
      nr_consts = 0;

   for (int i = 0; i < nr_consts; i++){
      float val = state->jit_resources.constants[0].f[i];
      if (!(val >= 0.0f && val <= 1.0f)) {
         if (LP_DEBUG & DEBUG_LINEAR2)
            debug_printf("  -- const[%d] out of range %f\n", i, val);
         goto fail;
      }
      constants[i] = float_to_ubyte(val);
   }

   struct lp_jit_linear_context jit;
   jit.constants = (const uint8_t (*)[4])constants;

   if (!rgba_order) {
      jit.blend_color =
         state->jit_context.u8_blend_color[32] +
         (state->jit_context.u8_blend_color[16] << 8) +
         (state->jit_context.u8_blend_color[0] << 16) +
         ((uint32_t)state->jit_context.u8_blend_color[48] << 24);
   } else {
      jit.blend_color =
         state->jit_context.u8_blend_color[0] +
         (state->jit_context.u8_blend_color[16] << 8) +
         (state->jit_context.u8_blend_color[32] << 16) +
         ((uint32_t)state->jit_context.u8_blend_color[48] << 24);
   }

   jit.alpha_ref_value = float_to_ubyte(state->jit_context.alpha_ref_value);

   /* XXX: Per primitive:
    */
   struct lp_linear_interp interp[LP_MAX_LINEAR_INPUTS];
   const float oow = 1.0f / a0[0][3];
   unsigned input_mask = variant->linear_input_mask;
   while (input_mask) {
      int i = u_bit_scan(&input_mask);
      unsigned usage_mask = info->base.input_usage_mask[i];
      bool perspective =
            info->base.input_interpolate[i] == TGSI_INTERPOLATE_PERSPECTIVE ||
            (info->base.input_interpolate[i] == TGSI_INTERPOLATE_COLOR &&
             !variant->key.flatshade);
      if (!lp_linear_init_interp(&interp[i],
                                 x, y, width, height,
                                 usage_mask,
                                 perspective,
                                 oow,
                                 a0[i+1],
                                 dadx[i+1],
                                 dady[i+1])) {
         if (LP_DEBUG & DEBUG_LINEAR2)
            debug_printf("  -- init_interp(%d) failed\n", i);
         goto fail;
      }

      jit.inputs[i] = &interp[i].base;
   }

   /* XXX: Per primitive: Initialize linear or nearest samplers:
    */
   struct lp_linear_sampler samp[LP_MAX_LINEAR_TEXTURES];
   struct lp_linear_blur blur;
   const int nr_tex = info->num_texs;
   for (int i = 0; i < nr_tex; i++) {
      const struct lp_tgsi_texture_info *tex_info = &info->tex[i];
      const unsigned tex_unit = tex_info->texture_unit;
      const unsigned samp_unit = tex_info->sampler_unit;
      //const unsigned fs_s_input = tex_info->coord[0].u.index;
      //const unsigned fs_t_input = tex_info->coord[1].u.index;

      // xxx investigate why these fail in deqp-vk
      //assert(variant->linear_input_mask & (1 << fs_s_input));
      //assert(variant->linear_input_mask & (1 << fs_t_input));

      /* XXX: some texture coordinates are linear!
       */
      //boolean perspective = (info->base.input_interpolate[i] ==
      //                       TGSI_INTERPOLATE_PERSPECTIVE);

      if (handles &&
          (variant->shader->linear_blur || variant->shader->linear_mix)) {
         jit.tex[i] = init_blur(state, &blur, x, y, width, height, oow,
                                a0, dadx, dady, rgba_order);
         if (!jit.tex[i]) {
            if (LP_DEBUG & DEBUG_LINEAR2)
               debug_printf("  -- init_blur failed\n");
            goto fail;
         }
         continue;
      }

      if (handles && variant->shader->linear_stretch) {
         const struct lp_jit_buffer *uniforms =
            &state->jit_resources.constants[0];
         const unsigned input = tex_info->coord[0].u.index + 1;

         if (uniforms->num_elements < LP_STRETCH_NUM_UNIFORMS ||
             !lp_linear_init_stretch(&samp[i], &state->linear.samp,
                                     &state->linear.tex,
                                     x, y, width, height, oow,
                                     a0[input], dadx[input], dady[input],
                                     uniforms->f, rgba_order)) {
            if (LP_DEBUG & DEBUG_LINEAR2)
               debug_printf("  -- init_stretch(%d) failed\n", i);
            goto fail;
         }
      } else if (!lp_linear_init_sampler(&samp[i], tex_info,
                  handles ? &state->linear.samp :
                  lp_fs_variant_key_sampler_idx(&variant->key, samp_unit),
                  handles ? &state->linear.tex :
                  &state->jit_resources.textures[tex_unit],
                  x, y, width, height, a0, dadx, dady, rgba_order,
                  handles,
                  handles && variant->shader->linear_subset >= 0 ?
                  a0[variant->shader->linear_subset + 1] : NULL)) {
         if (LP_DEBUG & DEBUG_LINEAR2)
            debug_printf("  -- init_sampler(%d) failed\n", i);
         goto fail;
      }

      jit.tex[i] = &samp[i].base;
   }

   struct lp_linear_tint tint;
   if (handles && variant->shader->linear_tint >= 0) {
      const int input = variant->shader->linear_tint;
      float c[4];
      const unsigned comps = variant->shader->linear_coverage ? 1 : 4;
      memcpy(c, a0[input + 1], sizeof c);
      if (variant->shader->inputs[input].interp != LP_INTERP_CONSTANT) {
         for (unsigned i = 0; i < comps; i++) {
            /* Not a constant color?  (NaN isn't either.) */
            if (!(dadx[input + 1][i] == 0.0f && dady[input + 1][i] == 0.0f))
               goto fail;
            c[i] *= oow;
         }
      }
      if (variant->shader->linear_coverage)
         c[1] = c[2] = c[3] = c[0];
      if (c[0] != 1.0f || c[1] != 1.0f || c[2] != 1.0f || c[3] != 1.0f) {
         if (!lp_linear_init_tint(&tint, jit.tex[0], width, c, rgba_order,
                                  variant->shader->linear_mask)) {
            if (LP_DEBUG & DEBUG_LINEAR2)
               debug_printf("  -- tint out of range\n");
            goto fail;
         }
         jit.tex[0] = &tint.base;
      }
   }

   if (handles && variant->shader->linear_filter) {
      const struct lp_jit_buffer *uniforms =
         &state->jit_resources.constants[0];

      if (uniforms->num_elements < LP_FILTER_NUM_UNIFORMS ||
          !lp_linear_init_filter(&tint, jit.tex[0], width, uniforms->f,
                                 rgba_order)) {
         if (LP_DEBUG & DEBUG_LINEAR2)
            debug_printf("  -- init_filter failed\n");
         goto fail;
      }
      jit.tex[0] = &tint.base;
   }

   /* A 1:1 copy that replaces what is there? */
   if (handles && variant->opaque && !key->alpha.enabled &&
       key->blend.rt[0].colormask == 0xf &&
       (key->cbuf_format[0] == PIPE_FORMAT_R8G8B8A8_UNORM ||
        key->cbuf_format[0] == PIPE_FORMAT_B8G8R8A8_UNORM)) {
      uint8_t *dst = color + x * 4 + y * stride;
      unsigned src_stride;
      const uint8_t *src = lp_linear_get_rows(jit.tex[0], &samp[0],
                                              &src_stride);
      if (src) {
         copy_rows(dst, stride, src, src_stride, width * 4, height);
         return true;
      }
   }

#ifdef LINEAR_OVER
   if (handles && is_over(key)) {
      const bool avx2 = util_get_cpu_caps()->has_avx2;
      uint8_t *dst = color + x * 4 + y * stride;

      for (unsigned iy = 0; iy < height; iy++, dst += stride)
         over_row((uint32_t *)dst, jit.tex[0]->fetch(jit.tex[0]), width,
                  avx2);
      return true;
   }
#endif

   /* JIT function already does blending */
   jit.color0 = color + x * 4 + y * stride;
   lp_jit_linear_llvm_func jit_func = variant->jit_linear_llvm;

   for (unsigned iy = 0; iy < height; iy++) {
      jit_func(&jit, 0, 0, width);  // x=0, y=0
      jit.color0 += stride;
   }

   return true;

fail:
   /* Visually distinguish this from other fallbacks:
    */
   if (LP_DEBUG & DEBUG_LINEAR) {
      return linear_fallback(state, x, y, width, height, color, stride);
   }

   return false;
}


static void
check_linear_interp_mask_a(struct lp_fragment_shader_variant *variant)
{
   const struct lp_tgsi_info *info = &variant->shader->info;
   struct lp_jit_linear_context jit;

   struct lp_linear_sampler samp[LP_MAX_LINEAR_TEXTURES];
   struct lp_linear_interp interp[LP_MAX_LINEAR_INPUTS];
   uint8_t constants[LP_MAX_LINEAR_CONSTANTS][4];
   alignas(16) uint8_t color0[TILE_SIZE*4];

   const int nr_inputs = info->base.file_max[TGSI_FILE_INPUT]+1;
   const int nr_tex = info->num_texs;

   LP_DBG(DEBUG_RAST, "%s\n", __func__);

   jit.constants = (const uint8_t (*)[4])constants;

   for (int i = 0; i < nr_tex; i++) {
      lp_linear_init_noop_sampler(&samp[i]);
      jit.tex[i] = &samp[i].base;
   }

   for (int i = 0; i < nr_inputs; i++) {
      lp_linear_init_noop_interp(&interp[i]);
      jit.inputs[i] = &interp[i].base;
   }

   jit.color0 = color0;

   (void)variant->jit_linear_llvm(&jit, 0, 0, 0);

   /* Find out which interpolators were called, and store this as a
    * mask:
    */
   for (int i = 0; i < nr_inputs; i++) {
      variant->linear_input_mask |= (interp[i].row[0] << i);
   }
}


/* Until the above is working, look at texture information and guess
 * that any input used as a texture coordinate is not used for
 * anything else.
 */
static void
check_linear_interp_mask_b(struct lp_fragment_shader_variant *variant)
{
   const struct lp_tgsi_info *info = &variant->shader->info;
   int nr_inputs = info->base.file_max[TGSI_FILE_INPUT]+1;
   int nr_tex = info->num_texs;
   unsigned tex_mask = 0;
   int i;

   LP_DBG(DEBUG_RAST, "%s\n", __func__);

   for (i = 0; i < nr_tex; i++) {
      const struct lp_tgsi_texture_info *tex_info = &info->tex[i];
      const struct lp_tgsi_channel_info *schan = &tex_info->coord[0];
      const struct lp_tgsi_channel_info *tchan = &tex_info->coord[1];
      tex_mask |= 1 << schan->u.index;
      tex_mask |= 1 << tchan->u.index;
   }

   variant->linear_input_mask = ((1 << nr_inputs) - 1) & ~tex_mask;
}


void
lp_linear_check_variant(struct lp_fragment_shader_variant *variant,
                        const struct lp_fragment_shader_variant_jit *jit)
{
   const struct lp_fragment_shader_variant_key *key = &variant->key;
   const struct lp_fragment_shader *shader = variant->shader;
   const struct lp_tgsi_info *info = &shader->info;

   if (info->base.file_max[TGSI_FILE_CONSTANT] >= LP_MAX_LINEAR_CONSTANTS ||
       info->base.file_max[TGSI_FILE_INPUT] >= LP_MAX_LINEAR_INPUTS) {
      if (LP_DEBUG & DEBUG_LINEAR)
         debug_printf("  -- too many inputs/constants\n");
      goto fail;
   }

   /* If we have a fastpath which implements the entire variant, use
    * that.
    */
   if (lp_linear_check_fastpath(variant)) {
      return;
   }

   /* Otherwise, can we build up a spanline-based linear path for this
    * variant?
    */

   /* Check static sampler state.  (For texture handles the analysis checked
    * the texcoord, and setup checks the sampler on every draw.)
    */
   for (unsigned i = 0; !shader->is_handle_copy && i < info->num_texs; i++) {
      const struct lp_tgsi_texture_info *tex_info = &info->tex[i];
      const unsigned unit = tex_info->sampler_unit;

      /* XXX: Relax this once setup premultiplies by oow:
       */
      const unsigned coord = tex_info->coord[0].u.index;
      if (info->base.input_interpolate[coord] != TGSI_INTERPOLATE_PERSPECTIVE) {
         if (LP_DEBUG & DEBUG_LINEAR)
            debug_printf(" -- samp[%d]: texcoord not perspective\n", i);
         goto fail;
      }

      struct lp_sampler_static_state *samp =
         lp_fs_variant_key_sampler_idx(key, unit);
      if (!lp_linear_check_sampler(samp, tex_info, false)) {
         if (LP_DEBUG & DEBUG_LINEAR)
            debug_printf(" -- samp[%d]: check_sampler failed\n", i);
         goto fail;
      }
   }

   /* Check shader.  May not have been jitted.
    */
   if (jit->linear_function == NULL) {
      if (LP_DEBUG & DEBUG_LINEAR)
         debug_printf("  -- no linear shader\n");
      goto fail;
   }

   /* Hook in the catchall shader runner:
    */
   variant->jit_linear = lp_fs_linear_run;

   /* Figure out which inputs we don't need to interpolate (because
    * they are only used as texture coordinates).  This is important
    * as we can cope with texture coordinates which exceed 1.0, but
    * cannot do so for regular inputs.
    */
   if (1)
      check_linear_interp_mask_a(variant);
   else
      check_linear_interp_mask_b(variant);


   if (0) {
      lp_debug_fs_variant(variant);
      debug_printf("linear input mask: 0x%x\n", variant->linear_input_mask);
   }

   return;

fail:
   if (LP_DEBUG & DEBUG_LINEAR) {
      lp_debug_fs_variant(variant);
      debug_printf("    ----> no linear path for this variant\n");
   }
}


#else
void
lp_linear_check_variant(struct lp_fragment_shader_variant *variant,
                        const struct lp_fragment_shader_variant_jit *jit)
{
}
#endif
