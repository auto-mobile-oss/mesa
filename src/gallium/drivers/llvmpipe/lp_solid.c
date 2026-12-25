/*
 * Copyright 2026 The simee authors
 * SPDX-License-Identifier: MIT
 */

/*
 * Solid primitives.
 *
 * A fragment shader that computes its color from its inputs and uniforms
 * alone gives every pixel of a primitive the same color when none of the
 * inputs has a gradient.  2D renderers draw a lot of that: Skia draws the
 * inside of a rounded rectangle with the shader that antialiases its edges,
 * and with the edge distance the same at every vertex.
 *
 * Run such a shader on one 4x4 block at setup, and let the rasterizer fill
 * or blend that color, instead of running it on each block of the primitive.
 * The arithmetic is the shader's own, so the pixels are the same.
 */

#include "util/u_math.h"
#include "util/u_memory.h"
#include "util/u_sse.h"

#include "nir.h"

#include "lp_debug.h"
#include "lp_rast.h"
#include "lp_rast_priv.h"
#include "lp_scene.h"
#include "lp_setup_context.h"
#include "lp_solid.h"
#include "lp_state_fs.h"
#include "lp_state_setup.h"


static bool
instr_is_solid(const nir_instr *instr)
{
   switch (instr->type) {
   case nir_instr_type_alu:
   case nir_instr_type_load_const:
   case nir_instr_type_undef:
      return true;
   case nir_instr_type_deref:
      return nir_instr_as_deref(instr)->deref_type == nir_deref_type_var;
   case nir_instr_type_intrinsic: {
      const nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
      switch (intrin->intrinsic) {
      case nir_intrinsic_load_deref: {
         const nir_variable *var = nir_intrinsic_get_var(intrin, 0);
         return var && var->data.mode == nir_var_shader_in &&
                var->data.location >= VARYING_SLOT_VAR0;
      }
      case nir_intrinsic_store_deref: {
         const nir_variable *var = nir_intrinsic_get_var(intrin, 0);
         return var && var->data.mode == nir_var_shader_out &&
                var->data.location == FRAG_RESULT_DATA0;
      }
      case nir_intrinsic_load_ubo:
      case nir_intrinsic_ddx:
      case nir_intrinsic_ddx_coarse:
      case nir_intrinsic_ddx_fine:
      case nir_intrinsic_ddy:
      case nir_intrinsic_ddy_coarse:
      case nir_intrinsic_ddy_fine:
      case nir_intrinsic_decl_reg:
      case nir_intrinsic_load_reg:
      case nir_intrinsic_store_reg:
         return true;
      default:
         return false;
      }
   }
   default:
      return false;
   }
}


/*
 * Does the color depend on nothing but interpolated inputs and uniforms?
 */
bool
lp_solid_check_shader(nir_shader *nir)
{
   if (nir->info.stage != MESA_SHADER_FRAGMENT ||
       nir->info.outputs_written != BITFIELD64_BIT(FRAG_RESULT_DATA0) ||
       nir->info.fs.uses_discard ||
       nir->info.fs.uses_fbfetch_output ||
       nir->info.fs.color_is_dual_source ||
       nir->info.fs.uses_sample_shading ||
       nir->info.writes_memory)
      return false;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (!instr_is_solid(instr))
               return false;
         }
      }
   }
   return true;
}


/*
 * Can solid_blend() do this variant's output merging?
 */
bool
lp_solid_check_variant(const struct lp_fragment_shader_variant_key *key)
{
   const struct pipe_rt_blend_state *rt = &key->blend.rt[0];

   return key->nr_cbufs == 1 &&
          (key->cbuf_format[0] == PIPE_FORMAT_R8G8B8A8_UNORM ||
           key->cbuf_format[0] == PIPE_FORMAT_B8G8R8A8_UNORM) &&
          key->cbuf_nr_samples[0] <= 1 &&
          key->zsbuf_format == PIPE_FORMAT_NONE &&
          !key->occlusion_count &&
          !key->blend.logicop_enable && !key->blend.advanced_blend_func &&
          !key->blend.alpha_to_one &&
          (!rt->blend_enable ||
           (rt->rgb_func == PIPE_BLEND_ADD &&
            rt->rgb_src_factor == PIPE_BLENDFACTOR_ONE &&
            rt->rgb_dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA &&
            rt->alpha_func == PIPE_BLEND_ADD &&
            rt->alpha_src_factor == PIPE_BLENDFACTOR_ONE &&
            rt->alpha_dst_factor == PIPE_BLENDFACTOR_INV_SRC_ALPHA));
}


/*
 * Call after the coefficients and the raster state are in inputs: decides
 * whether the primitive is solid, and if so finds its color.
 */
void
lp_setup_solid(const struct lp_setup_context *setup,
               struct lp_rast_shader_inputs *inputs,
               const struct u_rect *box)
{
   const struct lp_fragment_shader_variant *variant =
      setup->fs.current.variant;
   const struct lp_setup_variant_key *key = &setup->setup.variant->key;
   const struct lp_scene *scene = setup->scene;

   inputs->solid = LP_SOLID_NO;

   /* On less than a few blocks there is nothing to win. */
   if (!variant->solid ||
       (box->x1 - box->x0 + 1) * (box->y1 - box->y0 + 1) < 64 ||
       scene->fb_max_samples > 1 ||
       scene->had_queries || setup->active_binned_queries ||
       (LP_PERF & PERF_NO_SOLID))
      return;

   const float (*a0)[4] = (const float (*)[4])GET_A0(inputs);
   const float (*dadx)[4] = (const float (*)[4])GET_DADX(inputs);
   const float (*dady)[4] = (const float (*)[4])GET_DADY(inputs);

   if (dadx[0][3] != 0.0f || dady[0][3] != 0.0f)
      return;

   for (unsigned i = 0; i < key->num_inputs; i++) {
      switch (key->inputs[i].interp) {
      case LP_INTERP_CONSTANT:
         continue;
      case LP_INTERP_LINEAR:
      case LP_INTERP_PERSPECTIVE:
         break;
      default:
         return;
      }
      u_foreach_bit(c, key->inputs[i].usage_mask) {
         if (!(dadx[i + 1][c] == 0.0f && dady[i + 1][c] == 0.0f))
            return;
      }
   }

   /* Blending over zeros leaves the shader's color, as converted to 8 bits
    * for the blending: 0 * anything is 0.
    */
   const struct lp_rast_state *state = setup->fs.stored;
   alignas(64) uint32_t block[4][4] = {{0}};
   uint8_t *color[PIPE_MAX_COLOR_BUFS] = { (uint8_t *)block };
   unsigned stride[PIPE_MAX_COLOR_BUFS] = { sizeof block[0] };
   unsigned sample_stride[PIPE_MAX_COLOR_BUFS] = { 0 };
   struct lp_jit_thread_data thread_data = {0};
   lp_rast_task_init_thread_data(&thread_data, inputs);

   /* As in the rasterizer's threads. */
   const unsigned fpstate = util_fpstate_get();
   util_fpstate_set_denorms_to_zero(fpstate);

   variant->jit_function[RAST_WHOLE](&state->jit_context,
                                     &state->jit_resources,
                                     0, 0,
                                     inputs->frontfacing,
                                     a0, dadx, dady,
                                     color, NULL,
                                     0xffff, 0,
                                     &thread_data,
                                     stride, 0, sample_stride, 0);

   util_fpstate_set(fpstate);

   for (unsigned i = 1; i < 16; i++) {
      if (block[i / 4][i % 4] != block[0][0])
         return;
   }

   memcpy(inputs->solid_color, &block[0][0], 4);
   inputs->solid = variant->opaque || inputs->solid_color[3] == 0xff ?
      LP_SOLID_FILL : LP_SOLID_BLEND;
}


/* src + dst * (1 - src alpha), as lp_build_mul_norm() rounds it. */
static inline uint8_t
blend_channel(uint8_t src, uint8_t dst, unsigned inv_alpha)
{
   unsigned t = dst * inv_alpha + 0x80;
   t = src + ((t + (t >> 8)) >> 8);
   return MIN2(t, 0xff);
}


static void
solid_blend(uint8_t *restrict dst, unsigned stride,
            unsigned width, unsigned height, const uint8_t src[4])
{
   const unsigned inv_alpha = 0xff - src[3];

#if UTIL_SSE2_INTRINSICS
   int32_t src32;
   memcpy(&src32, src, 4);
   const __m128i s = _mm_set1_epi32(src32);
   const __m128i ia = _mm_set1_epi16(inv_alpha);
   const __m128i half = _mm_set1_epi16(0x80);
   const __m128i zero = _mm_setzero_si128();
#endif

   for (unsigned y = 0; y < height; y++, dst += stride) {
      unsigned x = 0;
#if UTIL_SSE2_INTRINSICS
      for (; x + 4 <= width; x += 4) {
         const __m128i d = _mm_loadu_si128((const __m128i *)(dst + x * 4));
         __m128i lo = _mm_unpacklo_epi8(d, zero);
         __m128i hi = _mm_unpackhi_epi8(d, zero);
         lo = _mm_add_epi16(_mm_mullo_epi16(lo, ia), half);
         hi = _mm_add_epi16(_mm_mullo_epi16(hi, ia), half);
         lo = _mm_srli_epi16(_mm_add_epi16(lo, _mm_srli_epi16(lo, 8)), 8);
         hi = _mm_srli_epi16(_mm_add_epi16(hi, _mm_srli_epi16(hi, 8)), 8);
         _mm_storeu_si128((__m128i *)(dst + x * 4),
                          _mm_adds_epu8(_mm_packus_epi16(lo, hi), s));
      }
#endif
      for (; x < width; x++) {
         for (unsigned c = 0; c < 4; c++)
            dst[x * 4 + c] = blend_channel(src[c], dst[x * 4 + c], inv_alpha);
      }
   }
}


static void
solid_fill(uint8_t *dst, unsigned stride,
           unsigned width, unsigned height, const uint8_t src[4])
{
   uint32_t src32;
   memcpy(&src32, src, 4);

   for (unsigned y = 0; y < height; y++, dst += stride) {
      uint32_t *restrict row = (uint32_t *)dst;
      for (unsigned x = 0; x < width; x++)
         row[x] = src32;
   }
}


static inline uint8_t *
solid_dst(struct lp_rasterizer_task *task,
          const struct lp_rast_shader_inputs *inputs,
          unsigned x, unsigned y, unsigned *stride)
{
   *stride = task->scene->cbufs[0].stride;
   return lp_rast_get_color_block_pointer(task, 0, x & ~3, y & ~3,
                                          inputs->layer, inputs->view_index) +
          (y & 3) * *stride + (x & 3) * 4;
}


/*
 * Draw a solid primitive on a rectangle of the task's tile, in window
 * coordinates.  Clips it to the part of the tile that has pixels.
 */
void
lp_rast_solid_rect(struct lp_rasterizer_task *task,
                   const struct lp_rast_shader_inputs *inputs,
                   unsigned x, unsigned y,
                   unsigned width, unsigned height)
{
   /* Memory comes in whole 4x4 blocks, and the shader draws them whole. */
   const unsigned x1 = MIN2(x + width, task->x + align(task->width, 4));
   const unsigned y1 = MIN2(y + height, task->y + align(task->height, 4));
   if (x >= x1 || y >= y1)
      return;

   unsigned stride;
   uint8_t *dst = solid_dst(task, inputs, x, y, &stride);

   if (inputs->solid == LP_SOLID_FILL)
      solid_fill(dst, stride, x1 - x, y1 - y, inputs->solid_color);
   else
      solid_blend(dst, stride, x1 - x, y1 - y, inputs->solid_color);
}


/*
 * Draw a solid primitive on the pixels of a 4x4 block that are in mask.
 */
void
lp_rast_solid_mask(struct lp_rasterizer_task *task,
                   const struct lp_rast_shader_inputs *inputs,
                   unsigned x, unsigned y, unsigned mask)
{
   unsigned stride;
   uint8_t *dst = solid_dst(task, inputs, x, y, &stride);
   const uint8_t *src = inputs->solid_color;
   const unsigned inv_alpha =
      inputs->solid == LP_SOLID_FILL ? 0 : 0xff - src[3];

   u_foreach_bit(i, mask & 0xffff) {
      uint8_t *pixel = dst + (i / 4) * stride + (i % 4) * 4;
      for (unsigned c = 0; c < 4; c++)
         pixel[c] = blend_channel(src[c], pixel[c], inv_alpha);
   }
}
