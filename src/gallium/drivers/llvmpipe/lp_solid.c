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
 *
 * Where the edge distance does vary, as in the corners and along the sides,
 * the shader's coverage is still 1 from a pixel inside the edge on.  That
 * "core" of the primitive is one color too.  lp_solid_find_core_input() knows
 * the shader of Skia's circular corners, and the rasterizer fills or blends
 * the 4x4 blocks that are all core, and runs the shader on the others.
 */

#include <math.h>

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
#include "util/log.h"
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


/* Is s the other operand of a two-operand instruction op with a constant? */
static bool
match_const_alu(nir_scalar s, nir_op op, float value, nir_scalar *other)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != op)
      return false;
   for (unsigned i = 0; i < 2; i++) {
      nir_scalar c = nir_scalar_chase_alu_src(s, i);
      if (nir_scalar_is_const(c) && c.def->bit_size == 32 &&
          nir_scalar_as_float(c) == value) {
         *other = nir_scalar_chase_alu_src(s, 1 - i);
         return true;
      }
   }
   return false;
}


/* The input that s is channel comp of, or NULL. */
static const nir_variable *
match_input(nir_scalar s, unsigned comp)
{
   nir_instr *instr = nir_def_instr(s.def);
   if (s.comp != comp || instr->type != nir_instr_type_intrinsic)
      return NULL;
   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   if (intrin->intrinsic != nir_intrinsic_load_deref)
      return NULL;
   const nir_variable *var = nir_intrinsic_get_var(intrin, 0);
   return var && var->data.mode == nir_var_shader_in &&
          var->data.location_frac == 0 ? var : NULL;
}


/* The input that s is the square of channel comp of, or NULL. */
static const nir_variable *
match_square(nir_scalar s, unsigned comp)
{
   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
      return NULL;
   const nir_variable *var = match_input(nir_scalar_chase_alu_src(s, 0), comp);
   return var && var == match_input(nir_scalar_chase_alu_src(s, 1), comp) ?
      var : NULL;
}


/* The input e when s is clamp(e.z * (1 - length(e.xy)), 0, 1), or NULL. */
static const nir_variable *
match_circle_coverage(nir_scalar s)
{
   nir_scalar product, len;

   if (!match_const_alu(s, nir_op_fmin, 1.0f, &s) ||
       !match_const_alu(s, nir_op_fmax, 0.0f, &product) ||
       !nir_scalar_is_alu(product) ||
       nir_scalar_alu_op(product) != nir_op_fmul)
      return NULL;

   for (unsigned i = 0; i < 2; i++) {
      const nir_variable *edge =
         match_input(nir_scalar_chase_alu_src(product, i), 2);
      if (!edge ||
          !match_const_alu(nir_scalar_chase_alu_src(product, 1 - i),
                           nir_op_fadd, 1.0f, &len) ||
          !nir_scalar_is_alu(len) || nir_scalar_alu_op(len) != nir_op_fneg)
         continue;
      len = nir_scalar_chase_alu_src(len, 0);
      if (!nir_scalar_is_alu(len) || nir_scalar_alu_op(len) != nir_op_fsqrt)
         continue;
      nir_scalar sum = nir_scalar_chase_alu_src(len, 0);
      if (!nir_scalar_is_alu(sum) || nir_scalar_alu_op(sum) != nir_op_fadd)
         continue;
      for (unsigned j = 0; j < 2; j++) {
         if (match_square(nir_scalar_chase_alu_src(sum, j), 0) == edge &&
             match_square(nir_scalar_chase_alu_src(sum, 1 - j), 1) == edge)
            return edge;
      }
   }
   return NULL;
}


/*
 * For a shader that lp_solid_check_shader() accepts: when its color is
 * color * clamp(edge.z * (1 - length(edge.xy)), 0, 1) of two inputs, which
 * input is edge?  Otherwise -1.
 */
int
lp_solid_find_core_input(nir_shader *nir)
{
   nir_intrinsic_instr *store = NULL;

   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_store_deref)
               continue;
            if (store)
               return -1;
            store = intrin;
         }
      }
   }
   if (!store || store->src[1].ssa->num_components != 4 ||
       store->src[1].ssa->bit_size != 32 ||
       nir_intrinsic_write_mask(store) != 0xf)
      return -1;

   const nir_variable *edge = NULL;
   for (unsigned c = 0; c < 4; c++) {
      nir_scalar s = nir_scalar_resolved(store->src[1].ssa, c);
      if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
         return -1;
      const nir_variable *e = NULL;
      for (unsigned i = 0; i < 2 && !e; i++) {
         const nir_variable *color =
            match_input(nir_scalar_chase_alu_src(s, i), c);
         e = match_circle_coverage(nir_scalar_chase_alu_src(s, 1 - i));
         if (!color || color == e)
            e = NULL;
      }
      if (!e || (edge && e != edge))
         return -1;
      edge = e;
   }
   return edge->data.driver_location < INT8_MAX ?
      (int)edge->data.driver_location : -1;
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


/* PROBE, never to merge: the covered boxes' area by variant, in the log. */
static struct { const void *v; uint64_t area; unsigned prims; char what[200]; } probe_t[256];
static uint64_t probe_total, probe_zs, probe_perm;
static unsigned probe_n, probe_calls;

static void
probe_area(const struct lp_setup_context *setup, const struct u_rect *box)
{
   const struct lp_fragment_shader_variant *v = setup->fs.current.variant;
   const struct lp_scene *scene = setup->scene;
   const int x0 = MAX2(box->x0, 0), y0 = MAX2(box->y0, 0);
   const int x1 = MIN2(box->x1, (int)scene->fb.width - 1), y1 = MIN2(box->y1, (int)scene->fb.height - 1);
   if (x1 < x0 || y1 < y0)
      return;
   const uint64_t area = (uint64_t)(x1 - x0 + 1) * (y1 - y0 + 1);
   unsigned i = 0;
   while (i < probe_n && probe_t[i].v != v)
      i++;
   if (i == ARRAY_SIZE(probe_t))
      return;
   if (i == probe_n) {
      const struct lp_fragment_shader_variant_key *k = &v->key;
      probe_n++;
      probe_t[i].v = v;
      snprintf(probe_t[i].what, sizeof probe_t[i].what,
               "fs%u kind %d solid %d opaque %d linear %d blit %d cb %d zs %d z %d s %d blend %d f %d/%d smp %u ms %u fbzs %d q %d perm %d",
               v->shader->no, v->shader->kind, v->solid, v->opaque, v->jit_linear != NULL, v->blit,
               k->cbuf_format[0], k->zsbuf_format, k->depth.enabled, k->stencil[0].enabled,
               k->blend.rt[0].blend_enable, k->blend.rt[0].rgb_src_factor, k->blend.rt[0].rgb_dst_factor,
               k->nr_samplers, scene->fb_max_samples, scene->fb.zsbuf.texture != NULL,
               scene->had_queries || setup->active_binned_queries, scene->permit_linear_rasterizer);
   }
   probe_t[i].area += area;
   probe_t[i].prims++;
   probe_total += area;
   probe_zs += scene->fb.zsbuf.texture ? area : 0;
   probe_perm += scene->permit_linear_rasterizer ? area : 0;
   if (++probe_calls % 4000 == 0) {
      mesa_logi("PROBE total %llu zs %llu perm %llu", (unsigned long long)probe_total,
                (unsigned long long)probe_zs, (unsigned long long)probe_perm);
      for (i = 0; i < probe_n; i++) {
         if (probe_t[i].area * 100 > probe_total)
            mesa_logi("PROBE %4.1f%% prims %u %s", 100.0 * probe_t[i].area / probe_total, probe_t[i].prims, probe_t[i].what);
      }
   }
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
   inputs->core = LP_SOLID_NO;
   inputs->edge = false;

   probe_area(setup, box);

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

   const int core_input = setup->fs.current.variant->shader->core_input;
   bool core = false;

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
         if (!(dadx[i + 1][c] == 0.0f && dady[i + 1][c] == 0.0f)) {
            if ((int)i != core_input || c == 2)
               return;
            core = true;
         }
      }
   }

   /* The core's color is the shader's at the center of the circle. */
   alignas(16) float core_a0[PIPE_MAX_SHADER_INPUTS + 1][4];
   alignas(16) static const float zeros[PIPE_MAX_SHADER_INPUTS + 1][4];
   float core_limit = 0.0f;
   if (core) {
      /* Coverage is 1 where length <= 1 - 1 / radius.  The margin is for
       * the rounding of the shader's arithmetic, which is far smaller, and
       * w is 1 as is_core() does not divide by it.
       */
      const float radius = a0[core_input + 1][2];
      if (!(radius > 2.0f && radius < 4096.0f) || a0[0][3] != 1.0f)
         return;
      /* The interpolation's rounding grows with the gradient.  Skia's edge
       * distance changes by 1 / radius a pixel.
       */
      for (unsigned c = 0; c < 2; c++) {
         if (!(radius * (fabsf(dadx[core_input + 1][c]) +
                         fabsf(dady[core_input + 1][c])) < 8.0f))
            return;
      }
      core_limit = 1.0f - (1.0f + 1.0f / 64) / radius;
      core_limit *= core_limit;

      memcpy(core_a0, a0, (key->num_inputs + 1) * sizeof core_a0[0]);
      core_a0[core_input + 1][0] = 0.0f;
      core_a0[core_input + 1][1] = 0.0f;
      a0 = (const float (*)[4])core_a0;
      dadx = zeros;
      dady = zeros;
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
   const enum lp_solid solid =
      variant->opaque || inputs->solid_color[3] == 0xff ?
      LP_SOLID_FILL : LP_SOLID_BLEND;
   if (core) {
      inputs->core = solid;
      inputs->core_attr = core_input + 1;
      inputs->core_limit = core_limit;
      /* The two inputs are the edge distance and the color. */
      inputs->edge = UTIL_SSE2_INTRINSICS && key->num_inputs == 2;
   } else {
      inputs->solid = solid;
   }
}


static inline bool
is_fill(const struct lp_rast_shader_inputs *inputs)
{
   /* At most one of them is set. */
   return inputs->solid == LP_SOLID_FILL || inputs->core == LP_SOLID_FILL;
}


/* src + dst * (1 - src alpha), as lp_build_mul_norm() rounds it. */
static inline uint8_t
blend_channel(uint8_t src, uint8_t dst, unsigned inv_alpha)
{
   unsigned t = dst * inv_alpha + 0x80;
   t = src + ((t + (t >> 8)) >> 8);
   return MIN2(t, 0xff);
}


#if UTIL_SSE2_INTRINSICS
/* blend_channel() on 4 pixels, with an inv_alpha for each channel. */
static ALWAYS_INLINE __m128i
blend4_each(__m128i src, __m128i dst,
            __m128i inv_alpha_lo, __m128i inv_alpha_hi)
{
   const __m128i half = _mm_set1_epi16(0x80);
   const __m128i zero = _mm_setzero_si128();
   __m128i lo = _mm_unpacklo_epi8(dst, zero);
   __m128i hi = _mm_unpackhi_epi8(dst, zero);
   lo = _mm_add_epi16(_mm_mullo_epi16(lo, inv_alpha_lo), half);
   hi = _mm_add_epi16(_mm_mullo_epi16(hi, inv_alpha_hi), half);
   lo = _mm_srli_epi16(_mm_add_epi16(lo, _mm_srli_epi16(lo, 8)), 8);
   hi = _mm_srli_epi16(_mm_add_epi16(hi, _mm_srli_epi16(hi, 8)), 8);
   return _mm_adds_epu8(_mm_packus_epi16(lo, hi), src);
}


static ALWAYS_INLINE __m128i
blend4(__m128i src, __m128i dst, __m128i inv_alpha)
{
   return blend4_each(src, dst, inv_alpha, inv_alpha);
}


/* The pixels of a row whose bits are set in the low 4 bits of mask. */
static ALWAYS_INLINE __m128i
row_mask(unsigned mask)
{
   const __m128i bits = _mm_setr_epi32(1, 2, 4, 8);
   return _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi32(mask), bits), bits);
}


static ALWAYS_INLINE __m128i
select4(__m128i mask, __m128i a, __m128i b)
{
   return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b));
}
#endif


/* The rows of a tile are far apart, so the hardware does not prefetch them:
 * ask for the one this many rows down.
 */
#define PREFETCH_ROWS 4

static inline void
prefetch_row(const uint8_t *row, unsigned bytes)
{
#if defined(__GNUC__)
   for (unsigned i = 0; i < bytes; i += 64)
      __builtin_prefetch(row + i, 1);
#endif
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
#endif

   for (unsigned y = 0; y < height; y++, dst += stride) {
      unsigned x = 0;
      if (y + PREFETCH_ROWS < height)
         prefetch_row(dst + (size_t)PREFETCH_ROWS * stride, width * 4);
#if UTIL_SSE2_INTRINSICS
      for (; x + 4 <= width; x += 4) {
         const __m128i d = _mm_loadu_si128((const __m128i *)(dst + x * 4));
         _mm_storeu_si128((__m128i *)(dst + x * 4), blend4(s, d, ia));
      }
#endif
      for (; x < width; x++) {
         for (unsigned c = 0; c < 4; c++)
            dst[x * 4 + c] = blend_channel(src[c], dst[x * 4 + c], inv_alpha);
      }
   }
}


/*
 * Fill a rectangle with one 32-bit pixel.
 */
void
lp_fill_rows(uint8_t *dst, unsigned stride,
             unsigned width, unsigned height, uint32_t pixel)
{
#if UTIL_SSE2_INTRINSICS
   const __m128i p = _mm_set1_epi32(pixel);
#endif

   for (unsigned y = 0; y < height; y++, dst += stride) {
      uint32_t *restrict row = (uint32_t *)dst;
      unsigned x = 0;

      if (y + PREFETCH_ROWS < height)
         prefetch_row(dst + (size_t)PREFETCH_ROWS * stride, width * 4);
#if UTIL_SSE2_INTRINSICS
      for (; x + 4 <= width; x += 4)
         _mm_storeu_si128((__m128i *)&row[x], p);
#endif
      for (; x < width; x++)
         row[x] = pixel;
   }
}


static void
solid_fill(uint8_t *dst, unsigned stride,
           unsigned width, unsigned height, const uint8_t src[4])
{
   uint32_t src32;
   memcpy(&src32, src, 4);
   lp_fill_rows(dst, stride, width, height, src32);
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

   if (is_fill(inputs))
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
      is_fill(inputs) ? 0 : 0xff - src[3];

#if UTIL_SSE2_INTRINSICS
   int32_t src32;
   memcpy(&src32, src, 4);
   const __m128i s = _mm_set1_epi32(src32);
   const __m128i ia = _mm_set1_epi16(inv_alpha);

   /* The pixels that are not in the mask are stored as they were: no other
    * thread draws on this tile.
    */
   for (mask &= 0xffff; mask; mask >>= 4, dst += stride) {
      if (!(mask & 0xf))
         continue;
      const __m128i d = _mm_loadu_si128((const __m128i *)dst);
      _mm_storeu_si128((__m128i *)dst,
                       select4(row_mask(mask), blend4(s, d, ia), d));
   }
#else
   u_foreach_bit(i, mask & 0xffff) {
      uint8_t *pixel = dst + (i / 4) * stride + (i % 4) * 4;
      for (unsigned c = 0; c < 4; c++)
         pixel[c] = blend_channel(src[c], pixel[c], inv_alpha);
   }
#endif
}


/*
 * Is every pixel of a rectangle in the core of a primitive that has one?
 */
bool
lp_rast_is_core(const struct lp_rast_shader_inputs *inputs,
                unsigned x, unsigned y,
                unsigned width, unsigned height)
{
   const float *a0 = GET_A0(inputs)[inputs->core_attr];
   const float *dadx = GET_DADX(inputs)[inputs->core_attr];
   const float *dady = GET_DADY(inputs)[inputs->core_attr];
   const float w = width * 0.5f, h = height * 0.5f;
   float sum = 0.0f;

   /* The furthest from 0 that each channel gets on the rectangle, with its
    * border, so it does not matter where in a pixel the shader samples.
    */
   for (unsigned c = 0; c < 2; c++) {
      const float middle = a0[c] + dadx[c] * (x + w) + dady[c] * (y + h);
      const float most =
         fabsf(middle) + fabsf(dadx[c]) * w + fabsf(dady[c]) * h;
      sum += most * most;
   }
   return sum <= inputs->core_limit;
}


/*
 * For a primitive with a core and inputs->edge: draw the pixels of a 4x4
 * block that are in mask, with the color times the shader's coverage,
 * clamp(edge.z * (1 - length(edge.xy)), 0, 1).
 */
void
lp_rast_edge_mask(struct lp_rasterizer_task *task,
                  const struct lp_rast_shader_inputs *inputs,
                  unsigned x, unsigned y, unsigned mask)
{
#if UTIL_SSE2_INTRINSICS
   /* The rasterizer may produce blocks outside the memory. */
   if ((x % TILE_SIZE) >= task->width || (y % TILE_SIZE) >= task->height)
      return;

   const struct lp_fragment_shader_variant_key *key =
      &task->state->variant->key;
   const bool blend = key->blend.rt[0].blend_enable;
   const bool bgra = key->cbuf_format[0] == PIPE_FORMAT_B8G8R8A8_UNORM;
   const unsigned attr = inputs->core_attr;
   const float *a0 = GET_A0(inputs)[attr];
   const float *dadx = GET_DADX(inputs)[attr];
   const float *dady = GET_DADY(inputs)[attr];
   const float *color = GET_A0(inputs)[3 - attr];

   const __m128 zero = _mm_setzero_ps(), one = _mm_set1_ps(1.0f);
   const __m128 scale = _mm_set1_ps(255.0f);
   const __m128 radius = _mm_set1_ps(a0[2]);
   const __m128 xs = _mm_add_ps(_mm_set1_ps((float)x),
                                _mm_setr_ps(0.0f, 1.0f, 2.0f, 3.0f));
   const __m128 ex = _mm_add_ps(_mm_set1_ps(a0[0]),
                                _mm_mul_ps(xs, _mm_set1_ps(dadx[0])));
   const __m128 ey = _mm_add_ps(_mm_set1_ps(a0[1]),
                                _mm_mul_ps(xs, _mm_set1_ps(dadx[1])));

   unsigned stride;
   uint8_t *dst = solid_dst(task, inputs, x, y, &stride);

   for (mask &= 0xffff; mask; mask >>= 4, y++, dst += stride) {
      if (!(mask & 0xf))
         continue;

      const __m128 ys = _mm_set1_ps((float)y);
      const __m128 u =
         _mm_add_ps(ex, _mm_mul_ps(ys, _mm_set1_ps(dady[0])));
      const __m128 v =
         _mm_add_ps(ey, _mm_mul_ps(ys, _mm_set1_ps(dady[1])));
      const __m128 len =
         _mm_sqrt_ps(_mm_add_ps(_mm_mul_ps(v, v), _mm_mul_ps(u, u)));
      const __m128 coverage =
         _mm_min_ps(_mm_max_ps(_mm_mul_ps(radius, _mm_sub_ps(one, len)),
                               zero), one);

      /* Blending nothing over what is there leaves it. */
      if (blend && !_mm_movemask_ps(_mm_cmpgt_ps(coverage, zero)))
         continue;

      __m128i c[4];
      for (unsigned i = 0; i < 4; i++) {
         const __m128 value = _mm_mul_ps(_mm_set1_ps(color[i]), coverage);
         c[i] = _mm_cvtps_epi32(
            _mm_mul_ps(_mm_min_ps(_mm_max_ps(value, zero), one), scale));
      }
      const __m128i s =
         _mm_or_si128(_mm_or_si128(c[bgra ? 2 : 0], _mm_slli_epi32(c[1], 8)),
                      _mm_or_si128(_mm_slli_epi32(c[bgra ? 0 : 2], 16),
                                   _mm_slli_epi32(c[3], 24)));

      const __m128i d = _mm_loadu_si128((const __m128i *)dst);
      __m128i result = s;
      if (blend) {
         __m128i ia = _mm_sub_epi32(_mm_set1_epi32(0xff), c[3]);
         ia = _mm_or_si128(ia, _mm_slli_epi32(ia, 16));
         result = blend4_each(s, d, _mm_unpacklo_epi32(ia, ia),
                              _mm_unpackhi_epi32(ia, ia));
      }
      _mm_storeu_si128((__m128i *)dst, select4(row_mask(mask), result, d));
   }
#else
   UNREACHABLE("inputs->edge is not set");
#endif
}


/* Shade the part of a 4x4 block between left and right.  rows: a mask of the
 * pixels in the rows to draw.
 */
static void
shade_block(struct lp_rasterizer_task *task,
            const struct lp_rast_shader_inputs *inputs,
            unsigned bx, unsigned by, unsigned left, unsigned right,
            unsigned rows)
{
   const unsigned columns = (0xfu << (left - bx)) & (0xfu >> (bx + 4 - right));
   const unsigned mask = rows & (columns * 0x1111);

   if (mask == 0xffff)
      lp_rast_shade_quads_all(task, inputs, bx, by);
   else
      lp_rast_shade_quads_mask(task, inputs, bx, by, mask);
}


/*
 * Draw a primitive that has a core on a rectangle of the task's tile, in
 * window coordinates.
 */
void
lp_rast_core_rect(struct lp_rasterizer_task *task,
                  const struct lp_rast_shader_inputs *inputs,
                  unsigned x, unsigned y,
                  unsigned width, unsigned height)
{
   if (lp_rast_is_core(inputs, x, y, width, height)) {
      lp_rast_solid_rect(task, inputs, x, y, width, height);
      return;
   }

   const unsigned x1 = x + width, y1 = y + height;

   for (unsigned by = y & ~3; by < y1; by += 4) {
      const unsigned top = MAX2(by, y), bottom = MIN2(by + 4, y1);
      const unsigned rows =
         (0xffffu << (4 * (top - by))) & (0xffffu >> (4 * (by + 4 - bottom)));
      unsigned start = x & ~3, end = align(x1, 4);

      /* The blocks of the core are next to each other, as what is_core()
       * compares with the limit is convex.  So look for both ends.
       */
      for (; start < end && !lp_rast_is_core(inputs, start, by, 4, 4);
           start += 4)
         shade_block(task, inputs, start, by, MAX2(start, x),
                     MIN2(start + 4, x1), rows);

      if (start == end)
         continue;

      for (; !lp_rast_is_core(inputs, end - 4, by, 4, 4); end -= 4)
         shade_block(task, inputs, end - 4, by, MAX2(end - 4, x),
                     MIN2(end, x1), rows);

      const unsigned left = MAX2(start, x), right = MIN2(end, x1);
      lp_rast_solid_rect(task, inputs, left, top, right - left, bottom - top);
   }
}
