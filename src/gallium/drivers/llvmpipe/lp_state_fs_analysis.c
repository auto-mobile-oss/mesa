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


#include "util/u_memory.h"
#include "util/u_math.h"
#include "lp_debug.h"
#include "lp_solid.h"
#include "lp_state.h"
#include "lp_stretch.h"
#include "lp_blur.h"
#include "lp_filter.h"
#include "nir.h"

/*
 * Check if the given nir_src comes directly from a FS input.
 */
static bool
is_fs_input(const nir_src *src)
{
   const nir_instr *parent = nir_def_instr(&src->ssa[0]);
   if (!parent) {
      return false;
   }

   if (parent->type == nir_instr_type_alu) {
      const nir_alu_instr *alu = nir_instr_as_alu(parent);
      if (alu->op == nir_op_mov ||
          alu->op == nir_op_vec2 ||
          alu->op == nir_op_vec3 ||
          alu->op == nir_op_vec4) {
         /* Check if any of the components come from an FS input */
         unsigned num_src = nir_op_infos[alu->op].num_inputs;
         for (unsigned i = 0; i < num_src; i++) {
            if (is_fs_input(&alu->src[i].src)) {
               return true;
            }
         }
      }
   } else if (parent->type == nir_instr_type_intrinsic) {
      const nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(parent);
      /* loading from an FS input? */
      if (intrin->intrinsic == nir_intrinsic_load_deref) {
         if (is_fs_input(&intrin->src[0])) {
            return true;
         }
      }
   } else if (parent->type == nir_instr_type_deref) {
      const nir_deref_instr *deref = nir_instr_as_deref(parent);
      /* deref'ing an FS input? */
      if (deref &&
          deref->deref_type == nir_deref_type_var &&
          deref->modes == nir_var_shader_in) {
         return true;
      }
   }

   return false;
}


/*
 * Determine whether the given alu src comes directly from an input
 * register.  If so, return true and the input register index and
 * component.  Return false otherwise.
 */
static bool
get_nir_input_info(const nir_alu_src *src,
                   unsigned *input_index,
                   int *input_component)
{
   // The parent instr should be a nir_intrinsic_load_deref.
   const nir_instr *parent = nir_def_instr(&src->src.ssa[0]);
   if (!parent || parent->type != nir_instr_type_intrinsic) {
      return false;
   }
   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(parent);
   if (!intrin ||
       intrin->intrinsic != nir_intrinsic_load_deref) {
      return false;
   }

   // The parent of the load should be a type_deref.
   parent = nir_def_instr(intrin->src->ssa);
   if (!parent || parent->type != nir_instr_type_deref) {
      return false;
   }

   // The var being deref'd should be a shader input register.
   nir_deref_instr *deref = nir_instr_as_deref(parent);
   if (!deref || deref->deref_type != nir_deref_type_var ||
       deref->modes != nir_var_shader_in) {
      return false;
   }

   /*
    * If the texture coordinate input is declared as two variables like this:
    * decl_var shader_in INTERP_MODE_NONE float coord (VARYING_SLOT_VAR0.x, 0, 0)
    * decl_var shader_in INTERP_MODE_NONE float coord@0 (VARYING_SLOT_VAR0.y, 0, 0)
    * Then deref->var->data.location_frac will be 0 for the first var and 1
    * for the second var and the texcoord will be set up with:
    *   vec2 32 ssa_5 = vec2 ssa_2, ssa_4  (note: no swizzles)
    *
    * Alternately, if the texture coordinate input is declared as one
    * variable like this:
    * decl_var shader_in INTERP_MODE_NONE vec4 i1xyzw (VARYING_SLOT_VAR1.xyzw, 0, 0)
    * then deref->var->data.location_frac will be 0 and the
    * tex coord will be setup with:
    *   vec2 32 ssa_2 = vec2 ssa_1.x, ssa_1.y
    *
    * We can handle both cases by adding deref->var->data.location_frac and
    * src->swizzle[0].
    */
   *input_index = deref->var->data.driver_location;
   *input_component = deref->var->data.location_frac + src->swizzle[0];
   assert(*input_component >= 0);
   assert(*input_component <= 3);

   return true;
}


/*
 * Examine the texcoord argument to a texture instruction to determine
 * if the texcoord comes directly from a fragment shader input.  If so
 * return true and return the FS input register index for the coordinate
 * and the (2-component) swizzle.  Return false otherwise.
 */
static bool
get_texcoord_provenance(const nir_tex_src *texcoord,
                        unsigned *coord_fs_input_index, // out
                        int swizzle[4]) // out
{
   assert(texcoord->src_type == nir_tex_src_coord);

   // The parent instr of the coord should be an nir_op_vec2 alu op
   const nir_instr *parent = nir_def_instr(texcoord->src.ssa);
   if (!parent || parent->type != nir_instr_type_alu) {
      return false;
   }
   const nir_alu_instr *alu = nir_instr_as_alu(parent);
   if (!alu || alu->op != nir_op_vec2) {
      return false;
   }

   // Loop over nir_op_vec2 instruction arguments to find the
   // input register index and component.
   unsigned input_reg_indexes[2];
   for (unsigned comp = 0; comp < 2; comp++) {
      if (!get_nir_input_info(&alu->src[comp],
                              &input_reg_indexes[comp], &swizzle[comp])) {
         return false;
      }
   }

   // Both texcoord components should come from the same input register.
   if (input_reg_indexes[0] != input_reg_indexes[1]) {
      return false;
   }

   *coord_fs_input_index = input_reg_indexes[0];

   return true;
}


/*
 * Check if all the values of a nir_load_const_instr are 32-bit
 * floats in the range [0,1].  If so, return true, else return false.
 */
static bool
check_load_const_in_zero_one(const nir_load_const_instr *load)
{
   if (load->def.bit_size != 32)
      return false;
   for (unsigned c = 0; c < load->def.num_components; c++) {
      float val = load->value[c].f32;
      if (val < 0.0 || val > 1.0 || isnan(val)) {
         return false;
      }
   }
   return true;
}


/*
 * Examine the NIR shader to determine if it's "linear".
 * For the linear path, we're optimizing the case of rendering a window-
 * aligned, textured quad.  Basically, FS must get the output color from
 * a texture lookup and, possibly, a constant color.  If the color comes
 * from some other sort of computation or from a VS output (FS input), we
 * can't use the linear path.
 */
static bool
llvmpipe_nir_fn_is_linear_compat(const struct nir_shader *shader,
                                 nir_function_impl *impl,
                                 struct lp_tgsi_info *info)
{
   /* lp_build_nir_aos() has no control flow. */
   if (nir_start_block(impl) != nir_impl_last_block(impl))
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         switch (instr->type) {
         case nir_instr_type_deref: {
            nir_deref_instr *deref = nir_instr_as_deref(instr);
            if (deref->deref_type != nir_deref_type_var)
               return false;
            if (deref->var->data.mode == nir_var_shader_out &&
                deref->var->data.location_frac != 0)
               return false;
            break;
         }
         case nir_instr_type_load_const: {
            nir_load_const_instr *load = nir_instr_as_load_const(instr);
            if (!check_load_const_in_zero_one(load)) {
               return false;
            }
            break;
         }
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_deref &&
                intrin->intrinsic != nir_intrinsic_store_deref &&
                intrin->intrinsic != nir_intrinsic_load_ubo)
               return false;

            if (intrin->intrinsic == nir_intrinsic_load_ubo) {
               /* The emitter reads up to four floats at a fixed offset, of the
                * ones that lp_fs_linear_run() converts.
                */
               if (intrin->def.bit_size != 32 ||
                   intrin->def.num_components > 4 ||
                   !nir_src_is_const(intrin->src[1]) ||
                   nir_src_as_uint(intrin->src[1]) % 4 ||
                   nir_src_as_uint(intrin->src[1]) / 4 +
                   intrin->def.num_components > LP_MAX_LINEAR_CONSTANTS * 4)
                  return false;
               if (!nir_src_is_const(intrin->src[0]))
                  return false;
               nir_load_const_instr *load =
                  nir_def_as_load_const(intrin->src[0].ssa);
               if (load->value[0].u32 != 0 || load->def.num_components > 1)
                  return false;
            } else if (intrin->intrinsic == nir_intrinsic_load_deref) {
               nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
               if (!deref || deref->modes != nir_var_shader_in)
                  return false;
            } else if (intrin->intrinsic == nir_intrinsic_store_deref) {
               nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
               if (!deref || deref->modes != nir_var_shader_out)
                  return false;
               /*
                * Check if the store src comes directly from a FS input.
                * If so, we cannot use the linear path since we don't have
                * code to convert VS outputs / FS inputs to ubyte with the
                * needed swizzling.
                */
               if (is_fs_input(&intrin->src[1])) {
                  return false;
               }
               /* The emitter always stores the whole vector. */
               if (nir_intrinsic_write_mask(intrin) !=
                   nir_component_mask(intrin->num_components))
                  return false;
            }
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            struct lp_tgsi_texture_info *tex_info = &info->tex[info->num_texs];
            int texcoord_swizzle[4] = {-1, -1, -1, -1};
            unsigned coord_fs_input_index = 0;

            for (unsigned i = 0; i < tex->num_srcs; i++) {
               if (tex->src[i].src_type == nir_tex_src_coord) {
                  if (!get_texcoord_provenance(&tex->src[i],
                                               &coord_fs_input_index,
                                               texcoord_swizzle)) {
                     //debug nir_print_shader((nir_shader *) shader, stdout);
                     return false;
                  }
               } else {
                  /* The linear samplers know no offset, LOD clamp, comparator
                   * or bindless handle.
                   */
                  return false;
               }
            }

            switch (tex->op) {
            case nir_texop_tex:
               tex_info->modifier = LP_BLD_TEX_MODIFIER_NONE;
               break;
            default:
               /* inaccurate but sufficient. */
               tex_info->modifier = LP_BLD_TEX_MODIFIER_EXPLICIT_LOD;
               return false;
            }
            switch (tex->sampler_dim) {
            case GLSL_SAMPLER_DIM_2D:
               tex_info->target = TGSI_TEXTURE_2D;
               break;
            default:
               /* inaccurate but sufficient. */
               tex_info->target = TGSI_TEXTURE_1D;
               return false;
            }

            tex_info->sampler_unit = tex->sampler_index;
            tex_info->texture_unit = tex->texture_index;

            /* this is enforced in the scanner previously. */
            tex_info->coord[0].file = TGSI_FILE_INPUT;  // S
            tex_info->coord[1].file = TGSI_FILE_INPUT;  // T
            assert(texcoord_swizzle[0] >= 0);
            assert(texcoord_swizzle[1] >= 0);
            tex_info->coord[0].swizzle = texcoord_swizzle[0]; // S
            tex_info->coord[1].swizzle = texcoord_swizzle[1]; // T
            tex_info->coord[0].u.index = coord_fs_input_index;
            tex_info->coord[1].u.index = coord_fs_input_index;

            info->num_texs++;
            break;
         }
         case nir_instr_type_alu: {
            const nir_alu_instr *alu = nir_instr_as_alu(instr);
            switch (alu->op) {
            case nir_op_mov:
            case nir_op_vec2:
            case nir_op_vec4:
               // these instructions are OK
               break;
            case nir_op_fmul: {
               unsigned num_src = nir_op_infos[alu->op].num_inputs;;
               for (unsigned s = 0; s < num_src; s++) {
                  /* If the MUL uses immediate values, the values must
                   * be 32-bit floats in the range [0,1].
                   */
                  if (nir_src_is_const(alu->src[s].src)) {
                     nir_load_const_instr *load =
                        nir_def_as_load_const(alu->src[s].src.ssa);
                     if (!check_load_const_in_zero_one(load)) {
                        return false;
                     }
                  } else if (is_fs_input(&alu->src[s].src)) {
                     /* we don't know if the fs inputs are in [0,1] */
                     return false;
                  }
               }
               break;
            }
            default:
               // disallowed instruction
               return false;
            }
            break;
         }
         default:
            return false;
         }
      }
   }
   return true;
}


static bool
llvmpipe_nir_is_linear_compat(struct nir_shader *shader,
                              struct lp_tgsi_info *info)
{
   int num_tex = info->num_texs;

   if (util_bitcount64(shader->info.inputs_read) > LP_MAX_LINEAR_INPUTS)
      return false;

   if (!shader->info.outputs_written || shader->info.outputs_read ||
       shader->info.fs.uses_fbfetch_output ||
       shader->info.fs.color_is_dual_source ||
       (shader->info.outputs_written & ~BITFIELD64_BIT(FRAG_RESULT_DATA0)))
      return false;

   info->num_texs = 0;
   nir_foreach_function_impl(impl, shader) {
      if (!llvmpipe_nir_fn_is_linear_compat(shader, impl, info))
         return false;
   }
   info->num_texs = num_tex;
   return true;
}


/*
 * A lavapipe texture or sampler handle is the address of a descriptor in a
 * descriptor set, which is bound as constant buffer set + 1.  Match a handle
 * whose place is fixed at compile time:
 *
 *    load_const_buf_base_addr_lvp(set + 1) [+ offset]
 */
static bool
match_handle(nir_def *def, struct lp_linear_handle *handle)
{
   nir_scalar base = nir_get_scalar(def, 0);

   handle->offset = 0;
   if (nir_scalar_is_alu(base) && nir_scalar_alu_op(base) == nir_op_iadd) {
      const nir_scalar offset = nir_scalar_chase_alu_src(base, 1);
      base = nir_scalar_chase_alu_src(base, 0);
      if (!nir_scalar_is_const(offset) ||
          nir_scalar_as_uint(offset) > UINT32_MAX)
         return false;
      handle->offset = nir_scalar_as_uint(offset);
   }

   if (!nir_scalar_is_intrinsic(base) ||
       nir_scalar_intrinsic_op(base) != nir_intrinsic_load_const_buf_base_addr_lvp)
      return false;

   const nir_src set1 = nir_def_as_intrinsic(base.def)->src[0];
   if (!nir_src_is_const(set1) || nir_src_as_uint(set1) == 0 ||
       nir_src_as_uint(set1) >= LP_MAX_TGSI_CONST_BUFFERS)
      return false;
   handle->set1 = nir_src_as_uint(set1);
   return true;
}


/* Is def all of src, unmodified (through moves at most)? */
static bool
is_same_vec(nir_def *def, nir_def *src)
{
   if (def->num_components != src->num_components)
      return false;
   for (unsigned i = 0; i < def->num_components; i++) {
      if (!nir_scalar_equal(nir_scalar_resolved(def, i),
                            nir_get_scalar(src, i)))
         return false;
   }
   return true;
}


/*
 * Is s a component of an input of this type and interpolation?  If so, set
 * its index and the component.  An input without perspective matches as one
 * with: see linear_noperspective.
 */
static bool
match_input(const struct lp_fragment_shader *fs, nir_scalar s,
            const struct glsl_type *type, enum lp_interp interp,
            int *input, unsigned *comp)
{
   if (!nir_scalar_is_intrinsic(s) ||
       nir_scalar_intrinsic_op(s) != nir_intrinsic_load_deref)
      return false;

   const nir_deref_instr *deref =
      nir_src_as_deref(nir_def_as_intrinsic(s.def)->src[0]);
   if (deref->deref_type != nir_deref_type_var)
      return false;

   const nir_variable *var = deref->var;
   if (var->data.mode != nir_var_shader_in || var->type != type ||
       var->data.location < VARYING_SLOT_VAR0 || var->data.location_frac ||
       var->data.driver_location >= PIPE_MAX_SHADER_INPUTS)
      return false;

   enum lp_interp have = fs->inputs[var->data.driver_location].interp;
   if (have == LP_INTERP_LINEAR)
      have = LP_INTERP_PERSPECTIVE;
   if (have != interp)
      return false;

   *input = var->data.driver_location;
   *comp = s.comp;
   return true;
}


/*
 * Match output channel chan: the texel's texel_chan, or that times channel
 * chan of a vec4 input, or a float input.  Sets tint to the input, or -1.
 */
static bool
match_texel(const struct lp_fragment_shader *fs, nir_scalar s,
            nir_def *texel, unsigned texel_chan, unsigned chan, int *tint,
            bool *coverage)
{
   const nir_scalar want = nir_get_scalar(texel, texel_chan);

   *tint = -1;
   *coverage = false;
   if (nir_scalar_equal(s, want))
      return true;

   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      const nir_scalar other = nir_scalar_chase_alu_src(s, !i);
      unsigned comp;
      if (!nir_scalar_equal(nir_scalar_chase_alu_src(s, i), want))
         continue;
      if (match_input(fs, other, glsl_float_type(), LP_INTERP_CONSTANT,
                      tint, &comp) ||
          match_input(fs, other, glsl_float_type(), LP_INTERP_PERSPECTIVE,
                      tint, &comp)) {
         *coverage = true;
         return true;
      }
      if ((match_input(fs, other, glsl_vec4_type(), LP_INTERP_CONSTANT,
                       tint, &comp) ||
           match_input(fs, other, glsl_vec4_type(), LP_INTERP_PERSPECTIVE,
                       tint, &comp)))
         return comp == chan;
   }
   return false;
}


/*
 * Match a color that is the texel, or its red in all channels (mask), maybe
 * times an input.
 */
static bool
match_color(struct lp_fragment_shader *fs, nir_def *color, nir_def *texel,
            bool mask)
{
   for (unsigned i = 0; i < 4; i++) {
      int tint;
      bool coverage;
      if (!match_texel(fs, nir_scalar_resolved(color, i), texel,
                       mask ? 0 : i, i, &tint, &coverage) ||
          (i && (tint != fs->linear_tint ||
                 coverage != fs->linear_coverage)))
         return false;
      fs->linear_tint = tint;
      fs->linear_coverage = coverage;
   }
   fs->linear_mask = mask;
   return true;
}


/* If s is op of something and a component of a flat vec4 input, set input
 * and return the something in s.
 */
static bool
match_bound(const struct lp_fragment_shader *fs, nir_scalar *s,
            nir_op op, unsigned want_comp, int *input)
{
   if (!nir_scalar_is_alu(*s) || nir_scalar_alu_op(*s) != op)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      unsigned comp;
      if (match_input(fs, nir_scalar_chase_alu_src(*s, i), glsl_vec4_type(),
                      LP_INTERP_CONSTANT, input, &comp) &&
          comp == want_comp) {
         *s = nir_scalar_chase_alu_src(*s, !i);
         return true;
      }
   }
   return false;
}


/*
 * Match one texture coordinate: that component of a perspective vec2 input,
 * or that clamped to a flat vec4 input's (min s, min t, max s, max t).  Sets
 * subset to the latter, or -1.
 */
static bool
match_texcoord(const struct lp_fragment_shader *fs, nir_scalar s,
               unsigned chan, int *coord, int *subset)
{
   unsigned comp;

   *subset = -1;
   if (nir_scalar_is_alu(s)) {
      int min, max;
      if (!match_bound(fs, &s, nir_op_fmin, chan + 2, &max) ||
          !match_bound(fs, &s, nir_op_fmax, chan, &min) || min != max)
         return false;
      *subset = min;
   }
   return match_input(fs, s, glsl_vec2_type(), LP_INTERP_PERSPECTIVE,
                      coord, &comp) && comp == chan;
}


/* Is it a store of all of a vec4 to the only output? */
static bool
match_store(nir_shader *nir, const nir_intrinsic_instr *store)
{
   if (nir_intrinsic_write_mask(store) != 0xf ||
       nir->info.outputs_written != BITFIELD64_BIT(FRAG_RESULT_DATA0))
      return false;

   const nir_variable *out = nir_intrinsic_get_var(store, 0);
   return out && out->data.mode == nir_var_shader_out &&
          out->type == glsl_vec4_type() && !out->data.location_frac &&
          !out->data.driver_location && !out->data.index &&
          store->src[1].ssa->num_components == 4;
}


/* Match a 2D lookup through handles with no lod, offset, ... and note where
 * the descriptors are.  Returns the texcoord, or NULL.
 */
static nir_def *
match_lookup(const nir_tex_instr *tex, struct lp_linear_handle *tex_handle,
             struct lp_linear_handle *samp_handle)
{
   const int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int t = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   const int s = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   const int b = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (tex->op != (b < 0 ? nir_texop_tex : nir_texop_txb) ||
       tex->num_srcs != (b < 0 ? 3 : 4) ||
       c < 0 || t < 0 || s < 0 || tex->def.num_components != 4 ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->coord_components != 2 ||
       tex->is_shadow || tex->is_sparse || tex->dest_type != nir_type_float32 ||
       !match_handle(tex->src[t].src.ssa, tex_handle) ||
       !match_handle(tex->src[s].src.ssa, samp_handle))
      return NULL;
   return tex->src[c].src.ssa;
}


/* Note the texture info that llvmpipe_nir_fn_is_linear_compat() would. */
static void
set_copy_info(struct lp_fragment_shader *fs, unsigned coord)
{
   /* This was the number of plain TEX, which leaves out one with a bias. */
   fs->info.num_texs = 1;
   fs->info.tex[0] = (struct lp_tgsi_texture_info) {
      .coord = { { .file = TGSI_FILE_INPUT, .swizzle = 0, .u.index = coord },
                 { .file = TGSI_FILE_INPUT, .swizzle = 1, .u.index = coord } },
      .target = TGSI_TEXTURE_2D,
      .modifier = LP_BLD_TEX_MODIFIER_NONE,
   };
}


/*
 * Match the lavapipe shaders that the linear path takes, which copy a
 * texture with no other effect:
 *
 *    color = texture(sampler, texcoord [, bias])[.rrrr] [* tint];
 *
 * where texcoord can be clamped to a rectangle, which is a flat input, and the
 * tint, a color or one float, is an input that is flat or has no gradient (lp_fs_linear_run() checks
 * that).  This is most of how Skia draws images, and with .rrrr glyphs and
 * other 8-bit masks.  Any bias will do: it does nothing on the textures that
 * read_linear_texture() accepts, which have one level and one filter.
 *
 * Notes in fs where the descriptors and inputs are, and the texture info that
 * llvmpipe_nir_fn_is_linear_compat() would.
 */
static bool
match_texture_copy(nir_shader *nir, struct lp_fragment_shader *fs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_tex_instr *tex = NULL;
   nir_intrinsic_instr *store = NULL;

   if (nir_start_block(impl) != nir_impl_last_block(impl))
      return false;

   nir_foreach_instr(instr, nir_start_block(impl)) {
      if (instr->type == nir_instr_type_tex && !tex) {
         tex = nir_instr_as_tex(instr);
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
         if (intrin->intrinsic == nir_intrinsic_store_deref && !store)
            store = intrin;
         else if (intrin->intrinsic != nir_intrinsic_load_deref &&
                  intrin->intrinsic != nir_intrinsic_load_const_buf_base_addr_lvp)
            return false;
      } else if (instr->type != nir_instr_type_deref &&
                 instr->type != nir_instr_type_load_const &&
                 instr->type != nir_instr_type_alu) {
         /* The checks below let only what they match use constants and ALU. */
         return false;
      }
   }

   /* The output is the texel, maybe tinted... */
   if (!tex || !store || !match_store(nir, store) ||
       tex->def.num_components != 4)
      return false;

   if (!match_color(fs, store->src[1].ssa, &tex->def, false) &&
       !match_color(fs, store->src[1].ssa, &tex->def, true))
      return false;

   /* ... of a 2D lookup with no lod, offset, ... */
   nir_def *texcoord =
      match_lookup(tex, &fs->linear_tex, &fs->linear_samp);
   if (!texcoord)
      return false;

   /* ... at an ordinary perspective varying, maybe clamped. */
   for (unsigned i = 0; i < 2; i++) {
      int coord, subset;
      if (!match_texcoord(fs, nir_scalar_resolved(texcoord, i),
                          i, &coord, &subset) ||
          (i && (coord != fs->info.tex[0].coord[0].u.index ||
                 subset != fs->linear_subset)))
         return false;
      fs->linear_subset = subset;
      fs->info.tex[0].coord[0].u.index = coord;
   }

   set_copy_info(fs, fs->info.tex[0].coord[0].u.index);
   return true;
}


/*
 * Scalar expressions, to compare a whole computation, control flow included,
 * with the one expected.  Equal expressions have the same number; 0 is one
 * that is not known.
 */
enum {
   EXPR_CONST = nir_num_opcodes,        /* value: the bits */
   EXPR_UNIFORM,                        /* value: byte offset in buffer 0 */
   EXPR_INPUT,                          /* value: input * 4 + component */
   EXPR_TEXEL,                          /* value: lookup * 4 + channel */
};

struct exprs {
   struct expr {
      unsigned op, value;
      uint16_t src[3];
   } e[256];
   unsigned count;

   const struct lp_fragment_shader *fs;
   uint16_t (*defs)[4];                 /* per nir_def index */
   const nir_def *regs[8];              /* the decl_regs; defs has the values */
   unsigned num_regs;
   nir_tex_instr *tex[LP_BLUR_TAPS];
   unsigned num_tex;
   nir_intrinsic_instr *store;
   unsigned inputs;                     /* mask of the ones read */
};


static unsigned
expr(struct exprs *x, unsigned op, unsigned value,
     unsigned a, unsigned b, unsigned c)
{
   if (op < nir_num_opcodes) {
      const nir_op_info *info = &nir_op_infos[op];
      if (!a || (info->num_inputs > 1 && !b) || (info->num_inputs > 2 && !c))
         return 0;
      if ((info->algebraic_properties & NIR_OP_IS_2SRC_COMMUTATIVE) && a > b)
         SWAP(a, b);
   }

   for (unsigned i = 1; i < x->count; i++) {
      if (x->e[i].op == op && x->e[i].value == value &&
          x->e[i].src[0] == a && x->e[i].src[1] == b && x->e[i].src[2] == c)
         return i;
   }
   if (x->count >= ARRAY_SIZE(x->e))
      return 0;
   x->e[x->count] = (struct expr) { op, value, { a, b, c } };
   return x->count++;
}


static unsigned
select_expr(struct exprs *x, unsigned cond, unsigned a, unsigned b)
{
   return a == b ? a : expr(x, nir_op_bcsel, 0, cond, a, b);
}


static void
alu_exprs(struct exprs *x, const nir_alu_instr *alu)
{
   const nir_op_info *info = &nir_op_infos[alu->op];
   uint16_t *def = x->defs[alu->def.index];

   if (alu->def.num_components > 4 || info->num_inputs > 4)
      return;

   for (unsigned c = 0; c < alu->def.num_components; c++) {
      unsigned src[4] = { 0 };
      for (unsigned i = 0; i < info->num_inputs; i++) {
         const unsigned comp =
            alu->src[i].swizzle[info->input_sizes[i] ? 0 : c];
         if (comp < 4)
            src[i] = x->defs[alu->src[i].src.ssa->index][comp];
      }
      if (alu->op == nir_op_mov)
         def[c] = src[0];
      else if (nir_op_is_vec(alu->op))
         def[c] = src[c];
      else if (info->output_size == 0 && info->num_inputs <= 3 &&
               (alu->def.bit_size == 32 || alu->def.bit_size == 1))
         def[c] = expr(x, alu->op, 0, src[0], src[1], src[2]);
   }
}


static bool
intrinsic_exprs(struct exprs *x, nir_intrinsic_instr *intrin)
{
   uint16_t *def = nir_intrinsic_infos[intrin->intrinsic].has_dest ?
      x->defs[intrin->def.index] : NULL;

   switch (intrin->intrinsic) {
   case nir_intrinsic_load_const_buf_base_addr_lvp:
      return true;             /* match_lookup() looks at these */

   case nir_intrinsic_load_deref: {
      for (unsigned c = 0; c < intrin->def.num_components; c++) {
         int input;
         unsigned comp;
         if (!match_input(x->fs, nir_get_scalar(&intrin->def, c),
                          glsl_vec2_type(), LP_INTERP_PERSPECTIVE,
                          &input, &comp) || input >= 32)
            return false;
         x->inputs |= 1u << input;
         def[c] = expr(x, EXPR_INPUT, input * 4 + comp, 0, 0, 0);
      }
      return true;
   }

   case nir_intrinsic_load_ubo:
      if (!nir_src_is_const(intrin->src[0]) ||
          nir_src_as_uint(intrin->src[0]) != 0 ||
          !nir_src_is_const(intrin->src[1]) ||
          intrin->def.bit_size != 32 || intrin->def.num_components > 4)
         return false;
      for (unsigned c = 0; c < intrin->def.num_components; c++)
         def[c] = expr(x, EXPR_UNIFORM,
                       nir_src_as_uint(intrin->src[1]) + c * 4, 0, 0, 0);
      return true;

   case nir_intrinsic_decl_reg:
      if (x->num_regs >= ARRAY_SIZE(x->regs) ||
          nir_intrinsic_num_components(intrin) != 1 ||
          nir_intrinsic_num_array_elems(intrin) != 0 ||
          nir_intrinsic_bit_size(intrin) != 32)
         return false;
      x->regs[x->num_regs++] = &intrin->def;
      return true;

   case nir_intrinsic_load_reg:
      if (nir_intrinsic_base(intrin) ||
          nir_intrinsic_legacy_fabs(intrin) ||
          nir_intrinsic_legacy_fneg(intrin))
         return false;
      def[0] = x->defs[intrin->src[0].ssa->index][0];
      return true;

   case nir_intrinsic_store_reg:
      if (nir_intrinsic_base(intrin) || nir_intrinsic_legacy_fsat(intrin) ||
          nir_intrinsic_write_mask(intrin) != 1)
         return false;
      x->defs[intrin->src[1].ssa->index][0] =
         x->defs[intrin->src[0].ssa->index][0];
      return true;

   case nir_intrinsic_store_deref:
      if (x->store)
         return false;
      x->store = intrin;
      return true;

   default:
      return false;
   }
}


/* Go through a list of blocks and ifs in order.  Returns false for what the
 * expressions don't cover, such as loops and discards.
 */
static bool
cf_list_exprs(struct exprs *x, struct exec_list *list)
{
   unsigned cond = 0;           /* of the if just before a block */
   nir_if *nif = NULL;

   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         uint16_t before[ARRAY_SIZE(x->regs)], then[ARRAY_SIZE(x->regs)];
         const unsigned num_regs = x->num_regs;

         nif = nir_cf_node_as_if(node);
         cond = x->defs[nif->condition.ssa->index][0];

         for (unsigned i = 0; i < num_regs; i++)
            before[i] = x->defs[x->regs[i]->index][0];
         if (!cf_list_exprs(x, &nif->then_list))
            return false;
         for (unsigned i = 0; i < num_regs; i++) {
            uint16_t *reg = x->defs[x->regs[i]->index];
            then[i] = reg[0];
            reg[0] = before[i];
         }
         if (!cf_list_exprs(x, &nif->else_list) || x->num_regs != num_regs)
            return false;
         for (unsigned i = 0; i < num_regs; i++) {
            uint16_t *reg = x->defs[x->regs[i]->index];
            reg[0] = select_expr(x, cond, then[i], reg[0]);
         }
         continue;
      }
      if (node->type != nir_cf_node_block)
         return false;

      nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
         switch (instr->type) {
         case nir_instr_type_alu:
            alu_exprs(x, nir_instr_as_alu(instr));
            break;
         case nir_instr_type_deref:
            break;
         case nir_instr_type_load_const: {
            const nir_load_const_instr *load = nir_instr_as_load_const(instr);
            if (load->def.bit_size != 32)
               break;
            for (unsigned c = 0; c < MIN2(load->def.num_components, 4); c++)
               x->defs[load->def.index][c] =
                  expr(x, EXPR_CONST, load->value[c].u32, 0, 0, 0);
            break;
         }
         case nir_instr_type_phi: {
            nir_phi_instr *phi = nir_instr_as_phi(instr);
            unsigned src[2] = { 0 };
            if (!nif || phi->def.num_components != 1)
               return false;
            nir_foreach_phi_src(s, phi)
               src[s->pred != nir_if_last_then_block(nif)] =
                  x->defs[s->src.ssa->index][0];
            x->defs[phi->def.index][0] = select_expr(x, cond, src[0], src[1]);
            break;
         }
         case nir_instr_type_tex: {
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (x->num_tex >= ARRAY_SIZE(x->tex) ||
                tex->def.num_components != 4)
               return false;
            for (unsigned c = 0; c < 4; c++)
               x->defs[tex->def.index][c] =
                  expr(x, EXPR_TEXEL, x->num_tex * 4 + c, 0, 0, 0);
            x->tex[x->num_tex++] = tex;
            break;
         }
         case nir_instr_type_intrinsic:
            if (!intrinsic_exprs(x, nir_instr_as_intrinsic(instr)))
               return false;
            break;
         default:
            return false;
         }
      }
      nif = NULL;
   }
   return true;
}


static void
free_exprs(struct exprs *x)
{
   FREE(x->defs);
   FREE(x);
}


/* The expressions of a whole shader, or NULL if they don't cover it. */
static struct exprs *
shader_exprs(nir_function_impl *impl, const struct lp_fragment_shader *fs)
{
   struct exprs *x = CALLOC_STRUCT(exprs);
   if (!x)
      return NULL;
   x->defs = CALLOC(impl->ssa_alloc, sizeof *x->defs);
   x->count = 1;
   x->fs = fs;
   if (!x->defs || !cf_list_exprs(x, &impl->body)) {
      free_exprs(x);
      return NULL;
   }
   return x;
}


/* A row of a 3x3 matrix, uniforms whose columns are four floats apart, times
 * (v, 1).
 */
static unsigned
matrix_expr(struct exprs *x, unsigned matrix, unsigned row,
            const unsigned v[2])
{
   unsigned sum = expr(x, EXPR_UNIFORM, (matrix + 8 + row) * 4, 0, 0, 0);

   for (int j = 1; j >= 0; j--) {
      const unsigned m =
         expr(x, EXPR_UNIFORM, (matrix + j * 4 + row) * 4, 0, 0, 0);
      sum = expr(x, nir_op_ffma_weak, 0, m, v[j], sum);
   }
   return sum;
}


/* What lp_stretch.h describes, for one axis. */
static unsigned
stretch_expr(struct exprs *x, unsigned input, unsigned axis)
{
#define ADD(a, b) expr(x, nir_op_fadd, 0, a, b, 0)
#define MUL(a, b) expr(x, nir_op_fmul, 0, a, b, 0)
#define DIV(a, b) expr(x, nir_op_fdiv, 0, a, b, 0)
#define NEG(a) expr(x, nir_op_fneg, 0, a, 0, 0)
#define UNIFORM(u) expr(x, EXPR_UNIFORM, (u) * 4, 0, 0, 0)
   const unsigned zero = expr(x, EXPR_CONST, 0, 0, 0, 0);
   const unsigned one = expr(x, EXPR_CONST, fui(1.0f), 0, 0, 0);
   const unsigned distance = UNIFORM(LP_STRETCH_DISTANCE + axis);
   const unsigned stretched = UNIFORM(LP_STRETCH_STRETCHED + axis);
   const unsigned inverse = UNIFORM(LP_STRETCH_INVERSE_DISTANCE + axis);
   const unsigned difference = UNIFORM(LP_STRETCH_DIFFERENCE + axis);
   const unsigned amount = UNIFORM(LP_STRETCH_AMOUNT + axis);
   const unsigned size = UNIFORM(LP_STRETCH_SIZE + axis);
   const unsigned k = UNIFORM(LP_STRETCH_K);
   const unsigned p = ADD(expr(x, EXPR_INPUT, input * 4 + axis, 0, 0, 0),
                          UNIFORM(LP_STRETCH_SCROLL + axis));
   const unsigned end = ADD(size, NEG(distance));
   unsigned side[2];

   for (unsigned i = 0; i < 2; i++) {
      const unsigned d = i ? ADD(p, NEG(end)) : ADD(distance, NEG(p));
      const unsigned e = ADD(ADD(one, NEG(k)), MUL(MUL(d, inverse), k));
      const unsigned m = MUL(amount, e);
      side[i] = ADD(stretched, NEG(DIV(d, ADD(one, i ? NEG(m) : m))));
   }

   const unsigned at_start =
      select_expr(x, expr(x, nir_op_fge, 0, distance, p, 0),
                  side[0], ADD(difference, p));
   const unsigned at_end =
      select_expr(x, expr(x, nir_op_fge, 0, p, end, 0),
                  ADD(size, NEG(side[1])), ADD(NEG(difference), p));
   return select_expr(x, expr(x, nir_op_flt, 0, zero, amount, 0), at_start,
                      select_expr(x, expr(x, nir_op_flt, 0, amount, zero, 0),
                                  at_end, p));
#undef ADD
#undef MUL
#undef DIV
#undef NEG
#undef UNIFORM
}


/*
 * Match a texture copy whose texcoord Android's stretch effect warps.
 */
static bool
match_texture_stretch(nir_shader *nir, struct lp_fragment_shader *fs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   /* Only worth it for a shader with branches and one lookup. */
   if (nir_start_block(impl) == nir_impl_last_block(impl) ||
       nir->info.outputs_written != BITFIELD64_BIT(FRAG_RESULT_DATA0) ||
       nir->info.fs.uses_discard || nir->info.writes_memory)
      return false;

   struct exprs *x = shader_exprs(impl, fs);
   if (!x)
      return false;

   bool ok = false;
   nir_def *texcoord;
   const nir_block *last = nir_impl_last_block(impl);
   const unsigned input = ffs(x->inputs) - 1;

   if (util_bitcount(x->inputs) == 1 && x->num_tex == 1 && x->store &&
       x->tex[0]->instr.block == last && x->store->instr.block == last &&
       match_store(nir, x->store) &&
       is_same_vec(x->store->src[1].ssa, &x->tex[0]->def) &&
       (texcoord = match_lookup(x->tex[0], &fs->linear_tex,
                                &fs->linear_samp))) {
      const unsigned warped[2] = { stretch_expr(x, input, 0),
                                   stretch_expr(x, input, 1) };

      ok = true;
      for (unsigned i = 0; i < 2; i++) {
         const unsigned sum = matrix_expr(x, LP_STRETCH_MATRIX, i, warped);
         ok &= sum && sum == x->defs[texcoord->index][i];
      }
   }

   if (ok) {
      fs->linear_tint = -1;
      fs->linear_subset = -1;
      fs->linear_mask = false;
      fs->linear_stretch = true;
      set_copy_info(fs, input);
   }
   free_exprs(x);
   return ok;
}


/* The texcoord of one read of the blur, lp_blur.h, for one axis. */
static unsigned
blur_coord_expr(struct exprs *x, unsigned input, unsigned tap, unsigned axis)
{
   const unsigned o = expr(x, EXPR_UNIFORM, LP_BLUR_OFFSET * 4, 0, 0, 0);
   unsigned p[2];

   for (unsigned i = 0; i < 2; i++) {
      p[i] = expr(x, EXPR_INPUT, input * 4 + i, 0, 0, 0);
      if (lp_blur_taps[tap][i])
         p[i] = expr(x, nir_op_fadd, 0, p[i],
                     lp_blur_taps[tap][i] > 0 ? o :
                     expr(x, nir_op_fneg, 0, o, 0, 0), 0);
   }
   return matrix_expr(x, LP_BLUR_MATRIX, axis, p);
}


/* Do the lookups and the color match a pass of the blur? */
static bool
match_blur_pass(struct exprs *x, const uint16_t *color,
                struct lp_fragment_shader *fs)
{
   if (util_bitcount(x->inputs) != 1 || x->num_tex != LP_BLUR_TAPS)
      return false;

   const unsigned input = ffs(x->inputs) - 1;

   for (unsigned i = 0; i < LP_BLUR_TAPS; i++) {
      struct lp_linear_handle tex, samp;
      const nir_def *texcoord = match_lookup(x->tex[i], &tex, &samp);
      if (!texcoord)
         return false;
      if (i == 0) {
         fs->linear_tex = tex;
         fs->linear_samp = samp;
      } else if (tex.set1 != fs->linear_tex.set1 ||
                 tex.offset != fs->linear_tex.offset ||
                 samp.set1 != fs->linear_samp.set1 ||
                 samp.offset != fs->linear_samp.offset) {
         return false;
      }
      for (unsigned axis = 0; axis < 2; axis++) {
         const unsigned want = blur_coord_expr(x, input, i, axis);
         if (!want || want != x->defs[texcoord->index][axis])
            return false;
      }
   }

   for (unsigned c = 0; c < 3; c++) {
      unsigned sum = expr(x, EXPR_TEXEL, c, 0, 0, 0);
      for (unsigned i = 1; i < LP_BLUR_TAPS; i++)
         sum = expr(x, nir_op_fadd, 0, sum,
                    expr(x, EXPR_TEXEL, i * 4 + c, 0, 0, 0), 0);
      sum = expr(x, nir_op_fmul, 0, sum,
                 expr(x, EXPR_CONST, fui(0.2f), 0, 0, 0), 0);
      if (!sum || sum != color[c])
         return false;
   }

   fs->linear_blur = true;
   set_copy_info(fs, input);
   return true;
}


/* Do they match the draw that mixes the blurred and the sharp texture? */
static bool
match_blur_mix(struct exprs *x, const uint16_t *color,
               struct lp_fragment_shader *fs)
{
   if (x->num_tex != 2)
      return false;

   const unsigned mix = expr(x, EXPR_UNIFORM, LP_BLUR_MIX * 4, 0, 0, 0);
   const unsigned rest =
      expr(x, nir_op_fadd, 0, expr(x, EXPR_CONST, fui(1.0f), 0, 0, 0),
           expr(x, nir_op_fneg, 0, mix, 0, 0), 0);
   int coord[2];

   /* The lookups can come in either order. */
   unsigned blurred;
   for (blurred = 0; blurred < 2; blurred++) {
      unsigned c;
      for (c = 0; c < 3; c++) {
         const unsigned want =
            expr(x, nir_op_fadd, 0,
                 expr(x, nir_op_fmul, 0, mix,
                      expr(x, EXPR_TEXEL, blurred * 4 + c, 0, 0, 0), 0),
                 expr(x, nir_op_fmul, 0, rest,
                      expr(x, EXPR_TEXEL, !blurred * 4 + c, 0, 0, 0), 0), 0);
         if (!want || want != color[c])
            break;
      }
      if (c == 3)
         break;
   }
   if (blurred == 2)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      const nir_def *texcoord =
         match_lookup(x->tex[i ? !blurred : blurred],
                      i ? &fs->linear_tex2 : &fs->linear_tex,
                      i ? &fs->linear_samp2 : &fs->linear_samp);
      if (!texcoord)
         return false;

      const unsigned s = x->defs[texcoord->index][0];
      if (!s || x->e[s].op != EXPR_INPUT || (x->e[s].value & 3) != 0)
         return false;
      coord[i] = x->e[s].value / 4;
      if (x->defs[texcoord->index][1] !=
          expr(x, EXPR_INPUT, x->e[s].value + 1, 0, 0, 0))
         return false;
   }

   fs->linear_mix = true;
   fs->linear_coord2 = coord[1];
   set_copy_info(fs, coord[0]);
   return true;
}


/*
 * Match the shaders of Android's background blur.
 */
static bool
match_texture_blur(nir_shader *nir, struct lp_fragment_shader *fs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   if (nir_start_block(impl) != nir_impl_last_block(impl) ||
       nir->info.outputs_written != BITFIELD64_BIT(FRAG_RESULT_DATA0) ||
       nir->info.fs.uses_discard || nir->info.writes_memory)
      return false;

   struct exprs *x = shader_exprs(impl, fs);
   if (!x)
      return false;

   bool ok = false;
   if (x->store && match_store(nir, x->store)) {
      const uint16_t *color = x->defs[x->store->src[1].ssa->index];
      const unsigned one = expr(x, EXPR_CONST, fui(1.0f), 0, 0, 0);
      ok = one && color[3] == one &&
           (match_blur_pass(x, color, fs) || match_blur_mix(x, color, fs));
   }

   if (ok) {
      fs->linear_tint = -1;
      fs->linear_subset = -1;
      fs->linear_mask = false;
   }
   free_exprs(x);
   return ok;
}


/*
 * Match the blend of a texel and a color that lp_filter.h describes.
 */
static bool
match_texture_filter(nir_shader *nir, struct lp_fragment_shader *fs)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   if (nir_start_block(impl) != nir_impl_last_block(impl) ||
       nir->info.outputs_written != BITFIELD64_BIT(FRAG_RESULT_DATA0) ||
       nir->info.fs.uses_discard || nir->info.writes_memory)
      return false;

   struct exprs *x = shader_exprs(impl, fs);
   if (!x)
      return false;

#define ADD(a, b) expr(x, nir_op_fadd, 0, a, b, 0)
#define MUL(a, b) expr(x, nir_op_fmul, 0, a, b, 0)
#define UNIFORM(u) expr(x, EXPR_UNIFORM, (u) * 4, 0, 0, 0)
#define TEXEL(c) expr(x, EXPR_TEXEL, c, 0, 0, 0)
   bool ok = false;
   nir_def *texcoord;
   const unsigned input = ffs(x->inputs) - 1;

   if (util_bitcount(x->inputs) == 1 && x->num_tex == 1 && x->store &&
       match_store(nir, x->store) &&
       (texcoord = match_lookup(x->tex[0], &fs->linear_tex,
                                &fs->linear_samp))) {
      const uint16_t *color = x->defs[x->store->src[1].ssa->index];
      const unsigned of_color =
         ADD(UNIFORM(LP_FILTER_FACTORS),
             MUL(UNIFORM(LP_FILTER_FACTORS + 2), TEXEL(3)));
      const unsigned of_texel =
         ADD(UNIFORM(LP_FILTER_FACTORS + 1),
             MUL(UNIFORM(LP_FILTER_FACTORS + 3),
                 UNIFORM(LP_FILTER_COLOR + 3)));

      ok = true;
      for (unsigned c = 0; c < 4; c++) {
         const unsigned want = ADD(MUL(UNIFORM(LP_FILTER_COLOR + c), of_color),
                                   MUL(TEXEL(c), of_texel));
         ok &= want && want == color[c];
      }
      for (unsigned i = 0; i < 2; i++) {
         const unsigned want = expr(x, EXPR_INPUT, input * 4 + i, 0, 0, 0);
         ok &= want && want == x->defs[texcoord->index][i];
      }
   }
#undef ADD
#undef MUL
#undef UNIFORM
#undef TEXEL

   if (ok) {
      fs->linear_tint = -1;
      fs->linear_subset = -1;
      fs->linear_mask = false;
      fs->linear_filter = true;
      set_copy_info(fs, input);
   }
   free_exprs(x);
   return ok;
}


/*
 * Analyze the given NIR fragment shader and set its shader->kind field
 * to LP_FS_KIND_x.
 */
void
llvmpipe_fs_analyse_nir(struct lp_fragment_shader *shader)
{
   shader->solid = lp_solid_check_shader(shader->base.ir.nir);
   shader->core_input = shader->solid ?
      lp_solid_find_core_input(shader->base.ir.nir) : -1;
   shader->is_handle_copy =
      match_texture_copy(shader->base.ir.nir, shader) ||
      match_texture_stretch(shader->base.ir.nir, shader) ||
      match_texture_blur(shader->base.ir.nir, shader) ||
      match_texture_filter(shader->base.ir.nir, shader);

   if (shader->is_handle_copy) {
      nir_foreach_shader_in_variable(var, shader->base.ir.nir) {
         if (var->data.location >= VARYING_SLOT_VAR0 &&
             shader->inputs[var->data.driver_location].interp == LP_INTERP_LINEAR)
            shader->linear_noperspective = true;
      }
      shader->kind = LP_FS_KIND_LLVM_LINEAR;
      return;
   }

   if (!shader->info.indirect_textures &&
       !shader->info.sampler_texture_units_different &&
       shader->info.num_texs <= LP_MAX_LINEAR_TEXTURES &&
       llvmpipe_nir_is_linear_compat(shader->base.ir.nir, &shader->info)) {
      shader->kind = LP_FS_KIND_LLVM_LINEAR;
   } else {
      shader->kind = LP_FS_KIND_GENERAL;
   }
}

