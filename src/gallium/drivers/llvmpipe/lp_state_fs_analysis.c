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
 * its index and the component.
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
       var->data.driver_location >= PIPE_MAX_SHADER_INPUTS ||
       fs->inputs[var->data.driver_location].interp != interp)
      return false;

   *input = var->data.driver_location;
   *comp = s.comp;
   return true;
}


/*
 * Match output channel chan: the texel's texel_chan, or that times channel
 * chan of a vec4 input.  Sets tint to the input, or -1.
 */
static bool
match_texel(const struct lp_fragment_shader *fs, nir_scalar s,
            nir_def *texel, unsigned texel_chan, unsigned chan, int *tint)
{
   const nir_scalar want = nir_get_scalar(texel, texel_chan);

   *tint = -1;
   if (nir_scalar_equal(s, want))
      return true;

   if (!nir_scalar_is_alu(s) || nir_scalar_alu_op(s) != nir_op_fmul)
      return false;

   for (unsigned i = 0; i < 2; i++) {
      const nir_scalar other = nir_scalar_chase_alu_src(s, !i);
      unsigned comp;
      if (nir_scalar_equal(nir_scalar_chase_alu_src(s, i), want) &&
          (match_input(fs, other, glsl_vec4_type(), LP_INTERP_CONSTANT,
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
      if (!match_texel(fs, nir_scalar_resolved(color, i), texel,
                       mask ? 0 : i, i, &tint) ||
          (i && tint != fs->linear_tint))
         return false;
      fs->linear_tint = tint;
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


/*
 * Match the lavapipe shaders that the linear path takes, which copy a
 * texture with no other effect:
 *
 *    color = texture(sampler, texcoord [, bias])[.rrrr] [* tint];
 *
 * where texcoord can be clamped to a rectangle, which is a flat input, and the
 * tint is an input that is flat or has no gradient (lp_fs_linear_run() checks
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
   if (!tex || !store || nir_intrinsic_write_mask(store) != 0xf ||
       nir->info.outputs_written != BITFIELD64_BIT(FRAG_RESULT_DATA0))
      return false;

   const nir_variable *out = nir_intrinsic_get_var(store, 0);
   if (!out || out->data.mode != nir_var_shader_out ||
       out->type != glsl_vec4_type() || out->data.location_frac ||
       out->data.driver_location || out->data.index ||
       store->src[1].ssa->num_components != 4 ||
       tex->def.num_components != 4)
      return false;

   if (!match_color(fs, store->src[1].ssa, &tex->def, false) &&
       !match_color(fs, store->src[1].ssa, &tex->def, true))
      return false;

   /* ... of a 2D lookup with no lod, offset, ... */
   const int c = nir_tex_instr_src_index(tex, nir_tex_src_coord);
   const int t = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
   const int s = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);
   const int b = nir_tex_instr_src_index(tex, nir_tex_src_bias);
   if (tex->op != (b < 0 ? nir_texop_tex : nir_texop_txb) ||
       tex->num_srcs != (b < 0 ? 3 : 4) ||
       c < 0 || t < 0 || s < 0 ||
       tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->coord_components != 2 ||
       tex->is_shadow || tex->is_sparse || tex->dest_type != nir_type_float32 ||
       !match_handle(tex->src[t].src.ssa, &fs->linear_tex) ||
       !match_handle(tex->src[s].src.ssa, &fs->linear_samp))
      return false;

   /* ... at an ordinary perspective varying, maybe clamped. */
   for (unsigned i = 0; i < 2; i++) {
      int coord, subset;
      if (!match_texcoord(fs, nir_scalar_resolved(tex->src[c].src.ssa, i),
                          i, &coord, &subset) ||
          (i && (coord != fs->info.tex[0].coord[0].u.index ||
                 subset != fs->linear_subset)))
         return false;
      fs->linear_subset = subset;
      fs->info.tex[0].coord[0].u.index = coord;
   }

   /* This was the number of plain TEX, which leaves out one with a bias. */
   fs->info.num_texs = 1;

   const unsigned coord = fs->info.tex[0].coord[0].u.index;
   fs->info.tex[0] = (struct lp_tgsi_texture_info) {
      .coord = { { .file = TGSI_FILE_INPUT, .swizzle = 0, .u.index = coord },
                 { .file = TGSI_FILE_INPUT, .swizzle = 1, .u.index = coord } },
      .target = TGSI_TEXTURE_2D,
      .modifier = LP_BLD_TEX_MODIFIER_NONE,
   };
   return true;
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
   shader->is_handle_copy = match_texture_copy(shader->base.ir.nir, shader);

   if (shader->is_handle_copy) {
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

