/*
 * Copyright © 2019 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#include "ir3_nir.h"

#include "util/u_vector.h"
#include <stdio.h>
#include <stdlib.h>

/**
 * A pass which detects tex instructions which are candidate to be executed
 * prior to FS shader start, and change them to nir_texop_tex_prefetch.
 */

typedef struct {
   nir_tex_instr *tex;
   enum ir3_bary bary;
} tex_prefetch_candidate;

typedef struct {
   struct u_vector candidates;
   uint32_t per_bary_candidates[IJ_COUNT];
} ir3_prefetch_state;

static int
coord_offset(nir_def *ssa, gl_system_value *bary_type)
{
   nir_instr *parent_instr = nir_def_instr(ssa);

   /* The coordinate of a texture sampling instruction eligible for
    * pre-fetch is either going to be a load_interpolated_input/
    * load_input, or a vec2 assembling non-swizzled components of
    * a load_interpolated_input/load_input (due to varying packing)
    */

   if (parent_instr->type == nir_instr_type_alu) {
      nir_alu_instr *alu = nir_instr_as_alu(parent_instr);

      static int s_chase = -1;
      if (s_chase < 0) {
         const char *cv = getenv("TU_PREFETCH_CHASE");
         s_chase = (cv && cv[0] == '1') ? 1 : 0;
      }
      if (s_chase && (alu->op == nir_op_mov || alu->op == nir_op_f2f32)) {
         int src_off = coord_offset(alu->src[0].src.ssa, bary_type);
         if (src_off < 0)
            return -1;
         unsigned base_swiz = alu->src[0].swizzle[0];
         for (unsigned i = 1; i < ssa->num_components; i++) {
            if (alu->src[0].swizzle[i] != base_swiz + i)
               return -1;
         }
         return src_off + (int)base_swiz;
      }

      if (alu->op != nir_op_vec2)
         return -1;

      int base_src_offset = coord_offset(alu->src[0].src.ssa, bary_type);
      if (base_src_offset < 0)
         return -1;

      int base_offset = base_src_offset + alu->src[0].swizzle[0];

      /* NOTE it might be possible to support more than 2D? */
      for (int i = 1; i < 2; i++) {
         int nth_src_offset = coord_offset(alu->src[i].src.ssa, bary_type);
         if (nth_src_offset < 0)
            return -1;
         int nth_offset = nth_src_offset + alu->src[i].swizzle[0];

         if (nth_offset != (base_offset + i))
            return -1;
      }

      return base_offset;
   }

   if (parent_instr->type != nir_instr_type_intrinsic)
      return -1;

   nir_intrinsic_instr *input = nir_instr_as_intrinsic(parent_instr);

   if (input->intrinsic != nir_intrinsic_load_interpolated_input)
      return -1;

   /* Happens with lowered load_barycentric_at_offset */
   if (!nir_src_is_intrinsic(input->src[0]))
      return -1;

   nir_intrinsic_instr *interp =
      nir_def_as_intrinsic(input->src[0].ssa);

   if (interp->intrinsic != nir_intrinsic_load_barycentric_pixel &&
       interp->intrinsic != nir_intrinsic_load_barycentric_sample &&
       interp->intrinsic != nir_intrinsic_load_barycentric_centroid)
      return -1;

   /* interpolation modes such as flat aren't covered by the other
    * test, we need to explicitly check for them here.
    */
   unsigned interp_mode = nir_intrinsic_interp_mode(interp);
   if (interp_mode != INTERP_MODE_NONE && interp_mode != INTERP_MODE_SMOOTH &&
       interp_mode != INTERP_MODE_NOPERSPECTIVE)
      return -1;

   /* we also need a const input offset: */
   if (!nir_src_is_const(input->src[1]))
      return -1;

   if (bary_type)
      *bary_type = ir3_nir_intrinsic_barycentric_sysval(interp);

   unsigned base = nir_src_as_uint(input->src[1]) + nir_intrinsic_base(input);
   unsigned comp = nir_intrinsic_component(input);

   return (4 * base) + comp;
}

int
ir3_nir_coord_offset(nir_def *ssa, gl_system_value *bary_type)
{

   assert(ssa->num_components == 2);
   if (bary_type)
      *bary_type = SYSTEM_VALUE_MAX;
   return coord_offset(ssa, bary_type);
}

static bool
has_src(nir_tex_instr *tex, nir_tex_src_type type)
{
   return nir_tex_instr_src_index(tex, type) >= 0;
}

static bool
ok_bindless_src(nir_tex_instr *tex, nir_tex_src_type type)
{
   int idx = nir_tex_instr_src_index(tex, type);
   assert(idx >= 0);
   nir_intrinsic_instr *bindless = ir3_bindless_resource(tex->src[idx].src);

   /* TODO from SP_FS_BINDLESS_PREFETCH[n] it looks like this limit should
    * be 1<<8 ?
    */
   return nir_src_is_const(bindless->src[0]) &&
          (nir_src_as_uint(bindless->src[0]) < (1 << 16));
}

/**
 * Check that we will be able to encode the tex/samp parameters
 * successfully.  These limits are based on the layout of
 * SP_FS_PREFETCH[n] and SP_FS_BINDLESS_PREFETCH[n], so at some
 * point (if those regs changes) they may become generation
 * specific.
 */
static bool
ok_tex_samp(nir_tex_instr *tex)
{
   if (has_src(tex, nir_tex_src_texture_handle)) {
      /* bindless case: */

      assert(has_src(tex, nir_tex_src_sampler_handle));

      return ok_bindless_src(tex, nir_tex_src_texture_handle) &&
             ok_bindless_src(tex, nir_tex_src_sampler_handle);
   } else {
      assert(!has_src(tex, nir_tex_src_texture_offset));
      assert(!has_src(tex, nir_tex_src_sampler_offset));

      return (tex->texture_index <= 0x1f) && (tex->sampler_index <= 0xf);
   }
}

static bool
lower_tex_prefetch_block(nir_block *block, ir3_prefetch_state *state)
{
   bool progress = false;

   nir_foreach_instr_safe (instr, block) {
      if (instr->type != nir_instr_type_tex)
         continue;

      static int s_pfa = -1;
      static FILE *s_pff = NULL;
      if (s_pfa < 0) {
         const char *v = getenv("TU_PREFETCH_AUDIT");
         s_pfa = (v && v[0] == '1') ? 1 : 0;
         if (s_pfa) s_pff = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/prefetch_audit.tsv", "w");
      }
      static int s_pf_txl0 = -1;
      if (s_pf_txl0 < 0) {
         const char *ev = getenv("TU_PREFETCH_TXL0");
         s_pf_txl0 = (ev && ev[0] == '1') ? 1 : 0;
      }
      nir_tex_instr *tex = nir_instr_as_tex(instr);
      bool is_txl0 = false;
      if (tex->op == nir_texop_txl && s_pf_txl0) {
         int lidx = nir_tex_instr_src_index(tex, nir_tex_src_lod);
         if (lidx >= 0 && nir_src_is_const(tex->src[lidx].src) &&
             nir_src_as_float(tex->src[lidx].src) == 0.0f) {
            is_txl0 = true;
         }
      }
      if (tex->op != nir_texop_tex && !is_txl0) {
         if (s_pff) { fprintf(s_pff, "rej_op=%d\n", (int)tex->op); fflush(s_pff); }
         continue;
      }

      if (has_src(tex, nir_tex_src_bias) || (!is_txl0 && has_src(tex, nir_tex_src_lod)) ||
          has_src(tex, nir_tex_src_comparator) ||
          has_src(tex, nir_tex_src_projector) ||
          has_src(tex, nir_tex_src_offset) || has_src(tex, nir_tex_src_ddx) ||
          has_src(tex, nir_tex_src_ddy) || has_src(tex, nir_tex_src_ms_index) ||
          has_src(tex, nir_tex_src_texture_offset) ||
          has_src(tex, nir_tex_src_sampler_offset)) {
         if (s_pff) { fprintf(s_pff, "rej_src\n"); fflush(s_pff); }
         continue;
      }

      /* only prefetch for simple 2d tex fetch case */
      if (tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
          tex->is_sparse) {
         if (s_pff) { fprintf(s_pff, "rej_dim=%d_arr=%d\n", (int)tex->sampler_dim, tex->is_array); fflush(s_pff); }
         continue;
      }

      if (!ok_tex_samp(tex)) {
         if (s_pff) { fprintf(s_pff, "rej_texsamp_bindless=%d\n", has_src(tex, nir_tex_src_texture_handle)); fflush(s_pff); }
         continue;
      }

      int idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      /* First source should be the sampling coordinate. */
      nir_tex_src *coord = &tex->src[idx];

      gl_system_value bary_type;
      int coff = ir3_nir_coord_offset(coord->src.ssa, &bary_type);
      if (s_pff) {
         fprintf(s_pff, "%s_parent=%d\n", coff >= 0 ? "OK" : "rej_coord", (int)nir_def_instr(coord->src.ssa)->type);
         fflush(s_pff);
      }
      if (coff >= 0) {
         enum ir3_bary bary = bary_type - SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL;
         state->per_bary_candidates[bary]++;

         tex_prefetch_candidate *candidate = u_vector_add(&state->candidates);
         candidate->tex = tex;
         candidate->bary = bary;

         progress |= true;
      }
   }

   return progress;
}

static bool
lower_tex_prefetch_func(nir_function_impl *impl, ir3_prefetch_state *state)
{
   /* Only instructions in the the outer-most block are considered eligible for
    * pre-dispatch, because they need to be move-able to the beginning of the
    * shader to avoid locking down the register holding the pre-fetched result
    * for too long. However if there is a preamble we should skip the preamble
    * and only look in the first block after the preamble instead, because that
    * corresponds to the first block in the original program and texture fetches
    * in the preamble are never pre-dispatchable.
    */
   nir_block *block = nir_start_block(impl);

   nir_if *nif = nir_block_get_following_if(block);
   if (nif) {
      nir_instr *cond = nir_def_instr(nif->condition.ssa);
      if (cond->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(cond)->intrinsic ==
          nir_intrinsic_preamble_start_ir3) {
         block = nir_cf_node_as_block(nir_cf_node_next(&nif->cf_node));
      }
   }

   bool progress = lower_tex_prefetch_block(block, state);

   return nir_progress(progress, impl, nir_metadata_control_flow);
}

bool
ir3_nir_lower_tex_prefetch(nir_shader *shader,
                           enum ir3_bary *prefetch_bary_type)
{
   bool progress = false;

   assert(shader->info.stage == MESA_SHADER_FRAGMENT);

   ir3_prefetch_state state = {};
   u_vector_init(&state.candidates, 4, sizeof(tex_prefetch_candidate));

   nir_foreach_function (function, shader) {
      /* Only texture sampling instructions inside the main function
       * are eligible for pre-dispatch.
       */
      if (!function->impl || !function->is_entrypoint)
         continue;

      progress |= lower_tex_prefetch_func(function->impl, &state);
   }

   if (progress) {
      /* We cannot prefetch tex ops that use different interpolation modes,
       * so we have to choose a single mode to prefetch. We select the
       * interpolation mode that would allow us to prefetch the most tex ops.
       */
      uint32_t max_tex_with_bary = 0;
      uint32_t chosen_bary = 0;
      for (int i = 0; i < IJ_COUNT; i++) {
         if (state.per_bary_candidates[i] > max_tex_with_bary) {
            max_tex_with_bary = state.per_bary_candidates[i];
            chosen_bary = i;
         }
      }

      tex_prefetch_candidate *candidate;
      u_vector_foreach(candidate, &state.candidates) {
         if (candidate->bary == chosen_bary) {
            int lidx = nir_tex_instr_src_index(candidate->tex, nir_tex_src_lod);
            if (lidx >= 0)
               nir_tex_instr_remove_src(candidate->tex, lidx);
            candidate->tex->op = nir_texop_tex_prefetch;
         }
      }

      *prefetch_bary_type = chosen_bary;
   } else {
      *prefetch_bary_type = IJ_COUNT;
   }

   u_vector_finish(&state.candidates);

   return progress;
}
