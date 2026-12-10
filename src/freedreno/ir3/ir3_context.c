/*
 * Copyright © 2015-2018 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include "ir3_context.h"
#include "ir3_compiler.h"
#include "ir3_image.h"
#include "ir3_nir.h"
#include "ir3_shader.h"
#include "nir.h"
#include "nir_intrinsics_indices.h"
#include "util/u_math.h"

static bool
should_lower_undef(nir_undef_instr *undef)
{
   return undef->def.bit_size == 1;
}

/* PONS v123 (TU_V123_CS bitmask, default 0).
 *  bit 0 (1): CS: hoist the backward slice of an if condition (pure ALU /
 *             load_const only) out of the merge block of the preceding if into
 *             the block before that if.  The compare->branch latency (6 cycles
 *             on a6xx-a8xx) then overlaps the earlier if instead of being paid
 *             as nops right before the branch (typ. loop latch "i += N;
 *             if (i >= n) break;" after an inner if).
 *  bit 1 (2): same for all other stages.
 *  bit 2 (4): CS: after a small if/else (no loops/jumps, <= 16 instrs), move
 *             up to 8 leading divergent pure-ALU instrs of the merge block
 *             whose sources are available before the if into the block before
 *             the if (fills the ALU->tex/branch nops at the top of both
 *             branches, e.g. the 0673_cs Hi-Z "lod 0 ? t#4 : t#6" sample).
 *  bit 3 (8): same for all other stages (<= 8 instrs, <= 6 moved).
 * Exact: the same ALU ops are evaluated on the same SSA values; at most they
 * are evaluated speculatively (pure ALU has no side effects).  Loop-carried
 * updates (phi users) are cloned (bit 0) or left alone (bit 2) so old/new
 * induction values never overlap.  Recommended: TU_V123_CS=5 (CS only).
 */
unsigned
pons_v123_cs_bits(void)
{
   static int s = -1;
   if (s < 0) {
      const char *v = getenv("TU_V123_CS");
      s = (v && v[0]) ? atoi(v) : 0;
   }
   return (unsigned)s;
}

static bool
pons_v123_collect(nir_instr *instr, nir_block *bm, nir_block *bp,
                  struct set *slice, unsigned *budget)
{
   if (instr->block != bm)
      return nir_block_dominates(instr->block, bp);
   if (_mesa_set_search(slice, instr))
      return true;
   if (*budget == 0)
      return false;
   (*budget)--;
   if (instr->type == nir_instr_type_load_const) {
      _mesa_set_add(slice, instr);
      return true;
   }
   if (instr->type != nir_instr_type_alu)
      return false;
   nir_alu_instr *alu = nir_instr_as_alu(instr);
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
      if (!pons_v123_collect(nir_def_instr(alu->src[i].src.ssa), bm, bp, slice,
                             budget))
         return false;
   }
   _mesa_set_add(slice, instr);
   return true;
}

/* true if the if contains a loop: hoisting a predicate across a whole inner
 * loop gains nothing and costs predicate registers (reloads at back edges).
 */
static bool
pons_v123_if_has_loop(nir_cf_node *nif)
{
   nir_foreach_block_in_cf_node (b, nif) {
      for (nir_cf_node *p = b->cf_node.parent; p && p != nif; p = p->parent) {
         if (p->type == nir_cf_node_loop)
            return true;
      }
   }
   return false;
}

static nir_def *
pons_v123_def(nir_instr *instr)
{
   if (instr->type == nir_instr_type_alu)
      return &nir_instr_as_alu(instr)->def;
   return &nir_instr_as_load_const(instr)->def;
}

static int
pons_v123_index(nir_instr **arr, unsigned n, nir_instr *instr)
{
   for (unsigned i = 0; i < n; i++)
      if (arr[i] == instr)
         return (int)i;
   return -1;
}

/* bit 2/3: small if/else (no loops/jumps, <= 8 instrs) followed by a merge
 * block: move up to 6 leading pure-ALU instrs of the merge block whose
 * sources are available before the if into the block before the if.  They
 * then fill the ALU->tex/branch latency nops at the start of each branch
 * (e.g. 0673_cs Hi-Z "lod 0 ? t#4 : t#6" sample).  No jumps in the if, so the
 * merge block post-dominates: nothing is speculated.
 */
static bool
pons_v123_small_if(nir_cf_node *node, unsigned limit)
{
   unsigned n = 0;
   nir_foreach_block_in_cf_node (b, node) {
      for (nir_cf_node *p = b->cf_node.parent; p && p != node; p = p->parent) {
         if (p->type == nir_cf_node_loop)
            return false;
      }
      nir_foreach_instr (instr, b) {
         if (instr->type == nir_instr_type_jump)
            return false;
         if (instr->type != nir_instr_type_phi)
            n++;
      }
   }
   return n <= limit;
}

static bool
pons_v123_hoist_merge_alu(nir_block *bm, nir_block *bp, bool big)
{
   unsigned moved = 0, scanned = 0;
   nir_foreach_instr_safe (instr, bm) {
      if (moved >= (big ? 8u : 6u) || ++scanned > (big ? 32u : 24u))
         break;
      if (instr->type != nir_instr_type_alu)
         continue;
      nir_alu_instr *alu = nir_instr_as_alu(instr);
      /* uniform -> scalar ALU (doesn't fill vector nops); phi users ->
       * loop-carried update, hoisting it would overlap old/new values and
       * force a copy on the back edge.
       */
      if (!alu->def.divergent)
         continue;
      bool ok = true;
      nir_foreach_use (use, &alu->def) {
         if (nir_src_use_instr(use)->type == nir_instr_type_phi)
            ok = false;
      }
      for (unsigned k = 0; ok && k < nir_op_infos[alu->op].num_inputs; k++) {
         nir_instr *si = nir_def_instr(alu->src[k].src.ssa);
         if (!nir_block_dominates(si->block, bp) &&
             si->type != nir_instr_type_load_const)
            ok = false;
      }
      if (!ok)
         continue;
      for (unsigned k = 0; k < nir_op_infos[alu->op].num_inputs; k++) {
         nir_instr *si = nir_def_instr(alu->src[k].src.ssa);
         if (si->block == bm)
            nir_instr_move(nir_after_block(bp), si);
      }
      nir_instr_move(nir_after_block(bp), instr);
      moved++;
   }
   return moved > 0;
}

/* Move (or, when the value has other users, clone) the slice so that live
 * ranges of values used outside the slice are not extended (e.g. a loop
 * induction "i + 256" feeding both the exit compare and the phi).
 */
static bool
pons_v123_hoist_branch_cond(nir_shader *s, unsigned mode)
{
   bool progress = false;
   struct set *slice = _mesa_pointer_set_create(NULL);
   nir_divergence_analysis(s);
   nir_foreach_function_impl (impl, s) {
      bool impl_progress = false;
      nir_metadata_require(impl, nir_metadata_dominance);
      nir_foreach_block (bm, impl) {
         nir_cf_node *next = nir_cf_node_next(&bm->cf_node);
         nir_cf_node *prev = nir_cf_node_prev(&bm->cf_node);
         if ((mode & 2) && prev && prev->type == nir_cf_node_if &&
             pons_v123_small_if(prev, (mode & 4) ? 16 : 8)) {
            impl_progress |= pons_v123_hoist_merge_alu(
               bm, nir_cf_node_as_block(nir_cf_node_prev(prev)), mode & 4);
         }
         if (!(mode & 1) || !next || next->type != nir_cf_node_if || !prev ||
             prev->type != nir_cf_node_if)
            continue;
         nir_if *nif = nir_cf_node_as_if(next);
         nir_instr *ci = nir_def_instr(nif->condition.ssa);
         if (ci->block != bm)
            continue;
         /* uniform conditions go to the scalar ALU ((ss), no nops) */
         if (pons_v123_if_has_loop(prev) ||
             !nir_src_is_divergent(&nif->condition))
            continue;
         nir_block *bp = nir_cf_node_as_block(nir_cf_node_prev(prev));
         _mesa_set_clear(slice, NULL);
         unsigned budget = 12;
         if (!pons_v123_collect(ci, bm, bp, slice, &budget))
            continue;
         nir_instr *arr[16];
         bool excl[16];
         nir_def *repl[16];
         unsigned n = 0;
         nir_foreach_instr (instr, bm) {
            if (_mesa_set_search(slice, instr))
               arr[n++] = instr;
         }
         unsigned clones = 0;
         for (int i = (int)n - 1; i >= 0; i--) {
            bool ex = true;
            nir_foreach_use_including_if (use, pons_v123_def(arr[i])) {
               if (nir_src_is_if(use)) {
                  if (nir_src_use_if(use) != nif)
                     ex = false;
               } else {
                  int j = pons_v123_index(arr, n, nir_src_use_instr(use));
                  if (j < 0 || !excl[j])
                     ex = false;
               }
            }
            excl[i] = ex;
            clones += !ex;
         }
         if (clones > 4)
            continue;
         for (unsigned i = 0; i < n; i++) {
            nir_instr *instr = arr[i];
            if (!excl[i]) {
               instr = nir_instr_clone(s, arr[i]);
               nir_instr_insert(nir_after_block(bp), instr);
            } else {
               nir_instr_move(nir_after_block(bp), instr);
            }
            repl[i] = pons_v123_def(instr);
            if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               for (unsigned k = 0; k < nir_op_infos[alu->op].num_inputs; k++) {
                  int j = pons_v123_index(arr, n, nir_def_instr(alu->src[k].src.ssa));
                  if (j >= 0 && !excl[j])
                     nir_src_rewrite(&alu->src[k].src, repl[j]);
               }
            }
         }
         int r = pons_v123_index(arr, n, ci);
         if (r >= 0 && !excl[r])
            nir_src_rewrite(&nif->condition, repl[r]);
         impl_progress = true;
      }
      progress |= nir_progress(impl_progress, impl, nir_metadata_control_flow);
   }
   _mesa_set_destroy(slice, NULL);
   return progress;
}

struct ir3_context *
ir3_context_init(struct ir3_compiler *compiler, struct ir3_shader *shader,
                 struct ir3_shader_variant *so)
{
   MESA_TRACE_FUNC();

   struct ir3_context *ctx = rzalloc(NULL, struct ir3_context);

   if (compiler->gen == 4) {
      if (so->type == MESA_SHADER_VERTEX) {
         ctx->astc_srgb = so->key.vastc_srgb;
         memcpy(ctx->sampler_swizzles, so->key.vsampler_swizzles, sizeof(ctx->sampler_swizzles));
      } else if (so->type == MESA_SHADER_FRAGMENT ||
            ir3_shader_compute(so)) {
         ctx->astc_srgb = so->key.fastc_srgb;
         memcpy(ctx->sampler_swizzles, so->key.fsampler_swizzles, sizeof(ctx->sampler_swizzles));
      }
   } else if (compiler->gen == 3) {
      if (so->type == MESA_SHADER_VERTEX) {
         ctx->samples = so->key.vsamples;
      } else if (so->type == MESA_SHADER_FRAGMENT) {
         ctx->samples = so->key.fsamples;
      }
   }

   if (compiler->gen >= 6) {
      ctx->funcs = &ir3_a6xx_funcs;
   } else if (compiler->gen >= 4) {
      ctx->funcs = &ir3_a4xx_funcs;
   }

   ctx->compiler = compiler;
   ctx->so = so;
   ctx->def_ht =
      _mesa_hash_table_create(ctx, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->block_ht =
      _mesa_hash_table_create(ctx, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->continue_block_ht =
      _mesa_hash_table_create(ctx, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->sel_cond_conversions =
      _mesa_hash_table_create(ctx, _mesa_hash_pointer, _mesa_key_pointer_equal);
   ctx->predicate_conversions = _mesa_pointer_hash_table_create(ctx);

   /* TODO: maybe generate some sort of bitmask of what key
    * lowers vs what shader has (ie. no need to lower
    * texture clamp lowering if no texture sample instrs)..
    * although should be done further up the stack to avoid
    * creating duplicate variants..
    */

   ctx->s = nir_shader_clone(ctx, shader->nir);
   ir3_nir_lower_variant(so, &shader->options.nir_options, ctx->s);

   bool progress = false;
   bool needs_late_alg = false;

   /* We want to lower nir_op_imul as late as possible, to catch also
    * those generated by earlier passes (e.g,
    * nir_lower_locals_to_regs).  However, we want a final swing of a
    * few passes to have a chance at optimizing the result.
    */
   NIR_PASS(progress, ctx->s, ir3_nir_lower_imul);
   while (progress) {
      progress = false;
      NIR_PASS(progress, ctx->s, nir_opt_algebraic);
      NIR_PASS(progress, ctx->s, nir_opt_copy_prop_vars);
      NIR_PASS(progress, ctx->s, nir_opt_dead_write_vars);
      NIR_PASS(progress, ctx->s, nir_opt_dce);
      NIR_PASS(progress, ctx->s, nir_opt_constant_folding);
      needs_late_alg = true;
   }

   /* nir_opt_algebraic() above would have unfused our fmads, re-fuse them.
    * Loop, since it may also have re-formed fmulz that late fuses into fmadz.
    */
   if (needs_late_alg) {
      bool late_progress;
      do {
         late_progress = false;
         NIR_PASS(late_progress, ctx->s, nir_opt_algebraic_late);
      } while (late_progress);
      NIR_PASS(progress, ctx->s, nir_opt_dce);
   }

   /* This must run after the last nir_opt_algebraic or it gets undone. */
   if (compiler->has_branch_and_or)
      NIR_PASS(_, ctx->s, ir3_nir_opt_branch_and_or_not);

   if (compiler->has_bitwise_triops) {
      bool triops_progress = false;
      NIR_PASS(triops_progress, ctx->s, ir3_nir_opt_triops_bitwise);

      if (triops_progress) {
         NIR_PASS(_, ctx->s, nir_opt_dce);
      }
   }

   /* Enable the texture pre-fetch feature only a4xx onwards.  But
    * only enable it on generations that have been tested:
    */
   if ((so->type == MESA_SHADER_FRAGMENT) && compiler->info->props.has_fs_tex_prefetch) {
      NIR_PASS(_, ctx->s, ir3_nir_lower_tex_prefetch, &so->prefetch_bary_type);
   }

   /* We are generally fine with undefs. However, booleans are only allowed to
    * contain 0/1 but are stored in 16b registers. Undefs may cause such
    * registers to be uninitialized and contain values other than 0/1. This
    * especially happens with undef booleans in phi srcs, which are explicitly
    * left uninitialized. In general, such non-0/1 values don't cause problems
    * because we mostly use booleans by comparing them to 0. However, they do
    * cause problems in special cases like `inot(x)` which we lower to `sub(1,
    * x)` which only works if true==1. Lower 1b undefs to zero to make sure
    * booleans always contain a valid value.
    */
   NIR_PASS(_, ctx->s, nir_lower_undef_to_zero, should_lower_undef);

   bool ctx_has_loop = false;
   if (ctx->s->info.stage == MESA_SHADER_FRAGMENT) {
      nir_foreach_function_impl(impl_l, ctx->s) {
         nir_foreach_block(blk_l, impl_l) {
            if (blk_l->cf_node.parent && blk_l->cf_node.parent->type == nir_cf_node_loop) {
               ctx_has_loop = true;
               break;
            }
         }
         if (ctx_has_loop) break;
      }
   }
   bool vectorized = false;
   NIR_PASS(vectorized, ctx->s, nir_opt_vectorize, ir3_nir_vectorize_filter,
            (void *)(uintptr_t)ctx_has_loop);

   if (vectorized) {
      NIR_PASS(_, ctx->s, nir_opt_undef);
      NIR_PASS(_, ctx->s, nir_opt_copy_prop);
      NIR_PASS(_, ctx->s, nir_opt_dce);

      /* nir_opt_vectorize could replace swizzled movs with vectorized movs in a
       * different block. If this happens with swizzled movs in a then block, it
       * could leave this block empty. ir3 assumes only the else block can be
       * empty (e.g., when lowering predicates) so make sure ifs are in that
       * canonical form again.
       */
      NIR_PASS(_, ctx->s, nir_opt_if, 0);
   }

   {
      static int s_pv_sink = -1;
      if (s_pv_sink < 0) {
         const char *v = getenv("TU_POSTVEC_SINK");
         s_pv_sink = (v && v[0] >= '1' && v[0] <= '4') ? (v[0] - '0') : 0;
      }
      int eff_pv_sink = (pons_occ_rescue_pass && pons_v134_light_rescue != 2) ? 2 : s_pv_sink;
      if (eff_pv_sink >= 1 && ctx->s->info.stage == MESA_SHADER_FRAGMENT &&
          (eff_pv_sink != 4 || ctx_has_loop)) {
         nir_move_options mopts = nir_move_const_undef | nir_move_copies |
                                  nir_move_alu | nir_move_comparisons |
                                  nir_dont_move_byte_word_vecs;
         if (eff_pv_sink >= 2)
            mopts |= nir_move_load_ubo | nir_move_load_input;
         if (eff_pv_sink == 3)
            mopts |= nir_move_load_ssbo;
         NIR_PASS(_, ctx->s, nir_opt_sink, mopts);
      }
   }

   {
      unsigned v123 = pons_v123_cs_bits() >>
         (ctx->s->info.stage == MESA_SHADER_COMPUTE ? 0 : 1);
      unsigned v123_mode = (v123 & 1) | ((v123 >> 1) & 2) |
         (ctx->s->info.stage == MESA_SHADER_COMPUTE ? 4 : 0);
      if (v123_mode & 3)
         NIR_PASS(_, ctx->s, pons_v123_hoist_branch_cond, v123_mode);
   }

   NIR_PASS(progress, ctx->s, nir_convert_to_lcssa, true, true);

   /* This has to go at the absolute end to make sure that all SSA defs are
    * correctly marked.
    */
   nir_divergence_analysis(ctx->s);

   /* Super crude heuristic to limit # of tex prefetch in small
    * shaders.  This completely ignores loops.. but that's really
    * not the worst of it's problems.  (A frag shader that has
    * loops is probably going to be big enough to not trigger a
    * lower threshold.)
    *
    *   1) probably want to do this in terms of ir3 instructions
    *   2) probably really want to decide this after scheduling
    *      (or at least pre-RA sched) so we have a rough idea about
    *      nops, and don't count things that get cp'd away
    *   3) blob seems to use higher thresholds with a mix of more
    *      SFU instructions.  Which partly makes sense, more SFU
    *      instructions probably means you want to get the real
    *      shader started sooner, but that considers where in the
    *      shader the SFU instructions are, which blob doesn't seem
    *      to do.
    *
    * This uses more conservative thresholds assuming a more alu
    * than sfu heavy instruction mix.
    */
   if (so->type == MESA_SHADER_FRAGMENT) {
      nir_function_impl *fxn = nir_shader_get_entrypoint(ctx->s);

      unsigned instruction_count = 0;
      nir_foreach_block (block, fxn) {
         nir_foreach_instr (instr, block) {
            /* Vectorized ALU instructions expand to one scalar instruction per
             * component.
             */
            if (instr->type == nir_instr_type_alu)
               instruction_count += nir_instr_as_alu(instr)->def.num_components;
            else
               instruction_count++;
         }
      }

      if (instruction_count < 50) {
         ctx->prefetch_limit = 2;
      } else if (instruction_count < 70) {
         ctx->prefetch_limit = 3;
      } else {
         ctx->prefetch_limit = IR3_MAX_SAMPLER_PREFETCH;
      }
   }

   if (shader_debug_enabled(so->type, ctx->s->info.internal) ||
                            ir3_shader_bisect_disasm_select(so)) {
      mesa_logi("NIR (final form) for %s shader %s:", ir3_shader_stage(so),
                so->name);
      nir_log_shaderi(ctx->s);
   }

   ir3_ibo_mapping_init(&so->image_mapping, ctx->s->info.num_textures);

   return ctx;
}

void
ir3_context_free(struct ir3_context *ctx)
{
   ralloc_free(ctx);
}

/*
 * Misc helpers
 */

/* allocate a n element value array (to be populated by caller) and
 * insert in def_ht
 */
struct ir3_instruction **
ir3_get_dst_ssa(struct ir3_context *ctx, nir_def *dst, unsigned n)
{
   struct ir3_instruction **value =
      ralloc_array(ctx->def_ht, struct ir3_instruction *, n);
   _mesa_hash_table_insert(ctx->def_ht, dst, value);
   return value;
}

struct ir3_instruction **
ir3_get_def(struct ir3_context *ctx, nir_def *def, unsigned n)
{
   struct ir3_instruction **value = ir3_get_dst_ssa(ctx, def, n);

   compile_assert(ctx, !ctx->last_dst);
   ctx->last_dst = value;
   ctx->last_dst_n = n;

   return value;
}

struct ir3_instruction *const *
ir3_get_src_maybe_shared(struct ir3_context *ctx, nir_src *src)
{
   struct hash_entry *entry;
   entry = _mesa_hash_table_search(ctx->def_ht, src->ssa);
   compile_assert(ctx, entry);
   return entry->data;
}

static struct ir3_instruction *
get_shared(struct ir3_builder *build, struct ir3_instruction *src, bool shared)
{
   if (!!(src->dsts[0]->flags & IR3_REG_SHARED) != shared) {
      if (src->opc == OPC_META_COLLECT) {
         /* We can't mov the result of a collect so mov its sources and create a
          * new collect.
          */
         struct ir3_instruction *new_srcs[src->srcs_count];

         for (unsigned i = 0; i < src->srcs_count; i++) {
            new_srcs[i] = get_shared(build, src->srcs[i]->def->instr, shared);
         }

         return ir3_create_collect(build, new_srcs, src->srcs_count);
      }

      struct ir3_instruction *mov =
         ir3_MOV(build, src,
                 (src->dsts[0]->flags & IR3_REG_HALF) ? TYPE_U16 : TYPE_U32);
      mov->dsts[0]->flags &= ~IR3_REG_SHARED;
      mov->dsts[0]->flags |= COND(shared, IR3_REG_SHARED);
      return mov;
   }

   return src;
}

struct ir3_instruction *const *
ir3_get_src_shared(struct ir3_context *ctx, nir_src *src, bool shared)
{
   unsigned num_components = nir_src_num_components(*src);
   struct ir3_instruction *const *value = ir3_get_src_maybe_shared(ctx, src);
   bool mismatch = false;
   for (unsigned i = 0; i < nir_src_num_components(*src); i++) {
      if (!!(value[i]->dsts[0]->flags & IR3_REG_SHARED) != shared) {
         mismatch = true;
         break;
      }
   }

   if (!mismatch)
      return value;

   struct ir3_instruction **new_value =
      ralloc_array(ctx, struct ir3_instruction *, num_components);
   for (unsigned i = 0; i < num_components; i++)
      new_value[i] = get_shared(&ctx->build, value[i], shared);

   return new_value;
}

void
ir3_put_def(struct ir3_context *ctx, nir_def *def)
{
   unsigned bit_size = ir3_bitsize(ctx, def->bit_size);

   if (bit_size <= 16) {
      for (unsigned i = 0; i < ctx->last_dst_n; i++) {
         struct ir3_instruction *dst = ctx->last_dst[i];
         ir3_set_dst_type(dst, true);
         ir3_fixup_src_type(dst);
         if (dst->opc == OPC_META_SPLIT) {
            ir3_set_dst_type(ssa(dst->srcs[0]), true);
            ir3_fixup_src_type(ssa(dst->srcs[0]));
            dst->srcs[0]->flags |= IR3_REG_HALF;
         }
      }
   }

   ctx->last_dst = NULL;
   ctx->last_dst_n = 0;
}

NORETURN void
ir3_context_error(struct ir3_context *ctx, const char *format, ...)
{
   struct hash_table *errors = NULL;
   va_list ap;
   va_start(ap, format);
   if (ctx->cur_instr) {
      errors = _mesa_hash_table_create(NULL, _mesa_hash_pointer,
                                       _mesa_key_pointer_equal);
      char *msg = ralloc_vasprintf(errors, format, ap);
      _mesa_hash_table_insert(errors, ctx->cur_instr, msg);
   } else {
      mesa_loge_v(format, ap);
   }
   va_end(ap);
   nir_log_shader_annotated(ctx->s, errors);
   ralloc_free(errors);
   ctx->error = true;

   /* Make sure this is really NORETURN, even on release builds where
    * UNREACHABLE might fall-through.
    */
   abort();
}

static struct ir3_instruction *
create_addr0(struct ir3_builder *build, struct ir3_instruction *src, int align)
{
   struct ir3_instruction *instr, *immed;

   instr = ir3_COV(build, src, TYPE_U32, TYPE_S16);
   bool shared = (src->dsts[0]->flags & IR3_REG_SHARED);

   switch (align) {
   case 1:
      /* src *= 1: */
      break;
   case 2:
      /* src *= 2	=> src <<= 1: */
      immed = create_immed_typed_shared(build, 1, TYPE_S16, shared);
      instr = ir3_SHL_B(build, instr, 0, immed, 0);
      break;
   case 3:
      /* src *= 3: */
      immed = create_immed_typed_shared(build, 3, TYPE_S16, shared);
      instr = ir3_MULL_U(build, instr, 0, immed, 0);
      break;
   case 4:
      /* src *= 4 => src <<= 2: */
      immed = create_immed_typed_shared(build, 2, TYPE_S16, shared);
      instr = ir3_SHL_B(build, instr, 0, immed, 0);
      break;
   case 8:
      /* src *= 8 => src <<= 3: */
      immed = create_immed_typed_shared(build, 3, TYPE_S16, shared);
      instr = ir3_SHL_B(build, instr, 0, immed, 0);
      break;
   default:
      UNREACHABLE("bad align");
      return NULL;
   }

   instr->dsts[0]->flags |= IR3_REG_HALF;

   instr = ir3_MOV(build, instr, TYPE_S16);
   instr->dsts[0]->num = regid(REG_A0, 0);
   instr->dsts[0]->flags &= ~IR3_REG_SHARED;

   return instr;
}

/* caches addr values to avoid generating multiple cov/shl/mova
 * sequences for each use of a given NIR level src as address
 */
struct ir3_instruction *
ir3_get_addr0(struct ir3_context *ctx, struct ir3_instruction *src, int align)
{
   struct ir3_instruction *addr;
   unsigned idx = align - 1;

   compile_assert(ctx, idx < ARRAY_SIZE(ctx->addr0_ht));

   if (!ctx->addr0_ht[idx]) {
      ctx->addr0_ht[idx] = _mesa_hash_table_create(ctx, _mesa_hash_pointer,
                                                   _mesa_key_pointer_equal);
   } else {
      struct hash_entry *entry;
      entry = _mesa_hash_table_search(ctx->addr0_ht[idx], src);
      if (entry)
         return entry->data;
   }

   addr = create_addr0(&ctx->build, src, align);
   _mesa_hash_table_insert(ctx->addr0_ht[idx], src, addr);

   return addr;
}

struct ir3_instruction *
ir3_get_predicate(struct ir3_context *ctx, struct ir3_instruction *src)
{
   src = ir3_get_cond_for_nonzero_compare(src);

   struct hash_entry *src_entry =
      _mesa_hash_table_search(ctx->predicate_conversions, src);
   if (src_entry)
      return src_entry->data;

   struct ir3_builder b = ir3_builder_at(ir3_after_instr_and_phis(src));
   struct ir3_instruction *cond;

   /* NOTE: we use cpms.s.ne x, 0 to move x into a predicate register */
   struct ir3_instruction *zero =
      create_immed_typed_shared(&b, 0, is_half(src) ? TYPE_U16 : TYPE_U32,
                                src->dsts[0]->flags & IR3_REG_SHARED);
   cond = ir3_CMPS_S(&b, src, 0, zero, 0);
   cond->cat2.condition = IR3_COND_NE;

   /* condition always goes in predicate register: */
   cond->dsts[0]->flags |= IR3_REG_PREDICATE;

   /* The builders will mark the dst as shared when both srcs are shared.
    * Predicates can't be shared but do support the scalar ALU when marked as
    * uniform.
    */
   if (cond->dsts[0]->flags & IR3_REG_SHARED) {
      cond->dsts[0]->flags &= ~IR3_REG_SHARED;

      if (ctx->compiler->info->props.has_scalar_predicates) {
         cond->dsts[0]->flags |= IR3_REG_UNIFORM;
      }
   }

   _mesa_hash_table_insert(ctx->predicate_conversions, src, cond);

   /* If we are currently emitting instructions after src, update the context
    * builder to point after the predicate conversion. Otherwise, we will insert
    * its uses before its def.
    */
   if (ctx->build.cursor.option == IR3_CURSOR_AFTER_INSTR &&
       ctx->build.cursor.instr == src) {
      ctx->build = b;
   }

   return cond;
}

/*
 * Array helpers
 */

void
ir3_declare_array(struct ir3_context *ctx, nir_intrinsic_instr *decl)
{
   struct ir3_array *arr = rzalloc(ctx, struct ir3_array);
   arr->id = ++ctx->num_arrays;
   /* NOTE: sometimes we get non array regs, for example for arrays of
    * length 1.  See fs-const-array-of-struct-of-array.shader_test.  So
    * treat a non-array as if it was an array of length 1.
    *
    * It would be nice if there was a nir pass to convert arrays of
    * length 1 to ssa.
    */
   arr->length = nir_intrinsic_num_components(decl) *
                 MAX2(1, nir_intrinsic_num_array_elems(decl));

   compile_assert(ctx, arr->length > 0);
   arr->r = &decl->def;
   arr->half = ir3_bitsize(ctx, nir_intrinsic_bit_size(decl)) <= 16;
   list_addtail(&arr->node, &ctx->ir->array_list);
}

struct ir3_array *
ir3_get_array(struct ir3_context *ctx, nir_def *reg)
{
   foreach_array (arr, &ctx->ir->array_list) {
      if (arr->r == reg)
         return arr;
   }
   ir3_context_error(ctx, "bogus reg: r%d\n", reg->index);
   return NULL;
}

/* relative (indirect) if address!=NULL */
struct ir3_instruction *
ir3_create_array_load(struct ir3_context *ctx, struct ir3_array *arr, int n,
                      struct ir3_instruction *address)
{
   struct ir3_block *block = ctx->block;
   struct ir3_instruction *mov;
   struct ir3_register *src;
   unsigned flags = 0;

   mov = ir3_build_instr(&ctx->build, OPC_MOV, 1, 1);
   if (arr->half) {
      mov->cat1.src_type = TYPE_U16;
      mov->cat1.dst_type = TYPE_U16;
      flags |= IR3_REG_HALF;
   } else {
      mov->cat1.src_type = TYPE_U32;
      mov->cat1.dst_type = TYPE_U32;
   }

   mov->barrier_class = IR3_BARRIER_ARRAY_R;
   mov->barrier_conflict = IR3_BARRIER_ARRAY_W;
   __ssa_dst(mov)->flags |= flags;
   src = ir3_src_create(mov, 0,
                        IR3_REG_ARRAY | COND(address, IR3_REG_RELATIV) | flags);
   src->def = (arr->last_write && arr->last_write->instr->block == block)
                 ? arr->last_write
                 : NULL;
   src->size = arr->length;
   src->array.id = arr->id;
   src->array.offset = n;
   src->array.base = INVALID_REG;

   if (address)
      ir3_instr_set_address(mov, address);

   return mov;
}

/* relative (indirect) if address!=NULL */
void
ir3_create_array_store(struct ir3_context *ctx, struct ir3_array *arr, int n,
                       struct ir3_instruction *src,
                       struct ir3_instruction *address)
{
   struct ir3_block *block = ctx->block;
   struct ir3_instruction *mov;
   struct ir3_register *dst;
   unsigned flags = 0;

   mov = ir3_build_instr(&ctx->build, OPC_MOV, 1, 1);
   if (arr->half) {
      mov->cat1.src_type = TYPE_U16;
      mov->cat1.dst_type = TYPE_U16;
      flags |= IR3_REG_HALF;
   } else {
      mov->cat1.src_type = TYPE_U32;
      mov->cat1.dst_type = TYPE_U32;
   }
   mov->barrier_class = IR3_BARRIER_ARRAY_W;
   mov->barrier_conflict = IR3_BARRIER_ARRAY_R | IR3_BARRIER_ARRAY_W;
   dst = ir3_dst_create(
      mov, INVALID_REG,
      IR3_REG_SSA | IR3_REG_ARRAY | flags | COND(address, IR3_REG_RELATIV));
   dst->instr = mov;
   dst->size = arr->length;
   dst->array.id = arr->id;
   dst->array.offset = n;
   dst->array.base = INVALID_REG;
   ir3_src_create(mov, INVALID_REG, IR3_REG_SSA | flags |
                  (src->dsts[0]->flags & IR3_REG_SHARED))->def = src->dsts[0];

   if (arr->last_write && arr->last_write->instr->block == block)
      ir3_reg_set_last_array(mov, dst, arr->last_write);

   if (address)
      ir3_instr_set_address(mov, address);

   arr->last_write = dst;
}

void
ir3_lower_imm_offset(struct ir3_context *ctx, nir_intrinsic_instr *intr,
                     nir_src *offset_src, unsigned imm_offset_bits,
                     struct ir3_instruction **offset, unsigned *imm_offset)
{
   nir_const_value *nir_const_offset = nir_src_as_const_value(*offset_src);
   int base = nir_intrinsic_base(intr);
   unsigned imm_offset_bound = (1 << imm_offset_bits);
   assert(base >= 0 && base < imm_offset_bound);

   if (nir_const_offset) {
      /* If both the offset and the base (immed offset) are constants, lower the
       * offset to a multiple of the bound and the immed offset to the
       * remainder. This ensures that the offset register can often be reused
       * among multiple contiguous accesses.
       */
      uint32_t full_offset = base + nir_const_offset->u32;
      *offset = create_immed(&ctx->build,
                             ROUND_DOWN_TO(full_offset, imm_offset_bound));
      *imm_offset = full_offset % imm_offset_bound;
   } else {
      *offset = ir3_get_src(ctx, offset_src)[0];
      *imm_offset = base;
   }
}
