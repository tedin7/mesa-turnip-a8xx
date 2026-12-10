#include "ir3_compiler.h"
/*
 * Copyright 2024 Igalia S.L.
 * SPDX-License-Identifier: MIT
 */

#include "ir3_nir.h"

bool
ir3_supports_vectorized_nir_op(nir_op op)
{
   switch (op) {
      /* TODO: emitted as absneg which can often be folded away (e.g., into
       * (neg)). This seems to often fail when repeated.
       */
   case nir_op_b2b1:

      /* dp2acc/dp4acc don't seem to support repeat. */
   case nir_op_udot_4x8_uadd:
   case nir_op_udot_4x8_uadd_sat:
   case nir_op_sudot_4x8_iadd:
   case nir_op_sudot_4x8_iadd_sat:
   case nir_op_sdot_4x8_iadd:
   case nir_op_sdot_4x8_iadd_sat:

      /* Among SFU instructions, only rcp doesn't seem to support repeat. */
   case nir_op_frcp:
      return false;

   default:
      return true;
   }
}

uint8_t
ir3_nir_vectorize_filter(const nir_instr *instr, const void *data)
{
   static int s_rpt_opt = -1;
   if (s_rpt_opt < 0) {
      const char *v = getenv("TU_RPT_OPT");
      s_rpt_opt = (v && v[0] >= '1' && v[0] <= '7') ? (v[0] - '0') : 0;
   }
   int eff_rpt = (pons_occ_rescue_pass && pons_v134_light_rescue != 2) ? 5 : s_rpt_opt;
   if (eff_rpt == 2)
      return 0;

   if (instr->type == nir_instr_type_phi)
      return (eff_rpt == 3 || eff_rpt == 4) ? 0 : 4;
   if (instr->type != nir_instr_type_alu)
      return 0;

   struct nir_alu_instr *alu = nir_instr_as_alu(instr);

   if (alu->def.bit_size == 64)
      return 0;
   if (pons_v134_light_rescue == 2 && alu->op == nir_op_f2f32)
      return 0;
   if ((ir3_pons_v134_light() & 1u) &&
       (alu->op == nir_op_fmul || alu->op == nir_op_f2i32 || alu->op == nir_op_fsub) &&
       nir_cf_node_get_function(&instr->block->cf_node)->function->shader->info.stage == MESA_SHADER_FRAGMENT &&
       util_bitcount64(nir_cf_node_get_function(&instr->block->cf_node)->function->shader->info.outputs_written) <= 2) {
      unsigned nsrc = nir_op_infos[alu->op].num_inputs;
      for (unsigned si = 0; si < nsrc; si++) {
         nir_instr *si_ins = nir_def_instr(alu->src[si].src.ssa);
         if (si_ins->type == nir_instr_type_intrinsic) {
            nir_intrinsic_op iop = nir_instr_as_intrinsic(si_ins)->intrinsic;
            if (iop == nir_intrinsic_load_frag_coord)
               return 0;
            if (alu->op == nir_op_fsub &&
                (iop == nir_intrinsic_load_preamble || iop == nir_intrinsic_load_const_ir3))
               return 0;
         }
      }
   }
   bool rpt_active = (eff_rpt != 7) || (data != NULL);
   if (rpt_active && eff_rpt >= 1 && (alu->op == nir_op_fneg || alu->op == nir_op_fabs))
      return 0;
   if (rpt_active && eff_rpt >= 5 && (alu->op == nir_op_f2f32 || alu->op == nir_op_icsel_eqz ||
                          alu->op == nir_op_bcsel || alu->op == nir_op_f2f16 ||
                          alu->op == nir_op_f2f16_rtne || alu->op == nir_op_f2f16_rtz ||
                          alu->op == nir_op_frsq || alu->op == nir_op_fsqrt ||
                          alu->op == nir_op_flog2 || alu->op == nir_op_fexp2))
      return 0;
   if ((eff_rpt == 4 || eff_rpt == 6) &&
       (alu->op == nir_op_fadd || alu->op == nir_op_fsub || alu->op == nir_op_iadd || alu->op == nir_op_f2i32))
      return 0;
   if (!ir3_supports_vectorized_nir_op(alu->op))
      return 0;

   return 4;
}

static enum ir3_register_flags
rpt_compatible_src_flags(struct ir3_register *src)
{
   return src->flags &
          (IR3_REG_SRC_MODS | IR3_REG_CONST | IR3_REG_IMMED | IR3_REG_SSA |
           IR3_REG_HALF | IR3_REG_SHARED);
}

static enum ir3_register_flags
rpt_compatible_dst_flags(struct ir3_instruction *instr)
{
   return instr->dsts[0]->flags & (IR3_REG_SSA | IR3_REG_HALF | IR3_REG_SHARED);
}

static enum ir3_register_flags
rpt_illegal_src_flags(struct ir3_register *src)
{
   return src->flags & (IR3_REG_ARRAY | IR3_REG_RELATIV);
}

static enum ir3_instruction_flags
rpt_compatible_instr_flags(struct ir3_instruction *instr)
{
   return instr->flags & IR3_INSTR_SAT;
}

static bool
supports_imm_r(unsigned opc)
{
   return opc == OPC_BARY_F || opc == OPC_FLAT_B;
}

static bool
srcs_can_rpt(struct ir3_instruction *instr, struct ir3_register *src,
             struct ir3_register *rpt_src, unsigned rpt_n)
{
   if (rpt_illegal_src_flags(src) != 0 || rpt_illegal_src_flags(rpt_src) != 0)
      return false;
   if (rpt_compatible_src_flags(src) != rpt_compatible_src_flags(rpt_src))
      return false;
   if (src->flags & IR3_REG_IMMED) {
      uint32_t val = src->uim_val;
      uint32_t rpt_val = rpt_src->uim_val;

      if (rpt_val == val)
         return true;
      if (supports_imm_r(instr->opc))
         return rpt_val == val + rpt_n;
      return false;
   }

   return true;
}

static bool
can_rpt(struct ir3_instruction *instr, struct ir3_instruction *rpt,
        unsigned rpt_n)
{
   if (rpt_n >= 4)
      return false;
   if (rpt->opc != instr->opc)
      return false;
   if (!ir3_supports_rpt(instr->block->shader->compiler, instr->opc))
      return false;
   if (rpt_compatible_instr_flags(rpt) != rpt_compatible_instr_flags(instr))
      return false;
   if (rpt_compatible_dst_flags(rpt) != rpt_compatible_dst_flags(instr))
      return false;
   if (instr->srcs_count != rpt->srcs_count)
      return false;

   foreach_src_n (src, src_n, instr) {
      if (!srcs_can_rpt(instr, src, rpt->srcs[src_n], rpt_n))
         return false;
   }

   return true;
}

static bool
cleanup_rpt_instr(struct ir3_instruction *instr)
{
   if (!ir3_instr_is_first_rpt(instr))
      return false;

   unsigned rpt_n = 1;
   foreach_instr_rpt_excl (rpt, instr) {
      if (!can_rpt(instr, rpt, rpt_n++)) {
         rpt->rpt_prev->rpt_next = NULL;
         rpt->rpt_prev = NULL;

         /* We have to do this recursively since later repetitions might come
          * before the first in the instruction list.
          */
         cleanup_rpt_instr(rpt);
         return true;
      }
   }

   return false;
}

/* Pre-RA pass to clean up repetition groups that can never be merged into a rpt
 * instruction. This ensures we don't needlessly allocate merge sets for them.
 */
bool
ir3_cleanup_rpt(struct ir3 *ir, struct ir3_shader_variant *v)
{
   ir3_count_instructions(ir);
   bool progress = false;

   foreach_block (block, &ir->block_list) {
      foreach_instr (instr, &block->instr_list)
         progress |= cleanup_rpt_instr(instr);
   }

   return progress;
}

enum rpt_src_type {
   RPT_INCOMPATIBLE, /* Incompatible sources. */
   RPT_SET,          /* Compatible sources that need (r) set. */
   RPT_DONT_SET,     /* Compatible sources that don't need (r) set. */
};

static enum rpt_src_type
srcs_rpt_compatible(struct ir3_instruction *instr, struct ir3_register *src,
                    struct ir3_register *rpt_src)
{
   /* Shared RA may have demoted some sources from shared to non-shared. When
    * this happened for some but not all instructions in a repeat group, the
    * assert below would trigger. Detect this here.
    */
   if ((src->flags & IR3_REG_SHARED) != (rpt_src->flags & IR3_REG_SHARED))
      return RPT_INCOMPATIBLE;

   assert(srcs_can_rpt(instr, src, rpt_src, instr->repeat + 1));

   if (src->flags & IR3_REG_IMMED) {
      if (supports_imm_r(instr->opc) &&
          rpt_src->uim_val == src->uim_val + instr->repeat + 1) {
         return RPT_SET;
      }

      assert(rpt_src->uim_val == src->uim_val);
      return RPT_DONT_SET;
   }

   if (rpt_src->num == src->num + instr->repeat + 1) {
      if ((src->flags & IR3_REG_R) || instr->repeat == 0)
         return RPT_SET;
      return RPT_INCOMPATIBLE;
   }

   if (rpt_src->num == src->num && !(src->flags & IR3_REG_R))
      return RPT_DONT_SET;
   return RPT_INCOMPATIBLE;
}

static unsigned
inc_wrmask(unsigned wrmask)
{
   return (wrmask << 1) | 0x1;
}

static bool
try_merge(struct ir3_instruction *instr, struct ir3_instruction *rpt,
          unsigned rpt_n)
{
   assert(rpt_n > 0 && rpt_n < 4);
   assert(instr->opc == rpt->opc);
   assert(instr->dsts_count == 1 && rpt->dsts_count == 1);
   assert(instr->srcs_count == rpt->srcs_count);
   assert(rpt_compatible_instr_flags(instr) == rpt_compatible_instr_flags(rpt));

   struct ir3_register *dst = instr->dsts[0];
   struct ir3_register *rpt_dst = rpt->dsts[0];

   if (rpt->ip != instr->ip + rpt_n)
      return false;
   if (rpt_dst->num != dst->num + rpt_n)
      return false;

   enum rpt_src_type srcs_rpt[instr->srcs_count];

   foreach_src_n (src, src_n, instr) {
      srcs_rpt[src_n] = srcs_rpt_compatible(instr, src, rpt->srcs[src_n]);

      if (srcs_rpt[src_n] == RPT_INCOMPATIBLE)
         return false;
   }

   foreach_src_n (src, src_n, instr) {
      assert((src->flags & ~(IR3_REG_R | IR3_REG_KILL | IR3_REG_FIRST_KILL)) ==
             (rpt->srcs[src_n]->flags & ~(IR3_REG_KILL | IR3_REG_FIRST_KILL)));

      if (srcs_rpt[src_n] == RPT_SET) {
         src->flags |= IR3_REG_R;
         src->wrmask = inc_wrmask(src->wrmask);
      }
   }

   dst->wrmask = inc_wrmask(dst->wrmask);
   return true;
}

static bool
merge_instr(struct ir3_instruction *instr)
{
   if (!ir3_instr_is_rpt(instr))
      return false;

   bool progress = false;

   unsigned rpt_n = 1;

   /* Try to merge instr with the instructions after it in its rpt group. If
    * there are still instructions before it, they cannot be merged (because
    * they come after instr in the block) and will be handled later.
    */
   for (struct ir3_instruction *rpt = instr->rpt_next; rpt;
        rpt = rpt->rpt_next) {
      /* When rpt cannot be merged, stop immediately. We will try to merge rpt
       * with the following instructions (if any) once we encounter it in
       * ir3_combine_rpt.
       */
      if (!try_merge(instr, rpt, rpt_n)) {
         /* Unlink rpt from this rpt group so that it becomes the first of a new
          * one. Note that we don't need to unlink rpt when the merge succeeds
          * since it will be removed in that case.
          */
         assert(rpt->rpt_prev);
         rpt->rpt_prev->rpt_next = NULL;
         rpt->rpt_prev = NULL;
         break;
      }

      instr->repeat++;

      /* The false dependencies of the new repeated instruction should be the
       * union of the dependencies of its parts.
       */
      for (unsigned i = 0; i < rpt->deps_count; i++) {
         ir3_instr_add_dep(instr, rpt->deps[i]);
      }

      /* We cannot remove the rpt immediately since when it is the instruction
       * after instr, foreach_instr_safe will fail. So mark it instead and
       * remove it in ir3_combine_rpt when we encounter it.
       */
      rpt->flags |= IR3_INSTR_MARK;
      ++rpt_n;
      progress = true;
   }

   if (instr->rpt_prev)
      instr->rpt_prev->rpt_next = NULL;

   instr->rpt_prev = NULL;
   instr->rpt_next = NULL;
   return progress;
}

/* Merge compatible instructions in a repetition group into one or more rpt
 * instructions.
 */
bool
ir3_merge_rpt(struct ir3 *ir, struct ir3_shader_variant *v)
{
   ir3_clear_mark(ir);
   ir3_count_instructions(ir);
   bool progress = false;

   foreach_block (block, &ir->block_list) {
      foreach_instr_safe (instr, &block->instr_list) {
         if (instr->flags & IR3_INSTR_MARK) {
            ir3_instr_remove(instr);
            continue;
         }

         progress |= merge_instr(instr);
      }
   }

   return progress;
}
