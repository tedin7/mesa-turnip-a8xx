/*
 * Copyright © 2019 Google, Inc.
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include "util/dag.h"
#include "util/u_math.h"

#include "ir3.h"
#include "ir3_compiler.h"
#include "ir3_context.h"

#if MESA_DEBUG
#define SCHED_DEBUG (ir3_shader_debug & IR3_DBG_SCHEDMSGS)
#else
#define SCHED_DEBUG 0
#endif
#define d(fmt, ...)                                                            \
   do {                                                                        \
      if (SCHED_DEBUG) {                                                       \
         mesa_logi("PSCHED: " fmt, ##__VA_ARGS__);                             \
      }                                                                        \
   } while (0)

#define di(instr, fmt, ...)                                                    \
   do {                                                                        \
      if (SCHED_DEBUG) {                                                       \
         struct log_stream *stream = mesa_log_streami();                       \
         mesa_log_stream_printf(stream, "PSCHED: " fmt ": ", ##__VA_ARGS__);   \
         ir3_print_instr_stream(stream, instr);                                \
         mesa_log_stream_destroy(stream);                                      \
      }                                                                        \
   } while (0)

#define SCHED_DEBUG_DUMP_DEPTH 1

/*
 * Post RA Instruction Scheduling
 */

struct ir3_postsched_ctx {
   struct ir3 *ir;

   struct ir3_shader_variant *v;

   void *mem_ctx;
   struct ir3_block *block; /* the current block */
   struct dag *dag;

   struct list_head unscheduled_list; /* unscheduled instructions */
};

struct ir3_postsched_node {
   struct dag_node dag; /* must be first for util_dynarray_foreach */
   struct list_head false_dep_link;
   struct ir3_instruction *instr;
   bool partially_evaluated_path;

   /* The number of nops that need to be inserted if this instruction were
    * scheduled now. This is recalculated for all DAG heads whenever a new
    * instruction needs to be selected based on the current legalize state.
    */
   unsigned delay;

   bool has_sy_src, has_ss_src;

   unsigned max_delay;
};

struct ir3_postsched_block_data {
   struct ir3_legalize_state legalize_state;
   unsigned sy_delay;
   unsigned ss_delay;
};

#define foreach_sched_node(__n, __list)                                        \
   list_for_each_entry (struct ir3_postsched_node, __n, __list, dag.link)

static bool
has_sy_src(struct ir3_instruction *instr)
{
   struct ir3_postsched_node *node = instr->data;
   return !!(node->instr->flags & IR3_INSTR_SY);
}

static bool
has_ss_src(struct ir3_instruction *instr)
{
   struct ir3_postsched_node *node = instr->data;
   return !!(node->instr->flags & IR3_INSTR_SS);
}

#ifndef NDEBUG
static void
sched_dag_validate_cb(const struct dag_node *node, void *data)
{
   struct ir3_postsched_node *n = (struct ir3_postsched_node *)node;

   ir3_print_instr(n->instr);
}
#endif

static unsigned
postsched_sy_delay(struct ir3_instruction *instr, struct ir3 *shader)
{
   static int s_ps9 = -1;
   if (s_ps9 < 0) {
      const char *v = getenv("TU_POSTSCHED_OPT");
      s_ps9 = (v && v[0] == '9') ? 1 : 0;
   }
   if (s_ps9) {
      unsigned components = reg_elems(instr->dsts[0]);
      if (instr->opc == OPC_LDC)
         return 48 + 4 * components;
      else if (is_tex_or_prefetch(instr))
         return 140 + 5 * components;
      else
         return 156 + 4 * components;
   }
   return soft_sy_delay(instr, shader);
}

static void
schedule(struct ir3_postsched_ctx *ctx, struct ir3_instruction *instr)
{
   assert(ctx->block == instr->block);

   /* remove from unscheduled_list:
    */
   list_delinit(&instr->node);

   di(instr, "schedule");

   struct ir3_postsched_node *n = instr->data;

   list_addtail(&instr->node, &instr->block->instr_list);

   dag_prune_head(ctx->dag, &n->dag);

   struct ir3_postsched_block_data *bd = ctx->block->data;
   bd->legalize_state.cycle += n->delay;
   ir3_update_legalize_state(&bd->legalize_state, ctx->v->compiler, instr);

   if (is_meta(instr) && (instr->opc != OPC_META_TEX_PREFETCH))
      return;

   if (is_ss_producer(instr)) {
      bd->ss_delay = soft_ss_delay(instr);
   } else if (has_ss_src(instr)) {
      bd->ss_delay = 0;
   } else if (bd->ss_delay > 0) {
      bd->ss_delay--;
   }

   if (is_sy_producer(instr)) {
      bd->sy_delay = postsched_sy_delay(instr, ctx->block->shader);
   } else if (has_sy_src(instr)) {
      bd->sy_delay = 0;
   } else if (bd->sy_delay > 0) {
      bd->sy_delay--;
   }
}

static unsigned
node_delay(struct ir3_postsched_ctx *ctx, struct ir3_postsched_node *n)
{
   return n->delay;
}

static unsigned
node_delay_soft(struct ir3_postsched_ctx *ctx, struct ir3_postsched_node *n)
{
   unsigned delay = node_delay(ctx, n);
   struct ir3_postsched_block_data *bd = n->instr->block->data;

   /* This takes into account that as when we schedule multiple tex or sfu, the
    * first user has to wait for all of them to complete.
    */
   if (has_ss_src(n->instr))
      delay = MAX2(delay, bd->ss_delay);
   if (has_sy_src(n->instr))
      delay = MAX2(delay, bd->sy_delay);

   return delay;
}

static void
dump_node(struct ir3_postsched_ctx *ctx, struct ir3_postsched_node *n,
          int level)
{
   if (level > SCHED_DEBUG_DUMP_DEPTH)
      return;

   di(n->instr, "%*s%smaxdel=%d, node_delay=%d,node_delay_soft=%d, %d parents ",
      level * 2, "", (level > 0 ? "-> " : ""), n->max_delay, node_delay(ctx, n),
      node_delay_soft(ctx, n), n->dag.parent_count);

   util_dynarray_foreach (&n->dag.edges, struct dag_edge, edge) {
      struct ir3_postsched_node *child =
         (struct ir3_postsched_node *)edge->child;

      dump_node(ctx, child, level + 1);
   }
}

static void
dump_state(struct ir3_postsched_ctx *ctx)
{
   if (!SCHED_DEBUG)
      return;

   foreach_sched_node (n, &ctx->dag->heads) {
      dump_node(ctx, n, 0);
   }
}

/* find instruction to schedule: */
static struct ir3_instruction *
choose_instr(struct ir3_postsched_ctx *ctx)
{
   struct ir3_postsched_node *chosen = NULL;

   struct ir3_postsched_block_data *bd = ctx->block->data;

   /* Needed sync flags and nop delays potentially change after scheduling an
    * instruction. Update them for all schedulable instructions.
    */
   foreach_sched_node (n, &ctx->dag->heads) {
      enum ir3_instruction_flags sync_flags = ir3_required_sync_flags(
         &bd->legalize_state, ctx->v->compiler, n->instr);
      n->instr->flags &= ~(IR3_INSTR_SS | IR3_INSTR_SY);
      n->instr->flags |= sync_flags;
      n->delay =
         ir3_required_delay(&bd->legalize_state, ctx->v->compiler, n->instr);
   }

   dump_state(ctx);

   foreach_sched_node (n, &ctx->dag->heads) {
      if (!is_meta(n->instr))
         continue;

      if (!chosen || (chosen->max_delay < n->max_delay))
         chosen = n;
   }

   if (chosen) {
      di(chosen->instr, "prio: chose (meta)");
      return chosen->instr;
   }

   /* Try to schedule inputs with a higher priority, if possible, as
    * the last bary.f unlocks varying storage to unblock more VS
    * warps.
    */
   foreach_sched_node (n, &ctx->dag->heads) {
      if (!is_input(n->instr))
         continue;

      if (!chosen || (chosen->max_delay < n->max_delay))
         chosen = n;
   }

   if (chosen) {
      di(chosen->instr, "prio: chose (input)");
      return chosen->instr;
   }

   /* Next prioritize discards: */
   foreach_sched_node (n, &ctx->dag->heads) {
      unsigned d = node_delay(ctx, n);

      if (d > 0)
         continue;

      if (!is_kill_or_demote(n->instr))
         continue;

      if (!chosen || (chosen->max_delay < n->max_delay))
         chosen = n;
   }

   if (chosen) {
      di(chosen->instr, "csp: chose (kill, hard ready)");
      return chosen->instr;
   }

   /* Next prioritize expensive instructions: under TU_POSTSCHED_OPT==4 batch ready
    * (sy) texture/mem fetches (delay <= 2) strictly before (ss) and (sy)-waiting ALU! */
   static int s_psched_tex = -1;
   if (s_psched_tex < 0) {
      const char *v = getenv("TU_POSTSCHED_OPT");
      if (v && v[0] >= '1' && v[0] <= '9') s_psched_tex = v[0] - '0';
      else if (v && (v[0] == 'a' || v[0] == 'A')) s_psched_tex = 10;
      else if (v && (v[0] == 'b' || v[0] == 'B')) s_psched_tex = 11;
      else if (v && (v[0] == 'c' || v[0] == 'C')) s_psched_tex = 12;
      else if (v && (v[0] == 'd' || v[0] == 'D')) s_psched_tex = 13;
      else s_psched_tex = 0;
   }
   if (s_psched_tex == 10) {
      /* PS10: Zero-latency-penalty exact hard-delay slot filler for sam/isam.v!
       * 1) If ANY non-(sy) sy_producer has hard delay == 0, fire immediately!
       *    (Prefer non-(ss) first so we never burn a 10-cycle SFU stall when another sam is free.)
       * 2) Also fire any d==0 mova1 immediately so its 6-cycle latency hides behind ALU!
       * 3) If a non-(sy) sy_producer is ready in 1..6 hard cycles (waiting on UV/addr),
       *    issue ONE d==0 non-(sy)/non-(ss) ALU instruction to fill that delay slot for FREE!
       *    (Launches the sam on the EXACT same hardware cycle with ZERO wasted NOPs!) */
      bool best_ss = true;
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!is_sy_producer(n->instr) || (n->instr->flags & IR3_INSTR_SY))
            continue;
         if (node_delay(ctx, n) > 0)
            continue;
         bool n_ss = (n->instr->flags & IR3_INSTR_SS) != 0;
         if (!chosen || (!n_ss && best_ss) ||
             (n_ss == best_ss && chosen->max_delay < n->max_delay)) {
            chosen = n;
            best_ss = n_ss;
         }
      }
      if (chosen) {
         di(chosen->instr, "csp: ps10 sy_prod hard d==0");
         return chosen->instr;
      }
      /* Early mova1 hoist: issue d==0 non-(sy) mova1 immediately so 6-cycle latency hides! */
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!writes_addr1(n->instr) || (n->instr->flags & IR3_INSTR_SY))
            continue;
         if (node_delay(ctx, n) > 0)
            continue;
         if (!chosen || chosen->max_delay < n->max_delay)
            chosen = n;
      }
      if (chosen) {
         di(chosen->instr, "csp: ps10 mova1 early hoist");
         return chosen->instr;
      }
      /* Check if a non-(sy) sy_producer is waiting on 1..6 hard delay cycles */
      bool pending_sam = false;
      foreach_sched_node (n, &ctx->dag->heads) {
         if (is_sy_producer(n->instr) && !(n->instr->flags & IR3_INSTR_SY) &&
             node_delay(ctx, n) <= 3u) {
            pending_sam = true;
            break;
         }
      }
      if (pending_sam) {
         /* Fill ONE delay slot with a free d==0 non-(sy)/non-(ss) instruction! */
         foreach_sched_node (n, &ctx->dag->heads) {
            if (n->instr->flags & (IR3_INSTR_SY | IR3_INSTR_SS))
               continue;
            if (node_delay(ctx, n) > 0)
               continue;
            if (!chosen || chosen->max_delay < n->max_delay)
               chosen = n;
         }
         if (chosen) {
            di(chosen->instr, "csp: ps10 delay-slot fill for pending sam");
            return chosen->instr;
         }
         /* No free d==0 filler left -> fire the earliest pending sam (d<=3) just like PS5 */
         unsigned best_d = ~0u;
         foreach_sched_node (n, &ctx->dag->heads) {
            if (!is_sy_producer(n->instr) || (n->instr->flags & IR3_INSTR_SY))
               continue;
            unsigned d = node_delay(ctx, n);
            if (d > 3u)
               continue;
            if (!chosen || d < best_d || (d == best_d && chosen->max_delay < n->max_delay)) {
               chosen = n;
               best_d = d;
            }
         }
         if (chosen) {
            di(chosen->instr, "csp: ps10 sam d<=3 no filler");
            return chosen->instr;
         }
      }
   } else if (s_psched_tex == 7 || s_psched_tex == 8) {
      /* Mode 7/8: Zero-NOP-first (sy) batching!
       * Tier 1: d==0 sy_producer without (sy) (and if mode 8 && sy_delay==0, d<=2).
       */
      unsigned init_max_d = (s_psched_tex == 8 && bd->sy_delay == 0) ? 2u : 0u;
      unsigned best_d = ~0u;
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!is_sy_producer(n->instr))
            continue;
         if (n->instr->flags & IR3_INSTR_SY)
            continue;
         unsigned d = node_delay_soft(ctx, n);
         if (d > init_max_d)
            continue;
         if (!chosen || d < best_d || (d == best_d && chosen->max_delay < n->max_delay)) {
            chosen = n;
            best_d = d;
         }
      }
      if (chosen) {
         di(chosen->instr, "csp: chose (sy tex zero-nop)");
         return chosen->instr;
      }
      /* Tier 2: d==0 ss_producer without (sy). */
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!is_ss_producer(n->instr) || (n->instr->flags & IR3_INSTR_SY))
            continue;
         if (node_delay_soft(ctx, n) > 0)
            continue;
         if (!chosen || chosen->max_delay < n->max_delay)
            chosen = n;
      }
      if (chosen) {
         di(chosen->instr, "csp: chose (ss zero-nop)");
         return chosen->instr;
      }
      /* Tier 3: ANY d==0 non-(sy) instruction (fills delay slots for free before hoisting d=1..3 sam!). */
      foreach_sched_node (n, &ctx->dag->heads) {
         if (n->instr->flags & IR3_INSTR_SY)
            continue;
         if (node_delay_soft(ctx, n) > 0)
            continue;
         if (!chosen || chosen->max_delay < n->max_delay)
            chosen = n;
      }
      if (chosen) {
         di(chosen->instr, "csp: chose (alu zero-nop)");
         return chosen->instr;
      }
      /* Tier 4: No d==0 non-(sy) left -> hoist d<=3 sy_producer before d=1..3 ALU or (sy)! */
      best_d = ~0u;
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!is_sy_producer(n->instr) || (n->instr->flags & IR3_INSTR_SY))
            continue;
         unsigned d = node_delay_soft(ctx, n);
         if (d > 3u)
            continue;
         if (!chosen || d < best_d || (d == best_d && chosen->max_delay < n->max_delay)) {
            chosen = n;
            best_d = d;
         }
      }
      if (chosen) {
         di(chosen->instr, "csp: chose (sy tex batch d<=3)");
         return chosen->instr;
      }
   } else if (s_psched_tex >= 4) {
      unsigned max_d = (s_psched_tex == 6) ? 1u : ((s_psched_tex == 5 || s_psched_tex == 9 || s_psched_tex >= 11) ? 3u : 2u);
      unsigned best_d = ~0u;
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!is_sy_producer(n->instr))
            continue;
         if (s_psched_tex >= 5 && (n->instr->flags & IR3_INSTR_SY))
            continue;
         unsigned d = node_delay_soft(ctx, n);
         if (d > max_d)
            continue;
         if (!chosen || d < best_d || (d == best_d && chosen->max_delay < n->max_delay)) {
            chosen = n;
            best_d = d;
         }
      }
      if (chosen) {
         di(chosen->instr, "csp: chose (sy tex batch)");
         return chosen->instr;
      }
   }
   foreach_sched_node (n, &ctx->dag->heads) {
      unsigned d = node_delay_soft(ctx, n);

      if (d > 0)
         continue;

      if (!(is_ss_producer(n->instr) || is_sy_producer(n->instr)))
         continue;

      if (!chosen || (chosen->max_delay < n->max_delay))
         chosen = n;
   }

   if (chosen) {
      di(chosen->instr, "csp: chose (sfu/tex, soft ready)");
      return chosen->instr;
   }

   /* Next try to find a ready leader w/ soft delay (ie. including extra
    * delay for things like tex fetch which can be synchronized w/ sync
    * bit (but we probably do want to schedule some other instructions
    * while we wait). We also allow a small amount of nops, to prefer now-nops
    * over future-nops up to a point, as that gives better results.
    */
   unsigned chosen_delay = 0;
   unsigned chosen_sync = 3u;
   foreach_sched_node (n, &ctx->dag->heads) {
      unsigned d = node_delay_soft(ctx, n);

      if (d > 3)
         continue;

      unsigned n_sync = 0u;
      if (s_psched_tex >= 6) {
         if (n->instr->flags & IR3_INSTR_SY)
            n_sync |= 2u;
         if (s_psched_tex >= 12 && (n->instr->flags & IR3_INSTR_SS))
            n_sync |= 1u;
      }

      bool better = false;
      if (!chosen) {
         better = true;
      } else if (s_psched_tex == 13) {
         /* Strictly minimize NOP delay FIRST, then avoid (sy)/(ss) at equal d, then max_delay */
         better = (d < chosen_delay) ||
                  (d == chosen_delay && (n_sync < chosen_sync ||
                   (n_sync == chosen_sync && chosen->max_delay < n->max_delay)));
      } else {
         better = (n_sync < chosen_sync) ||
                  (n_sync == chosen_sync && (d < chosen_delay ||
                   (d == chosen_delay && chosen->max_delay < n->max_delay)));
      }
      if (better) {
         chosen = n;
         chosen_delay = d;
         chosen_sync = n_sync;
      }
   }

   if (chosen) {
      di(chosen->instr, "csp: chose (soft ready)");
      return chosen->instr;
   }

   /* Otherwise choose leader: under TU_POSTSCHED_OPT>=1 prefer minimum soft delay
    * first (avoid firing a 40-cycle (sy) tex stall when a 5-cycle (ss)/ALU op is ready),
    * breaking ties by maximum critical-path cost.
    */
   static int s_psched_fb = -1;
   if (s_psched_fb < 0) {
      const char *v = getenv("TU_POSTSCHED_OPT");
      if (v && v[0] >= '1' && v[0] <= '9') s_psched_fb = v[0] - '0';
      else if (v && (v[0] == 'a' || v[0] == 'A')) s_psched_fb = 10;
      else if (v && (v[0] == 'b' || v[0] == 'B')) s_psched_fb = 11;
      else if (v && (v[0] == 'c' || v[0] == 'C')) s_psched_fb = 12;
      else if (v && (v[0] == 'd' || v[0] == 'D')) s_psched_fb = 13;
      else s_psched_fb = 0;
   }
   if (s_psched_fb >= 5) {
      /* Mode 5: strictly avoid firing (sy) sync if ANY non-(sy) ready instruction exists! */
      unsigned best_d = ~0u;
      bool best_sy = true;
      foreach_sched_node (n, &ctx->dag->heads) {
         bool is_sy = (n->instr->flags & IR3_INSTR_SY) != 0;
         unsigned d = node_delay_soft(ctx, n);
         if (!chosen || (!is_sy && best_sy) ||
             (is_sy == best_sy && (d < best_d || (d == best_d && chosen->max_delay < n->max_delay)))) {
            chosen = n;
            best_d = d;
            best_sy = is_sy;
         }
      }
   } else if (s_psched_fb >= 1) {
      unsigned best_d = ~0u;
      foreach_sched_node (n, &ctx->dag->heads) {
         unsigned d = node_delay_soft(ctx, n);
         if (!chosen || d < best_d || (d == best_d && chosen->max_delay < n->max_delay)) {
            chosen = n;
            best_d = d;
         }
      }
   } else {
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!chosen || chosen->max_delay < n->max_delay)
            chosen = n;
      }
   }

   if (chosen) {
      di(chosen->instr, "csp: chose (leader)");
      return chosen->instr;
   }

   return NULL;
}

struct ir3_postsched_deps_state {
   struct ir3_postsched_ctx *ctx;

   enum { F, R } direction;

   bool merged;

   /* Track the mapping between sched node (instruction) that last
    * wrote a given register (in whichever direction we are iterating
    * the block)
    *
    * Note, this table is twice as big as the # of regs, to deal with
    * half-precision regs.  The approach differs depending on whether
    * the half and full precision register files are "merged" (conflict,
    * ie. a6xx+) in which case we use "regs" for both full precision and half
    * precision dependencies and consider each full precision dep
    * as two half-precision dependencies, vs older separate (non-
    * conflicting) in which case the separate "half_regs" table is used for
    * half-precision deps. See ir3_reg_file_offset().
    */
   struct ir3_postsched_node *regs[2 * GPR_REG_SIZE];
   unsigned dst_n[2 * GPR_REG_SIZE];
   struct ir3_postsched_node *half_regs[GPR_REG_SIZE];
   unsigned half_dst_n[GPR_REG_SIZE];
   struct ir3_postsched_node *shared_regs[2 * SHARED_REG_SIZE];
   unsigned shared_dst_n[2 * SHARED_REG_SIZE];
   struct ir3_postsched_node *nongpr_regs[2 * NONGPR_REG_SIZE];
   unsigned nongpr_dst_n[2 * NONGPR_REG_SIZE];

   /* Track "fake" writes to a0.x. These are used for instructions that cannot
    * be scheduled inside a mova/(ul) sequence. They do not interfere with each
    * other, but do interfere with any "real" reads or writes to a0.x. This list
    * contains the fake writes we've encountered since the last real write. We
    * need to insert WAR dependencies for all of the fake writes after any
    * reads of a0.x.
    */
   struct list_head false_a0_x_deps;
};

static void
add_dep(struct ir3_postsched_deps_state *state,
        struct ir3_postsched_node *before, struct ir3_postsched_node *after,
        unsigned d)
{
   if (!before || !after)
      return;

   assert(before != after);

   if (state->direction == F) {
      dag_add_edge_max_data(&before->dag, &after->dag, (uintptr_t)d);
   } else {
      dag_add_edge_max_data(&after->dag, &before->dag, 0);
   }
}

static void
add_single_reg_dep(struct ir3_postsched_deps_state *state,
                   struct ir3_postsched_node *node,
                   struct ir3_postsched_node **dep_ptr,
                   unsigned *dst_n_ptr, unsigned num, int src_n,
                   int dst_n)
{
   struct ir3_postsched_node *dep = *dep_ptr;

   unsigned d = 0;
   if (src_n >= 0 && dep && state->direction == F) {
      struct ir3_compiler *compiler = state->ctx->ir->compiler;
      d = ir3_delayslots(compiler, dep->instr, node->instr, src_n, false);
      if (is_sy_producer(dep->instr))
         node->has_sy_src = true;
      if (needs_ss(compiler, dep->instr, node->instr))
         node->has_ss_src = true;
   }

   if (src_n >= 0 && dep && state->direction == R) {
      /* If node generates a WAR hazard (because it doesn't consume its sources
       * immediately, dep needs (ss) to sync its dest. Even though this isn't a
       * (ss) source (but rather a dest), the effect is exactly the same so we
       * model it as such.
       */
      if (is_war_hazard_producer(node->instr)) {
         dep->has_ss_src = true;
      }
   }

   add_dep(state, dep, node, d);

   if (src_n >= 0 && num == REG_A0_X && state->direction == R) {
      list_for_each_entry (struct ir3_postsched_node, dep,
                           &state->false_a0_x_deps, false_dep_link) {
         add_dep(state, dep, node, d);
      }
   }

   if (src_n < 0) {
      if (num == REG_A0_X && node->instr->opc != OPC_MOV) {
         list_addtail(&node->false_dep_link, &state->false_a0_x_deps);
      } else {
         if (num == REG_A0_X)
            list_inithead(&state->false_a0_x_deps);
         *dep_ptr = node;
         *dst_n_ptr = dst_n;
      }
   }
}

/* This is where we handled full vs half-precision, and potential conflicts
 * between half and full precision that result in additional dependencies.
 * The 'reg' arg is really just to know half vs full precision.
 *
 * If src_n is positive, then this adds a dependency on a source register, and
 * src_n is the index passed into ir3_delayslots() for calculating the delay:
 * it corresponds to node->instr->srcs[src_n]. If src_n is negative, then
 * this is for the destination register corresponding to dst_n.
 */
static void
add_reg_dep(struct ir3_postsched_deps_state *state,
            struct ir3_postsched_node *node, const struct ir3_register *reg,
            unsigned num, int src_n, int dst_n)
{
   struct ir3_postsched_node **regs;
   unsigned *dst_n_ptr;
   enum ir3_reg_file file;
   unsigned size = reg_elem_size(reg);
   unsigned offset = ir3_reg_file_offset(reg, num, state->merged, &file);
   switch (file) {
   case IR3_FILE_FULL:
      assert(offset + size <= ARRAY_SIZE(state->regs));
      regs = state->regs;
      dst_n_ptr = state->dst_n;
      break;
   case IR3_FILE_HALF:
      assert(offset + 1 <= ARRAY_SIZE(state->half_regs));
      regs = state->half_regs;
      dst_n_ptr = state->half_dst_n;
      break;
   case IR3_FILE_SHARED:
      assert(offset + size <= ARRAY_SIZE(state->shared_regs));
      regs = state->shared_regs;
      dst_n_ptr = state->shared_dst_n;
      break;
   case IR3_FILE_NONGPR:
      assert(offset + size <= ARRAY_SIZE(state->nongpr_regs));
      regs = state->nongpr_regs;
      dst_n_ptr = state->nongpr_dst_n;
      break;
   }

   for (unsigned i = 0; i < size; i++)
      add_single_reg_dep(state, node, &regs[offset + i], &dst_n_ptr[offset + i], num, src_n, dst_n);
}

static void
calculate_deps(struct ir3_postsched_deps_state *state,
               struct ir3_postsched_node *node)
{
   /* Add dependencies on instructions that previously (or next,
    * in the reverse direction) wrote any of our src registers:
    */
   foreach_src_n (reg, i, node->instr) {
      if (reg->flags & (IR3_REG_CONST | IR3_REG_IMMED | IR3_REG_DUMMY))
         continue;

      if (reg->flags & IR3_REG_RELATIV) {
         /* mark entire array as read: */
         for (unsigned j = 0; j < reg->size; j++) {
            add_reg_dep(state, node, reg, reg->array.base + j, i, -1);
         }
      } else {
         u_foreach_bit (b, reg->wrmask) {
            add_reg_dep(state, node, reg, reg->num + b, i, -1);
         }
      }
   }

   /* And then after we update the state for what this instruction
    * wrote:
    */
   foreach_dst_n (reg, i, node->instr) {
      if (reg->wrmask == 0)
         continue;
      if (reg->flags & (IR3_REG_RT | IR3_REG_DUMMY))
         continue;
      if (reg->flags & IR3_REG_RELATIV) {
         /* mark the entire array as written: */
         for (unsigned j = 0; j < reg->size; j++) {
            add_reg_dep(state, node, reg, reg->array.base + j, -1, i);
         }
      } else {
         assert(reg->wrmask >= 1);
         u_foreach_bit (b, reg->wrmask) {
            add_reg_dep(state, node, reg, reg->num + b, -1, i);
         }
      }
   }
}

static void
calculate_forward_deps(struct ir3_postsched_ctx *ctx)
{
   struct ir3_postsched_deps_state state = {
      .ctx = ctx,
      .direction = F,
      .merged = ctx->v->mergedregs,
   };
   list_inithead(&state.false_a0_x_deps);

   foreach_instr (instr, &ctx->unscheduled_list) {
      calculate_deps(&state, instr->data);
   }
}

static void
calculate_reverse_deps(struct ir3_postsched_ctx *ctx)
{
   struct ir3_postsched_deps_state state = {
      .ctx = ctx,
      .direction = R,
      .merged = ctx->v->mergedregs,
   };
   list_inithead(&state.false_a0_x_deps);

   foreach_instr_rev (instr, &ctx->unscheduled_list) {
      calculate_deps(&state, instr->data);
   }
}

static void
sched_node_init(struct ir3_postsched_ctx *ctx, struct ir3_instruction *instr)
{
   struct ir3_postsched_node *n =
      rzalloc(ctx->mem_ctx, struct ir3_postsched_node);

   dag_init_node(ctx->dag, &n->dag);

   n->instr = instr;
   instr->data = n;
}

static bool
pons_succ_has_early_tex_use(struct ir3_block *blk, struct ir3_instruction *def_instr)
{
   if (!blk || def_instr->dsts_count == 0)
      return false;
   struct ir3_register *dst = def_instr->dsts[0];
   if (dst->wrmask == 0 || (dst->flags & (IR3_REG_SHARED | IR3_REG_RELATIV | IR3_REG_IMMED)))
      return false;
   unsigned dst_half = (dst->flags & IR3_REG_HALF) ? 1u : 0u;
   /* Only if def_instr is the LAST write to dst->num in blk */
   bool past_def = false;
   foreach_instr (bi, &blk->instr_list) {
      if (bi == def_instr) { past_def = true; continue; }
      if (!past_def) continue;
      if (bi->dsts_count > 0) {
         struct ir3_register *bd = bi->dsts[0];
         unsigned bh = (bd->flags & IR3_REG_HALF) ? 1u : 0u;
         if (bh == dst_half && bd->num == dst->num && !(bd->flags & IR3_REG_SHARED))
            return false;
      }
   }
   for (unsigned si = 0; si < 2; si++) {
      struct ir3_block *succ = blk->successors[si];
      if (!succ) continue;
      unsigned seen = 0;
      foreach_instr (sinstr, &succ->instr_list) {
         if (sinstr->opc == OPC_META_INPUT || sinstr->opc == OPC_META_PHI) continue;
         if (++seen > 6u) break;
         if (is_tex_or_prefetch(sinstr) || opc_cat(sinstr->opc) == 6) {
            foreach_src (src, sinstr) {
               if (src->flags & (IR3_REG_CONST | IR3_REG_IMMED | IR3_REG_SHARED)) continue;
               unsigned src_half = (src->flags & IR3_REG_HALF) ? 1u : 0u;
               if (src_half != dst_half) continue;
               unsigned elems = reg_elems(src);
               if (dst->num >= src->num && dst->num < src->num + elems)
                  return true;
            }
         }
      }
   }
   return false;
}

static void
sched_dag_max_delay_cb(struct dag_node *node, void *state)
{
   struct ir3_postsched_node *n = (struct ir3_postsched_node *)node;
   struct ir3_postsched_ctx *ctx = state;
   uint32_t max_delay = 0;
   static int s_xblk = -1;
   if (s_xblk < 0) {
      const char *xv = getenv("TU_POSTSCHED_XBLK");
      s_xblk = xv ? atoi(xv) : 0;
   }
   if (s_xblk && (s_xblk == 1 || ctx->v->type == MESA_SHADER_COMPUTE) &&
       pons_succ_has_early_tex_use(ctx->block, n->instr))
      max_delay = (s_xblk >= 3) ? 24 : 8;

   util_dynarray_foreach (&n->dag.edges, struct dag_edge, edge) {
      struct ir3_postsched_node *child =
         (struct ir3_postsched_node *)edge->child;
      unsigned delay = edge->data;
      unsigned sy_delay = 0;
      unsigned ss_delay = 0;

      if (child->has_sy_src && is_sy_producer(n->instr)) {
         sy_delay = postsched_sy_delay(n->instr, ctx->block->shader);
      }

      if (child->has_ss_src &&
          needs_ss(ctx->v->compiler, n->instr, child->instr)) {
         ss_delay = soft_ss_delay(n->instr);
      }

      delay = MAX3(delay, sy_delay, ss_delay);
      max_delay = MAX2(child->max_delay + delay, max_delay);
   }

   static int s_pred_prio = -1;
   if (s_pred_prio < 0) {
      const char *pv = getenv("TU_POSTSCHED_PRED_PRIO");
      s_pred_prio = (pv && pv[0] == '1') ? 1 : 0;
   }
   if (s_pred_prio && n->instr->dsts_count > 0 &&
       reg_num(n->instr->dsts[0]) == REG_P0) {
      max_delay += 16;
   }
   if (writes_addr1(n->instr)) {
      static int s_a1p = -1;
      if (s_a1p < 0) {
         const char *v = getenv("TU_A1_CSE");
         s_a1p = (v && v[0] >= '1' && v[0] <= '2') ? 1 : 0;
      }
      if (s_a1p)
         max_delay += 32;
   }
   n->max_delay = MAX2(n->max_delay, max_delay);
}

static void
sched_dag_init(struct ir3_postsched_ctx *ctx)
{
   ctx->dag = dag_create(ctx->mem_ctx);

   foreach_instr (instr, &ctx->unscheduled_list)
      sched_node_init(ctx, instr);

   calculate_forward_deps(ctx);
   calculate_reverse_deps(ctx);

   /*
    * To avoid expensive texture fetches, etc, from being moved ahead
    * of kills, track the kills we've seen so far, so we can add an
    * extra dependency on them for tex/mem instructions
    */
   struct util_dynarray kills;
   util_dynarray_init(&kills, ctx->mem_ctx);

   /* The last bary.f with the (ei) flag must be scheduled before any kills,
    * or the hw gets angry. Keep track of inputs here so we can add the
    * false dep on the kill instruction.
    */
   struct util_dynarray inputs;
   util_dynarray_init(&inputs, ctx->mem_ctx);

   /*
    * Normal srcs won't be in SSA at this point, those are dealt with in
    * calculate_forward_deps() and calculate_reverse_deps().  But we still
    * have the false-dep information in SSA form, so go ahead and add
    * dependencies for that here:
    */
   foreach_instr (instr, &ctx->unscheduled_list) {
      struct ir3_postsched_node *n = instr->data;

      foreach_ssa_src_n (src, i, instr) {
         if (src->block != instr->block)
            continue;

         /* we can end up with unused false-deps.. just skip them: */
         if (src->flags & IR3_INSTR_UNUSED)
            continue;

         struct ir3_postsched_node *sn = src->data;

         /* don't consider dependencies in other blocks: */
         if (src->block != instr->block)
            continue;

         dag_add_edge_max_data(&sn->dag, &n->dag, 0);
      }

      if (is_input(instr)) {
         util_dynarray_append(&inputs, instr);
      } else if (is_kill_or_demote(instr)) {
         util_dynarray_foreach (&inputs, struct ir3_instruction *, instrp) {
            struct ir3_instruction *input = *instrp;
            struct ir3_postsched_node *in = input->data;
            dag_add_edge_max_data(&in->dag, &n->dag, 0);
         }
         util_dynarray_append(&kills, instr);
      } else if (is_tex(instr) || is_mem(instr)) {
         util_dynarray_foreach (&kills, struct ir3_instruction *, instrp) {
            struct ir3_instruction *kill = *instrp;
            struct ir3_postsched_node *kn = kill->data;
            dag_add_edge_max_data(&kn->dag, &n->dag, 0);
         }
      }
   }

#ifndef NDEBUG
   dag_validate(ctx->dag, sched_dag_validate_cb, NULL);
#endif

   // TODO do we want to do this after reverse-dependencies?
   dag_traverse_bottom_up(ctx->dag, sched_dag_max_delay_cb, ctx);
}

static void
sched_dag_destroy(struct ir3_postsched_ctx *ctx)
{
   ctx->dag = NULL;
}

static struct ir3_legalize_state *
get_block_legalize_state(struct ir3_block *block)
{
   struct ir3_postsched_block_data *bd = block->data;
   return bd ? &bd->legalize_state : NULL;
}

static void
sched_block(struct ir3_postsched_ctx *ctx, struct ir3_block *block)
{
   ctx->block = block;
   struct ir3_postsched_block_data *bd =
      rzalloc(ctx->mem_ctx, struct ir3_postsched_block_data);
   block->data = bd;

   ir3_init_legalize_state(&bd->legalize_state, ctx->v->compiler);
   ir3_merge_pred_legalize_states(&bd->legalize_state, block,
                                  get_block_legalize_state);

   /* Initialize the ss/sy_delay by taking the maximum from the predecessors.
    * TODO: disable carrying over tex prefetch delays from the preamble for now
    * as this seems to negatively affect nop count and stalls. This should be
    * revisited in the future.
    */
   if (block != ir3_after_preamble(ctx->ir)) {
      for (unsigned i = 0; i < block->predecessors_count; i++) {
         struct ir3_block *pred = block->predecessors[i];
         struct ir3_postsched_block_data *pred_bd = pred->data;

         if (pred_bd) {
            bd->sy_delay = MAX2(bd->sy_delay, pred_bd->sy_delay);
            bd->ss_delay = MAX2(bd->ss_delay, pred_bd->ss_delay);
         }
      }
   }

   /* The terminator has to stay at the end. Instead of trying to set up
    * dependencies to achieve this, it's easier to just remove it now and add it
    * back after scheduling.
    */
   struct ir3_instruction *terminator = ir3_block_take_terminator(block);

   /* move all instructions to the unscheduled list, and
    * empty the block's instruction list (to which we will
    * be inserting).
    */
   list_replace(&block->instr_list, &ctx->unscheduled_list);
   list_inithead(&block->instr_list);

   // TODO once we are using post-sched for everything we can
   // just not stick in NOP's prior to post-sched, and drop this.
   // for now keep this, since it makes post-sched optional:
   foreach_instr_safe (instr, &ctx->unscheduled_list) {
      switch (instr->opc) {
      case OPC_NOP:
         list_delinit(&instr->node);
         break;
      default:
         break;
      }
   }

   sched_dag_init(ctx);

   /* First schedule all meta:input instructions, followed by
    * tex-prefetch.  We want all of the instructions that load
    * values into registers before the shader starts to go
    * before any other instructions.  But in particular we
    * want inputs to come before prefetches.  This is because
    * a FS's bary_ij input may not actually be live in the
    * shader, but it should not be scheduled on top of any
    * other input (but can be overwritten by a tex prefetch)
    */
   foreach_instr_safe (instr, &ctx->unscheduled_list)
      if (instr->opc == OPC_META_INPUT)
         schedule(ctx, instr);

   foreach_instr_safe (instr, &ctx->unscheduled_list)
      if (instr->opc == OPC_META_TEX_PREFETCH)
         schedule(ctx, instr);

   foreach_instr_safe (instr, &ctx->unscheduled_list)
      if (instr->opc == OPC_PUSH_CONSTS_LOAD_MACRO)
         schedule(ctx, instr);

   while (!list_is_empty(&ctx->unscheduled_list)) {
      struct ir3_instruction *instr = choose_instr(ctx);

      unsigned delay = node_delay(ctx, instr->data);
      d("delay=%u", delay);

      assert(delay <= 6);

      schedule(ctx, instr);
   }

   sched_dag_destroy(ctx);

   if (terminator) {
      terminator->flags |= ir3_required_sync_flags(
         &bd->legalize_state, ctx->v->compiler, terminator);
      ir3_update_legalize_state(&bd->legalize_state, ctx->v->compiler,
                                terminator);
      list_addtail(&terminator->node, &block->instr_list);
   }
}

static bool
is_self_mov(struct ir3_instruction *instr)
{
   if (!is_same_type_mov(instr, false))
      return false;

   if (instr->dsts[0]->num != instr->srcs[0]->num)
      return false;

   if (instr->dsts[0]->flags & IR3_REG_RELATIV)
      return false;

   if (instr->cat1.round != ROUND_ZERO)
      return false;

   if (instr->srcs[0]->flags &
       (IR3_REG_CONST | IR3_REG_IMMED | IR3_REG_RELATIV))
      return false;

   return true;
}

/* sometimes we end up w/ in-place mov's, ie. mov.u32u32 r1.y, r1.y
 * as a result of places were before RA we are not sure that it is
 * safe to eliminate.  We could eliminate these earlier, but sometimes
 * they are tangled up in false-dep's, etc, so it is easier just to
 * let them exist until after RA
 */
static void
cleanup_self_movs(struct ir3 *ir)
{
   foreach_block (block, &ir->block_list) {
      foreach_instr_safe (instr, &block->instr_list) {
         for (unsigned i = 0; i < instr->deps_count; i++) {
            if (instr->deps[i] && is_self_mov(instr->deps[i])) {
               instr->deps[i] = NULL;
            }
         }

         if (is_self_mov(instr))
            list_delinit(&instr->node);
      }
   }
}

/* PONS v124 (TU_V124_FS, default 0 = off): post-RA cross-block fill.
 *
 * When a block B ends in a conditional branch and its schedule has nop
 * cycles (typically the 6-cycle cmps->br wait, or an ALU->tex/SFU wait),
 * leading pure-ALU instructions of a successor S whose only predecessor is B
 * are moved into B and B is re-scheduled, so they can sit in the nop slots.
 * The moved instructions write a GPR that is dead on entry to B's other
 * successor, and nothing in S before them touches their registers, so every
 * lane that reaches S sees the same operations on the same values, and every
 * other lane only gets a dead register written (post-RA liveness).
 * Registers are not re-allocated (no pressure/wave change).
 *
 * Each candidate prefix is tried: B and S are trial-scheduled and undone.
 * A move is kept only if B's issue cycles do not grow, B+S issue cycles do
 * not grow, and a single-wave latency model (tex 200, SFU 16 cycles,
 * (sy)/(ss) wait for all) says the path through S is not slower and the
 * other path is at most 0 (ALU) / 8 (fetch) cycles slower; the best
 * 4*latency_gain + issue_gain wins.  The soft (ss)/(sy) delays B and S hand
 * on are pinned to their baseline values so later blocks schedule as before.
 *
 * bit 0 (1): move pure ALU (fills nop slots; issue cycles).
 * bit 2 (4): also move explicit-address fetches (isam/isaml/saml: no
 *            implicit derivatives, no side effects, no faults) so they issue
 *            before the branch (latency hiding).  On the other path the
 *            fetch stays in flight, so it is only moved if no instruction
 *            reachable from there touches its registers before that path
 *            syncs anyway (no new (sy)/(ss) there).
 * bit 1 (2): apply to non-FS stages too (default: FS only).
 */
static unsigned
pons_v124_bits(void)
{
   static int s = -1;
   if (s < 0) {
      const char *v = getenv("TU_V124_FS");
      s = (v && v[0]) ? atoi(v) : 0;
   }
   return (unsigned)s;
}

#define PONS_V124_MAXC 8
#define PONS_V124_SCAN 32

struct pons_v124 {
   struct ir3_block **blocks;
   regmask_t *live_in;
   int *soft_ovr; /* per block: baseline soft (sy,ss) delays to restore, -1 = none */
   unsigned count;
   unsigned first_main;
   unsigned bits;
   bool merged;
};

struct pons_v124_snap {
   struct ir3_instruction **instrs;
   uint32_t *flags;
   unsigned n;
};

static int
pons_v124_idx(struct pons_v124 *x, struct ir3_block *b)
{
   for (unsigned i = 0; i < x->count; i++) {
      if (x->blocks[i] == b)
         return i;
   }
   return -1;
}

/* Backwards liveness transfer on physical registers.  Conservative: only
 * plain (non-relative) writes of real instructions kill.
 */
static void
pons_v124_live_xfer(regmask_t *live, struct ir3_instruction *instr)
{
   if (!is_meta(instr) && instr->opc != OPC_ALIAS && !instr->repeat) {
      foreach_dst (dst, instr) {
         if (dst->flags & (IR3_REG_RT | IR3_REG_DUMMY | IR3_REG_RELATIV |
                           IR3_REG_IMMED | IR3_REG_CONST))
            continue;
         if (!dst->wrmask)
            continue;
         regmask_clear(live, dst);
      }
   }
   foreach_src (src, instr) {
      if (src->flags & (IR3_REG_IMMED | IR3_REG_CONST | IR3_REG_DUMMY))
         continue;
      regmask_set(live, src);
      if (instr->repeat && (src->flags & IR3_REG_R) &&
          !(src->flags & IR3_REG_RELATIV)) {
         /* (rptN) with (r): consecutive components are read too. */
         struct ir3_register tmp = *src;
         for (unsigned r = 1; r <= instr->repeat; r++) {
            tmp.num = src->num + r;
            tmp.wrmask = 1;
            regmask_set(live, &tmp);
         }
      }
   }
}

static bool
pons_v124_regmask_eq(regmask_t *a, regmask_t *b)
{
   return !memcmp(a->full, b->full, sizeof(a->full)) &&
          !memcmp(a->half, b->half, sizeof(a->half)) &&
          !memcmp(a->shared, b->shared, sizeof(a->shared)) &&
          !memcmp(a->nongpr, b->nongpr, sizeof(a->nongpr));
}

static struct pons_v124 *
pons_v124_init(struct ir3_postsched_ctx *ctx)
{
   unsigned bits = pons_v124_bits();
   if (!bits)
      return NULL;
   bool fs = ctx->v->type == MESA_SHADER_FRAGMENT;
   if (!(bits & 5) || (!fs && !(bits & 2)))
      return NULL;

   struct pons_v124 *x = rzalloc(ctx->mem_ctx, struct pons_v124);
   x->merged = ctx->v->mergedregs;
   x->bits = bits;
   foreach_block (block, &ctx->ir->block_list)
      x->count++;
   x->blocks = ralloc_array(ctx->mem_ctx, struct ir3_block *, x->count);
   x->live_in = ralloc_array(ctx->mem_ctx, regmask_t, x->count);
   x->soft_ovr = ralloc_array(ctx->mem_ctx, int, 2 * x->count);
   for (unsigned k = 0; k < 2 * x->count; k++)
      x->soft_ovr[k] = -1;
   struct ir3_block *main_start = ir3_after_preamble(ctx->ir);
   unsigned i = 0;
   x->first_main = 0;
   foreach_block (block, &ctx->ir->block_list) {
      if (block == main_start)
         x->first_main = i;
      x->blocks[i] = block;
      regmask_init(&x->live_in[i], x->merged);
      i++;
   }

   bool progress;
   do {
      progress = false;
      for (int b = x->count - 1; b >= 0; b--) {
         struct ir3_block *block = x->blocks[b];
         regmask_t live;
         regmask_init(&live, x->merged);
         for (unsigned s = 0; s < 2; s++) {
            if (!block->successors[s])
               continue;
            int si = pons_v124_idx(x, block->successors[s]);
            if (si >= 0)
               regmask_or(&live, &live, &x->live_in[si]);
         }
         foreach_instr_rev (instr, &block->instr_list)
            pons_v124_live_xfer(&live, instr);
         if (!pons_v124_regmask_eq(&live, &x->live_in[b])) {
            x->live_in[b] = live;
            progress = true;
         }
      }
   } while (progress);

   return x;
}

static bool
pons_v124_movable(struct ir3_instruction *instr, struct ir3_compiler *compiler)
{
   if (is_meta(instr) || instr->opc == OPC_NOP)
      return false;
   unsigned cat = opc_cat(instr->opc);
   if (cat == 1) {
      if (instr->opc != OPC_MOV)
         return false;
   } else if (cat != 2 && cat != 3) {
      return false;
   }
   if (is_input(instr) || instr->repeat || ir3_instr_is_rpt(instr) ||
       instr->deps_count || instr->address || (instr->flags & IR3_INSTR_UL))
      return false;
   if (is_scalar_alu(instr, compiler))
      return false;
   if (instr->dsts_count != 1)
      return false;
   struct ir3_register *dst = instr->dsts[0];
   if (!dst->wrmask ||
       (dst->flags & (IR3_REG_SHARED | IR3_REG_RELATIV | IR3_REG_RT |
                      IR3_REG_DUMMY | IR3_REG_UNIFORM | IR3_REG_PREDICATE)) ||
       !is_reg_gpr(dst))
      return false;
   foreach_src (src, instr) {
      if (src->flags & (IR3_REG_RELATIV | IR3_REG_PREDICATE))
         return false;
      if (src->flags & (IR3_REG_CONST | IR3_REG_IMMED))
         continue;
      if (!is_reg_gpr(src))
         return false;
   }
   return true;
}

/* Explicit-address fetch through the texture unit: no implicit derivatives,
 * no side effects, out-of-range coordinates do not fault.
 */
static bool
pons_v124_fetch_movable(struct ir3_instruction *instr)
{
   switch (instr->opc) {
   case OPC_ISAM:
   case OPC_ISAML:
   case OPC_SAML:
      break;
   default:
      return false;
   }
   if (instr->repeat || instr->deps_count || instr->dsts_count != 1 ||
       ir3_instr_is_rpt(instr))
      return false;
   struct ir3_register *dst = instr->dsts[0];
   if (!dst->wrmask ||
       (dst->flags & (IR3_REG_SHARED | IR3_REG_RELATIV | IR3_REG_RT |
                      IR3_REG_DUMMY | IR3_REG_UNIFORM | IR3_REG_PREDICATE)) ||
       !is_reg_gpr(dst))
      return false;
   foreach_src (src, instr) {
      if (src->flags & (IR3_REG_RELATIV | IR3_REG_PREDICATE))
         return false;
      if (src->flags & (IR3_REG_CONST | IR3_REG_IMMED))
         continue;
      if (!is_reg_gpr(src) && reg_num(src) != REG_A0)
         return false;
   }
   return true;
}

/* On the path(s) that do not need the hoisted fetch, its write stays
 * pending.  Walk forward from o: every instruction that touches the fetch's
 * dsts (or writes its srcs) before the path syncs anyway (an instruction
 * that reads a register still pending from b, or from a fetch earlier in the
 * same block) would get a new (sy)/(ss), so reject.  Paths that reach an
 * existing sync point first are fine.
 */
static bool
pons_v124_opath_ok(struct pons_v124 *x, struct ir3_block *o,
                   struct ir3_block *b, struct ir3_instruction *instr,
                   struct ir3_legalize_state *bst)
{
   regmask_t d, s;
   regmask_init(&d, x->merged);
   regmask_init(&s, x->merged);
   foreach_dst (dst, instr)
      regmask_set(&d, dst);
   foreach_src (src, instr) {
      if (!(src->flags & (IR3_REG_CONST | IR3_REG_IMMED)))
         regmask_set(&s, src);
   }
   bool *seen = rzalloc_array(NULL, bool, x->count);
   struct ir3_block **work = ralloc_array(seen, struct ir3_block *, x->count);
   regmask_t *wpend = ralloc_array(seen, regmask_t, x->count);
   unsigned nw = 0;
   int oi = pons_v124_idx(x, o);
   if (oi < 0) {
      ralloc_free(seen);
      return false;
   }
   seen[oi] = true;
   wpend[nw] = bst->needs_sy;
   work[nw++] = o;
   bool ok = true;
   for (unsigned wi = 0; wi < nw && ok; wi++) {
      struct ir3_block *blk = work[wi];
      regmask_t pend = wpend[wi];
      bool synced = false;
      /* postsched may reorder the block, so a sync point anywhere in it
       * ends the walk, but a touch anywhere in it rejects.
       */
      foreach_instr (oi2, &blk->instr_list) {
         foreach_src (src, oi2) {
            if (src->flags & (IR3_REG_IMMED | IR3_REG_CONST | IR3_REG_DUMMY))
               continue;
            if (regmask_get(&pend, src))
               synced = true;
         }
         foreach_dst (dst, oi2) {
            if (dst->flags & (IR3_REG_RT | IR3_REG_DUMMY | IR3_REG_IMMED |
                              IR3_REG_CONST))
               continue;
            if (regmask_get(&d, dst) || regmask_get(&s, dst))
               ok = false;
         }
         foreach_src (src, oi2) {
            if (src->flags & (IR3_REG_IMMED | IR3_REG_CONST | IR3_REG_DUMMY))
               continue;
            if (regmask_get(&d, src))
               ok = false;
         }
         if (!ok)
            break;
         if (is_sy_producer(oi2)) {
            foreach_dst (dst, oi2)
               regmask_set(&pend, dst);
         }
      }
      if (!ok || synced)
         continue;
      for (unsigned k = 0; k < 2; k++) {
         struct ir3_block *succ = blk->successors[k];
         if (!succ)
            continue;
         int si = pons_v124_idx(x, succ);
         if (si < 0 || seen[si])
            continue;
         if (succ == b) {
            ok = false; /* back to b while still pending: be safe */
            break;
         }
         seen[si] = true;
         wpend[nw] = pend; /* pending fetches carried along this path */
         work[nw++] = succ;
      }
   }
   ralloc_free(seen);
   return ok;
}

static void
pons_v124_mark_stay(regmask_t *w, regmask_t *r, struct ir3_instruction *instr)
{
   foreach_dst (dst, instr) {
      if (dst->flags & (IR3_REG_RT | IR3_REG_DUMMY | IR3_REG_IMMED |
                        IR3_REG_CONST))
         continue;
      regmask_set(w, dst);
      if (instr->repeat && !(dst->flags & IR3_REG_RELATIV)) {
         struct ir3_register tmp = *dst;
         for (unsigned k = 1; k <= instr->repeat; k++) {
            tmp.num = dst->num + k;
            tmp.wrmask = 1;
            regmask_set(w, &tmp);
         }
      }
   }
   foreach_src (src, instr) {
      if (src->flags & (IR3_REG_IMMED | IR3_REG_CONST | IR3_REG_DUMMY))
         continue;
      regmask_set(r, src);
      if (instr->repeat && !(src->flags & IR3_REG_RELATIV)) {
         struct ir3_register tmp = *src;
         for (unsigned k = 1; k <= instr->repeat; k++) {
            tmp.num = src->num + k;
            tmp.wrmask = 1;
            regmask_set(r, &tmp);
         }
      }
   }
}

/* Leading movable instructions of s (s's only predecessor is the block
 * being scheduled), whose dst is dead at olive.  With bst (the scheduled
 * block's final legalize state), instructions that would need (ss)/(sy) at
 * the end of that block are left in s.
 */
static unsigned
pons_v124_collect(struct pons_v124 *x, struct ir3_compiler *compiler,
                  struct ir3_block *s, struct ir3_block *o, regmask_t *olive,
                  struct ir3_legalize_state *bst,
                  struct ir3_instruction **cands, unsigned maxc)
{
   regmask_t w, r;
   regmask_init(&w, x->merged);
   regmask_init(&r, x->merged);
   unsigned n = 0, scanned = 0;
   bool seen_kill = false;
   foreach_instr (instr, &s->instr_list) {
      if (is_terminator(instr) || n >= maxc || ++scanned > PONS_V124_SCAN)
         break;
      if (instr->opc == OPC_META_PHI)
         return 0;
      if (is_kill_or_demote(instr))
         seen_kill = true;
      bool alu = (x->bits & 1) && pons_v124_movable(instr, compiler);
      bool fetch = !alu && (x->bits & 4) && !seen_kill &&
                   pons_v124_fetch_movable(instr) &&
                   (!bst || pons_v124_opath_ok(x, o, s->predecessors[0],
                                               instr, bst));
      if (alu || fetch) {
         struct ir3_register *dst = instr->dsts[0];
         bool ok = !regmask_get(olive, dst) && !regmask_get(&w, dst) &&
                   !regmask_get(&r, dst);
         foreach_src (src, instr) {
            if (!ok)
               break;
            if (src->flags & (IR3_REG_CONST | IR3_REG_IMMED))
               continue;
            if (regmask_get(&w, src))
               ok = false;
         }
         foreach_dst (d2, instr) {
            if (ok && (regmask_get(olive, d2) || regmask_get(&w, d2) ||
                       regmask_get(&r, d2)))
               ok = false;
         }
         if (ok && bst) {
            uint32_t saved = instr->flags;
            if (ir3_required_sync_flags(bst, compiler, instr) &
                (IR3_INSTR_SS | IR3_INSTR_SY))
               ok = false;
            instr->flags = saved;
         }
         if (ok) {
            cands[n++] = instr;
            continue;
         }
      }
      /* It stays in s: later candidates must not cross it. */
      pons_v124_mark_stay(&w, &r, instr);
   }
   return n;
}

static void
pons_v124_snap_take(void *mem, struct pons_v124_snap *sn, struct ir3_block *b)
{
   unsigned n = 0;
   foreach_instr (instr, &b->instr_list)
      n++;
   sn->instrs = ralloc_array(mem, struct ir3_instruction *, n);
   sn->flags = ralloc_array(mem, uint32_t, n);
   sn->n = 0;
   foreach_instr (instr, &b->instr_list) {
      sn->instrs[sn->n] = instr;
      sn->flags[sn->n] = instr->flags & (IR3_INSTR_SS | IR3_INSTR_SY);
      sn->n++;
   }
}

static bool
pons_v124_in(struct ir3_instruction *instr, struct ir3_instruction **set,
             unsigned n)
{
   for (unsigned i = 0; i < n; i++) {
      if (set[i] == instr)
         return true;
   }
   return false;
}

/* Rebuild b from the snapshot, leaving out the instructions in skip. */
static void
pons_v124_snap_restore(struct pons_v124_snap *sn, struct ir3_block *b,
                       struct ir3_instruction **skip, unsigned nskip)
{
   foreach_instr_safe (instr, &b->instr_list)
      list_delinit(&instr->node);
   list_inithead(&b->instr_list);
   for (unsigned k = 0; k < sn->n; k++) {
      struct ir3_instruction *instr = sn->instrs[k];
      if (pons_v124_in(instr, skip, nskip))
         continue; /* moved elsewhere: leave it where it is */
      list_delinit(&instr->node);
      instr->block = b;
      instr->flags = (instr->flags & ~(IR3_INSTR_SS | IR3_INSTR_SY)) |
                     sn->flags[k];
      list_addtail(&instr->node, &b->instr_list);
   }
}

/* Move instrs (in order) to the end of b, before its terminator. */
static void
pons_v124_move_in(struct ir3_block *b, struct ir3_instruction **instrs,
                  unsigned n)
{
   struct ir3_instruction *term = ir3_block_get_terminator(b);
   for (unsigned i = 0; i < n; i++) {
      list_delinit(&instrs[i]->node);
      instrs[i]->block = b;
      instrs[i]->flags &= ~(IR3_INSTR_SS | IR3_INSTR_SY);
      if (term)
         list_addtail(&instrs[i]->node, &term->node);
      else
         list_addtail(&instrs[i]->node, &b->instr_list);
   }
}

static unsigned
pons_v124_cost(struct ir3_postsched_ctx *ctx, struct ir3_block *b)
{
   struct ir3_postsched_block_data *bd = b->data;
   struct ir3_legalize_state *st = &bd->legalize_state;
   unsigned c = st->cycle;
   struct ir3_instruction *t = ir3_block_get_terminator(b);
   if (t) {
      unsigned saved = st->cycle;
      bool counted = is_flow(t) && t->opc != OPC_JUMP && t->opc != OPC_BR &&
                     t->opc != OPC_BRAA && t->opc != OPC_BRAO;
      if (counted && st->cycle)
         st->cycle--;
      c += ir3_required_delay(st, ctx->v->compiler, t);
      st->cycle = saved;
   }
   return c;
}

static unsigned
pons_v124_issue(struct ir3_block *b, struct ir3_compiler *compiler)
{
   /* mirrors count_instruction() in ir3_legalize.c */
   unsigned n = 0;
   foreach_instr (instr, &b->instr_list) {
      if (is_terminator(instr))
         continue;
      bool counted = (is_alu(instr) && !is_scalar_alu(instr, compiler)) ||
                     (is_flow(instr) && instr->opc != OPC_JUMP &&
                      instr->opc != OPC_BR && instr->opc != OPC_BRAA &&
                      instr->opc != OPC_BRAO);
      if (counted)
         n += 1 + instr->repeat + instr->nop;
   }
   return n;
}

#define PONS_V124_LTEX 200
#define PONS_V124_LSFU 16

/* Single-wave latency model: in-order issue, (sy)/(ss) wait for all
 * outstanding fetches/SFU results once a pending register is touched.
 */
struct pons_v124_lat {
   regmask_t sy, ss;
   int t, sy_done, ss_done;
};

static bool
pons_v124_lat_touch(regmask_t *m, struct ir3_instruction *instr)
{
   foreach_src (src, instr) {
      if (src->flags & (IR3_REG_IMMED | IR3_REG_CONST | IR3_REG_DUMMY))
         continue;
      if (regmask_get(m, src))
         return true;
   }
   foreach_dst (dst, instr) {
      if (dst->flags & (IR3_REG_RT | IR3_REG_DUMMY))
         continue;
      if (regmask_get(m, dst))
         return true;
   }
   return false;
}

static void
pons_v124_lat_run(struct pons_v124_lat *l, struct ir3_block *b,
                  bool scheduled, unsigned term_delay)
{
   foreach_instr (instr, &b->instr_list) {
      if (is_meta(instr) || instr->opc == OPC_NOP)
         continue;
      if (pons_v124_lat_touch(&l->sy, instr)) {
         l->t = MAX2(l->t, l->sy_done);
         regmask_init(&l->sy, l->sy.mergedregs);
      }
      if (pons_v124_lat_touch(&l->ss, instr)) {
         l->t = MAX2(l->t, l->ss_done);
         regmask_init(&l->ss, l->ss.mergedregs);
      }
      unsigned d = 0;
      if (is_terminator(instr))
         d = term_delay;
      else if (scheduled && instr->data)
         d = ((struct ir3_postsched_node *)instr->data)->delay;
      l->t += d + 1 + instr->repeat;
      regmask_t *m = NULL;
      if (is_sy_producer(instr)) {
         l->sy_done = MAX2(l->sy_done, l->t + PONS_V124_LTEX);
         m = &l->sy;
      } else if (is_sfu(instr)) {
         l->ss_done = MAX2(l->ss_done, l->t + PONS_V124_LSFU);
         m = &l->ss;
      }
      if (m) {
         foreach_dst (dst, instr) {
            if (!(dst->flags & (IR3_REG_RT | IR3_REG_DUMMY)))
               regmask_set(m, dst);
         }
      }
   }
}

static unsigned
pons_v124_term_delay(struct ir3_postsched_ctx *ctx, struct ir3_block *b)
{
   struct ir3_postsched_block_data *bd = b->data;
   struct ir3_instruction *t = ir3_block_get_terminator(b);
   if (!bd || !t)
      return 0;
   struct ir3_legalize_state *st = &bd->legalize_state;
   unsigned saved = st->cycle;
   bool counted = is_flow(t) && t->opc != OPC_JUMP && t->opc != OPC_BR &&
                  t->opc != OPC_BRAA && t->opc != OPC_BRAO;
   if (counted && st->cycle)
      st->cycle--;
   unsigned d = ir3_required_delay(st, ctx->v->compiler, t);
   st->cycle = saved;
   return d;
}

/* The soft (ss)/(sy) delays b hands to its successors only steer their
 * scheduling heuristics.  Keep the baseline values so that the successors,
 * in particular the one that gets nothing, are scheduled as before.
 */
static void
pons_v124_soft(struct ir3_block *b, unsigned *soft, bool record)
{
   struct ir3_postsched_block_data *bd = b->data;
   if (record) {
      soft[0] = bd->sy_delay;
      soft[1] = bd->ss_delay;
   } else {
      bd->sy_delay = soft[0];
      bd->ss_delay = soft[1];
   }
}

static void sched_block(struct ir3_postsched_ctx *ctx, struct ir3_block *block);

/* One trial: move cand[i][0..k[i]) into b, schedule b and the snapshotted
 * successors (without the moved instructions), return the costs, undo all.
 */
static bool
pons_v124_trial(struct ir3_postsched_ctx *ctx, struct ir3_block *b,
                struct pons_v124_snap *sb, struct pons_v124_snap *ss,
                struct ir3_instruction *cand[2][PONS_V124_MAXC],
                const unsigned *k, unsigned *cb, unsigned *cs,
                struct ir3_legalize_state *bst_out, int *lat,
                unsigned *soft, int *ssoft)
{
   void *saved_mem = ctx->mem_ctx;
   ctx->mem_ctx = ralloc_context(NULL);
   bool ok = true;
   for (unsigned i = 0; i < 2; i++) {
      if (k[i])
         pons_v124_move_in(b, cand[i], k[i]);
   }
   sched_block(ctx, b);
   pons_v124_soft(b, soft, bst_out != NULL);
   *cb = pons_v124_cost(ctx, b);
   if (bst_out)
      *bst_out = ((struct ir3_postsched_block_data *)b->data)->legalize_state;
   for (unsigned i = 0; i < 2; i++) {
      for (unsigned j = 0; j < k[i]; j++) {
         if (cand[i][j]->flags & (IR3_INSTR_SS | IR3_INSTR_SY))
            ok = false;
      }
   }
   struct pons_v124_lat lb;
   regmask_init(&lb.sy, ctx->v->mergedregs);
   regmask_init(&lb.ss, ctx->v->mergedregs);
   lb.t = lb.sy_done = lb.ss_done = 0;
   pons_v124_lat_run(&lb, b, true, pons_v124_term_delay(ctx, b));
   for (unsigned i = 0; i < 2; i++) {
      struct ir3_block *s = b->successors[i];
      cs[i] = 0;
      bool sched = false;
      if (ss[i].instrs) {
         pons_v124_snap_restore(&ss[i], s, cand[i], k[i]);
         sched_block(ctx, s);
         cs[i] = pons_v124_cost(ctx, s);
         sched = true;
         if (ssoft) {
            struct ir3_postsched_block_data *sbd = s->data;
            ssoft[2 * i] = sbd->sy_delay;
            ssoft[2 * i + 1] = sbd->ss_delay;
         }
      }
      struct pons_v124_lat l = lb;
      pons_v124_lat_run(&l, s, sched, sched ? pons_v124_term_delay(ctx, s) : 0);
      lat[i] = l.t;
   }
   /* undo */
   pons_v124_snap_restore(sb, b, NULL, 0);
   b->data = NULL;
   for (unsigned i = 0; i < 2; i++) {
      if (ss[i].instrs) {
         pons_v124_snap_restore(&ss[i], b->successors[i], NULL, 0);
         b->successors[i]->data = NULL;
      }
   }
   ralloc_free(ctx->mem_ctx);
   ctx->mem_ctx = saved_mem;
   ctx->dag = NULL;
   return ok;
}

/* After the donor successor is scheduled for real, hand on the soft delays
 * it had in the baseline, so blocks further down see the same heuristic
 * inputs as without the move.
 */
static void
pons_v124_after_block(struct pons_v124 *x, struct ir3_block *b)
{
   int i = pons_v124_idx(x, b);
   if (i < 0 || x->soft_ovr[2 * i] < 0 || !b->data)
      return;
   struct ir3_postsched_block_data *bd = b->data;
   bd->sy_delay = x->soft_ovr[2 * i];
   bd->ss_delay = x->soft_ovr[2 * i + 1];
}

static bool
pons_v124_try_block(struct ir3_postsched_ctx *ctx, struct pons_v124 *x,
                    struct ir3_block *b)
{
   struct ir3_compiler *compiler = ctx->v->compiler;
   struct ir3_instruction *term = ir3_block_get_terminator(b);
   if (!term)
      return false;
   switch (term->opc) {
   case OPC_BR:
   case OPC_BRAA:
   case OPC_BRAO:
   case OPC_BANY:
   case OPC_BALL:
      break;
   default:
      return false;
   }
   int bi = pons_v124_idx(x, b);
   if (bi < 0 || (unsigned)bi < x->first_main || b->in_early_preamble)
      return false;
   if (!b->successors[0] || !b->successors[1] ||
       b->successors[0] == b->successors[1])
      return false;

   struct ir3_instruction *cand[2][PONS_V124_MAXC];
   unsigned nc[2] = {0, 0};
   int oidx[2] = {-1, -1};
   for (unsigned i = 0; i < 2; i++) {
      struct ir3_block *s = b->successors[i], *o = b->successors[1 - i];
      if (s == b || s->predecessors_count != 1 || s->predecessors[0] != b ||
          s->data || s->loop_depth != b->loop_depth || s->in_early_preamble)
         continue;
      int si = pons_v124_idx(x, s), oi = pons_v124_idx(x, o);
      if (si < 0 || oi < 0 || si <= bi)
         continue;
      oidx[i] = oi;
      nc[i] = pons_v124_collect(x, compiler, s, o, &x->live_in[oi], NULL,
                                cand[i], PONS_V124_MAXC);
   }
   if (!nc[0] && !nc[1])
      return false;

   void *mem = ralloc_context(NULL);
   struct pons_v124_snap sb = {0}, ss[2] = {{0}, {0}};
   pons_v124_snap_take(mem, &sb, b);
   for (unsigned i = 0; i < 2; i++) {
      if (nc[i])
         pons_v124_snap_take(mem, &ss[i], b->successors[i]);
   }

   /* Baseline. */
   unsigned zero[2] = {0, 0}, cb0, cs0[2];
   int lat0[2];
   unsigned soft[2] = {0, 0};
   struct ir3_legalize_state *bst = ralloc(mem, struct ir3_legalize_state);
   int ssoft[4] = {-1, -1, -1, -1};
   pons_v124_trial(ctx, b, &sb, ss, cand, zero, &cb0, cs0, bst, lat0, soft,
                   ssoft);
   unsigned issue = pons_v124_issue(b, compiler);
   unsigned slack = cb0 > issue ? cb0 - issue : 0;

   int best_gain = 0;
   unsigned best_k[2] = {0, 0};
   for (unsigned i = 0; i < 2; i++) {
      if (!nc[i])
         continue;
      nc[i] = pons_v124_collect(x, compiler, b->successors[i],
                                b->successors[1 - i], &x->live_in[oidx[i]],
                                bst, cand[i], PONS_V124_MAXC);
      unsigned nfetch = 0;
      for (unsigned kk = 1; kk <= nc[i]; kk++) {
         bool is_fetch = is_tex(cand[i][kk - 1]);
         nfetch += is_fetch;
         /* ALU needs a free issue slot in b; a fetch issue is not an ALU slot */
         if (kk - nfetch > slack)
            break;
         unsigned k[2] = {0, 0}, cb1, cs1[2];
         int lat1[2];
         k[i] = kk;
         if (!pons_v124_trial(ctx, b, &sb, ss, cand, k, &cb1, cs1, NULL, lat1,
                              soft, NULL))
            continue;
         if (cb1 > cb0)
            continue;
         int igain = (int)(cb0 + cs0[i]) - (int)(cb1 + cs1[i]);
         int lgain = lat0[i] - lat1[i];
         int ocost = lat1[1 - i] - lat0[1 - i];
         if (igain < 0 || lgain < 0 || ocost > (nfetch ? 8 : 0))
            continue;
         int gain = 4 * lgain + igain;
         if (gain > best_gain) {
            best_gain = gain;
            best_k[0] = k[0];
            best_k[1] = k[1];
         }
      }
   }

   bool done = false;
   if (best_gain > 0) {
      for (unsigned i = 0; i < 2; i++) {
         if (best_k[i])
            pons_v124_move_in(b, cand[i], best_k[i]);
      }
      sched_block(ctx, b);
      pons_v124_soft(b, soft, false);
      for (unsigned i = 0; i < 2; i++) {
         if (ss[i].instrs) {
            pons_v124_snap_restore(&ss[i], b->successors[i], cand[i],
                                   best_k[i]);
            b->successors[i]->data = NULL;
            if (best_k[i]) {
               int si = pons_v124_idx(x, b->successors[i]);
               x->soft_ovr[2 * si] = ssoft[2 * i];
               x->soft_ovr[2 * si + 1] = ssoft[2 * i + 1];
            }
         }
      }
      done = true;
   }
   ralloc_free(mem);
   return done;
}

bool
ir3_postsched(struct ir3 *ir, struct ir3_shader_variant *v)
{
   struct ir3_postsched_ctx ctx = {
      .ir = ir,
      .v = v,
      .mem_ctx = ralloc_context(NULL),
   };

   cleanup_self_movs(ir);

   foreach_block (block, &ir->block_list) {
      block->data = NULL;
   }

   struct pons_v124 *pons_x = pons_v124_init(&ctx);
   foreach_block (block, &ir->block_list) {
      if (!pons_x || !pons_v124_try_block(&ctx, pons_x, block))
         sched_block(&ctx, block);
      if (pons_x)
         pons_v124_after_block(pons_x, block);
   }

   ralloc_free(ctx.mem_ctx);
   return true;
}
