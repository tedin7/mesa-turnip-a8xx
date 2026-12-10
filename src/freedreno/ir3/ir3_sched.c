/*
 * Copyright © 2014 Rob Clark <robclark@freedesktop.org>
 * SPDX-License-Identifier: MIT
 *
 * Authors:
 *    Rob Clark <robclark@freedesktop.org>
 */

#include "util/dag.h"
#include "util/u_math.h"

#include "ir3.h"
#include "ir3_compiler.h"

#if MESA_DEBUG
#define SCHED_DEBUG (ir3_shader_debug & IR3_DBG_SCHEDMSGS)
#else
#define SCHED_DEBUG 0
#endif
#define d(fmt, ...)                                                            \
   do {                                                                        \
      if (SCHED_DEBUG) {                                                       \
         mesa_logi("SCHED: " fmt, ##__VA_ARGS__);                              \
      }                                                                        \
   } while (0)

#define di(instr, fmt, ...)                                                    \
   do {                                                                        \
      if (SCHED_DEBUG) {                                                       \
         struct log_stream *stream = mesa_log_streami();                       \
         mesa_log_stream_printf(stream, "SCHED: " fmt ": ", ##__VA_ARGS__);    \
         ir3_print_instr_stream(stream, instr);                                \
         mesa_log_stream_destroy(stream);                                      \
      }                                                                        \
   } while (0)

/*
 * Instruction Scheduling:
 *
 * A block-level pre-RA scheduler, which works by creating a DAG of
 * instruction dependencies, and heuristically picking a DAG head
 * (instruction with no unscheduled dependencies).
 *
 * Where possible, it tries to pick instructions that avoid nop delay
 * slots, but it will prefer to pick instructions that reduce (or do
 * not increase) the number of live values.
 *
 * If the only possible choices are instructions that increase the
 * number of live values, it will try to pick the one with the earliest
 * consumer (based on pre-sched program order).
 *
 * There are a few special cases that need to be handled, since sched
 * is currently independent of register allocation.  Usages of address
 * registers (a0.x/a1.x) must be serialized.  Ie. if you have two
 * pairs of instructions that write the same special register and then
 * read it, then those pairs cannot be interleaved. To solve this,
 * when we are in such a scheduling "critical section", and we
 * encounter a conflicting write to a special register, we try to
 * schedule any remaining instructions that use that value first.
 *
 * TODO we can detect too-large live_values here.. would be a good place
 * to "spill" cheap things, like move from uniform/immed.  (Constructing
 * list of ssa def consumers before sched pass would make this easier.
 * Also, in general it is general it might be best not to re-use load_immed
 * across blocks.
 *
 * TODO we can use (abs)/(neg) src modifiers in a lot of cases to reduce
 * the # of immediates in play (or at least that would help with
 * dEQP-GLES31.functional.ubo.random.all_per_block_buffers.*).. probably
 * do this in a nir pass that inserts fneg/etc?  The cp pass should fold
 * these into src modifiers..
 */

struct ir3_sched_ctx {
   struct ir3 *ir;
   struct ir3_compiler *compiler;
   struct ir3_block *block; /* the current block */
   struct dag *dag;

   struct list_head unscheduled_list; /* unscheduled instructions */
   struct ir3_instruction *scheduled; /* last scheduled instr */
   struct ir3_instruction *addr0;     /* current a0.x user, if any */
   struct ir3_instruction *addr1;     /* current a1.x user, if any */
   unsigned addr0_uses;               /* number of unscheduled uses of addr0 */
   unsigned addr1_uses;               /* number of unscheduled uses of addr1 */
   unsigned addr0_scheduled_uses;     /* number of scheduled uses of addr0 */
   unsigned addr1_scheduled_uses;     /* number of scheduled uses of addr1 */

   struct ir3_instruction *split; /* most-recently-split a0/a1 producer */

   int remaining_kills;
   int remaining_tex;
   int block_initial_tex;
   int block_initial_instrs;

   bool error;

   unsigned ip;
   unsigned sched_seq;

   int sy_delay;
   int ss_delay;

   /* We order the scheduled (sy)/(ss) producers, and keep track of the
    * index of the last waited on instruction, so we can know which
    * instructions are still outstanding (and therefore would require us to
    * wait for all outstanding instructions before scheduling a use).
    */
   int sy_index, first_outstanding_sy_index;
   int ss_index, first_outstanding_ss_index;
};

struct ir3_sched_node {
   struct dag_node dag; /* must be first for util_dynarray_foreach */
   struct ir3_instruction *instr;

   unsigned delay;
   unsigned max_delay;

   unsigned sy_index;
   unsigned ss_index;

   /* For ready instructions, the earliest possible ip that it could be
    * scheduled.
    */
   unsigned earliest_ip;

   /* For instructions that are a meta:collect src, once we schedule
    * the first src of the collect, the entire vecN is live (at least
    * from the PoV of the first RA pass.. the 2nd scalar pass can fill
    * in some of the gaps, but often not all).  So we want to help out
    * RA, and realize that as soon as we schedule the first collect
    * src, there is no penalty to schedule the remainder (ie. they
    * don't make additional values live).  In fact we'd prefer to
    * schedule the rest ASAP to minimize the live range of the vecN.
    *
    * For instructions that are the src of a collect, we track the
    * corresponding collect, and mark them as partially live as soon
    * as any one of the src's is scheduled.
    */
   struct ir3_instruction *collect;
   bool partially_live;
   bool urgent_collect;
   unsigned last_parent_seq;

   /* Is this instruction a direct or indirect dependency for a kill?
    * If so, we should prioritize it when possible
    */
   bool kill_path;

   /* This node represents a shader output.  A semi-common pattern in
    * shaders is something along the lines of:
    *
    *    fragcolor.w = 1.0
    *
    * Which we'd prefer to schedule as late as possible, since it
    * produces a live value that is never killed/consumed.  So detect
    * outputs up-front, and avoid scheduling them unless the reduce
    * register pressure (or at least are neutral)
    */
   bool output;
};

#define foreach_sched_node(__n, __list)                                        \
   list_for_each_entry (struct ir3_sched_node, __n, __list, dag.link)

static void sched_node_init(struct ir3_sched_ctx *ctx,
                            struct ir3_instruction *instr);
static void sched_node_add_dep(struct ir3_sched_ctx *ctx,
                               struct ir3_instruction *instr,
                               struct ir3_instruction *src, int i);

static bool
is_scheduled(struct ir3_instruction *instr)
{
   return !!(instr->flags & IR3_INSTR_MARK);
}

/* check_src_cond() passing the user and ir3_sched_ctx. */
static bool
sched_check_src_cond(struct ir3_instruction *instr,
                     bool (*cond)(struct ir3_instruction *,
                                  struct ir3_instruction *,
                                  struct ir3_sched_ctx *),
                     struct ir3_sched_ctx *ctx)
{
   foreach_ssa_src (src, instr) {
      /* meta:split/collect aren't real instructions, the thing that
       * we actually care about is *their* srcs
       */
      if ((src->opc == OPC_META_SPLIT) || (src->opc == OPC_META_COLLECT)) {
         if (sched_check_src_cond(src, cond, ctx))
            return true;
      } else {
         if (cond(src, instr, ctx))
            return true;
      }
   }

   return false;
}

/* Is this a sy producer that hasn't been waited on yet? */

static bool
is_outstanding_sy(struct ir3_instruction *instr, struct ir3_instruction *use,
                  struct ir3_sched_ctx *ctx)
{
   if (!is_sy_producer(instr))
      return false;

   /* The sched node is only valid within the same block, we cannot
    * really say anything about src's from other blocks
    */
   if (instr->block != ctx->block)
      return true;

   struct ir3_sched_node *n = instr->data;
   return n->sy_index >= ctx->first_outstanding_sy_index;
}

static bool
is_outstanding_ss(struct ir3_instruction *instr, struct ir3_instruction *use,
                  struct ir3_sched_ctx *ctx)
{
   if (!needs_ss(ctx->compiler, instr, use))
      return false;

   /* The sched node is only valid within the same block, we cannot
    * really say anything about src's from other blocks
    */
   if (instr->block != ctx->block)
      return true;

   struct ir3_sched_node *n = instr->data;
   return n->ss_index >= ctx->first_outstanding_ss_index;
}

static unsigned
cycle_count(struct ir3_instruction *instr)
{
   if (instr->opc == OPC_META_COLLECT) {
      /* Assume that only immed/const sources produce moves */
      unsigned n = 0;
      foreach_src (src, instr) {
         if (src->flags & (IR3_REG_IMMED | IR3_REG_CONST))
            n++;
      }
      return n;
   } else if (is_meta(instr)) {
      return 0;
   } else {
      return 1;
   }
}

static struct ir3_instruction *
split_instr(struct ir3_sched_ctx *ctx, struct ir3_instruction *orig_instr)
{
   struct ir3_instruction *new_instr = ir3_instr_clone(orig_instr);
   di(new_instr, "split instruction");
   sched_node_init(ctx, new_instr);
   return new_instr;
}

/* "spill" the address registers by remapping any unscheduled
 * instructions which depend on the current address register
 * to a clone of the instruction which wrote the address reg.
 */
static struct ir3_instruction *
split_addr(struct ir3_sched_ctx *ctx, struct ir3_instruction **addr,
           struct ir3_instruction **users, unsigned users_count)
{
   struct ir3_instruction *new_addr = NULL;
   unsigned i;

   assert(*addr);

   for (i = 0; i < users_count; i++) {
      struct ir3_instruction *indirect = users[i];

      if (!indirect)
         continue;

      /* skip instructions already scheduled: */
      if (is_scheduled(indirect))
         continue;

      /* remap remaining instructions using current addr
       * to new addr:
       */
      if (indirect->address->def == (*addr)->dsts[0]) {
         if (!new_addr) {
            if (ctx->ir)
               ctx->ir->cliff_split_happened = true;
            new_addr = split_instr(ctx, *addr);
            /* original addr is scheduled, but new one isn't: */
            new_addr->flags &= ~IR3_INSTR_MARK;
            new_addr->uses = _mesa_pointer_set_create(ctx);
         }
         indirect->address->def = new_addr->dsts[0];
         _mesa_set_add(new_addr->uses, indirect);
         /* don't need to remove old dag edge since old addr is
          * already scheduled:
          */
         sched_node_add_dep(ctx, indirect, new_addr, 0);
         di(indirect, "new address");
      }
   }

   /* all remaining indirects remapped to new addr: */
   *addr = NULL;

   if (!new_addr)
      return NULL;
   list_delinit(&new_addr->node);
   list_addtail(&new_addr->node, &ctx->unscheduled_list);

   /* If we produced a new instruction, do not schedule it next to
    * guarantee progress.
    */
   ctx->split = new_addr;

   return new_addr;
}

static void
schedule(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)
{
   assert(ctx->block == instr->block);

   /* remove from depth list:
    */
   list_delinit(&instr->node);

   if (writes_addr0(instr)) {
      if (ctx->addr0) {
         split_addr(ctx, &ctx->addr0, ctx->ir->a0_users,
                    ctx->ir->a0_users_count);
      }

      if (instr->opc != OPC_MOV) {
         /* If a0 is written but not actually used (i.e., bar in REUSEGPRMODE or
          * alias-using texture instructions), we shouldn't keep track of the
          * writer as this would deadlock us because no reader is ever
          * scheduled. We can't rely on the uses because texture instructions
          * have uses but their definition of a0.x does not, so we detect this
          * by assuming that the only real writes of a0.x come from mova.
          */
         ctx->addr0 = NULL;
         ctx->addr0_uses = 0;
      } else {
         ctx->addr0 = instr;
         ctx->addr0_uses = instr->uses->entries;
      }

      ctx->addr0_scheduled_uses = 0;
   }

   if (writes_addr1(instr)) {
      if (ctx->addr1) {
         split_addr(ctx, &ctx->addr1, ctx->ir->a1_users,
                    ctx->ir->a1_users_count);
      }

      if (instr->opc != OPC_MOV) {
         /* See note above for a0. */
         ctx->addr1 = NULL;
         ctx->addr1_uses = 0;
      } else {
         ctx->addr1 = instr;
         ctx->addr1_uses = instr->uses->entries;
      }

      ctx->addr1_scheduled_uses = 0;
   }

   if (reads_addr0(instr)) {
      assert(instr->address->def->instr == ctx->addr0);
      assert(ctx->addr0_uses > 0);

      if (--ctx->addr0_uses == 0) {
         ctx->addr0 = NULL;
         ctx->addr0_scheduled_uses = 0;
      } else {
         ctx->addr0_scheduled_uses++;
      }
   }

   if (reads_addr1(instr)) {
      assert(instr->address->def->instr == ctx->addr1);
      assert(ctx->addr1_uses > 0);

      if (--ctx->addr1_uses == 0) {
         ctx->addr1 = NULL;
         ctx->addr1_scheduled_uses = 0;
      } else {
         ctx->addr1_scheduled_uses++;
      }
   }

   instr->flags |= IR3_INSTR_MARK;

   di(instr, "schedule");

   list_addtail(&instr->node, &instr->block->instr_list);
   ctx->scheduled = instr;

   if (is_kill_or_demote(instr)) {
      assert(ctx->remaining_kills > 0);
      ctx->remaining_kills--;
   }

   struct ir3_sched_node *n = instr->data;

   /* If this instruction is a meta:collect src, mark the remaining
    * collect srcs as partially live.
    */
   ctx->sched_seq++;
   if (n->collect) {
      foreach_ssa_src (src, n->collect) {
         if (src->block != instr->block)
            continue;
         struct ir3_sched_node *sn = src->data;
         sn->partially_live = true;
      }
      if (ctx->ir && ctx->ir->cliff_pressure_mode >= 5) {
         struct ir3_instruction *q[128];
         unsigned qh = 0, qt = 0;
         foreach_ssa_src (src, n->collect) {
            if (src->block != instr->block || is_scheduled(src))
               continue;
            struct ir3_sched_node *sn = src->data;
            if (sn && !sn->urgent_collect && qt < 128) {
               sn->urgent_collect = true;
               q[qt++] = src;
            }
         }
         while (qh < qt) {
            struct ir3_instruction *cur = q[qh++];
            foreach_ssa_src (psrc, cur) {
               if (psrc->block != instr->block || is_scheduled(psrc))
                  continue;
               struct ir3_sched_node *psn = psrc->data;
               if (psn && !psn->urgent_collect && qt < 128) {
                  psn->urgent_collect = true;
                  q[qt++] = psrc;
               }
            }
         }
      }
   }

   bool counts_for_delay = is_alu(instr) || is_flow(instr);

   /* TODO: switch to "cycles". For now try to match ir3_delay. */
   unsigned delay_cycles = counts_for_delay ? 1 + instr->repeat : 0;

   /* We insert any nop's needed to get to earliest_ip, then advance
    * delay_cycles by scheduling the instruction.
    */
   ctx->ip = MAX2(ctx->ip, n->earliest_ip) + delay_cycles;

   util_dynarray_foreach (&n->dag.edges, struct dag_edge, edge) {
      unsigned delay = (unsigned)(uintptr_t)edge->data;
      struct ir3_sched_node *child =
         container_of(edge->child, struct ir3_sched_node, dag);
      child->earliest_ip = MAX2(child->earliest_ip, ctx->ip + delay);
      child->last_parent_seq = ctx->sched_seq;
   }

   dag_prune_head(ctx->dag, &n->dag);

   unsigned cycles = cycle_count(instr);

   if (is_ss_producer(instr)) {
      ctx->ss_delay = soft_ss_delay(instr);
      n->ss_index = ctx->ss_index++;
   } else if (!is_meta(instr) &&
              sched_check_src_cond(instr, is_outstanding_ss, ctx)) {
      ctx->ss_delay = 0;
      ctx->first_outstanding_ss_index = ctx->ss_index;
   } else if (ctx->ss_delay > 0) {
      ctx->ss_delay -= MIN2(cycles, ctx->ss_delay);
   }

   if (is_sy_producer(instr)) {
      /* NOTE that this isn't an attempt to hide texture fetch latency,
       * but an attempt to hide the cost of switching to another warp.
       * If we can, we'd like to try to schedule another texture fetch
       * before scheduling something that would sync.
       */
      ctx->sy_delay = soft_sy_delay(instr, ctx->block->shader);
      assert(ctx->remaining_tex > 0);
      ctx->remaining_tex--;
      n->sy_index = ctx->sy_index++;
   } else if (!is_meta(instr) &&
              sched_check_src_cond(instr, is_outstanding_sy, ctx)) {
      ctx->sy_delay = 0;
      ctx->first_outstanding_sy_index = ctx->sy_index;
   } else if (ctx->sy_delay > 0) {
      ctx->sy_delay -= MIN2(cycles, ctx->sy_delay);
   }

}

struct ir3_sched_notes {
   /* there is at least one kill which could be scheduled, except
    * for unscheduled bary.f's:
    */
   bool blocked_kill;
   /* there is at least one instruction that could be scheduled,
    * except for conflicting address register usage:
    */
   bool addr0_conflict, addr1_conflict;
};

static bool
should_skip(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)
{
   if (ctx->remaining_kills && (is_tex(instr) || is_mem(instr))) {
      /* avoid texture/memory access if we have unscheduled kills
       * that could make the expensive operation unnecessary.  By
       * definition, if there are remaining kills, and this instr
       * is not a dependency of a kill, there are other instructions
       * that we can choose from.
       */
      struct ir3_sched_node *n = instr->data;
      if (!n->kill_path)
         return true;
   }

   return false;
}

/* could an instruction be scheduled if specified ssa src was scheduled? */
static bool
could_sched(struct ir3_sched_ctx *ctx,
            struct ir3_instruction *instr, struct ir3_instruction *src)
{
   foreach_ssa_src (other_src, instr) {
      /* if dependency not scheduled, we aren't ready yet: */
      if ((src != other_src) && !is_scheduled(other_src)) {
         return false;
      }
   }

   /* Instructions not in the current block can never be scheduled.
    */
   if (instr->block != src->block)
      return false;

   return !should_skip(ctx, instr);
}

/* Check if instruction is ok to schedule.  Make sure it is not blocked
 * by use of addr register, etc.
 */
static bool
check_instr(struct ir3_sched_ctx *ctx, struct ir3_sched_notes *notes,
            struct ir3_instruction *instr)
{
   assert(!is_scheduled(instr));

   if (instr == ctx->split) {
      /* Don't schedule instructions created by splitting a a0.x/a1.x
       * write until another "normal" instruction has been scheduled.
       */
      return false;
   }

   if (should_skip(ctx, instr))
       return false;

   /* For instructions that write address register we need to
    * make sure there is at least one instruction that uses the
    * addr value which is otherwise ready.
    */
   if (writes_addr0(instr) && instr->uses) {
      struct ir3 *ir = ctx->ir;
      bool ready = false;
      bool has_users = false;
      for (unsigned i = 0; (i < ir->a0_users_count) && !ready; i++) {
         struct ir3_instruction *indirect = ir->a0_users[i];
         if (!indirect)
            continue;
         if (indirect->address->def != instr->dsts[0])
            continue;
         has_users = true;
         ready = could_sched(ctx, indirect, instr);
         if (ready)
            break;
      }

      /* nothing could be scheduled, so keep looking: */
      if (has_users && !ready)
         return false;
   }

   if (writes_addr1(instr) && instr->uses) {
      struct ir3 *ir = ctx->ir;
      bool ready = false;
      bool has_users = false;
      for (unsigned i = 0; (i < ir->a1_users_count) && !ready; i++) {
         struct ir3_instruction *indirect = ir->a1_users[i];
         if (!indirect)
            continue;
         if (indirect->address->def != instr->dsts[0])
            continue;
         has_users = true;
         ready = could_sched(ctx, indirect, instr);
         if (ready)
            break;
      }

      /* nothing could be scheduled, so keep looking: */
      if (has_users && !ready)
         return false;
   }

   /* if this is a write to address register, and that register is currently in
    * use, we need to defer until it is free. Don't defer it indefinitely,
    * though, as scheduling a new a0.x write might free up more instructions
    * that can lower register pressure.
    */
   if (writes_addr0(instr) && ctx->addr0 &&
       (ctx->addr0_scheduled_uses < 4 ||
        (ctx->ir && (ctx->ir->cliff_pressure_mode >= 1 || ctx->ir->sam_hoist_mode >= 1)))) {
      assert(ctx->addr0 != instr);
      notes->addr0_conflict = true;
      return false;
   }

   /* Same as above but allow a1.x writes to be scheduled even earlier.
    * Preambles often contain many sequential sequences like this:
    * mova1 ...
    * isam.v ..., a1.x
    * ; process SSBO values
    * mova1 ...
    * stc c[a1.x] ; store processed SSBO values
    *
    * If the a1.x value is the same for all isam.v but different for stc, we
    * might end up with a huge register pressure because all the SSBO values
    * pile up. Experimentally, it was found that just allowing a1.x writes to be
    * scheduled again immediately gives the best results.
    */
   if (writes_addr1(instr) && ctx->addr1 &&
       (ctx->addr1_scheduled_uses < 1 ||
        (ctx->ir && (ctx->ir->cliff_pressure_mode >= 1 || ctx->ir->sam_hoist_mode >= 1)))) {
      assert(ctx->addr1 != instr);
      notes->addr1_conflict = true;
      return false;
   }

   /* if the instruction is a kill, we need to ensure *every*
    * bary.f is scheduled.  The hw seems unhappy if the thread
    * gets killed before the end-input (ei) flag is hit.
    *
    * TODO: this isn't true anymore on newer gens (probably a5xx+) so we should
    * evaluate if scheduling kills earlier would be better for performance.
    *
    * We could do this by adding each bary.f instruction as
    * virtual ssa src for the kill instruction.  But we have
    * fixed length instr->srcs[].
    *
    * TODO we could handle this by false-deps now, probably.
    */
   static int s_bary_sched = -1;
   if (s_bary_sched < 0) {
      const char *bv = getenv("TU_BARY_SCHED");
      s_bary_sched = bv ? atoi(bv) : 0;
   }
   if (is_kill_or_demote(instr) && !(s_bary_sched & 4)) {
      struct ir3 *ir = ctx->ir;

      for (unsigned i = 0; i < ir->baryfs_count; i++) {
         struct ir3_instruction *baryf = ir->baryfs[i];
         if (baryf->block != instr->block) {
            /* It's impossible to schedule the kill relative to instructions in
             * a different block so ignore those. This could, in theory, lead to
             * issues on gens where the hw really wants kills before (ei).
             * However, this shouldn't happen because we don't support
             * interpolateAt* there which is the only source of bary.f
             * instructions that cannot be moved to the first block (see
             * 1201aa9332a ("ir3: do not move varying inputs that depend on
             * unmovable instrs")). Just assert that we are new enough.
             */
            assert(is_scheduled(baryf) || ctx->compiler->gen >= 5);
            continue;
         }
         if (baryf->flags & IR3_INSTR_UNUSED)
            continue;
         if (!is_scheduled(baryf)) {
            notes->blocked_kill = true;
            return false;
         }
      }
   }

   return true;
}

/* Find the instr->ip of the closest use of an instruction, in
 * pre-sched order.  This isn't going to be the same as post-sched
 * order, but it is a reasonable approximation to limit scheduling
 * instructions *too* early.  This is mostly to prevent bad behavior
 * in cases where we have a large number of possible instructions
 * to choose, to avoid creating too much parallelism (ie. blowing
 * up register pressure)
 *
 * See
 * dEQP-GLES31.functional.atomic_counter.layout.reverse_offset.inc_dec.8_counters_5_calls_1_thread
 */
static int
nearest_use(struct ir3_instruction *instr)
{
   unsigned nearest = ~0;
   foreach_ssa_use (use, instr)
      if (!is_scheduled(use))
         nearest = MIN2(nearest, use->ip);

   /* slight hack.. this heuristic tends to push bary.f's to later
    * in the shader, closer to their uses.  But we actually would
    * prefer to get these scheduled earlier, to unlock varying
    * storage for more VS jobs:
    */
   static int s_bary_near = -1;
   if (s_bary_near < 0) {
      const char *bv = getenv("TU_BARY_SCHED");
      s_bary_near = bv ? atoi(bv) : 0;
   }
   if (is_input(instr) && !(s_bary_near & 1))
      nearest /= 2;

   return nearest;
}

static bool
is_only_nonscheduled_use(struct ir3_instruction *instr,
                         struct ir3_instruction *use)
{
   foreach_ssa_use (other_use, instr) {
      if (other_use != use && !is_scheduled(other_use))
         return false;
   }

   return true;
}

static unsigned
new_regs(struct ir3_instruction *instr)
{
   unsigned regs = 0;

   foreach_dst (dst, instr) {
      if (!is_dest_gpr(dst))
         continue;
      regs += reg_elems(dst);
   }

   return regs;
}

/* find net change to live values if instruction were scheduled: */
static int
live_effect(struct ir3_instruction *instr)
{
   struct ir3_sched_node *n = instr->data;
   int new_live =
      (n->partially_live || !instr->uses || instr->uses->entries == 0)
         ? 0
         : new_regs(instr);
   int freed_live = 0;

   /* if we schedule something that causes a vecN to be live,
    * then count all it's other components too:
    */
   if (n->collect)
      new_live *= n->collect->srcs_count;

   foreach_ssa_src_n (src, n, instr) {
      if (__is_false_dep(instr, n))
         continue;

      if (instr->block != src->block)
         continue;

      if (is_only_nonscheduled_use(src, instr))
         freed_live += new_regs(src);
   }

   return new_live - freed_live;
}

/* Determine if this is an instruction that we'd prefer not to schedule
 * yet, in order to avoid an (ss)/(sy) sync.  This is limited by the
 * ss_delay/sy_delay counters, ie. the more cycles it has been since
 * the last SFU/tex, the less costly a sync would be, and the number of
 * outstanding SFU/tex instructions to prevent a blowup in register pressure.
 */
static bool
pons_has_in_block_src(struct ir3_instruction *instr)
{
   foreach_ssa_src_n (src, i, instr) {
      if (__is_false_dep(instr, i))
         continue;
      if (src->block == instr->block)
         return true;
   }
   return false;
}

static int
pons_tight_cs_sched_mode(struct ir3_sched_ctx *ctx)
{
   if (!ctx->ir)
      return 0;
   if (ctx->ir->cliff_pressure_mode >= 4)
      return 2;
   if (ctx->ir->cliff_pressure_mode == 3)
      return 3;
   if (ctx->ir->cliff_pressure_mode >= 2)
      return 2;
   if (ctx->ir->cliff_pressure_mode == 1)
      return 3;
   if (!ctx->ir->tight_cs_budget)
      return 0;
   static int s_tight = -1;
   if (s_tight < 0) {
      const char *v = getenv("TU_TIGHT_CS_SCHED");
      s_tight = (v && v[0] >= 49 && v[0] <= 51) ? (v[0] - 48) : 0;
   }
   return s_tight;
}

static bool
should_defer(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)
{
   static int s_cs_ss_cap_early = -1;
   if (s_cs_ss_cap_early < 0) {
      const char *cv = getenv("TU_CS_SS_CAP");
      s_cs_ss_cap_early = (cv && cv[0] >= '1' && cv[0] <= '8') ? (cv[0] - '0') : 8;
   }
   unsigned ss_cap_early = (ctx->ir->type == MESA_SHADER_COMPUTE) ? (unsigned)s_cs_ss_cap_early : 8u;
   if ((!ctx->ir || ctx->ir->cliff_pressure_mode < 3) &&
       ctx->ss_delay && (ctx->ss_index - ctx->first_outstanding_ss_index < ss_cap_early)) {
      if (sched_check_src_cond(instr, is_outstanding_ss, ctx))
         return true;
   }

   /* We mostly just want to try to schedule another texture fetch
    * before scheduling something that would (sy) sync, so we can
    * limit this rule to cases where there are remaining texture
    * fetches
    */
   int tight_m = pons_tight_cs_sched_mode(ctx);
   if (!ctx->ir->cliff_pressure_mode && tight_m < 3 && ctx->sy_delay && ctx->remaining_tex) {
      if (sched_check_src_cond(instr, is_outstanding_sy, ctx))
         return true;
   }

   /* Avoid scheduling too many outstanding texture or sfu instructions at
    * once by deferring further tex/SFU instructions. This both prevents
    * stalls when the queue of texture/sfu instructions becomes too large,
    * and prevents unacceptably large increases in register pressure from too
    * many outstanding texture instructions.
    */
   static int s_tex_cap = -1;
   if (s_tex_cap < 0) {
      const char *v = getenv("TU_SCHED_TEX_CAP");
      s_tex_cap = (v && v[0] >= '1' && v[0] <= '9') ? atoi(v) : 8;
      if (s_tex_cap < 1 || s_tex_cap > 16) s_tex_cap = 8;
   }
   unsigned eff_tex_cap = (unsigned)s_tex_cap;
   if (tight_m >= 1)
      eff_tex_cap = (tight_m == 2) ? 1u : 2u;
   if (ctx->sy_index - ctx->first_outstanding_sy_index >= eff_tex_cap && is_sy_producer(instr))
      return true;

   static int s_cs_ss_cap = -1;
   if (s_cs_ss_cap < 0) {
      const char *cv = getenv("TU_CS_SS_CAP");
      s_cs_ss_cap = (cv && cv[0] >= '1' && cv[0] <= '8') ? (cv[0] - '0') : 8;
   }
   unsigned ss_cap = (ctx->ir->type == MESA_SHADER_COMPUTE) ? (unsigned)s_cs_ss_cap : 8u;
   if (tight_m >= 1)
      ss_cap = (tight_m == 2) ? 1u : 2u;
   if (ctx->ss_index - ctx->first_outstanding_ss_index >= ss_cap && is_ss_producer(instr))
      return true;

   if (writes_addr0(instr) && ctx->addr0)
      return true;
   if (writes_addr1(instr) && ctx->addr1)
      return true;

   return false;
}

static struct ir3_sched_node *choose_instr_inc(struct ir3_sched_ctx *ctx,
                                               struct ir3_sched_notes *notes,
                                               bool defer, bool avoid_output);

enum choose_instr_dec_rank {
   DEC_NEUTRAL,
   DEC_NEUTRAL_READY,
   DEC_FREED,
   DEC_FREED_READY,
};

static const char *
dec_rank_name(enum choose_instr_dec_rank rank)
{
   switch (rank) {
   case DEC_NEUTRAL:
      return "neutral";
   case DEC_NEUTRAL_READY:
      return "neutral+ready";
   case DEC_FREED:
      return "freed";
   case DEC_FREED_READY:
      return "freed+ready";
   default:
      return NULL;
   }
}

static unsigned
node_delay(struct ir3_sched_ctx *ctx, struct ir3_sched_node *n)
{
   return MAX2(n->earliest_ip, ctx->ip) - ctx->ip;
}

/**
 * Chooses an instruction to schedule using the Goodman/Hsu (1988) CSR (Code
 * Scheduling for Register pressure) heuristic.
 *
 * Only handles the case of choosing instructions that reduce register pressure
 * or are even.
 */
static struct ir3_sched_node *
choose_instr_dec(struct ir3_sched_ctx *ctx, struct ir3_sched_notes *notes,
                 bool defer)
{
   const char *mode = defer ? "-d" : "";
   struct ir3_sched_node *chosen = NULL;
   enum choose_instr_dec_rank chosen_rank = DEC_NEUTRAL;

   foreach_sched_node (n, &ctx->dag->heads) {
      if (defer && should_defer(ctx, n->instr))
         continue;

      unsigned d = node_delay(ctx, n);

      int live = live_effect(n->instr);
      if (live > 0)
         continue;

      if (!check_instr(ctx, notes, n->instr))
         continue;

      static int s_ready_prio = -1;
      if (s_ready_prio < 0) {
         const char *v = getenv("TU_SCHED_READY_PRIO");
         s_ready_prio = (v && v[0] >= '1' && v[0] <= '2') ? (v[0] - '0') : 0;
      }
      enum choose_instr_dec_rank rank;
      if (s_ready_prio >= 1 && pons_tight_cs_sched_mode(ctx) == 0) {
         /* On Adreno 830 (alu_to_alu=3), prioritizing ready (d==0) neutral instrs
          * ahead of stalled (d>0) freeing instrs never raises register pressure
          * while filling 3-cycle delay slots instead of emitting (nop3). */
         if (d == 0)
            rank = (live < 0) ? DEC_FREED_READY : DEC_FREED;
         else
            rank = (live < 0) ? DEC_NEUTRAL_READY : DEC_NEUTRAL;
      } else if (live < 0) {
         if (d == 0)
            rank = DEC_FREED_READY;
         else
            rank = DEC_FREED;
      } else {
         if (d == 0)
            rank = DEC_NEUTRAL_READY;
         else
            rank = DEC_NEUTRAL;
      }

      if (ctx->ir && ctx->ir->cliff_pressure_mode >= 3) {
         if (!chosen) {
            chosen = n;
            chosen_rank = rank;
         } else {
            int cl = live_effect(chosen->instr);
            bool n_col = (n->instr->opc == OPC_META_COLLECT);
            bool c_col = (chosen->instr->opc == OPC_META_COLLECT);
            bool better = false;
            if (live < cl)
               better = true;
            else if (live == cl) {
               if (n_col != c_col)
                  better = n_col;
               else if (ctx->ir->cliff_pressure_mode >= 5) {
                  if (n->urgent_collect != chosen->urgent_collect)
                     better = n->urgent_collect;
                  else if (n->last_parent_seq != chosen->last_parent_seq)
                     better = (n->last_parent_seq > chosen->last_parent_seq);
                  else if (n->instr->serialno < chosen->instr->serialno)
                     better = true;
               } else if (n->instr->serialno < chosen->instr->serialno)
                  better = true;
            }
            if (better) {
               chosen = n;
               chosen_rank = rank;
            }
         }
      } else if (!chosen || rank > chosen_rank ||
          (rank == chosen_rank && chosen->max_delay < n->max_delay)) {
         chosen = n;
         chosen_rank = rank;
      }
   }

   if (chosen) {
      di(chosen->instr, "dec%s: chose (%s)", mode, dec_rank_name(chosen_rank));
      return chosen;
   }

   return choose_instr_inc(ctx, notes, defer, true);
}

enum choose_instr_inc_rank {
   INC_DISTANCE,
   INC_DISTANCE_READY,
};

static const char *
inc_rank_name(enum choose_instr_inc_rank rank)
{
   switch (rank) {
   case INC_DISTANCE:
      return "distance";
   case INC_DISTANCE_READY:
      return "distance+ready";
   default:
      return NULL;
   }
}

/**
 * When we can't choose an instruction that reduces register pressure or
 * is neutral, we end up here to try and pick the least bad option.
 */
static struct ir3_sched_node *
choose_instr_inc(struct ir3_sched_ctx *ctx, struct ir3_sched_notes *notes,
                 bool defer, bool avoid_output)
{
   const char *mode = defer ? "-d" : "";
   struct ir3_sched_node *chosen = NULL;
   enum choose_instr_inc_rank chosen_rank = INC_DISTANCE;

   /*
    * From hear on out, we are picking something that increases
    * register pressure.  So try to pick something which will
    * be consumed soon:
    */
   unsigned chosen_distance = 0;

   /* Pick the max delay of the remaining ready set. */
   foreach_sched_node (n, &ctx->dag->heads) {
      if (avoid_output && n->output)
         continue;

      if (defer && should_defer(ctx, n->instr))
         continue;

      if (!check_instr(ctx, notes, n->instr))
         continue;

      unsigned d = node_delay(ctx, n);

      enum choose_instr_inc_rank rank;
      if (d == 0)
         rank = INC_DISTANCE_READY;
      else
         rank = INC_DISTANCE;

      unsigned distance = nearest_use(n->instr);

      if (ctx->ir && ctx->ir->cliff_pressure_mode >= 5) {
         int nt = (n->instr->opc == OPC_META_COLLECT) ? 0
                : is_sy_producer(n->instr) ? 4
                : (n->urgent_collect ? 1 : (n->last_parent_seq > 0 ? 2 : 3));
         if (!chosen) {
            chosen = n;
            chosen_distance = distance;
            chosen_rank = rank;
         } else {
            int ct = (chosen->instr->opc == OPC_META_COLLECT) ? 0
                   : is_sy_producer(chosen->instr) ? 4
                   : (chosen->urgent_collect ? 1 : (chosen->last_parent_seq > 0 ? 2 : 3));
            bool better = false;
            if (nt < ct) {
               better = true;
            } else if (nt == ct) {
               if (n->last_parent_seq != chosen->last_parent_seq)
                  better = (n->last_parent_seq > chosen->last_parent_seq);
               else {
                  int nl = live_effect(n->instr);
                  int cl = live_effect(chosen->instr);
                  if (nl != cl)
                     better = (nl < cl);
                  else if (distance != chosen_distance)
                     better = (distance < chosen_distance);
                  else if (n->instr->serialno < chosen->instr->serialno)
                     better = true;
               }
            }
            if (better) {
               chosen = n;
               chosen_distance = distance;
               chosen_rank = rank;
            }
         }
      } else if (ctx->ir && ctx->ir->cliff_pressure_mode >= 3) {
         int nt = (n->instr->opc == OPC_META_COLLECT || is_sy_producer(n->instr))
                     ? 0
                     : (pons_has_in_block_src(n->instr) ? 1 : 2);
         if (!chosen) {
            chosen = n;
            chosen_distance = distance;
            chosen_rank = rank;
         } else {
            int ct = (chosen->instr->opc == OPC_META_COLLECT || is_sy_producer(chosen->instr))
                        ? 0
                        : (pons_has_in_block_src(chosen->instr) ? 1 : 2);
            if (nt < ct || (nt == ct && n->instr->serialno < chosen->instr->serialno)) {
               chosen = n;
               chosen_distance = distance;
               chosen_rank = rank;
            }
         }
      } else if (ctx->ir && ctx->ir->cliff_pressure_mode) {
         int cur_live = live_effect(n->instr);
         if (ctx->ir->cliff_pressure_mode >= 2 && is_sy_producer(n->instr))
            cur_live += 16;
         int chosen_live = chosen ? (live_effect(chosen->instr) +
            ((ctx->ir->cliff_pressure_mode >= 2 && is_sy_producer(chosen->instr)) ? 16 : 0)) : INT_MAX;
         if (!chosen || cur_live < chosen_live ||
             (cur_live == chosen_live && (rank > chosen_rank ||
              (rank == chosen_rank && distance < chosen_distance)))) {
            chosen = n;
            chosen_distance = distance;
            chosen_rank = rank;
         }
      } else if (!chosen || rank > chosen_rank ||
          (rank == chosen_rank && distance < chosen_distance)) {
         chosen = n;
         chosen_distance = distance;
         chosen_rank = rank;
      }
   }

   if (chosen) {
      di(chosen->instr, "inc%s: chose (%s)", mode, inc_rank_name(chosen_rank));
      return chosen;
   }

   return NULL;
}

/* Handles instruction selections for instructions we want to prioritize
 * even if csp/csr would not pick them.
 */
static struct ir3_sched_node *
choose_instr_prio(struct ir3_sched_ctx *ctx, struct ir3_sched_notes *notes)
{
   struct ir3_sched_node *chosen = NULL;

   foreach_sched_node (n, &ctx->dag->heads) {
      /*
       * - phi nodes and inputs must be scheduled first
       * - split should be scheduled first, so that the vector value is
       *   killed as soon as possible. RA cannot split up the vector and
       *   reuse components that have been killed until it's been killed.
       * - collect, on the other hand, should be treated as a "normal"
       *   instruction, and may add to register pressure if its sources are
       *   part of another vector or immediates.
       */
      if (!is_meta(n->instr) || n->instr->opc == OPC_META_COLLECT)
         continue;

      if (!chosen || (chosen->max_delay < n->max_delay))
         chosen = n;
   }

   if (chosen) {
      di(chosen->instr, "prio: chose (meta)");
      return chosen;
   }

   return NULL;
}

static void
dump_state(struct ir3_sched_ctx *ctx)
{
   if (!SCHED_DEBUG)
      return;

   struct ir3_sched_notes notes;

   foreach_sched_node (n, &ctx->dag->heads) {
      di(n->instr, "maxdel=%3d le=%d del=%u should_defer=%u check_instr=%u",
         n->max_delay, live_effect(n->instr), node_delay(ctx, n),
         should_defer(ctx, n->instr), check_instr(ctx, &notes, n->instr));

      util_dynarray_foreach (&n->dag.edges, struct dag_edge, edge) {
         struct ir3_sched_node *child = (struct ir3_sched_node *)edge->child;

         di(child->instr, " -> (%d parents) ", child->dag.parent_count);
      }
   }
}

/* find instruction to schedule: */
static struct ir3_instruction *
choose_instr(struct ir3_sched_ctx *ctx, struct ir3_sched_notes *notes)
{
   struct ir3_sched_node *chosen;

   dump_state(ctx);

   chosen = choose_instr_prio(ctx, notes);
   if (chosen)
      return chosen->instr;

   static int s_a1_drain = -1;
   if (s_a1_drain < 0) {
      const char *v = getenv("TU_A1_DRAIN");
      s_a1_drain = (v && v[0] >= '1' && v[0] <= '2') ? (v[0] - '0') : 0;
   }
   bool a1_drain_ok = (s_a1_drain == 1 && ctx->addr1) ||
                      (s_a1_drain == 2 && ctx->addr1 && ctx->block_initial_instrs >= 100);
   if (ctx->ir && ((ctx->ir->cliff_pressure_mode >= 1 && (ctx->addr0 || ctx->addr1)) || a1_drain_ok)) {
      struct ir3_sched_node *best_addr = NULL;
      foreach_sched_node (n, &ctx->dag->heads) {
         struct ir3_instruction *ins = n->instr;
         if (!ins->address)
            continue;
         bool uses_a0 = ctx->addr0 && ins->address->def == ctx->addr0->dsts[0];
         bool uses_a1 = ctx->addr1 && ins->address->def == ctx->addr1->dsts[0];
         if (!uses_a0 && !uses_a1)
            continue;
         if (!check_instr(ctx, notes, ins))
            continue;
         if (!best_addr || ins->serialno < best_addr->instr->serialno)
            best_addr = n;
      }
      if (best_addr)
         return best_addr->instr;
   }

   if (ctx->ir->sam_hoist_mode == 2 && ctx->remaining_tex > 0 &&
       (ctx->sy_index - ctx->first_outstanding_sy_index) < 8) {
      struct ir3_sched_node *best_sy = NULL;
      unsigned best_d = UINT_MAX;
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!is_sy_producer(n->instr) || should_defer(ctx, n->instr) ||
             !check_instr(ctx, notes, n->instr))
            continue;
         unsigned d = node_delay(ctx, n);
         if (!best_sy || d < best_d) { best_sy = n; best_d = d; }
      }
      if (best_sy)
         return best_sy->instr;
   }

   {
      static int s_fs_sam_hoist = -1;
      if (s_fs_sam_hoist < 0) {
         const char *hv = getenv("TU_FS_SAM_HOIST");
         s_fs_sam_hoist = (hv && hv[0] >= '1' && hv[0] <= '3') ? (hv[0] - '0') : 0;
      }
      if (s_fs_sam_hoist >= 1 &&
          ctx->ir->type == MESA_SHADER_FRAGMENT &&
          !ctx->ir->cliff_pressure_mode &&
          !ctx->block->in_early_preamble &&
          ctx->remaining_tex > 0 &&
          ctx->block_initial_tex <= 36 &&
          ctx->block_initial_instrs <= 1600) {
         int sy_cap = (s_fs_sam_hoist == 1) ? 4 : ((s_fs_sam_hoist == 2) ? 6 : 8);
         if ((ctx->sy_index - ctx->first_outstanding_sy_index) < sy_cap) {
            struct ir3_sched_node *best_sy = NULL;
            foreach_sched_node (n, &ctx->dag->heads) {
               if (!is_sy_producer(n->instr) ||
                   writes_addr0(n->instr) || writes_addr1(n->instr) ||
                   should_defer(ctx, n->instr) ||
                   !check_instr(ctx, notes, n->instr))
                  continue;
               if (node_delay(ctx, n) == 0) {
                  best_sy = n;
                  break;
               }
            }
            if (best_sy)
               return best_sy->instr;
         }
      }
   }

   chosen = choose_instr_dec(ctx, notes, true);
   if (chosen)
      return chosen->instr;

   if (ctx->ir->sam_hoist_mode == 1 && ctx->remaining_tex > 0 &&
       (ctx->sy_index - ctx->first_outstanding_sy_index) < 8) {
      struct ir3_sched_node *best_sy = NULL;
      unsigned best_d = UINT_MAX;
      foreach_sched_node (n, &ctx->dag->heads) {
         if (!is_sy_producer(n->instr) || should_defer(ctx, n->instr) ||
             !check_instr(ctx, notes, n->instr))
            continue;
         unsigned d = node_delay(ctx, n);
         if (!best_sy || d < best_d) { best_sy = n; best_d = d; }
      }
      if (best_sy)
         return best_sy->instr;
   }

   {
      static int s_sam_cluster = -1;
      if (s_sam_cluster < 0) {
         const char *v = getenv("TU_SAM_CLUSTER");
         s_sam_cluster = (v && v[0] >= '1' && v[0] <= '4') ? (v[0] - '0') : 0;
      }
      bool stage_ok = (s_sam_cluster == 1 || s_sam_cluster == 2) ||
         ((s_sam_cluster == 3 || s_sam_cluster == 4) && ctx->ir->type == MESA_SHADER_FRAGMENT);
      if (s_sam_cluster >= 1 && stage_ok && !ctx->ir->cliff_pressure_mode &&
          ctx->sy_delay > 0 && ctx->remaining_tex > 0 &&
          (ctx->sy_index - ctx->first_outstanding_sy_index) < 4) {
         /* First try clustering a ready independent sy producer (sam/isam/ldc) so
          * multiple terrain/GBuffer fetches share ONE (sy) sync instead of serializing! */
         struct ir3_sched_node *best_sy = NULL;
         unsigned best_d = UINT_MAX;
         foreach_sched_node (n, &ctx->dag->heads) {
            if (!is_sy_producer(n->instr))
               continue;
            if (should_defer(ctx, n->instr))
               continue;
            if (!check_instr(ctx, notes, n->instr))
               continue;
            unsigned d = node_delay(ctx, n);
            if (!best_sy || d < best_d) {
               best_sy = n;
               best_d = d;
            }
         }
         if (best_sy)
            return best_sy->instr;
         /* In modes 2 & 3, also allow deferred inc (e.g. coord ALU unlocking next sam)
          * before forcing an immediate (sy) stall! */
         if (s_sam_cluster == 2 || s_sam_cluster == 3) {
            chosen = choose_instr_inc(ctx, notes, true, true);
            if (chosen)
               return chosen->instr;
         }
      }
   }

   chosen = choose_instr_dec(ctx, notes, false);
   if (chosen)
      return chosen->instr;

   chosen = choose_instr_inc(ctx, notes, false, false);
   if (chosen)
      return chosen->instr;

   return NULL;
}

static void
sched_node_init(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)
{
   struct ir3_sched_node *n = rzalloc(ctx->dag, struct ir3_sched_node);

   dag_init_node(ctx->dag, &n->dag);

   n->instr = instr;
   instr->data = n;
}

static void
sched_node_add_dep(struct ir3_sched_ctx *ctx,
                   struct ir3_instruction *instr, struct ir3_instruction *src,
                   int i)
{
   /* don't consider dependencies in other blocks: */
   if (src->block != instr->block)
      return;

   /* we could have false-dep's that end up unused: */
   if (src->flags & IR3_INSTR_UNUSED) {
      assert(__is_false_dep(instr, i));
      return;
   }

   struct ir3_sched_node *n = instr->data;
   struct ir3_sched_node *sn = src->data;

   /* If src is consumed by a collect, track that to realize that once
    * any of the collect srcs are live, we should hurry up and schedule
    * the rest.
    */
   if (instr->opc == OPC_META_COLLECT)
      sn->collect = instr;

   unsigned d_soft = ir3_delayslots(ctx->compiler, src, instr, i, true);
   unsigned d = ir3_delayslots(ctx->compiler, src, instr, i, false);

   /* delays from (ss) and (sy) are considered separately and more accurately in
    * the scheduling heuristic, so ignore it when calculating the ip of
    * instructions, but do consider it when prioritizing which instructions to
    * schedule.
    */
   dag_add_edge_max_data(&sn->dag, &n->dag, (uintptr_t)d);

   n->delay = MAX2(n->delay, d_soft);
}

static void
mark_kill_path(struct ir3_instruction *instr)
{
   struct ir3_sched_node *n = instr->data;

   if (n->kill_path) {
      return;
   }

   n->kill_path = true;

   foreach_ssa_src (src, instr) {
      if (src->block != instr->block)
         continue;
      mark_kill_path(src);
   }
}

/* Is it an output? */
static bool
is_output_collect(struct ir3_instruction *instr)
{
   if (instr->opc != OPC_META_COLLECT)
      return false;

   foreach_ssa_use (use, instr) {
      if (use->opc != OPC_END && use->opc != OPC_CHMASK)
         return false;
   }

   return true;
}

/* Is it's only use as output? */
static bool
is_output_only(struct ir3_instruction *instr)
{
   foreach_ssa_use (use, instr)
      if (!is_output_collect(use))
         return false;

   return true;
}

static void
sched_node_add_deps(struct ir3_sched_ctx *ctx, struct ir3_instruction *instr)
{
   /* There's nothing to do for phi nodes, since they always go first. And
    * phi nodes can reference sources later in the same block, so handling
    * sources is not only unnecessary but could cause problems.
    */
   if (instr->opc == OPC_META_PHI)
      return;

   /* Since foreach_ssa_src() already handles false-dep's we can construct
    * the DAG easily in a single pass.
    */
   foreach_ssa_src_n (src, i, instr) {
      sched_node_add_dep(ctx, instr, src, i);
   }

   /* NOTE that all inputs must be scheduled before a kill, so
    * mark these to be prioritized as well:
    */
   static int s_bary_kp = -1;
   if (s_bary_kp < 0) {
      const char *bv = getenv("TU_BARY_SCHED");
      s_bary_kp = bv ? atoi(bv) : 0;
   }
   if (is_kill_or_demote(instr) || (is_input(instr) && !(s_bary_kp & 2))) {
      mark_kill_path(instr);
   }

   if (is_output_only(instr)) {
      struct ir3_sched_node *n = instr->data;
      n->output = true;
   }
}

static void
sched_dag_max_delay_cb(struct dag_node *node, void *state)
{
   struct ir3_sched_node *n = (struct ir3_sched_node *)node;
   uint32_t max_delay = 0;

   util_dynarray_foreach (&n->dag.edges, struct dag_edge, edge) {
      struct ir3_sched_node *child = (struct ir3_sched_node *)edge->child;
      max_delay = MAX2(child->max_delay, max_delay);
   }

   n->max_delay = MAX2(n->max_delay, max_delay + n->delay);
}

#ifndef NDEBUG
static void
sched_dag_validate_cb(const struct dag_node *node, void *data)
{
   struct ir3_sched_node *n = (struct ir3_sched_node *)node;

   ir3_print_instr(n->instr);
}
#endif

static void
sched_dag_init(struct ir3_sched_ctx *ctx)
{
   ctx->dag = dag_create(ctx);

   foreach_instr (instr, &ctx->unscheduled_list)
      sched_node_init(ctx, instr);

#ifndef NDEBUG
   dag_validate(ctx->dag, sched_dag_validate_cb, NULL);
#endif

   foreach_instr (instr, &ctx->unscheduled_list)
      sched_node_add_deps(ctx, instr);

   dag_traverse_bottom_up(ctx->dag, sched_dag_max_delay_cb, NULL);
}

static void
sched_dag_destroy(struct ir3_sched_ctx *ctx)
{
   ralloc_free(ctx->dag);
   ctx->dag = NULL;
}

static void
sched_block(struct ir3_sched_ctx *ctx, struct ir3_block *block)
{
   if (ctx->ir && ctx->ir->cliff_block_thresh > 0 &&
       block->peak_full_pressure <= ctx->ir->cliff_block_thresh) {
      foreach_instr (instr, &block->instr_list)
         instr->flags |= IR3_INSTR_MARK;
      return;
   }
   ctx->block = block;

   /* addr writes are per-block: */
   ctx->addr0 = NULL;
   ctx->addr1 = NULL;
   ctx->sy_delay = 0;
   ctx->ss_delay = 0;
   ctx->sy_index = ctx->first_outstanding_sy_index = 0;
   ctx->ss_index = ctx->first_outstanding_ss_index = 0;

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

   sched_dag_init(ctx);

   ctx->remaining_kills = 0;
   ctx->remaining_tex = 0;
   ctx->block_initial_instrs = 0;
   foreach_instr_safe (instr, &ctx->unscheduled_list) {
      ctx->block_initial_instrs++;
      if (is_kill_or_demote(instr))
         ctx->remaining_kills++;
      if (is_sy_producer(instr))
         ctx->remaining_tex++;
   }
   ctx->block_initial_tex = ctx->remaining_tex;

   /* First schedule all meta:input and meta:phi instructions, followed by
    * tex-prefetch.  We want all of the instructions that load values into
    * registers before the shader starts to go before any other instructions.
    * But in particular we want inputs to come before prefetches.  This is
    * because a FS's bary_ij input may not actually be live in the shader,
    * but it should not be scheduled on top of any other input (but can be
    * overwritten by a tex prefetch)
    *
    * Note: Because the first block cannot have predecessors, meta:input and
    * meta:phi cannot exist in the same block.
    */
   foreach_instr_safe (instr, &ctx->unscheduled_list)
      if (instr->opc == OPC_META_INPUT || instr->opc == OPC_META_PHI)
         schedule(ctx, instr);

   foreach_instr_safe (instr, &ctx->unscheduled_list)
      if (instr->opc == OPC_META_TEX_PREFETCH)
         schedule(ctx, instr);

   foreach_instr_safe (instr, &ctx->unscheduled_list)
      if (instr->opc == OPC_PUSH_CONSTS_LOAD_MACRO)
         schedule(ctx, instr);

   while (!list_is_empty(&ctx->unscheduled_list)) {
      struct ir3_sched_notes notes = {0};
      struct ir3_instruction *instr;

      instr = choose_instr(ctx, &notes);
      if (instr) {
         unsigned delay = node_delay(ctx, instr->data);
         d("delay=%u", delay);

         assert(delay <= 6);

         schedule(ctx, instr);

         /* Since we've scheduled a "real" instruction, we can now
          * schedule any split instruction created by the scheduler again.
          */
         ctx->split = NULL;
      } else {
         struct ir3 *ir = block->shader;

         /* nothing available to schedule.. if we are blocked on
          * address register conflict, then break the deadlock
          * by cloning the instruction that wrote that reg:
          */
         if (notes.addr0_conflict) {
            if (ir->cliff_pressure_mode >= 1 || ir->sam_hoist_mode >= 1) {
               ctx->error = true;
               sched_dag_destroy(ctx);
               if (terminator)
                  list_addtail(&terminator->node, &block->instr_list);
               return;
            }
            ir->cliff_split_happened = true;
            if (!split_addr(ctx, &ctx->addr0, ir->a0_users, ir->a0_users_count)) {
               sched_dag_destroy(ctx);
               if (terminator)
                  list_addtail(&terminator->node, &block->instr_list);
               return;
            }
         } else if (notes.addr1_conflict) {
            if (ir->cliff_pressure_mode >= 1 || ir->sam_hoist_mode >= 1) {
               ctx->error = true;
               sched_dag_destroy(ctx);
               if (terminator)
                  list_addtail(&terminator->node, &block->instr_list);
               return;
            }
            ir->cliff_split_happened = true;
            if (!split_addr(ctx, &ctx->addr1, ir->a1_users, ir->a1_users_count)) {
               sched_dag_destroy(ctx);
               if (terminator)
                  list_addtail(&terminator->node, &block->instr_list);
               return;
            }
         } else {
            d("unscheduled_list:\n");
            foreach_instr (instr, &ctx->unscheduled_list)
               di(instr, "unscheduled: ");
            ctx->error = true;
            sched_dag_destroy(ctx);
            if (terminator)
               list_addtail(&terminator->node, &block->instr_list);
            return;
         }
      }
   }

   sched_dag_destroy(ctx);

   if (terminator)
      list_addtail(&terminator->node, &block->instr_list);
}

int
ir3_sched(struct ir3 *ir)
{
   struct ir3_sched_ctx *ctx = rzalloc(NULL, struct ir3_sched_ctx);

   ctx->ir = ir;
   ctx->compiler = ir->compiler;

   foreach_block (block, &ir->block_list) {
      foreach_instr (instr, &block->instr_list) {
         instr->data = NULL;
      }
   }

   ir3_count_instructions_sched(ir);
   ir3_clear_mark(ir);
   ir3_find_ssa_uses(ir, ctx, false);

   foreach_block (block, &ir->block_list) {
      sched_block(ctx, block);
      if (ctx->error)
         break;
   }

   int ret = ctx->error ? -1 : 0;

   ralloc_free(ctx);

   return ret;
}

static unsigned
get_array_id(struct ir3_instruction *instr)
{
   /* The expectation is that there is only a single array
    * src or dst, ir3_cp should enforce this.
    */

   foreach_dst (dst, instr)
      if (dst->flags & IR3_REG_ARRAY)
         return dst->array.id;
   foreach_src (src, instr)
      if (src->flags & IR3_REG_ARRAY)
         return src->array.id;

   UNREACHABLE("this was unexpected");
}

/* does instruction 'prior' need to be scheduled before 'instr'? */
static bool
depends_on(struct ir3_instruction *instr, struct ir3_instruction *prior)
{
   /* TODO for dependencies that are related to a specific object, ie
    * a specific SSBO/image/array, we could relax this constraint to
    * make accesses to unrelated objects not depend on each other (at
    * least as long as not declared coherent)
    */
   if (((instr->barrier_class & IR3_BARRIER_EVERYTHING) &&
        prior->barrier_class) ||
       ((prior->barrier_class & IR3_BARRIER_EVERYTHING) &&
        instr->barrier_class))
      return true;

   if (instr->barrier_class & prior->barrier_conflict) {
      if (!(instr->barrier_class &
            ~(IR3_BARRIER_ARRAY_R | IR3_BARRIER_ARRAY_W))) {
         /* if only array barrier, then we can further limit false-deps
          * by considering the array-id, ie reads/writes to different
          * arrays do not depend on each other (no aliasing)
          */
         if (get_array_id(instr) != get_array_id(prior)) {
            return false;
         }
      }

      return true;
   }

   return false;
}

static void
add_barrier_deps(struct ir3_block *block, struct ir3_instruction *instr)
{
   struct list_head *prev = instr->node.prev;
   struct list_head *next = instr->node.next;

   /* add dependencies on previous instructions that must be scheduled
    * prior to the current instruction
    */
   while (prev != &block->instr_list) {
      struct ir3_instruction *pi =
         list_entry(prev, struct ir3_instruction, node);

      prev = prev->prev;

      if (is_meta(pi))
         continue;

      if (instr->barrier_class == pi->barrier_class) {
         ir3_instr_add_dep(instr, pi);
         break;
      }

      if (depends_on(instr, pi))
         ir3_instr_add_dep(instr, pi);
   }

   /* add dependencies on this instruction to following instructions
    * that must be scheduled after the current instruction:
    */
   while (next != &block->instr_list) {
      struct ir3_instruction *ni =
         list_entry(next, struct ir3_instruction, node);

      next = next->next;

      if (is_meta(ni))
         continue;

      if (instr->barrier_class == ni->barrier_class) {
         ir3_instr_add_dep(ni, instr);
         break;
      }

      if (depends_on(ni, instr))
         ir3_instr_add_dep(ni, instr);
   }
}

static bool
add_const_deps(struct ir3_block *block, struct ir3_instruction *stc)
{
   bool progress = false;
   unsigned const_start = stc->cat6.dst_offset;
   unsigned const_end = const_start + stc->cat6.iim_val;

   foreach_instr_from (instr, stc, &block->instr_list) {
      foreach_src (src, instr) {
         if (!(src->flags & IR3_REG_CONST)) {
            continue;
         }

         if (src->num >= const_start && src->num < const_end) {
            ir3_instr_add_dep(instr, stc);
            progress = true;
         }
      }
   }

   return progress;
}

/* before scheduling a block, we need to add any necessary false-dependencies
 * to ensure that:
 *
 *  (1) barriers are scheduled in the right order wrt instructions related
 *      to the barrier
 *
 *  (2) reads that come before a write actually get scheduled before the
 *      write
 */
bool
ir3_sched_add_deps(struct ir3 *ir)
{
   bool progress = false;

   foreach_block (block, &ir->block_list) {
      foreach_instr (instr, &block->instr_list) {
         if (instr->barrier_class) {
            add_barrier_deps(block, instr);
            progress = true;
         }

         if (instr->opc == OPC_STC) {
            progress |= add_const_deps(block, instr);
         }
      }
   }

   return progress;
}
