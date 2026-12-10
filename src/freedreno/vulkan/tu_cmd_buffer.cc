/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * SPDX-License-Identifier: MIT
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 */

#include "tu_cmd_buffer.h"
#include "tu_queue.h"

#include "vk_common_entrypoints.h"
#include "vk_log.h"
#include "vk_render_pass.h"
#include "vk_util.h"

#include "common/freedreno_gpu_event.h"
#include "common/freedreno_lrz.h"
#include "common/freedreno_vrs.h"
#include "tu_autotune.h"
#include "tu_buffer.h"
#include "tu_clear_blit.h"
#include "tu_cs.h"
#include "tu_event.h"
#include "tu_image.h"
#include "tu_knl.h"
#include "tu_perfetto.h"
#include "tu_query_pool.h"
#include "tu_scratch_ram.h"
#include "tu_subsampled_image.h"
#include "tu_tile_config.h"
#include "tu_tracepoints.h"
#include "tu_trace_bin_layout.h"

enum tu_cmd_buffer_status {
   TU_CMD_BUFFER_STATUS_IDLE = 0,
   TU_CMD_BUFFER_STATUS_ACTIVE = 1,
};

static struct tu_bo *
tu_cmd_buffer_setup_status_tracking(struct tu_device *device)
{
   struct tu_bo *status_bo;
   VkResult result;

   result = tu_bo_init_new_explicit_iova(
      device, NULL, &status_bo, sizeof(enum tu_cmd_buffer_status), 0, 0,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
         (device->physical_device->preferred_uncached_as_cached_index >= 0 ?
          VK_MEMORY_PROPERTY_HOST_CACHED_BIT : 0)
         ,
      TU_BO_ALLOC_INTERNAL_RESOURCE, NULL, "cmd_buffer_status");
   if (result != VK_SUCCESS)
      return NULL;

   result = tu_bo_map(device, status_bo, NULL);
   if (result != VK_SUCCESS)
      return NULL;

   return status_bo;
}

static VkResult
tu_cmd_buffer_status_check_idle(struct tu_cmd_buffer *cmd_buffer)
{
   if (cmd_buffer->status_bo == NULL)
      return VK_SUCCESS;

   const enum tu_cmd_buffer_status status =
      *static_cast<enum tu_cmd_buffer_status *>(cmd_buffer->status_bo->map);

   switch (status) {
   case TU_CMD_BUFFER_STATUS_IDLE:
      return VK_SUCCESS;

   case TU_CMD_BUFFER_STATUS_ACTIVE:
      mesa_loge("Trying to reset or destroy cmd_buffer %p while in use",
                cmd_buffer);
      return vk_errorf(cmd_buffer, VK_ERROR_UNKNOWN,
                       "Trying to reset or destroy while being used");
   default:
      mesa_loge("Something went wrong with cmd_buffer status tracking");
      return vk_error(cmd_buffer, VK_ERROR_UNKNOWN);
   }
}

static inline void
tu_cmd_buffer_status_gpu_write(struct tu_cmd_buffer *cmd_buffer,
                               enum tu_cmd_buffer_status status)
{
   struct tu_cs *cs = &cmd_buffer->cs;

   if (cmd_buffer->status_bo == NULL)
      return;

   static_assert(sizeof(uint32_t) == sizeof(status),
                 "Code below needs adjusting");
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   tu_cs_emit_qw(cs, cmd_buffer->status_bo->iova);
   tu_cs_emit(cs, static_cast<uint32_t>(status));
}

static void
tu_emit_rb_done_ts(struct tu_cs *cs, uint32_t onchip_addr, uint32_t value)
{
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
   tu_cs_emit(cs, CP_EVENT_WRITE7_0(
      .event = RB_DONE_TS,
      .write_src = EV_WRITE_USER_32B,
      .write_dst = EV_DST_ONCHIP,
      .write_enabled = true).value);
   tu_cs_emit_qw(cs, onchip_addr);
   tu_cs_emit(cs, value);
}

static void
tu_wait_for_rb_done(struct tu_cs *cs, uint32_t onchip_addr, uint32_t seqno, bool clear)
{
   tu_emit_rb_done_ts(cs, onchip_addr, seqno);

   tu_cs_emit_pkt7(cs, CP_WAIT_REG_MEM, 6);
   tu_cs_emit(cs, CP_WAIT_REG_MEM_0_FUNCTION(WRITE_EQ) | CP_WAIT_REG_MEM_0_POLL(POLL_ON_CHIP));
   tu_cs_emit_qw(cs, onchip_addr);
   tu_cs_emit(cs, CP_WAIT_REG_MEM_3_REF(seqno));
   tu_cs_emit(cs, CP_WAIT_REG_MEM_4_MASK(~0u));
   tu_cs_emit(cs, CP_WAIT_REG_MEM_5_DELAY_LOOP_CYCLES(2));

   if (clear)
      tu_emit_rb_done_ts(cs, onchip_addr, 0);
}

/* Wait until the writes of all previously issued events that write through
 * RB_DONE_TS (e.g. RB_DONE_TS writes or ZPASS_DONE accumulation) have landed.
 * The only way to wait for them is to wait on a value they wrote, however we
 * don't know the value nor can rely on the previous value being zero. So we
 * have to issue our own RB_DONE_TS with a known value and wait for it.
 */
void
tu7_wait_for_rb_done(struct tu_cs *cs, enum cp_thread threads, bool clear)
{
   static uint32_t seqno = 0;
   uint32_t value = p_atomic_add_return(&seqno, 1);
   /* 0 is the cleared value. */
   if (value == 0)
      value = p_atomic_add_return(&seqno, 1);

   if (threads & CP_SET_THREAD_BR) {
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) | CP_COND_REG_EXEC_0_BR);
      tu_wait_for_rb_done(cs, TU_ONCHIP_BR_RB_DONE_BARRIER, value, clear);
      tu_cond_exec_end(cs);
   }

   if (threads & CP_SET_THREAD_BV) {
      /* BV can race BR so we cannot wait on the same addr in both since it can be overwritten. */
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) | CP_COND_REG_EXEC_0_BV);
      tu_wait_for_rb_done(cs, TU_ONCHIP_BV_RB_DONE_BARRIER, value, clear);
      tu_cond_exec_end(cs);
   }
}

template <chip CHIP>
static void
tu_clone_trace_range(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                     struct u_trace *dst,
                     struct u_trace_iterator begin, struct u_trace_iterator end)
{
   if (u_trace_iterator_equal(begin, end))
      return;

   /* TODO: Maybe we can do this only when we copy from memory written by RB_DONE_TS? */
   if constexpr (CHIP >= A7XX)
      tu7_wait_for_rb_done(cs, CP_SET_THREAD_BOTH, false);

   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   u_trace_clone_append(begin, end, dst, cs, tu_copy_buffer);
}

template <chip CHIP>
static void
tu_clone_trace(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
               struct u_trace *dst, struct u_trace *src)
{
   tu_clone_trace_range<CHIP>(cmd, cs, dst, u_trace_begin_iterator(src), u_trace_end_iterator(src));
}

template <chip CHIP>
void
tu_emit_raw_event_write(struct tu_cmd_buffer *cmd,
                        struct tu_cs *cs,
                        enum vgt_event_type event,
                        bool needs_seqno)
{
   if (CHIP == A6XX) {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, needs_seqno ? 4 : 1);
      tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(event));
   } else {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, needs_seqno ? 4 : 1);
      tu_cs_emit(cs,
         CP_EVENT_WRITE7_0(.event = event,
                           .write_src = EV_WRITE_USER_32B,
                           .write_dst = EV_DST_RAM,
                           .write_enabled = needs_seqno).value);
   }

   if (needs_seqno) {
      tu_cs_emit_qw(cs, global_iova(cmd, seqno_dummy));
      tu_cs_emit(cs, 0);
   }
}
TU_GENX(tu_emit_raw_event_write);

template <chip CHIP>
void
tu_emit_event_write(struct tu_cmd_buffer *cmd,
                    struct tu_cs *cs,
                    enum fd_gpu_event event)
{
   struct fd_gpu_event_info event_info = fd_gpu_events<CHIP>[event];
   assert(event_info.raw_event);
   tu_emit_raw_event_write<CHIP>(cmd, cs, event_info.raw_event,
                                 event_info.needs_seqno);
}
TU_GENX(tu_emit_event_write);

/* Emits the tessfactor address to the top-level CS if it may be invalid.
 * On A6XX updating PC_TESS_BASE requires a WFI if outstanding drawing is
 * using it, but tu6_init_hardware() will have WFIed before we started and
 * no other draws could be using PC_TESS_BASE with different address.
 */
template <chip CHIP>
static void
tu6_lazy_emit_tessfactor_addr(struct tu_cmd_buffer *cmd)
{
   if (cmd->state.tessfactor_addr_set)
      return;
   cmd->state.tessfactor_addr_set = true;

   tu_cs_emit_regs(&cmd->cs, PC_TESS_BASE(CHIP, .qword = cmd->device->tess_bo->iova));
   /* Updating PC_TESS_BASE could race with the next draw which uses it. */
   if (CHIP == A6XX)
      cmd->state.cache.flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
}

static void
tu6_lazy_init_vsc(struct tu_cmd_buffer *cmd)
{
   struct tu_device *dev = cmd->device;
   uint32_t num_vsc_pipes = dev->physical_device->info->num_vsc_pipes;

   /* VSC buffers:
    * use vsc pitches from the largest values used so far with this device
    * if there hasn't been overflow, there will already be a scratch bo
    * allocated for these sizes
    *
    * if overflow is detected, the stream size is increased by 2x
    */
   mtx_lock(&dev->mutex);

   struct tu6_global *global = dev->global_bo_map;

   uint32_t vsc_draw_overflow = global->vsc_draw_overflow;
   uint32_t vsc_prim_overflow = global->vsc_prim_overflow;

   if (vsc_draw_overflow >= dev->vsc_draw_strm_pitch) {
      dev->vsc_draw_strm_pitch = (dev->vsc_draw_strm_pitch - VSC_PAD) * 2 + VSC_PAD;
      perf_debug(cmd->device, "VSC draw stream overflow, increasing pitch to %u", dev->vsc_draw_strm_pitch);
   }

   if (vsc_prim_overflow >= dev->vsc_prim_strm_pitch) {
      dev->vsc_prim_strm_pitch = (dev->vsc_prim_strm_pitch - VSC_PAD) * 2 + VSC_PAD;
      perf_debug(cmd->device, "VSC prim stream overflow, increasing pitch to %u", dev->vsc_prim_strm_pitch);
   }

   cmd->vsc_prim_strm_pitch = dev->vsc_prim_strm_pitch;
   cmd->vsc_draw_strm_pitch = dev->vsc_draw_strm_pitch;

   mtx_unlock(&dev->mutex);

   uint32_t prim_strm_size = cmd->vsc_prim_strm_pitch * num_vsc_pipes;
   uint32_t draw_strm_size = cmd->vsc_draw_strm_pitch * num_vsc_pipes;
   uint32_t draw_strm_size_size = 4 * num_vsc_pipes;
   uint32_t state_size = 4 * num_vsc_pipes;

   cmd->vsc_size =
      prim_strm_size + draw_strm_size + draw_strm_size_size + state_size;

   cmd->vsc_prim_strm_offset = 0;
   cmd->vsc_draw_strm_offset = prim_strm_size;
   cmd->vsc_draw_strm_size_offset = cmd->vsc_draw_strm_offset + draw_strm_size;
   cmd->vsc_state_offset = cmd->vsc_draw_strm_size_offset + draw_strm_size_size;
   cmd->vsc_initialized = true;
}

static void
tu_emit_vis_stream_patchpoint(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                              uint32_t offset)
{
   struct tu_vis_stream_patchpoint patchpoint = {
      .render_pass_idx = cmd->state.tile_render_pass_count,
      .data = cs->cur,
      .iova = tu_cs_get_cur_iova(cs),
      .offset = offset,
   };

   util_dynarray_append(&cmd->vis_stream_patchpoints, patchpoint);
   tu_cs_emit_qw(cs, offset);
}

/* A simultaneous-use command buffer's vis stream patchpoints are written on
 * the GPU right before it runs, which the CP misses if it has already
 * prefetched the IB1 holding them. So emit the patched packets into an IB2,
 * which is only fetched once it's called. A secondary's are also written on
 * the GPU when a simultaneous-use primary executes it, which it can't know.
 */
static struct tu_cs *
tu_vis_stream_patch_begin(struct tu_cmd_buffer *cmd, struct tu_cs *cs, struct tu_cs *patch_cs, uint32_t size)
{
   if (!(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) &&
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY)
      return cs;

   tu_cs_set_writeable(&cmd->sub_cs, true);
   tu_cs_begin_sub_stream(&cmd->sub_cs, size, patch_cs);
   return patch_cs;
}

static void
tu_vis_stream_patch_end(struct tu_cmd_buffer *cmd, struct tu_cs *cs, struct tu_cs *patch_cs)
{
   if (patch_cs == cs)
      return;

   struct tu_cs_entry entry = tu_cs_end_sub_stream(&cmd->sub_cs, patch_cs);
   tu_cs_set_writeable(&cmd->sub_cs, false);
   if (entry.size)
      tu_cs_emit_ib(cs, &entry);
}

template <chip CHIP>
static uint32_t
tu_vsc_size()
{
   return CHIP == A6XX ? 9 : 10;
}

template <chip CHIP>
static void
tu_emit_vsc(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   if (CHIP == A6XX) {
      tu_cs_emit_pkt4(cs, REG_A6XX_VSC_SIZE_BASE, 2);
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_draw_strm_size_offset);
      tu_cs_emit_pkt4(cs, REG_A6XX_VSC_PIPE_DATA_PRIM_BASE, 2);
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_prim_strm_offset);
      tu_cs_emit_pkt4(cs, REG_A6XX_VSC_PIPE_DATA_DRAW_BASE, 2);
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_draw_strm_offset);
   } else {
      tu_cs_emit_pkt7(cs, CP_SET_PSEUDO_REG, 3 * 3);
      tu_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_DRAW_BASE));
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_draw_strm_offset);
      tu_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_SIZE_BASE));
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_draw_strm_size_offset);
      tu_cs_emit(cs, A6XX_CP_SET_PSEUDO_REG__0_PSEUDO_REG(VSC_PIPE_DATA_PRIM_BASE));
      tu_emit_vis_stream_patchpoint(cmd, cs, cmd->vsc_prim_strm_offset);
   }
}

struct tu_set_render_mode {
   enum a6xx_marker mode;
   bool uses_gmem;
   bool shader_uses_rt;
};

template <chip CHIP>
static void
tu_set_render_mode(struct tu_cs *cs, tu_set_render_mode args)
{
   tu_cs_emit_pkt7(cs, CP_SET_MARKER, 1);
   if (CHIP >= A8XX) {
      tu_cs_emit(cs, A8XX_CP_SET_MARKER_0_MODE(args.mode) |
                     COND(args.uses_gmem, A8XX_CP_SET_MARKER_0_USES_GMEM));
   } else {
      tu_cs_emit(cs, A6XX_CP_SET_MARKER_0_MODE(args.mode) |
                     COND(args.uses_gmem, A6XX_CP_SET_MARKER_0_USES_GMEM) |
                     COND(args.shader_uses_rt, A6XX_CP_SET_MARKER_0_SHADER_USES_RT));
   }
}

/* This workaround, copied from the blob, seems to ensure that the BVH node
 * cache is invalidated so that we don't read stale values when multiple BVHs
 * share the same address.
 */
template <chip CHIP>
static void
tu_emit_rt_workaround(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   tu_cs_emit_pkt7(cs, CP_SET_MARKER, 1);
   tu_cs_emit(cs, A6XX_CP_SET_MARKER_0_RT_WA_START);

   tu_cs_emit_regs(cs, SP_CS_HYSTERESIS(CHIP, .dword = 0x10000));
   tu_cs_emit_regs(cs, SP_PS_HYSTERESIS(CHIP, .dword = 0x10000));
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);
   tu_cs_emit_regs(cs, SP_CS_HYSTERESIS(CHIP, .dword = 0));
   tu_cs_emit_regs(cs, SP_PS_HYSTERESIS(CHIP, .dword = 0));
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);
   tu_emit_event_write<A7XX>(cmd, cs, FD_DUMMY_EVENT);

   tu_cs_emit_pkt7(cs, CP_SET_MARKER, 1);
   tu_cs_emit(cs, A6XX_CP_SET_MARKER_0_RT_WA_END);
}

namespace {
struct PonsBarrierAudit {
   uint64_t calls;
   uint64_t wfi;
   uint64_t wait_me;
   uint64_t wait_mem;
   uint64_t uche_clean;
   uint64_t uche_inval;
   uint64_t cche_inval;
   uint64_t ccu_clean_c;
   uint64_t ccu_inval_c;
   uint64_t ccu_clean_d;
   uint64_t ccu_inval_d;
   uint64_t bindless_inval;
   uint64_t blit_clean;
   uint64_t subpass_fence;
   uint32_t mask_keys[16];
   uint64_t mask_cnts[16];
};
static PonsBarrierAudit g_ba = {};
static void pons_ba_dump(void) {
   FILE *f = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/barrier_audit.log", "w");
   if (!f) return;
   fprintf(f, "calls=%llu wfi=%llu wait_me=%llu wait_mem=%llu uche_clean=%llu uche_inval=%llu cche_inval=%llu ccu_cc=%llu ccu_ic=%llu ccu_cd=%llu ccu_id=%llu bindless=%llu blit_c=%llu subpass=%llu\n",
           (unsigned long long)g_ba.calls, (unsigned long long)g_ba.wfi,
           (unsigned long long)g_ba.wait_me, (unsigned long long)g_ba.wait_mem,
           (unsigned long long)g_ba.uche_clean, (unsigned long long)g_ba.uche_inval,
           (unsigned long long)g_ba.cche_inval, (unsigned long long)g_ba.ccu_clean_c,
           (unsigned long long)g_ba.ccu_inval_c, (unsigned long long)g_ba.ccu_clean_d,
           (unsigned long long)g_ba.ccu_inval_d, (unsigned long long)g_ba.bindless_inval,
           (unsigned long long)g_ba.blit_clean, (unsigned long long)g_ba.subpass_fence);
   for (int i = 0; i < 16; i++) {
      if (g_ba.mask_cnts[i])
         fprintf(f, "  mask=0x%08x cnt=%llu\n", g_ba.mask_keys[i], (unsigned long long)g_ba.mask_cnts[i]);
   }
   fclose(f);
}
static inline void pons_ba_record(uint32_t m) {
   static int s_ba = -1;
   if (__builtin_expect(s_ba < 0, 0)) {
      const char *v = getenv("TU_BARRIER_AUDIT");
      s_ba = (v && v[0] >= '1' && v[0] <= '2') ? (v[0] - '0') : 0;
      if (s_ba) atexit(pons_ba_dump);
   }
   if (__builtin_expect(!s_ba || !m, 1)) return;
   uint64_t n = __sync_add_and_fetch(&g_ba.calls, 1);
   if (m & TU_CMD_FLAG_WAIT_FOR_IDLE) __sync_fetch_and_add(&g_ba.wfi, 1);
   if (m & TU_CMD_FLAG_WAIT_FOR_ME) __sync_fetch_and_add(&g_ba.wait_me, 1);
   if (m & TU_CMD_FLAG_WAIT_MEM_WRITES) __sync_fetch_and_add(&g_ba.wait_mem, 1);
   if (m & TU_CMD_FLAG_CACHE_CLEAN) __sync_fetch_and_add(&g_ba.uche_clean, 1);
   if (m & TU_CMD_FLAG_CACHE_INVALIDATE) __sync_fetch_and_add(&g_ba.uche_inval, 1);
   if (m & TU_CMD_FLAG_CCHE_INVALIDATE) __sync_fetch_and_add(&g_ba.cche_inval, 1);
   if (m & TU_CMD_FLAG_CCU_CLEAN_COLOR) __sync_fetch_and_add(&g_ba.ccu_clean_c, 1);
   if (m & TU_CMD_FLAG_CCU_INVALIDATE_COLOR) __sync_fetch_and_add(&g_ba.ccu_inval_c, 1);
   if (m & TU_CMD_FLAG_CCU_CLEAN_DEPTH) __sync_fetch_and_add(&g_ba.ccu_clean_d, 1);
   if (m & TU_CMD_FLAG_CCU_INVALIDATE_DEPTH) __sync_fetch_and_add(&g_ba.ccu_inval_d, 1);
   if (m & TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE) __sync_fetch_and_add(&g_ba.bindless_inval, 1);
   if (m & TU_CMD_FLAG_BLIT_CACHE_CLEAN) __sync_fetch_and_add(&g_ba.blit_clean, 1);
   if (m & TU_CMD_FLAG_SUBPASS_SLICE_FENCE) __sync_fetch_and_add(&g_ba.subpass_fence, 1);
   for (int i = 0; i < 16; i++) {
      if (g_ba.mask_keys[i] == m) { __sync_fetch_and_add(&g_ba.mask_cnts[i], 1); break; }
      if (g_ba.mask_keys[i] == 0) {
         if (__sync_bool_compare_and_swap(&g_ba.mask_keys[i], 0, m)) {
            __sync_fetch_and_add(&g_ba.mask_cnts[i], 1);
            break;
         }
         if (g_ba.mask_keys[i] == m) { __sync_fetch_and_add(&g_ba.mask_cnts[i], 1); break; }
      }
   }
   if ((n & 4095u) == 0) pons_ba_dump();
   if (s_ba >= 2 && (n & 16383u) == 0u) {
      fprintf(stderr, "[TU_BARRIER_AUDIT] calls=%llu wfi=%llu me=%llu uche_c=%llu uche_i=%llu cche_i=%llu ccu_cc=%llu ccu_ic=%llu ccu_cd=%llu ccu_id=%llu subpass=%llu\n",
              (unsigned long long)g_ba.calls, (unsigned long long)g_ba.wfi, (unsigned long long)g_ba.wait_me,
              (unsigned long long)g_ba.uche_clean, (unsigned long long)g_ba.uche_inval, (unsigned long long)g_ba.cche_inval,
              (unsigned long long)g_ba.ccu_clean_c, (unsigned long long)g_ba.ccu_inval_c,
              (unsigned long long)g_ba.ccu_clean_d, (unsigned long long)g_ba.ccu_inval_d,
              (unsigned long long)g_ba.subpass_fence);
      fflush(stderr);
   }
}


struct pons_bt_entry {
   uint64_t src_stage, dst_stage;
   uint32_t src_flags, dst_flags, flush_bits;
   uint8_t in_rp, gmem;
   uint64_t cnt;
};
static struct pons_bt_entry g_bt[32];
static uint64_t g_bt_tot = 0;
static void pons_bt_dump(void) {
   FILE *f = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/barrier_tuples.log", "w");
   if (!f) return;
   fprintf(f, "tot=%llu\n", (unsigned long long)g_bt_tot);
   for (int i = 0; i < 32; i++) {
      if (g_bt[i].cnt) {
         fprintf(f, "cnt=%6llu rp=%u gmem=%u srcSt=0x%08llx dstSt=0x%08llx srcFl=0x%06x dstFl=0x%06x flush=0x%08x\n",
                 (unsigned long long)g_bt[i].cnt, g_bt[i].in_rp, g_bt[i].gmem,
                 (unsigned long long)g_bt[i].src_stage, (unsigned long long)g_bt[i].dst_stage,
                 g_bt[i].src_flags, g_bt[i].dst_flags, g_bt[i].flush_bits);
      }
   }
   fclose(f);
}
static inline void pons_bt_record(uint64_t ss, uint64_t ds, uint32_t sf, uint32_t df, uint32_t fb, bool in_rp, bool gmem) {
   static int s_bt = -1;
   if (__builtin_expect(s_bt < 0, 0)) {
      const char *v = getenv("TU_BARRIER_AUDIT");
      s_bt = (v && v[0] == '3') ? 1 : 0;
      if (s_bt) atexit(pons_bt_dump);
   }
   if (__builtin_expect(!s_bt, 1)) return;
   uint64_t n = __sync_add_and_fetch(&g_bt_tot, 1);
   for (int i = 0; i < 32; i++) {
      if (g_bt[i].cnt && g_bt[i].src_stage == ss && g_bt[i].dst_stage == ds &&
          g_bt[i].src_flags == sf && g_bt[i].dst_flags == df &&
          g_bt[i].in_rp == (uint8_t)in_rp && g_bt[i].gmem == (uint8_t)gmem) {
         __sync_fetch_and_add(&g_bt[i].cnt, 1);
         g_bt[i].flush_bits |= fb;
         break;
      }
      if (g_bt[i].cnt == 0) {
         if (__sync_bool_compare_and_swap(&g_bt[i].cnt, 0, 1)) {
            g_bt[i].src_stage = ss; g_bt[i].dst_stage = ds;
            g_bt[i].src_flags = sf; g_bt[i].dst_flags = df;
            g_bt[i].flush_bits = fb; g_bt[i].in_rp = (uint8_t)in_rp; g_bt[i].gmem = (uint8_t)g_bt[i].gmem;
            g_bt[i].gmem = (uint8_t)gmem;
            break;
         }
      }
   }
   if ((n & 4095u) == 0) pons_bt_dump();
}

static inline int pons_vb_fast_enabled(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_VB_FAST");
      s_v = (e && e[0] == '1') ? 1 : 0;
   }
   return s_v;
}
static inline int pons_desc_fast_enabled(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_DESC_FAST");
      s_v = (e && e[0] >= '1' && e[0] <= '2') ? (e[0] - '0') : 0;
   }
   return s_v;
}
static inline int pons_fast_stats_enabled(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_FAST_STATS");
      s_v = (e && e[0] == '1') ? 1 : 0;
   }
   return s_v;
}
static uint64_t g_pons_vb_tot = 0, g_pons_vb_skip = 0, g_pons_desc_tot = 0, g_pons_desc_skip = 0;
} // anonymous namespace

static uint64_t g_pons_r2d_cnt[PONS_R2D_OP_COUNT];
static uint64_t g_pons_r2d_amt[PONS_R2D_OP_COUNT];
static const char *const g_pons_r2d_names[PONS_R2D_OP_COUNT] = {
   "CopyImage", "ClearColorImage", "ClearDepthImage", "CopyBufToImg", "CopyImgToBuf",
   "BlitImage", "ResolveImage", "CopyBuf_CS", "CopyBuf_R2D", "FillBuf_CS", "FillBuf_R2D",
   "r2d_run", "r3d_run", "QueueSubmit", "EndCmdBuf"
};
static void pons_r2d_audit_dump(void) {
   FILE *f = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/r2d_audit.log", "w");
   if (!f) return;
   for (int i = 0; i < PONS_R2D_OP_COUNT; i++)
      fprintf(f, "%-16s cnt=%8llu  amt=%12llu\n", g_pons_r2d_names[i],
              (unsigned long long)g_pons_r2d_cnt[i], (unsigned long long)g_pons_r2d_amt[i]);
   fclose(f);
}
void pons_r2d_audit_add(enum pons_r2d_op op, uint64_t amt) {
   static int s_en = -1;
   if (__builtin_expect(s_en < 0, 0)) {
      const char *v = getenv("TU_R2D_AUDIT");
      s_en = (v && v[0] == '1') ? 1 : 0;
      if (s_en) atexit(pons_r2d_audit_dump);
   }
   if (__builtin_expect(!s_en, 1)) return;
   uint64_t c = __sync_add_and_fetch(&g_pons_r2d_cnt[op], 1);
   if (amt) __sync_fetch_and_add(&g_pons_r2d_amt[op], amt);
   if (op == PONS_R2D_SUBMIT && (c & 255u) == 0u)
      pons_r2d_audit_dump();
}

struct PonsWfMeta {
   uint32_t tag;
   uint32_t aux;
   uint8_t op;
   uint8_t pad[3];
};
struct PonsWfState {
   pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
   struct tu_bo *bo = NULL;
   uint64_t *ts = NULL;
   PonsWfMeta *meta = NULL;
   uint32_t cap = 262144;
   uint32_t cursor = 0;
   int enabled = -1;
   volatile int in_battle = 0;
   uint64_t battle_frames = 0;
   uint64_t battle_submits = 0;
   uint64_t c1d0_cnt[32];
   char c1d0_name[32][32];
};
static PonsWfState g_wf;

static const char *const g_wf_names[PONS_WF_OP_COUNT] = {
   "CMDBUF", "RENDER_PASS", "DISPATCH", "COPY_IMG", "BLIT_IMG",
   "CLEAR_COLOR", "COPY_BUF2IMG", "COPY_IMG2BUF", "COPY_BUF_CS",
   "LRZ_CLEAR", "BARRIER", "END_FLUSH"
};

bool pons_wf_enabled(void) {
   if (__builtin_expect(g_wf.enabled < 0, 0)) {
      const char *v = getenv("TU_WF_PROFILE");
      g_wf.enabled = (v && v[0] == 49) ? 1 : 0;
   }
   return g_wf.enabled == 1;
}

static void pons_wf_dump(void);
void pons_wf_mark_battle_frame(void) {
   if (!pons_wf_enabled()) return;
   g_wf.in_battle = 1;
   uint64_t bf = __sync_add_and_fetch(&g_wf.battle_frames, 1);
   if (bf >= 10 && (bf % 25u) == 0u)
      pons_wf_dump();
}

void pons_wf_note_c1d0_fs(const char *fs_name) {
   if (!pons_wf_enabled() || !g_wf.in_battle || !fs_name) return;
   for (int i = 0; i < 32; i++) {
      if (g_wf.c1d0_name[i][0] == 0) {
         pthread_mutex_lock(&g_wf.mtx);
         if (g_wf.c1d0_name[i][0] == 0)
            snprintf(g_wf.c1d0_name[i], sizeof(g_wf.c1d0_name[i]), "%.28s", fs_name);
         pthread_mutex_unlock(&g_wf.mtx);
      }
      if (strncmp(g_wf.c1d0_name[i], fs_name, 28) == 0) {
         __sync_fetch_and_add(&g_wf.c1d0_cnt[i], 1);
         return;
      }
   }
}

static void pons_wf_dump(void) {
   if (!g_wf.bo || !g_wf.ts || !g_wf.meta) return;
   pthread_mutex_lock(&g_wf.mtx);
   uint32_t n = g_wf.cursor < g_wf.cap ? g_wf.cursor : g_wf.cap;
   uint64_t op_ticks[PONS_WF_OP_COUNT] = {0};
   uint64_t op_cnt[PONS_WF_OP_COUNT] = {0};
   std::vector<std::pair<uint64_t, uint64_t>> cmd_iv;
   std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> detail;
   for (uint32_t i = 0; i < n; i++) {
      uint64_t t0 = __atomic_load_n(&g_wf.ts[2u * i], __ATOMIC_RELAXED);
      uint64_t t1 = __atomic_load_n(&g_wf.ts[2u * i + 1u], __ATOMIC_RELAXED);
      if (!t0 || !t1 || t1 < t0 || (t1 - t0) > 19200000ull * 2ull) continue;
      uint8_t op = g_wf.meta[i].op;
      if (op >= PONS_WF_OP_COUNT) continue;
      op_ticks[op] += (t1 - t0);
      op_cnt[op]++;
      if (op == PONS_WF_CMDBUF)
         cmd_iv.push_back({t0, t1});
      if (op >= PONS_WF_COPY_IMG && op <= PONS_WF_COPY_BUF_CS) {
         uint64_t k = ((uint64_t)op << 56) | ((uint64_t)(g_wf.meta[i].aux & 0xffffu) << 32) | g_wf.meta[i].tag;
         auto &d = detail[k];
         d.first += (t1 - t0);
         d.second++;
      }
   }
   std::sort(cmd_iv.begin(), cmd_iv.end());
   uint64_t wall_ticks = 0, gap_ticks = 0, busy_union_ticks = 0, gap_cnt = 0;
   if (!cmd_iv.empty()) {
      uint64_t cur_s = cmd_iv[0].first, cur_e = cmd_iv[0].second;
      wall_ticks = cmd_iv.back().second > cur_s ? (cmd_iv.back().second - cur_s) : 0;
      for (size_t i = 1; i < cmd_iv.size(); i++) {
         if (cmd_iv[i].first > cur_e) {
            busy_union_ticks += (cur_e - cur_s);
            uint64_t g = cmd_iv[i].first - cur_e;
            if (g < 19200000ull) { gap_ticks += g; gap_cnt++; }
            cur_s = cmd_iv[i].first;
            cur_e = cmd_iv[i].second;
         } else if (cmd_iv[i].second > cur_e) {
            cur_e = cmd_iv[i].second;
         }
      }
      busy_union_ticks += (cur_e - cur_s);
   }
   double bf = g_wf.battle_frames > 0 ? (double)g_wf.battle_frames : 1.0;
   FILE *f = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/gpu_waterfall.log", "w");
   if (f) {
      fprintf(f, "=== PONS BATTLE GPU WATERFALL (battle_frames=%llu, slots=%u/%u, battle_submits=%llu [%.2f/fr]) ===\n",
              (unsigned long long)g_wf.battle_frames, n, g_wf.cap,
              (unsigned long long)g_wf.battle_submits, (double)g_wf.battle_submits / bf);
      fprintf(f, "WALL_SPAN_MS:   %8.2f ms/fr (total %.1f ms)\n", (wall_ticks / 19200.0) / bf, wall_ticks / 19200.0);
      fprintf(f, "CMDBUF_BUSY_MS: %8.2f ms/fr (union %.2f ms/fr)\n", (op_ticks[PONS_WF_CMDBUF] / 19200.0) / bf, (busy_union_ticks / 19200.0) / bf);
      fprintf(f, "INTER_CMD_GAP:  %8.2f ms/fr (gaps=%llu, avg=%.1f us)\n",
              (gap_ticks / 19200.0) / bf, (unsigned long long)gap_cnt, gap_cnt ? (gap_ticks / 19.2) / gap_cnt : 0.0);
      fprintf(f, "--- BUCKETS (ms/battle_frame) ---\n");
      double sum_sub = 0.0;
      for (int i = 0; i < PONS_WF_OP_COUNT; i++) {
         double ms_fr = (op_ticks[i] / 19200.0) / bf;
         double avg_us = op_cnt[i] ? (op_ticks[i] / 19.2) / op_cnt[i] : 0.0;
         if (i >= PONS_WF_RENDER_PASS) sum_sub += ms_fr;
         fprintf(f, "  %-14s %7.3f ms/fr | %7.2f calls/fr | avg=%8.1f us | cnt=%llu\n",
                 g_wf_names[i], ms_fr, (double)op_cnt[i] / bf, avg_us, (unsigned long long)op_cnt[i]);
      }
      fprintf(f, "  SUM_INSIDE_CMD %7.3f ms/fr  (unaccounted_in_cmd=%.3f ms/fr)\n",
              sum_sub, (op_ticks[PONS_WF_CMDBUF] / 19200.0) / bf - sum_sub);
      fprintf(f, "--- TOP TRANSFER DETAILS (op, fmt, WxH or size) ---\n");
      std::vector<std::pair<uint64_t, std::pair<uint64_t, uint64_t>>> dv(detail.begin(), detail.end());
      std::sort(dv.begin(), dv.end(), [](const auto &a, const auto &b){ return a.second.first > b.second.first; });
      for (size_t i = 0; i < dv.size() && i < 25; i++) {
         uint64_t k = dv[i].first;
         uint8_t op = (uint8_t)(k >> 56);
         uint32_t fmt = (uint32_t)((k >> 32) & 0xffffu);
         uint32_t tag = (uint32_t)(k & 0xffffffffu);
         double ms_fr = (dv[i].second.first / 19200.0) / bf;
         uint64_t cnt = dv[i].second.second;
         if (op == PONS_WF_COPY_BUF_CS)
            fprintf(f, "  %-12s size=%9u B       | %7.3f ms/fr | %6.2f/fr | avg=%7.1f us | cnt=%llu\n",
                    g_wf_names[op], tag, ms_fr, (double)cnt / bf, (dv[i].second.first / 19.2) / cnt, (unsigned long long)cnt);
         else
            fprintf(f, "  %-12s %4ux%-4u fmt=%3u | %7.3f ms/fr | %6.2f/fr | avg=%7.1f us | cnt=%llu\n",
                    g_wf_names[op], tag >> 16, tag & 0xffffu, fmt, ms_fr, (double)cnt / bf, (dv[i].second.first / 19.2) / cnt, (unsigned long long)cnt);
      }
      fprintf(f, "--- FS SHADERS DRAWN IN 3392x2400 c1_d0 PASSES ---\n");
      for (int i = 0; i < 32; i++) {
         if (g_wf.c1d0_name[i][0])
            fprintf(f, "  %-28s draws=%llu (%.2f/fr)\n", g_wf.c1d0_name[i],
                    (unsigned long long)g_wf.c1d0_cnt[i], (double)g_wf.c1d0_cnt[i] / bf);
      }
      fclose(f);
   }
   /* PONS v120: TU_WF_TIMELINE=1 -> per-slot Gantt (record order, last 6000
    * GPU-completed slots).  BARRIER/END_FLUSH tag = tu_cmd_flush_bits mask. */
   {
      static int s_wf_tl = -1;
      if (__builtin_expect(s_wf_tl < 0, 0)) {
         const char *tv = getenv("TU_WF_TIMELINE");
         s_wf_tl = (tv && tv[0] == '1') ? 1 : 0;
      }
      if (s_wf_tl && n > 0) {
         FILE *tf = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/gpu_waterfall_timeline.tsv", "w");
         if (tf) {
            fprintf(tf, "type\tidx\tt0\tt1\tdur_us\ttag\taux\n");
            uint32_t start = (n > 6000u) ? (n - 6000u) : 0u;
            for (uint32_t i = start; i < n; i++) {
               uint64_t t0 = __atomic_load_n(&g_wf.ts[2u * i], __ATOMIC_RELAXED);
               uint64_t t1 = __atomic_load_n(&g_wf.ts[2u * i + 1u], __ATOMIC_RELAXED);
               if (!t0 || !t1 || t1 < t0 || (t1 - t0) > 19200000ull * 2ull) continue;
               uint8_t op = g_wf.meta[i].op;
               if (op >= PONS_WF_OP_COUNT) continue;
               fprintf(tf, "%s\t%u\t%llu\t%llu\t%.2f\t0x%08x\t0x%08x\n",
                       g_wf_names[op], i, (unsigned long long)t0, (unsigned long long)t1,
                       (double)(t1 - t0) / 19.2, g_wf.meta[i].tag, g_wf.meta[i].aux);
            }
            fclose(tf);
         }
      }
   }
   pthread_mutex_unlock(&g_wf.mtx);
}

void pons_wf_note_submit(void) {
   if (!pons_wf_enabled() || !g_wf.in_battle) return;
   uint64_t c = __sync_add_and_fetch(&g_wf.battle_submits, 1);
   if ((c & 127u) == 0u)
      pons_wf_dump();
}

bool pons_wf_alloc(struct tu_device *dev, enum pons_wf_op op, uint32_t tag, uint32_t aux,
                   uint64_t *out_iova0, uint64_t *out_iova1) {
   if (!pons_wf_enabled() || !g_wf.in_battle) return false;
   pthread_mutex_lock(&g_wf.mtx);
   if (!g_wf.bo) {
      if (tu_bo_init_new(dev, NULL, &g_wf.bo, (uint64_t)g_wf.cap * 16ull, TU_BO_ALLOC_NO_FLAGS, "pons_wf") == VK_SUCCESS &&
          tu_bo_map(dev, g_wf.bo, NULL) == VK_SUCCESS) {
         g_wf.ts = (uint64_t *)g_wf.bo->map;
         memset(g_wf.ts, 0, (size_t)g_wf.cap * 16u);
         g_wf.meta = (PonsWfMeta *)calloc(g_wf.cap, sizeof(PonsWfMeta));
         atexit(pons_wf_dump);
      } else {
         g_wf.enabled = 0;
         pthread_mutex_unlock(&g_wf.mtx);
         return false;
      }
   }
   if (g_wf.cursor >= g_wf.cap) {
      pthread_mutex_unlock(&g_wf.mtx);
      return false;
   }
   uint32_t slot = g_wf.cursor++;
   g_wf.meta[slot].op = (uint8_t)op;
   g_wf.meta[slot].tag = tag;
   g_wf.meta[slot].aux = aux;
   *out_iova0 = g_wf.bo->iova + (uint64_t)slot * 16ull;
   *out_iova1 = g_wf.bo->iova + (uint64_t)slot * 16ull + 8ull;
   pthread_mutex_unlock(&g_wf.mtx);
   return true;
}


/* PONS v120: TU_CCHE_VIA_UCHE (default 0 = upstream behaviour).
 * Gantt v118: CS->CS gaps behind a CCHE-only barrier (flush 0x2140, emitted as
 * WFI + CP_CCHE_INVALIDATE) cost 7.7-14 us each (~58/frame, 0.53 ms/frame),
 * the same CS->CS transition without barrier 0.6-0.9 us, and RP->CS gaps whose
 * barrier invalidates via the CACHE_INVALIDATE event (0x216a) 2.2-3.2 us.
 * 1 = use CACHE_INVALIDATE (UCHE, which also invalidates CCHE - an assumption
 *     upstream already makes below) for flushes emitted into cmd->cs;
 * 2 = also for in-renderpass (draw_cs) flushes.
 */
static inline int
pons_cche_via_uche_mode(void)
{
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_CCHE_VIA_UCHE");
      s_v = (e && e[0] >= '0' && e[0] <= '2') ? (e[0] - '0') : 0;
   }
   return s_v;
}

template <chip CHIP>
static void
tu6_emit_flushes(struct tu_cmd_buffer *cmd_buffer,
                 struct tu_cs *cs,
                 struct tu_cache_state *cache)
{
   BITMASK_ENUM(tu_cmd_flush_bits) flushes = cache->flush_bits;
   cache->flush_bits = 0;
   pons_ba_record((uint32_t)flushes);
   uint64_t wf_fl_iova0 = 0, wf_fl_iova1 = 0;
   bool wf_fl_timed = false;
   if (__builtin_expect(pons_wf_enabled(), 0) && flushes && cs == &cmd_buffer->cs &&
       !cmd_buffer->state.wf_in_rp) {
      enum pons_wf_op wop = cmd_buffer->state.wf_in_end_flush ? PONS_WF_END_FLUSH : PONS_WF_BARRIER;
      if (pons_wf_alloc(cmd_buffer->device, wop, (uint32_t)flushes, 0, &wf_fl_iova0, &wf_fl_iova1)) {
         cs->reg_to_mem(wf_fl_iova0, CP_ALWAYS_ON_COUNTER(CHIP));
         wf_fl_timed = true;
      }
   }

   if (TU_DEBUG(FLUSHALL))
      flushes |= TU_CMD_FLAG_ALL_CLEAN | TU_CMD_FLAG_ALL_INVALIDATE;

   if (TU_DEBUG(SYNCDRAW))
      flushes |= TU_CMD_FLAG_WAIT_MEM_WRITES |
                 TU_CMD_FLAG_WAIT_FOR_IDLE |
                 TU_CMD_FLAG_WAIT_FOR_ME;

   /* Experiments show that invalidating CCU while it still has data in it
    * doesn't work, so make sure to always flush before invalidating in case
    * any data remains that hasn't yet been made available through a barrier.
    * However it does seem to work for UCHE.
    */
   if (flushes & (TU_CMD_FLAG_CCU_CLEAN_COLOR |
                  TU_CMD_FLAG_CCU_INVALIDATE_COLOR)) {
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_CLEAN_COLOR);
      if (cs == &cmd_buffer->cs) {
         cmd_buffer->state.transfer_ccu_dirty = false;
         cmd_buffer->state.buf_transfer_ccu_dirty = false;
      }
   }
   if (flushes & (TU_CMD_FLAG_CCU_CLEAN_DEPTH |
                  TU_CMD_FLAG_CCU_INVALIDATE_DEPTH))
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_CLEAN_DEPTH);
   if (flushes & TU_CMD_FLAG_CCU_INVALIDATE_COLOR)
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_INVALIDATE_COLOR);
   if (flushes & TU_CMD_FLAG_CCU_INVALIDATE_DEPTH)
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_INVALIDATE_DEPTH);
   if (flushes & TU_CMD_FLAG_CACHE_CLEAN) {
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CACHE_CLEAN);
      if (cs == &cmd_buffer->cs)
         cmd_buffer->state.cs_buf_uche_dirty = false;
   }
   if (flushes & TU_CMD_FLAG_CACHE_INVALIDATE)
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CACHE_INVALIDATE);
   if (flushes & TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE) {
      if (CHIP < A8XX) {
         tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
               .cs_bindless = CHIP == A6XX ? 0x1f : 0xff,
               .gfx_bindless = CHIP == A6XX ? 0x1f : 0xff,
         ));
      }
      tu_cs_emit_regs(cs, A6XX_SP_CS_BINDLESS_INVALIDATE(1));
      tu_cs_emit_regs(cs, A6XX_SP_GFX_BINDLESS_INVALIDATE(1));
   }

   /* SUBPASS_SLICE_FENCE is a weaker version of:
    * - CACHE_INVALIDATE (only invalidate UCHE GMEM aperture)
    * - WAIT_FOR_IDLE (only make FS executions within a slice wait for RB done)
    * We split the functionality in two flags. For each flag, if we already
    * needed the stronger flush/wait, we can ignore it.
    */
   bool emit_cache_invalidate_gmem =
      (flushes & TU_CMD_FLAG_CACHE_INVALIDATE_GMEM) &&
      !(flushes & TU_CMD_FLAG_CACHE_INVALIDATE);
   bool emit_subpass_slice_wait =
       (flushes & TU_CMD_FLAG_SUBPASS_SLICE_FENCE) &&
        !(flushes & TU_CMD_FLAG_WAIT_FOR_IDLE);
   bool emit_subpass_slice_fence =
      emit_cache_invalidate_gmem || emit_subpass_slice_wait;

   if (CHIP >= A7XX && (flushes & TU_CMD_FLAG_BLIT_CACHE_CLEAN) &&
       /* On newer HW SUBPASS_FENCE implicitly waits for resolve events to
        * finish, so we don't need this if we're emitting it.
        */
       (!emit_subpass_slice_fence ||
         !cmd_buffer->device->physical_device->info->props.subpass_fence_cleans_resolve))
      /* On A7XX, blit cache flushes are required to ensure blit writes are visible
       * via UCHE. This isn't necessary on A6XX, all writes should be visible implictly.
       */
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CCU_CLEAN_BLIT_CACHE);
   bool pons_emitted_cche_wfi = false;
   if (CHIP >= A8XX && (flushes & TU_CMD_FLAG_CCHE_INVALIDATE) &&
       !(flushes & TU_CMD_FLAG_CACHE_INVALIDATE) &&
       __builtin_expect(pons_cche_via_uche_mode() != 0, 0) &&
       (pons_cche_via_uche_mode() >= 2 || cs == &cmd_buffer->cs)) {
      /* PONS v120: pipelined CACHE_INVALIDATE (UCHE+CCHE) instead of
       * WFI + CP_CCHE_INVALIDATE.  It is ordered after all prior work by the
       * pipeline, and we force the WFI after it (upstream emitted exactly one
       * WFI on this path too, just before the CP packet), so later reads are
       * ordered at least as strongly as before.  Marking CACHE_INVALIDATE in
       * the local mask suppresses the CP_CCHE_INVALIDATE block below.
       */
      tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CACHE_INVALIDATE);
      flushes |= TU_CMD_FLAG_CACHE_INVALIDATE | TU_CMD_FLAG_WAIT_FOR_IDLE;
   }
   if (CHIP >= A7XX && (flushes & TU_CMD_FLAG_CCHE_INVALIDATE) &&
       /* Invalidating UCHE seems to also invalidate CCHE */
       !(flushes & TU_CMD_FLAG_CACHE_INVALIDATE)) {
      /* CP_CCHE_INVALIDATE is just a plain register write underneath, so
       * it needs WFI before it, in order to invalidate at the right point.
       */
      tu_cs_emit_wfi(cs);
      tu_cs_emit_pkt7(cs, CP_CCHE_INVALIDATE, 0);
      pons_emitted_cche_wfi = true;
   }
   if (CHIP == A7XX && (flushes & TU_CMD_FLAG_RTU_INVALIDATE) &&
       FD_QUIRK(cmd_buffer->device->physical_device->info, QCTDD10497382_rt_workaround))
      tu_emit_rt_workaround<CHIP>(cmd_buffer, cs);
   if (flushes & TU_CMD_FLAG_WAIT_MEM_WRITES)
      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   if (emit_subpass_slice_fence) {
      /* Emit the stronger flushes in sysmem mode. We need this from
       * experimentation.
       */
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                             CP_COND_REG_EXEC_0_SYSMEM);
      if (emit_cache_invalidate_gmem)
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_CACHE_INVALIDATE);
      if (emit_subpass_slice_wait)
         tu_cs_emit_wfi(cs);
      tu_cond_exec_end(cs);

      if (CHIP >= A8XX) {
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_LABEL);
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_SUBPASS_SLICE_FENCE);
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_LABEL);
      } else {
         tu_emit_event_write<CHIP>(cmd_buffer, cs, FD_SUBPASS_FENCE);
      }
   }
   if (flushes & TU_CMD_FLAG_WAIT_FOR_IDLE) {
      static int s_no_dwfi = -1;
      if (s_no_dwfi < 0) {
         const char *v = getenv("TU_CCHE_NO_DOUBLE_WFI");
         s_no_dwfi = (v && v[0] == '0') ? 0 : 1;
      }
      bool skip_dwfi = s_no_dwfi && pons_emitted_cche_wfi &&
         !emit_subpass_slice_fence &&
         !(flushes & TU_CMD_FLAG_WAIT_MEM_WRITES) &&
         !(CHIP == A7XX && (flushes & TU_CMD_FLAG_RTU_INVALIDATE));
      if (!skip_dwfi)
         tu_cs_emit_wfi(cs);
   }
   if (flushes & TU_CMD_FLAG_WAIT_FOR_ME)
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   if (__builtin_expect(wf_fl_timed, 0)) {
      tu_cs_emit_wfi(cs);
      cs->reg_to_mem(wf_fl_iova1, CP_ALWAYS_ON_COUNTER(CHIP));
   }
}

static void
tu7_write_onchip_val(struct tu_cs *cs, enum tu_onchip_addr addr,
                     uint32_t val)
{
   tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
   tu_cs_emit(cs, CP_EVENT_WRITE7_0_WRITE_DST(EV_DST_ONCHIP) |
                  CP_EVENT_WRITE7_0_WRITE_SRC(EV_WRITE_USER_32B) |
                  CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                  CP_EVENT_WRITE7_0_WRITE_ENABLED);
   tu_cs_emit_qw(cs, addr);
   tu_cs_emit(cs, val);
}

static void
tu_add_cb_barrier_info(struct tu_cmd_buffer *cmd_buffer)
{
   /* Future concurrent binning cannot happen earlier than the barrier,
    * so we won't need to patch previous patchpoints. Pop them now.
    */
   uint32_t size = util_dynarray_num_elements(&cmd_buffer->cb_control_points,
                                              struct tu_cb_control_point);
   for (int32_t idx = size - 1; idx >= 0; idx--) {
      struct tu_cb_control_point *info = util_dynarray_element(
         &cmd_buffer->cb_control_points, struct tu_cb_control_point, idx);
      if (info->type == TU_CB_CONTROL_TYPE_CB_ENABLED) {
         break;
      }
      static_cast<void>(util_dynarray_pop(&cmd_buffer->cb_control_points,
                               struct tu_cb_control_point));
   }

   struct tu_cb_control_point barrier_info = {
      .type = TU_CB_CONTROL_TYPE_BARRIER,
   };
   util_dynarray_append(&cmd_buffer->cb_control_points, barrier_info);
}

void
tu7_set_thread_br_patchpoint(struct tu_cmd_buffer *cmd,
                             struct tu_cs *cs,
                             bool force_disable_cb)
{
   tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);

   if (!force_disable_cb) {
      struct tu_cb_control_point info = {
         .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
         .patchpoint = cs->cur,
         .patch_value = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR),
         .original_value = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                           CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE,
      };
      util_dynarray_append(&cmd->cb_control_points, info);
   }

   tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                     CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
}

void
tu7_set_thread_both_patchpoint(struct tu_cmd_buffer *cmd,
                               struct tu_cs *cs)
{
   tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);

   struct tu_cb_control_point info = {
      .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
      .patchpoint = cs->cur,
      .patch_value = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH),
      .original_value = CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                        CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE,
   };
   util_dynarray_append(&cmd->cb_control_points, info);

   tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                     CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
}

/* "Normal" cache flushes outside the renderpass, that don't require any special handling */
template <chip CHIP>
void
tu_emit_cache_flush(struct tu_cmd_buffer *cmd_buffer)
{
   struct tu_cs *cs = &cmd_buffer->cs;
   struct tu_cache_state *cache = &cmd_buffer->state.cache;
   BITMASK_ENUM(tu_cmd_flush_bits) flushes = cache->flush_bits;

   tu6_emit_flushes<CHIP>(cmd_buffer, cs, cache);

   if ((flushes & TU_CMD_FLAG_WAIT_FOR_BR) && CHIP >= A7XX &&
       !(cmd_buffer->state.pass && cmd_buffer->state.renderpass_cb_disabled) &&
       cmd_buffer->device->instance->drirc.perf.allow_concurrent_binning) {
      trace_start_concurrent_binning_barrier(&cmd_buffer->trace, cs, cmd_buffer);

      /* Wait-for-BR when repeated a lot of times per frame can add up
       * and tank performance.
       */
      struct tu_cs_patchable_state cb_state = tu_cs_patchable_start(cs, 64);

      tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
      tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH));

      tu_cs_emit_pkt7(cs, CP_MODIFY_TIMESTAMP, 1);
      tu_cs_emit(cs, CP_MODIFY_TIMESTAMP_0_ADD(1) |
                     CP_MODIFY_TIMESTAMP_0_OP(MODIFY_TIMESTAMP_ADD_LOCAL));

      tu7_thread_control(cs, CP_SET_THREAD_BV);

      tu7_write_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      tu7_thread_control(cs, CP_SET_THREAD_BR);

      /* Wait for the previous WAIT_FOR_BR to execute on BV and reset the wait
       * value.
       */
      tu7_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      /* Signal the wait value. */
      tu7_write_onchip_val(cs, TU_ONCHIP_BARRIER, 1);

      tu7_thread_control(cs, CP_SET_THREAD_BV);

      /* Wait for the value. Note that we must use CP_WAIT_REG_MEM due to a
       * firmware bug which makes CP_WAIT_TIMESTAMP on BV deadlock with
       * preemption when BV waits for BR. Without this bug the whole thing
       * would be much, much simpler.
       */
      tu7_wait_onchip_val(cs, TU_ONCHIP_BARRIER, 1);

      /* Reset the wait value. */
      tu7_write_onchip_val(cs, TU_ONCHIP_BARRIER, 0);

      /* Resetting the wait value happens asynchronously (since it's an
       * EVENT_WRITE), but waiting for it happens synchronously. We need to
       * prevent BV from racing ahead to the next wait before it's reset.
       */
      tu7_wait_onchip_val(cs, TU_ONCHIP_BARRIER, 0);

      tu7_thread_control(cs, CP_SET_THREAD_BR);

      tu_cs_patchable_end(cs, false, &cb_state);

      tu_add_cb_barrier_info(cmd_buffer);

      struct tu_cb_control_point cb_patch = {
         .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
         .patchpoint = cb_state.nop_header,
         .patch_value = cb_state.enable_patch,
         .original_value = cb_state.disable_patch,
      };
      util_dynarray_append(&cmd_buffer->cb_control_points, cb_patch);

      trace_end_concurrent_binning_barrier(&cmd_buffer->trace, cs);
   }
}
TU_GENX(tu_emit_cache_flush);

/* Renderpass cache flushes inside the draw_cs */
template <chip CHIP>
void
tu_emit_cache_flush_renderpass(struct tu_cmd_buffer *cmd_buffer)
{
   if (!cmd_buffer->state.renderpass_cache.flush_bits &&
       likely(!tu_env.debug))
      return;

   struct tu_cs *cs = &cmd_buffer->draw_cs;
   struct tu_cache_state *cache = &cmd_buffer->state.renderpass_cache;

   if (cache->flush_bits & TU_CMD_FLAG_BLIT_CACHE_CLEAN) {
      cmd_buffer->state.blit_cache_cleaned = true;
   }
   tu6_emit_flushes<CHIP>(cmd_buffer, cs, cache);
}
TU_GENX(tu_emit_cache_flush_renderpass);

template <chip CHIP>
static void
emit_vpc_attr_buf(struct tu_cs *cs, struct tu_device *dev, bool gmem)
{
   if (!dev->physical_device->info->props.has_gmem_vpc_attr_buf)
      return;

   tu_crb crb(cs, 9);

   const struct fd6_gmem_config *cfg = gmem ?
      &dev->physical_device->config_gmem :
      &dev->physical_device->config_sysmem;

   crb.add(VPC_ATTR_BUF_GMEM_SIZE(CHIP, cfg->vpc_attr_buf_size));
   crb.add(VPC_ATTR_BUF_GMEM_BASE(CHIP, cfg->vpc_attr_buf_offset));
   crb.add(PC_ATTR_BUF_GMEM_SIZE(CHIP, cfg->vpc_attr_buf_size));

   if (CHIP >= A8XX) {
      crb.add(VPC_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_pos_buf_size));
      crb.add(VPC_POS_BUF_GMEM_BASE(CHIP, cfg->vpc_pos_buf_offset));
      crb.add(PC_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_pos_buf_size));
      crb.add(VPC_BV_POS_BUF_GMEM_BASE(CHIP, cfg->vpc_bv_pos_buf_offset));
      crb.add(VPC_BV_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_bv_pos_buf_size));
      crb.add(PC_BV_POS_BUF_GMEM_SIZE(CHIP, cfg->vpc_bv_pos_buf_size));
   }
}

template <chip CHIP>
static void
emit_rb_ccu_cntl(struct tu_cs *cs, struct tu_device *dev, bool gmem)
{
   /* The CCUs are a cache that allocates memory from GMEM while facilitating
    * framebuffer caching for sysmem rendering. The CCU is split into two parts,
    * one for color and one for depth. The size and offset of these in GMEM can
    * be configured separately.
    *
    * The most common configuration for the CCU is to occupy as much as possible
    * of GMEM (CACHE_SIZE_FULL) during sysmem rendering as GMEM is unused. On
    * the other hand, when rendering to GMEM, the CCUs can be left enabled at
    * any configuration as they don't interfere with GMEM rendering and only
    * overwrite GMEM when sysmem operations are performed.
    *
    * The vast majority of GMEM rendering doesn't need any sysmem operations
    * but there are some cases where it is required. For example:
    * - Framebuffer isn't aligned to the tile size;
    * - Certain MSAA resolves;
    * - Custom shader resolves with color/depth outputs.
    *
    * To correctly handle these cases, we need to be able to switch between
    * sysmem and GMEM rendering. We do this by allocating a carveout at the
    * end of GMEM for the color CCU or color + depth CCU. The GMEM size
    * available to the GMEM layout calculations is adjusted accordingly.
    */
   const struct fd6_gmem_config *cfg = gmem ?
      &dev->physical_device->config_gmem :
      &dev->physical_device->config_sysmem;

   uint32_t color_offset = cfg->color_ccu_offset;
   uint32_t color_offset_hi = color_offset >> 21;
   color_offset &= 0x1fffff;

   uint32_t depth_offset = cfg->depth_ccu_offset;
   uint32_t depth_offset_hi = depth_offset >> 21;
   depth_offset &= 0x1fffff;

   enum a6xx_ccu_cache_size color_cache_size = !gmem ? CCU_CACHE_SIZE_FULL : !gmem ? CCU_CACHE_SIZE_FULL :
      static_cast<a6xx_ccu_cache_size>(dev->physical_device->info->props.gmem_ccu_color_cache_fraction);

   if (CHIP == A8XX) {
      tu_cs_emit_regs(cs, RB_CCU_CACHE_CNTL(CHIP,
         .depth_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->depth_cache_fraction),
         .depth_offset = cfg->depth_ccu_offset,
         .color_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->color_cache_fraction),
         .color_offset = cfg->color_ccu_offset,
      ));
   } else if (CHIP == A7XX) {
      tu_cs_emit_regs(cs, RB_CCU_CACHE_CNTL(CHIP,
         .depth_offset_hi = depth_offset_hi,
         .color_offset_hi = color_offset_hi,
         .depth_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->depth_cache_fraction),
         .depth_offset = depth_offset,
         .color_cache_size = color_cache_size,
         .color_offset = color_offset
      ));
   } else if (CHIP == A6XX) {
      tu_cs_emit_regs(cs, RB_CCU_CNTL(CHIP,
         .gmem_fast_clear_disable =
            !dev->physical_device->info->props.has_gmem_fast_clear,
         .concurrent_resolve =
            dev->physical_device->info->props.concurrent_resolve,
         .depth_offset_hi = depth_offset_hi,
         .color_offset_hi = color_offset_hi,
         .depth_cache_size = static_cast<enum a6xx_ccu_cache_size>(cfg->depth_cache_fraction),
         .depth_offset = depth_offset,
         .color_cache_size = color_cache_size,
         .color_offset = color_offset
      ));
   }
}

/* Cache flushes for things that use the color/depth read/write path (i.e.
 * blits and draws). This deals with changing CCU state as well as the usual
 * cache flushing.
 */
template <chip CHIP>
void
tu_emit_cache_flush_ccu(struct tu_cmd_buffer *cmd_buffer,
                        struct tu_cs *cs,
                        enum tu_cmd_ccu_state ccu_state)
{
   assert(ccu_state != TU_CMD_CCU_UNKNOWN);
   /* It's unsafe to flush inside condition because we clear flush_bits */
   assert(!cs->cond_stack_depth);

   /* Changing CCU state must involve invalidating the CCU. In sysmem mode,
    * the CCU may also contain data that we haven't flushed out yet, so we
    * also need to flush. Also, in order to program RB_CCU_CNTL, we need to
    * emit a WFI as it isn't pipelined.
    *
    * Note: On A7XX, with the introduction of RB_CCU_CACHE_CNTL, we no longer need
    * to emit a WFI when changing a subset of CCU state.
    */
   if (ccu_state != cmd_buffer->state.ccu_state) {
      if (cmd_buffer->state.ccu_state != TU_CMD_CCU_GMEM) {
         cmd_buffer->state.cache.flush_bits |=
            TU_CMD_FLAG_CCU_CLEAN_COLOR |
            TU_CMD_FLAG_CCU_CLEAN_DEPTH;
         cmd_buffer->state.cache.pending_flush_bits &= ~(
            TU_CMD_FLAG_CCU_CLEAN_COLOR |
            TU_CMD_FLAG_CCU_CLEAN_DEPTH);
      }
      cmd_buffer->state.cache.flush_bits |=
         TU_CMD_FLAG_CCU_INVALIDATE_COLOR |
         TU_CMD_FLAG_CCU_INVALIDATE_DEPTH |
         (CHIP == A6XX ? TU_CMD_FLAG_WAIT_FOR_IDLE : 0);
      cmd_buffer->state.cache.pending_flush_bits &= ~(
         TU_CMD_FLAG_CCU_INVALIDATE_COLOR |
         TU_CMD_FLAG_CCU_INVALIDATE_DEPTH |
         (CHIP == A6XX ? TU_CMD_FLAG_WAIT_FOR_IDLE : 0));
   }

   tu_emit_cache_flush<CHIP>(cmd_buffer);

   if (ccu_state != cmd_buffer->state.ccu_state) {
      emit_rb_ccu_cntl<CHIP>(cs, cmd_buffer->device,
                             ccu_state == TU_CMD_CCU_GMEM);
      if (cmd_buffer->device->physical_device->info->props.has_gmem_vpc_attr_buf) {
         tu7_thread_control(cs, CP_SET_THREAD_BOTH);

         emit_vpc_attr_buf<CHIP>(cs, cmd_buffer->device,
                                 ccu_state == TU_CMD_CCU_GMEM);

         tu7_set_thread_br_patchpoint(cmd_buffer, cs, false);
      }
      cmd_buffer->state.ccu_state = ccu_state;
   }
}
TU_GENX(tu_emit_cache_flush_ccu);

template <chip CHIP>
static void
tu6_emit_zs(struct tu_cmd_buffer *cmd,
            const struct tu_subpass *subpass,
            struct tu_cs *cs)
{
   const uint32_t a = subpass->depth_stencil_attachment.attachment;
   if (a == VK_ATTACHMENT_UNUSED) {
      tu_cs_emit_regs(cs,
                      RB_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE),
                      A6XX_RB_DEPTH_BUFFER_PITCH(0),
                      A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(0),
                      A6XX_RB_DEPTH_BUFFER_BASE(0),
                      A6XX_RB_DEPTH_GMEM_BASE(0));

      tu_cs_emit_regs(cs,
                      GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = DEPTH6_NONE));

      tu_cs_emit_regs(cs, RB_STENCIL_BUFFER_INFO(CHIP, 0));

      return;
   }

   const struct tu_image_view *iview = cmd->state.attachments[a];
   const struct tu_render_pass_attachment *attachment =
      &cmd->state.pass->attachments[a];
   enum a6xx_depth_format fmt = tu6_pipe2depth(attachment->format);
   const struct fdl6_view *depth_fdl_view = tu_image_view_fdl_view(iview, false);
   const struct fdl6_view *stencil_fdl_view = tu_image_view_fdl_view(iview, true);

   tu_cs_emit_regs(cs,
      RB_DEPTH_BUFFER_INFO(CHIP,
         .depth_format = fmt,
         .tilemode = TILE6_3,
         .losslesscompen = depth_fdl_view->ubwc_enabled,
      ),
      A6XX_RB_DEPTH_BUFFER_PITCH(depth_fdl_view->pitch),
      A6XX_RB_DEPTH_BUFFER_ARRAY_PITCH(depth_fdl_view->layer_size),
      A6XX_RB_DEPTH_BUFFER_BASE(tu_layer_address(depth_fdl_view, 0)),
      A6XX_RB_DEPTH_GMEM_BASE(
         tu_attachment_gmem_offset(cmd, attachment, 0)
      ),
   );

   tu_cs_emit_regs(cs, GRAS_SU_DEPTH_BUFFER_INFO(CHIP, .depth_format = fmt));

   tu_cs_emit_pkt4(cs, REG_A6XX_RB_DEPTH_FLAG_BUFFER_BASE, 3);
   tu_cs_image_flag_ref(cs, depth_fdl_view, 0);

   if (attachment->format == VK_FORMAT_D32_SFLOAT_S8_UINT ||
       attachment->format == VK_FORMAT_S8_UINT) {
      unsigned stencil_gmem_offset;
      if (attachment->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         stencil_gmem_offset = tu_attachment_gmem_offset_stencil(cmd, attachment, 0);
      } else {
         stencil_gmem_offset = tu_attachment_gmem_offset(cmd, attachment, 0);
      }

      tu_cs_emit_regs(cs,
         RB_STENCIL_BUFFER_INFO(CHIP,
            .separate_stencil = true,
            .tilemode = TILE6_3,
         ),
         A6XX_RB_STENCIL_BUFFER_PITCH(stencil_fdl_view->pitch),
         A6XX_RB_STENCIL_BUFFER_ARRAY_PITCH(stencil_fdl_view->layer_size),
         A6XX_RB_STENCIL_BUFFER_BASE(tu_layer_address(stencil_fdl_view, 0)),
         A6XX_RB_STENCIL_GMEM_BASE(stencil_gmem_offset),
      );
   } else {
      tu_cs_emit_regs(cs,
                     RB_STENCIL_BUFFER_INFO(CHIP, 0));
   }
}

template <chip CHIP>
static void
tu6_emit_mrt(struct tu_cmd_buffer *cmd,
             const struct tu_subpass *subpass,
             struct tu_cs *cs)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;

   enum a6xx_format mrt0_format = FMT6_NONE;

   {
   tu_crb crb = cs->crb(10 * MAX_RTS + 6);

   uint32_t written = 0;
   for (uint32_t i = 0; i < subpass->color_count; ++i) {
      uint32_t a = subpass->color_attachments[i].attachment;
      unsigned remapped = cmd->vk.dynamic_graphics_state.cal.color_map[i];
      if (a == VK_ATTACHMENT_UNUSED ||
          remapped == MESA_VK_ATTACHMENT_UNUSED)
         continue;

      const struct tu_image_view *iview = cmd->state.attachments[a];

      crb.add(RB_MRT_BUF_INFO(CHIP, remapped,
                              .dword = iview->view.RB_MRT_BUF_INFO));
      crb.add(A6XX_RB_MRT_PITCH(remapped, iview->view.pitch));
      crb.add(A6XX_RB_MRT_ARRAY_PITCH(remapped, iview->view.layer_size));
      crb.add(A6XX_RB_MRT_BASE(remapped,
                               .qword = tu_layer_address(&iview->view, 0)));
      crb.add(A6XX_RB_MRT_BASE_GMEM(
         remapped, tu_attachment_gmem_offset(
                      cmd, &cmd->state.pass->attachments[a], 0)));
      crb.add(
         A6XX_SP_PS_MRT_REG(remapped, .dword = iview->view.SP_PS_MRT_REG));
      crb.add(A6XX_RB_COLOR_FLAG_BUFFER_ADDR(
         remapped, .qword = tu_layer_flag_address(&iview->view, 0)));
      crb.add(A6XX_RB_COLOR_FLAG_BUFFER_PITCH(
         remapped, .dword = iview->view.FLAG_BUFFER_PITCH));

      if (remapped == 0)
         mrt0_format = static_cast<enum a6xx_format>(iview->view.SP_PS_MRT_REG & 0xff);

      written |= 1u << remapped;
   }

   u_foreach_bit (i, ~written) {
      if (i >= MAX_RTS)
         break;

      /* From the VkPipelineRenderingCreateInfo definition:
       *
       *    Valid formats indicate that an attachment can be used - but it
       *    is still valid to set the attachment to NULL when beginning
       *    rendering.
       *
       * This means that with dynamic rendering, pipelines may write to
       * some attachments that are UNUSED here. Setting the format to 0
       * here should prevent them from writing to anything. This also seems
       * to also be required for alpha-to-coverage which can use the alpha
       * value for an otherwise-unused attachment.
       *
       * With VK_EXT_dynamic_rendering_unused_attachments, pipelines may also
       * write to attachments beyond those that exist in the render pass, so
       * we have all attachments not written up to MAX_RTS.
       */
      crb.add(RB_MRT_BUF_INFO(CHIP, i));
      crb.add(A6XX_RB_MRT_PITCH(i));
      crb.add(A6XX_RB_MRT_ARRAY_PITCH(i));
      crb.add(A6XX_RB_MRT_BASE(i));
      crb.add(A6XX_RB_MRT_BASE_GMEM(i));
      crb.add(A6XX_SP_PS_MRT_REG(i, .dword = 0));
   }

   crb.add(GRAS_LRZ_MRT_BUFFER_INFO_0(CHIP, .color_format = mrt0_format));

   const bool dither = subpass->legacy_dithering_enabled;
   const uint32_t dither_cntl =
      A6XX_RB_DITHER_CNTL(
            .dither_mode_mrt0 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt1 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt2 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt3 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt4 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt5 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt6 = dither ? DITHER_ALWAYS : DITHER_DISABLE,
            .dither_mode_mrt7 = dither ? DITHER_ALWAYS : DITHER_DISABLE, )
         .value;
   crb.add(A6XX_RB_DITHER_CNTL(.dword = dither_cntl));
   if (CHIP >= A7XX) {
      crb.add(SP_DITHER_CNTL(CHIP, .dword = dither_cntl));
   }

   crb.add(A6XX_RB_SRGB_CNTL(.dword = subpass->srgb_cntl));
   crb.add(A6XX_SP_SRGB_CNTL(.dword = subpass->srgb_cntl));
   unsigned layers = MAX2(fb->layers, util_logbase2(subpass->multiview_mask) + 1);
   crb.add(GRAS_CL_ARRAY_SIZE(CHIP, layers - 1));
   }

   /* PONS v131 C5: emit a patchable 9-reg SYSMEM MRT0 block in draw_cs so that
    * if cs.0cdb6e2c immediately follows with src == att0, we can redirect MRT0
    * directly to cs.0cdb6e2c's dst mip 0 in-place (and restore on any later
    * reader of att0).  Zero packets when TU_FUSE_SSR_COPY is unset. */
   if (__builtin_expect(pons_c5_mode() != 0, 0) &&
       cmd->pons_c5.cur_cand && !cmd->pons_c5.in_g2 &&
       subpass->color_count == 1 &&
       subpass->color_attachments[0].attachment != VK_ATTACHMENT_UNUSED &&
       cmd->vk.dynamic_graphics_state.cal.color_map[0] == 0) {
      const uint32_t a = subpass->color_attachments[0].attachment;
      const struct tu_image_view *iview = cmd->state.attachments[a];
      if (iview && iview->view.base_addr == cmd->pons_c5.cur_va) {
         const uint64_t baddr = tu_layer_address(&iview->view, 0);
         const uint64_t faddr = tu_layer_flag_address(&iview->view, 0);
         tu_cs_reserve(cs, 20);
         uint32_t *base = cs->cur;
         {
            tu_crb pcrb = cs->crb(9);
            pcrb.add(RB_MRT_BUF_INFO(CHIP, 0, .dword = iview->view.RB_MRT_BUF_INFO));
            pcrb.add(A6XX_RB_MRT_PITCH(0, iview->view.pitch));
            pcrb.add(A6XX_RB_MRT_ARRAY_PITCH(0, iview->view.layer_size));
            pcrb.add(A6XX_RB_MRT_BASE(0, .qword = baddr));
            pcrb.add(A6XX_SP_PS_MRT_REG(0, .dword = iview->view.SP_PS_MRT_REG));
            pcrb.add(A6XX_RB_COLOR_FLAG_BUFFER_ADDR(0, .qword = faddr));
            pcrb.add(A6XX_RB_COLOR_FLAG_BUFFER_PITCH(0, .dword = iview->view.FLAG_BUFFER_PITCH));
         }
         /* Verify CP_CONTEXT_REG_BUNCH layout: [hdr, reg0, val0, ..., reg8, val8] */
         if (cs->cur == base + 19 &&
             base[8] == (uint32_t) baddr && base[10] == (uint32_t) (baddr >> 32) &&
             base[14] == (uint32_t) faddr && base[16] == (uint32_t) (faddr >> 32)) {
            static const unsigned idx[9] = { 2, 4, 6, 8, 10, 12, 14, 16, 18 };
            for (unsigned k = 0; k < 9; k++) {
               cmd->pons_c5.mrt_ptrs[k] = &base[idx[k]];
               cmd->pons_c5.mrt_orig[k] = base[idx[k]];
            }
            cmd->pons_c5.mrt_captured = true;
         } else {
            cmd->pons_c5.mrt_captured = false;
         }
      }
   }
}

struct tu_bin_size_params {
   enum a6xx_render_mode render_mode;
   bool force_lrz_write_dis;
   enum a6xx_buffers_location buffers_location;
   enum a6xx_lrz_feedback_mask lrz_feedback_zmode_mask;
   bool force_lrz_dis;
   bool cons_vis_in_binning;
};

template <chip CHIP>
static void
tu6_emit_bin_size(struct tu_cs *cs,
                  uint32_t bin_w,
                  uint32_t bin_h,
                  struct tu_bin_size_params &&p)
{
   tu_cs_emit_regs(
      cs, GRAS_SC_BIN_CNTL(CHIP, .binw = bin_w,
                                 .binh = bin_h,
                                 .render_mode = p.render_mode,
                                 .force_lrz_write_dis = p.force_lrz_write_dis,
                                 .buffers_location = p.buffers_location,
                                 .lrz_feedback_zmode_mask = p.lrz_feedback_zmode_mask,
                                 .force_lrz_dis = p.force_lrz_dis,
                                 .cons_vis_in_binning = p.cons_vis_in_binning, ));

   tu_cs_emit_regs(cs, RB_CNTL(CHIP,
                        .binw = bin_w,
                        .binh = bin_h,
                        .render_mode = p.render_mode,
                        .force_lrz_write_dis = p.force_lrz_write_dis,
                        .buffers_location = p.buffers_location,
                        .lrz_feedback_zmode_mask = p.lrz_feedback_zmode_mask, ));

   if (CHIP >= A8XX) {
      tu_crb crb = cs->crb(13);

      crb.add(TPL1_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));
      crb.add(TPL1_A2D_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));
      crb.add(SP_BIN_SIZE(CHIP, .binw = bin_w, .binh = bin_h));

      for (int i = 0; i < 8; i++) {
         // gen8 TODO: 0x0 if !cbuf_cpp[i]
         crb.add(RB_MRT_GMEM_DIMENSION_REG(CHIP, i,
            .width = bin_w,
            .height = bin_h,
         ));
      }
      // gen8 TODO: 0x0 if !zsbuf_cpp[0]
      crb.add(RB_DEPTH_GMEM_DIMENSION(CHIP,
         .width = bin_w,
         .height = bin_h,
      ));
      // gen8 TODO: 0x0 if !(zsbuf_cpp[0] || zsbuf_cpp[1])
      crb.add(RB_STENCIL_GMEM_DIMENSION(CHIP,
         .width = bin_w,
         .height = bin_h,
      ));
   }

   /* no flag for RB_RESOLVE_CNTL_3... */
   tu_cs_emit_regs(cs, RB_RESOLVE_CNTL_3(CHIP, .binw = bin_w, .binh = bin_h));
}

template <chip CHIP>
static void
tu6_emit_render_cntl(struct tu_cmd_buffer *cmd,
                     const struct tu_subpass *subpass,
                     struct tu_cs *cs,
                     bool binning);

template <>
void
tu6_emit_render_cntl<A6XX>(struct tu_cmd_buffer *cmd,
                     const struct tu_subpass *subpass,
                     struct tu_cs *cs,
                     bool binning)
{
   /* doesn't RB_RENDER_CNTL set differently for binning pass: */
   bool no_track = !cmd->device->physical_device->info->props.has_cp_reg_write;
   uint32_t cntl = 0;
   cntl |= A6XX_RB_RENDER_CNTL_CCUSINGLECACHELINESIZE(2);
   if (binning) {
      if (no_track)
         return;
      cntl |= A6XX_RB_RENDER_CNTL_FS_DISABLE;
   } else {
      uint32_t mrts_ubwc_enable = 0;
      for (uint32_t i = 0; i < subpass->color_count; ++i) {
         uint32_t a = subpass->color_attachments[i].attachment;
         unsigned remapped = cmd->vk.dynamic_graphics_state.cal.color_map[i];
         if (a == VK_ATTACHMENT_UNUSED ||
             remapped == MESA_VK_ATTACHMENT_UNUSED)
            continue;

         const struct tu_image_view *iview = cmd->state.attachments[a];
         if (iview->view.ubwc_enabled)
            mrts_ubwc_enable |= 1 << remapped;
      }

      cntl |= A6XX_RB_RENDER_CNTL_FLAG_MRTS(mrts_ubwc_enable);

      const uint32_t a = subpass->depth_stencil_attachment.attachment;
      if (a != VK_ATTACHMENT_UNUSED) {
         const struct tu_image_view *iview = cmd->state.attachments[a];
         if (tu_image_view_fdl_view(iview, false)->ubwc_enabled)
            cntl |= A6XX_RB_RENDER_CNTL_FLAG_DEPTH;
      }

      if (no_track) {
         tu_cs_emit_pkt4(cs, RB_RENDER_CNTL(A6XX).reg, 1);
         tu_cs_emit(cs, cntl);
         return;
      }

      /* In the !binning case, we need to set RB_RENDER_CNTL in the draw_cs
       * in order to set it correctly for the different subpasses. However,
       * that means the packets we're emitting also happen during binning. So
       * we need to guard the write on !BINNING at CP execution time.
       */
      tu_cs_reserve(cs, 3 + 4);
      tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 2);
      tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                     CP_COND_REG_EXEC_0_GMEM | CP_COND_REG_EXEC_0_SYSMEM);
      tu_cs_emit(cs, RENDER_MODE_CP_COND_REG_EXEC_1_DWORDS(4));
   }

   tu_cs_emit_pkt7(cs, CP_REG_WRITE, 3);
   tu_cs_emit(cs, CP_REG_WRITE_0_TRACKER(TRACK_RENDER_CNTL));
   tu_cs_emit(cs, RB_RENDER_CNTL(A6XX).reg);
   tu_cs_emit(cs, cntl);
}

template <>
void
tu6_emit_render_cntl<A7XX>(struct tu_cmd_buffer *cmd,
                     const struct tu_subpass *subpass,
                     struct tu_cs *cs,
                     bool binning)
{
}

template <>
void
tu6_emit_render_cntl<A8XX>(struct tu_cmd_buffer *cmd,
                     const struct tu_subpass *subpass,
                     struct tu_cs *cs,
                     bool binning)
{
}

void
tu6_emit_blit_scissor(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                      unsigned view, bool align)
{
   struct tu_physical_device *phys_dev = cmd->device->physical_device;
   const VkRect2D *render_area = &cmd->state.render_areas[view];

   /* Avoid assertion fails with an empty render area at (0, 0) where the
    * subtraction below wraps around. Empty render areas should be forced to
    * the sysmem path by use_sysmem_rendering(). It's not even clear whether
    * an empty scissor here works, and the blob seems to force sysmem too as
    * it sets something wrong (non-empty) for the scissor.
    */
   if (render_area->extent.width == 0 ||
       render_area->extent.height == 0)
      return;

   uint32_t x1 = render_area->offset.x;
   uint32_t y1 = render_area->offset.y;
   uint32_t x2 = x1 + render_area->extent.width - 1;
   uint32_t y2 = y1 + render_area->extent.height - 1;

   if (align) {
      x1 = x1 & ~(phys_dev->info->gmem_align_w - 1);
      y1 = y1 & ~(phys_dev->info->gmem_align_h - 1);
      x2 = ALIGN_POT(x2 + 1, phys_dev->info->gmem_align_w) - 1;
      y2 = ALIGN_POT(y2 + 1, phys_dev->info->gmem_align_h) - 1;
   }

   tu_cs_emit_regs(cs,
                   A6XX_RB_RESOLVE_CNTL_1(.x = x1, .y = y1),
                   A6XX_RB_RESOLVE_CNTL_2(.x = x2, .y = y2));
}

template <chip CHIP>
void
tu6_emit_window_scissor(struct tu_cs *cs,
                        uint32_t x1,
                        uint32_t y1,
                        uint32_t x2,
                        uint32_t y2)
{
   tu_cs_emit_regs(cs,
                   GRAS_SC_WINDOW_SCISSOR_TL(CHIP, .x = x1, .y = y1),
                   GRAS_SC_WINDOW_SCISSOR_BR(CHIP, .x = x2, .y = y2));

   tu_cs_emit_regs(cs,
                   GRAS_A2D_SCISSOR_TL(CHIP, .x = x1, .y = y1),
                   GRAS_A2D_SCISSOR_BR(CHIP, .x = x2, .y = y2));
}
TU_GENX(tu6_emit_window_scissor);

template <chip CHIP>
void
tu6_emit_window_offset(struct tu_cs *cs, uint32_t x1, uint32_t y1)
{
   tu_crb crb = cs->crb(5);

   crb.add(A6XX_RB_WINDOW_OFFSET(.x = x1, .y = y1));
   crb.add(A6XX_RB_RESOLVE_WINDOW_OFFSET(.x = x1, .y = y1));
   crb.add(SP_WINDOW_OFFSET(CHIP, .x = x1, .y = y1));
   crb.add(A6XX_TPL1_WINDOW_OFFSET(.x = x1, .y = y1));
   if (CHIP >= A7XX) {
      crb.add(TPL1_A2D_WINDOW_OFFSET(CHIP, .x = x1, .y = y1));
   }
}

void
tu6_apply_depth_bounds_workaround(struct tu_device *device,
                                  uint32_t *rb_depth_cntl)
{
   if (!device->physical_device->info->props.depth_bounds_require_depth_test_quirk)
      return;

   /* On some GPUs it is necessary to enable z test for depth bounds test when
    * UBWC is enabled. Otherwise, the GPU would hang. FUNC_ALWAYS is required to
    * pass z test. Relevant tests:
    *  dEQP-VK.pipeline.extended_dynamic_state.two_draws_dynamic.depth_bounds_test_disable
    *  dEQP-VK.dynamic_state.ds_state.depth_bounds_1
    */
   *rb_depth_cntl |= A6XX_RB_DEPTH_CNTL_Z_TEST_ENABLE |
                     A6XX_RB_DEPTH_CNTL_ZFUNC(FUNC_ALWAYS);
}

void
tu_cs_emit_draw_state(struct tu_cs *cs, uint32_t id, struct tu_draw_state state)
{
   uint32_t enable_mask;
   switch (id) {
   case TU_DRAW_STATE_VS:
   case TU_DRAW_STATE_FS:
   case TU_DRAW_STATE_VPC:
   /* The blob seems to not enable this (DESC_SETS_LOAD) for binning, even
    * when resources would actually be used in the binning shader.
    * Presumably the overhead of prefetching the resources isn't
    * worth it.
    */
   case TU_DRAW_STATE_DESC_SETS_LOAD:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                    CP_SET_DRAW_STATE__0_SYSMEM;
      break;
   case TU_DRAW_STATE_VS_BINNING:
   case TU_DRAW_STATE_GS_BINNING:
      enable_mask = CP_SET_DRAW_STATE__0_BINNING;
      break;
   case TU_DRAW_STATE_INPUT_ATTACHMENTS_GMEM:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM;
      break;
   case TU_DRAW_STATE_PRIM_MODE_GMEM:
      /* On a7xx the prim mode is the same for gmem and sysmem, and it no
       * longer depends on dynamic state, so we reuse the gmem state for
       * everything:
       */
      if (cs->device->physical_device->info->props.has_coherent_ubwc_flag_caches) {
         enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                       CP_SET_DRAW_STATE__0_SYSMEM |
                       CP_SET_DRAW_STATE__0_BINNING;
      } else {
         enable_mask = CP_SET_DRAW_STATE__0_GMEM;
      }
      break;
   case TU_DRAW_STATE_INPUT_ATTACHMENTS_SYSMEM:
      enable_mask = CP_SET_DRAW_STATE__0_SYSMEM;
      break;
   case TU_DRAW_STATE_DYNAMIC + TU_DYNAMIC_STATE_PRIM_MODE_SYSMEM:
      if (!cs->device->physical_device->info->props.has_coherent_ubwc_flag_caches) {
         /* By also applying the state during binning we ensure that there
         * is no rotation applied, by previous A6XX_GRAS_SC_CNTL::rotation.
         */
         enable_mask =
            CP_SET_DRAW_STATE__0_SYSMEM | CP_SET_DRAW_STATE__0_BINNING;
      } else {
         static_assert(TU_DYNAMIC_STATE_PRIM_MODE_SYSMEM ==
                       TU_DYNAMIC_STATE_A7XX_FRAGMENT_SHADING_RATE);
         enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                       CP_SET_DRAW_STATE__0_SYSMEM |
                       CP_SET_DRAW_STATE__0_BINNING;
      }

      break;
   default:
      enable_mask = CP_SET_DRAW_STATE__0_GMEM |
                    CP_SET_DRAW_STATE__0_SYSMEM |
                    CP_SET_DRAW_STATE__0_BINNING;
      break;
   }

   STATIC_ASSERT(TU_DRAW_STATE_COUNT <= 32);

   /* We need to reload the descriptors every time the descriptor sets
    * change. However, the commands we send only depend on the pipeline
    * because the whole point is to cache descriptors which are used by the
    * pipeline. There's a problem here, in that the firmware has an
    * "optimization" which skips executing groups that are set to the same
    * value as the last draw. This means that if the descriptor sets change
    * but not the pipeline, we'd try to re-execute the same buffer which
    * the firmware would ignore and we wouldn't pre-load the new
    * descriptors. Set the DIRTY bit to avoid this optimization.
    *
    * We set the dirty bit for shader draw states because they contain
    * CP_LOAD_STATE packets that are invalidated by the PROGRAM_CONFIG draw
    * state, so if PROGRAM_CONFIG changes but one of the shaders stays the
    * same then we still need to re-emit everything. The GLES blob which
    * implements separate shader draw states does the same thing.
    *
    * We also need to set this bit for draw states which may be patched by the
    * GPU, because their underlying memory may change between setting the draw
    * state.
    */
   if (id == TU_DRAW_STATE_DESC_SETS_LOAD ||
       id == TU_DRAW_STATE_VS ||
       id == TU_DRAW_STATE_VS_BINNING ||
       id == TU_DRAW_STATE_HS ||
       id == TU_DRAW_STATE_DS ||
       id == TU_DRAW_STATE_GS ||
       id == TU_DRAW_STATE_GS_BINNING ||
       id == TU_DRAW_STATE_FS ||
       state.writeable)
      enable_mask |= CP_SET_DRAW_STATE__0_DIRTY;

   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(state.size) |
                  enable_mask |
                  CP_SET_DRAW_STATE__0_GROUP_ID(id) |
                  COND(!state.size || !state.iova, CP_SET_DRAW_STATE__0_DISABLE));
   tu_cs_emit_qw(cs, state.iova);
}

template <chip CHIP>
void
tu6_emit_msaa(struct tu_cs *cs, VkSampleCountFlagBits vk_samples,
              bool msaa_disable)
{
   const enum a3xx_msaa_samples samples = tu_msaa_samples(vk_samples);
   msaa_disable |= (samples == MSAA_ONE);

   tu_crb crb = cs->crb(6);

   crb.add(A6XX_TPL1_RAS_MSAA_CNTL(samples));
   crb.add(A6XX_TPL1_DEST_MSAA_CNTL(.samples = samples,
                                    .msaa_disable = msaa_disable));

   crb.add(GRAS_SC_RAS_MSAA_CNTL(CHIP, samples));
   crb.add(GRAS_SC_DEST_MSAA_CNTL(CHIP, .samples = samples,
                                  .msaa_disable = msaa_disable));

   crb.add(A6XX_RB_RAS_MSAA_CNTL(samples));
   crb.add(A6XX_RB_DEST_MSAA_CNTL(.samples = samples,
                                  .msaa_disable = msaa_disable));
}
TU_GENX(tu6_emit_msaa);

template <chip CHIP>
static void
tu6_update_msaa(struct tu_cmd_buffer *cmd)
{
   VkSampleCountFlagBits samples =
      cmd->vk.dynamic_graphics_state.ms.rasterization_samples;;

   /* The samples may not be set by the pipeline or dynamically if raster
    * discard is enabled. We can set any valid value, but don't set the
    * default invalid value of 0.
    */
   if (samples == 0)
      samples = VK_SAMPLE_COUNT_1_BIT;
   tu6_emit_msaa<CHIP>(&cmd->draw_cs, samples, cmd->state.msaa_disable);
}

template <chip CHIP>
static void
tu6_update_msaa_disable(struct tu_cmd_buffer *cmd)
{
   VkPrimitiveTopology topology =
      static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology);
   bool is_line =
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST ||
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY ||
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP ||
      topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY ||
      (topology == VK_PRIMITIVE_TOPOLOGY_PATCH_LIST &&
       cmd->state.shaders[MESA_SHADER_TESS_EVAL] &&
       cmd->state.shaders[MESA_SHADER_TESS_EVAL]->variant &&
       cmd->state.shaders[MESA_SHADER_TESS_EVAL]->variant->key.tessellation == IR3_TESS_ISOLINES);
   bool msaa_disable = is_line &&
      cmd->vk.dynamic_graphics_state.rs.line.mode == VK_LINE_RASTERIZATION_MODE_BRESENHAM_KHR;

   if (cmd->state.msaa_disable != msaa_disable) {
      cmd->state.msaa_disable = msaa_disable;
      tu6_update_msaa<CHIP>(cmd);
   }
}

static const struct tu_vsc_config *
tu_vsc_config(struct tu_cmd_buffer *cmd, const struct tu_tiling_config *tiling)
{
   if (tu_enable_fdm_offset(cmd))
      return &tiling->fdm_offset_vsc;
   return &tiling->vsc;
}

static bool
use_hw_binning(struct tu_cmd_buffer *cmd)
{
   struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_tiling_config *tiling =
      tu_framebuffer_get_tiling_config(fb, cmd->device, cmd->state.pass, cmd->state.gmem_layout, cmd->state.gmem_layout_divisor);
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);

   /* XFB commands are emitted for BINNING || SYSMEM, which makes it
    * incompatible with non-hw binning GMEM rendering. this is required because
    * some of the XFB commands need to only be executed once.
    * use_sysmem_rendering() should have made sure we only ended up here if no
    * XFB was used.
    */
   if (cmd->state.rp.xfb_used) {
      assert(vsc->binning_possible);
      return true;
   }

   /* VK_QUERY_TYPE_PRIMITIVES_GENERATED_EXT emulates GL_PRIMITIVES_GENERATED,
    * which wasn't designed to care about tilers and expects the result not to
    * be multiplied by tile count.
    * See https://gitlab.khronos.org/vulkan/vulkan/-/issues/3131
    */
   if (cmd->state.rp.has_prim_generated_query_in_rp ||
       cmd->state.prim_generated_query_running_before_rp) {
      assert(vsc->binning_possible);
      return true;
   }

   return vsc->binning_possible && vsc->binning_useful;
}

/* An imageless framebuffer bounds its tiles by the layers of its attachment
 * views, which can let them outgrow the LRZ padding of an image with more
 * layers.
 */
static bool
fdm_offset_tiles_exceed_lrz_padding(const struct tu_cmd_buffer *cmd)
{
   const VkExtent2D tile0 = cmd->state.tiling->tile0;

   for (unsigned i = 0; i < cmd->state.pass->attachment_count; i++) {
      const struct tu_image_view *iview = cmd->state.attachments[i];
      if (iview && (tile0.width > iview->image->max_tile_w_constraint_fdm ||
                    tile0.height > iview->image->max_tile_h_constraint_fdm))
         return true;
   }

   return false;
}

static bool
use_sysmem_rendering(struct tu_cmd_buffer *cmd,
                     tu_autotune::rp_ctx_t *rp_ctx,
                     tu_autotune::rp_key_opt rp_key)
{
   if (TU_DEBUG(SYSMEM)) {
      cmd->state.rp.force_render_mode_reason = "TU_DEBUG(SYSMEM)";
      return true;
   }

   /* can't fit attachments into gmem */
   if (!cmd->state.tiling->possible) {
      cmd->state.rp.force_render_mode_reason = "Can't fit attachments into gmem";
      return true;
   }

   if (cmd->state.pass->has_fdm && fdm_offset_tiles_exceed_lrz_padding(cmd)) {
      cmd->state.rp.force_render_mode_reason = "Tiles exceed the FDM offset LRZ padding";
      return true;
   }

   /* Use sysmem for empty render areas */
   if (cmd->state.per_layer_render_area) {
      for (unsigned i = 0; i < tu_fdm_num_layers(cmd); i++) {
         if (cmd->state.render_areas[i].extent.width == 0 ||
             cmd->state.render_areas[i].extent.height == 0) {
            cmd->state.rp.force_render_mode_reason = "Render area is empty";
            return true;
         }
      }
   } else if (cmd->state.render_areas[0].extent.width == 0 ||
              cmd->state.render_areas[0].extent.height == 0) {
      cmd->state.rp.force_render_mode_reason = "Render area is empty";
      return true;
   }

   if (cmd->state.rp.has_tess) {
      cmd->state.rp.force_render_mode_reason = "Uses tessellation shaders";
      return true;
   }

   if (cmd->state.rp.disable_gmem) {
      /* force_render_mode_reason is set where disable_gmem is set. */
      return true;
   }

   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, cmd->state.tiling);

   /* XFB is incompatible with non-hw binning GMEM rendering, see use_hw_binning */
   if (cmd->state.rp.xfb_used && !vsc->binning_possible) {
      cmd->state.rp.force_render_mode_reason =
         "XFB is incompatible with non-hw binning GMEM rendering";
      return true;
   }

   /* QUERY_TYPE_PRIMITIVES_GENERATED is incompatible with non-hw binning
    * GMEM rendering, see use_hw_binning.
    */
   if ((cmd->state.rp.has_prim_generated_query_in_rp ||
        cmd->state.prim_generated_query_running_before_rp) &&
       !vsc->binning_possible) {
      cmd->state.rp.force_render_mode_reason =
         "QUERY_TYPE_PRIMITIVES_GENERATED is incompatible with non-hw binning GMEM rendering";
      return true;
   }

   if (TU_DEBUG(GMEM)) {
      cmd->state.rp.force_render_mode_reason = "TU_DEBUG(GMEM)";
      return false;
   }

   /* This is a case where it's better to avoid GMEM, too many tiles but no HW binning possible. */
   if (!vsc->binning_possible && vsc->binning_useful) {
      cmd->state.rp.force_render_mode_reason =
         "Too many tiles and HW binning is not possible";
      return true;
   }

   tu_autotune::render_mode optimal_mode =
      cmd->device->autotune->get_optimal_mode(cmd, rp_ctx, rp_key);

   return optimal_mode == tu_autotune::render_mode::SYSMEM;
}

/* Optimization: there is no reason to load gmem if there is no
 * geometry to process. COND_REG_EXEC predicate is set here,
 * but the actual skip happens in tu_load_gmem_attachment() and tile_store_cs,
 * for each blit separately.
 */
template <chip CHIP>
static void
tu6_emit_cond_for_load_stores(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                              uint32_t pipe, uint32_t slot, bool skip_wfm)
{
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, cmd->state.tiling);

   if (vsc->binning_possible &&
       cmd->state.pass->has_cond_load_store) {
      if (CHIP >= A7XX) {
         tu_cs_emit_pkt7(cs, CP_REG_TEST, 1);
         tu_cs_emit(cs, A6XX_CP_REG_TEST_0_OC_MEM_OFFSET(pipe) |
                        A6XX_CP_REG_TEST_0_SOURCE(SOURCE_OC_MEM) |
                        A6XX_CP_REG_TEST_0_BIT(slot) |
                        A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME);
      } else {
         tu_cs_emit_pkt7(cs, CP_REG_TEST, 1);
         tu_cs_emit(cs, A6XX_CP_REG_TEST_0_REG(REG_A6XX_VSC_CHANNEL_VISIBILITY(pipe)) |
                        A6XX_CP_REG_TEST_0_BIT(slot) |
                        COND(skip_wfm, A6XX_CP_REG_TEST_0_SKIP_WAIT_FOR_ME));
      }
   } else {
      /* COND_REG_EXECs are not emitted in non-binning case */
   }
}

template <chip CHIP>
static void
tu6_emit_bin_size_gmem(struct tu_cmd_buffer *cmd,
                       struct tu_cs *cs,
                       VkExtent2D gmem_extent,
                       enum a6xx_buffers_location buffers_location,
                       bool disable_lrz)
{
   struct tu_physical_device *phys_dev = cmd->device->physical_device;
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   bool hw_binning = use_hw_binning(cmd);

   tu6_emit_bin_size<CHIP>(
      cs, buffers_location == BUFFERS_IN_GMEM ?
      tiling->tile0.width * gmem_extent.width : 0,
      buffers_location == BUFFERS_IN_GMEM ?
      tiling->tile0.height * gmem_extent.height : 0,
      {
         .render_mode = RENDERING_PASS,
         .force_lrz_write_dis = !phys_dev->info->props.has_lrz_feedback,
         .buffers_location = buffers_location,
         .lrz_feedback_zmode_mask =
            phys_dev->info->props.has_lrz_feedback
               ? (hw_binning ? LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z :
                  LRZ_FEEDBACK_EARLY_Z_LATE_Z)
               : LRZ_FEEDBACK_NONE,
         .force_lrz_dis = CHIP >= A7XX && disable_lrz,
      });

}

/* Set always-identical registers used specifically for GMEM */
template <chip CHIP>
static void
tu7_emit_tile_render_begin_regs(struct tu_cs *cs)
{
   tu_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP, 0x0));
   tu_cs_emit_regs(cs, RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_GMEM));
}

/* Set always-identical registers used specifically for sysmem */
template <chip CHIP>
static void
tu7_emit_sysmem_render_begin_regs(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   tu_cs_emit_regs(cs, RB_BUFFER_CNTL(CHIP,
      .z_sysmem = true,
      .s_sysmem = true,
      .rt0_sysmem = true,
      .rt1_sysmem = true,
      .rt2_sysmem = true,
      .rt3_sysmem = true,
      .rt4_sysmem = true,
      .rt5_sysmem = true,
      .rt6_sysmem = true,
      .rt7_sysmem = true,
   ));

   tu_cs_emit_regs(cs, RB_CLEAR_TARGET(CHIP, .clear_mode = CLEAR_MODE_SYSMEM));
}

template <chip CHIP>
static void
tu6_emit_tile_select(struct tu_cmd_buffer *cmd,
                     struct tu_cs *cs,
                     const struct tu_tile_config *tile,
                     const VkOffset2D *fdm_offsets)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);
   bool hw_binning = use_hw_binning(cmd);

   tu_set_render_mode<CHIP>(cs, { .mode = RM6_BIN_RENDER_START, .uses_gmem = true });

   if (CHIP == A6XX && cmd->device->physical_device->has_preemption) {
      struct tu_cs patch_cs;
      struct tu_cs *vsc_cs = tu_vis_stream_patch_begin(cmd, cs, &patch_cs, tu_vsc_size<CHIP>());
      tu_emit_vsc<CHIP>(cmd, vsc_cs);
      tu_vis_stream_patch_end(cmd, cs, vsc_cs);
   }

   unsigned views = tu_fdm_num_layers(cmd);
   unsigned layers = MAX2(cmd->state.pass->num_views,
                          cmd->state.framebuffer->layers);
   bool bin_is_scaled = false;

   if (cmd->fdm_bin_patchpoints.size != 0) {
      for (unsigned i = 0; i < views; i++) {
         if (tile->frag_areas[i].width != 1 ||
             tile->frag_areas[i].height != 1) {
            bin_is_scaled = true;
            break;
         }
      }
   }

   bool bin_scale_en =
      cmd->device->physical_device->info->props.has_hw_bin_scaling &&
      layers <= MAX_HW_SCALED_VIEWS && !cmd->state.rp.shared_viewport &&
      bin_is_scaled;

   /* We cannot support LRZ if we cannot use HW bin scaling and the bin is
    * scaled (i.e. less than full resolution)
    */
   bool disable_lrz = bin_is_scaled && !bin_scale_en;

   /* We cannot support LRZ for the first row and column because the offset
    * required wouldn't be aligned to HW requirements.
    */
   if (fdm_offsets && (tile->pos.x == 0 || tile->pos.y == 0))
      disable_lrz = true;

   /* When using custom resolve we need to re-emit these regs as they are
    * overwritten when switching to sysmem.
    */
   if (CHIP >= A7XX &&
       cmd->state.pass->subpasses[cmd->state.pass->subpass_count - 1].custom_resolve) {
      tu7_emit_tile_render_begin_regs<CHIP>(cs);
   }

   /* The GMEM stride is hardcoded when we emit input attachments and 3d
    * loads, so the width can't be changed currently.
    */
   assert(tile->gmem_extent.width == 1);

   tu6_emit_bin_size_gmem<CHIP>(cmd, cs, tile->gmem_extent, BUFFERS_IN_GMEM, disable_lrz);

   tu_cs_emit_regs(cs,
                   A6XX_VFD_RENDER_MODE(RENDERING_PASS));

   const uint32_t x1 = tiling->tile0.width * tile->pos.x;
   const uint32_t y1 = tiling->tile0.height * tile->pos.y;

   const uint32_t x2 = MIN2(x1 + tiling->tile0.width, MAX_VIEWPORT_SIZE);
   const uint32_t y2 =
      MIN2(y1 + tiling->tile0.height * tile->gmem_extent.height,
           MAX_VIEWPORT_SIZE);

   if (bin_scale_en) {
      /* It seems that the window scissor happens *before*
       * GRAS_BIN_FOVEAT_OFFSET_* is applied to the fragment coordinates,
       * unlike the window offset which happens after it is applied. This
       * means that the window scissor cannot do its job and we have to
       * disable it by setting it to the entire FB size (plus an extra tile
       * size, in case GRAS_BIN_FOVEAT_OFFSET_* is not in use). With FDM it is
       * effectively replaced by the user's scissor anyway.
       */
      uint32_t width = fb->width + tiling->tile0.width;
      uint32_t height = fb->height + tiling->tile0.height;
      tu6_emit_window_scissor<CHIP>(cs, 0, 0, width, height);
   } else {
      tu6_emit_window_scissor<CHIP>(cs, x1, y1, x2 - 1, y2 - 1);
   }
   tu6_emit_window_offset<CHIP>(cs, x1, y1);

   unsigned slot = ffs(tile->slot_mask) - 1;

   if (hw_binning) {
      bool abs_mask =
         cmd->device->physical_device->info->props.has_abs_bin_mask;
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

      tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
      tu_cs_emit(cs, 0x0);

      tu_cs_emit_pkt7(cs, CP_SET_BIN_DATA5_OFFSET, abs_mask ? 5 : 4);
      /* A702 also sets BIT(0) but that hangchecks */
      tu_cs_emit(cs, vsc->pipe_sizes[tile->pipe] |
                     CP_SET_BIN_DATA5_0_VSC_N(slot) |
                     CP_SET_BIN_DATA5_0_VSC_MASK(tile->slot_mask >> slot) |
                     COND(abs_mask, CP_SET_BIN_DATA5_0_ABS_MASK(ABS_MASK)));
      if (abs_mask)
         tu_cs_emit(cs, tile->slot_mask);
      tu_cs_emit(cs, tile->pipe * cmd->vsc_draw_strm_pitch);
      tu_cs_emit(cs, tile->pipe * 4);
      tu_cs_emit(cs, tile->pipe * cmd->vsc_prim_strm_pitch);
   }

   if (util_is_power_of_two_nonzero(tile->slot_mask))
      tu6_emit_cond_for_load_stores<CHIP>(cmd, cs, tile->pipe, slot, hw_binning);

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, !hw_binning);

   tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   tu_cs_emit(cs, 0x0);

   if (cmd->fdm_bin_patchpoints.size != 0) {
      VkRect2D bin = {
         { x1, y1 },
         {
            tiling->tile0.width * tile->sysmem_extent.width,
            tiling->tile0.height * tile->sysmem_extent.height
         }
      };
      VkRect2D bins[views];
      VkOffset2D frag_offsets[MAX_VIEWS];
      for (unsigned i = 0; i < views; i++) {
         frag_offsets[i] = (VkOffset2D) { 0, 0 };

         /* This makes the bin empty for non-visible views, which makes us not
          * render anything. This frees up the GMEM space for the non-visible
          * view to be used to combine tiles.
          */
         if (!(tile->visible_views & (1u << i))) {
            bins[i] = { { 0, 0 }, { 0, 0 } };
            continue;
         }

         if (!fdm_offsets || cmd->state.rp.shared_viewport) {
            bins[i] = bin;
            continue;
         }

         VkOffset2D bin_offset = tu_bin_offset(fdm_offsets[i], tiling);

         bins[i].offset.x = MAX2(0, static_cast<int32_t>(x1) - bin_offset.x);
         bins[i].offset.y = MAX2(0, static_cast<int32_t>(y1) - bin_offset.y);
         bins[i].extent.width =
            MAX2(MIN2(static_cast<int32_t>(x1) + bin.extent.width - bin_offset.x, MAX_VIEWPORT_SIZE) -
                 bins[i].offset.x, 0);
         bins[i].extent.height =
            MAX2(MIN2(static_cast<int32_t>(y1) + bin.extent.height - bin_offset.y, MAX_VIEWPORT_SIZE) -
                 bins[i].offset.y, 0);
      }

      if (cmd->device->physical_device->info->props.has_hw_bin_scaling) {
         if (bin_scale_en) {
            VkExtent2D frag_areas[MAX_HW_SCALED_VIEWS];
            for (unsigned i = 0; i < MAX_HW_SCALED_VIEWS; i++) {
               /* The HW bin offset is always per-layer, whereas if there is
                * more than 1 layer (i.e. layered rendering instead of
                * multiview rendering) and FDM is not per-layer then all
                * layers implicitly use the scale from FDM layer 0. We have to
                * explicitly broadcast it here.
                */
               unsigned view = MIN2(i, views - 1);

               if (!(tile->visible_views & (1u << view)) || i >= layers) {
                  /* Make sure unused views aren't garbage */
                  frag_areas[i] = (VkExtent2D) {1, 1};
                  frag_offsets[i] = (VkOffset2D) { 0, 0 };
                  continue;
               }

               frag_areas[i] = tile->frag_areas[view];
               frag_offsets[i].x = x1 - x1 / tile->frag_areas[view].width;
               frag_offsets[i].y = y1 - y1 / tile->frag_areas[view].height;
            }

            with_crb (cs, 26) {
               crb.add(GRAS_BIN_FOVEAT(CHIP,
                     .binscaleen = bin_scale_en,
                     .xscale_0 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[0].width)),
                     .yscale_0 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[0].height)),
                     .xscale_1 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[1].width)),
                     .yscale_1 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[1].height)),
                     .xscale_2 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[2].width)),
                     .yscale_2 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[2].height)),
                     .xscale_3 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[3].width)),
                     .yscale_3 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[3].height)),
                     .xscale_4 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[4].width)),
                     .yscale_4 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[4].height)),
                     .xscale_5 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[5].width)),
                     .yscale_5 = static_cast<enum a7xx_bin_scale>(util_logbase2(frag_areas[5].height))))
                  .add(RB_BIN_FOVEAT(CHIP,
                     .binscaleen = bin_scale_en));

               if (CHIP >= A8XX) {
                  for (unsigned i = 0; i < MAX_HW_SCALED_VIEWS; i++) {
                     crb.add(GRAS_BIN_FOVEAT_XY_OFFSET(CHIP, i,
                        .xoffset = frag_offsets[i].x,
                        .yoffset = frag_offsets[i].y,
                     ));
                     crb.add(RB_BIN_FOVEAT_XY_OFFSET(CHIP, i,
                        .xoffset = frag_offsets[i].x,
                        .yoffset = frag_offsets[i].y,
                     ));
                     crb.add(GRAS_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, i,
                        .xoffset = frag_offsets[i].x,
                        .yoffset = frag_offsets[i].y,
                     ));
                     crb.add(RB_BIN_FOVEAT_XY_FDM_OFFSET(CHIP, i,
                        .xoffset = frag_offsets[i].x,
                        .yoffset = frag_offsets[i].y,
                     ));
                  }
               } else {
                  crb.add(GRAS_BIN_FOVEAT_OFFSET_0(CHIP,
                           .xoffset_0 = frag_offsets[0].x,
                           .xoffset_1 = frag_offsets[1].x,
                           .xoffset_2 = frag_offsets[2].x))
                     .add(GRAS_BIN_FOVEAT_OFFSET_1(CHIP,
                           .xoffset_3 = frag_offsets[3].x,
                           .xoffset_4 = frag_offsets[4].x,
                           .xoffset_5 = frag_offsets[5].x))
                     .add(GRAS_BIN_FOVEAT_OFFSET_2(CHIP,
                           .yoffset_0 = frag_offsets[0].y,
                           .yoffset_1 = frag_offsets[1].y,
                           .yoffset_2 = frag_offsets[2].y))
                     .add(GRAS_BIN_FOVEAT_OFFSET_3(CHIP,
                           .yoffset_3 = frag_offsets[3].y,
                           .yoffset_4 = frag_offsets[4].y,
                           .yoffset_5 = frag_offsets[5].y));
               }
            }

         } else {
            tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
            tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
         }
      }

      if (CHIP >= A7XX) {
         /* Without FDM offset, b_s = b_cs which is always aligned. With FDM
          * offset, none may be aligned. With FDM offset, it may not be
          * aligned.  However with FDM offset and subsampled, we shift the
          * subsampled coordinates to align the bins, so we can enable the
          * fast path except for the last row/column where the end has to be
          * aligned to the framebuffer end.
          *
          * We don't just directly check for aligned-ness because that depends
          * on the actual offset, and signficantly changing the performance
          * could result in jank between frames as the offset changes.
          */
         bool non_subsampled_use_fast_store = !fdm_offsets && !bin_scale_en;
         bool subsampled_use_fast_store = non_subsampled_use_fast_store ||
            (tile->subsampled_views == tile->visible_views &&
             !tile->subsampled_border);

         tu7_set_pred_mask(cs, (1u << TU_PREDICATE_SUBSAMPLED_FAST_STORE) |
                               (1u << TU_PREDICATE_SUBSAMPLED_NO_FAST_STORE),
                               (1u << (subsampled_use_fast_store ?
                                       TU_PREDICATE_SUBSAMPLED_FAST_STORE :
                                       TU_PREDICATE_SUBSAMPLED_NO_FAST_STORE)));
         tu7_set_pred_mask(cs, (1u << TU_PREDICATE_NON_SUBSAMPLED_FAST_STORE) |
                               (1u << TU_PREDICATE_NON_SUBSAMPLED_NO_FAST_STORE),
                               (1u << (non_subsampled_use_fast_store ?
                                       TU_PREDICATE_NON_SUBSAMPLED_FAST_STORE :
                                       TU_PREDICATE_NON_SUBSAMPLED_NO_FAST_STORE)));
      }

      util_dynarray_foreach (&cmd->fdm_bin_patchpoints,
                             struct tu_fdm_bin_patchpoint, patch) {
         tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + patch->size);
         tu_cs_emit_qw(cs, patch->iova);
         patch->apply(cmd, cs, patch->data, (VkOffset2D) { x1, y1 },
                      frag_offsets, views, tile, bins, false);
      }

      /* Make the CP wait until the CP_MEM_WRITE's to the command buffers
       * land. When loading FS params via UBOs, we also need to invalidate
       * UCHE because the FS param patchpoint is read through UCHE.
       */
      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      if (cmd->device->compiler->info->props.load_shader_consts_via_preamble) {
         tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
         tu_cs_emit_wfi(cs);
      }
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   } else if (cmd->device->physical_device->info->props.has_hw_bin_scaling) {
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP, 0));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP, 0));
   }
}

template <chip CHIP>
static void
tu6_emit_sysmem_resolve(struct tu_cmd_buffer *cmd,
                        struct tu_cs *cs,
                        uint32_t layer_mask,
                        uint32_t a,
                        uint32_t gmem_a)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_image_view *dst = cmd->state.attachments[a];
   const struct tu_image_view *src = cmd->state.attachments[gmem_a];

   tu_resolve_sysmem<CHIP>(cmd, cs, src, dst, layer_mask, fb->layers,
                           cmd->state.per_layer_render_area,
                           cmd->state.render_areas);
}

template <chip CHIP>
static void
tu6_emit_sysmem_resolves(struct tu_cmd_buffer *cmd,
                         struct tu_cs *cs,
                         const struct tu_subpass *subpass)
{
   if (subpass->resolve_attachments) {
      /* From the documentation for vkCmdNextSubpass, section 7.4 "Render Pass
       * Commands":
       *
       *    End-of-subpass multisample resolves are treated as color
       *    attachment writes for the purposes of synchronization.
       *    This applies to resolve operations for both color and
       *    depth/stencil attachments. That is, they are considered to
       *    execute in the VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
       *    pipeline stage and their writes are synchronized with
       *    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT. Synchronization between
       *    rendering within a subpass and any resolve operations at the end
       *    of the subpass occurs automatically, without need for explicit
       *    dependencies or pipeline barriers. However, if the resolve
       *    attachment is also used in a different subpass, an explicit
       *    dependency is needed.
       *
       * We use the CP_BLIT path for sysmem resolves, which is really a
       * transfer command, so we have to manually flush similar to the gmem
       * resolve case. However, a flush afterwards isn't needed because of the
       * last sentence and the fact that we're in sysmem mode.
       */
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
      if (subpass->resolve_depth_stencil)
         tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_DEPTH);

      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);

      /* Wait for the flushes to land before using the 2D engine */
      tu_cs_emit_wfi(cs);

      for (unsigned i = 0; i < subpass->resolve_count; i++) {
         uint32_t a = subpass->resolve_attachments[i].attachment;
         if (a == VK_ATTACHMENT_UNUSED)
            continue;

         uint32_t gmem_a = tu_subpass_get_attachment_to_resolve(subpass, i);

         tu6_emit_sysmem_resolve<CHIP>(cmd, cs, subpass->multiview_mask, a, gmem_a);
      }
   }
}

template <chip CHIP>
static void
tu6_emit_sysmem_unresolve(struct tu_cmd_buffer *cmd,
                          struct tu_cs *cs,
                          uint32_t layer_mask,
                          uint32_t a,
                          uint32_t gmem_a)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_image_view *src = cmd->state.attachments[a];
   const struct tu_image_view *dst = cmd->state.attachments[gmem_a];

   tu_resolve_sysmem<CHIP>(cmd, cs, src, dst, layer_mask, fb->layers,
                           cmd->state.per_layer_render_area,
                           cmd->state.render_areas);
}

template <chip CHIP>
static void
tu6_emit_sysmem_unresolves(struct tu_cmd_buffer *cmd,
                           struct tu_cs *cs,
                           const struct tu_subpass *subpass)
{
   if (subpass->unresolve_count) {
      /* Similar to above, we need to explicitly flush afterwards to keep this
       * in sync with draw commands. However we also don't currently insert
       * dependencies when a resolve is followed by an unresolve so we also
       * need to manually flush for that case.
       */
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);

      /* Wait for the flushes to land before using the 2D engine */
      tu_cs_emit_wfi(cs);

      bool unresolve_ds = false;
      for (unsigned i = 0; i < subpass->unresolve_count; i++) {
         uint32_t a = subpass->unresolve_attachments[i].attachment;
         if (a == VK_ATTACHMENT_UNUSED)
            continue;

         if (vk_format_is_depth_or_stencil(cmd->state.pass->attachments[a].format))
            unresolve_ds = true;

         uint32_t gmem_a = tu_subpass_get_attachment_to_unresolve(subpass, i);

         tu6_emit_sysmem_unresolve<CHIP>(cmd, cs, subpass->multiview_mask, a, gmem_a);
      }

      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_COLOR);
      if (unresolve_ds) {
         tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_DEPTH);
         tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_DEPTH);
      }
      tu_cs_emit_wfi(cs);
   }
}
template <chip CHIP>
static void
tu6_emit_gmem_resolves(struct tu_cmd_buffer *cmd,
                       const struct tu_subpass *subpass,
                       struct tu_resolve_group *resolve_group,
                       struct tu_cs *cs)
{
   const struct tu_render_pass *pass = cmd->state.pass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   bool per_layer_render_area = cmd->state.per_layer_render_area;

   if (subpass->resolve_attachments) {
      for (unsigned i = 0; i < subpass->resolve_count; i++) {
         uint32_t a = subpass->resolve_attachments[i].attachment;
         if (a == VK_ATTACHMENT_UNUSED)
            continue;

         uint32_t gmem_a = tu_subpass_get_attachment_to_resolve(subpass, i);

         tu_store_gmem_attachment<CHIP>(cmd, cs, resolve_group, a, gmem_a,
                                        fb->layers, subpass->multiview_mask,
                                        per_layer_render_area, false);

         if (pass->attachments[a].gmem) {
            /* check if the resolved attachment is needed by later subpasses,
             * if it is, should be doing a GMEM->GMEM resolve instead of
             * GMEM->MEM->GMEM..
             */
            perf_debug(cmd->device,
                       "TODO: missing GMEM->GMEM resolve path\n");
            if (CHIP >= A7XX)
               tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_BLIT_CACHE);
            tu_load_gmem_attachment<CHIP>(cmd, cs, resolve_group, a, a,
                                          per_layer_render_area, false, true);
         }
      }
   }
}

/* Emits any tile stores at the end of a subpass.
 *
 * These are emitted into draw_cs for non-final subpasses, and tile_store_cs for
 * the final subpass. The draw_cs ones mean that we have to disable IB2 skipping
 * for the draw_cs so we don't exit before storing.  The separate tile_store_cs
 * lets us leave IB2 skipping enabled in the common case of a single-subpass
 * renderpass (or dynamic rendering).
 *
 * To do better in the multi-subpass case, we'd need the individual CS entries
 * of draw_cs to have a flag for whether they can be skipped or not, and
 * interleave drawing cs entries with store cs entries.
 *
 * This is independent of cond_store_allowed, which is about "can we skip doing
 * the store if no other rendering happened in the tile?"  We can only skip if
 * the cond that we set up at the start of the tile (or reset just before
 * calling tile_store_cs) is still in place.
 */
template <chip CHIP>
static void
tu6_emit_gmem_stores(struct tu_cmd_buffer *cmd,
                     struct tu_cs *cs,
                     struct tu_resolve_group *resolve_group,
                     const struct tu_subpass *subpass)
{
   const struct tu_render_pass *pass = cmd->state.pass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, cmd->state.tiling);
   uint32_t subpass_idx = subpass - cmd->state.pass->subpasses;
   const bool cond_exec_allowed = vsc->binning_possible &&
                                  cmd->state.pass->has_cond_load_store &&
                                  (!cmd->state.rp.draw_cs_writes_to_cond_pred ||
                                  cs != &cmd->draw_cs);

   bool per_layer_render_area = cmd->state.per_layer_render_area;

   bool scissor_emitted = false;

   /* Resolve should happen before store in case BLIT_EVENT_STORE_AND_CLEAR is
    * used for a store.
    *
    * Note that we're emitting the resolves into the tile store CS, which is
    * unconditionally executed (unlike draw_cs which depends on geometry having
    * been generated).  a7xx has HW conditional resolve support that may skip
    * the resolve if geometry didn't cover it, anyway.
    */
   if (subpass->resolve_attachments) {
      if (!scissor_emitted && !per_layer_render_area) {
         tu6_emit_blit_scissor(cmd, cs, 0, true);
         scissor_emitted = true;
      }
      tu6_emit_gmem_resolves<CHIP>(cmd, subpass, resolve_group, cs);
   }

   for (uint32_t a = 0; a < pass->attachment_count; ++a) {
      const struct tu_render_pass_attachment *att = &pass->attachments[a];
      /* Note: att->cond_store_allowed implies at least one of att->store_* set */
      if (pass->attachments[a].gmem && att->last_subpass_idx == subpass_idx) {
         if (!scissor_emitted && !per_layer_render_area) {
            tu6_emit_blit_scissor(cmd, cs, 0, true);
            scissor_emitted = true;
         }
         tu_store_gmem_attachment<CHIP>(cmd, cs, resolve_group, a, a,
                                  fb->layers, att->used_views,
                                  per_layer_render_area, cond_exec_allowed);
      }
   }
}

template <chip CHIP>
static void
tu6_emit_tile_store_cs(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   const struct tu_render_pass *pass = cmd->state.pass;
   uint32_t subpass_idx = pass->subpass_count - 1;
   const struct tu_subpass *subpass = &pass->subpasses[subpass_idx];

   if (pass->has_fdm)
      tu_cs_set_writeable(cs, true);

   /* We believe setting the marker affects what state HW blocks save/restore
    * during preemption.  So we only emit it before the stores at the end of the
    * last subpass, not other resolves.
    */
   tu_set_render_mode<CHIP>(cs, { .mode = RM6_BIN_RESOLVE, .uses_gmem = true });

   struct tu_resolve_group resolve_group = {};

   tu6_emit_gmem_stores<CHIP>(cmd, cs, &resolve_group, subpass);

   tu_emit_resolve_group<CHIP>(cmd, cs, &resolve_group);

   if (pass->has_fdm)
      tu_cs_set_writeable(cs, false);

}

void
tu_disable_draw_states(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                     CP_SET_DRAW_STATE__0_DISABLE_ALL_GROUPS |
                     CP_SET_DRAW_STATE__0_GROUP_ID(0));
   tu_cs_emit(cs, CP_SET_DRAW_STATE__1_ADDR_LO(0));
   tu_cs_emit(cs, CP_SET_DRAW_STATE__2_ADDR_HI(0));

   cmd->state.dirty |= TU_CMD_DIRTY_DRAW_STATE;
}

template <chip CHIP>
static void
tu6_init_static_regs(struct tu_device *dev, struct tu_cs *cs)
{
   const struct tu_physical_device *phys_dev = dev->physical_device;

   if (CHIP == A7XX) {
      /* On A7XX, RB_CCU_CNTL was broken into two registers, RB_CCU_CNTL which has
       * static properties that can be set once, this requires a WFI to take effect.
       * While the newly introduced register RB_CCU_CACHE_CNTL has properties that may
       * change per-RP and don't require a WFI to take effect, only CCU inval/flush
       * events are required.
       */

      enum a7xx_concurrent_resolve_mode resolve_mode = CONCURRENT_RESOLVE_MODE_2;
      if (TU_DEBUG(NO_CONCURRENT_RESOLVES))
         resolve_mode = CONCURRENT_RESOLVE_MODE_DISABLED;

      enum a7xx_concurrent_unresolve_mode unresolve_mode = CONCURRENT_UNRESOLVE_MODE_FULL;
      if (TU_DEBUG(NO_CONCURRENT_UNRESOLVES))
         unresolve_mode = CONCURRENT_UNRESOLVE_MODE_DISABLED;

      tu_cs_emit_regs(cs, RB_CCU_CNTL(A7XX,
         .gmem_fast_clear_disable =
           !dev->physical_device->info->props.has_gmem_fast_clear,
         .concurrent_resolve_mode = resolve_mode,
         .concurrent_unresolve_mode = unresolve_mode,
      ));
   }

   for (size_t i = 0; i < ARRAY_SIZE(phys_dev->info->magic_raw); i++) {
      auto magic_reg = phys_dev->info->magic_raw[i];
      if (!magic_reg.reg)
         break;

      uint32_t value = magic_reg.value;
      switch(magic_reg.reg) {
         case REG_A6XX_TPL1_DBG_ECO_CNTL:
            value = (value & ~A6XX_TPL1_DBG_ECO_CNTL_LINEAR_MIPMAP_FALLBACK_IN_BLOCKS) |
                    (phys_dev->info->props.supports_linear_mipmap_threshold_in_blocks
                        ? A6XX_TPL1_DBG_ECO_CNTL_LINEAR_MIPMAP_FALLBACK_IN_BLOCKS
                        : 0);
            break;
         case REG_A6XX_TPL1_DBG_ECO_CNTL1:
            value = (value & ~A6XX_TPL1_DBG_ECO_CNTL1_TP_UBWC_FLAG_HINT) |
                    (phys_dev->info->props.enable_tp_ubwc_flag_hint
                        ? A6XX_TPL1_DBG_ECO_CNTL1_TP_UBWC_FLAG_HINT
                        : 0);
            break;
         case REG_A6XX_SP_CHICKEN_BITS:
            value = (value & ~A6XX_SP_CHICKEN_BITS_EOLM_ENABLE) |
                    (phys_dev->info->props.has_eolm_eogm
                        ? A6XX_SP_CHICKEN_BITS_EOLM_ENABLE
                        : 0);
            break;
         case SP_CHICKEN_BITS_2(A7XX).reg:
            if (phys_dev->info->props.has_independent_icache_miss &&
                dev->instance->drirc.perf.independent_icache_miss)
               value |= A7XX_SP_CHICKEN_BITS_2_INDEPENDENT_ICACHE_MISS;
            break;
      }

      tu_cs_emit_write_reg(cs, magic_reg.reg, value);
   }

   if (dev->physical_device->info->props.has_attachment_shading_rate) {
      tu_cs_emit_regs(cs, GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, 0,
                           fd_gras_shading_rate_lut(0)));
      tu_cs_emit_regs(cs, GRAS_LRZ_QUALITY_LOOKUP_TABLE_REG(CHIP, 1,
                           fd_gras_shading_rate_lut(1)));
   }

   if (CHIP < A8XX) {
      tu_cs_emit_write_reg(cs, REG_A6XX_SP_NC_MODE_CNTL_2, 0);
   }
   tu_cs_emit_write_reg(cs, REG_A6XX_SP_PERFCTR_SHADER_MASK, 0x3f);
   if (CHIP == A6XX && !cs->device->physical_device->info->props.is_a702)
      tu_cs_emit_regs(cs, TPL1_UNKNOWN_B605(CHIP, .dword = 0x44));
   if (CHIP == A6XX) {
      tu_cs_emit_regs(cs, HLSQ_UNKNOWN_BE00(CHIP, .dword = 0x80));
      tu_cs_emit_regs(cs, HLSQ_UNKNOWN_BE01(CHIP));
   }

   tu_cs_emit_regs(cs, SP_GFX_USIZE(CHIP));
   tu_cs_emit_write_reg(cs, REG_A6XX_TPL1_PS_ROTATION_CNTL, 0);
   if (CHIP == A6XX)
      tu_cs_emit_regs(cs, HLSQ_SHARED_CONSTS(CHIP, .enable = false));
   tu_cs_emit_write_reg(cs, REG_A6XX_SP_UNKNOWN_A9A8, 0);
   tu_cs_emit_regs(cs, A6XX_SP_MODE_CNTL(.constant_demotion_enable = true,
                                            .isammode = ISAMMODE_GL,
                                            .shared_consts_enable = false));

   tu_cs_emit_regs(cs, A6XX_VFD_MODE_CNTL(.vertex = true, .instance = true));
   tu_cs_emit_write_reg(cs, REG_A6XX_RB_MODE_CNTL, 0x00000010);

   tu_cs_emit_regs(cs, GRAS_MODE_CNTL(CHIP, 0x2));

   tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_8818, 0);

   if (CHIP == A6XX) {
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_8819, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881A, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881B, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881C, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881D, 0);
      tu_cs_emit_write_reg(cs, REG_A6XX_RB_UNKNOWN_881E, 0);

      tu_cs_emit_regs(cs, RB_UNKNOWN_88F0(CHIP));
   }

   tu_cs_emit_regs(cs, VPC_REPLACE_MODE_CNTL(CHIP, false));
   tu_cs_emit_regs(cs, VPC_ROTATION_CNTL(CHIP));

   tu_cs_emit_regs(cs, VPC_SO_OVERRIDE(CHIP, true));

   tu_cs_emit_write_reg(cs, REG_A6XX_TPL1_PS_SWIZZLE_CNTL, 0);

   tu_cs_emit_regs(cs, GRAS_SC_SCREEN_SCISSOR_CNTL(CHIP));
   if (CHIP == A6XX) {
      tu_cs_emit_regs(cs, GRAS_SU_CONSERVATIVE_RAS_CNTL(CHIP, 0));
      tu_cs_emit_regs(cs, PC_DGEN_SU_CONSERVATIVE_RAS_CNTL(CHIP));

      tu_cs_emit_regs(cs, VPC_UNKNOWN_9210(CHIP));
      tu_cs_emit_regs(cs, VPC_UNKNOWN_9211(CHIP));
   }

   if (CHIP < A8XX) {
      tu_cs_emit_regs(cs, VPC_LB_MODE_CNTL(CHIP));
      tu_cs_emit_regs(cs, PC_CONTEXT_SWITCH_GFX_PREEMPTION_MODE(CHIP));
   }

   tu_cs_emit_regs(cs, TPL1_MODE_CNTL(CHIP, .isammode = ISAMMODE_GL,
                                            .texcoordroundmode = dev->instance->drirc.misc.use_tex_coord_round_nearest_even_mode
                                               ? COORD_ROUND_NEAREST_EVEN
                                               : COORD_TRUNCATE,
                                            .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
                                            .destdatatypeoverride = true,
                                            .clamp_disable = true));
   tu_cs_emit_regs(cs, SP_REG_PROG_ID_3(CHIP, .dword = 0xfc));

   tu_cs_emit_write_reg(cs, REG_A6XX_VFD_RENDER_MODE, 0x00000000);

   tu_cs_emit_regs(cs, A6XX_RB_ALPHA_TEST_CNTL()); /* always disable alpha test */
   if (CHIP >= A8XX)
      tu_cs_emit_regs(cs, SP_ALPHA_TEST_CNTL(CHIP));

   tu_cs_emit_regs(cs, A6XX_TPL1_GFX_BORDER_COLOR_BASE(.qword = dev->global_bo->iova + gb_offset(bcolor_builtin)));
   tu_cs_emit_regs(cs, A6XX_TPL1_CS_BORDER_COLOR_BASE(.qword = dev->global_bo->iova + gb_offset(bcolor_builtin)));

   /* BR-only registers */
   /* non-ctx regs programmed by KMD (and blocked from UMD) on gen8+ */
   if (CHIP < A8XX) {
      if (CHIP == A7XX)
         tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                              CP_COND_REG_EXEC_0_BR);
      if (CHIP == A7XX) {
         tu_cs_emit_regs(cs, RB_UNKNOWN_8E09(CHIP, 0x7));
         tu_cond_exec_end(cs);
      }
   }

   if (CHIP == A7XX) {
      tu_cs_emit_regs(cs, TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 0, 0),
                      TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 1, 0x3fe05ff4),
                      TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 2, 0x3fa0ebee),
                      TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 3, 0x3f5193ed),
                      TPL1_BICUBIC_WEIGHTS_TABLE_REG(CHIP, 4, 0x3f0243f0), );
   }

   if (CHIP >= A7XX) {
      /* Blob sets these two per draw. */
      tu_cs_emit_regs(cs, PC_HS_BUFFER_SIZE(CHIP, TU_TESS<CHIP>::PARAM_SIZE));
      /* Blob adds a bit more space ({0x10, 0x20, 0x30, 0x40} bytes)
       * but the meaning of this additional space is not known,
       * so we play safe and don't add it.
       */
      tu_cs_emit_regs(cs, PC_TF_BUFFER_SIZE(CHIP, TU_TESS<CHIP>::FACTOR_SIZE));
   }

   /* There is an optimization to skip executing draw states for draws with no
    * instances. Instead of simply skipping the draw, internally the firmware
    * sets a bit in PC_DRAW_INITIATOR that seemingly skips the draw. However
    * there is a hardware bug where this bit does not always cause the FS
    * early preamble to be skipped. Because the draw states were skipped,
    * SP_PS_CNTL_0, SP_PS_BASE and so on are never updated and a
    * random FS preamble from the last draw is executed. If the last visible
    * draw is from the same submit, it shouldn't be a problem because we just
    * re-execute the same preamble and preambles don't have side effects, but
    * if it's from another process then we could execute a garbage preamble
    * leading to hangs and faults. To make sure this doesn't happen, we reset
    * SP_PS_CNTL_0 here, making sure that the EARLYPREAMBLE bit isn't set
    * so any leftover early preamble doesn't get executed. Other stages don't
    * seem to be affected.
    */
   if (phys_dev->info->props.has_early_preamble) {
      tu_cs_emit_regs(cs, A6XX_SP_PS_CNTL_0());
   }

   /* Workaround for draw state with constlen not being applied for
    * zero-instance draw calls. See IR3_CONST_ALLOC_DRIVER_PARAMS allocation
    * for more info.
    */
   tu_cs_emit_regs(cs, SP_VS_CONST_CONFIG(CHIP,
      .constlen = 8,
      .enabled = true,
   ));
}

/* Emit the bin restore preamble, which runs in between bins when L1
 * preemption with skipsaverestore happens and we switch back to this context.
 * We need to restore static registers normally programmed at cmdbuf start
 * which weren't saved, and we need to program the CCU state which is normally
 * programmed before rendering the bins and isn't saved/restored by the CP
 * because it is always the same for GMEM render passes.
 */
/* PONS v119: Compute-only LPAC preamble (100% silicon-verified on Adreno 830 a8xx) */
template <chip CHIP>
static void
tu6_init_lpac_cs(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   struct tu_device *dev = cmd->device;
   tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
   tu_cs_emit_wfi(cs);

   if (CHIP >= A7XX) {
      tu_cs_emit_write_reg(cs, REG_A7XX_SP_UNKNOWN_AB01, 0);
      tu_cs_emit_write_reg(cs, REG_A7XX_SP_HLSQ_MODE_CNTL, 0);
   }
   if (CHIP >= A8XX) {
      tu_cs_emit_write_reg(cs, REG_A8XX_SP_UNKNOWN_AB23, 0);
   }
   tu_cs_emit_write_reg(cs, REG_A6XX_SP_PERFCTR_SHADER_MASK, 0x3f);
   tu_cs_emit_regs(cs, A6XX_SP_MODE_CNTL(.constant_demotion_enable = true,
                                         .isammode = ISAMMODE_GL,
                                         .shared_consts_enable = false));
   tu_cs_emit_regs(cs, TPL1_MODE_CNTL(CHIP, .isammode = ISAMMODE_GL,
                                      .texcoordroundmode = dev->instance->drirc.misc.use_tex_coord_round_nearest_even_mode
                                         ? COORD_ROUND_NEAREST_EVEN
                                         : COORD_TRUNCATE,
                                      .nearestmipsnap = CLAMP_ROUND_TRUNCATE,
                                      .destdatatypeoverride = true,
                                      .clamp_disable = true));
   tu_cs_emit_regs(cs, A6XX_TPL1_CS_BORDER_COLOR_BASE(.qword = dev->global_bo->iova + gb_offset(bcolor_builtin)));
   tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .cs_state = true,
         .cs_uav = true,
         .cs_shared_const = true,
         .cs_bindless = CHIP == A6XX ? 0x1f : 0xff));
   /* PONS v135: LPAC v2 Bug #3 fix — start every LPAC IB1 with clean CS bindless caches */
   if (pons_lpac_v2())
      tu_cs_emit_regs(cs, A6XX_SP_CS_BINDLESS_INVALIDATE(1));
   tu_set_render_mode<CHIP>(cs, {RM6_COMPUTE});
   tu_cs_emit_wfi(cs);
}

/* PONS v119: LPAC-only cache flushes (UCHE clean/inval + CS bindless + WFI/WFM; NO CCU/LRZ/GFX!) */
template <chip CHIP>
static void
tu6_emit_lpac_flushes_impl(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   struct tu_cache_state *cache = &cmd->state.cache;
   BITMASK_ENUM(tu_cmd_flush_bits) lpac_mask =
      TU_CMD_FLAG_CACHE_CLEAN | TU_CMD_FLAG_CACHE_INVALIDATE |
      TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE |
      TU_CMD_FLAG_WAIT_FOR_IDLE | TU_CMD_FLAG_WAIT_FOR_ME |
      TU_CMD_FLAG_WAIT_MEM_WRITES | TU_CMD_FLAG_CCHE_INVALIDATE;
   BITMASK_ENUM(tu_cmd_flush_bits) lf = (enum tu_cmd_flush_bits)0;
   if (pons_lpac_v2() && cmd->lpac_has_gfx_side_ops) {
      /* PONS v135: bypassed GFX ops (COPY_BUF2IMG/Qstat/SetEvent2) are already
       * recorded on cmd->cs; consume only LPAC's mirrored flush bits so cmd->cs
       * never loses its own barrier flushes. */
      lf = cmd->lpac_flush_bits & lpac_mask;
      cmd->lpac_flush_bits = (enum tu_cmd_flush_bits)0;
   } else {
      BITMASK_ENUM(tu_cmd_flush_bits) flushes = cache->flush_bits | cmd->lpac_flush_bits;
      lf = flushes & lpac_mask;
      cache->flush_bits &= ~lpac_mask;
      cmd->lpac_flush_bits = (enum tu_cmd_flush_bits)0;
   }
   if (!lf)
      return;

   if (lf & TU_CMD_FLAG_CACHE_CLEAN) {
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_CLEAN);
      cmd->state.cs_buf_uche_dirty = false;
   }
   if (lf & TU_CMD_FLAG_CACHE_INVALIDATE)
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
   if (CHIP >= A7XX && (lf & TU_CMD_FLAG_CCHE_INVALIDATE) &&
       !(lf & TU_CMD_FLAG_CACHE_INVALIDATE)) {
      /* PONS v119h: CP_CCHE_INVALIDATE is not in the silicon-verified LPAC
       * packet set; a UCHE invalidate also invalidates CCHE (see
       * tu_emit_cache_flush), so use WFI + CACHE_INVALIDATE event instead. */
      tu_cs_emit_wfi(cs);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
   }
   if (lf & TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE) {
      if (CHIP < A8XX) {
         tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP, .cs_bindless = CHIP == A6XX ? 0x1f : 0xff));
      }
      tu_cs_emit_regs(cs, A6XX_SP_CS_BINDLESS_INVALIDATE(1));
   }
   if (lf & TU_CMD_FLAG_WAIT_MEM_WRITES)
      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   if (lf & TU_CMD_FLAG_WAIT_FOR_IDLE)
      tu_cs_emit_wfi(cs);
   if (lf & TU_CMD_FLAG_WAIT_FOR_ME)
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
}

template <chip CHIP>
static void
tu_lpac_seal_impl(struct tu_cmd_buffer *cmd)
{
   if (cmd->lpac_sealed)
      return;
   cmd->lpac_sealed = true;
   cmd->lpac_active = false;
   if (!cmd->lpac_started)
      return;
   tu_emit_event_write<CHIP>(cmd, &cmd->lpac_cs, FD_CACHE_CLEAN);
   tu_cs_emit_wfi(&cmd->lpac_cs);
   tu_cs_emit_pkt7(&cmd->lpac_cs, CP_WAIT_MEM_WRITES, 0);
   tu_cs_end(&cmd->lpac_cs);

   cmd->state.cache.flush_bits |= TU_CMD_FLAG_CACHE_INVALIDATE | TU_CMD_FLAG_WAIT_FOR_IDLE;
   if (pons_lpac_v2())
      cmd->state.cache.flush_bits |= TU_CMD_FLAG_CCHE_INVALIDATE;
   cmd->state.cs_pipeline_dirty = true;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
}

template <chip CHIP>
static void
tu6_reinit_split_cs(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   if (CHIP >= A7XX) {
      tu7_thread_control(cs, CP_SET_THREAD_BOTH);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_COLOR);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_DEPTH);
      tu_emit_event_write<CHIP>(cmd, cs, FD_LRZ_INVALIDATE);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
      tu_cs_emit_wfi(cs);
   }
   tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true, .hs_state = true, .ds_state = true,
         .gs_state = true, .fs_state = true, .cs_state = true,
         .cs_uav = true, .gfx_uav = true,
         .cs_shared_const = true, .gfx_shared_const = true,
         .cs_bindless = CHIP == A6XX ? 0x1f : 0xff,
         .gfx_bindless = CHIP == A6XX ? 0x1f : 0xff));
   tu_cs_emit_wfi(cs);
   tu6_init_static_regs<CHIP>(cmd->device, cs);
   tu_init_hw_rp<CHIP>(cs);
   emit_rb_ccu_cntl<CHIP>(cs, cmd->device, false);
   emit_vpc_attr_buf<CHIP>(cs, cmd->device, false);
   cmd->state.ccu_state = TU_CMD_CCU_SYSMEM;
   tu_disable_draw_states(cmd, cs);
   tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
   tu_cs_emit_qw(cs, cmd->device->bin_preamble_entry.bo->iova +
                     cmd->device->bin_preamble_entry.offset);
   tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(cmd->device->bin_preamble_entry.size / sizeof(uint32_t)) |
                  CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));
   if (CHIP >= A7XX) {
      tu7_thread_control(cs, CP_SET_THREAD_BV);
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, cmd->device->bin_preamble_bv_entry.bo->iova +
                        cmd->device->bin_preamble_bv_entry.offset);
      tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(cmd->device->bin_preamble_bv_entry.size / sizeof(uint32_t)) |
                     CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));
      tu7_thread_control(cs, CP_SET_THREAD_BOTH);
   }
   cmd->state.cs_pipeline_dirty = true;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
}

void
tu_lpac_emit_flushes(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   switch (cmd->device->physical_device->info->chip) {
   case 6: tu6_emit_lpac_flushes_impl<A6XX>(cmd, cs); break;
   case 7: tu6_emit_lpac_flushes_impl<A7XX>(cmd, cs); break;
   case 8: tu6_emit_lpac_flushes_impl<A8XX>(cmd, cs); break;
   default: break;
   }
}

struct tu_cs *
tu_lpac_acquire_cs(struct tu_cmd_buffer *cmd)
{
   if (!cmd->lpac_started) {
      cmd->lpac_started = true;
      cmd->lpac_bound_shader = NULL;
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
      switch (cmd->device->physical_device->info->chip) {
      case 6: tu6_init_lpac_cs<A6XX>(cmd, &cmd->lpac_cs); break;
      case 7: tu6_init_lpac_cs<A7XX>(cmd, &cmd->lpac_cs); break;
      case 8: tu6_init_lpac_cs<A8XX>(cmd, &cmd->lpac_cs); break;
      default: break;
      }
   }
   return &cmd->lpac_cs;
}

#include <dlfcn.h>
static void
pons_lpac_seal_note(uintptr_t ra)
{
   static struct { uintptr_t off; uint32_t n; } tab[48];
   static uint32_t total;
   static pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
   Dl_info di = {};
   uintptr_t off = ra;
   if (dladdr((void *)ra, &di) && di.dli_fbase)
      off = ra - (uintptr_t)di.dli_fbase;
   pthread_mutex_lock(&mtx);
   unsigned i;
   for (i = 0; i < 48 && tab[i].n && tab[i].off != off; i++) ;
   if (i < 48) { tab[i].off = off; tab[i].n++; }
   if ((++total % 1500) == 0) {
      fprintf(stderr, "[TU_LPAC] SEAL-HIST total=%u:", total);
      for (unsigned j = 0; j < 48 && tab[j].n; j++)
         fprintf(stderr, " +0x%lx=%u", (unsigned long)tab[j].off, tab[j].n);
      fprintf(stderr, "\n");
   }
   pthread_mutex_unlock(&mtx);
}

void
pons_lpac_trace(struct tu_cmd_buffer *cmd, const char *tag)
{
   if (cmd->pons_c4.armed && !cmd->pons_c4.decided)   /* PONS v128 C4 */
      pons_c4_on_op(cmd, tag);
   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_op(cmd, tag);
   if (__builtin_expect((cmd->pons_csf.any_armed || cmd->pons_csf.any_skip) && !cmd->pons_csf.in_g2, 0)) /* PONS v131 CS */
      pons_csf_on_op(cmd, tag);
   if (__builtin_expect(cmd->pons_c2b.armed && !cmd->pons_c2b.decided &&
                        cmd->pons_c2b.ended, 0))   /* PONS v130 C2b */
      pons_c2b_on_op(cmd, tag);
   if (__builtin_expect((cmd->pons_c5.armed && !cmd->pons_c5.decided) ||
                        cmd->pons_c5.skip_on, 0))   /* PONS v131 C5 */
      pons_c5_on_op(cmd, tag);
   if (__builtin_expect((cmd->pons_sb.any_armed || cmd->pons_sb.any_skip) &&
                        !cmd->pons_sb.in_fused && !cmd->pons_sb.in_g2, 0))   /* PONS v133 SSR-Blur */
      pons_sb_on_op(cmd, tag);
   if (cmd->pons_c1.armed && !cmd->pons_c1.decided && !cmd->pons_c1.rp_seen) {
      cmd->pons_c1.btw[cmd->pons_c1.nbtw & 7] = tag;
      cmd->pons_c1.nbtw++;
   }
   if (cmd->pons_c2.armed && !cmd->pons_c2.decided && cmd->pons_c2.prod_ended &&
       !cmd->pons_c2.rp_seen) {   /* PONS v127 C2 */
      cmd->pons_c2.btw[cmd->pons_c2.nbtw & 7] = tag;
      cmd->pons_c2.nbtw++;
   }
   if (!pons_lpac_log_enabled() || cmd->lpac_trace_done)
      return;
   uint8_t n = cmd->lpac_trace_len;
   if (n && cmd->lpac_trace[n - 1] == tag && cmd->lpac_trace_rep[n - 1] < 65535) {
      cmd->lpac_trace_rep[n - 1]++;
      return;
   }
   if (n >= 96)
      return;
   cmd->lpac_trace[n] = tag;
   cmd->lpac_trace_rep[n] = 1;
   cmd->lpac_trace_len = n + 1;
}

void
pons_lpac_trace_print(struct tu_cmd_buffer *cmd, unsigned sub, unsigned cb)
{
   char buf[2048];
   size_t o = 0;
   for (unsigned i = 0; i < cmd->lpac_trace_len && o < sizeof(buf) - 48; i++) {
      const char *t = cmd->lpac_trace[i];
      if (!strncmp(t, "tu_Cmd", 6)) t += 6;
      if (cmd->lpac_trace_rep[i] > 1)
         o += snprintf(buf + o, sizeof(buf) - o, "%s*%u ", t, cmd->lpac_trace_rep[i]);
      else
         o += snprintf(buf + o, sizeof(buf) - o, "%s ", t);
   }
   buf[o] = 0;
   fprintf(stderr, "[TU_LPAC] TRACE sub=%u cb=%u: %s\n", sub, cb, buf);
}

/* barrier tag: B<src><dst> (L if any image layout change); nibble bits:
 * 1=transfer 2=compute 4=graphics 8=all/top/bottom/host */
static unsigned
pons_stage_cls(VkPipelineStageFlags2 s)
{
   unsigned c = 0;
   if (s & (VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT |
            VK_PIPELINE_STAGE_2_BLIT_BIT | VK_PIPELINE_STAGE_2_RESOLVE_BIT |
            VK_PIPELINE_STAGE_2_CLEAR_BIT))
      c |= 1;
   if (s & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)
      c |= 2;
   if (s & (VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
            VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
            VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
            VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
            VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
            VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT))
      c |= 4;
   if (s & (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_HOST_BIT))
      c |= 8;
   return c;
}

const char *
pons_barrier_tag(const VkDependencyInfo *dep)
{
   static char tab[512][6];
   static bool init = false;
   if (!init) {
      for (int i = 0; i < 512; i++)
         snprintf(tab[i], sizeof(tab[i]), "%c%x%x", (i & 256) ? 'L' : 'B', (i >> 4) & 15, i & 15);
      init = true;
   }
   unsigned s = 0, dd = 0, lay = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      s |= pons_stage_cls(dep->pMemoryBarriers[i].srcStageMask);
      dd |= pons_stage_cls(dep->pMemoryBarriers[i].dstStageMask);
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      s |= pons_stage_cls(dep->pBufferMemoryBarriers[i].srcStageMask);
      dd |= pons_stage_cls(dep->pBufferMemoryBarriers[i].dstStageMask);
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      s |= pons_stage_cls(dep->pImageMemoryBarriers[i].srcStageMask);
      dd |= pons_stage_cls(dep->pImageMemoryBarriers[i].dstStageMask);
      if (dep->pImageMemoryBarriers[i].oldLayout != dep->pImageMemoryBarriers[i].newLayout)
         lay = 1;
   }
   return tab[(lay << 8) | ((s & 15) << 4) | (dd & 15)];
}

__attribute__((noinline)) void
tu_lpac_seal(struct tu_cmd_buffer *cmd)
{
   if (cmd->lpac_sealed)
      return;
   if (pons_lpac_log_enabled()) {
      uintptr_t ra = (uintptr_t)__builtin_return_address(0);
      cmd->lpac_seal_ra = ra;
      pons_lpac_seal_note(ra);
   }
   switch (cmd->device->physical_device->info->chip) {
   case 6: tu_lpac_seal_impl<A6XX>(cmd); break;
   case 7: tu_lpac_seal_impl<A7XX>(cmd); break;
   case 8: tu_lpac_seal_impl<A8XX>(cmd); break;
   default: cmd->lpac_sealed = true; cmd->lpac_active = false; break;
   }
}

template <chip CHIP>
static void
tu_emit_bin_preamble(struct tu_device *dev, struct tu_cs *cs, bool bv)
{
   tu6_init_static_regs<CHIP>(dev, cs);

   if (!bv)
      emit_rb_ccu_cntl<CHIP>(cs, dev, true);
   emit_vpc_attr_buf<CHIP>(cs, dev, true);

   if (CHIP >= A7XX && !bv) {
      tu7_emit_tile_render_begin_regs<CHIP>(cs);
   }

   if (CHIP == A6XX) {
      cs->mem_to_reg(A6XX_VSC_CHANNEL_VISIBILITY_REG(0),
                     dev->global_bo->iova + gb_offset(vsc_state),
                     { .cnt = 32 });
   }
}

VkResult
tu_init_bin_preamble(struct tu_device *device)
{
   struct tu_cs preamble_cs;
   VkResult result = tu_cs_begin_sub_stream(&device->sub_cs, 256, &preamble_cs);
   if (result != VK_SUCCESS)
      return vk_startup_errorf(device->instance, result, "bin restore");

   TU_CALLX(device, tu_emit_bin_preamble)(device, &preamble_cs, false);

   device->bin_preamble_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);

   if (device->physical_device->info->chip >= 7) {
      result = tu_cs_begin_sub_stream(&device->sub_cs, 256, &preamble_cs);
      if (result != VK_SUCCESS)
         return vk_startup_errorf(device->instance, result, "bin restore");

      TU_CALLX(device, tu_emit_bin_preamble)(device, &preamble_cs, true);

      device->bin_preamble_bv_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);
   }

   uint32_t switch_away_size = device->autotune->get_switch_away_amble_size();
   if (switch_away_size > 0) {
      result = tu_cs_begin_sub_stream(&device->sub_cs, switch_away_size, &preamble_cs);
      if (result != VK_SUCCESS)
         return vk_startup_errorf(device->instance, result, "switch away amble");

      device->autotune->emit_switch_away_amble(&preamble_cs);
      device->switch_away_amble_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);
   }

   uint32_t switch_back_size = device->autotune->get_switch_back_amble_size();
   if (switch_back_size > 0) {
      result = tu_cs_begin_sub_stream(&device->sub_cs, switch_back_size, &preamble_cs);
      if (result != VK_SUCCESS)
         return vk_startup_errorf(device->instance, result, "switch back amble");

      device->autotune->emit_switch_back_amble(&preamble_cs);
      device->switch_back_amble_entry = tu_cs_end_sub_stream(&device->sub_cs, &preamble_cs);
   }

   device->autotune->init_reset_rp_hash_draw_state();

   return VK_SUCCESS;
}

template <chip CHIP>
void
tu_init_hw_rp(struct tu_cs *cs)
{
   if (CHIP >= A7XX) {
      tu_cs_emit_regs(cs, VPC_UNKNOWN_CNTL(CHIP));
      tu_cs_emit_regs(cs, RB_A2D_DEST_BUFFER_ARRAY_PITCH(CHIP));
   }
}
TU_GENX(tu_init_hw_rp);

template <chip CHIP>
static void
tu_init_hw(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   cmd->state.wf_cmd_iova1 = 0;
   struct tu_device *dev = cmd->device;
   const struct tu_physical_device *phys_dev = dev->physical_device;

   if (CHIP == A6XX) {
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
   } else {
      tu7_thread_control(cs, CP_SET_THREAD_BOTH);

      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_COLOR);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_INVALIDATE_DEPTH);
      tu_emit_event_write<CHIP>(cmd, cs, FD_LRZ_INVALIDATE);
      tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
      tu_cs_emit_wfi(cs);
   }

   tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true,
         .hs_state = true,
         .ds_state = true,
         .gs_state = true,
         .fs_state = true,
         .cs_state = true,
         .cs_uav = true,
         .gfx_uav = true,
         .cs_shared_const = true,
         .gfx_shared_const = true,
         .cs_bindless = CHIP == A6XX ? 0x1f : 0xff,
         .gfx_bindless = CHIP == A6XX ? 0x1f : 0xff,));

   tu_cs_emit_wfi(cs);

   if (dev->dbg_cmdbuf_stomp_cs) {
      tu_cs_emit_call(cs, dev->dbg_cmdbuf_stomp_cs);
   }

   cmd->state.cache.pending_flush_bits &=
      ~(TU_CMD_FLAG_WAIT_FOR_IDLE | TU_CMD_FLAG_CACHE_INVALIDATE);

   tu6_init_static_regs<CHIP>(cmd->device, cs);
   tu_init_hw_rp<CHIP>(cs);

   emit_rb_ccu_cntl<CHIP>(cs, cmd->device, false);
   emit_vpc_attr_buf<CHIP>(cs, cmd->device, false);
   cmd->state.ccu_state = TU_CMD_CCU_SYSMEM;

   tu_disable_draw_states(cmd, cs);

   if (FD_QUIRK(phys_dev->info, QCTDD09112208_cmdbuf_start_cs)) {
      tu_cs_reserve(cs, 3 + 4);
      tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 2);
      tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                     CP_COND_REG_EXEC_0_BR | CP_COND_REG_EXEC_0_LPAC);
      tu_cs_emit(cs, RENDER_MODE_CP_COND_REG_EXEC_1_DWORDS(4));
      tu_cs_emit_ib(cs, &dev->cmdbuf_QCTDD09112208_cmdbuf_start_cs_entry);
   }

   if (CHIP >= A7XX) {
      if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
         tu_cs_set_writeable(cs, true);

      /* This sets the amount BV is allowed to be ahead of BR when we do
       * BV_WAIT_FOR_BR. By setting it based on the vis stream count we
       * prevent write-after-read races with the vis stream.
       */
      tu_cs_emit_pkt7(cs, CP_BV_BR_COUNT_OPS, 2);
      tu_cs_emit(cs, CP_BV_BR_COUNT_OPS_0_OP(PIPE_SET_BR_OFFSET));

      struct tu_vis_stream_patchpoint *patchpoint =
         &cmd->vis_stream_count_patchpoint;
      patchpoint->data = cs->cur;
      patchpoint->iova = tu_cs_get_cur_iova(cs);
      tu_cs_emit(cs, 1);

      if (cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
         tu_cs_set_writeable(cs, false);

      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }

   bool track_preempt_latency = dev->autotune->emit_preempt_latency_tracking_setup(cmd, cs);

   tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
   tu_cs_emit_qw(cs, cmd->device->bin_preamble_entry.bo->iova +
                     cmd->device->bin_preamble_entry.offset);
   tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(cmd->device->bin_preamble_entry.size /
                                        sizeof(uint32_t)) |
                  CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));

   if (CHIP >= A7XX) {
      tu7_thread_control(cs, CP_SET_THREAD_BV);

      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, cmd->device->bin_preamble_bv_entry.bo->iova +
                        cmd->device->bin_preamble_bv_entry.offset);
      tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(cmd->device->bin_preamble_bv_entry.size /
                                           sizeof(uint32_t)) |
                     CP_SET_AMBLE_2_TYPE(BIN_PREAMBLE_AMBLE_TYPE));

      tu7_thread_control(cs, CP_SET_THREAD_BOTH);

      tu7_set_pred_mask(cs, (1u << TU_PREDICATE_VTX_STATS_RUNNING) |
                            (1u << TU_PREDICATE_VTX_STATS_NOT_RUNNING),
                            (1u << TU_PREDICATE_VTX_STATS_NOT_RUNNING));
   }

   if (dev->switch_back_amble_entry.size > 0 && track_preempt_latency) {
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, dev->switch_back_amble_entry.bo->iova + dev->switch_back_amble_entry.offset);
      tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(dev->switch_back_amble_entry.size / sizeof(uint32_t)) |
                        CP_SET_AMBLE_2_TYPE(PREAMBLE_AMBLE_TYPE));
   } else {
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, 0);
      tu_cs_emit(cs, CP_SET_AMBLE_2_TYPE(PREAMBLE_AMBLE_TYPE));
   }
   
   if (dev->switch_away_amble_entry.size > 0 && track_preempt_latency) {
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, dev->switch_away_amble_entry.bo->iova + dev->switch_away_amble_entry.offset);
      tu_cs_emit(cs, CP_SET_AMBLE_2_DWORDS(dev->switch_away_amble_entry.size / sizeof(uint32_t)) |
                        CP_SET_AMBLE_2_TYPE(POSTAMBLE_AMBLE_TYPE));
   } else {
      tu_cs_emit_pkt7(cs, CP_SET_AMBLE, 3);
      tu_cs_emit_qw(cs, 0);
      tu_cs_emit(cs, CP_SET_AMBLE_2_TYPE(POSTAMBLE_AMBLE_TYPE));
   }

   if (CHIP >= A7XX) {
      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }

   tu_cs_sanity_check(cs);
   if (__builtin_expect(pons_wf_enabled(), 0) && cs == &cmd->cs) {
      uint64_t wf_i0 = 0, wf_i1 = 0;
      if (pons_wf_alloc(cmd->device, PONS_WF_CMDBUF, 0, 0, &wf_i0, &wf_i1)) {
         cs->reg_to_mem(wf_i0, CP_ALWAYS_ON_COUNTER(CHIP));
         cmd->state.wf_cmd_iova1 = wf_i1;
      }
   }
}

bool
tu_enable_fdm_offset(struct tu_cmd_buffer *cmd)
{
   if (!cmd->state.pass)
      return false;

   if (!cmd->state.pass->has_fdm)
      return false;

   unsigned fdm_a = cmd->state.pass->fragment_density_map.attachment;
   if (fdm_a == VK_ATTACHMENT_UNUSED)
      return TU_DEBUG(FDM_OFFSET);

   const struct tu_image_view *fdm = cmd->state.attachments[fdm_a];
   return fdm->image->vk.create_flags &
      VK_IMAGE_CREATE_FRAGMENT_DENSITY_MAP_OFFSET_BIT_EXT;
}

template <chip CHIP>
static void
update_vsc_pipe(struct tu_cmd_buffer *cmd,
                struct tu_cs *cs,
                uint32_t num_vsc_pipes)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);

   tu_cs_emit_regs(cs,
                   VSC_BIN_SIZE(CHIP, .binw = tiling->tile0.width,
                                     .binh = tiling->tile0.height));

   tu_cs_emit_regs(cs,
                   A6XX_VSC_EXPANDED_BIN_CNTL(.nx = vsc->tile_count.width,
                                              .ny = vsc->tile_count.height));

   tu_cs_emit_pkt4(cs, REG_A6XX_VSC_PIPE_CONFIG_REG(0), num_vsc_pipes);
   tu_cs_emit_array(cs, vsc->pipe_config, num_vsc_pipes);

   tu_cs_emit_regs(cs,
                   A6XX_VSC_PIPE_DATA_PRIM_STRIDE(cmd->vsc_prim_strm_pitch),
                   A6XX_VSC_PIPE_DATA_PRIM_LENGTH(cmd->vsc_prim_strm_pitch - VSC_PAD));

   tu_cs_emit_regs(cs,
                   A6XX_VSC_PIPE_DATA_DRAW_STRIDE(cmd->vsc_draw_strm_pitch),
                   A6XX_VSC_PIPE_DATA_DRAW_LENGTH(cmd->vsc_draw_strm_pitch - VSC_PAD));

   if (CHIP >= A7XX)
      tu_cs_emit_regs(cs, VSC_UNKNOWN_0D08(CHIP, 0));
}

static void
emit_vsc_overflow_test(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);
   const uint32_t used_pipe_count =
      vsc->pipe_count.width * vsc->pipe_count.height;

   for (int i = 0; i < used_pipe_count; i++) {
      cs->cond_write(tu_gpuva(global_iova(cmd, vsc_draw_overflow)),
                     A6XX_VSC_PIPE_DATA_DRAW_SIZE_REG(i), {
                        .function = WRITE_GE,
                        .ref = cmd->vsc_draw_strm_pitch - VSC_PAD,
                        .write_data = cmd->vsc_draw_strm_pitch,
                      });

      cs->cond_write(tu_gpuva(global_iova(cmd, vsc_prim_overflow)),
                     A6XX_VSC_PIPE_DATA_PRIM_SIZE_REG(i), {
                        .function = WRITE_GE,
                        .ref = cmd->vsc_prim_strm_pitch - VSC_PAD,
                        .write_data = cmd->vsc_prim_strm_pitch,
                      });
   }

   tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
}

template <chip CHIP>
static void
tu6_emit_binning_pass(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                      const VkOffset2D *fdm_offsets, bool use_cb,
                      tu_autotune::rp_ctx_t rp_ctx)
{
   struct tu_physical_device *phys_dev = cmd->device->physical_device;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_tiling_config *tiling = cmd->state.tiling;

   cmd->device->autotune->begin_binning(cs, rp_ctx);

   /* If this command buffer may be executed multiple times, then
    * viewports/scissor states may have been changed by previous executions
    * and we need to reset them before executing the binning IB. With FDM
    * offset the viewport also needs to be transformed during the binning
    * phase.
    */
   if ((!(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) ||
        fdm_offsets) && cmd->fdm_bin_patchpoints.size != 0) {
      unsigned num_views = tu_fdm_num_layers(cmd);
      struct tu_tile_config dummy_config = {};
      VkRect2D bins[num_views];
      VkOffset2D frag_offsets[num_views];
      for (unsigned i = 0; i < num_views; i++) {
         dummy_config.frag_areas[i] = (VkExtent2D) { 1, 1 };
         frag_offsets[i] = (VkOffset2D) { 0, 0 };
         if (fdm_offsets && !cmd->state.rp.shared_viewport) {
            /* We need to shift over the viewport and scissor during the
             * binning pass to match the shift applied when rendering. The way
             * to do this is to make the per-view bin start negative. In the
             * actual rendering pass, the per-view bin start is shifted in a
             * negative direction but the first bin is clipped so that the bin
             * start is never negative, but we need to do this to avoid
             * clipping the user scissor to a non-zero common bin start. We
             * skip patching load/store below in order to avoid patching loads
             * and stores to a crazy negative-offset bin. The parts of the
             * framebuffer left or above the origin correspond to the
             * non-visible parts of the left or top bins that will be
             * discarded. The framebuffer still needs to extend to the
             * original bottom and right, to avoid incorrectly clipping the
             * user scissor, so we need to add to the width and height to
             * compensate.
             */
            VkOffset2D bin_offset = tu_bin_offset(fdm_offsets[i], tiling);
            bins[i] = {
               { -bin_offset.x, -bin_offset.y },
               { fb->width + bin_offset.x, fb->height + bin_offset.y },
            };
         } else {
            bins[i] = { { 0, 0 }, { fb->width, fb->height } };
         }
      }
      util_dynarray_foreach (&cmd->fdm_bin_patchpoints,
                             struct tu_fdm_bin_patchpoint, patch) {
         if (patch->flags & TU_FDM_SKIP_BINNING)
            continue;
         tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + patch->size);
         tu_cs_emit_qw(cs, patch->iova);
         patch->apply(cmd, cs, patch->data, (VkOffset2D) {0, 0}, frag_offsets,
                      num_views, &dummy_config, bins, true);
      }

      tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   }

   uint32_t width = fb->width + (fdm_offsets ? tiling->tile0.width : 0);
   uint32_t height = fb->height + (fdm_offsets ? tiling->tile0.height : 0);

   tu6_emit_window_scissor<CHIP>(cs, 0, 0, width - 1, height - 1);

   tu_set_render_mode<CHIP>(cs, {RM6_BIN_VISIBILITY});

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, 0x1);

   tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   tu_cs_emit(cs, 0x1);

   tu_cs_emit_wfi(cs);

   tu_cs_emit_regs(cs,
                   A6XX_VFD_RENDER_MODE(.render_mode = BINNING_PASS));

   update_vsc_pipe<CHIP>(cmd, cs, phys_dev->info->num_vsc_pipes);

   tu_emit_event_write<CHIP>(cmd, cs, FD_VSC_BINNING_START);

   tu_cs_emit_regs(cs,
                   A6XX_RB_WINDOW_OFFSET(.x = 0, .y = 0));

   tu_cs_emit_regs(cs,
                   A6XX_TPL1_WINDOW_OFFSET(.x = 0, .y = 0));

   if (use_cb)
      trace_start_concurrent_binning_ib(&cmd->trace, cs, cmd);
   else
      trace_start_binning_ib(&cmd->trace, cs, cmd);

   /* emit IB to binning drawcmds: */
   tu_cs_emit_call(cs, &cmd->draw_cs);

   tu_clone_trace_range<CHIP>(cmd, cs, &cmd->trace, cmd->trace_renderpass_start, u_trace_end_iterator(&cmd->rp_trace));

   if (use_cb)
      trace_end_concurrent_binning_ib(&cmd->trace, cs);
   else
      trace_end_binning_ib(&cmd->trace, cs);

   /* switching from binning pass to GMEM pass will cause a switch from
    * PROGRAM_BINNING to PROGRAM, which invalidates const state (XS_CONST states)
    * so make sure these states are re-emitted
    * (eventually these states shouldn't exist at all with shader prologue)
    * only VS and GS are invalidated, as FS isn't emitted in binning pass,
    * and we don't use HW binning when tesselation is used
    */
   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                  CP_SET_DRAW_STATE__0_DISABLE |
                  CP_SET_DRAW_STATE__0_GROUP_ID(TU_DRAW_STATE_CONST));
   tu_cs_emit(cs, CP_SET_DRAW_STATE__1_ADDR_LO(0));
   tu_cs_emit(cs, CP_SET_DRAW_STATE__2_ADDR_HI(0));

   if (cmd->fdm_bin_patchpoints.size != 0) {
      /* TU_DYNAMIC_STATE_RAST has CP_COND_REG_EXEC_0_BINNING when pipeline supports FDM */
      tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
      tu_cs_emit(cs, CP_SET_DRAW_STATE__0_COUNT(0) |
                        CP_SET_DRAW_STATE__0_DISABLE |
                        CP_SET_DRAW_STATE__0_GROUP_ID(TU_DRAW_STATE_DYNAMIC + TU_DYNAMIC_STATE_RAST));
      tu_cs_emit(cs, CP_SET_DRAW_STATE__1_ADDR_LO(0));
      tu_cs_emit(cs, CP_SET_DRAW_STATE__2_ADDR_HI(0));
   }

   tu_emit_event_write<CHIP>(cmd, cs, FD_VSC_BINNING_END);

   /* This flush is probably required because the VSC, which produces the
    * visibility stream, is a client of UCHE, whereas the CP needs to read the
    * visibility stream (without caching) to do draw skipping. The
    * WFI+WAIT_FOR_ME combination guarantees that the binning commands
    * submitted are finished before reading the VSC regs (in
    * emit_vsc_overflow_test) or the VSC_DATA buffer directly (implicitly as
    * part of draws).
    */
   tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_CLEAN);

   tu_cs_emit_wfi(cs);

   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

   emit_vsc_overflow_test(cmd, cs);

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, 0x0);

   tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   tu_cs_emit(cs, 0x0);

   cmd->device->autotune->end_binning(cs, rp_ctx);
}

template <chip CHIP>
static struct tu_draw_state
tu_emit_input_attachments(struct tu_cmd_buffer *cmd,
                          const struct tu_subpass *subpass,
                          bool gmem)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   uint32_t layers = MAX2(cmd->state.framebuffer->layers,
                          cmd->state.pass->num_views);

   /* note: we can probably emit input attachments just once for the whole
    * renderpass, this would avoid emitting both sysmem/gmem versions
    *
    * emit two texture descriptors for each input, as a workaround for
    * d24s8/d32s8, which can be sampled as both float (depth) and integer (stencil)
    * tu_shader lowers uint input attachment loads to use the 2nd descriptor
    * in the pair
    * TODO: a smarter workaround
    */

   if (!subpass->input_count)
      return (struct tu_draw_state) {};

   struct tu_cs_memory texture;
   VkResult result = tu_cs_alloc(&cmd->sub_cs, subpass->input_count * 2,
                                 FDL6_TEX_CONST_DWORDS, &texture);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct tu_draw_state) {};
   }

   for (unsigned i = 0; i < subpass->input_count * 2; i++) {
      uint32_t a = subpass->input_attachments[i / 2].attachment;
      if (a == VK_ATTACHMENT_UNUSED)
         continue;

      const struct tu_image_view *iview = cmd->state.attachments[a];
      const struct tu_render_pass_attachment *att =
         &cmd->state.pass->attachments[a];
      uint32_t dst[FDL6_TEX_CONST_DWORDS];
      uint32_t gmem_offset = tu_attachment_gmem_offset(cmd, att, 0);
      uint32_t cpp = att->cpp;

      memcpy(dst, iview->view.descriptor, FDL6_TEX_CONST_DWORDS * 4);

      /* Cube descriptors require a different sampling instruction in shader,
       * however we don't know whether image is a cube or not until the start
       * of a renderpass. We have to patch the descriptor to make it compatible
       * with how it is sampled in shader.
       */
      enum a6xx_tex_type tex_type = tu_desc_get_type<CHIP>(dst);
      if (tex_type == A6XX_TEX_CUBE) {
         tu_desc_set_type<CHIP>(dst, A6XX_TEX_2D);

         uint32_t depth = tu_desc_get_depth<CHIP>(dst);
         tu_desc_set_depth<CHIP>(dst, depth * 6);
      }

      if (i % 2 == 1 && att->format == VK_FORMAT_D24_UNORM_S8_UINT) {
         /* note this works because spec says fb and input attachments
          * must use identity swizzle
          *
          * Also we clear swap to WZYX.  This is because the view might have
          * picked XYZW to work better with border colors.
          */
         tu_desc_set_swap<CHIP>(dst, WZYX);
         if (!cmd->device->physical_device->info->props.has_z24uint_s8uint) {
            tu_desc_set_format<CHIP>(dst, FMT6_8_8_8_8_UINT);
            tu_desc_set_swiz<CHIP>(dst, tu_swiz(W, 0, 0, 1));
         } else {
            tu_desc_set_format<CHIP>(dst, FMT6_Z24_UINT_S8_UINT);
            tu_desc_set_swiz<CHIP>(dst, tu_swiz(Y, 0, 0, 1));
         }
      }

      if (i % 2 == 1 && att->format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
         const struct fdl6_view *stencil_fdl_view = tu_image_view_fdl_view(iview, true);

         tu_desc_set_format<CHIP>(dst, FMT6_8_UINT);
         tu_desc_set_min_line_offset<CHIP>(dst, 0);
         tu_desc_set_tex_line_offset<CHIP>(dst, stencil_fdl_view->pitch);
         tu_desc_set_addr<CHIP>(dst, stencil_fdl_view->base_addr);
         tu_desc_set_array_slice_offset<CHIP>(dst, 0);
         tu_desc_set_ubwc<CHIP>(dst, 0);

         cpp = att->samples;
         gmem_offset = att->gmem_offset_stencil[cmd->state.gmem_layout];
      }

      if (!gmem || !subpass->input_attachments[i / 2].patch_input_gmem ||
          /* Skip GMEM patching when tiling is impossible as we may get
           * assertion failures from register packing below.
           */
          !tiling->possible) {
         memcpy(&texture.map[i * FDL6_TEX_CONST_DWORDS], dst, sizeof(dst));
         continue;
      }

      /* patched for gmem */
      tu_desc_set_tile_mode<CHIP>(dst, TILE6_2);

      if (!iview->view.is_mutable)
         tu_desc_set_swap<CHIP>(dst, WZYX);

      /* If FDM offset is used, the last row and column extend beyond the
       * framebuffer but are shifted over when storing. Expand the width and
       * height to account for that.
       */
      if (tu_enable_fdm_offset(cmd)) {
         uint32_t width, height;

         tu_desc_get_dim<CHIP>(dst, &width, &height);
         width += cmd->state.tiling->tile0.width;
         height += cmd->state.tiling->tile0.height;
         tu_desc_set_dim<CHIP>(dst, width, height);
      }

      tu_desc_set_type<CHIP>(dst, A6XX_TEX_2D);
      tu_desc_set_min_line_offset<CHIP>(dst, 0);
      tu_desc_set_tex_line_offset<CHIP>(dst, tiling->tile0.width * cpp);
      tu_desc_set_ubwc<CHIP>(dst, 0);
      /* Note: it seems the HW implicitly calculates the array pitch, except
       * when rendering to sysmem (i.e. in a custom resolve subpass). We only
       * guarantee the pitch is valid when there is more than 1 layer, so skip
       * emitting it otherwise to avoid asserts.
       */
      if (layers > 1) {
         uint32_t array_pitch = tiling->tile0.width * tiling->tile0.height * cpp;
         tu_desc_set_array_slice_offset<CHIP>(dst, array_pitch);
      } else {
         tu_desc_set_array_slice_offset<CHIP>(dst, 0);
      }

      uint64_t va = gmem_offset;
      if (CHIP < A8XX) {
         /* For gen8, address is simply gmem_offset if tile_mode is gmem
         * tiling (TILE6_2)
         */
         va += cmd->device->physical_device->gmem_base;
      }

      tu_desc_set_addr<CHIP>(dst, va);

      memcpy(&texture.map[i * FDL6_TEX_CONST_DWORDS], dst, sizeof(dst));
   }

   struct tu_cs cs;
   struct tu_draw_state ds = tu_cs_draw_state(&cmd->sub_cs, &cs, 9);

   tu_cs_emit_pkt7(&cs, CP_LOAD_STATE6_FRAG, 3);
   tu_cs_emit(&cs, CP_LOAD_STATE6_0_DST_OFF(0) |
                  CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                  CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                  CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_TEX) |
                  CP_LOAD_STATE6_0_NUM_UNIT(subpass->input_count * 2));
   tu_cs_emit_qw(&cs, texture.iova);

   tu_cs_emit_regs(&cs, A6XX_SP_PS_TEXMEMOBJ_BASE(.qword = texture.iova));

   tu_cs_emit_regs(&cs, A6XX_SP_PS_TSIZE(subpass->input_count * 2));

   assert(cs.cur == cs.end); /* validate draw state size */

   return ds;
}

template <chip CHIP>
static void
tu_set_input_attachments(struct tu_cmd_buffer *cmd, const struct tu_subpass *subpass)
{
   struct tu_cs *cs = &cmd->draw_cs;

   tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 6);
   tu_cs_emit_draw_state(cs, TU_DRAW_STATE_INPUT_ATTACHMENTS_GMEM,
                         tu_emit_input_attachments<CHIP>(cmd, subpass, true));
   tu_cs_emit_draw_state(cs, TU_DRAW_STATE_INPUT_ATTACHMENTS_SYSMEM,
                         tu_emit_input_attachments<CHIP>(cmd, subpass, false));
}

static void
tu_trace_start_render_pass(struct tu_cmd_buffer *cmd)
{
   if (!u_trace_enabled(&cmd->device->trace_context))
      return;

   uint32_t load_cpp = 0;
   uint32_t store_cpp = 0;
   uint32_t clear_cpp = 0;
   bool has_depth = false;
   char ubwc[MAX_RTS + 3];
   for (uint32_t i = 0; i < cmd->state.pass->attachment_count; i++) {
      const struct tu_render_pass_attachment *attachment =
         &cmd->state.pass->attachments[i];
      if (attachment->load) {
         load_cpp += attachment->cpp;
      }

      if (attachment->store) {
         store_cpp += attachment->cpp;
      }

      if (attachment->clear_mask) {
         clear_cpp += attachment->cpp;
      }

      has_depth |= vk_format_has_depth(attachment->format);
   }

   uint8_t ubwc_len = 0;
   const struct tu_subpass *subpass = &cmd->state.pass->subpasses[0];
   for (uint32_t i = 0; i < subpass->color_count; i++) {
      uint32_t att = subpass->color_attachments[i].attachment;
      ubwc[ubwc_len++] = att == VK_ATTACHMENT_UNUSED ? '-'
                         : cmd->state.attachments[att]->view.ubwc_enabled
                            ? 'y'
                            : 'n';
   }
   if (subpass->depth_used) {
      const struct tu_image_view *view = cmd->state.attachments[subpass->depth_stencil_attachment.attachment];
      ubwc[ubwc_len++] = '|';
      ubwc[ubwc_len++] = tu_image_view_fdl_view(view, false)->ubwc_enabled ? 'y' : 'n';
   }
   ubwc[ubwc_len] = '\0';

   uint32_t max_samples = 0;
   for (uint32_t i = 0; i < cmd->state.pass->subpass_count; i++) {
      max_samples = MAX2(max_samples, cmd->state.pass->subpasses[i].samples);
   }

   trace_start_render_pass(&cmd->trace, &cmd->cs, cmd, cmd->state.framebuffer,
                           cmd->state.tiling, max_samples, clear_cpp,
                           load_cpp, store_cpp, has_depth, ubwc, cmd->state.pass->has_msrtss,
                           cmd->state.rp.cb_disable_reason ? cmd->state.rp.cb_disable_reason : "");
}

template <chip CHIP>
static void
tu_trace_end_render_pass(struct tu_cmd_buffer *cmd, bool gmem,
                         struct tu_bin_layout_data *bin_info)
{
   if (!u_trace_enabled(&cmd->device->trace_context))
      return;

   uint32_t avg_per_sample_bandwidth =
      cmd->state.rp.drawcall_bandwidth_per_sample_sum /
      MAX2(cmd->state.rp.drawcall_count, 1);

   struct u_trace_address addr = {};
   if (cmd->state.lrz.image_view) {
      struct tu_image *image = cmd->state.lrz.image_view->image;
      addr.offset = image->iova +
                    image->lrz_layout.lrz_fc_offset +
                    offsetof(fd_lrzfc_layout<CHIP>, buffer[0].dir_track);
   }

   int32_t lrz_disabled_at_draw = cmd->state.rp.lrz_disable_reason
                                     ? cmd->state.rp.lrz_disabled_at_draw
                                     : -1;
   int32_t lrz_write_disabled_at_draw =
      cmd->state.rp.lrz_write_disable_reason
         ? cmd->state.rp.lrz_write_disabled_at_draw
         : -1;
   trace_end_render_pass(
      &cmd->trace, &cmd->cs, gmem,
      cmd->state.rp.force_render_mode_reason
         ? cmd->state.rp.force_render_mode_reason
         : "",
      cmd->state.rp.drawcall_count, avg_per_sample_bandwidth,
      cmd->state.lrz.valid,
      cmd->state.rp.lrz_disable_reason ? cmd->state.rp.lrz_disable_reason
                                       : "",
      lrz_disabled_at_draw,
      cmd->state.rp.lrz_write_disable_reason
         ? cmd->state.rp.lrz_write_disable_reason
         : "",
      lrz_write_disabled_at_draw, addr, bin_info);
}

static void
tu_renderpass_begin(struct tu_cmd_buffer *cmd)
{
   if (cmd->state.pass->warn_fdm_force_disabled) {
      trace_warning_fdm_force_disabled(&cmd->trace, &cmd->cs, cmd);
   }

   /* We need to re-emit any draw states that are patched in order for them to
    * be correctly added to the per-renderpass patchpoint list, even if they
    * are the same as before.
    */
   if (cmd->state.pass->has_fdm)
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;

   /* We need to re-emit MSAA at the beginning of every renderpass because it
    * isn't part of a draw state that gets automatically re-emitted.
    */
   BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES);
   /* PC_CNTL isn't a part of a draw state and may be changed
    * by blits.
    */
   BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   /* PC_RESTART_INDEX is emitted directly into draw_cs and must be re-emitted
    * for each renderpass.
    */
   BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_INDEX);

   cmd->state.fdm_enabled = cmd->state.pass->has_fdm;

   cmd->state.fdm_any_subsampled = false;
   cmd->state.fdm_custom_resolve_subsampled = false;

   for (unsigned i = 0; i < cmd->state.framebuffer->attachment_count; i++) {
      const struct tu_image_view *iview = cmd->state.attachments[i];
      if (iview && (iview->image->vk.create_flags &
                    VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT)) {
         cmd->state.fdm_any_subsampled = true;
      }
   }

   if (cmd->state.fdm_any_subsampled) {
      for (unsigned i = 0; i < cmd->state.pass->subpass_count; i++) {
         const struct tu_subpass *subpass = &cmd->state.pass->subpasses[i];
         if (!subpass->custom_resolve)
            continue;

         for (unsigned j = 0; j < subpass->color_count; j++) {
            uint32_t a = subpass->color_attachments[j].attachment;
            if (a == VK_ATTACHMENT_UNUSED)
               continue;
            const tu_image_view *iview = cmd->state.attachments[a];
            if (iview->image->vk.create_flags &
                VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT) {
               cmd->state.fdm_custom_resolve_subsampled = true;
               break;
            }
         }

         uint32_t a = subpass->depth_stencil_attachment.attachment;
         if (a != VK_ATTACHMENT_UNUSED) {
            const tu_image_view *iview = cmd->state.attachments[a];
            if (iview->image->vk.create_flags &
                VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT) {
               cmd->state.fdm_custom_resolve_subsampled = true;
            }
         }

         /* only one subpass can be custom resolve */
         break;
      }
   }
}

static inline bool
tu7_cb_disable_reason(bool disable_cb,
                      struct tu_cmd_buffer *cmd,
                      const char *reason)
{
   if (disable_cb && !cmd->state.rp.cb_disable_reason) {
      cmd->state.rp.cb_disable_reason = reason;
   }
   return disable_cb;
}

static bool
tu7_emit_concurrent_binning_start(struct tu_cmd_buffer *cmd,
                                  struct tu_cs *cs,
                                  bool disable_cb)
{
   static int s_sel_cb = -1;
   if (__builtin_expect(s_sel_cb < 0, 0)) {
      const char *scb = getenv("TU_SELECTIVE_CB");
      s_sel_cb = (scb && scb[0] == '1') ? 1 : 0;
   }
   if (s_sel_cb && !disable_cb) {
      bool depth_only = cmd->state.subpass &&
         cmd->state.subpass->color_count == 0 &&
         cmd->state.subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED;
      if (!depth_only)
         disable_cb = true;
   }
   if (tu7_cb_disable_reason(disable_cb, cmd, "disable_cb") ||
       /* LRZ can only be cleared via fast clear in BV. Disable CB if we can't
        * use it.
        */
       tu7_cb_disable_reason(
          (!cmd->state.lrz.fast_clear && cmd->state.lrz.image_view), cmd,
          "LRZ fast clear disabled") ||
       /* A partially covering flag RAM needs the uncovered blocks cleared by a
        * blit, which can only be emitted in BR. BV would then run against an
        * LRZ buffer whose tail still holds stale depths and over-cull.
        */
       tu7_cb_disable_reason(
          cmd->state.lrz.image_view &&
          !fdl6_lrz_fc_fully_covered(&cmd->state.lrz.image_view->image->lrz_layout),
          cmd, "partial LRZ fast clear") ||
       tu7_cb_disable_reason(!cmd->device->instance->drirc.perf.allow_concurrent_binning, cmd,
                             "globally disabled")) {
     tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
     tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                    CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
     tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, false);
     cmd->state.renderpass_cb_disabled = true;

     tu_add_cb_barrier_info(cmd);

     return false;
  }

  return true;
}

static void
tu7_emit_concurrent_binning(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   assert(!cmd->state.renderpass_cb_disabled);

   tu7_thread_control(cs, CP_SET_THREAD_BOTH);

   /* Increment timestamp to make it unique in subsequent commands */
   tu_cs_emit_pkt7(cs, CP_MODIFY_TIMESTAMP, 1);
   tu_cs_emit(cs, CP_MODIFY_TIMESTAMP_0_ADD(1) |
                  CP_MODIFY_TIMESTAMP_0_OP(MODIFY_TIMESTAMP_ADD_LOCAL));

   /* We initialize the "is concurrent binning enabled?" predicate to true and
    * disable it later if necessary.
    */
   tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, true);

   tu7_thread_control(cs, CP_SET_THREAD_BV);

   /* If there was an overflow in the BR resource table the register will be
    * set to 1 by CP_RESOURCE_LIST. Wait for it to clear here.
    */
   tu7_wait_onchip_val(cs, TU_ONCHIP_CB_RESLIST_OVERFLOW, 0);

   tu_lrz_cb_begin(cmd, cs);
}

template <chip CHIP>
static void
tu7_emit_concurrent_binning_sysmem(struct tu_cmd_buffer *cmd,
                                   struct tu_cs *cs)
{
   /* Why all the complexity?
    * The logic necessary to support concurrent binning running in parallel to
    * sysmem has enough overhead to reduce performance for a workload with
    * high number of renderpasses, so we have to patch out the CB logic if
    * CB cannot run in parallel to this renderpass.
    * It does everything in IB1 because from testing the CB logic hangs in IB2.
    */

   struct tu_cs_patchable_state cb_state = tu_cs_patchable_start(cs, 128);

   /* It seems that for sysmem render passes we have to use BV to clear LRZ
    * before the renderpass. Otherwise the clear doesn't become visible to
    * subsequent draws when LRZ has been flipped an odd number of times.
    * Presumably this works if concurrent binning is disabled, because the
    * blob relies on this, but that requires synchronizing BR and BV
    * unnecessarily, and we want BV to skip ahead across sysmem renderpasses.
    *
    * In the future, we may also support writing LRZ in BV.
    */
   {
      tu7_emit_concurrent_binning(cmd, cs);

      tu_set_render_mode<CHIP>(cs, {RM6_BIN_VISIBILITY});

      tu_lrz_sysmem_begin<CHIP>(cmd, cs);

      tu_lrz_after_bv<CHIP>(cmd, cs);

      tu7_write_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      tu_set_render_mode<CHIP>(cs, {RM7_BIN_VISIBILITY_END});

      tu7_thread_control(cs, CP_SET_THREAD_BR);

      tu7_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      tu_lrz_before_sysmem_br<CHIP>(cmd, cs);
   }
   tu_cs_patchable_end(cs, false, &cb_state);

   struct tu_cs_patchable_state no_cb_state = tu_cs_patchable_start(cs, 64);
   {
      tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
      tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                        CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
      tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, false);
      tu_lrz_sysmem_begin<CHIP>(cmd, cs);
   }
   tu_cs_patchable_end(cs, true, &no_cb_state);

   struct tu_cb_control_point enable_cb_patch = {
      .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
      .patchpoint = cb_state.nop_header,
      .patch_value = cb_state.enable_patch,
      .original_value = cb_state.disable_patch,
   };
   util_dynarray_append(&cmd->cb_control_points, enable_cb_patch);

   struct tu_cb_control_point disable_no_cb_patch = {
      .type = TU_CB_CONTROL_TYPE_PATCHPOINT,
      .patchpoint = no_cb_state.nop_header,
      .patch_value = no_cb_state.disable_patch,
      .original_value = no_cb_state.enable_patch,
   };
   util_dynarray_append(&cmd->cb_control_points, disable_no_cb_patch);
}

template <chip CHIP>
static void
tu6_sysmem_render_begin(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                        tu_autotune::rp_ctx_t rp_ctx)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;

   if (CHIP == A6XX) {
      tu_lrz_sysmem_begin<CHIP>(cmd, cs);
   } else {
      if (tu7_emit_concurrent_binning_start(cmd, cs, false)) {
         tu7_emit_concurrent_binning_sysmem<CHIP>(cmd, cs);
      } else {
         tu_lrz_sysmem_begin<CHIP>(cmd, cs);
      }
   }

   assert(fb->width > 0 && fb->height > 0);
   tu6_emit_window_scissor<CHIP>(cs, 0, 0, fb->width - 1, fb->height - 1);
   tu6_emit_window_offset<CHIP>(cs, 0, 0);

   tu6_emit_bin_size<CHIP>(cs, 0, 0, {
      .render_mode = RENDERING_PASS,
      .force_lrz_write_dis =
         !cmd->device->physical_device->info->props.has_lrz_feedback,
      .buffers_location = BUFFERS_IN_SYSMEM,
      .lrz_feedback_zmode_mask =
         cmd->device->physical_device->info->props.has_lrz_feedback
            ? LRZ_FEEDBACK_EARLY_Z_OR_EARLY_Z_LATE_Z
            : LRZ_FEEDBACK_NONE,
   });

   if (CHIP >= A7XX) {
      tu7_emit_sysmem_render_begin_regs<CHIP>(cmd, cs);
   }

   tu_set_render_mode<CHIP>(cs, {RM6_DIRECT_RENDER});

   /* A7XX TODO: blob doesn't use CP_SKIP_IB2_ENABLE_* */
   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0x0);

   tu_emit_cache_flush_ccu<CHIP>(cmd, cs, TU_CMD_CCU_SYSMEM);

   tu_cs_emit_pkt7(cs, CP_SET_VISIBILITY_OVERRIDE, 1);
   tu_cs_emit(cs, 0x1);

   tu_cs_emit_pkt7(cs, CP_SET_MODE, 1);
   tu_cs_emit(cs, 0x0);

   /* Reset bin scaling. */
   if (cmd->device->physical_device->info->props.has_hw_bin_scaling) {
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
   }

   cmd->device->autotune->init_renderpass(rp_ctx, true, 0);
   cmd->device->autotune->begin_renderpass(cmd, cs, rp_ctx);

   tu_cs_sanity_check(cs);
}

template <chip CHIP>
static void
tu6_sysmem_render_end(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                      tu_autotune::rp_ctx_t rp_ctx)
{
   /* Do any resolves of the last subpass. These are handled in the
    * tile_store_cs in the gmem path.
    */
   tu6_emit_sysmem_resolves<CHIP>(cmd, cs, cmd->state.subpass);

   tu_cs_emit_call(cs, &cmd->draw_epilogue_cs);

   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0x0);

   if (cmd->state.fdm_any_subsampled) {
      for (unsigned i = 0; i < cmd->state.pass->attachment_count; i++) {
         if (i != cmd->state.pass->fragment_density_map.attachment &&
             (cmd->state.pass->attachments[i].store ||
              cmd->state.pass->attachments[i].store_stencil) &&
             (cmd->state.attachments[i]->image->vk.create_flags &
              VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT)) {
            /* emit dummy subsampled metadata since we didn't use FDM */
            tu_emit_subsampled_metadata(cmd, &cmd->cs, i,
                                        NULL, NULL, NULL,
                                        cmd->state.framebuffer, NULL);
         }
      }
   }

   tu_lrz_sysmem_end<CHIP>(cmd, cs);

   /* Clear the resource list for any LRZ resources we emitted at the
    * beginning.
    */
   if (CHIP >= A7XX) {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                     CP_EVENT_WRITE7_0_CLEAR_RENDER_RESOURCE |
                     CP_EVENT_WRITE7_0_WRITE_DST(EV_DST_ONCHIP) |
                     CP_EVENT_WRITE7_0_WRITE_SRC(EV_WRITE_USER_32B) |
                     CP_EVENT_WRITE7_0_WRITE_ENABLED);
      tu_cs_emit_qw(cs, TU_ONCHIP_CB_RESLIST_OVERFLOW);
      tu_cs_emit(cs, 0); /* value */
   }

   cmd->device->autotune->end_renderpass(cmd, cs, rp_ctx);

   tu_cs_sanity_check(cs);
}

static void
tu7_write_and_wait_onchip_timestamp(struct tu_cs *cs, enum tu_onchip_addr onchip_addr)
{
   tu7_write_onchip_timestamp(cs, onchip_addr);
   tu7_wait_onchip_timestamp(cs, onchip_addr);
}

static bool
tu7_emit_concurrent_binning_gmem(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                                 bool use_hw_binning)
{
   /* xfb queries use data from the binning pass. If they are running outside
    * of a RP then we may have to deal with a mix of GMEM/sysmem renderpasses
    * where the counters increase on different processors. Just disable CB so
    * that everything happens on BR and we don't need difficult merging of BV
    * and BR results. In addition, RBBM primitive counters seem to not work
    * at all with concurrent binning, so disable if they are running before
    * the RP.
    */
   bool disable_cb =
      cmd->state.xfb_query_running_before_rp ||
      cmd->state.rp.has_prim_generated_query_in_rp ||
      cmd->state.rp.has_vtx_stats_query_in_rp ||
      cmd->state.prim_counters_running > 0;

   tu7_cb_disable_reason(disable_cb, cmd,
      "xfb/prim-gen/prim-counters/vtx-stats query is running");
   tu7_cb_disable_reason(!use_hw_binning, cmd, "hw binning disabled");

   if (!tu7_emit_concurrent_binning_start(cmd, cs, disable_cb || !use_hw_binning))
      return false;

   tu7_emit_concurrent_binning(cmd, cs);

   struct tu_cb_control_point cb_enabled_info = {
      .type = TU_CB_CONTROL_TYPE_CB_ENABLED,
   };
   util_dynarray_append(&cmd->cb_control_points, cb_enabled_info);

   /* We want to disable concurrent binning if BV isn't far enough ahead of
    * BR. The core idea is to write a timestamp in BR and BV, and compare the
    * BR and BV timestamps for equality. if BR is fast enough, it will write
    * the timestamp ahead of BV and then when BV compares for equality it will
    * find them equal. BR cannot race too far ahead of BV because it must wait
    * for BV's determination to finish, which we do via another timestamp, so
    * either BV is ahead of BR or the timestamps are equal.
    *
    * We need to communicate the determination from BV to BR so they both
    * agree on whether concurrent binning is enabled or not. The easiest way
    * to do it is via a "when was concurrent binning last disabled" timestamp,
    * because we only have to set it when disabling concurrent binning.
    */

   if (!TU_DEBUG(FORCE_CONCURRENT_BINNING)) {
      tu7_write_and_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_TIMESTAMP);

      tu7_thread_control(cs, CP_SET_THREAD_BR);
      tu7_write_and_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BR_TIMESTAMP);

      tu7_thread_control(cs, CP_SET_THREAD_BV);

      /* If in a secondary, dynamically disable CB if a vtx stats query is
       * running.
       */
      if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
         tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                                CP_COND_REG_EXEC_0_PRED_BIT(TU_PREDICATE_VTX_STATS_RUNNING));
      }

      const uint32_t bv_cond_dwords = 3 + 4 + 4;
      tu_cs_reserve(cs, 4 + bv_cond_dwords);

      tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
      tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE) |
                     CP_COND_REG_EXEC_0_REG0(TU_ONCHIP_CB_BR_TIMESTAMP) |
                     CP_COND_REG_EXEC_0_ONCHIP_MEM);
      tu_cs_emit(cs, REG_COMPARE_CP_COND_REG_EXEC_1_REG1(TU_ONCHIP_CB_BV_TIMESTAMP) |
                     REG_COMPARE_CP_COND_REG_EXEC_1_ONCHIP_MEM);
      tu_cs_emit(cs, bv_cond_dwords);
      if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY)
         tu_cond_exec_end(cs);
      /* if (BR_TIMESTAMP == BV_TIMESTAMP) */ {
         tu7_write_and_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_DISABLED_TIMESTAMP);
         tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, false);
      }
      tu7_write_onchip_timestamp(cs,
                                 TU_ONCHIP_CB_BV_DETERMINATION_FINISHED_TIMESTAMP);

      tu7_thread_control(cs, CP_SET_THREAD_BR);

      tu7_wait_onchip_timestamp(cs, TU_ONCHIP_CB_BV_DETERMINATION_FINISHED_TIMESTAMP);

      const uint32_t br_cond_dwords = 4;
      tu_cs_reserve(cs, 4 + br_cond_dwords);

      tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 3);
      tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(REG_COMPARE) |
                     CP_COND_REG_EXEC_0_REG0(TU_ONCHIP_CB_BR_TIMESTAMP) |
                     CP_COND_REG_EXEC_0_ONCHIP_MEM);
      tu_cs_emit(cs, REG_COMPARE_CP_COND_REG_EXEC_1_REG1(TU_ONCHIP_CB_BV_DISABLED_TIMESTAMP) |
                     REG_COMPARE_CP_COND_REG_EXEC_1_ONCHIP_MEM);
      tu_cs_emit(cs, br_cond_dwords);
      /* if (BR_TIMESTAMP == BV_DISABLED_TIMESTAMP) */ {
         tu7_set_pred_bit(cs, TU_PREDICATE_CB_ENABLED, false);
      }
   }

   /* At this point BV and BR are agreed on whether CB is enabled. If CB is
    * enabled, set the thread to BV for the binning pass, otherwise set BR and
    * disable concurrent binning.
    */
   tu7_thread_control(cs, CP_SET_THREAD_BOTH);

   const uint32_t if_dwords = 5;
   const uint32_t else_dwords = 2;
   tu_cs_reserve(cs, 3 + if_dwords + else_dwords);

   tu_cs_emit_pkt7(cs, CP_COND_REG_EXEC, 2);
   tu_cs_emit(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                  CP_COND_REG_EXEC_0_PRED_BIT(TU_PREDICATE_CB_ENABLED) |
                  CP_COND_REG_EXEC_0_SKIP_WAIT_FOR_ME);
   tu_cs_emit(cs, if_dwords);
   /* if (CB is enabled) */ {
      tu7_thread_control(cs, CP_SET_THREAD_BV);

      /* Wait for BR vis stream reads to finish */
      tu_cs_emit_pkt7(cs, CP_BV_BR_COUNT_OPS, 1);
      tu_cs_emit(cs, CP_BV_BR_COUNT_OPS_0_OP(PIPE_BV_WAIT_FOR_BR));

      /* This is the NOP-as-else trick. If CB is disabled, this CP_NOP is
       * skipped and its body (the else) is executed.
       */
      tu_cs_emit_pkt7(cs, CP_NOP, else_dwords);
   } /* else */ {
      tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
      tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                     CP_THREAD_CONTROL_0_CONCURRENT_BIN_DISABLE);
   }

   return true;
}

template <chip CHIP>
static void
tu6_tile_render_begin(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                      tu_autotune::rp_ctx_t rp_ctx,
                      const VkOffset2D *fdm_offsets)
{
   struct tu_physical_device *phys_dev = cmd->device->physical_device;
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);
   const struct tu_render_pass *pass = cmd->state.pass;
   bool use_binning = use_hw_binning(cmd);
   uint32_t tile_count = vsc->tile_count.width * vsc->tile_count.height;

   cmd->device->autotune->init_renderpass(rp_ctx, false, tile_count);

   /* User flushes should always be executed on BR. */
   tu_emit_cache_flush_ccu<CHIP>(cmd, cs, TU_CMD_CCU_GMEM);

   bool use_cb = false;

   if (CHIP >= A7XX) {
      tu7_emit_tile_render_begin_regs<CHIP>(cs);
      use_cb = tu7_emit_concurrent_binning_gmem(cmd, cs, use_binning);
   }

   if (!use_cb)
      tu_trace_start_render_pass(cmd);

   tu_lrz_tiling_begin<CHIP>(cmd, cs);

   /* tu_lrz_tiling_begin() can accumulate additional flushes. If that happens
    * CB should be disabled, so it's safe to just emit them here.
    */
   tu_emit_cache_flush_ccu<CHIP>(cmd, cs, TU_CMD_CCU_GMEM);

   tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0x0);

   /* Reset bin scaling. */
   if (phys_dev->info->props.has_hw_bin_scaling) {
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
   }

   if (!cmd->vsc_initialized) {
      tu6_lazy_init_vsc(cmd);
   }

   if (use_binning) {
      /* We always emit VSC before each renderpass, because due to
       * skipsaverestore the underlying VSC registers may have become
       * invalid. Normally we'd need to WFI before setting these non-context
       * registers, but we should be safe because we're only setting it to the
       * same value it had before.
       *
       * TODO: On a6xx, we have to emit this per-bin or make the amble include
       * these registers, because CP_SET_BIN_DATA5_OFFSET will use the
       * register instead of the pseudo register and its value won't survive
       * across preemptions. The blob seems to take the second approach and
       * emits the preamble lazily. We chose the per-bin approach but blob's
       * should be a better one.
       */
      struct tu_cs patch_cs;
      struct tu_cs *vsc_cs = tu_vis_stream_patch_begin(cmd, cs, &patch_cs, tu_vsc_size<CHIP>());
      tu_emit_vsc<CHIP>(cmd, vsc_cs);
      tu_vis_stream_patch_end(cmd, cs, vsc_cs);

      tu6_emit_bin_size<CHIP>(cs, tiling->tile0.width, tiling->tile0.height,
                              {
                                 .render_mode = BINNING_PASS,
                                 .buffers_location = BUFFERS_IN_GMEM,
                                 .lrz_feedback_zmode_mask =
                                    phys_dev->info->props.has_lrz_feedback
                                       ? LRZ_FEEDBACK_EARLY_Z_LATE_Z
                                       : LRZ_FEEDBACK_NONE,
                                 .cons_vis_in_binning = pass->has_fdm &&
                                    !cmd->device->instance->drirc.misc.disable_conservative_fdm_binning,
                              });

      tu6_emit_render_cntl<CHIP>(cmd, cmd->state.subpass, cs, true);

      tu6_emit_binning_pass<CHIP>(cmd, cs, fdm_offsets, use_cb, rp_ctx);

      /* Enable early return from CP_INDIRECT_BUFFER once the visibility stream
       * is done.  We don't enable this if there are stores in a non-final
       * subpass, because it's more important to be able to share gmem space
       * between attachments by storing early, than it is to do IB2 skipping
       * (which has an effect we struggle to even measure).
       */
      if (pass->allow_ib2_skipping) {
         tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
         tu_cs_emit(cs, 0x1);
         tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_LOCAL, 1);
         tu_cs_emit(cs, 0x1);
      }
   } else {
      if (vsc->binning_possible) {
         /* Mark all tiles as visible for tu6_emit_cond_for_load_stores(), since
          * the actual binner didn't run.
          */
         int pipe_count = vsc->pipe_count.width * vsc->pipe_count.height;
         tu_cs_emit_pkt4(cs, REG_A6XX_VSC_CHANNEL_VISIBILITY(0), pipe_count);
         for (int i = 0; i < pipe_count; i++)
            tu_cs_emit(cs, ~0);
      }
   }

   if (vsc->binning_possible) {
      /* Upload state regs to memory to be restored on skipsaverestore
       * preemption. On a7xx this is considered part of the vis stream that
       * requires a patchpoint.
       */
      struct tu_cs patch_cs;
      struct tu_cs *vsc_cs = CHIP >= A7XX ? tu_vis_stream_patch_begin(cmd, cs, &patch_cs, 4) : cs;

      tu_cs_emit_pkt7(vsc_cs, CP_REG_TO_MEM, 3);
      tu_cs_emit(vsc_cs, CP_REG_TO_MEM_0_REG(REG_A6XX_VSC_CHANNEL_VISIBILITY(0)) | CP_REG_TO_MEM_0_CNT(32));
      if (CHIP >= A7XX)
         tu_emit_vis_stream_patchpoint(cmd, vsc_cs, cmd->vsc_state_offset);
      else
         tu_cs_emit_qw(vsc_cs, global_iova(cmd, vsc_state));

      tu_vis_stream_patch_end(cmd, cs, vsc_cs);

      if (CHIP >= A7XX) {
         uint32_t num_vsc_pipes = phys_dev->info->num_vsc_pipes;

         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

         if (use_binning) {
            tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
            tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BV));

            tu_lrz_after_bv<CHIP>(cmd, cs);

            /* Signal that BV is done for this render pass. This always has to
             * be executed, even when CB is dynamically disabled, because we
             * need to keep BR and BV counts in sync with which visibility
             * streams are in use.
             */
            tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 1);
            tu_cs_emit(cs, CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                           CP_EVENT_WRITE7_0_INC_BV_COUNT);

            /* This mode seems to be only used by BV and signals that a
             * simpler save/restore procedure can be used in between render
             * passes.
             */
            tu_set_render_mode<CHIP>(cs, {RM7_BIN_VISIBILITY_END});
         }

         tu7_thread_control(cs, CP_SET_THREAD_BR);

         if (use_binning) {
            /* Wait for the BV to be done for this render pass. */
            tu_cs_emit_pkt7(cs, CP_BV_BR_COUNT_OPS, 1);
            tu_cs_emit(cs, CP_BV_BR_COUNT_OPS_0_OP(PIPE_BR_WAIT_FOR_BV));
         }

         /* The VSC and CP_MEM_TO_OC_MEM */
         vsc_cs = tu_vis_stream_patch_begin(cmd, cs, &patch_cs, tu_vsc_size<CHIP>() + 5);

         /* Emit vis stream on BR */
         if (use_binning)
            tu_emit_vsc<CHIP>(cmd, vsc_cs);

         tu_cs_emit_pkt7(vsc_cs, CP_MEM_TO_OC_MEM, 4);
         tu_cs_emit(vsc_cs, num_vsc_pipes); /* count */
         tu_cs_emit(vsc_cs, 0);             /* offset */
         tu_emit_vis_stream_patchpoint(cmd, vsc_cs, cmd->vsc_state_offset);

         tu_vis_stream_patch_end(cmd, cs, vsc_cs);
      }
   } else if (CHIP >= A7XX) {
      /* Earlier we disabled concurrent binning to make LRZ fast-clear work
       * with no HW binning, now re-enable it while staying on BR.
       */
      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }

   tu_lrz_before_tiles<CHIP>(cmd, cs, use_cb);

   if (use_cb)
      tu_trace_start_render_pass(cmd);

   cmd->device->autotune->begin_renderpass(cmd, cs, rp_ctx);

   tu_cs_sanity_check(cs);
}

template <chip CHIP>
static void
tu6_render_tile(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                const struct tu_tile_config *tile,
                const VkOffset2D *fdm_offsets,
                tu_autotune::rp_ctx_t rp_ctx,
                const struct tu_vsc_config *vsc)
{
   uint32_t tile_idx = (tile->pos.y * vsc->tile_count.width) + tile->pos.x;
   tu6_emit_tile_select<CHIP>(cmd, &cmd->cs, tile, fdm_offsets);
   tu_lrz_before_tile<CHIP>(cmd, &cmd->cs);

   trace_start_draw_ib_gmem(&cmd->trace, &cmd->cs, cmd);

   cmd->device->autotune->begin_tile(cmd, cs, rp_ctx, tile_idx);

   /* Primitives that passed all tests are still counted in in each
    * tile even with HW binning beforehand. Do not permit it.
    */
   if (cmd->state.prim_generated_query_running_before_rp)
      tu_emit_event_write<CHIP>(cmd, cs, FD_STOP_PRIMITIVE_CTRS);

   tu_occlusion_query_draws_begin<CHIP>(cmd, cs);
   tu_cs_emit_call(cs, &cmd->draw_cs);
   tu_occlusion_query_draws_end<CHIP>(cmd, cs);

   if (cmd->state.prim_generated_query_running_before_rp)
      tu_emit_event_write<CHIP>(cmd, cs, FD_START_PRIMITIVE_CTRS);

   cmd->device->autotune->end_tile(cmd, cs, rp_ctx, tile_idx);

   if (use_hw_binning(cmd)) {
      tu_set_render_mode<CHIP>(cs, { .mode = RM6_BIN_END_OF_DRAWS, .uses_gmem = true });
   }

   /* Predicate is changed in draw_cs so we have to re-emit it */
   if (cmd->state.rp.draw_cs_writes_to_cond_pred &&
       util_is_power_of_two_nonzero(tile->slot_mask)) {
      uint32_t slot = ffs(tile->slot_mask) - 1;
      tu6_emit_cond_for_load_stores<CHIP>(cmd, cs, tile->pipe, slot, false);
   }

   if (cmd->state.pass->allow_ib2_skipping) {
      /* Disable CP_INDIRECT_BUFFER/CP_DRAW skipping again at the end of the
       * pass -- tile_store_cs is for stores that can't be skipped based on
       * visibility.
       */
      tu_cs_emit_pkt7(cs, CP_SKIP_IB2_ENABLE_GLOBAL, 1);
      tu_cs_emit(cs, 0x0);
   }

   tu_cs_emit_call(cs, &cmd->tile_store_cs);

   tu_clone_trace_range<CHIP>(cmd, cs, &cmd->trace, cmd->trace_renderpass_start, u_trace_end_iterator(&cmd->rp_trace));
   tu_cs_emit_wfi(cs);

   tu_set_render_mode<CHIP>(cs, {RM6_BIN_RENDER_END});

   tu_cs_sanity_check(cs);

   trace_end_draw_ib_gmem(&cmd->trace, &cmd->cs);
}

template <chip CHIP>
static void
tu6_tile_render_end(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                    tu_autotune::rp_ctx_t rp_ctx)
{
   tu_cs_emit_call(cs, &cmd->draw_epilogue_cs);

   tu_lrz_tiling_end<CHIP>(cmd, cs);

   bool hw_binning = use_hw_binning(cmd);
   if (hw_binning) {
      cmd->state.tile_render_pass_count++;
   }

   /* If we are using HW binning, signal that we are done with reading the vis
    * stream for this render pass by advancing the counter. Also clear render
    * resources, currently only used for LRZ, and reset the overflow onchip
    * register.
    */
   if (CHIP >= A7XX) {
      tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
      tu_cs_emit(cs, CP_EVENT_WRITE7_0_EVENT(DUMMY_EVENT) |
                     COND(hw_binning, CP_EVENT_WRITE7_0_INC_BR_COUNT) |
                     CP_EVENT_WRITE7_0_CLEAR_RENDER_RESOURCE |
                     CP_EVENT_WRITE7_0_WRITE_DST(EV_DST_ONCHIP) |
                     CP_EVENT_WRITE7_0_WRITE_SRC(EV_WRITE_USER_32B) |
                     CP_EVENT_WRITE7_0_WRITE_ENABLED);
      tu_cs_emit_qw(cs, TU_ONCHIP_CB_RESLIST_OVERFLOW);
      tu_cs_emit(cs, 0); /* value */
   }

   tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_BLIT_CACHE);

   cmd->device->autotune->end_renderpass(cmd, cs, rp_ctx);

   tu_cs_sanity_check(cs);
}

static void
tu_identity_frag_area(struct tu_cmd_buffer *cmd,
                      struct tu_tile_config *tile)
{
   for (unsigned i = 0; i < tu_fdm_num_layers(cmd); i++)
      tile->frag_areas[i] = (VkExtent2D) { 1, 1 };
}

static VkResult
tu_allocate_transient_attachments(struct tu_cmd_buffer *cmd, bool sysmem)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_render_pass *rp = cmd->state.pass;

   for (unsigned i = 0; i < fb->attachment_count; i++) {
      const struct tu_image_view *iview = cmd->state.attachments[i];
      if (iview && !(iview->image->vk.create_flags &
                     VK_IMAGE_CREATE_SPARSE_BINDING_BIT) &&
          !iview->image->mem->bo &&
          (sysmem || rp->attachments[i].load ||
           rp->attachments[i].load_stencil ||
           rp->attachments[i].store ||
           rp->attachments[i].store_stencil ||
           iview == cmd->state.lrz.image_view)) {
         VkResult result = tu_allocate_lazy_memory(cmd->device,
                                                   iview->image->mem);
         if (result != VK_SUCCESS)
            return result;
      }
   }

   return VK_SUCCESS;
}

template <chip CHIP>
static void
tu_emit_subsampled(struct tu_cmd_buffer *cmd,
                   const struct tu_tile_config *tiles,
                   const struct tu_tiling_config *tiling,
                   const struct tu_vsc_config *vsc,
                   const struct tu_framebuffer *fb,
                   const VkOffset2D *fdm_offsets)
{
   struct tu_cs *cs = &cmd->cs;

   if (cmd->state.rp.shared_viewport)
      fdm_offsets = NULL;

   for (unsigned i = 0; i < cmd->state.pass->attachment_count; i++) {
      if (i != cmd->state.pass->fragment_density_map.attachment &&
          (cmd->state.pass->attachments[i].store ||
           cmd->state.pass->attachments[i].store_stencil) &&
          (cmd->state.attachments[i]->image->vk.create_flags &
           VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT)) {
         tu_emit_subsampled_metadata(cmd, cs, i,
                                     tiles, tiling, vsc,
                                     cmd->state.framebuffer,
                                     fdm_offsets);
      }
   }

   /* We may have subsampled images without FDM if FDM is disabled due to
    * multisampled loads/stores, in which case we only need to emit the
    * metadata.
    */
   if (!tiles)
      return;

   /* Flush for GMEM -> UCHE */
   cmd->state.cache.pending_flush_bits |=
      TU_CMD_FLAG_CACHE_INVALIDATE |
      TU_CMD_FLAG_WAIT_FOR_IDLE;

   VkRect2D *dst =
      static_cast<VkRect2D *>(malloc(8 * vsc->tile_count.width * vsc->tile_count.height *
                         (sizeof(VkRect2D) + sizeof(struct tu_rect2d_float))));
   struct tu_rect2d_float *src =
      reinterpret_cast<struct tu_rect2d_float *>(dst + 8 * vsc->tile_count.width * vsc->tile_count.height);
   unsigned count;

   /* Iterate over layers and then attachments so that we don't recompute the
    * list of areas to copy for each attachment.
    */
   for (unsigned layer = 0; layer < MAX2(cmd->state.pass->num_views,
                                         fb->layers); layer++) {
      unsigned view = fb->layers > 1 ?
         (cmd->state.fdm_per_layer ? layer : 0) : layer;
      count = tu_calc_subsampled_aprons(dst, src, view, tiles, tiling, vsc, fb,
                                        fdm_offsets);

      if (count != 0) {
         for (unsigned i = 0; i < cmd->state.pass->attachment_count; i++) {
            if (i != cmd->state.pass->fragment_density_map.attachment &&
                (cmd->state.pass->attachments[i].store || cmd->state.pass->attachments[i].store_stencil) &&
                (cmd->state.attachments[i]->image->vk.create_flags &
                 VK_IMAGE_CREATE_SUBSAMPLED_BIT_EXT) &&
                (cmd->state.pass->num_views == 0 || (cmd->state.pass->attachments[i].used_views & (1u << layer)) ||
                 (cmd->state.pass->attachments[i].resolve_views & (1u << layer)))) {
               tu_blit_subsampled_apron<CHIP>(cmd, cs, cmd->state.attachments[i], cmd->state.pass->attachments[i].store,
                                              cmd->state.pass->attachments[i].store_stencil, layer, dst, src, count);
            }
         }
      }
   }

   free(dst);
}

template <chip CHIP>
static void
tu_cmd_render_tiles(struct tu_cmd_buffer *cmd,
                    tu_autotune::rp_ctx_t rp_ctx,
                    const VkOffset2D *fdm_offsets)
{
   const struct tu_tiling_config *tiling = cmd->state.tiling;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, tiling);
   const struct tu_image_view *fdm = NULL;

   /* For dynamic rendering, if we have read-only input attachments that are
    * read at any point after an INPUT_ATTACHMENT_READ barrier, we may have to
    * emit a CACHE_INVALIDATE before the whole render pass. This is because
    * inside the render pass we will only emit a SUBPASS_FENCE, and unlike
    * with classic renderpasses, we don't know whether there are read-only
    * input attachments when emitting the barrier.
    */
   if (cmd->state.rp.read_only_input_attachments &&
       cmd->state.rp.input_attachment_read_barrier) {
      tu_flush_for_access<CHIP>(&cmd->state.cache, TU_ACCESS_NONE,
                                TU_ACCESS_UCHE_READ);
   }

   /* Preamble save/restore for BINs doesn't handle PC_TESS_BASE, so we
    * assume that PC_TESS_BASE is invalid after any GMEM pass.
    */
   cmd->state.tessfactor_addr_set = false;

   VkResult result = tu_allocate_transient_attachments(cmd, false);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   if (cmd->state.pass->fragment_density_map.attachment != VK_ATTACHMENT_UNUSED) {
      fdm = cmd->state.attachments[cmd->state.pass->fragment_density_map.attachment];
   }

   bool has_fdm = fdm || (TU_DEBUG(FDM) && cmd->state.pass->has_fdm);

   /* If not using FDM make sure not to accidentally apply the offsets */
   if (!has_fdm)
      fdm_offsets = NULL;

   struct tu_tile_config *tiles = NULL;
   if (has_fdm)
      tiles = tu_calc_tile_config(cmd, vsc, fdm, fdm_offsets);

   /* Create gmem stores now (at EndRenderPass time)) because they needed to
    * know whether to allow their conditional execution, which was tied to a
    * state that was known only at the end of the renderpass.  They will be
    * called from tu6_render_tile().
    */
   tu_cs_begin(&cmd->tile_store_cs);
   tu6_emit_tile_store_cs<CHIP>(cmd, &cmd->tile_store_cs);
   tu_cs_end(&cmd->tile_store_cs);

   tu6_tile_render_begin<CHIP>(cmd, &cmd->cs, rp_ctx, fdm_offsets);

#ifdef HAVE_PERFETTO
   const unsigned views = tu_fdm_num_layers(cmd);
   const int tile_count = vsc->tile_count.height * vsc->tile_count.width;

   struct tu_bin_layout_data *bin_layout_data =
      tu_bin_layout_data_create(cmd, views, fdm_offsets, tile_count);
#endif

   /* Note: we reverse the order of walking the pipes and tiles on every
    * other row, to improve texture cache locality compared to raster order.
    */
   for (uint32_t py = 0; py < vsc->pipe_count.height; py++) {
      uint32_t pipe_row = py * vsc->pipe_count.width;
      for (uint32_t pipe_row_i = 0; pipe_row_i < vsc->pipe_count.width; pipe_row_i++) {
         uint32_t px;
         if (py & 1)
            px = vsc->pipe_count.width - 1 - pipe_row_i;
         else
            px = pipe_row_i;
         uint32_t pipe = pipe_row + px;
         uint32_t tx1 = px * vsc->pipe0.width;
         uint32_t ty1 = py * vsc->pipe0.height;
         uint32_t tx2 = MIN2(tx1 + vsc->pipe0.width, vsc->tile_count.width);
         uint32_t ty2 = MIN2(ty1 + vsc->pipe0.height, vsc->tile_count.height);

         uint32_t tile_row_stride = tx2 - tx1;
         uint32_t slot_row = 0;
         for (uint32_t ty = ty1; ty < ty2; ty++) {
            for (uint32_t tile_row_i = 0; tile_row_i < tile_row_stride; tile_row_i++) {
               uint32_t tx;
               if (ty & 1)
                  tx = tile_row_stride - 1 - tile_row_i;
               else
                  tx = tile_row_i;

               struct tu_tile_config _tile = {
                  .pos = { tx1 + tx, ty },
                  .pipe = pipe,
                  .slot_mask = 1u << (slot_row + tx),
                  .sysmem_extent = { 1, 1 },
                  .gmem_extent = { 1, 1 },
               };
               struct tu_tile_config *tile = &_tile;
               if (has_fdm) {
                  tile = &tiles[ty * vsc->tile_count.width + (tx1 + tx)];
                  if (tile->merged_tile || !tile->visible_views)
                     continue;
               } else {
                  tu_calc_bin_visibility(cmd, tile, fdm_offsets);
                  tu_identity_frag_area(cmd, tile);
               }

#ifdef HAVE_PERFETTO
               if (bin_layout_data) {
                  bin_layout_data->tiles[bin_layout_data->tile_count] = *tile;
                  bin_layout_data->tile_count++;
               }
#endif

               tu6_render_tile<CHIP>(cmd, &cmd->cs, tile, fdm_offsets, rp_ctx, vsc);
            }
            slot_row += tile_row_stride;
         }
      }
   }

   tu6_tile_render_end<CHIP>(cmd, &cmd->cs, rp_ctx);

   /* Outside of renderpasses we assume all draw states are disabled. We do
    * this outside the draw CS for the normal case where 3d gmem stores aren't
    * used. Do this before emitting subsampled blits.
    */
   tu_disable_draw_states(cmd, &cmd->cs);

   if (cmd->state.fdm_any_subsampled) {
      tu_emit_subsampled<CHIP>(cmd, tiles, tiling, vsc, cmd->state.framebuffer,
                               fdm_offsets);
   }

#ifdef HAVE_PERFETTO
   tu_trace_end_render_pass<CHIP>(cmd, true, bin_layout_data);
   ralloc_free(bin_layout_data);
#else
   tu_trace_end_render_pass<CHIP>(cmd, true, NULL);
#endif

   /* We have trashed the dynamically-emitted viewport, scissor, and FS params
    * via the patchpoints, so we need to re-emit them if they are reused for a
    * later render pass.
    */
   if (cmd->fdm_bin_patchpoints.size != 0)
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;

   /* Reset the gmem store CS entry lists so that the next render pass
    * does its own stores.
    */
   tu_cs_discard_entries(&cmd->tile_store_cs);

   free(tiles);
}

template <chip CHIP>
static void
tu_cmd_render_sysmem(struct tu_cmd_buffer *cmd,
                     tu_autotune::rp_ctx_t rp_ctx)
{
   VkResult result = tu_allocate_transient_attachments(cmd, true);

   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_trace_start_render_pass(cmd);

   tu6_sysmem_render_begin<CHIP>(cmd, &cmd->cs, rp_ctx);

   trace_start_draw_ib_sysmem(&cmd->trace, &cmd->cs, cmd);

   tu_occlusion_query_draws_begin<CHIP>(cmd, &cmd->cs);
   tu_cs_emit_call(&cmd->cs, &cmd->draw_cs);
   tu_occlusion_query_draws_end<CHIP>(cmd, &cmd->cs);

   trace_end_draw_ib_sysmem(&cmd->trace, &cmd->cs);

   tu6_sysmem_render_end<CHIP>(cmd, &cmd->cs, rp_ctx);

   /* Outside of renderpasses we assume all draw states are disabled. */
   tu_disable_draw_states(cmd, &cmd->cs);

   tu_clone_trace_range<CHIP>(cmd, &cmd->cs, &cmd->trace, cmd->trace_renderpass_start,
                              u_trace_end_iterator(&cmd->rp_trace));

   tu_trace_end_render_pass<CHIP>(cmd, false, NULL);
}

namespace {
struct PonsRpTimingSlot {
   char key[96];
   uint32_t draws;
};
struct PonsRpTimingState {
   pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
   struct tu_bo *bo = NULL;
   uint64_t *ts = NULL;
   PonsRpTimingSlot *meta = NULL;
   uint32_t cap = 65536;
   uint32_t cursor = 0;
   int enabled = -1;
};
static PonsRpTimingState s_rpt;

/* ============================================================================
 * PONS v97: TU_FS_TIMING=1 — Per-FS hardware GPU microsecond timer for G-Buffer
 * (att >= 5, i.e. the 20.63 ms/frame 6-MRT G-Buffer pass in SYS mode!).
 * Zero overhead when TU_FS_TIMING is unset.
 * ============================================================================ */
struct PonsFsTimingSlot {
   char name[48];
   uint32_t waves;
   uint32_t instrs;
   uint32_t idx_cnt;
};
struct PonsFsTimingState {
   pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
   struct tu_bo *bo = NULL;
   uint64_t *ts = NULL;
   PonsFsTimingSlot *meta = NULL;
   uint32_t cap = 131072;
   uint32_t cursor = 0;
   int enabled = -1;
};
static PonsFsTimingState s_fst;

static bool pons_fs_timing_enabled() {
   if (__builtin_expect(s_fst.enabled < 0, 0)) {
      const char *v = getenv("TU_FS_TIMING");
      s_fst.enabled = (v && v[0] >= '1' && v[0] <= '2') ? (v[0] - '0') : 0;
   }
   return s_fst.enabled >= 1;
}

static uint32_t pons_fs_timing_alloc(struct tu_cmd_buffer *cmd, uint32_t idx_cnt,
                                     uint64_t *out_iova0, uint64_t *out_iova1) {
   /* Mode 1: ONLY multi-MRT G-Buffer draws (FS outputs_count >= 4). Mode 2: all draws! */
   if (s_fst.enabled == 1) {
      const struct tu_shader *fsh0 = cmd->state.shaders[MESA_SHADER_FRAGMENT];
      const struct ir3_shader_variant *fv0 = fsh0 ? fsh0->variant : NULL;
      if (!fv0 || fv0->outputs_count < 4u)
         return UINT32_MAX;
   }
   struct tu_device *dev = cmd->device;
   pthread_mutex_lock(&s_fst.mtx);
   if (!s_fst.bo) {
      if (tu_bo_init_new(dev, NULL, &s_fst.bo, (uint64_t)s_fst.cap * 16ull, TU_BO_ALLOC_NO_FLAGS, "pons_fs_timing") == VK_SUCCESS &&
          tu_bo_map(dev, s_fst.bo, NULL) == VK_SUCCESS) {
         s_fst.ts = (uint64_t *)s_fst.bo->map;
         memset(s_fst.ts, 0, (size_t)s_fst.cap * 16u);
         s_fst.meta = (PonsFsTimingSlot *)calloc(s_fst.cap, sizeof(PonsFsTimingSlot));
      } else {
         s_fst.enabled = 0;
         pthread_mutex_unlock(&s_fst.mtx);
         return UINT32_MAX;
      }
   }
   uint32_t slot = s_fst.cursor;
   if (slot >= s_fst.cap) {
      pthread_mutex_unlock(&s_fst.mtx);
      return UINT32_MAX;
   }
   s_fst.cursor = slot + 1u;
   const struct tu_shader *fsh = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   const struct ir3_shader_variant *fv = fsh ? fsh->variant : NULL;
   const char *fn = (fv && fv->name && fv->name[0]) ? fv->name : ((fv && fv->blake3_str[0]) ? fv->blake3_str : "null_fs");
   PonsFsTimingSlot *m = &s_fst.meta[slot];
   snprintf(m->name, sizeof(m->name), "%.47s", fn);
   m->waves = fv ? fv->info.max_waves : 0;
   m->instrs = fv ? fv->info.sizedwords / 2u : 0;
   m->idx_cnt = idx_cnt;
   *out_iova0 = s_fst.bo->iova + (uint64_t)slot * 16ull;
   *out_iova1 = *out_iova0 + 8ull;

   if (slot > 0 && (slot & 1023u) == 0u) {
      struct Agg { uint64_t ticks = 0, draws = 0, idxs = 0; uint32_t waves = 0, instrs = 0; };
      std::unordered_map<std::string, Agg> agg;
      for (uint32_t i = 0; i < slot; i++) {
         uint64_t t0 = __atomic_load_n(&s_fst.ts[2u * i], __ATOMIC_RELAXED);
         uint64_t t1 = __atomic_load_n(&s_fst.ts[2u * i + 1u], __ATOMIC_RELAXED);
         if (t0 && t1 && t1 >= t0 && (t1 - t0) < 19200000ull) {
            auto &a = agg[s_fst.meta[i].name];
            a.ticks += (t1 - t0);
            a.draws++;
            a.idxs += s_fst.meta[i].idx_cnt;
            a.waves = s_fst.meta[i].waves;
            a.instrs = s_fst.meta[i].instrs;
         }
      }
      FILE *fp = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/gpu_prof_gbuf_timing.tsv", "w");
      if (fp) {
         fprintf(fp, "fs_name\ttotal_us\tdraws\tavg_us\twaves\tinstrs\ttotal_idx\n");
         for (const auto &kv : agg) {
            double us = (double)kv.second.ticks / 19.2;
            fprintf(fp, "%s\t%.1f\t%" PRIu64 "\t%.1f\t%u\t%u\t%" PRIu64 "\n",
                    kv.first.c_str(), us, kv.second.draws,
                    kv.second.draws ? us / (double)kv.second.draws : 0.0,
                    kv.second.waves, kv.second.instrs, kv.second.idxs);
         }
         fclose(fp);
      }
   }
   pthread_mutex_unlock(&s_fst.mtx);
   return slot;
}


static bool pons_rp_timing_enabled() {
   if (__builtin_expect(s_rpt.enabled < 0, 0)) {
      const char *v = getenv("TU_RP_TIMING");
      s_rpt.enabled = (v && v[0] == '1') ? 1 : 0;
   }
   return s_rpt.enabled == 1;
}

static uint32_t pons_rp_timing_alloc(struct tu_cmd_buffer *cmd, bool is_sysmem,
                                     uint64_t *out_iova0, uint64_t *out_iova1) {
   struct tu_device *dev = cmd->device;
   pthread_mutex_lock(&s_rpt.mtx);
   if (!s_rpt.bo) {
      if (tu_bo_init_new(dev, NULL, &s_rpt.bo, (uint64_t)s_rpt.cap * 16ull, TU_BO_ALLOC_NO_FLAGS, "pons_rp_timing") == VK_SUCCESS &&
          tu_bo_map(dev, s_rpt.bo, NULL) == VK_SUCCESS) {
         s_rpt.ts = (uint64_t *)s_rpt.bo->map;
         memset(s_rpt.ts, 0, (size_t)s_rpt.cap * 16u);
         s_rpt.meta = (PonsRpTimingSlot *)calloc(s_rpt.cap, sizeof(PonsRpTimingSlot));
      } else {
         s_rpt.enabled = 0;
         pthread_mutex_unlock(&s_rpt.mtx);
         return UINT32_MAX;
      }
   }
   uint32_t slot = s_rpt.cursor++;
   if (slot >= s_rpt.cap) {
      pthread_mutex_unlock(&s_rpt.mtx);
      return UINT32_MAX;
   }
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_render_pass *pass = cmd->state.pass;
   uint32_t w = fb ? fb->width : 0, h = fb ? fb->height : 0;
   uint32_t col = 0, dep = 0;
   uint32_t f0 = 0, f1 = 0, f2 = 0;
   if (pass && pass->subpass_count > 0) {
      col = pass->subpasses[0].color_count;
      dep = (pass->subpasses[0].depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED) ? 1 : 0;
   }
   if (pass) {
      if (pass->attachment_count > 0) f0 = (uint32_t)pass->attachments[0].format;
      if (pass->attachment_count > 1) f1 = (uint32_t)pass->attachments[1].format;
      if (pass->attachment_count > 2) f2 = (uint32_t)pass->attachments[2].format;
   }
   uint32_t ld_m = 0, st_m = 0;
   if (pass) {
      for (uint32_t ai = 0; ai < pass->attachment_count && ai < 8u; ai++) {
         if (pass->attachments[ai].load) ld_m |= (1u << ai);
         if (pass->attachments[ai].store) st_m |= (1u << ai);
      }
   }
   const char *tfs = cmd->state.rp.pons_top_fs[0] ? cmd->state.rp.pons_top_fs : "-";
   PonsRpTimingSlot *m = &s_rpt.meta[slot];
   snprintf(m->key, sizeof(m->key), "%ux%u_c%u_d%u_f%u,%u,%u_l%x_s%x_%s_%s",
            w, h, col, dep, f0, f1, f2, ld_m, st_m, tfs, is_sysmem ? "SYS" : "GMEM");
   m->draws = cmd->state.rp.drawcall_count;
   *out_iova0 = s_rpt.bo->iova + (uint64_t)slot * 16ull;
   *out_iova1 = *out_iova0 + 8ull;

   if (slot > 0 && (slot & 255u) == 0u) {
      struct Agg { uint64_t ticks = 0, calls = 0, draws = 0; };
      std::unordered_map<std::string, Agg> agg;
      for (uint32_t i = 0; i < slot; i++) {
         uint64_t t0 = __atomic_load_n(&s_rpt.ts[2u * i], __ATOMIC_RELAXED);
         uint64_t t1 = __atomic_load_n(&s_rpt.ts[2u * i + 1u], __ATOMIC_RELAXED);
         if (t0 && t1 && t1 >= t0 && (t1 - t0) < 19200000ull * 2ull) {
            auto &a = agg[s_rpt.meta[i].key];
            a.ticks += (t1 - t0);
            a.calls++;
            a.draws += s_rpt.meta[i].draws;
         }
      }
      FILE *f = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/gpu_prof_rp_timing.tsv", "w");
      if (f) {
         fprintf(f, "key\ttotal_us\tcalls\tavg_us\tavg_draws\n");
         for (const auto &kv : agg) {
            double us = (double)kv.second.ticks / 19.2;
            fprintf(f, "%s\t%.1f\t%llu\t%.1f\t%.1f\n",
                    kv.first.c_str(), us, (unsigned long long)kv.second.calls,
                    kv.second.calls ? us / kv.second.calls : 0.0,
                    kv.second.calls ? (double)kv.second.draws / kv.second.calls : 0.0);
         }
         fclose(f);
      }
      const char *tlv = getenv("TU_FRAME_TIMELINE");
      if (tlv && tlv[0] == '1' && slot >= 512u) {
         FILE *tf = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/frame_timeline_rp.tsv", "w");
         if (tf) {
            fprintf(tf, "type\tidx\tt0\tt1\tdur_us\tinfo\textra\n");
            uint32_t start = (slot > 600u) ? (slot - 600u) : 0u;
            for (uint32_t i = start; i < slot; i++) {
               uint64_t t0 = __atomic_load_n(&s_rpt.ts[2u * i], __ATOMIC_RELAXED);
               uint64_t t1 = __atomic_load_n(&s_rpt.ts[2u * i + 1u], __ATOMIC_RELAXED);
               if (t0 && t1 && t1 >= t0 && (t1 - t0) < 19200000ull * 2ull) {
                  fprintf(tf, "RP\t%u\t%llu\t%llu\t%.1f\t%s\tdraws=%u\n",
                          i, (unsigned long long)t0, (unsigned long long)t1,
                          (double)(t1 - t0) / 19.2, s_rpt.meta[i].key, s_rpt.meta[i].draws);
               }
            }
            fclose(tf);
         }
      }
   }
   pthread_mutex_unlock(&s_rpt.mtx);
   return slot;
}
}

/* ==== PONS v121 G1: TU_RES_TRACE resource-identity trace ======================
 * Record-time trace (DXVK records on a single CS thread, so record order equals
 * submission order).  Draws are recorded inside DXVK's per-render-pass secondary
 * command buffers before vkCmdBeginRendering of the primary, so draw lines are
 * buffered per command buffer, moved to the primary in vkCmdExecuteCommands and
 * written after the RP header line in tu_cmd_render.  Dispatches and transfers
 * are written immediately.
 * Columns: frame seq rp op name name2 info res
 *   frame = battle-frame counter (G-buffer RP >= 2 Mpx with >= 4 colour
 *           attachments that follows a Post-FX start draw), seq = line index,
 *   rp    = RP sequence number for RP/DRAW lines, '-' otherwise.
 *   res   = space-separated entries "slot=KIND:key=val:key=val...". */
#include <cstdarg>
#include <map>
#include <string>
#include <sys/stat.h>
#include "vk_enum_to_str.h"

int pons_rt_flag = -1;

struct PonsRtImg {
   uint64_t size;
   const void *img;
   VkFormat fmt;
   uint32_t w, h, d, mips, layers, usage, flags;
   bool ubwc;
};

struct PonsRtPending {
   std::string lines;   /* '\n'-separated line bodies (op name name2 info res) */
   char fs[16];
   uint32_t draws;
};

struct PonsRtState {
   pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
   int state = 0;            /* 0 = wait for start FS, 1 = logging, 2 = done */
   uint32_t max_ops = 600, ops = 0, skip = 0, starts = 0;
   uint64_t max_bytes = 4ull << 20, bytes = 0;
   uint64_t frame = 0, seq = 0, rp_seq = 0;
   bool pfx_seen = false;
   char start[32] = "e5f27646";
   char path[256] = "/data/user/0/io.github.pons/cache/amphora-tmp/res_trace.tsv";
   FILE *f = NULL;
   std::map<uint64_t, PonsRtImg> imgs;
   std::unordered_map<const void *, PonsRtPending> pending;
};
static PonsRtState s_rt;

int
pons_rt_init_flag(void)
{
   pthread_mutex_lock(&s_rt.mtx);
   if (pons_rt_flag < 0) {
      const char *v = getenv("TU_RES_TRACE");
      int en = (v && v[0] == '1') ? 1 : 0;
      if (en) {
         const char *e;
         if ((e = getenv("TU_RES_TRACE_OPS")) && atoi(e) > 0)
            s_rt.max_ops = (uint32_t)atoi(e);
         if ((e = getenv("TU_RES_TRACE_SKIP")) && atoi(e) > 0)
            s_rt.skip = (uint32_t)atoi(e);
         if ((e = getenv("TU_RES_TRACE_MAX_MB")) && atoi(e) > 0)
            s_rt.max_bytes = (uint64_t)atoi(e) << 20;
         if ((e = getenv("TU_RES_TRACE_START")) && e[0])
            snprintf(s_rt.start, sizeof(s_rt.start), "%s", e);
         if ((e = getenv("TU_RES_TRACE_FILE")) && e[0])
            snprintf(s_rt.path, sizeof(s_rt.path), "%s", e);
         fprintf(stderr, "[TU_RES_TRACE] on: start=%s skip=%u ops=%u max=%lluMB file=%s\n",
                 s_rt.start, s_rt.skip, s_rt.max_ops,
                 (unsigned long long)(s_rt.max_bytes >> 20), s_rt.path);
      }
      __atomic_store_n(&pons_rt_flag, en, __ATOMIC_RELEASE);
   }
   int r = pons_rt_flag;
   pthread_mutex_unlock(&s_rt.mtx);
   return r;
}

static void
pons_rt_write_locked(const char *s, size_t n)
{
   if (!s_rt.f) {
      if (s_rt.bytes)   /* already failed / finished */
         return;
      mkdir("/data/user/0/io.github.pons/cache/amphora-tmp", 0777);
      s_rt.f = fopen(s_rt.path, "w");
      if (!s_rt.f) {
         fprintf(stderr, "[TU_RES_TRACE] cannot open %s\n", s_rt.path);
         s_rt.state = 2;
         s_rt.bytes = 1;
         return;
      }
      int hn = fprintf(s_rt.f,
                       "#pons_res_trace v1 start=%s skip=%u ops=%u\n"
                       "#frame\tseq\trp\top\tname\tname2\tinfo\tres\n",
                       s_rt.start, s_rt.skip, s_rt.max_ops);
      s_rt.bytes += hn > 0 ? (uint64_t)hn : 0;
   }
   if (s_rt.bytes >= s_rt.max_bytes)
      return;
   fwrite(s, 1, n, s_rt.f);
   s_rt.bytes += n;
   if (s_rt.bytes >= s_rt.max_bytes) {
      fputs("#TRUNCATED (TU_RES_TRACE_MAX_MB)\n", s_rt.f);
      s_rt.state = 2;
   }
}

/* Emit one line body with the frame/seq/rp prefix. */
static void
pons_rt_emit_locked(const char *rp, const char *body, size_t n)
{
   char pre[64];
   int pn = snprintf(pre, sizeof(pre), "%llu\t%llu\t%s\t",
                     (unsigned long long)s_rt.frame,
                     (unsigned long long)s_rt.seq++, rp);
   std::string l;
   l.reserve(pn + n + 1);
   l.append(pre, pn);
   l.append(body, n);
   l.push_back('\n');
   pons_rt_write_locked(l.data(), l.size());
}

static void
pons_rt_appendf(std::string &o, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void
pons_rt_appendf(std::string &o, const char *fmt, ...)
{
   char b[512];
   va_list ap;
   va_start(ap, fmt);
   int n = vsnprintf(b, sizeof(b), fmt, ap);
   va_end(ap);
   if (n > 0)
      o.append(b, MIN2((size_t)n, sizeof(b) - 1));
}

static const char *
pons_rt_fmt(VkFormat f)
{
   const char *s = vk_Format_to_str(f);
   return (s && !strncmp(s, "VK_FORMAT_", 10)) ? s + 10 : (s ? s : "?");
}

static void
pons_rt_name12(char out[16], const struct ir3_shader_variant *v)
{
   const char *n = (v && v->name && v->name[0]) ? v->name : NULL;
   if (n) {
      const char *dot = strchr(n, '.');
      if (dot && dot - n <= 3)
         n = dot + 1;
      snprintf(out, 16, "%.12s", n);
   } else if (v && v->blake3_str[0]) {
      snprintf(out, 16, "%.12s", v->blake3_str);
   } else {
      snprintf(out, 16, "-");
   }
}

/* ":img=..." for the registered image containing iova (if any). */
static void
pons_rt_img_lookup_locked(std::string &o, uint64_t iova)
{
   if (!iova || s_rt.imgs.empty())
      return;
   auto it = s_rt.imgs.upper_bound(iova);
   if (it == s_rt.imgs.begin())
      return;
   --it;
   if (iova >= it->first + it->second.size)
      return;
   const PonsRtImg &r = it->second;
   pons_rt_appendf(o, ":img=0x%llx:ifmt=%s:ext=%ux%ux%u:mips=%u:layers=%u:usage=0x%x:iubwc=%d:off=0x%llx",
                   (unsigned long long)it->first, pons_rt_fmt(r.fmt), r.w, r.h, r.d,
                   r.mips, r.layers, r.usage, r.ubwc ? 1 : 0,
                   (unsigned long long)(iova - it->first));
}

static void
pons_rt_image_str(std::string &o, const struct tu_image *im)
{
   if (!im) {
      o += ":img=0";
      return;
   }
   pons_rt_appendf(o, ":img=0x%llx:ifmt=%s:ext=%ux%ux%u:mips=%u:layers=%u:usage=0x%x:iubwc=%d",
                   (unsigned long long)im->iova, pons_rt_fmt(im->vk.format),
                   im->vk.extent.width, im->vk.extent.height, im->vk.extent.depth,
                   im->vk.mip_levels, im->vk.array_layers, (unsigned)im->vk.usage,
                   im->layout[0].ubwc ? 1 : 0);
}

void
pons_rt_img_bind(const struct tu_image *image)
{
   if (!pons_rt_on() || !image || !image->iova)
      return;
   PonsRtImg r;
   r.size = image->total_size ? image->total_size : 1;
   r.img = image;
   r.fmt = image->vk.format;
   r.w = image->vk.extent.width;
   r.h = image->vk.extent.height;
   r.d = image->vk.extent.depth;
   r.mips = image->vk.mip_levels;
   r.layers = image->vk.array_layers;
   r.usage = (uint32_t)image->vk.usage;
   r.flags = (uint32_t)image->vk.create_flags;
   r.ubwc = image->layout[0].ubwc;
   pthread_mutex_lock(&s_rt.mtx);
   s_rt.imgs[image->iova] = r;
   pthread_mutex_unlock(&s_rt.mtx);
}

void
pons_rt_img_unbind(const struct tu_image *image)
{
   if (!pons_rt_on() || !image || !image->iova)
      return;
   pthread_mutex_lock(&s_rt.mtx);
   auto it = s_rt.imgs.find(image->iova);
   if (it != s_rt.imgs.end() && it->second.img == (const void *)image)
      s_rt.imgs.erase(it);
   pthread_mutex_unlock(&s_rt.mtx);
}

static const char *
pons_rt_dtype(VkDescriptorType t)
{
   switch (t) {
   case VK_DESCRIPTOR_TYPE_SAMPLER: return "SAMP";
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: return "CIS";
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: return "SI";
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: return "STI";
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: return "UTB";
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: return "STB";
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER: return "UBO";
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: return "SSBO";
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: return "UBOD";
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: return "SSBOD";
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT: return "IA";
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK: return "IUB";
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR: return "AS";
   case VK_DESCRIPTOR_TYPE_MUTABLE_EXT: return "MUT";
   default: return "?";
   }
}

/* Texture/IBO-style descriptor (TEX_MEMOBJ layout, A6XX/A7XX or A8XX). */
template <chip CHIP>
static void
pons_rt_tex_desc_locked(std::string &o, const uint32_t *cd)
{
   uint32_t *d = const_cast<uint32_t *>(cd);
   uint64_t va = tu_desc_get_addr<CHIP>(d);
   uint32_t w = 0, h = 0;
   tu_desc_get_dim<CHIP>(d, &w, &h);
   pons_rt_appendf(o, ":va=0x%llx:hw=%u:dim=%ux%u:ty=%u:ubwc=0x%llx",
                   (unsigned long long)va, (unsigned)tu_desc_get_format<CHIP>(d),
                   w, h, (unsigned)tu_desc_get_type<CHIP>(d),
                   (unsigned long long)tu_desc_get_ubwc<CHIP>(d));
   pons_rt_img_lookup_locked(o, va);
}

/* Buffer-view descriptor (SSBO / texel buffer). */
template <chip CHIP>
static void
pons_rt_buf_desc_locked(std::string &o, const uint32_t *cd)
{
   uint32_t *d = const_cast<uint32_t *>(cd);
   enum a6xx_format fmt = tu_desc_get_format<CHIP>(d);
   uint32_t bs = fmt == FMT6_32_UINT ? 4 : fmt == FMT6_16_UINT ? 2 : fmt == FMT6_8_UINT ? 1 : 0;
   uint64_t va = tu_desc_get_buffer_addr<CHIP>(d);
   uint64_t elems;
   if (CHIP >= A8XX) {
      elems = pkt_field_get(A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS, d[2]);
   } else {
      elems = pkt_field_get(A6XX_TEX_MEMOBJ_1_WIDTH, d[1]) |
              ((uint64_t)pkt_field_get(A6XX_TEX_MEMOBJ_1_HEIGHT, d[1]) << 15);
      va += (uint64_t)pkt_field_get(A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS, d[2]) * (bs ? bs : 1);
   }
   pons_rt_appendf(o, ":va=0x%llx:elems=%llu:hw=%u:sz=%llu",
                   (unsigned long long)va, (unsigned long long)elems, (unsigned)fmt,
                   (unsigned long long)(elems * bs));
}

/* Every binding of every bound set in set_mask. */
template <chip CHIP>
static void
pons_rt_descs_locked(std::string &o, struct tu_cmd_buffer *cmd,
                     VkPipelineBindPoint bp, uint32_t set_mask)
{
   struct tu_descriptor_state *ds = tu_get_descriptors_state(cmd, bp);
   uint32_t dyn_base = 0;
   for (uint32_t s = 0; s < MAX_SETS; s++) {
      struct tu_descriptor_set *set = ds->sets[s];
      const struct tu_descriptor_set_layout *L = set ? set->layout : NULL;
      uint32_t my_dyn = dyn_base;
      if (L)
         dyn_base += L->dynamic_offset_size;
      if (!(set_mask & (1u << s)))
         continue;
      if (!set || !L) {
         pons_rt_appendf(o, " s%u=UNBOUND", s);
         continue;
      }
      bool push = (set == &ds->push_set);
      for (uint32_t b = 0; b < L->binding_count; b++) {
         const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
         if (!B->array_size)
            continue;
         uint32_t n = MIN2(B->array_size, 8u);
         for (uint32_t e = 0; e < n; e++) {
            pons_rt_appendf(o, " s%u.b%u[%u]=%s:st=0x%x%s", s, b, e, pons_rt_dtype(B->type),
                            B->shader_stages, push ? ":push=1" : "");
            if (e == 0 && B->array_size > n)
               pons_rt_appendf(o, ":arr=%u", B->array_size);
            const uint32_t *d;
            if (vk_descriptor_type_is_dynamic(B->type)) {
               d = ds->dynamic_descriptors + (my_dyn + B->dynamic_offset_offset) / 4 +
                   e * (B->size / 4);
            } else if (B->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK) {
               pons_rt_appendf(o, ":sz=%u", B->size);
               continue;
            } else {
               if (!set->mapped_ptr) {
                  o += ":nomap=1";
                  continue;
               }
               d = set->mapped_ptr + B->offset / 4 + e * (B->size / 4);
            }
            switch (B->type) {
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
            case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: {
               uint64_t va = d[0] | ((uint64_t)(d[1] & A6XX_UBO_1_BASE_HI__MASK) << 32);
               uint32_t vec4 = (d[1] & A6XX_UBO_1_SIZE__MASK) >> A6XX_UBO_1_SIZE__SHIFT;
               pons_rt_appendf(o, ":va=0x%llx:sz=%u", (unsigned long long)va, vec4 * 16u);
               break;
            }
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
               pons_rt_buf_desc_locked<CHIP>(o, d);
               break;
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
               pons_rt_tex_desc_locked<CHIP>(o, d);
               break;
            case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
               pons_rt_tex_desc_locked<CHIP>(o, d);
               pons_rt_appendf(o, ":samp0=0x%08x:samp1=0x%08x",
                               d[FDL6_TEX_CONST_DWORDS], d[FDL6_TEX_CONST_DWORDS + 1]);
               break;
            case VK_DESCRIPTOR_TYPE_SAMPLER:
               pons_rt_appendf(o, ":samp0=0x%08x:samp1=0x%08x", d[0], d[1]);
               break;
            default:
               pons_rt_appendf(o, ":raw=%08x.%08x.%08x.%08x.%08x.%08x",
                               d[0], d[1], d[2], d[3], d[4], d[5]);
               break;
            }
         }
      }
   }
}

static void
pons_rt_push_consts(std::string &o, const struct tu_cmd_buffer *cmd)
{
   int last = -1;
   for (int i = 0; i < 32; i++)
      if (cmd->push_constants[i])
         last = i;
   if (last < 0)
      return;
   o += ";pc=";
   for (int i = 0; i <= last; i++)
      pons_rt_appendf(o, "%s%x", i ? "," : "", cmd->push_constants[i]);
}

/* tu6_draw_common hook (record time, any command buffer level). */
template <chip CHIP>
static void
pons_rt_draw(struct tu_cmd_buffer *cmd, bool indexed, uint32_t draw_count)
{
   if (s_rt.state == 2)
      return;
   const struct tu_shader *fsh = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   const struct ir3_shader_variant *fv = fsh ? fsh->variant : NULL;
   char fs12[16];
   pons_rt_name12(fs12, fv);
   bool is_start = !strncmp(fs12, s_rt.start, strlen(s_rt.start));
   if (s_rt.state == 0 && !is_start)
      return;
   pthread_mutex_lock(&s_rt.mtx);
   if (is_start)
      s_rt.pfx_seen = true;
   if (s_rt.state == 0 && is_start) {
      if (s_rt.starts++ >= s_rt.skip) {
         s_rt.state = 1;
         fprintf(stderr, "[TU_RES_TRACE] armed at start match #%u (frame %llu)\n",
                 s_rt.starts, (unsigned long long)s_rt.frame);
      }
   }
   if (s_rt.state != 1) {
      pthread_mutex_unlock(&s_rt.mtx);
      return;
   }
   if (++s_rt.ops >= s_rt.max_ops)
      s_rt.state = 2;   /* this op is still logged */

   const struct tu_shader *vsh = cmd->state.shaders[MESA_SHADER_VERTEX];
   char vs12[16];
   pons_rt_name12(vs12, vsh ? vsh->variant : NULL);
   uint32_t mask = 0;
   for (unsigned st = MESA_SHADER_VERTEX; st <= MESA_SHADER_FRAGMENT; st++)
      if (cmd->state.shaders[st])
         mask |= cmd->state.shaders[st]->active_desc_sets;

   std::string body;
   body.reserve(1024);
   pons_rt_appendf(body, "DRAW\t%s\t%s\tdc=%u;indexed=%d;cnt=%u;lvl=%s;sets=0x%x",
                   fs12, vs12, cmd->state.rp.drawcall_count, indexed ? 1 : 0, draw_count,
                   cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY ? "P" : "S", mask);
   if (fv && fv->name && fv->name[0])
      pons_rt_appendf(body, ";fsname=%.40s", fv->name);
   {
      /* blend / write mask / viewport: lets the analyzer treat a LOAD render
       * target that is fully overwritten (1 full-screen no-blend draw) as dead. */
      const struct vk_dynamic_graphics_state *dy = &cmd->vk.dynamic_graphics_state;
      uint32_t bmask = 0;
      std::string wm;
      for (uint32_t i = 0; i < MIN2(dy->cb.attachment_count, 8u); i++) {
         if (dy->cb.attachments[i].blend_enable)
            bmask |= 1u << i;
         pons_rt_appendf(wm, "%s%x", i ? "," : "", (unsigned)dy->cb.attachments[i].write_mask);
      }
      pons_rt_appendf(body, ";blend=0x%x;wm=%s;a2c=%d", bmask, wm.empty() ? "-" : wm.c_str(),
                      dy->ms.alpha_to_coverage_enable ? 1 : 0);
      if (dy->vp.viewport_count > 0) {
         const VkViewport &v = dy->vp.viewports[0];
         pons_rt_appendf(body, ";vp=%.0fx%.0f+%.0f+%.0f", v.width, v.height, v.x, v.y);
      }
      if (dy->vp.scissor_count > 0) {
         const VkRect2D &sc = dy->vp.scissors[0];
         pons_rt_appendf(body, ";sc=%ux%u+%d+%d", sc.extent.width, sc.extent.height,
                         sc.offset.x, sc.offset.y);
      }
   }
   pons_rt_push_consts(body, cmd);
   body += "\t";
   pons_rt_descs_locked<CHIP>(body, cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mask);

   PonsRtPending &p = s_rt.pending[(const void *)cmd];
   if (!p.draws)
      snprintf(p.fs, sizeof(p.fs), "%s", fs12);
   p.draws++;
   p.lines += body;
   p.lines += '\n';
   pthread_mutex_unlock(&s_rt.mtx);
}

/* tu_dispatch hook. */
template <chip CHIP>
static void
pons_rt_dispatch(struct tu_cmd_buffer *cmd, const uint32_t *blocks, bool indirect, bool lpac)
{
   if (s_rt.state != 1)
      return;
   pthread_mutex_lock(&s_rt.mtx);
   if (s_rt.state != 1) {
      pthread_mutex_unlock(&s_rt.mtx);
      return;
   }
   if (++s_rt.ops >= s_rt.max_ops)
      s_rt.state = 2;
   const struct tu_shader *csh = cmd->state.shaders[MESA_SHADER_COMPUTE];
   const struct ir3_shader_variant *cv = csh ? csh->variant : NULL;
   char cs12[16];
   pons_rt_name12(cs12, cv);
   uint32_t mask = csh ? csh->active_desc_sets : 0;
   std::string body;
   body.reserve(1024);
   pons_rt_appendf(body, "DISPATCH\t%s\t%.12s\tgrid=%ux%ux%u;local=%ux%ux%u;indirect=%d;lpac=%d;sets=0x%x",
                   cs12, cv ? cv->blake3_str : "-",
                   indirect ? 0 : blocks[0], indirect ? 0 : blocks[1], indirect ? 0 : blocks[2],
                   cv ? cv->local_size[0] : 0, cv ? cv->local_size[1] : 0, cv ? cv->local_size[2] : 0,
                   indirect ? 1 : 0, lpac ? 1 : 0, mask);
   if (cv && cv->name && cv->name[0])
      pons_rt_appendf(body, ";csname=%.40s", cv->name);
   pons_rt_push_consts(body, cmd);
   body += "\t";
   pons_rt_descs_locked<CHIP>(body, cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mask);
   pons_rt_emit_locked("-", body.data(), body.size());
   fflush(s_rt.f ? s_rt.f : stderr);
   pthread_mutex_unlock(&s_rt.mtx);
}

/* tu_cmd_render hook (primary, end of render pass): frame counter, RP header,
 * then the buffered draw lines of this pass. */
static void
pons_rt_render(struct tu_cmd_buffer *cmd)
{
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_render_pass *pass = cmd->state.pass;
   pthread_mutex_lock(&s_rt.mtx);
   uint32_t max_c = 0;
   if (pass)
      for (uint32_t sp = 0; sp < pass->subpass_count; sp++)
         max_c = MAX2(max_c, pass->subpasses[sp].color_count);
   if (fb && (uint64_t)fb->width * fb->height >= 2000000ull && max_c >= 4 && s_rt.pfx_seen) {
      s_rt.frame++;
      s_rt.pfx_seen = false;
   }
   auto it = s_rt.pending.find((const void *)cmd);
   bool have = it != s_rt.pending.end() && !it->second.lines.empty();
   if (!have && s_rt.state != 1) {
      if (it != s_rt.pending.end())
         s_rt.pending.erase(it);
      pthread_mutex_unlock(&s_rt.mtx);
      return;
   }
   uint64_t rp = ++s_rt.rp_seq;
   char rps[24];
   snprintf(rps, sizeof(rps), "%llu", (unsigned long long)rp);
   const VkRect2D ra = cmd->state.render_areas[0];
   std::string body;
   body.reserve(1024);
   pons_rt_appendf(body, "RP\t%s\t-\tfb=%ux%u;layers=%u;ra=%ux%u+%d+%d;subpasses=%u;atts=%u;draws=%u",
                   have ? it->second.fs : "-",
                   fb ? fb->width : 0, fb ? fb->height : 0, fb ? fb->layers : 0,
                   ra.extent.width, ra.extent.height, ra.offset.x, ra.offset.y,
                   pass ? pass->subpass_count : 0, pass ? pass->attachment_count : 0,
                   have ? it->second.draws : 0);
   body += "\t";
   for (uint32_t a = 0; pass && a < pass->attachment_count; a++) {
      const struct tu_render_pass_attachment *att = &pass->attachments[a];
      char role[16] = "x";
      for (uint32_t sp = 0; sp < pass->subpass_count; sp++) {
         const struct tu_subpass *sub = &pass->subpasses[sp];
         for (uint32_t c = 0; c < sub->color_count; c++)
            if (sub->color_attachments[c].attachment == a)
               snprintf(role, sizeof(role), "c%u", c);
         if (sub->depth_stencil_attachment.attachment == a)
            snprintf(role, sizeof(role), "ds");
         if (sub->resolve_attachments)
            for (uint32_t c = 0; c < sub->resolve_count; c++)
               if (sub->resolve_attachments[c].attachment == a)
                  snprintf(role, sizeof(role), "r%u", c);
      }
      const struct tu_image_view *iv =
         cmd->state.attachments ? cmd->state.attachments[a] : NULL;
      pons_rt_appendf(body, "%satt%u=%s:va=0x%llx:fmt=%s:l=%d:s=%d:clr=0x%x:ls=%d:ss=%d:samples=%u",
                      a ? " " : "", a, role,
                      (unsigned long long)(iv ? iv->view.base_addr : 0),
                      pons_rt_fmt(att->format), att->load ? 1 : 0, att->store ? 1 : 0,
                      (unsigned)att->clear_mask, att->load_stencil ? 1 : 0,
                      att->store_stencil ? 1 : 0, (unsigned)att->samples);
      if (iv)
         pons_rt_appendf(body, ":vdim=%ux%u", iv->view.width, iv->view.height);
      pons_rt_image_str(body, iv ? iv->image : NULL);
   }
   pons_rt_emit_locked(rps, body.data(), body.size());
   if (have) {
      const std::string &L = it->second.lines;
      size_t pos = 0;
      while (pos < L.size()) {
         size_t nl = L.find('\n', pos);
         if (nl == std::string::npos)
            nl = L.size();
         if (nl > pos)
            pons_rt_emit_locked(rps, L.data() + pos, nl - pos);
         pos = nl + 1;
      }
   }
   if (it != s_rt.pending.end())
      s_rt.pending.erase(it);
   if (s_rt.f)
      fflush(s_rt.f);
   pthread_mutex_unlock(&s_rt.mtx);
}

/* vkCmdExecuteCommands (RENDER_PASS_CONTINUE secondaries): move draw lines. */
static void
pons_rt_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *secondary)
{
   pthread_mutex_lock(&s_rt.mtx);
   auto it = s_rt.pending.find((const void *)secondary);
   if (it != s_rt.pending.end()) {
      if (!it->second.lines.empty()) {
         PonsRtPending &p = s_rt.pending[(const void *)cmd];
         if (!p.draws)
            snprintf(p.fs, sizeof(p.fs), "%s", it->second.fs);
         p.draws += it->second.draws;
         p.lines += it->second.lines;
      }
      s_rt.pending.erase((const void *)secondary);
   }
   pthread_mutex_unlock(&s_rt.mtx);
}

/* vkBeginCommandBuffer: drop stale lines of a re-recorded command buffer. */
static void
pons_rt_cmd_begin(struct tu_cmd_buffer *cmd)
{
   pthread_mutex_lock(&s_rt.mtx);
   s_rt.pending.erase((const void *)cmd);
   pthread_mutex_unlock(&s_rt.mtx);
}

/* Transfers (tu_clear_blit.cc): written immediately, not counted in ops. */
void
pons_rt_xfer(struct tu_cmd_buffer *cmd, const char *op,
             const struct tu_image *src, const struct tu_image *dst)
{
   if (__builtin_expect(cmd->pons_c4.armed, 0))   /* PONS v128 C4 */
      pons_c4_on_xfer(cmd, src, dst);
   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_xfer(cmd, op, src, dst);
   if (__builtin_expect((cmd->pons_c5.armed && !cmd->pons_c5.decided) ||
                        cmd->pons_c5.skip_on, 0))   /* PONS v131 C5 */
      pons_c5_on_xfer(cmd, op, src, dst);
   if (__builtin_expect(cmd->pons_csf.any_skip, 0))   /* PONS v131 CS */
      pons_csf_on_xfer(cmd, op, src, dst);
   if (__builtin_expect(cmd->pons_sb.any_skip, 0))   /* PONS v133 SSR-Blur */
      pons_sb_on_xfer(cmd, op, src, dst);
   if (!pons_rt_on() || s_rt.state != 1)
      return;
   pthread_mutex_lock(&s_rt.mtx);
   if (s_rt.state == 1) {
      std::string body;
      pons_rt_appendf(body, "%s\t-\t-\tin_rp=%d\t", op, cmd->state.pass ? 1 : 0);
      if (src) {
         body += "src=X";
         pons_rt_image_str(body, src);
      }
      if (dst) {
         body += src ? " dst=X" : "dst=X";
         pons_rt_image_str(body, dst);
      }
      pons_rt_emit_locked("-", body.data(), body.size());
   }
   pthread_mutex_unlock(&s_rt.mtx);
}
/* ==== end PONS v121 G1 ====================================================== */

static void
tu_clean_all_pending(struct tu_cache_state *cache);

static void pons_c5_on_render(struct tu_cmd_buffer *cmd, bool is_sysmem);

template <chip CHIP>
void
tu_cmd_render(struct tu_cmd_buffer *cmd_buffer,
              const VkOffset2D *fdm_offsets)
{
   if (__builtin_expect(!cmd_buffer->lpac_sealed, 0))
      tu_lpac_seal_why(cmd_buffer, "RP");
   if (__builtin_expect(PONS_FUSE_WATCH(cmd_buffer), 0)) {
      pons_lpac_trace(cmd_buffer, "RP");
      if (pons_lpac_log_enabled())
         cmd_buffer->lpac_trace_done = true;
   }

   if (__builtin_expect(pons_lpac_mode() >= 2 && cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
                        cmd_buffer->state.pass && cmd_buffer->state.framebuffer, 0)) {
      const struct tu_framebuffer *fb = cmd_buffer->state.framebuffer;
      const struct tu_render_pass *pass = cmd_buffer->state.pass;
      uint64_t fb_px = (uint64_t)fb->width * fb->height;
      uint32_t col = pass->subpass_count > 0 ? pass->subpasses[0].color_count : 0;
      uint32_t dep_att = pass->subpass_count > 0 ? pass->subpasses[0].depth_stencil_attachment.attachment : VK_ATTACHMENT_UNUSED;
      bool has_dep = (dep_att != VK_ATTACHMENT_UNUSED);
      VkFormat dep_fmt = (has_dep && dep_att < pass->attachment_count) ? pass->attachments[dep_att].format : VK_FORMAT_UNDEFINED;
      VkFormat col0_fmt = (col > 0 && pass->attachment_count > 0) ? pass->attachments[0].format : VK_FORMAT_UNDEFINED;
      uint32_t draws = cmd_buffer->state.rp.drawcall_count;

      if (has_dep && draws > 0 &&
          (dep_fmt == VK_FORMAT_D32_SFLOAT || dep_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT)) {
         cmd_buffer->has_3d_scene_depth_rp = true;
      }

      if (fb_px >= 2000000ull && col >= 4) {
         cmd_buffer->device->lpac_frame_stage = 1;
      } else if (cmd_buffer->device->lpac_frame_stage >= 1 && cmd_buffer->device->lpac_frame_stage < 3 &&
                 fb_px >= 2000000ull && col == 1 && has_dep &&
                 col0_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && draws > 0) {
         cmd_buffer->device->lpac_frame_stage = 2;
      } else if (cmd_buffer->device->lpac_frame_stage == 2 &&
                 cmd_buffer->postfx_split_entry == 0 &&
                 !(cmd_buffer->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) &&
                 fb_px >= 2000000ull && col == 1 && !has_dep &&
                 col0_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && draws == 1) {
         /* Exact boundary before Frame N 19ms pure screen-space Post-FX chain (e5f27646..Present) */
         tu_clean_all_pending(&cmd_buffer->state.cache);
         cmd_buffer->state.cache.flush_bits |=
            TU_CMD_FLAG_CCU_CLEAN_COLOR | TU_CMD_FLAG_CCU_CLEAN_DEPTH |
            TU_CMD_FLAG_CACHE_CLEAN | TU_CMD_FLAG_WAIT_FOR_IDLE;
         tu_emit_cache_flush<CHIP>(cmd_buffer);
         tu_cs_end(&cmd_buffer->cs);
         cmd_buffer->postfx_split_entry = cmd_buffer->cs.entry_count;
         tu_cs_begin(&cmd_buffer->cs);
         tu6_reinit_split_cs<CHIP>(cmd_buffer, &cmd_buffer->cs);
         cmd_buffer->device->lpac_frame_stage = 3;
      }
   }

   if (__builtin_expect(pons_rt_on(), 0))   /* PONS v121 G1 */
      pons_rt_render(cmd_buffer);

   if (cmd_buffer->state.rp.has_tess)
      tu6_lazy_emit_tessfactor_addr<CHIP>(cmd_buffer);

   tu_autotune::rp_key_opt rp_key = cmd_buffer->device->autotune->emit_preempt_latency_tracking_rp_hash(cmd_buffer);

   tu_occlusion_query_render_begin<CHIP>(cmd_buffer);

   tu_autotune::rp_ctx_t rp_ctx = NULL;
   bool is_sysmem = use_sysmem_rendering(cmd_buffer, &rp_ctx, rp_key);
   if (__builtin_expect(cmd_buffer->pons_c5.cur_cand, 0))   /* PONS v131 C5 */
      pons_c5_on_render(cmd_buffer, is_sysmem);
   uint64_t rp_iova0 = 0, rp_iova1 = 0;
   bool rp_timed = false;
   if (__builtin_expect(pons_rp_timing_enabled(), 0)) {
      if (pons_rp_timing_alloc(cmd_buffer, is_sysmem, &rp_iova0, &rp_iova1) != UINT32_MAX) {
         tu_cs_emit_wfi(&cmd_buffer->cs);
         cmd_buffer->cs.reg_to_mem(rp_iova0, CP_ALWAYS_ON_COUNTER(CHIP));
         rp_timed = true;
      }
   }
   if (__builtin_expect(pons_wf_enabled(), 0) && cmd_buffer->state.pass && cmd_buffer->state.framebuffer) {
      uint64_t fb_px = (uint64_t)cmd_buffer->state.framebuffer->width * cmd_buffer->state.framebuffer->height;
      uint32_t max_c = 0;
      for (uint32_t sp = 0; sp < cmd_buffer->state.pass->subpass_count; sp++)
         if (cmd_buffer->state.pass->subpasses[sp].color_count > max_c)
            max_c = cmd_buffer->state.pass->subpasses[sp].color_count;
      if (fb_px >= 2000000ull && max_c >= 4)
         pons_wf_mark_battle_frame();
   }
   uint64_t wf_rp_i0 = 0, wf_rp_i1 = 0;
   bool wf_rp_timed = false;
   if (__builtin_expect(pons_wf_enabled(), 0)) {
      uint32_t wf_rp_tag = cmd_buffer->state.framebuffer ?
         ((cmd_buffer->state.framebuffer->width << 16) |
          (cmd_buffer->state.framebuffer->height & 0xffffu)) : 0u;
      if (pons_wf_alloc(cmd_buffer->device, PONS_WF_RENDER_PASS, wf_rp_tag, is_sysmem ? 0 : 1, &wf_rp_i0, &wf_rp_i1)) {
         tu_cs_emit_wfi(&cmd_buffer->cs);
         cmd_buffer->cs.reg_to_mem(wf_rp_i0, CP_ALWAYS_ON_COUNTER(CHIP));
         wf_rp_timed = true;
      }
   }
   cmd_buffer->state.wf_in_rp = true;
   if (is_sysmem)
      tu_cmd_render_sysmem<CHIP>(cmd_buffer, rp_ctx);
   else
      tu_cmd_render_tiles<CHIP>(cmd_buffer, rp_ctx, fdm_offsets);
   cmd_buffer->state.wf_in_rp = false;
   if (__builtin_expect(wf_rp_timed, 0)) {
      tu_cs_emit_wfi(&cmd_buffer->cs);
      cmd_buffer->cs.reg_to_mem(wf_rp_i1, CP_ALWAYS_ON_COUNTER(CHIP));
   }
   if (__builtin_expect(rp_timed, 0)) {
      tu_cs_emit_wfi(&cmd_buffer->cs);
      cmd_buffer->cs.reg_to_mem(rp_iova1, CP_ALWAYS_ON_COUNTER(CHIP));
   }

   tu_occlusion_query_render_end<CHIP>(cmd_buffer);
}

static void tu_reset_render_pass(struct tu_cmd_buffer *cmd_buffer)
{
   /* discard draw_cs and draw_epilogue_cs entries now that the tiles are
      rendered */
   tu_cs_discard_entries(&cmd_buffer->draw_cs);
   tu_cs_begin(&cmd_buffer->draw_cs);
   tu_cs_discard_entries(&cmd_buffer->draw_epilogue_cs);
   tu_cs_begin(&cmd_buffer->draw_epilogue_cs);

   cmd_buffer->state.pass = NULL;
   cmd_buffer->state.subpass = NULL;
   cmd_buffer->state.framebuffer = NULL;
   cmd_buffer->state.attachments = NULL;
   cmd_buffer->state.clear_values = NULL;
   cmd_buffer->state.gmem_layout = TU_GMEM_LAYOUT_COUNT; /* invalid value to prevent looking up gmem offsets */
   cmd_buffer->state.gmem_layout_divisor = 0;
   cmd_buffer->state.renderpass_cb_disabled = false;
   memset(&cmd_buffer->state.rp, 0, sizeof(cmd_buffer->state.rp));

   /* LRZ is not valid next time we use it */
   cmd_buffer->state.lrz.valid = false;
   cmd_buffer->state.dirty |= TU_CMD_DIRTY_LRZ;

   /* Patchpoints have been executed */
   util_dynarray_clear(&cmd_buffer->fdm_bin_patchpoints);
   ralloc_free(cmd_buffer->patchpoints_ctx);
   cmd_buffer->patchpoints_ctx = NULL;

   /* Discard RP trace contents */
   u_trace_disable_event_range(cmd_buffer->trace_renderpass_start,
                               u_trace_end_iterator(&cmd_buffer->rp_trace));
   cmd_buffer->trace_renderpass_start =
      u_trace_end_iterator(&cmd_buffer->rp_trace);
}

static VkResult
tu_create_cmd_buffer(struct vk_command_pool *pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct tu_device *device =
      container_of(pool->base.device, struct tu_device, vk);
   struct tu_cmd_buffer *cmd_buffer;

   cmd_buffer = static_cast<struct tu_cmd_buffer *>(vk_zalloc(
      &pool->alloc, sizeof(*cmd_buffer), 8,
      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT));

   if (cmd_buffer == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init(pool, &cmd_buffer->vk,
                                            &tu_cmd_buffer_ops, level);
   if (result != VK_SUCCESS) {
      vk_free(&pool->alloc, cmd_buffer);
      return result;
   }

   cmd_buffer->device = device;

   u_trace_init(&cmd_buffer->trace, &device->trace_context);
   u_trace_init(&cmd_buffer->rp_trace, &device->trace_context);
   u_trace_init(&cmd_buffer->pre_chain.rp_trace, &device->trace_context);
   cmd_buffer->trace_renderpass_start =
      u_trace_begin_iterator(&cmd_buffer->rp_trace);
   new (&cmd_buffer->autotune_ctx) tu_autotune::cmd_buf_ctx(*device->autotune);

   if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS)) {
      cmd_buffer->status_bo = tu_cmd_buffer_setup_status_tracking(device);
      if (cmd_buffer->status_bo == NULL) {
         mesa_logw("Failed creating cmd_buffer status_bo. "
                   "Won't track status for this cmd_buffer.");
      }
   }

   tu_cs_init_ib1(&cmd_buffer->cs, device, TU_CS_MODE_GROW, 4096, "cmd cs");
   tu_cs_init_ib1(&cmd_buffer->lpac_cs, device, TU_CS_MODE_GROW, 4096, "lpac cs");
   tu_cs_init(&cmd_buffer->draw_cs, device, TU_CS_MODE_GROW, 4096, "draw cs");
   tu_cs_init(&cmd_buffer->tile_store_cs, device, TU_CS_MODE_GROW, 2048, "tile store cs");
   tu_cs_init(&cmd_buffer->draw_epilogue_cs, device, TU_CS_MODE_GROW, 4096, "draw epilogue cs");
   tu_cs_init(&cmd_buffer->sub_cs, device, TU_CS_MODE_SUB_STREAM, 2048, "draw sub cs");
   tu_cs_init(&cmd_buffer->pre_chain.draw_cs, device, TU_CS_MODE_GROW, 4096, "prechain draw cs");
   tu_cs_init(&cmd_buffer->pre_chain.draw_epilogue_cs, device, TU_CS_MODE_GROW, 4096, "prechain draw epiligoue cs");

   for (unsigned i = 0; i < MAX_BIND_POINTS; i++)
      cmd_buffer->descriptors[i].push_set.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;

   *cmd_buffer_out = &cmd_buffer->vk;

   return VK_SUCCESS;
}

static void
tu_cmd_buffer_destroy(struct vk_command_buffer *vk_cmd_buffer)
{
   struct tu_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buffer, struct tu_cmd_buffer, vk);

   tu_cs_finish(&cmd_buffer->cs);
   tu_cs_finish(&cmd_buffer->lpac_cs);
   tu_cs_finish(&cmd_buffer->draw_cs);
   tu_cs_finish(&cmd_buffer->tile_store_cs);
   tu_cs_finish(&cmd_buffer->draw_epilogue_cs);
   tu_cs_finish(&cmd_buffer->sub_cs);
   tu_cs_finish(&cmd_buffer->pre_chain.draw_cs);
   tu_cs_finish(&cmd_buffer->pre_chain.draw_epilogue_cs);

   if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS)) {
      tu_cmd_buffer_status_check_idle(cmd_buffer);
      tu_bo_unmap(cmd_buffer->device, cmd_buffer->status_bo, false);
      tu_bo_finish(cmd_buffer->device, cmd_buffer->status_bo);
   }

   u_trace_fini(&cmd_buffer->trace);
   u_trace_fini(&cmd_buffer->rp_trace);
   u_trace_fini(&cmd_buffer->pre_chain.rp_trace);

   cmd_buffer->autotune_ctx.~cmd_buf_ctx();

   for (unsigned i = 0; i < MAX_BIND_POINTS; i++) {
      if (cmd_buffer->descriptors[i].push_set.layout)
         vk_descriptor_set_layout_unref(&cmd_buffer->device->vk,
                                        &cmd_buffer->descriptors[i].push_set.layout->vk);
      vk_free(&cmd_buffer->device->vk.alloc,
              cmd_buffer->descriptors[i].push_set.mapped_ptr);
   }

   util_dynarray_foreach (&cmd_buffer->msrtss_color_temporaries,
                          struct tu_device_memory *, mem) {
      tu_destroy_memory(cmd_buffer->device, *mem);
   }
   util_dynarray_fini(&cmd_buffer->msrtss_color_temporaries);
   util_dynarray_foreach (&cmd_buffer->msrtss_depth_temporaries,
                          struct tu_device_memory *, mem) {
      tu_destroy_memory(cmd_buffer->device, *mem);
   }
   util_dynarray_fini(&cmd_buffer->msrtss_depth_temporaries);

   ralloc_free(cmd_buffer->patchpoints_ctx);
   ralloc_free(cmd_buffer->pre_chain.patchpoints_ctx);
   util_dynarray_fini(&cmd_buffer->fdm_bin_patchpoints);
   util_dynarray_fini(&cmd_buffer->pre_chain.fdm_bin_patchpoints);
   util_dynarray_fini(&cmd_buffer->vis_stream_patchpoints);
   util_dynarray_fini(&cmd_buffer->cb_control_points);

   util_dynarray_foreach (&cmd_buffer->vis_stream_bos, struct tu_bo *,
                          bo) {
      tu_bo_finish(cmd_buffer->device, *bo);
   }

   mtx_lock(&cmd_buffer->device->vis_stream_suballocator_mtx);
   util_dynarray_foreach (&cmd_buffer->vis_stream_cs_bos,
                          struct tu_vis_stream_patchpoint_cs,
                          bo) {
      tu_suballoc_bo_free(&cmd_buffer->device->vis_stream_suballocator,
                          &bo->cs_bo);
      tu_suballoc_bo_free(&cmd_buffer->device->vis_stream_suballocator,
                          &bo->fence_bo);
   }
   mtx_unlock(&cmd_buffer->device->vis_stream_suballocator_mtx);

   util_dynarray_fini(&cmd_buffer->vis_stream_bos);
   util_dynarray_fini(&cmd_buffer->vis_stream_cs_bos);

   vk_command_buffer_finish(&cmd_buffer->vk);
   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer);
}

static void
tu_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    UNUSED VkCommandBufferResetFlags flags)
{
   struct tu_cmd_buffer *cmd_buffer =
      container_of(vk_cmd_buffer, struct tu_cmd_buffer, vk);

   VkResult status_check_result = VK_SUCCESS;
   if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS))
      status_check_result = tu_cmd_buffer_status_check_idle(cmd_buffer);

    vk_command_buffer_reset(&cmd_buffer->vk);

    if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS) &&
        status_check_result != VK_SUCCESS) {
       cmd_buffer->vk.record_result = status_check_result;
    }

   tu_cs_reset(&cmd_buffer->cs);
   tu_cs_reset(&cmd_buffer->lpac_cs);
   cmd_buffer->lpac_bound_shader = NULL;
   cmd_buffer->lpac_dispatches = 0;
   cmd_buffer->lpac_copy_ops = 0;
   cmd_buffer->lpac_total_wgs = 0;
   cmd_buffer->postfx_split_entry = 0;
   cmd_buffer->lpac_active = false;
   cmd_buffer->lpac_started = false;
   cmd_buffer->lpac_sealed = true;
   cmd_buffer->has_3d_scene_depth_rp = false;
   cmd_buffer->lpac_flush_bits = (enum tu_cmd_flush_bits)0;
   cmd_buffer->lpac_saw_img_xfer = false;
   cmd_buffer->lpac_has_gfx_side_ops = false;
   cmd_buffer->lpac_has_gfx_compute = false;
   cmd_buffer->lpac_has_gfx_buf_write = false;
   cmd_buffer->lpac_has_gfx_img_op = false;
   cmd_buffer->lpac_b2i_src_overflow = false;
   cmd_buffer->lpac_b2i_src_count = 0;
   cmd_buffer->lpac_cloth_dispatches = 0;
   cmd_buffer->lpac_bypassed_img_xfers = 0;
   cmd_buffer->lpac_seal_reason = NULL;
   tu_cs_reset(&cmd_buffer->draw_cs);
   tu_cs_reset(&cmd_buffer->tile_store_cs);
   tu_cs_reset(&cmd_buffer->draw_epilogue_cs);
   tu_cs_reset(&cmd_buffer->sub_cs);
   tu_cs_reset(&cmd_buffer->pre_chain.draw_cs);
   tu_cs_reset(&cmd_buffer->pre_chain.draw_epilogue_cs);

   cmd_buffer->autotune_ctx.reset(*cmd_buffer->device->autotune);

   for (unsigned i = 0; i < MAX_BIND_POINTS; i++) {
      memset(&cmd_buffer->descriptors[i].sets, 0, sizeof(cmd_buffer->descriptors[i].sets));
      if (cmd_buffer->descriptors[i].push_set.layout) {
         vk_descriptor_set_layout_unref(&cmd_buffer->device->vk,
                                        &cmd_buffer->descriptors[i].push_set.layout->vk);
      }
      vk_free(&cmd_buffer->device->vk.alloc, cmd_buffer->descriptors[i].push_set.mapped_ptr);
      memset(&cmd_buffer->descriptors[i].push_set, 0, sizeof(cmd_buffer->descriptors[i].push_set));
      cmd_buffer->descriptors[i].push_set.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET;
      cmd_buffer->descriptors[i].max_sets_bound = 0;
      cmd_buffer->descriptors[i].max_dynamic_offset_size = 0;
   }

   util_dynarray_foreach (&cmd_buffer->msrtss_color_temporaries,
                          struct tu_device_memory *, mem) {
      tu_destroy_memory(cmd_buffer->device, *mem);
   }
   util_dynarray_clear(&cmd_buffer->msrtss_color_temporaries);
   util_dynarray_foreach (&cmd_buffer->msrtss_depth_temporaries,
                          struct tu_device_memory *, mem) {
      tu_destroy_memory(cmd_buffer->device, *mem);
   }
   util_dynarray_clear(&cmd_buffer->msrtss_depth_temporaries);

   u_trace_fini(&cmd_buffer->trace);
   u_trace_init(&cmd_buffer->trace, &cmd_buffer->device->trace_context);
   u_trace_fini(&cmd_buffer->rp_trace);
   u_trace_init(&cmd_buffer->rp_trace, &cmd_buffer->device->trace_context);
   u_trace_fini(&cmd_buffer->pre_chain.rp_trace);
   u_trace_init(&cmd_buffer->pre_chain.rp_trace,
                &cmd_buffer->device->trace_context);
   cmd_buffer->trace_renderpass_start =
      u_trace_begin_iterator(&cmd_buffer->rp_trace);

   cmd_buffer->state.max_vbs_bound = 0;

   cmd_buffer->vsc_initialized = false;
   cmd_buffer->prev_fsr_is_null = false;

   ralloc_free(cmd_buffer->patchpoints_ctx);
   ralloc_free(cmd_buffer->pre_chain.patchpoints_ctx);
   cmd_buffer->patchpoints_ctx = NULL;
   cmd_buffer->pre_chain.patchpoints_ctx = NULL;
   util_dynarray_clear(&cmd_buffer->fdm_bin_patchpoints);
   util_dynarray_clear(&cmd_buffer->pre_chain.fdm_bin_patchpoints);
   util_dynarray_clear(&cmd_buffer->vis_stream_patchpoints);
   util_dynarray_clear(&cmd_buffer->cb_control_points);

   util_dynarray_foreach (&cmd_buffer->vis_stream_bos, struct tu_bo *,
                          bo) {
      tu_bo_finish(cmd_buffer->device, *bo);
   }

   mtx_lock(&cmd_buffer->device->vis_stream_suballocator_mtx);
   util_dynarray_foreach (&cmd_buffer->vis_stream_cs_bos,
                          struct tu_vis_stream_patchpoint_cs,
                          bo) {
      tu_suballoc_bo_free(&cmd_buffer->device->vis_stream_suballocator,
                          &bo->cs_bo);
      tu_suballoc_bo_free(&cmd_buffer->device->vis_stream_suballocator,
                          &bo->fence_bo);
   }
   mtx_unlock(&cmd_buffer->device->vis_stream_suballocator_mtx);

   util_dynarray_clear(&cmd_buffer->vis_stream_bos);
   util_dynarray_clear(&cmd_buffer->vis_stream_cs_bos);
}

const struct vk_command_buffer_ops tu_cmd_buffer_ops = {
   .create = tu_create_cmd_buffer,
   .reset = tu_reset_cmd_buffer,
   .destroy = tu_cmd_buffer_destroy,
};

/* Initialize the cache, assuming all necessary flushes have happened but *not*
 * invalidations.
 */
static void
tu_cache_init(struct tu_cache_state *cache)
{
   cache->flush_bits = 0;
   cache->pending_flush_bits = TU_CMD_FLAG_ALL_INVALIDATE;
}

/* Unlike the public entrypoint, this doesn't handle cache tracking, and
 * tracking the CCU state. It's used for the driver to insert its own command
 * buffer in the middle of a submit.
 */
VkResult
tu_cmd_buffer_begin(struct tu_cmd_buffer *cmd_buffer,
                    const VkCommandBufferBeginInfo *pBeginInfo)
{
   vk_command_buffer_begin(&cmd_buffer->vk, pBeginInfo);

   memset(&cmd_buffer->state, 0, sizeof(cmd_buffer->state));
   vk_dynamic_graphics_state_init(&cmd_buffer->vk.dynamic_graphics_state);
   cmd_buffer->vk.dynamic_graphics_state.vi = &cmd_buffer->state.vi;
   cmd_buffer->vk.dynamic_graphics_state.ms.sample_locations = &cmd_buffer->state.sl;
   cmd_buffer->state.index_size = 0xff; /* dirty restart index */
   cmd_buffer->state.gmem_layout = TU_GMEM_LAYOUT_COUNT; /* dirty value */
   bool is_secondary = (cmd_buffer->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   cmd_buffer->state.transfer_ccu_dirty = is_secondary;
   cmd_buffer->state.buf_transfer_ccu_dirty = is_secondary;
   cmd_buffer->state.cs_buf_uche_dirty = is_secondary;

   tu_cache_init(&cmd_buffer->state.cache);
   tu_cache_init(&cmd_buffer->state.renderpass_cache);
   cmd_buffer->usage_flags = pBeginInfo->flags;

   cmd_buffer->lpac_bound_shader = NULL;
   cmd_buffer->lpac_dispatches = 0;
   cmd_buffer->lpac_copy_ops = 0;
   cmd_buffer->lpac_total_wgs = 0;
   cmd_buffer->postfx_split_entry = 0;
   cmd_buffer->lpac_started = false;
   cmd_buffer->has_3d_scene_depth_rp = false;
   cmd_buffer->lpac_post_seal_disp = 0;
   cmd_buffer->lpac_post_seal_wgs = 0;
   cmd_buffer->lpac_seal_ra = 0;
   cmd_buffer->lpac_ts_ops = 0;
   cmd_buffer->lpac_trace_len = 0;
   cmd_buffer->lpac_trace_done = false;
   cmd_buffer->lpac_flush_bits = (enum tu_cmd_flush_bits)0;
   cmd_buffer->lpac_saw_img_xfer = false;
   cmd_buffer->lpac_has_gfx_side_ops = false;
   cmd_buffer->lpac_has_gfx_compute = false;
   cmd_buffer->lpac_has_gfx_buf_write = false;
   cmd_buffer->lpac_has_gfx_img_op = false;
   cmd_buffer->lpac_b2i_src_overflow = false;
   cmd_buffer->lpac_b2i_src_count = 0;
   cmd_buffer->lpac_cloth_dispatches = 0;
   cmd_buffer->lpac_bypassed_img_xfers = 0;
   cmd_buffer->lpac_seal_reason = NULL;
   if (__builtin_expect(pons_rt_on(), 0))   /* PONS v121 G1 */
      pons_rt_cmd_begin(cmd_buffer);
   memset(&cmd_buffer->pons_c1, 0, sizeof(cmd_buffer->pons_c1));   /* PONS v122 C1 */
   memset(&cmd_buffer->pons_c2, 0, sizeof(cmd_buffer->pons_c2));   /* PONS v127 C2 */
   memset(&cmd_buffer->pons_c2b, 0, sizeof(cmd_buffer->pons_c2b));   /* PONS v130 C2b */
   memset(&cmd_buffer->pons_c4, 0, sizeof(cmd_buffer->pons_c4));   /* PONS v128 C4 */
   memset(&cmd_buffer->pons_c5, 0, sizeof(cmd_buffer->pons_c5));   /* PONS v131 C5 */
   memset(&cmd_buffer->pons_csf, 0, sizeof(cmd_buffer->pons_csf)); /* PONS v131 CS */
   memset(&cmd_buffer->pons_sb, 0, sizeof(cmd_buffer->pons_sb));   /* PONS v133 SSR-Blur */
   cmd_buffer->pons_gfx_pipeline = NULL;   /* PONS v129 C2h */
   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
       pons_lpac_mode() > 0 &&
       !(pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)) {
      cmd_buffer->lpac_active = true;
      cmd_buffer->lpac_sealed = false;
      tu_cs_begin(&cmd_buffer->lpac_cs);
   } else {
      cmd_buffer->lpac_active = false;
      cmd_buffer->lpac_sealed = true;
   }

   tu_cs_begin(&cmd_buffer->cs);
   tu_cs_begin(&cmd_buffer->draw_cs);
   tu_cs_begin(&cmd_buffer->draw_epilogue_cs);

   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      pons_r2d_audit_add(PONS_R2D_CMDBUF_END, 1);
      if (u_trace_enabled(&cmd_buffer->device->trace_context)) {
         trace_start_cmd_buffer(&cmd_buffer->trace, &cmd_buffer->cs,
                                cmd_buffer, tu_env_debug_as_string(),
                                ir3_shader_debug_as_string());
      }
   }

   tu_cmd_buffer_status_gpu_write(cmd_buffer, TU_CMD_BUFFER_STATUS_ACTIVE);

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VkResult result = tu_cmd_buffer_begin(cmd_buffer, pBeginInfo);
   if (result != VK_SUCCESS)
      return result;

   /* setup initial configuration into command buffer */
   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      switch (cmd_buffer->queue_family_index) {
      case TU_QUEUE_GENERAL:
         TU_CALLX(cmd_buffer->device, tu_init_hw)(cmd_buffer, &cmd_buffer->cs);
         result = tu_cs_get_status(&cmd_buffer->cs);
         if (result != VK_SUCCESS)
            return vk_command_buffer_set_error(&cmd_buffer->vk, result);
         break;
      default:
         break;
      }
   } else if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      const bool pass_continue =
         pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;

      if (u_trace_enabled(&cmd_buffer->device->trace_context)) {
         trace_start_secondary_cmd_buffer(
            pass_continue ? &cmd_buffer->rp_trace : &cmd_buffer->trace,
            pass_continue ? &cmd_buffer->draw_cs : &cmd_buffer->cs,
            cmd_buffer);
      }

      assert(pBeginInfo->pInheritanceInfo);

      cmd_buffer->inherited_pipeline_statistics =
         pBeginInfo->pInheritanceInfo->pipelineStatistics;
      cmd_buffer->inherited_occlusion_query =
         pBeginInfo->pInheritanceInfo->occlusionQueryEnable;

      cmd_buffer->state.occlusion_query_may_be_running =
         pBeginInfo->pInheritanceInfo->occlusionQueryEnable;

      vk_foreach_struct_const(sType, ext, pBeginInfo->pInheritanceInfo) {
         switch (sType) {
         case VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_CONDITIONAL_RENDERING_INFO_EXT: {
            const VkCommandBufferInheritanceConditionalRenderingInfoEXT *cond_rend =
               static_cast<const VkCommandBufferInheritanceConditionalRenderingInfoEXT *>(ext);
            cmd_buffer->state.predication_active = cond_rend->conditionalRenderingEnable;
            break;
         }
         default:
            break;
         }
      }

      if (pass_continue) {
         const VkCommandBufferInheritanceRenderingInfo *rendering_info =
            vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                                 COMMAND_BUFFER_INHERITANCE_RENDERING_INFO);

         if (TU_DEBUG(DYNAMIC)) {
            rendering_info =
               vk_get_command_buffer_inheritance_rendering_info(cmd_buffer->vk.level,
                                                                pBeginInfo);
         }

         if (rendering_info) {
            tu_setup_dynamic_inheritance(cmd_buffer, rendering_info);
            cmd_buffer->state.pass = &cmd_buffer->dynamic_pass;
            cmd_buffer->state.subpass = &cmd_buffer->dynamic_subpasses[0];

            const VkRenderingAttachmentLocationInfoKHR *location_info =
               vk_find_struct_const(pBeginInfo->pInheritanceInfo->pNext,
                                    RENDERING_ATTACHMENT_LOCATION_INFO_KHR);
            if (location_info) {
               vk_common_CmdSetRenderingAttachmentLocationsKHR(commandBuffer,
                                                               location_info);
            }
            /* Unfortunately with dynamic renderpasses we get no indication
             * whether FDM is used in secondaries, so we have to assume it
             * always might be enabled.
             */
            cmd_buffer->state.fdm_enabled =
               cmd_buffer->device->vk.enabled_features.fragmentDensityMap ||
               TU_DEBUG(FDM);
         } else {
            cmd_buffer->state.pass = tu_render_pass_from_handle(pBeginInfo->pInheritanceInfo->renderPass);
            cmd_buffer->state.subpass =
               &cmd_buffer->state.pass->subpasses[pBeginInfo->pInheritanceInfo->subpass];
            cmd_buffer->state.fdm_enabled = cmd_buffer->state.pass->has_fdm;
         }
         tu_fill_render_pass_state(&cmd_buffer->state.vk_rp,
                                   &cmd_buffer->state.vk_mv,
                                   cmd_buffer->state.pass,
                                   cmd_buffer->state.subpass);
         vk_cmd_set_cb_attachment_count(&cmd_buffer->vk,
                                        cmd_buffer->state.subpass->color_count);
         cmd_buffer->state.dirty |= TU_CMD_DIRTY_SUBPASS;

         cmd_buffer->patchpoints_ctx = ralloc_context(NULL);

         /* We can't set the gmem layout here, because the state.pass only has
          * to be compatible (same formats/sample counts) with the primary's
          * renderpass, rather than exactly equal.
          */

         tu_lrz_begin_secondary_cmdbuf(cmd_buffer);
      } else {
         /* When executing in the middle of another command buffer, the CCU
          * state is unknown.
          */
         cmd_buffer->state.ccu_state = TU_CMD_CCU_UNKNOWN;
      }
   }

   return VK_SUCCESS;
}

static struct tu_cs
tu_cmd_dynamic_state(struct tu_cmd_buffer *cmd, uint32_t id, uint32_t size)
{
   struct tu_cs cs;

   assert(id < ARRAY_SIZE(cmd->state.dynamic_state));
   cmd->state.dynamic_state[id] = tu_cs_draw_state(&cmd->sub_cs, &cs, size);

   /* note: this also avoids emitting draw states before renderpass clears,
    * which may use the 3D clear path (for MSAA cases)
    */
   if (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)
      return cs;

   tu_cs_emit_pkt7(&cmd->draw_cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit_draw_state(&cmd->draw_cs, TU_DRAW_STATE_DYNAMIC + id, cmd->state.dynamic_state[id]);

   return cs;
}

static void
tu_cmd_end_dynamic_state(struct tu_cmd_buffer *cmd, struct tu_cs *cs,
                         uint32_t id)
{
   assert(id < ARRAY_SIZE(cmd->state.dynamic_state));
   cmd->state.dynamic_state[id] = tu_cs_end_draw_state(&cmd->sub_cs, cs);

   /* note: this also avoids emitting draw states before renderpass clears,
    * which may use the 3D clear path (for MSAA cases)
    */
   if (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)
      return;

   tu_cs_emit_pkt7(&cmd->draw_cs, CP_SET_DRAW_STATE, 3);
   tu_cs_emit_draw_state(&cmd->draw_cs, TU_DRAW_STATE_DYNAMIC + id, cmd->state.dynamic_state[id]);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindVertexBuffers2(VkCommandBuffer commandBuffer,
                         uint32_t firstBinding,
                         uint32_t bindingCount,
                         const VkBuffer *pBuffers,
                         const VkDeviceSize *pOffsets,
                         const VkDeviceSize *pSizes,
                         const VkDeviceSize *pStrides)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs cs;

   if (pStrides) {
      vk_cmd_set_vertex_binding_strides(&cmd->vk, firstBinding, bindingCount,
                                        pStrides);
   }

   if (pons_vb_fast_enabled()) {
      uint32_t new_max = MAX2(cmd->state.max_vbs_bound, firstBinding + bindingCount);
      bool changed = (new_max != cmd->state.max_vbs_bound) || (cmd->state.vertex_buffers.size == 0 && new_max > 0);
      cmd->state.max_vbs_bound = new_max;
      for (uint32_t i = 0; i < bindingCount; i++) {
         uint64_t new_base = 0;
         uint32_t new_size = 0;
         if (pBuffers[i] != VK_NULL_HANDLE) {
            struct tu_buffer *buf = tu_buffer_from_handle(pBuffers[i]);
            new_base = vk_buffer_address(&buf->vk, pOffsets[i]);
            new_size = vk_buffer_range(&buf->vk, pOffsets[i], pSizes ? pSizes[i] : VK_WHOLE_SIZE);
         }
         if (cmd->state.vb[firstBinding + i].base != new_base ||
             cmd->state.vb[firstBinding + i].size != new_size) {
            cmd->state.vb[firstBinding + i].base = new_base;
            cmd->state.vb[firstBinding + i].size = new_size;
            changed = true;
         }
      }
      if (pons_fast_stats_enabled()) {
         uint64_t t = __sync_add_and_fetch(&g_pons_vb_tot, 1);
         if (!changed) __sync_fetch_and_add(&g_pons_vb_skip, 1);
         if ((t & 65535u) == 0u) {
            fprintf(stderr, "[TU_FAST_STATS] vb=%llu (skip=%llu %.1f%%) desc=%llu (skip=%llu %.1f%%)\n",
                    (unsigned long long)g_pons_vb_tot, (unsigned long long)g_pons_vb_skip,
                    100.0 * g_pons_vb_skip / (g_pons_vb_tot ? g_pons_vb_tot : 1),
                    (unsigned long long)g_pons_desc_tot, (unsigned long long)g_pons_desc_skip,
                    100.0 * g_pons_desc_skip / (g_pons_desc_tot ? g_pons_desc_tot : 1));
            fflush(stderr);
         }
      }
      if (changed)
         cmd->state.dirty |= TU_CMD_DIRTY_VERTEX_BUFFERS;
      return;
   }

   cmd->state.max_vbs_bound = MAX2(
      cmd->state.max_vbs_bound, firstBinding + bindingCount);

   cmd->state.vertex_buffers.size = 4 * cmd->state.max_vbs_bound;
   cmd->state.vertex_buffers.iova =
      tu_cs_draw_state(&cmd->sub_cs, &cs, cmd->state.vertex_buffers.size).iova;

   for (uint32_t i = 0; i < bindingCount; i++) {
      if (pBuffers[i] == VK_NULL_HANDLE) {
         cmd->state.vb[firstBinding + i].base = 0;
         cmd->state.vb[firstBinding + i].size = 0;
      } else {
         struct tu_buffer *buf = tu_buffer_from_handle(pBuffers[i]);
         cmd->state.vb[firstBinding + i].base = vk_buffer_address(&buf->vk, pOffsets[i]);
         cmd->state.vb[firstBinding + i].size =
            vk_buffer_range(&buf->vk, pOffsets[i], pSizes ? pSizes[i] : VK_WHOLE_SIZE);
      }
   }

   for (uint32_t i = 0; i < cmd->state.max_vbs_bound; i++) {
      tu_cs_emit_regs(&cs,
                      A6XX_VFD_VERTEX_BUFFER_BASE(i, .qword = cmd->state.vb[i].base),
                      A6XX_VFD_VERTEX_BUFFER_SIZE(i, cmd->state.vb[i].size));
   }

   cmd->state.dirty |= TU_CMD_DIRTY_VERTEX_BUFFERS;
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindIndexBuffer2KHR(VkCommandBuffer commandBuffer,
                          VkBuffer buffer,
                          VkDeviceSize offset,
                          VkDeviceSize size,
                          VkIndexType indexType)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, buffer);

   size = buf ? vk_buffer_range(&buf->vk, offset, size) : 0;

   uint32_t index_size, index_shift;

   switch (indexType) {
   case VK_INDEX_TYPE_UINT16:
      index_size = INDEX4_SIZE_16_BIT;
      index_shift = 1;
      break;
   case VK_INDEX_TYPE_UINT32:
      index_size = INDEX4_SIZE_32_BIT;
      index_shift = 2;
      break;
   case VK_INDEX_TYPE_UINT8_KHR:
      index_size = INDEX4_SIZE_8_BIT;
      index_shift = 0;
      break;
   default:
      UNREACHABLE("invalid VkIndexType");
   }

   /* From the Vulkan 1.4.348 spec, vkCmdSetPrimitiveRestartIndexEXT():
    *
    *    "Binding an index buffer invalidates the custom index value."
    *
    * Updating the dynamic state here resets the restart index to the type's
    * default and lets the draw path re-emit PC_RESTART_INDEX.
    */
   vk_cmd_set_index_buffer_type(&cmd->vk, indexType);

   if (buf) {
      cmd->state.index_va = vk_buffer_address(&buf->vk, offset);
      cmd->state.max_index_count = size >> index_shift;
      cmd->state.index_size = index_size;
   } else {
      cmd->state.index_va = 0;
      cmd->state.max_index_count = 0;
      cmd->state.index_size = 0;
   }
}
TU_GENX(tu_CmdBindIndexBuffer2KHR);

template <chip CHIP>
static void
tu6_emit_descriptor_sets(struct tu_cmd_buffer *cmd,
                         VkPipelineBindPoint bind_point,
                         struct tu_cs *cs_override = NULL)
{
   struct tu_descriptor_state *descriptors_state =
      tu_get_descriptors_state(cmd, bind_point);
   uint32_t sp_bindless_base_reg, hlsq_bindless_base_reg;
   struct tu_cs *cs, state_cs;

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      sp_bindless_base_reg = __SP_GFX_BINDLESS_BASE_DESCRIPTOR<CHIP>(0, {}).reg;
      hlsq_bindless_base_reg = REG_A6XX_HLSQ_BINDLESS_BASE(0);

      unsigned bindless_pkt_size = descriptors_state->max_sets_bound ?
         1 + 2 * descriptors_state->max_sets_bound :
         0;

      unsigned sp_upd_sz = (CHIP >= A8XX && pons_desc_fast_enabled() >= 2) ? 0u : 2u;
      if (CHIP == A6XX) {
         cmd->state.desc_sets =
            tu_cs_draw_state(&cmd->sub_cs, &state_cs,
                             sp_upd_sz + 2 * bindless_pkt_size +
                             (descriptors_state->max_dynamic_offset_size ? 6 : 0));
      } else {
         cmd->state.desc_sets =
            tu_cs_draw_state(&cmd->sub_cs, &state_cs,
                             sp_upd_sz + bindless_pkt_size +
                             (descriptors_state->max_dynamic_offset_size ? 3 : 0));
      }
      cs = &state_cs;
   } else {
      assert(bind_point == VK_PIPELINE_BIND_POINT_COMPUTE);

      sp_bindless_base_reg = __SP_CS_BINDLESS_BASE_DESCRIPTOR<CHIP>(0, {}).reg;
      hlsq_bindless_base_reg = REG_A6XX_HLSQ_CS_BINDLESS_BASE(0);

      cs = cs_override ? cs_override : &cmd->cs;
   }

   if (descriptors_state->max_sets_bound > 0) {
      tu_cs_emit_pkt4(cs, sp_bindless_base_reg, 2 * descriptors_state->max_sets_bound);
      tu_cs_emit_array(cs, reinterpret_cast<const uint32_t*>(descriptors_state->set_iova),
                       2 * descriptors_state->max_sets_bound);
      if (CHIP == A6XX) {
         tu_cs_emit_pkt4(cs, hlsq_bindless_base_reg, 2 * descriptors_state->max_sets_bound);
         tu_cs_emit_array(cs, reinterpret_cast<const uint32_t*>(descriptors_state->set_iova),
                          2 * descriptors_state->max_sets_bound);
      }
   }

   /* Dynamic descriptors get the reserved descriptor set. */
   if (descriptors_state->max_dynamic_offset_size) {
      int reserved_set_idx = cmd->device->physical_device->reserved_set_idx;
      assert(reserved_set_idx >= 0); /* reserved set must be bound */

      tu_cs_emit_pkt4(cs, sp_bindless_base_reg + reserved_set_idx * 2, 2);
      tu_cs_emit_qw(cs, descriptors_state->set_iova[reserved_set_idx]);
      if (CHIP == A6XX) {
         tu_cs_emit_pkt4(cs, hlsq_bindless_base_reg + reserved_set_idx * 2, 2);
         tu_cs_emit_qw(cs, descriptors_state->set_iova[reserved_set_idx]);
      }
   }

   if (!(CHIP >= A8XX && pons_desc_fast_enabled() >= 2)) {
      tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .cs_bindless = bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ? CHIP == A6XX ? 0x1f : 0xff : 0,
         .gfx_bindless = bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS ? CHIP == A6XX ? 0x1f : 0xff : 0,
      ));
   }

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      assert(cs->cur == cs->end); /* validate draw state size */
      /* note: this also avoids emitting draw states before renderpass clears,
       * which may use the 3D clear path (for MSAA cases)
       */
      if (!(cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
         tu_cs_emit_pkt7(&cmd->draw_cs, CP_SET_DRAW_STATE, 3);
         tu_cs_emit_draw_state(&cmd->draw_cs, TU_DRAW_STATE_DESC_SETS, cmd->state.desc_sets);
      }
   }
}

/* We lazily emit the draw state for desciptor sets at draw time, so that we can
 * batch together multiple tu_CmdBindDescriptorSets() calls.  ANGLE and zink
 * will often emit multiple bind calls in a draw.
 */
static void
tu_dirty_desc_sets(struct tu_cmd_buffer *cmd,
                   VkPipelineBindPoint pipelineBindPoint)
{
   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   } else {
      assert(pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS);
      cmd->state.dirty |= TU_CMD_DIRTY_DESC_SETS;
   }
}

template <chip CHIP>
static void
tu_bind_descriptor_sets(struct tu_cmd_buffer *cmd,
                        const VkBindDescriptorSetsInfoKHR *info,
                        VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(tu_pipeline_layout, layout, info->layout);
   unsigned dyn_idx = 0;

   struct tu_descriptor_state *descriptors_state =
      tu_get_descriptors_state(cmd, bind_point);

   bool desc_fast = (pons_desc_fast_enabled() >= 1);
   bool sets_changed = (info->firstSet + info->descriptorSetCount > descriptors_state->max_sets_bound);
   bool dyn_changed = false;
   bool need_shader_consts = false;
   descriptors_state->max_sets_bound =
      MAX2(descriptors_state->max_sets_bound,
           info->firstSet + info->descriptorSetCount);

   unsigned dynamic_offset_offset = 0;
   for (unsigned i = 0; i < info->firstSet; i++) {
      if (layout->set[i].layout)
         dynamic_offset_offset += layout->set[i].layout->dynamic_offset_size;
   }

   for (unsigned i = 0; i < info->descriptorSetCount; ++i) {
      unsigned idx = i + info->firstSet;
      VK_FROM_HANDLE(tu_descriptor_set, set, info->pDescriptorSets[i]);

      uint64_t new_iova = set ? (set->va | BINDLESS_DESCRIPTOR_64B) : 0;
      if (descriptors_state->sets[idx] != set || descriptors_state->set_iova[idx] != new_iova) {
         sets_changed = true;
         descriptors_state->sets[idx] = set;
         descriptors_state->set_iova[idx] = new_iova;
      }

      /* Compute consts are emitted on every dispatch. */
      if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && cmd->state.program &&
          cmd->state.program->uses_bindless_base_addrs) {
         if (!desc_fast) cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;
         else need_shader_consts = true;
      }

      if (!set)
         continue;

      if (set->layout->has_inline_uniforms) {
         if (!desc_fast) cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;
         else need_shader_consts = true;
      }

      if (!set->layout->dynamic_offset_size)
         continue;

      uint32_t *src = set->dynamic_descriptors;
      uint32_t *dst = descriptors_state->dynamic_descriptors +
         dynamic_offset_offset / 4;
      for (unsigned j = 0; j < set->layout->binding_count; j++) {
         struct tu_descriptor_set_binding_layout *binding =
            &set->layout->binding[j];
         if (vk_descriptor_type_is_dynamic(binding->type)) {
            for (unsigned k = 0; k < binding->array_size; k++, dyn_idx++) {
               assert(dyn_idx < info->dynamicOffsetCount);
               uint32_t offset = info->pDynamicOffsets[dyn_idx];
               uint32_t saved_prev[16];
               bool small_chk = desc_fast && !dyn_changed && binding->size <= sizeof(saved_prev);
               if (small_chk) memcpy(saved_prev, dst, binding->size);
               else dyn_changed = true;
               memcpy(dst, src, binding->size);

               if (binding->type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC) {
                  /* Note: we can assume here that the addition won't roll
                   * over and change the SIZE field.
                   */
                  uint64_t va = src[0] | (static_cast<uint64_t>(src[1]) << 32);
                  va += offset;
                  dst[0] = va;
                  dst[1] = va >> 32;
               } else {
                  uint32_t *dst_desc = dst;
                  for (unsigned i = 0;
                       i < binding->size / (4 * FDL6_TEX_CONST_DWORDS);
                       i++, dst_desc += FDL6_TEX_CONST_DWORDS) {
                     uint64_t va = tu_desc_get_buffer_addr<CHIP>(dst_desc);
                     if (CHIP >= A8XX) {
                        /* gen8 buffer descriptors take a byte address, and
                         * the STARTOFFSETTEXELS field no longer exists.
                         * So no further munging required:
                         */
                        va += offset;
                     } else {
                        uint32_t desc_offset = pkt_field_get(
                           A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS, dst_desc[2]);

                        /* Use descriptor's format to determine the shift amount
                        * that's to be used on the offset value.
                        */
                        enum a6xx_format format = tu_desc_get_format<CHIP>(dst_desc);
                        unsigned offset_shift;
                        switch (format) {
                        case FMT6_16_UINT:
                           offset_shift = 1;
                           break;
                        case FMT6_32_UINT:
                           offset_shift = 2;
                           break;
                        case FMT6_8_UINT:
                        default:
                           offset_shift = 0;
                           break;
                        }

                        va += desc_offset << offset_shift;
                        va += offset;

                        if (cmd->device->physical_device->compiler_options.enable_ssbo_emulation) {
                           dst_desc[FDL6_EMULATED_SSBO_ADDR_DWORD] = va;
                           dst_desc[FDL6_EMULATED_SSBO_ADDR_DWORD + 1] = va >> 32;
                        }

                        unsigned new_offset = (va & 0x3f) >> offset_shift;
                        va &= ~0x3full;
                        dst_desc[2] =
                           pkt_field_set(A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS,
                                       dst_desc[2], new_offset);
                     }
                     tu_desc_set_buffer_addr<CHIP>(dst_desc, va);
                  }
               }

               if (small_chk && memcmp(saved_prev, dst, binding->size) != 0)
                  dyn_changed = true;
               dst += binding->size / 4;
               src += binding->size / 4;
            }
         }
      }

      if (layout->set[idx].layout)
         dynamic_offset_offset += layout->set[idx].layout->dynamic_offset_size;
   }
   assert(dyn_idx == info->dynamicOffsetCount);

   if (dynamic_offset_offset) {
      if (dynamic_offset_offset > descriptors_state->max_dynamic_offset_size) {
         descriptors_state->max_dynamic_offset_size = dynamic_offset_offset;
         dyn_changed = true;
      }
      int reserved_set_idx = cmd->device->physical_device->reserved_set_idx;
      if (descriptors_state->set_iova[reserved_set_idx] == 0)
         dyn_changed = true;

      if (!desc_fast || dyn_changed) {
         /* allocate and fill out dynamic descriptor set */
         struct tu_cs_memory dynamic_desc_set;
         VkResult result =
            tu_cs_alloc(&cmd->sub_cs,
                        descriptors_state->max_dynamic_offset_size /
                        (4 * FDL6_TEX_CONST_DWORDS),
                        FDL6_TEX_CONST_DWORDS, &dynamic_desc_set);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }

         memcpy(dynamic_desc_set.map, descriptors_state->dynamic_descriptors,
                descriptors_state->max_dynamic_offset_size);
         assert(reserved_set_idx >= 0); /* reserved set must be bound */
         descriptors_state->set_iova[reserved_set_idx] = dynamic_desc_set.iova | BINDLESS_DESCRIPTOR_64B;
      }
   }

   bool any_desc_change = sets_changed || dyn_changed;
   if (pons_fast_stats_enabled()) {
      __sync_add_and_fetch(&g_pons_desc_tot, 1);
      if (desc_fast && !any_desc_change) __sync_fetch_and_add(&g_pons_desc_skip, 1);
   }
   if (desc_fast && !any_desc_change)
      return;

   if (desc_fast && need_shader_consts)
      cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;

   tu_dirty_desc_sets(cmd, bind_point);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      tu_bind_descriptor_sets<CHIP>(cmd, pBindDescriptorSetsInfo,
                                    VK_PIPELINE_BIND_POINT_COMPUTE);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      tu_bind_descriptor_sets<CHIP>(cmd, pBindDescriptorSetsInfo,
                                    VK_PIPELINE_BIND_POINT_GRAPHICS);
   }
}
TU_GENX(tu_CmdBindDescriptorSets2KHR);

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindDescriptorBuffersEXT(
   VkCommandBuffer commandBuffer,
   uint32_t bufferCount,
   const VkDescriptorBufferBindingInfoEXT *pBindingInfos)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   for (unsigned i = 0; i < bufferCount; i++)
      cmd->state.descriptor_buffer_iova[i] = pBindingInfos[i].address;
}

static void
tu_set_descriptor_buffer_offsets(
   struct tu_cmd_buffer *cmd,
   const VkSetDescriptorBufferOffsetsInfoEXT *info,
   VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(tu_pipeline_layout, layout, info->layout);

   struct tu_descriptor_state *descriptors_state =
      tu_get_descriptors_state(cmd, bind_point);

   descriptors_state->max_sets_bound = MAX2(descriptors_state->max_sets_bound,
                                            info->firstSet + info->setCount);

   for (unsigned i = 0; i < info->setCount; ++i) {
      unsigned idx = i + info->firstSet;
      struct tu_descriptor_set_layout *set_layout = layout->set[idx].layout;

      descriptors_state->set_iova[idx] =
         (cmd->state.descriptor_buffer_iova[info->pBufferIndices[i]] +
          info->pOffsets[i]) |
         BINDLESS_DESCRIPTOR_64B;
      /* PONS v129c: the reader scans cannot read it */
      cmd->pons_c2.dbuf_mask[bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS ? 0 : 1] |=
         1u << idx;

      /* Compute consts are emitted on every dispatch. */
      if ((bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && cmd->state.program &&
           cmd->state.program->uses_bindless_base_addrs) ||
          set_layout->has_inline_uniforms)
         cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;
   }

   tu_dirty_desc_sets(cmd, bind_point);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdSetDescriptorBufferOffsets2EXT(
   VkCommandBuffer commandBuffer,
   const VkSetDescriptorBufferOffsetsInfoEXT *pSetDescriptorBufferOffsetsInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pSetDescriptorBufferOffsetsInfo->stageFlags &
       VK_SHADER_STAGE_COMPUTE_BIT) {
      tu_set_descriptor_buffer_offsets(cmd, pSetDescriptorBufferOffsetsInfo,
                                       VK_PIPELINE_BIND_POINT_COMPUTE);
   }

   if (pSetDescriptorBufferOffsetsInfo->stageFlags &
       VK_SHADER_STAGE_ALL_GRAPHICS) {
      tu_set_descriptor_buffer_offsets(cmd, pSetDescriptorBufferOffsetsInfo,
                                       VK_PIPELINE_BIND_POINT_GRAPHICS);
   }
}

static void
tu_bind_descriptor_buffer_embedded_samplers(
   struct tu_cmd_buffer *cmd,
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT *info,
   VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(tu_pipeline_layout, layout, info->layout);

   struct tu_descriptor_set_layout *set_layout =
      layout->set[info->set].layout;

   struct tu_descriptor_state *descriptors_state =
      tu_get_descriptors_state(cmd, bind_point);

   descriptors_state->max_sets_bound =
      MAX2(descriptors_state->max_sets_bound, info->set + 1);

   descriptors_state->set_iova[info->set] =
      set_layout->embedded_samplers->iova | BINDLESS_DESCRIPTOR_64B;

   tu_dirty_desc_sets(cmd, bind_point);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindDescriptorBufferEmbeddedSamplers2EXT(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorBufferEmbeddedSamplersInfoEXT
      *pBindDescriptorBufferEmbeddedSamplersInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorBufferEmbeddedSamplersInfo->stageFlags &
       VK_SHADER_STAGE_COMPUTE_BIT) {
      tu_bind_descriptor_buffer_embedded_samplers(
         cmd, pBindDescriptorBufferEmbeddedSamplersInfo,
         VK_PIPELINE_BIND_POINT_COMPUTE);
   }

   if (pBindDescriptorBufferEmbeddedSamplersInfo->stageFlags &
       VK_SHADER_STAGE_ALL_GRAPHICS) {
      tu_bind_descriptor_buffer_embedded_samplers(
         cmd, pBindDescriptorBufferEmbeddedSamplersInfo,
         VK_PIPELINE_BIND_POINT_GRAPHICS);
   }
}

static VkResult
tu_push_descriptor_set_update_layout(struct tu_device *device,
                                     struct tu_descriptor_set *set,
                                     struct tu_descriptor_set_layout *layout)
{
   if (set->layout == layout)
      return VK_SUCCESS;

   if (set->layout)
      vk_descriptor_set_layout_unref(&device->vk, &set->layout->vk);
   vk_descriptor_set_layout_ref(&layout->vk);
   set->layout = layout;

   if (set->host_size < layout->size) {
      void *new_buf =
         vk_realloc(&device->vk.alloc, set->mapped_ptr, layout->size, 8,
                    VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!new_buf)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      set->mapped_ptr = static_cast<uint32_t *>(new_buf);
      set->host_size = layout->size;
   }
   return VK_SUCCESS;
}

template <chip CHIP>
static void
tu_push_descriptor_set(struct tu_cmd_buffer *cmd,
                       const VkPushDescriptorSetInfoKHR *info,
                       VkPipelineBindPoint bind_point)
{
   VK_FROM_HANDLE(tu_pipeline_layout, pipe_layout, info->layout);
   struct tu_descriptor_set_layout *layout =
      pipe_layout->set[info->set].layout;
   struct tu_descriptor_set *set =
      &tu_get_descriptors_state(cmd, bind_point)->push_set;

   struct tu_cs_memory set_mem;
   VkResult result = tu_cs_alloc(&cmd->sub_cs,
                                 DIV_ROUND_UP(layout->size, FDL6_TEX_CONST_DWORDS * 4),
                                 FDL6_TEX_CONST_DWORDS, &set_mem);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   result = tu_push_descriptor_set_update_layout(cmd->device, set, layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_update_descriptor_sets<CHIP>(cmd->device, tu_descriptor_set_to_handle(set),
                                   info->descriptorWriteCount,
                                   info->pDescriptorWrites, 0, NULL);

   memcpy(set_mem.map, set->mapped_ptr, layout->size);
   set->va = set_mem.iova;

   const VkDescriptorSet desc_set[] = { tu_descriptor_set_to_handle(set) };
   vk_common_CmdBindDescriptorSets(tu_cmd_buffer_to_handle(cmd), bind_point,
                                   info->layout, info->set, 1, desc_set, 0,
                                   NULL);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      tu_push_descriptor_set<CHIP>(cmd, pPushDescriptorSetInfo,
                                   VK_PIPELINE_BIND_POINT_COMPUTE);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_ALL_GRAPHICS) {
      tu_push_descriptor_set<CHIP>(cmd, pPushDescriptorSetInfo,
                                   VK_PIPELINE_BIND_POINT_GRAPHICS);
   }
}
TU_GENX(tu_CmdPushDescriptorSet2KHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetWithTemplateInfoKHR
      *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_pipeline_layout, pipe_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);
   VK_FROM_HANDLE(
      tu_descriptor_update_template, templ,
      pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   struct tu_descriptor_set_layout *layout =
      pipe_layout->set[pPushDescriptorSetWithTemplateInfo->set].layout;
   struct tu_descriptor_set *set =
      &tu_get_descriptors_state(cmd, templ->bind_point)->push_set;

   struct tu_cs_memory set_mem;
   VkResult result = tu_cs_alloc(&cmd->sub_cs,
                                 DIV_ROUND_UP(layout->size, FDL6_TEX_CONST_DWORDS * 4),
                                 FDL6_TEX_CONST_DWORDS, &set_mem);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   result = tu_push_descriptor_set_update_layout(cmd->device, set, layout);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_update_descriptor_set_with_template<CHIP>(
      cmd->device, set,
      pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate,
      pPushDescriptorSetWithTemplateInfo->pData);

   memcpy(set_mem.map, set->mapped_ptr, layout->size);
   set->va = set_mem.iova;

   const VkDescriptorSet desc_set[] = { tu_descriptor_set_to_handle(set) };
   vk_common_CmdBindDescriptorSets(
      tu_cmd_buffer_to_handle(cmd), templ->bind_point,
      pPushDescriptorSetWithTemplateInfo->layout,
      pPushDescriptorSetWithTemplateInfo->set, 1, desc_set, 0, NULL);
}
TU_GENX(tu_CmdPushDescriptorSetWithTemplate2KHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer commandBuffer,
                                      uint32_t firstBinding,
                                      uint32_t bindingCount,
                                      const VkBuffer *pBuffers,
                                      const VkDeviceSize *pOffsets,
                                      const VkDeviceSize *pSizes)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   /* using COND_REG_EXEC for xfb commands matches the blob behavior
    * presumably there isn't any benefit using a draw state when the
    * condition is (SYSMEM | BINNING)
    */
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   for (uint32_t i = 0; i < bindingCount; i++) {
      VK_FROM_HANDLE(tu_buffer, buf, pBuffers[i]);
      uint64_t iova = vk_buffer_address(&buf->vk, pOffsets[i]);
      uint32_t size = vk_buffer_range(&buf->vk, pOffsets[i],
                                      pSizes ? pSizes[i] : VK_WHOLE_SIZE);
      uint32_t idx = i + firstBinding;

      /* BUFFER_BASE is 32-byte aligned, add remaining offset to BUFFER_OFFSET */
      uint32_t offset = iova & 0x1f;
      iova &= ~static_cast<uint64_t>(0x1f);

      tu_cs_emit_regs(cs, VPC_SO_BUFFER_BASE(CHIP, idx, .qword = iova),
                      VPC_SO_BUFFER_SIZE(CHIP, idx, size + offset));

      cmd->state.streamout_offset[idx] = offset;
   }

   tu_cond_exec_end(cs);
}
TU_GENX(tu_CmdBindTransformFeedbackBuffersEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                                uint32_t firstCounterBuffer,
                                uint32_t counterBufferCount,
                                const VkBuffer *pCounterBuffers,
                                const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   tu_cs_emit_regs(cs, VPC_SO_OVERRIDE(CHIP, false));

   /* TODO: only update offset for active buffers */
   for (uint32_t i = 0; i < IR3_MAX_SO_BUFFERS; i++)
      tu_cs_emit_regs(cs, VPC_SO_BUFFER_OFFSET(CHIP, i, cmd->state.streamout_offset[i]));

   for (uint32_t i = 0; i < (pCounterBuffers ? counterBufferCount : 0); i++) {
      uint32_t idx = firstCounterBuffer + i;
      uint32_t offset = cmd->state.streamout_offset[idx];
      uint64_t counter_buffer_offset = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0u;

      if (!pCounterBuffers[i])
         continue;

      VK_FROM_HANDLE(tu_buffer, buf, pCounterBuffers[i]);

      cs->mem_to_reg(VPC_SO_BUFFER_OFFSET(CHIP, idx),
                     vk_buffer_address(&buf->vk, counter_buffer_offset),
                     { .cnt = 1, .wait_cache_flush = true });

      if (offset) {
         /* Without a WFI, CP_REG_RMW may read a stale value. */
         tu_cs_emit_wfi(cs);

         cs->rmw(VPC_SO_BUFFER_OFFSET(CHIP, idx), {
            .src1_add = true,
            .src0 = 0xffffffff,
            .src1 = offset,
         });
      }
   }

   tu_cond_exec_end(cs);
}
TU_GENX(tu_CmdBeginTransformFeedbackEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdEndTransformFeedbackEXT(VkCommandBuffer commandBuffer,
                              uint32_t firstCounterBuffer,
                              uint32_t counterBufferCount,
                              const VkBuffer *pCounterBuffers,
                              const VkDeviceSize *pCounterBufferOffsets)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_SYSMEM |
                          CP_COND_REG_EXEC_0_BINNING);

   tu_cs_emit_regs(cs, VPC_SO_OVERRIDE(CHIP, true));

   /* TODO: only flush buffers that need to be flushed */
   for (uint32_t i = 0; i < IR3_MAX_SO_BUFFERS; i++) {
      /* note: FLUSH_BASE is always the same, so it could go in init_hw()? */
      tu_cs_emit_regs(cs, VPC_SO_FLUSH_BASE(CHIP, i, .qword = global_iova_arr(cmd, flush_base, i)));
      tu_emit_event_write<CHIP>(cmd, cs, static_cast<enum fd_gpu_event>(FD_FLUSH_SO_0 + i));
   }

   for (uint32_t i = 0; i < (pCounterBuffers ? counterBufferCount : 0); i++) {
      uint32_t idx = firstCounterBuffer + i;
      uint32_t offset = cmd->state.streamout_offset[idx];
      uint64_t counter_buffer_offset = pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0u;

      if (!pCounterBuffers[i])
         continue;

      VK_FROM_HANDLE(tu_buffer, buf, pCounterBuffers[i]);

      /* VPC_SO_FLUSH_BASE has dwords counter, but counter should be in bytes */
      cs->mem_to_reg(tu_scratch_reg<CHIP>(0), global_iova_arr(cmd, flush_base, idx),
                     { .one_reg_wr = true, .shift_by_2 = CHIP == A6XX, .wait_cache_flush = true });

      if (offset) {
         cs->rmw(tu_scratch_reg<CHIP>(0), {
            .src1_add = true,
            .src0 = 0xffffffff,
            .src1 = -offset,
         });
      }

      cs->reg_to_mem(vk_buffer_address(&buf->vk, counter_buffer_offset),
                     tu_scratch_reg<CHIP>(0));
   }

   tu_cond_exec_end(cs);

   cmd->state.rp.xfb_used = true;
}
TU_GENX(tu_CmdEndTransformFeedbackEXT);

VKAPI_ATTR void VKAPI_CALL
tu_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   memcpy(reinterpret_cast<char *>(cmd->push_constants) + pPushConstantsInfo->offset,
          pPushConstantsInfo->pValues, pPushConstantsInfo->size);
   cmd->state.dirty |= TU_CMD_DIRTY_SHADER_CONSTS;
}

/* Clean everything which has been made available but we haven't actually
 * cleaned yet.
 */
static void
tu_clean_all_pending(struct tu_cache_state *cache)
{
   cache->flush_bits |= cache->pending_flush_bits & TU_CMD_FLAG_ALL_CLEAN;
   cache->pending_flush_bits &= ~TU_CMD_FLAG_ALL_CLEAN;
}

/* ==== PONS v122 C1: CAS (0547_cs) -> tonemap (0548_fs) fusion, command side ===
 * Everything is behind pons_c1_mode() (TU_FUSE_CAS=1|2|9, default 0).
 *  - Primary, CAS dispatch (tu_shader::pons_c1_kind == 1, local 64x1x1, grid =
 *    (W/16, H/16, 1), t0 = 11_11_10_FLOAT WxH, u0 = 16_16_16_16_FLOAT WxH):
 *    recorded in place, wrapped in CP_COND_REG_EXEC on predicate bit
 *    PONS_C1_PRED_CS.  The bit is set right before by a CP_REG_TEST(PRED_UPDATE)
 *    whose value dword stays host-patchable until submit (default: run).
 *    So "deferral" needs no replay/snapshot: the dispatch is materialised by
 *    simply leaving the value alone.
 *  - Secondary, tonemap draw (FS carries C1 data, armed u0 bound as exactly one
 *    sampled image of the FS -- PONS v126: found by base iova in any bound set,
 *    merged or GPL independent-sets layout -- first draw, full-screen viewport,
 *    1 RGBA8 RT): fused FS variant per (set, desc) of u0; emitted twice, original
 *    under PONS_C1_PRED_ORIG, fused (FS variant + CAS descriptor set at
 *    bindless set S) under PONS_C1_PRED_FUSED.
 *  - Primary vkCmdExecuteCommands: sets ORIG/FUSED right before the secondary.
 *    FUSED only if: nothing but barriers was recorded between the dispatch and
 *    vkCmdBeginRendering, the RP is 1 x RGBA8 WxH, the secondary claimed this
 *    very dispatch, it holds exactly one app draw and is the pass's only
 *    secondary.  Then (modes 1/2) the dispatch value is patched to 0 (skip).
 *    Otherwise ORIG: exact original command stream behaviour.
 */
#include <cmath>
#include <mutex>

#define PONS_C1_PRED_CS    26u
#define PONS_C1_PRED_ORIG  27u
#define PONS_C1_PRED_FUSED 28u

static struct {
   std::mutex mtx;
   bool valid, claimed;
   uint64_t seq, next_seq;
   uint64_t u0_va, t0_va, set_iova;
   uint32_t W, H;
   uint64_t fused, materialised;
} s_c1a;

static bool pons_c1_g2_want(uint32_t *sample, uint32_t key);
static void pons_c1_g2_poll(struct tu_device *dev);
void pons_c1_g2_after_rp(struct tu_cmd_buffer *cmd);

static void
pons_c1_decision(struct tu_cmd_buffer *cmd, bool fused, const char *why)
{
   uint64_t f, m;
   {
      std::lock_guard<std::mutex> g(s_c1a.mtx);
      if (fused)
         s_c1a.fused++;
      else
         s_c1a.materialised++;
      f = s_c1a.fused;
      m = s_c1a.materialised;
      if (s_c1a.seq == cmd->pons_c1.seq)
         s_c1a.valid = false;
   }
   if (pons_c1_log_on())
      fprintf(stderr, "[TU_FUSE_CAS] cas#%llu %s%s%s (fused=%llu materialised=%llu)\n",
              (unsigned long long) cmd->pons_c1.seq,
              fused ? "FUSED v" : "MATERIALISED",
              fused ? (cmd->pons_c1.why ? cmd->pons_c1.why : "") : ": ",
              fused ? "" : (why ? why : "?"),
              (unsigned long long) f, (unsigned long long) m);
}

/* Primary, render pass instance begins. */
static void
pons_c1_on_begin_rendering(struct tu_cmd_buffer *cmd, const VkRenderingInfo *ri)
{
   if (!cmd->pons_c1.armed || cmd->pons_c1.decided || cmd->pons_c1.force)
      return;
   if (cmd->pons_c1.rp_seen) {
      cmd->pons_c1.decided = true;
      pons_c1_decision(cmd, false, cmd->pons_c1.why ? cmd->pons_c1.why :
                       "tonemap not executed in the first render pass after the CAS");
      return;
   }
   cmd->pons_c1.rp_seen = true;
   cmd->pons_c1.rp_ok = false;
   const uint32_t W = cmd->pons_c1.W, H = cmd->pons_c1.H;
   const char *why = NULL;
   /* PONS v122c: allowed between CAS and tonemap RP: barriers and the end of
    * the engine profiler pipeline-statistics query that wraps the dispatch
    * (only its CS-invocation count changes when the CAS is fused). */
   bool pons_btw_ok = cmd->pons_c1.nbtw <= 8;
   for (uint32_t i = 0; pons_btw_ok && i < cmd->pons_c1.nbtw; i++) {
      const char *t = cmd->pons_c1.btw[i];
      if (!(t[0] == 'B' || t[0] == 'L' || !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
            !strcmp(t, "TS")))
         pons_btw_ok = false;
   }
   if (!pons_btw_ok)
      why = "commands other than barriers between CAS and render pass";
   if (why && pons_c1_log_on()) {
      fprintf(stderr, "[TU_FUSE_CAS] between: n=%u dw=%ld entries=%u->%u ops:",
              cmd->pons_c1.nbtw,
              (long)(cmd->cs.entry_count == cmd->pons_c1.cs_mark_entries ? (cmd->cs.cur - cmd->pons_c1.cs_mark) : -1),
              cmd->pons_c1.cs_mark_entries, cmd->cs.entry_count);
      for (uint32_t i = 0; i < cmd->pons_c1.nbtw && i < 8; i++)
         fprintf(stderr, " %s", cmd->pons_c1.btw[i]);
      fprintf(stderr, "\n");
   }
   else if (!(ri->flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) ||
            (ri->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
      why = "render pass flags";
   else if (ri->colorAttachmentCount != 1 || ri->layerCount != 1 || ri->viewMask)
      why = "render pass attachment count / layers";
   else if ((ri->pDepthAttachment && ri->pDepthAttachment->imageView) ||
            (ri->pStencilAttachment && ri->pStencilAttachment->imageView))
      why = "render pass has depth/stencil";
   else if (ri->renderArea.offset.x || ri->renderArea.offset.y ||
            ri->renderArea.extent.width != W || ri->renderArea.extent.height != H)
      why = "render area != CAS extent";
   else {
      const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[0];
      VK_FROM_HANDLE(tu_image_view, iv, a->imageView);
      if (!iv || iv->vk.format != VK_FORMAT_R8G8B8A8_UNORM ||
          iv->vk.extent.width != W || iv->vk.extent.height != H ||
          iv->image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
          a->resolveMode != VK_RESOLVE_MODE_NONE)
         why = "colour attachment is not RGBA8_UNORM WxH 1x";
   }
   cmd->pons_c1.why = why;
   cmd->pons_c1.rp_ok = why == NULL;
}

/* Primary, just before a RENDER_PASS_CONTINUE secondary with C1 regions is
 * added to draw_cs. */
static void
pons_c1_on_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec,
                uint32_t count)
{
   bool fused = false;
   if (cmd->pons_c1.force) {
      fused = cmd->pons_c1.force == 2;
   } else if (cmd->pons_c1.armed && !cmd->pons_c1.decided) {
      const char *why = NULL;
      cmd->pons_c1.decided = true;
      if (!cmd->pons_c1.rp_ok)
         why = cmd->pons_c1.why ? cmd->pons_c1.why : "render pass check failed";
      else if (sec->pons_c1.claim_seq != cmd->pons_c1.seq)
         why = "tonemap secondary was recorded against another CAS dispatch";
      else if (count != 1)
         why = "more than one secondary in the tonemap pass";
      else if (sec->state.rp.drawcall_count != 2)
         why = "tonemap secondary holds other draws";
      else if (pons_c1_mode() == 9) {
         why = "G2 mode: original path";
         uint32_t sample;
         /* PONS v126: G2 key = layout kind + where the FS reads u0 */
         const uint32_t key = (uint32_t) sec->pons_c1.lay_indep << 24 |
                              (uint32_t) sec->pons_c1.tex_set << 16 |
                              sec->pons_c1.tex_desc;
         if (pons_c1_g2_want(&sample, key)) {
            cmd->pons_c1.g2_sec = sec;
            cmd->pons_c1.g2_sample = sample;
            why = "G2 mode: original path + orig/fused scratch renders";
         }
      } else {
         fused = true;
      }
      if (fused) {
         *cmd->pons_c1.run_val = 0;   /* skip the CAS dispatch */
         cmd->pons_c1.why = sec->pons_c1.variant == 1 ? "1 (safe, RGBA16F stored)"
                                                       : "2 (aggressive)";
      }
      pons_c1_decision(cmd, fused, why);
   }
   tu7_set_pred_mask(&cmd->draw_cs,
                     (1u << PONS_C1_PRED_ORIG) | (1u << PONS_C1_PRED_FUSED),
                     fused ? (1u << PONS_C1_PRED_FUSED) : (1u << PONS_C1_PRED_ORIG));
}

static void
pons_c1_on_end_cmdbuf(struct tu_cmd_buffer *cmd)
{
   if (cmd->pons_c1.armed && !cmd->pons_c1.decided) {
      cmd->pons_c1.decided = true;
      pons_c1_decision(cmd, false, cmd->pons_c1.why ? cmd->pons_c1.why :
                       "no tonemap pass before vkEndCommandBuffer");
   }
   cmd->pons_c1.armed = false;
}
/* ==== end PONS v122 C1 (common) =========================================== */

/* ==== PONS v127 C2: bloom upsample -> bloom composite fusion, command side ==
 * Everything is behind pons_c2_mode() (TU_FUSE_BLOOM=1|2|9, default 0).
 *  - Secondary, producer draw (FS carries C2 producer data -- 6b5fcec3 --,
 *    first draw of a render-pass secondary, 1 x B10G11R11 RT, full-screen
 *    viewport WxH, 1x): recorded under predicate bit PONS_C2_PRED_PROD; the
 *    iova of the set its FS reads is kept.
 *  - Primary vkCmdExecuteCommands of it: CP_REG_TEST(PRED_UPDATE) sets PROD
 *    right before the secondary; the value dword stays host-patchable until
 *    submit (default: run).  The producer is armed when the pass is 1 x
 *    B10G11R11 WxH (its RT base iova is remembered), the secondary is the
 *    only one and holds just that draw.
 *  - Secondary, consumer draw (FS carries C2 consumer data -- fadeed33 --,
 *    first draw, 1 x B10G11R11 RT, full-screen WxH): the armed producer RT
 *    must be exactly one sampled image of the bound sets (by iova, as C1);
 *    emitted as ORIG (PONS_C2_PRED_ORIG), FUSED (PONS_C2_PRED_FUSED: fused FS
 *    + producer set at bindless set S) [+ PROBE (PONS_C2_PRED_PROBE), G2].
 *  - Primary: only barriers / query and event bookkeeping between the end of
 *    the producer pass and the consumer pass; the consumer pass is the next
 *    one, 1 x B10G11R11 WxH; its vkCmdExecuteCommands selects FUSED when the
 *    secondary claimed this producer, holds only those regions and is the
 *    pass's only secondary (mode 2 then patches the producer value to 0:
 *    the producer draw is skipped, its RT is read by nothing else -- G1),
 *    otherwise ORIG: the exact original command stream. */
#define PONS_C2_PRED_PROD  22u
#define PONS_C2_PRED_ORIG  23u
#define PONS_C2_PRED_FUSED 24u
#define PONS_C2_PRED_PROBE 25u

static struct {
   std::mutex mtx;
   bool valid, claimed;
   uint64_t seq, next_seq;
   uint64_t rt_va, prod_id;
   uint64_t set_iova[MAX_SETS];   /* PONS v127c: per producer set (prod_mask) */
   uint32_t prod_mask;
   bool prod_indep;
   uint64_t prod_vs_fp;
   uint32_t W, H;
   uint64_t fused, materialised, superseded;
   /* PONS v129 C2h: the producer RT image range draws are scanned against
    * (watch_seq 0: none): the armed producer's from its arm, kept while its
    * mode-2 skip is active */
   uint64_t watch_seq, watch_lo, watch_hi;
   uint64_t restored;
   /* PONS v130 C2b: second watched range: the armed / skipped MB#2 RT (0: none) */
   uint64_t watch_lo2, watch_hi2;
} s_c2a;

/* ==== PONS v130 C2b: MB#2 -> bloom composite fusion, command side =========
 * Behind pons_c2b_mode() (TU_FUSE_MB=1|2|9, default 0), which needs C2
 * (TU_FUSE_BLOOM=1|2|9): the consumer region is C2's fused fadeed33 with the
 * MB#2 FS (fs.98748a8e) spliced in too (pons_c2b_splice).
 *  - Secondary, MB draw (FS kind 3, first draw of a render-pass secondary,
 *    1 x B10G11R11 full-screen WxH, plain rgb write, no alpha to coverage):
 *    recorded under PONS_C2B_PRED_PROD; the iova of every set its FS reads
 *    and the base address of every image descriptor in them (its inputs)
 *    are kept.
 *  - Primary, its vkCmdExecuteCommands: CP_REG_TEST sets PROD (host-patchable
 *    value dword); armed (s_c2b) when the pass is 1 x B10G11R11 WxH, the only
 *    secondary, holding just that draw.  A later MB pass supersedes it (MB#1
 *    -> MB#2).
 *  - Window, from the end of the MB pass to the consumer's execute (G1: the
 *    bloom upsample passes 6b5f @1696 and @3392): barriers, queries, events,
 *    render passes only (pons_c2b_on_op); every secondary executed in it
 *    holds only bloom upsample draws (FS kind 1: textures + UBOs in, its RT
 *    out); no attachment of those passes or of the consumer pass overlaps
 *    the MB RT or holds an MB input (pons_c2b_check_rp); at most
 *    PONS_C2B_MAX_RP passes.  So the MB inputs the fused FS reads at the
 *    consumer are the ones MB#2 read.
 *  - Secondary, consumer draw (C2's, after C2's claim): the MB RT is exactly
 *    one sampled image of the bound sets; the MB sets get free bindless slots
 *    below C2's; + FUSED_MB (bloom + MB fused) [+ PROBE_MB, G2] regions.
 *  - Primary, consumer execute: FUSED_MB when C2 selects FUSED and the window
 *    held, else C2's choice (MB#2's RT was written: exact either way).  Mode
 *    2 also skips the MB draw when C2 skipped the bloom producer in the same
 *    decision: the MB RT is C2h's second watched range, and any later read of
 *    either RT restores both draws (pons_c2h_restore). */
#define PONS_C2B_PRED_PROD  13u
#define PONS_C2B_PRED_FUSED 14u
#define PONS_C2B_PRED_PROBE 15u
#define PONS_C2B_MAX_RP     4u

static struct {
   std::mutex mtx;
   bool valid, claimed;
   uint64_t seq, next_seq;
   uint64_t rt_va, prod_id, prod_vs_fp;
   uint64_t set_iova[MAX_SETS];
   uint32_t prod_mask, W, H;
   bool prod_indep;
   uint64_t fused, materialised, superseded, skipped;
} s_c2b;

/* G2 replays: C2's (TU_FUSE_BLOOM=9) or, for a consumer with MB regions,
 * C2b's (TU_FUSE_MB=9) */
static inline bool
pons_c2_g2_mode(void)
{
   return pons_c2_mode() == 9 || pons_c2b_mode() == 9;
}
/* ==== end PONS v130 C2b (state) =========================================== */

static bool pons_c2_g2_want(uint32_t *sample, uint32_t key);
static void pons_c2_g2_poll(struct tu_device *dev);
void pons_c2_g2_after_rp(struct tu_cmd_buffer *cmd);

/* ==== PONS v129 C2h: mode-2 skip slot (primary) ============================
 * At a mode-2 FUSED decision the producer's CP_REG_TEST value dword is set to
 * 0 and the slot keeps that dword, its original value and the producer RT's
 * image range.  A read of that range later in the same primary (detected by
 * the hooks in "PONS v129 C2h: readers" below, by pons_c2h_check_rp and by
 * pons_c2_cons_draw) restores the dword: it is CPU-side memory of this
 * primary, not submitted before vkEndCommandBuffer, so the producer draw
 * runs after all (mode-1 semantics: the fused consumer is exact either way
 * and R71 is written for the later reader). */
static void
pons_c2h_unwatch(uint64_t seq)
{
   std::lock_guard<std::mutex> g(s_c2a.mtx);
   if (seq && s_c2a.watch_seq == seq)
      s_c2a.watch_seq = 0;
}

static void
pons_c2h_restore(struct tu_cmd_buffer *cmd, const char *why)
{
   if (!cmd->pons_c2.skip_on)
      return;
   cmd->pons_c2.skip_on = false;
   *cmd->pons_c2.skip_val = cmd->pons_c2.skip_orig;   /* the producer draw runs */
   if (cmd->pons_c2b.skip_on) {   /* PONS v130 C2b: and MB#2's */
      cmd->pons_c2b.skip_on = false;
      *cmd->pons_c2b.skip_val = cmd->pons_c2b.skip_orig;
      fprintf(stderr, "[TU_FUSE_MB] mb#%llu MB#2 RESTORED with bloom#%llu (its draw runs, the "
              "fused consumer stays)\n", (unsigned long long) cmd->pons_c2b.skip_seq,
              (unsigned long long) cmd->pons_c2.skip_seq);
   }
   uint64_t n;
   {
      std::lock_guard<std::mutex> g(s_c2a.mtx);
      n = ++s_c2a.restored;
      if (s_c2a.watch_seq == cmd->pons_c2.skip_seq)
         s_c2a.watch_seq = 0;
   }
   if (pons_c2_log_on() || n <= 8 || !(n & 1023))
      fprintf(stderr, "[TU_FUSE_BLOOM] bloom#%llu producer RESTORED (its draw runs, the fused "
              "consumer stays: v1 semantics for this command buffer): %s (restored=%llu)\n",
              (unsigned long long) cmd->pons_c2.skip_seq, why ? why : "?",
              (unsigned long long) n);
}

/* vkCmdBeginRendering while the slot is active: any attachment use of the
 * skipped RT (load, resolve, ...) counts as a read */
static void
pons_c2h_check_rp(struct tu_cmd_buffer *cmd, const VkRenderingInfo *ri)
{
   bool hit = false;
   auto chk = [&](VkImageView v) {
      VK_FROM_HANDLE(tu_image_view, iv, v);
      if (iv && iv->image && iv->image->iova < cmd->pons_c2.skip_hi &&
          cmd->pons_c2.skip_lo < iv->image->iova + iv->image->total_size)
         hit = true;
      if (iv && iv->image && cmd->pons_c2b.skip_on &&   /* PONS v130 C2b */
          iv->image->iova < cmd->pons_c2b.skip_hi &&
          cmd->pons_c2b.skip_lo < iv->image->iova + iv->image->total_size)
         hit = true;
   };
   for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
      chk(ri->pColorAttachments[i].imageView);
      chk(ri->pColorAttachments[i].resolveImageView);
   }
   if (ri->pDepthAttachment) {
      chk(ri->pDepthAttachment->imageView);
      chk(ri->pDepthAttachment->resolveImageView);
   }
   if (ri->pStencilAttachment) {
      chk(ri->pStencilAttachment->imageView);
      chk(ri->pStencilAttachment->resolveImageView);
   }
   if (hit)
      pons_c2h_restore(cmd, "a later render pass uses the skipped producer RT as an attachment");
}
/* ==== end PONS v129 C2h (skip slot) ======================================= */

/* ==== PONS v130 C2b: primary (arm, window, decision) ======================= */
static void
pons_c2b_decision(struct tu_cmd_buffer *cmd, bool fused, bool skipped, const char *why)
{
   uint64_t f, m, sp, sk;
   {
      std::lock_guard<std::mutex> g(s_c2b.mtx);
      if (fused)
         s_c2b.fused++;
      else
         s_c2b.materialised++;
      if (skipped)
         s_c2b.skipped++;
      f = s_c2b.fused;
      m = s_c2b.materialised;
      sp = s_c2b.superseded;
      sk = s_c2b.skipped;
      if (s_c2b.seq == cmd->pons_c2b.seq)
         s_c2b.valid = false;
   }
   if (pons_c2b_log_on() || f + m <= 4)
      fprintf(stderr, "[TU_FUSE_MB] mb#%llu %s%s (fused=%llu skipped=%llu materialised=%llu "
              "superseded=%llu)\n", (unsigned long long) cmd->pons_c2b.seq,
              fused ? "FUSED " : "MATERIALISED: ", why ? why : "?", (unsigned long long) f,
              (unsigned long long) sk, (unsigned long long) m, (unsigned long long) sp);
}

static void
pons_c2b_materialise(struct tu_cmd_buffer *cmd, const char *why)
{
   if (cmd->pons_c2b.armed && !cmd->pons_c2b.decided) {
      cmd->pons_c2b.decided = true;
      pons_c2b_decision(cmd, false, false, why);
   }
}

/* the second watched range is only needed while an MB skip is active */
static void
pons_c2b_unwatch2(struct tu_cmd_buffer *cmd)
{
   if (cmd->pons_c2b.skip_on)
      return;
   std::lock_guard<std::mutex> g(s_c2a.mtx);
   s_c2a.watch_lo2 = s_c2a.watch_hi2 = 0;
}

/* Primary, just before an MB producer secondary is added to draw_cs */
static void
pons_c2b_on_exec_prod(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec, uint32_t count)
{
   bool arm = false;
   const char *why = NULL;
   if (!cmd->pons_c2.force) {
      if (cmd->pons_c2b.armed && !cmd->pons_c2b.decided && cmd->pons_c2b.ended) {
         /* MB#1 -> MB#2: the earlier pass is an input of this one */
         cmd->pons_c2b.decided = true;
         std::lock_guard<std::mutex> g(s_c2b.mtx);
         s_c2b.superseded++;
         if (s_c2b.seq == cmd->pons_c2b.seq)
            s_c2b.valid = false;
      }
      pons_c2b_materialise(cmd, "another MB pass before the consumer");
      cmd->pons_c2b.armed = false;
      if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
         why = "nested secondary";
      else if (cmd->pons_c2.cur_why)
         why = cmd->pons_c2.cur_why;
      else if (cmd->pons_c2.cur_w != sec->pons_c2b.prod_w ||
               cmd->pons_c2.cur_h != sec->pons_c2b.prod_h)
         why = "MB pass extent != its viewport";
      else if (count != 1)
         why = "more than one secondary in the MB pass";
      else if (sec->state.rp.drawcall_count != 1)
         why = "MB secondary holds other draws";
      else if (!sec->pons_c2b.in_ok)
         why = "MB inputs unknown (a set not CPU-readable, MUTABLE, or more than 16 images)";
      else if (!cmd->pons_c2.cur_hi)
         why = "MB RT range unknown";
      else if (cmd->lpac_active && !cmd->lpac_sealed)
         why = "v119 LPAC prefix still open";
      else
         arm = true;
   }
   tu7_set_pred_mask(&cmd->draw_cs, 1u << PONS_C2B_PRED_PROD, 1u << PONS_C2B_PRED_PROD);
   if (cmd->pons_c2.force)
      return;
   uint64_t seq;
   {
      std::lock_guard<std::mutex> g(s_c2b.mtx);
      seq = ++s_c2b.next_seq;
      if (arm) {
         s_c2b.valid = true;
         s_c2b.claimed = false;
         s_c2b.seq = seq;
         s_c2b.rt_va = cmd->pons_c2.cur_va;
         memcpy(s_c2b.set_iova, sec->pons_c2b.prod_set_iova, sizeof(s_c2b.set_iova));
         s_c2b.prod_mask = sec->pons_c2b.prod_mask;
         s_c2b.prod_indep = sec->pons_c2b.prod_indep;
         s_c2b.prod_vs_fp = sec->pons_c2b.prod_vs_fp;
         s_c2b.prod_id = sec->pons_c2b.prod_id;
         s_c2b.W = cmd->pons_c2.cur_w;
         s_c2b.H = cmd->pons_c2.cur_h;
      } else {
         s_c2b.valid = false;
      }
   }
   if (arm) {
      cmd->pons_c2b.armed = true;
      cmd->pons_c2b.decided = false;
      cmd->pons_c2b.ended = false;
      cmd->pons_c2b.nrp = 0;
      cmd->pons_c2b.why = NULL;
      cmd->pons_c2b.seq = seq;
      cmd->pons_c2b.prod_val = cmd->draw_cs.cur - 1;
      cmd->pons_c2b.W = cmd->pons_c2.cur_w;
      cmd->pons_c2b.H = cmd->pons_c2.cur_h;
      cmd->pons_c2b.arm_lo = cmd->pons_c2.cur_lo;
      cmd->pons_c2b.arm_hi = cmd->pons_c2.cur_hi;
      cmd->pons_c2b.nin = sec->pons_c2b.snin;
      memcpy(cmd->pons_c2b.in_va, sec->pons_c2b.sin_va, sizeof(cmd->pons_c2b.in_va));
   }
   if (pons_c2b_log_on())
      fprintf(stderr, "[TU_FUSE_MB] mb#%llu %s%s (rt 0x%llx %ux%u, MB producer #%llu, layout %s, "
              "sets 0x%x, %u input images)\n", (unsigned long long) seq,
              arm ? "armed" : "NOT ARMED: ", arm ? "" : (why ? why : "?"),
              (unsigned long long) cmd->pons_c2.cur_va, cmd->pons_c2.cur_w, cmd->pons_c2.cur_h,
              (unsigned long long) sec->pons_c2b.prod_id,
              sec->pons_c2b.prod_indep ? "independent" : "merged", sec->pons_c2b.prod_mask,
              sec->pons_c2b.snin);
}

/* Primary, a render pass begins inside the MB window (the bloom upsample
 * passes, then the consumer pass): no attachment overlaps the MB RT or holds
 * an MB input */
static void
pons_c2b_check_rp(struct tu_cmd_buffer *cmd, const VkRenderingInfo *ri)
{
   if (cmd->pons_c2b.why)
      return;
   if (++cmd->pons_c2b.nrp > PONS_C2B_MAX_RP) {
      cmd->pons_c2b.why = "more than 4 render passes between MB#2 and the consumer";
      return;
   }
   auto chk = [&](VkImageView v) {
      VK_FROM_HANDLE(tu_image_view, iv, v);
      if (!iv || !iv->image || cmd->pons_c2b.why)
         return;
      const uint64_t lo = iv->image->iova, hi = lo + iv->image->total_size;
      if (lo < cmd->pons_c2b.arm_hi && cmd->pons_c2b.arm_lo < hi)
         cmd->pons_c2b.why = "a render pass after MB#2 uses the MB RT as an attachment";
      for (uint32_t i = 0; i < cmd->pons_c2b.nin && !cmd->pons_c2b.why; i++) {
         if (cmd->pons_c2b.in_va[i] >= lo && cmd->pons_c2b.in_va[i] < hi)
            cmd->pons_c2b.why = "a render pass after MB#2 writes one of its input images";
      }
   };
   for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
      chk(ri->pColorAttachments[i].imageView);
      chk(ri->pColorAttachments[i].resolveImageView);
   }
   if (ri->pDepthAttachment) {
      chk(ri->pDepthAttachment->imageView);
      chk(ri->pDepthAttachment->resolveImageView);
   }
   if (ri->pStencilAttachment) {
      chk(ri->pStencilAttachment->imageView);
      chk(ri->pStencilAttachment->resolveImageView);
   }
}

/* pons_lpac_trace hook inside the MB window: barriers, queries, events and
 * render passes only (no transfer, dispatch, buffer write, query copy) */
void
pons_c2b_on_op(struct tu_cmd_buffer *cmd, const char *t)
{
   if (!t || cmd->pons_c2b.why || cmd->pons_c2.force)
      return;
   if (t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' || !strcmp(t, "TS") || !strcmp(t, "RP") ||
       !strcmp(t, "tu_CmdExecuteCommands") || !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
       !strcmp(t, "tu_CmdBeginQueryIndexedEXT") || !strcmp(t, "tu_CmdResetQueryPool") ||
       !strcmp(t, "tu_CmdSetEvent2") || !strcmp(t, "tu_CmdResetEvent2") ||
       !strcmp(t, "tu_CmdWaitEvents2"))
      return;
   static __thread char s_m[160];
   snprintf(s_m, sizeof(s_m), "a command other than barriers / queries / bloom passes "
            "between MB#2 and the consumer (%s)", t);
   cmd->pons_c2b.why = s_m;
}

/* Primary, vkCmdExecuteCommands inside the MB window: every secondary holds
 * only bloom upsample draws (the consumer is decided by pons_c2_on_exec) */
static void
pons_c2b_on_window_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec)
{
   if (cmd->pons_c2b.why || cmd->pons_c2.force || sec->pons_c2.has_cons ||
       sec->pons_c2b.has_prod)
      return;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      cmd->pons_c2b.why = "nested secondary in the MB window";
   else if (!(sec->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT))
      cmd->pons_c2b.why = "a non-render-pass secondary between MB#2 and the consumer";
   else if (sec->pons_c2b.oth_draws)
      cmd->pons_c2b.why = "a secondary between MB#2 and the consumer holds draws other than "
                          "the bloom upsample (or a consumer kept plain)";
}

/* any secondary draw: is its FS the bloom upsample (captured, kind 1)? */
static void
pons_c2b_note_draw(struct tu_cmd_buffer *cmd)
{
   const struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   uint64_t id;
   uint32_t sm;
   bool ind;
   if (!fs || pons_c2_fs_info(fs, &id, &sm, &ind) != 1)
      cmd->pons_c2b.oth_draws++;
}

/* Primary, consumer execute (pons_c2_on_exec, after C2's choice sel, why =
 * C2's reason): MB#2's fate; returns the region to run */
static unsigned
pons_c2b_decide(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec, unsigned sel,
                const char *c2why)
{
   if (!cmd->pons_c2b.armed || cmd->pons_c2b.decided)
      return sel;
   cmd->pons_c2b.decided = true;
   static __thread char s_m[256];
   const char *why = NULL;
   if (!sec->pons_c2b.cons_mb)
      why = "the consumer secondary has no MB regions (see its draw log)";
   else if (sec->pons_c2b.claim_seq != cmd->pons_c2b.seq)
      why = "consumer secondary was recorded against another MB producer";
   else if (!cmd->pons_c2b.ended)
      why = "MB pass not ended before the consumer";
   else if (cmd->pons_c2b.why)
      why = cmd->pons_c2b.why;
   else if (cmd->pons_c2b.W != cmd->pons_c2.W || cmd->pons_c2b.H != cmd->pons_c2.H)
      why = "consumer extent != MB extent";
   else if (sel != PONS_C2_PRED_FUSED) {
      snprintf(s_m, sizeof(s_m), "C2 not fused for this consumer: %s", c2why ? c2why : "?");
      why = s_m;
   }
   if (why) {
      pons_c2b_unwatch2(cmd);
      pons_c2b_decision(cmd, false, false, why);
      return sel;
   }
   bool skipped = false;
   why = "v1 (safe, MB#2 kept)";
   if (pons_c2b_mode() == 2) {
      if (!(pons_c2_mode() == 2 && cmd->pons_c2.skip_on &&
            cmd->pons_c2.skip_seq == cmd->pons_c2.seq))
         why = "v1 (MB#2 kept: the bloom producer was not skipped by this consumer)";
      else if (cmd->pons_c2b.skip_on)
         why = "v1 (MB#2 kept: an earlier skipped MB RT is still watched)";
      else {
         cmd->pons_c2b.skip_val = cmd->pons_c2b.prod_val;
         cmd->pons_c2b.skip_orig = *cmd->pons_c2b.prod_val;
         cmd->pons_c2b.skip_seq = cmd->pons_c2b.seq;
         cmd->pons_c2b.skip_lo = cmd->pons_c2b.arm_lo;
         cmd->pons_c2b.skip_hi = cmd->pons_c2b.arm_hi;
         cmd->pons_c2b.skip_on = true;
         {
            std::lock_guard<std::mutex> g(s_c2a.mtx);
            s_c2a.watch_lo2 = cmd->pons_c2b.arm_lo;
            s_c2a.watch_hi2 = cmd->pons_c2b.arm_hi;
         }
         *cmd->pons_c2b.prod_val = 0;   /* skip the MB draw */
         skipped = true;
         why = "v2 (aggressive, MB#2 draw skipped)";
      }
   }
   if (!skipped)
      pons_c2b_unwatch2(cmd);
   pons_c2b_decision(cmd, true, skipped, why);
   return PONS_C2B_PRED_FUSED;
}
/* ==== end PONS v130 C2b (primary) ========================================== */

static void
pons_c2_decision(struct tu_cmd_buffer *cmd, bool fused, const char *why)
{
   uint64_t f, m, sp;
   {
      std::lock_guard<std::mutex> g(s_c2a.mtx);
      if (fused)
         s_c2a.fused++;
      else
         s_c2a.materialised++;
      f = s_c2a.fused;
      m = s_c2a.materialised;
      sp = s_c2a.superseded;
      if (s_c2a.seq == cmd->pons_c2.seq)
         s_c2a.valid = false;
      /* PONS v129 C2h: the RT stays watched only while its skip is active */
      if (s_c2a.watch_seq == cmd->pons_c2.seq &&
          !(cmd->pons_c2.skip_on && cmd->pons_c2.skip_seq == cmd->pons_c2.seq))
         s_c2a.watch_seq = 0;
   }
   if (pons_c2_log_on())
      fprintf(stderr, "[TU_FUSE_BLOOM] bloom#%llu %s%s (fused=%llu materialised=%llu "
              "superseded=%llu)\n", (unsigned long long) cmd->pons_c2.seq,
              fused ? "FUSED " : "MATERIALISED: ", why ? why : "?",
              (unsigned long long) f, (unsigned long long) m, (unsigned long long) sp);
}

static void
pons_c2_materialise(struct tu_cmd_buffer *cmd, const char *why)
{
   if (cmd->pons_c2.armed && !cmd->pons_c2.decided) {
      cmd->pons_c2.decided = true;
      pons_c2_decision(cmd, false, cmd->pons_c2.why ? cmd->pons_c2.why : why);
   }
}

/* Primary, render pass instance begins: note its shape (for a producer
 * secondary executed in it) and check it as the consumer pass. */
static void
pons_c2_on_begin_rendering(struct tu_cmd_buffer *cmd, const VkRenderingInfo *ri)
{
   if (cmd->pons_c2.force)
      return;
   if (cmd->pons_c2.skip_on)   /* PONS v129 C2h */
      pons_c2h_check_rp(cmd, ri);
   const char *why = NULL;
   uint32_t w = 0, h = 0;
   uint64_t va = 0, lo = 0, hi = 0;   /* PONS v129 C2h: + RT image range */
   if (!(ri->flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) ||
       (ri->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
      why = "render pass flags";
   else if (ri->colorAttachmentCount != 1 || ri->layerCount != 1 || ri->viewMask)
      why = "render pass attachment count / layers";
   else if ((ri->pDepthAttachment && ri->pDepthAttachment->imageView) ||
            (ri->pStencilAttachment && ri->pStencilAttachment->imageView))
      why = "render pass has depth/stencil";
   else {
      const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[0];
      VK_FROM_HANDLE(tu_image_view, iv, a->imageView);
      if (!iv || iv->vk.format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
          iv->image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
          a->resolveMode != VK_RESOLVE_MODE_NONE) {
         why = "colour attachment is not B10G11R11 1x";
      } else {
         w = iv->vk.extent.width;
         h = iv->vk.extent.height;
         va = iv->view.base_addr;
         lo = iv->image->iova;   /* PONS v129 C2h */
         hi = lo + iv->image->total_size;
         if (ri->renderArea.offset.x || ri->renderArea.offset.y ||
             ri->renderArea.extent.width != w || ri->renderArea.extent.height != h)
            why = "render area is not the whole attachment";
      }
   }
   cmd->pons_c2.cur_why = why;
   cmd->pons_c2.cur_w = w;
   cmd->pons_c2.cur_h = h;
   cmd->pons_c2.cur_va = va;
   cmd->pons_c2.cur_lo = lo;   /* PONS v129 C2h */
   cmd->pons_c2.cur_hi = hi;
   if (cmd->pons_c2b.armed && !cmd->pons_c2b.decided && cmd->pons_c2b.ended)
      pons_c2b_check_rp(cmd, ri);   /* PONS v130 C2b */

   if (!cmd->pons_c2.armed || cmd->pons_c2.decided || !cmd->pons_c2.prod_ended)
      return;
   if (cmd->pons_c2.rp_seen) {
      pons_c2_materialise(cmd, "consumer not executed in the first render pass after the producer");
      return;
   }
   cmd->pons_c2.rp_seen = true;
   /* between the passes: barriers, query / event bookkeeping only (nothing
    * that can read the producer RT or write what the fused FS reads) */
   bool btw_ok = cmd->pons_c2.nbtw <= 8;
   for (uint32_t i = 0; btw_ok && i < cmd->pons_c2.nbtw; i++) {
      const char *t = cmd->pons_c2.btw[i];
      if (!(t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' || !strcmp(t, "TS") ||
            !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
            !strcmp(t, "tu_CmdBeginQueryIndexedEXT") || !strcmp(t, "tu_CmdResetQueryPool") ||
            !strcmp(t, "tu_CmdCopyQueryPoolResults") || !strcmp(t, "tu_CmdSetEvent2") ||
            !strcmp(t, "tu_CmdResetEvent2") || !strcmp(t, "tu_CmdWaitEvents2")))
         btw_ok = false;
   }
   const char *cwhy = NULL;
   if (!btw_ok) {
      cwhy = "commands other than barriers / queries between producer and consumer passes";
      if (pons_c2_log_on()) {
         fprintf(stderr, "[TU_FUSE_BLOOM] between: n=%u ops:", cmd->pons_c2.nbtw);
         for (uint32_t i = 0; i < cmd->pons_c2.nbtw && i < 8; i++)
            fprintf(stderr, " %s", cmd->pons_c2.btw[i]);
         fprintf(stderr, "\n");
      }
   } else if (why) {
      cwhy = why;
   } else if (w != cmd->pons_c2.W || h != cmd->pons_c2.H) {
      cwhy = "consumer pass extent != producer extent";
   }
   cmd->pons_c2.why = cwhy;
   cmd->pons_c2.rp_ok = cwhy == NULL;
}

/* Primary, render pass instance ended (after it was emitted) */
static void
pons_c2_on_end_rendering(struct tu_cmd_buffer *cmd)
{
   if (cmd->pons_c2.armed && !cmd->pons_c2.decided && !cmd->pons_c2.prod_ended &&
       !cmd->pons_c2.force) {
      cmd->pons_c2.prod_ended = true;
      cmd->pons_c2.nbtw = 0;
   }
   if (cmd->pons_c2b.armed && !cmd->pons_c2b.decided && !cmd->pons_c2b.ended &&
       !cmd->pons_c2.force)   /* PONS v130 C2b */
      cmd->pons_c2b.ended = true;
}

/* Primary, just before a render-pass secondary with C2 regions is added to
 * draw_cs: arm a producer, or select the consumer region. */
static void
pons_c2_on_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec, uint32_t count)
{
   if (sec->pons_c2b.has_prod)   /* PONS v130 C2b */
      pons_c2b_on_exec_prod(cmd, sec, count);
   if (sec->pons_c2.has_prod) {
      bool arm = false;
      const char *why = NULL;
      if (!cmd->pons_c2.force) {
         if (pons_c2_g2_mode())   /* PONS v130 C2b: or TU_FUSE_MB=9 */
            pons_c2_g2_poll(cmd->device);
         if (cmd->pons_c2.armed && !cmd->pons_c2.decided && cmd->pons_c2.rp_seen) {
            /* the pass after the previous producer is a producer pass (the
             * bloom chain runs this FS at every level): it just ran; counted,
             * not logged */
            cmd->pons_c2.decided = true;
            std::lock_guard<std::mutex> g(s_c2a.mtx);
            s_c2a.superseded++;
            if (s_c2a.seq == cmd->pons_c2.seq)
               s_c2a.valid = false;
            if (s_c2a.watch_seq == cmd->pons_c2.seq)   /* PONS v129 C2h */
               s_c2a.watch_seq = 0;
         }
         pons_c2_materialise(cmd, "another producer pass before the consumer");
         cmd->pons_c2.armed = false;
         if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
            why = "nested secondary";
         else if (cmd->pons_c2.cur_why)
            why = cmd->pons_c2.cur_why;
         else if (cmd->pons_c2.cur_w != sec->pons_c2.prod_w ||
                  cmd->pons_c2.cur_h != sec->pons_c2.prod_h)
            why = "producer pass extent != its viewport";
         else if (count != 1)
            why = "more than one secondary in the producer pass";
         else if (sec->state.rp.drawcall_count != 1)
            why = "producer secondary holds other draws";
         else if (cmd->lpac_active && !cmd->lpac_sealed)
            why = "v119 LPAC prefix still open";
         else
            arm = true;
      }
      tu7_set_pred_mask(&cmd->draw_cs, 1u << PONS_C2_PRED_PROD, 1u << PONS_C2_PRED_PROD);
      if (!cmd->pons_c2.force) {
         uint64_t seq;
         {
            std::lock_guard<std::mutex> g(s_c2a.mtx);
            seq = ++s_c2a.next_seq;
            if (arm) {
               s_c2a.valid = true;
               s_c2a.claimed = false;
               s_c2a.seq = seq;
               s_c2a.rt_va = cmd->pons_c2.cur_va;
               memcpy(s_c2a.set_iova, sec->pons_c2.prod_set_iova, sizeof(s_c2a.set_iova));
               s_c2a.prod_mask = sec->pons_c2.prod_mask;
               s_c2a.prod_indep = sec->pons_c2.prod_indep;
               s_c2a.prod_vs_fp = sec->pons_c2.prod_vs_fp;
               s_c2a.prod_id = sec->pons_c2.prod_id;
               s_c2a.W = cmd->pons_c2.cur_w;
               s_c2a.H = cmd->pons_c2.cur_h;
               /* PONS v129 C2h: draws recorded from now on are scanned
                * against this RT (a consumer that loses the claim, ...),
                * unless the watch belongs to this primary's active skip */
               if (!cmd->pons_c2.skip_on) {
                  s_c2a.watch_seq = seq;
                  s_c2a.watch_lo = cmd->pons_c2.cur_lo;
                  s_c2a.watch_hi = cmd->pons_c2.cur_hi;
                  /* PONS v130 C2b: + the armed MB#2 RT (mode 2) */
                  const bool mbw = pons_c2b_mode() == 2 && cmd->pons_c2b.armed &&
                                   !cmd->pons_c2b.decided;
                  s_c2a.watch_lo2 = mbw ? cmd->pons_c2b.arm_lo : 0;
                  s_c2a.watch_hi2 = mbw ? cmd->pons_c2b.arm_hi : 0;
               }
            } else {
               s_c2a.valid = false;
            }
         }
         if (arm) {
            cmd->pons_c2.armed = true;
            cmd->pons_c2.decided = false;
            cmd->pons_c2.prod_ended = false;
            cmd->pons_c2.rp_seen = false;
            cmd->pons_c2.rp_ok = false;
            cmd->pons_c2.why = NULL;
            cmd->pons_c2.nbtw = 0;
            cmd->pons_c2.seq = seq;
            cmd->pons_c2.prod_val = cmd->draw_cs.cur - 1;
            cmd->pons_c2.W = cmd->pons_c2.cur_w;
            cmd->pons_c2.H = cmd->pons_c2.cur_h;
            cmd->pons_c2.arm_lo = cmd->pons_c2.cur_lo;   /* PONS v129 C2h */
            cmd->pons_c2.arm_hi = cmd->pons_c2.cur_hi;
            if (pons_c2_log_on()) {
               char sets[8 * 28] = "";
               size_t sl = 0;
               for (unsigned s = 0; s < MAX_SETS && sl < sizeof(sets); s++) {
                  if (sec->pons_c2.prod_mask & (1u << s))
                     sl += (size_t) snprintf(sets + sl, sizeof(sets) - sl, " %u:0x%llx", s,
                                             (unsigned long long) sec->pons_c2.prod_set_iova[s]);
               }
               fprintf(stderr, "[TU_FUSE_BLOOM] bloom#%llu armed (rt 0x%llx %ux%u, producer "
                       "#%llu, layout %s, sets 0x%x:%s)\n", (unsigned long long) seq,
                       (unsigned long long) cmd->pons_c2.cur_va, cmd->pons_c2.W,
                       cmd->pons_c2.H, (unsigned long long) sec->pons_c2.prod_id,
                       sec->pons_c2.prod_indep ? "independent" : "merged",
                       sec->pons_c2.prod_mask, sets);
            }
         } else if (pons_c2_log_on()) {
            fprintf(stderr, "[TU_FUSE_BLOOM] bloom#%llu NOT ARMED: %s\n",
                    (unsigned long long) seq, why ? why : "?");
         }
      }
   }
   if (sec->pons_c2.has_cons) {
      unsigned sel = PONS_C2_PRED_ORIG;
      if (cmd->pons_c2.force) {
         sel = cmd->pons_c2.force == 2 ? PONS_C2_PRED_FUSED :
               cmd->pons_c2.force == 3 ? PONS_C2_PRED_PROBE :
               cmd->pons_c2.force == 4 ? PONS_C2B_PRED_FUSED :   /* PONS v130 C2b */
               cmd->pons_c2.force == 5 ? PONS_C2B_PRED_PROBE : PONS_C2_PRED_ORIG;
      } else if (cmd->pons_c2.armed && !cmd->pons_c2.decided) {
         const char *why = NULL;
         bool fused = false;
         const uint32_t nreg = (sec->pons_c2.has_probe ? 3 : 2) +
                               (sec->pons_c2b.cons_mb ? (sec->pons_c2b.mb_probe ? 2 : 1) : 0);
         cmd->pons_c2.decided = true;
         if (!cmd->pons_c2.rp_seen)
            why = "consumer secondary not in the pass after the producer";
         else if (!cmd->pons_c2.rp_ok)
            why = cmd->pons_c2.why ? cmd->pons_c2.why : "render pass check failed";
         else if (sec->pons_c2.claim_seq != cmd->pons_c2.seq)
            why = "consumer secondary was recorded against another producer";
         else if (count != 1)
            why = "more than one secondary in the consumer pass";
         else if (sec->state.rp.drawcall_count != nreg)
            why = "consumer secondary holds other draws";
         else if (pons_c2_g2_mode()) {   /* PONS v130 C2b: or TU_FUSE_MB=9 */
            why = "G2 mode: original path";
            uint32_t sample;
            /* PONS v127c: consumer layout (bit 31), producer layout (30),
             * producer sets (19..26), set (16..18) / desc of the RT read */
            const uint32_t key = (uint32_t) sec->pons_c2.lay_indep << 31 |
                                 (uint32_t) sec->pons_c2.claim_prod_indep << 30 |
                                 (uint32_t) sec->pons_c2.claim_prod_mask << 19 |
                                 (uint32_t) (sec->pons_c2.tex_set & 7u) << 16 |
                                 sec->pons_c2.tex_desc |
                                 /* PONS v130 C2b: bit 27, an MB sample */
                                 (uint32_t) (pons_c2b_mode() == 9 && sec->pons_c2b.cons_mb) << 27;
            if (pons_c2_g2_want(&sample, key)) {
               cmd->pons_c2.g2_sec = sec;
               cmd->pons_c2.g2_sample = sample;
               why = "G2 mode: original path + orig/fused/probe scratch renders";
            }
         } else {
            fused = true;
         }
         if (fused) {
            sel = PONS_C2_PRED_FUSED;
            why = "v1 (safe, producer kept)";
            if (pons_c2_mode() == 2 && cmd->pons_c2.skip_on) {
               /* PONS v129 C2h: one skip slot per primary */
               why = "v1 (producer kept: an earlier skipped producer RT is still watched "
                     "in this command buffer)";
            } else if (pons_c2_mode() == 2 && !cmd->pons_c2.arm_hi) {
               why = "v1 (producer kept: its RT range is unknown, it cannot be watched)";
            } else if (pons_c2_mode() == 2) {
               /* PONS v129 C2h: skip the producer draw and keep the slot; a
                * later read of its RT in this primary restores the value */
               cmd->pons_c2.skip_val = cmd->pons_c2.prod_val;
               cmd->pons_c2.skip_orig = *cmd->pons_c2.prod_val;
               cmd->pons_c2.skip_seq = cmd->pons_c2.seq;
               cmd->pons_c2.skip_lo = cmd->pons_c2.arm_lo;
               cmd->pons_c2.skip_hi = cmd->pons_c2.arm_hi;
               cmd->pons_c2.skip_w = cmd->pons_c2.W;   /* PONS v129b: for the log */
               cmd->pons_c2.skip_h = cmd->pons_c2.H;
               cmd->pons_c2.skip_on = true;
               {
                  /* secondaries recorded from now on are scanned against it */
                  std::lock_guard<std::mutex> g(s_c2a.mtx);
                  s_c2a.watch_seq = cmd->pons_c2.seq;
                  s_c2a.watch_lo = cmd->pons_c2.arm_lo;
                  s_c2a.watch_hi = cmd->pons_c2.arm_hi;
               }
               *cmd->pons_c2.prod_val = 0;   /* skip the producer draw */
               why = "v2 (aggressive, producer draw skipped)";
            }
         }
         sel = pons_c2b_decide(cmd, sec, sel, why);   /* PONS v130 C2b */
         pons_c2_decision(cmd, fused, why);
      }
      if (!cmd->pons_c2.force && cmd->pons_c2b.armed && !cmd->pons_c2b.decided)
         pons_c2b_decide(cmd, sec, sel, "no armed bloom producer for this consumer");
      tu7_set_pred_mask(&cmd->draw_cs,
                        (1u << PONS_C2_PRED_ORIG) | (1u << PONS_C2_PRED_FUSED) |
                           (1u << PONS_C2_PRED_PROBE) | (1u << PONS_C2B_PRED_FUSED) |
                           (1u << PONS_C2B_PRED_PROBE),
                        1u << sel);
   }
}

static void
pons_c2_on_end_cmdbuf(struct tu_cmd_buffer *cmd)
{
   pons_c2_materialise(cmd, "no consumer pass before vkEndCommandBuffer");
   cmd->pons_c2.armed = false;
   pons_c2b_materialise(cmd, "no consumer pass before vkEndCommandBuffer");   /* v130 C2b */
   cmd->pons_c2b.armed = false;
   if (cmd->pons_c2.skip_on) {   /* PONS v129 C2h: no other read of the skipped RT */
      cmd->pons_c2.skip_on = false;
      cmd->pons_c2b.skip_on = false;   /* PONS v130 C2b: MB#2 stays skipped too */
      pons_c2h_unwatch(cmd->pons_c2.skip_seq);
      if (pons_c2_log_on())
         fprintf(stderr, "[TU_FUSE_BLOOM] bloom#%llu producer stays skipped: no other read "
                 "of its RT up to vkEndCommandBuffer\n",
                 (unsigned long long) cmd->pons_c2.skip_seq);
   }
}
/* ==== end PONS v127 C2 (common) =========================================== */

/* ==== PONS v128 C4: 1:1 copy elision (TU_FUSE_COPY), command side =========
 * Everything is behind pons_c4_mode() (TU_FUSE_COPY=1|2|9, default 0).
 * fs.7757ee30 copies R0 (the 3392x2400 B10G11R11 output of fs.e5f27646) into
 * R11, same format and size: one linear txl of R0 at the clamped pixel-centre
 * UV -> f16 -> RB.  R11 is read only by the SMAA edge (2c1724d6) and SMAA
 * neighbourhood (b96dbac3) passes, after the copy, in the same frame (G1, 7
 * frames); R0 is not written again before the tonemap.  So the readers can
 * sample R0 instead and the copy draw can be skipped.  No shader changes.
 *  - Secondary, copy draw (FS tagged pons_c4_kind at pipeline creation, first
 *    draw of a render-pass secondary, 1 x B10G11R11 WxH, full-screen, no
 *    blend, rgb written): the only image descriptor bound is the source,
 *    11_11_10_FLOAT 2D WxH, rgb swizzle identity.  Recorded under predicate
 *    PONS_C4_PRED_COPY (+ G2: PROBE, the same draw with a nearest sampler).
 *  - Primary vkCmdExecuteCommands of it: CP_REG_TEST(PRED_UPDATE) sets COPY;
 *    the value dword stays host-patchable until submit (default: run).  The
 *    copy is armed: dst = its RT image, src = the source view + descriptor.
 *  - Secondary, reader (first draw of a render-pass secondary that samples
 *    the armed dst view as exactly one SAMPLED_IMAGE, nothing else of the dst
 *    image bound): ORIG region, and FUSED region with the set holding it
 *    rebound to a private copy of that set whose dst descriptor is replaced
 *    by the source descriptor (identical but for base/UBWC addresses: checked).
 *  - While armed, the primary checks every render pass (attachments), draw
 *    (bound image descriptors), dispatch and transfer against the dst image
 *    (reads) and the source view (writes).  Readers run FUSED while the
 *    source is clean.  At vkEndCommandBuffer (or the next copy / a rewrite of
 *    the dst), mode 2 patches the copy value to 0 (copy draw skipped) iff >= 1
 *    reader ran FUSED, nothing else read the dst and no unknown command ran;
 *    otherwise the copy runs (KEPT): the exact original stream for the dst.
 */
#define PONS_C4_PRED_PROBE 18u
#define PONS_C4_PRED_FUSED 19u
#define PONS_C4_PRED_ORIG  20u
#define PONS_C4_PRED_COPY  21u

static struct {
   std::mutex mtx;
   bool valid;
   uint64_t seq, next_seq;
   uint64_t dst_va, dst_lo, dst_hi;   /* copy RT view base, RT image range */
   uint64_t src_va;                   /* source view base */
   uint32_t src_desc[FDL6_TEX_CONST_DWORDS];
   uint32_t W, H;
   uint64_t skipped, kept;
} s_c4a;

static bool pons_c4_g2_want(uint32_t *sample, unsigned *kind, bool probe_ok);
static void pons_c4_g2_poll(struct tu_device *dev);
static void pons_c4_g2_drop(uint32_t sample, const char *why);
void pons_c4_g2_after_rp(struct tu_cmd_buffer *cmd);

static inline bool
pons_c4_overlap(uint64_t lo, uint64_t hi, uint64_t a_lo, uint64_t a_hi)
{
   return lo < a_hi && a_lo < hi;
}

static inline void
pons_c4_img_range(const struct tu_image *img, uint64_t *lo, uint64_t *hi)
{
   *lo = img->iova;
   *hi = img->iova + img->total_size;
}

/* Image-type descriptors (sampled, combined, storage, input attachment) of
 * the sets bound at bind point bp whose base address is in [lo, hi).  A set
 * that cannot be read on the CPU, or too many descriptors, count as a hit.
 * *src_st (optional) is set when a storage image's base is src_va.
 * PONS v129b: graphics slots that a C1/C2 fusion region binds by raw iova
 * (cmd->pons_c2.fuse_raw, set only inside pons_fuse_emit_fused_region_n) are
 * not scanned.  They hold the fused producer's sets, which cannot be read
 * here (ds->sets[] is not theirs): v129 counted them as a read, so every
 * C1-fused tonemap (CAS set at bindless set S) restored the C2 producer.
 * The producer's own draw / dispatch read those sets and was scanned; a
 * fused region runs only when its producer and consumer passes are adjacent
 * (only barriers / queries between), so no watched point lies between them.
 * *hit (optional): the first hit, for the logs. */
template <chip CHIP>
static unsigned
pons_fuse_sets_touch(struct tu_cmd_buffer *cmd, VkPipelineBindPoint bp, uint64_t lo,
                     uint64_t hi, uint64_t src_va, bool *src_st, struct pons_touch_hit *hit)
{
   struct tu_descriptor_state *ds = &cmd->descriptors[bp];
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   const uint32_t raw = bp == VK_PIPELINE_BIND_POINT_GRAPHICS ? cmd->pons_c2.fuse_raw
                                                              : (cmd->pons_csf.fuse_raw | cmd->pons_sb.fuse_raw);
   const uint32_t dbuf =   /* PONS v129c */
      cmd->pons_c2.dbuf_mask[bp == VK_PIPELINE_BIND_POINT_GRAPHICS ? 0 : 1];
   unsigned hits = 0, scanned = 0;
   auto note = [&](uint8_t kind, unsigned s, uint32_t b, uint32_t e, uint64_t va,
                   const char *type, uint32_t *d) {
      if (!hit || hit->kind)
         return;
      hit->kind = kind;
      hit->set = (uint8_t) s;
      hit->binding = (uint16_t) b;
      hit->elem = e;
      hit->va = va;
      hit->type = type;
      hit->hw = hit->w = hit->h = 0;
      if (d) {
         hit->hw = (uint32_t) tu_desc_get_format<CHIP>(d);
         tu_desc_get_dim<CHIP>(d, &hit->w, &hit->h);
      }
   };
   for (unsigned s = 0; s < ds->max_sets_bound && s < MAX_SETS; s++) {
      if (raw & (1u << s))
         continue;   /* PONS v129b: a fusion region's raw-bound producer set */
      const struct tu_descriptor_set *set = ds->sets[s];
      /* PONS v129c: unreadable = bound through a descriptor buffer in this
       * recording, or a set without CPU view.  sets[s] == NULL otherwise
       * means not bound in this recording: tu_reset_cmd_buffer keeps
       * set_iova[] (stale iova of an earlier recording; v129b counted it as
       * a read, e.g. below a fusion region's raised max_sets_bound). */
      if ((dbuf & (1u << s)) || (set && (!set->layout || !set->mapped_ptr))) {
         if (ds->set_iova[s] & ~0x3full) {
            hits++;   /* bound but not readable here (descriptor buffer?) */
            note(2, s, 0, 0, ds->set_iova[s] & ~0x3full, "set", NULL);
         }
         continue;
      }
      if (!set)
         continue;
      const struct tu_descriptor_set_layout *L = set->layout;
      for (uint32_t b = 0; b < L->binding_count; b++) {
         const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
         if (B->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            hits++;   /* could hold anything */
            note(3, s, b, 0, 0, "MUT", NULL);
            continue;
         }
         if (B->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
             B->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             B->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
             B->type != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
            continue;
         for (uint32_t e = 0; e < B->array_size; e++) {
            const uint32_t off = B->offset + e * B->size;
            if (off % desc_bytes || off + desc_bytes > set->size)
               break;
            if (++scanned > 4096) {
               note(4, s, b, e, 0, "-", NULL);
               return hits + 1;
            }
            uint32_t *d = set->mapped_ptr + off / 4;
            const uint64_t va = tu_desc_get_addr<CHIP>(d);
            if (va >= lo && va < hi) {
               hits++;
               note(1, s, b, e, va, pons_rt_dtype(B->type), d);
            }
            if (src_st && B->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && va == src_va)
               *src_st = true;
         }
      }
   }
   return hits;
}

/* PONS v129c: "<what> (reader: ...)" into b */
static void
pons_touch_hit_str(char *b, size_t bn, const char *what, const void *sec,
                   const struct pons_touch_hit *h)
{
   size_t n = (size_t) snprintf(b, bn, "%s", what);
   if (!h || !h->kind || n >= bn)
      return;
   char who[48] = "";
   if (sec)
      snprintf(who, sizeof(who), "secondary %p ", sec);
   n += (size_t) snprintf(b + n, bn - n, " (reader: %sdraw #%u %s (blake3 %s)%s: ", who,
                          h->draw, h->fs, h->blake3, h->region ? " in a fusion region" : "");
   if (n >= bn)
      return;
   if (h->kind == 1)
      n += (size_t) snprintf(b + n, bn - n, "s%u.b%u[%u] %s va 0x%llx (hw fmt %u, %ux%u)",
                             h->set, h->binding, h->elem, h->type ? h->type : "?",
                             (unsigned long long) h->va, h->hw, h->w, h->h);
   else if (h->kind == 2)
      n += (size_t) snprintf(b + n, bn - n, "set %u bound by iova 0x%llx is not "
                             "CPU-readable (counted as a read)", h->set,
                             (unsigned long long) h->va);
   else if (h->kind == 3)
      n += (size_t) snprintf(b + n, bn - n, "s%u.b%u is MUTABLE (counted as a read)",
                             h->set, h->binding);
   else
      n += (size_t) snprintf(b + n, bn - n, "more than 4096 image descriptors bound");
   if (n < bn)
      snprintf(b + n, bn - n, ")");
}

static void pons_c2h_hit_ctx(const struct tu_cmd_buffer *cmd, mesa_shader_stage st,
                             struct pons_touch_hit *h);

/* the v128 interface (C4) */
template <chip CHIP>
static unsigned
pons_c4_sets_touch(struct tu_cmd_buffer *cmd, VkPipelineBindPoint bp, uint64_t lo,
                   uint64_t hi, uint64_t src_va, bool *src_st)
{
   return pons_fuse_sets_touch<CHIP>(cmd, bp, lo, hi, src_va, src_st, NULL);
}

/* Primary: the copy's fate is sealed (end of the command buffer, the next
 * copy, or another write of its RT). */
static void
pons_c4_finalize(struct tu_cmd_buffer *cmd, const char *at)
{
   if (!cmd->pons_c4.armed || cmd->pons_c4.decided)
      return;
   cmd->pons_c4.decided = true;
   const int mode = pons_c4_mode();
   const char *why = NULL;
   if (mode != 2)
      why = mode == 1 ? "mode 1 (safe): copy kept" : "G2 mode: original path";
   else if (cmd->pons_c4.nplain)
      why = cmd->pons_c4.why ? cmd->pons_c4.why : "the copy RT was read without redirect";
   else if (cmd->pons_c4.unsafe)
      why = cmd->pons_c4.why ? cmd->pons_c4.why : "unknown command after the copy";
   else if (!cmd->pons_c4.nfused)
      why = "no reader was redirected";
   const bool skip = why == NULL;
   if (skip)
      *cmd->pons_c4.copy_val = 0;   /* skip the copy draw */
   uint64_t sk, kp;
   {
      std::lock_guard<std::mutex> g(s_c4a.mtx);
      if (skip)
         s_c4a.skipped++;
      else
         s_c4a.kept++;
      sk = s_c4a.skipped;
      kp = s_c4a.kept;
      if (s_c4a.seq == cmd->pons_c4.seq)
         s_c4a.valid = false;
   }
   if (cmd->pons_c4.g2_reader_sample) {
      pons_c4_g2_drop(cmd->pons_c4.g2_reader_sample,
                      "no reader pass with 1 x B10G11R11 WxH RT after the copy");
      cmd->pons_c4.g2_reader_sample = 0;
   }
   if (pons_c4_log_on())
      fprintf(stderr, "[TU_FUSE_COPY] copy#%llu %s%s at %s: readers fused=%u orig/other=%u%s%s "
              "(skipped=%llu kept=%llu)\n", (unsigned long long) cmd->pons_c4.seq,
              skip ? "SKIPPED (v2)" : "KEPT: ", skip ? "" : why, at,
              cmd->pons_c4.nfused, cmd->pons_c4.nplain,
              cmd->pons_c4.unsafe_tag ? ", unknown op " : "",
              cmd->pons_c4.unsafe_tag ? cmd->pons_c4.unsafe_tag : "",
              (unsigned long long) sk, (unsigned long long) kp);
}

static void
pons_c4_note(struct tu_cmd_buffer *cmd, bool plain, const char *why)
{
   if (plain)
      cmd->pons_c4.nplain++;
   else
      cmd->pons_c4.unsafe = true;
   if (!cmd->pons_c4.why)
      cmd->pons_c4.why = why;
}

/* Primary, render pass instance begins: note its shape (for a copy secondary
 * executed in it); while armed, check its attachments against the copy RT
 * and the copy source. */
static void
pons_c4_on_begin_rendering(struct tu_cmd_buffer *cmd, const VkRenderingInfo *ri)
{
   if (cmd->pons_c4.force)
      return;
   const char *why = NULL;
   uint32_t w = 0, h = 0;
   uint64_t va = 0, lo = 0, hi = 0;
   if (!(ri->flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) ||
       (ri->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
      why = "render pass flags";
   else if (ri->colorAttachmentCount != 1 || ri->layerCount != 1 || ri->viewMask)
      why = "render pass attachment count / layers";
   else if ((ri->pDepthAttachment && ri->pDepthAttachment->imageView) ||
            (ri->pStencilAttachment && ri->pStencilAttachment->imageView))
      why = "render pass has depth/stencil";
   else {
      const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[0];
      VK_FROM_HANDLE(tu_image_view, iv, a->imageView);
      if (!iv || iv->vk.format != VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
          iv->image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
          a->resolveMode != VK_RESOLVE_MODE_NONE) {
         why = "colour attachment is not B10G11R11 1x";
      } else {
         w = iv->vk.extent.width;
         h = iv->vk.extent.height;
         va = iv->view.base_addr;
         pons_c4_img_range(iv->image, &lo, &hi);
         if (ri->renderArea.offset.x || ri->renderArea.offset.y ||
             ri->renderArea.extent.width != w || ri->renderArea.extent.height != h)
            why = "render area is not the whole attachment";
      }
   }
   cmd->pons_c4.cur_why = why;
   cmd->pons_c4.cur_w = w;
   cmd->pons_c4.cur_h = h;
   cmd->pons_c4.cur_va = va;
   cmd->pons_c4.cur_lo = lo;
   cmd->pons_c4.cur_hi = hi;
   cmd->pons_c4.cur_r11 = false;
   if (!cmd->pons_c4.armed || cmd->pons_c4.decided)
      return;
   bool r11 = false, r0 = false;
   auto chk = [&](VkImageView v) {
      VK_FROM_HANDLE(tu_image_view, iv, v);
      if (!iv || !iv->image)
         return;
      uint64_t a, b;
      pons_c4_img_range(iv->image, &a, &b);
      if (pons_c4_overlap(a, b, cmd->pons_c4.dst_lo, cmd->pons_c4.dst_hi))
         r11 = true;
      if (cmd->pons_c4.src_va >= a && cmd->pons_c4.src_va < b)
         r0 = true;
   };
   for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
      chk(ri->pColorAttachments[i].imageView);
      chk(ri->pColorAttachments[i].resolveImageView);
   }
   if (ri->pDepthAttachment) {
      chk(ri->pDepthAttachment->imageView);
      chk(ri->pDepthAttachment->resolveImageView);
   }
   if (ri->pStencilAttachment) {
      chk(ri->pStencilAttachment->imageView);
      chk(ri->pStencilAttachment->resolveImageView);
   }
   if (r0 && !cmd->pons_c4.r0_dirty) {
      cmd->pons_c4.r0_dirty = true;
      if (pons_c4_log_on())
         fprintf(stderr, "[TU_FUSE_COPY] copy#%llu: a render pass writes the copy source; "
                 "later readers keep the original path\n",
                 (unsigned long long) cmd->pons_c4.seq);
   }
   /* settled at the pass's vkCmdExecuteCommands (a new copy) or its end */
   cmd->pons_c4.cur_r11 = r11;
}

/* Primary, render pass instance ended (after it was emitted) */
static void
pons_c4_on_end_rendering(struct tu_cmd_buffer *cmd)
{
   if (cmd->pons_c4.force || !cmd->pons_c4.cur_r11)
      return;
   cmd->pons_c4.cur_r11 = false;
   if (cmd->pons_c4.armed && !cmd->pons_c4.decided) {
      pons_c4_note(cmd, false, "another render pass writes the copy RT");
      pons_c4_finalize(cmd, "copy RT rewrite");
   }
}

/* Executing the copy secondary: seal the previous copy, arm this one. */
static void
pons_c4_exec_copy(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec, uint32_t count)
{
   const bool prim = cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   const uint32_t mask = (1u << PONS_C4_PRED_COPY) | (1u << PONS_C4_PRED_PROBE);
   if (cmd->pons_c4.force) {
      tu7_set_pred_mask(&cmd->draw_cs, mask,
                        cmd->pons_c4.force == 3 ? (1u << PONS_C4_PRED_PROBE)
                                                : (1u << PONS_C4_PRED_COPY));
      return;
   }
   if (prim && cmd->pons_c4.armed && !cmd->pons_c4.decided)
      pons_c4_finalize(cmd, "next copy");
   const char *why = NULL;
   if (!prim)
      why = "nested secondary";
   else if (cmd->pons_c4.cur_why)
      why = cmd->pons_c4.cur_why;
   else if (cmd->pons_c4.cur_w != sec->pons_c4.copy_w ||
            cmd->pons_c4.cur_h != sec->pons_c4.copy_h)
      why = "copy pass extent != its viewport";
   else if (count != 1)
      why = "more than one secondary in the copy pass";
   else if (sec->state.rp.drawcall_count != (sec->pons_c4.has_probe ? 2u : 1u))
      why = "copy secondary holds other draws";
   else if (cmd->lpac_active && !cmd->lpac_sealed)
      why = "v119 LPAC prefix still open";
   else if (sec->pons_c4.src_va >= cmd->pons_c4.cur_lo &&
            sec->pons_c4.src_va < cmd->pons_c4.cur_hi)
      why = "copy source is in the RT image";
   tu7_set_pred_mask(&cmd->draw_cs, mask, 1u << PONS_C4_PRED_COPY);
   uint32_t *val = cmd->draw_cs.cur - 1;   /* host-patchable until submit */
   if (!prim)
      return;
   cmd->pons_c4.armed = false;
   cmd->pons_c4.cur_r11 = false;
   if (pons_c4_mode() == 9)
      pons_c4_g2_poll(cmd->device);
   uint64_t seq;
   {
      std::lock_guard<std::mutex> g(s_c4a.mtx);
      seq = ++s_c4a.next_seq;
      if (!why) {
         s_c4a.valid = true;
         s_c4a.seq = seq;
         s_c4a.dst_va = cmd->pons_c4.cur_va;
         s_c4a.dst_lo = cmd->pons_c4.cur_lo;
         s_c4a.dst_hi = cmd->pons_c4.cur_hi;
         s_c4a.src_va = sec->pons_c4.src_va;
         memcpy(s_c4a.src_desc, sec->pons_c4.src_desc, sizeof(s_c4a.src_desc));
         s_c4a.W = cmd->pons_c4.cur_w;
         s_c4a.H = cmd->pons_c4.cur_h;
      } else {
         s_c4a.valid = false;
      }
   }
   if (why) {
      if (pons_c4_log_on())
         fprintf(stderr, "[TU_FUSE_COPY] copy#%llu NOT ARMED: %s\n",
                 (unsigned long long) seq, why);
      return;
   }
   cmd->pons_c4.armed = true;
   cmd->pons_c4.decided = false;
   cmd->pons_c4.r0_dirty = false;
   cmd->pons_c4.unsafe = false;
   cmd->pons_c4.unsafe_tag = NULL;
   cmd->pons_c4.why = NULL;
   cmd->pons_c4.nfused = 0;
   cmd->pons_c4.nplain = 0;
   cmd->pons_c4.seq = seq;
   cmd->pons_c4.copy_val = val;
   cmd->pons_c4.dst_va = cmd->pons_c4.cur_va;
   cmd->pons_c4.dst_lo = cmd->pons_c4.cur_lo;
   cmd->pons_c4.dst_hi = cmd->pons_c4.cur_hi;
   cmd->pons_c4.src_va = sec->pons_c4.src_va;
   cmd->pons_c4.W = cmd->pons_c4.cur_w;
   cmd->pons_c4.H = cmd->pons_c4.cur_h;
   cmd->pons_c4.g2_reader_sample = 0;
   if (pons_c4_mode() == 9) {
      uint32_t sample;
      unsigned kind;
      if (pons_c4_g2_want(&sample, &kind, sec->pons_c4.has_probe)) {
         if (kind == 1) {
            cmd->pons_c4.g2_sec = sec;
            cmd->pons_c4.g2_sample = sample;
            cmd->pons_c4.g2_kind = 1;
         } else {
            cmd->pons_c4.g2_reader_sample = sample;
         }
      }
   }
   if (pons_c4_log_on())
      fprintf(stderr, "[TU_FUSE_COPY] copy#%llu armed (rt 0x%llx %ux%u, src 0x%llx%s)\n",
              (unsigned long long) seq, (unsigned long long) cmd->pons_c4.dst_va,
              cmd->pons_c4.W, cmd->pons_c4.H, (unsigned long long) cmd->pons_c4.src_va,
              sec->pons_c4.has_probe ? ", G2 probe region" : "");
}

/* Executing a reader secondary: ORIG or FUSED */
static void
pons_c4_exec_reader(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec, uint32_t count)
{
   const uint32_t mask = (1u << PONS_C4_PRED_ORIG) | (1u << PONS_C4_PRED_FUSED);
   unsigned sel = PONS_C4_PRED_ORIG;
   if (cmd->pons_c4.force) {
      sel = cmd->pons_c4.force == 2 ? PONS_C4_PRED_FUSED : PONS_C4_PRED_ORIG;
   } else if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY && cmd->pons_c4.armed &&
              !cmd->pons_c4.decided) {
      const char *why = NULL;
      if (cmd->pons_c4.cur_r11)
         why = "the reader pass writes the copy RT";
      else if (sec->pons_c4.claim_seq != cmd->pons_c4.seq)
         why = "reader secondary recorded against another copy";
      else if (count != 1)
         why = "more than one secondary in the reader pass";
      else if (sec->state.rp.drawcall_count != 2)
         why = "reader secondary holds other draws";
      else if (sec->pons_c4.n_plain || sec->pons_c4.n_unscanned || sec->pons_c4.scan_mixed) {
         why = "reader secondary holds other draws";
         if (!cmd->pons_c4.why) {   /* PONS v129c: name the reader */
            pons_touch_hit_str(cmd->pons_c4.why_buf, sizeof(cmd->pons_c4.why_buf),
                               sec->pons_c4.n_plain
                                  ? "reader secondary holds another draw that reads the copy RT"
                                  : "reader secondary holds draws not scanned against the copy",
                               sec, &sec->pons_c4.plain_hit);
            why = cmd->pons_c4.why_buf;
         }
      }
      else if (cmd->pons_c4.r0_dirty)
         why = "the copy source was written after the copy";
      else if (pons_c4_mode() == 9) {
         why = "G2 mode: original path";
         if (cmd->pons_c4.g2_reader_sample && !cmd->pons_c4.g2_sec &&
             !cmd->pons_c4.cur_why && cmd->pons_c4.cur_w == cmd->pons_c4.W &&
             cmd->pons_c4.cur_h == cmd->pons_c4.H) {
            cmd->pons_c4.g2_sec = sec;
            cmd->pons_c4.g2_sample = cmd->pons_c4.g2_reader_sample;
            cmd->pons_c4.g2_kind = 2;
            cmd->pons_c4.g2_reader_sample = 0;
            why = "G2 mode: original path + orig/fused scratch renders";
         }
      } else {
         sel = PONS_C4_PRED_FUSED;
      }
      if (sel == PONS_C4_PRED_FUSED)
         cmd->pons_c4.nfused++;
      else
         pons_c4_note(cmd, true, why);
      if (pons_c4_log_on())
         fprintf(stderr, "[TU_FUSE_COPY] copy#%llu reader %s%s%s (set %u desc %u)\n",
                 (unsigned long long) cmd->pons_c4.seq,
                 sel == PONS_C4_PRED_FUSED ? "FUSED (reads the copy source)" : "ORIG",
                 why ? ": " : "", why ? why : "", sec->pons_c4.rd_set,
                 sec->pons_c4.rd_desc);
   }
   tu7_set_pred_mask(&cmd->draw_cs, mask, 1u << sel);
}

/* Primary (or secondary), before a secondary is added: predicates for C4
 * regions; while armed, account for what the secondary reads. */
static void
pons_c4_on_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec, uint32_t count)
{
   const bool watch = cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
                      cmd->pons_c4.armed && !cmd->pons_c4.decided && !cmd->pons_c4.force;
   if (!(sec->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
      if (watch)
         pons_c4_note(cmd, false, "a non-render-pass secondary was executed after the copy");
      return;
   }
   if (sec->pons_c4.has_copy) {
      pons_c4_exec_copy(cmd, sec, count);
      return;
   }
   if (watch && cmd->pons_c4.cur_r11) {
      cmd->pons_c4.cur_r11 = false;
      pons_c4_note(cmd, false, "another render pass writes the copy RT");
      pons_c4_finalize(cmd, "copy RT rewrite");
   }
   if (sec->pons_c4.has_reader) {
      pons_c4_exec_reader(cmd, sec, count);
      return;
   }
   if (!watch)
      return;
   if (sec->pons_c4.n_plain && sec->pons_c4.scan_seq == cmd->pons_c4.seq) {
      const char *w = "a draw outside a redirectable reader reads the copy RT";
      if (!cmd->pons_c4.why) {   /* PONS v129c: name the reader */
         pons_touch_hit_str(cmd->pons_c4.why_buf, sizeof(cmd->pons_c4.why_buf), w, sec,
                            &sec->pons_c4.plain_hit);
         w = cmd->pons_c4.why_buf;
      }
      pons_c4_note(cmd, true, w);
   }
   else if (sec->state.rp.drawcall_count &&
            (sec->pons_c4.n_unscanned || sec->pons_c4.scan_mixed ||
             sec->pons_c4.scan_seq != cmd->pons_c4.seq))
      pons_c4_note(cmd, true, "a secondary recorded before the copy was armed");
}

/* pons_lpac_trace hook: every traced command while armed. */
void
pons_c4_on_op(struct tu_cmd_buffer *cmd, const char *t)
{
   if (!cmd->pons_c4.armed || cmd->pons_c4.decided || cmd->pons_c4.force || !t)
      return;
   if (t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' || !strcmp(t, "TS") ||
       !strcmp(t, "RP") || !strcmp(t, "c") || !strcmp(t, "C") ||
       !strcmp(t, "tu_CmdExecuteCommands") ||
       !strcmp(t, "tu_CmdBeginQueryIndexedEXT") || !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
       !strcmp(t, "tu_CmdResetQueryPool") || !strcmp(t, "tu_CmdCopyQueryPoolResults") ||
       !strcmp(t, "tu_CmdSetEvent2") || !strcmp(t, "tu_CmdResetEvent2") ||
       !strcmp(t, "tu_CmdWaitEvents2") || !strcmp(t, "tu_CmdWriteBufferMarker2AMD") ||
       !strcmp(t, "tu_CmdCopyBuffer2") || !strcmp(t, "tu_CmdUpdateBuffer") ||
       !strcmp(t, "tu_cmd_fill_buffer") || !strcmp(t, "tu_CmdFillBuffer"))
      return;   /* no image access */
   if (!strcmp(t, "tu_CmdBlitImage2") || !strcmp(t, "tu_CmdCopyBufferToImage2") ||
       !strcmp(t, "tu_CmdCopyImageToBuffer2") || !strcmp(t, "tu_CmdCopyImage2") ||
       !strcmp(t, "tu_CmdResolveImage2") || !strcmp(t, "tu_CmdClearColorImage") ||
       !strcmp(t, "tu_CmdClearDepthStencilImage"))
      return;   /* checked with its images: pons_c4_on_xfer */
   if (!strcmp(t, "d") || !strcmp(t, "D") || !strcmp(t, "di")) {
      bool st = false;
      if (TU_CALLX(cmd->device, pons_c4_sets_touch)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                     cmd->pons_c4.dst_lo, cmd->pons_c4.dst_hi,
                                                     cmd->pons_c4.src_va, &st))
         pons_c4_note(cmd, true, "a dispatch reads the copy RT");
      if (st)
         cmd->pons_c4.r0_dirty = true;
      return;
   }
   if (!cmd->pons_c4.unsafe_tag)
      cmd->pons_c4.unsafe_tag = t;
   pons_c4_note(cmd, false, "unknown command after the copy");
}

/* pons_rt_xfer hook (tu_clear_blit.cc): image transfers while armed. */
void
pons_c4_on_xfer(struct tu_cmd_buffer *cmd, const struct tu_image *src,
                const struct tu_image *dst)
{
   if (!cmd->pons_c4.armed || cmd->pons_c4.decided || cmd->pons_c4.force)
      return;
   uint64_t lo, hi;
   if (src) {
      pons_c4_img_range(src, &lo, &hi);
      if (pons_c4_overlap(lo, hi, cmd->pons_c4.dst_lo, cmd->pons_c4.dst_hi))
         pons_c4_note(cmd, true, "a transfer reads the copy RT");
   }
   if (dst) {
      pons_c4_img_range(dst, &lo, &hi);
      if (pons_c4_overlap(lo, hi, cmd->pons_c4.dst_lo, cmd->pons_c4.dst_hi))
         pons_c4_note(cmd, false, "a transfer writes the copy RT");
      if (cmd->pons_c4.src_va >= lo && cmd->pons_c4.src_va < hi)
         cmd->pons_c4.r0_dirty = true;
   }
}

static void
pons_c4_on_end_cmdbuf(struct tu_cmd_buffer *cmd)
{
   pons_c4_finalize(cmd, "end of command buffer");
   cmd->pons_c4.armed = false;
}

/* every draw outside C4 regions (tu6_draw_common), primary or secondary:
 * does it read the armed copy's RT? */
template <chip CHIP>
static void
pons_c4_scan_draw(struct tu_cmd_buffer *cmd)
{
   uint64_t seq = 0, lo = 0, hi = 0;
   {
      std::lock_guard<std::mutex> g(s_c4a.mtx);
      if (s_c4a.valid) {
         seq = s_c4a.seq;
         lo = s_c4a.dst_lo;
         hi = s_c4a.dst_hi;
      }
   }
   if (!seq) {
      cmd->pons_c4.n_unscanned++;
      return;
   }
   if (cmd->pons_c4.scan_seq && cmd->pons_c4.scan_seq != seq)
      cmd->pons_c4.scan_mixed = true;
   cmd->pons_c4.scan_seq = seq;
   struct pons_touch_hit h = {};   /* PONS v129c: + where, for the KEPT log */
   if (!pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lo, hi, 0, NULL, &h))
      return;
   pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      if (!cmd->pons_c4.n_plain++)
         cmd->pons_c4.plain_hit = h;
   } else if (cmd->pons_c4.armed && !cmd->pons_c4.decided && cmd->pons_c4.seq == seq) {
      const char *w = "a primary draw reads the copy RT";
      if (!cmd->pons_c4.why) {
         pons_touch_hit_str(cmd->pons_c4.why_buf, sizeof(cmd->pons_c4.why_buf), w, NULL, &h);
         w = cmd->pons_c4.why_buf;
      }
      pons_c4_note(cmd, true, w);
   }
}
/* ==== end PONS v128 C4 (common) =========================================== */

/* ==== PONS v129 C2h: readers of a skipped C2 producer RT (common) ==========
 *  - draws in the primary: checked directly against the skip slot;
 *  - draws in secondaries (which cannot see the primary): scanned, as C4's
 *    reader scan does (pons_c4_sets_touch), against the watched producer RT
 *    (s_c2a.watch_*) and counted; the primary checks the counts when it
 *    executes the secondary.  A draw recorded while nothing was watched, a
 *    nested execute or a non-render-pass secondary counts as a reader;
 *  - dispatches (compute sets), render passes ("RP": attachments, legacy
 *    render passes too) and commands this does not model: pons_c2h_on_op;
 *  - transfer sources: pons_c2h_on_xfer. */
/* PONS v129b: the draw / dispatch being recorded (FS or CS name, blake3) */
static void
pons_c2h_hit_ctx(const struct tu_cmd_buffer *cmd, mesa_shader_stage st,
                 struct pons_touch_hit *h)
{
   const struct tu_shader *sh = cmd->state.shaders[st];
   const struct ir3_shader_variant *v = sh ? sh->variant : NULL;
   snprintf(h->fs, sizeof(h->fs), "%s", v && v->name && v->name[0] ? v->name : "?");
   snprintf(h->blake3, sizeof(h->blake3), "%.12s", v ? v->blake3_str : "?");
   h->draw = cmd->state.rp.drawcall_count;
   h->region = cmd->pons_c2.fuse_raw != 0 ||
               (st == MESA_SHADER_FRAGMENT && cmd->pons_gfx_pipeline &&
                cmd->state.program != &cmd->pons_gfx_pipeline->program);
}

/* PONS v129b: the RESTORED reason with the reader's details (primary cmd) */
static const char *
pons_c2h_why(const struct tu_cmd_buffer *cmd, const char *what, const void *sec,
             const struct pons_touch_hit *h)
{
   static __thread char s_m[704];
   size_t n = (size_t) snprintf(s_m, sizeof(s_m), "%s", what);
   if (!h || !h->kind || n >= sizeof(s_m))
      return s_m;
   char who[48] = "";
   if (sec)
      snprintf(who, sizeof(who), "secondary %p ", sec);
   n += (size_t) snprintf(s_m + n, sizeof(s_m) - n, "; reader: %sdraw #%u %s (blake3 %s)%s: ",
                          who, h->draw, h->fs, h->blake3,
                          h->region ? " in a fusion region" : "");
   if (n >= sizeof(s_m))
      return s_m;
   if (h->kind == 1)
      n += (size_t) snprintf(s_m + n, sizeof(s_m) - n,
                             "s%u.b%u[%u] %s va 0x%llx (hw fmt %u, %ux%u)", h->set,
                             h->binding, h->elem, h->type ? h->type : "?",
                             (unsigned long long) h->va, h->hw, h->w, h->h);
   else if (h->kind == 2)
      n += (size_t) snprintf(s_m + n, sizeof(s_m) - n,
                             "set %u bound by iova 0x%llx is not CPU-readable (counted as a read)",
                             h->set, (unsigned long long) h->va);
   else if (h->kind == 3)
      n += (size_t) snprintf(s_m + n, sizeof(s_m) - n,
                             "s%u.b%u is MUTABLE (counted as a read)", h->set, h->binding);
   else
      n += (size_t) snprintf(s_m + n, sizeof(s_m) - n,
                             "more than 4096 image descriptors bound (counted as a read)");
   if (n < sizeof(s_m))
      snprintf(s_m + n, sizeof(s_m) - n, "; skipped RT: img 0x%llx..0x%llx %ux%u B10G11R11",
               (unsigned long long) cmd->pons_c2.skip_lo,
               (unsigned long long) cmd->pons_c2.skip_hi, cmd->pons_c2.skip_w,
               cmd->pons_c2.skip_h);
   return s_m;
}

template <chip CHIP>
static void
pons_c2h_scan_draw(struct tu_cmd_buffer *cmd)
{
   struct pons_touch_hit h = {};   /* PONS v129b: + where */
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      if (cmd->pons_c2.skip_on &&
          pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     cmd->pons_c2.skip_lo, cmd->pons_c2.skip_hi, 0, NULL,
                                     &h)) {
         pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
         pons_c2h_restore(cmd, pons_c2h_why(cmd, "a draw in the primary reads the skipped "
                                                 "producer RT", NULL, &h));
      }
      if (cmd->pons_c2.skip_on && cmd->pons_c2b.skip_on &&   /* PONS v130 C2b */
          pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     cmd->pons_c2b.skip_lo, cmd->pons_c2b.skip_hi, 0, NULL,
                                     &h)) {
         pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
         pons_c2h_restore(cmd, pons_c2h_why(cmd, "a draw in the primary reads the skipped "
                                                 "MB#2 RT", NULL, &h));
      }
      return;
   }
   if (!cmd->pons_c2.sk_first[0]) {   /* PONS v129b: names the secondary in the logs */
      struct pons_touch_hit f = {};
      pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &f);
      snprintf(cmd->pons_c2.sk_first, sizeof(cmd->pons_c2.sk_first), "%s (blake3 %s)", f.fs,
               f.blake3);
   }
   uint64_t seq, lo, hi, lo2, hi2;
   {
      std::lock_guard<std::mutex> g(s_c2a.mtx);
      seq = s_c2a.watch_seq;
      lo = s_c2a.watch_lo;
      hi = s_c2a.watch_hi;
      lo2 = s_c2a.watch_lo2;   /* PONS v130 C2b */
      hi2 = s_c2a.watch_hi2;
   }
   if (!seq) {
      cmd->pons_c2.sk_unscanned++;
      return;
   }
   if (cmd->pons_c2.sk_seq && cmd->pons_c2.sk_seq != seq)
      cmd->pons_c2.sk_mixed = true;
   cmd->pons_c2.sk_seq = seq;
   if (pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lo, hi, 0, NULL, &h)) {
      if (!cmd->pons_c2.sk_hit.kind) {   /* PONS v129b: the first one, for the log */
         pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
         cmd->pons_c2.sk_hit = h;
      }
      cmd->pons_c2.sk_hits++;
   }
   if (hi2 && pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lo2, hi2, 0,
                                         NULL, NULL))
      cmd->pons_c2b.sk_hits++;   /* PONS v130 C2b: the MB#2 RT */
}

/* vkCmdExecuteCommands, before pons_c2_on_exec (so the consumer whose
 * decision sets the slot is not checked against it). */
static void
pons_c2h_on_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      cmd->pons_c2.sk_unscanned++;   /* nested: sec's counts do not reach a primary */
      return;
   }
   if (!cmd->pons_c2.skip_on || cmd->pons_c2.force)
      return;
   const uint64_t n = cmd->pons_c2.skip_seq;
   const char *why = NULL;
   const struct pons_touch_hit *h = NULL;   /* PONS v129b: the reader, for the log */
   static __thread char s_u[256];
   if (!(sec->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
      snprintf(s_u, sizeof(s_u), "a non-render-pass secondary was executed after the consumer "
               "(secondary %p, first draw %s)", (void *) sec,
               sec->pons_c2.sk_first[0] ? sec->pons_c2.sk_first : "-");
      why = s_u;
   } else if (sec->pons_c2.plain_seq == n) {
      why = sec->pons_c2.plain_claimed
               ? "a second consumer secondary samples the skipped producer RT "
                 "(plain draw: armed producer already claimed)"
               : "a consumer draw kept plain samples the skipped producer RT";
      h = &sec->pons_c2.sk_hit;
   } else if (sec->pons_c2.sk_hits && sec->pons_c2.sk_seq == n && !sec->pons_c2.sk_mixed) {
      why = "a draw in a later secondary reads the skipped producer RT";
      h = &sec->pons_c2.sk_hit;
   } else if (cmd->pons_c2b.skip_on && sec->pons_c2.sk_seq == n && !sec->pons_c2.sk_mixed &&
              (sec->pons_c2b.sk_hits || sec->pons_c2b.plain_seq == n)) {
      why = "a draw in a later secondary reads the skipped MB#2 RT";   /* PONS v130 C2b */
   } else if (sec->pons_c2.sk_unscanned || sec->pons_c2.sk_mixed ||
              (sec->state.rp.drawcall_count && sec->pons_c2.sk_seq != n)) {
      snprintf(s_u, sizeof(s_u), "a secondary with draws not scanned against the skipped "
               "producer RT (secondary %p, first draw %s: draws=%u unscanned=%u mixed=%u, "
               "scanned against bloom#%llu)", (void *) sec,
               sec->pons_c2.sk_first[0] ? sec->pons_c2.sk_first : "-",
               sec->state.rp.drawcall_count, sec->pons_c2.sk_unscanned,
               (unsigned) sec->pons_c2.sk_mixed, (unsigned long long) sec->pons_c2.sk_seq);
      why = s_u;
   }
   if (why)
      pons_c2h_restore(cmd, h ? pons_c2h_why(cmd, why, sec, h) : why);
}

/* pons_lpac_trace hook while the slot is active */
void
pons_c2h_on_op(struct tu_cmd_buffer *cmd, const char *t)
{
   if (!cmd->pons_c2.skip_on || !t)
      return;
   if (!strcmp(t, "RP")) {   /* a render pass is emitted: its attachments */
      const struct tu_render_pass *pass = cmd->state.pass;
      for (uint32_t a = 0; pass && cmd->state.attachments && a < pass->attachment_count; a++) {
         const struct tu_image_view *iv = cmd->state.attachments[a];
         if (iv && iv->image && ((iv->image->iova < cmd->pons_c2.skip_hi &&
             cmd->pons_c2.skip_lo < iv->image->iova + iv->image->total_size) ||
             (cmd->pons_c2b.skip_on &&   /* PONS v130 C2b: or the skipped MB#2 RT */
              iv->image->iova < cmd->pons_c2b.skip_hi &&
              cmd->pons_c2b.skip_lo < iv->image->iova + iv->image->total_size))) {
            pons_c2h_restore(cmd, "a render pass uses the skipped producer RT as an attachment");
            return;
         }
      }
      return;
   }
   if (t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' || !strcmp(t, "TS") ||
       !strcmp(t, "c") || !strcmp(t, "C") || !strcmp(t, "tu_CmdExecuteCommands") ||
       !strcmp(t, "tu_CmdBeginQueryIndexedEXT") || !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
       !strcmp(t, "tu_CmdResetQueryPool") || !strcmp(t, "tu_CmdCopyQueryPoolResults") ||
       !strcmp(t, "tu_CmdSetEvent2") || !strcmp(t, "tu_CmdResetEvent2") ||
       !strcmp(t, "tu_CmdWaitEvents2") || !strcmp(t, "tu_CmdWriteBufferMarker2AMD") ||
       !strcmp(t, "tu_CmdCopyBuffer2") || !strcmp(t, "tu_CmdUpdateBuffer") ||
       !strcmp(t, "tu_cmd_fill_buffer") || !strcmp(t, "tu_CmdFillBuffer") ||
       !strcmp(t, "tu_CmdBeginConditionalRenderingEXT"))
      return;   /* no image read (secondaries: pons_c2h_on_exec) */
   if (!strcmp(t, "tu_CmdBlitImage2") || !strcmp(t, "tu_CmdCopyBufferToImage2") ||
       !strcmp(t, "tu_CmdCopyImageToBuffer2") || !strcmp(t, "tu_CmdCopyImage2") ||
       !strcmp(t, "tu_CmdResolveImage2") || !strcmp(t, "tu_CmdClearColorImage") ||
       !strcmp(t, "tu_CmdClearDepthStencilImage"))
      return;   /* checked with its images: pons_c2h_on_xfer */
   if (!strcmp(t, "d") || !strcmp(t, "D") || !strcmp(t, "di")) {
      struct pons_touch_hit h = {};   /* PONS v129b: + where */
      if (TU_CALLX(cmd->device, pons_fuse_sets_touch)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                       cmd->pons_c2.skip_lo,
                                                       cmd->pons_c2.skip_hi, 0, NULL, &h)) {
         pons_c2h_hit_ctx(cmd, MESA_SHADER_COMPUTE, &h);
         pons_c2h_restore(cmd, pons_c2h_why(cmd, "a dispatch reads the skipped producer RT",
                                            NULL, &h));
      }
      if (cmd->pons_c2.skip_on && cmd->pons_c2b.skip_on &&   /* PONS v130 C2b */
          TU_CALLX(cmd->device, pons_fuse_sets_touch)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                       cmd->pons_c2b.skip_lo,
                                                       cmd->pons_c2b.skip_hi, 0, NULL, &h)) {
         pons_c2h_hit_ctx(cmd, MESA_SHADER_COMPUTE, &h);
         pons_c2h_restore(cmd, pons_c2h_why(cmd, "a dispatch reads the skipped MB#2 RT",
                                            NULL, &h));
      }
      return;
   }
   static __thread char s_m[128];
   snprintf(s_m, sizeof(s_m), "a command the watch does not model ran after the consumer (%s)",
            t);
   pons_c2h_restore(cmd, s_m);
}

/* pons_rt_xfer hook while the slot is active: a transfer that reads the RT
 * (a write of it is no read of the stale content; a later read is caught) */
void
pons_c2h_on_xfer(struct tu_cmd_buffer *cmd, const char *op, const struct tu_image *src,
                 const struct tu_image *dst)
{
   (void) dst;
   if (!cmd->pons_c2.skip_on || !src)
      return;
   if ((src->iova < cmd->pons_c2.skip_hi &&
        cmd->pons_c2.skip_lo < src->iova + src->total_size) ||
       (cmd->pons_c2b.skip_on &&   /* PONS v130 C2b: or the skipped MB#2 RT */
        src->iova < cmd->pons_c2b.skip_hi &&
        cmd->pons_c2b.skip_lo < src->iova + src->total_size)) {
      static __thread char s_m[96];
      snprintf(s_m, sizeof(s_m), "a transfer (%s) reads the skipped producer RT",
               op ? op : "?");
      pons_c2h_restore(cmd, s_m);
   }
}
/* ==== end PONS v129 C2h (readers) ========================================= */

/* ==== PONS v131 CS (TU_FUSE_SSR / TU_FUSE_SSAO, common & watch) ===========
 * Primary CS->CS fusion:
 *  - Producer dispatch runs under a host-patchable CP_REG_TEST predicate bit
 *    (PONS_CSF_PRED_BASE + pair: 11u for SSR, 12u for SSAO).
 *  - Only barriers / timestamps / queries are allowed between producer & consumer.
 *  - Consumer dispatch verifies matching grid/offset, exact UAV iova match on
 *    a SAMPLED_IMAGE descriptor, NEAREST sampler (for SSR), no output aliasing,
 *    and dispatches the fused CS (mode 1 keeps producer running; mode 2 skips
 *    producer by zeroing *run_val and watches for any later reader/transfer/RP
 *    touching the skipped UAV; mode 9 keeps original path and replays original
 *    vs fused consumer into linear host-visible scratch UAVs for byte-exact G2). */
#define PONS_CSF_PRED_BASE 11u

static struct {
   std::mutex mtx;
   uint64_t next_seq[PONS_CSF_NUM_PAIRS];
   uint64_t fused[PONS_CSF_NUM_PAIRS];
   uint64_t materialised[PONS_CSF_NUM_PAIRS];
   uint64_t restored[PONS_CSF_NUM_PAIRS];
   /* mode-2 active skip watch ranges for secondary draw scanning */
   uint64_t watch_seq[PONS_CSF_NUM_PAIRS];
   uint64_t watch_lo[PONS_CSF_NUM_PAIRS];
   uint64_t watch_hi[PONS_CSF_NUM_PAIRS];
} s_csfa;

static void
pons_csf_refresh_flags(struct tu_cmd_buffer *cmd)
{
   bool aa = false, as = false;
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
      if (cmd->pons_csf.p[p].armed && !cmd->pons_csf.p[p].decided)
         aa = true;
      if (cmd->pons_csf.p[p].skip_on)
         as = true;
   }
   cmd->pons_csf.any_armed = aa;
   cmd->pons_csf.any_skip = as;
}

static void
pons_csf_decision(struct tu_cmd_buffer *cmd, int pair, bool fused, const char *why)
{
   uint64_t f, m;
   {
      std::lock_guard<std::mutex> g(s_csfa.mtx);
      if (fused)
         s_csfa.fused[pair]++;
      else
         s_csfa.materialised[pair]++;
      f = s_csfa.fused[pair];
      m = s_csfa.materialised[pair];
   }
   if (pons_csf_log_on(pair) || (!fused && m <= 8) || (fused && f <= 4))
      fprintf(stderr, "[%s] #%llu %s%s%s (fused=%llu materialised=%llu)\n",
              pons_csf_pair_name(pair), (unsigned long long) cmd->pons_csf.p[pair].seq,
              fused ? "FUSED" : "MATERIALISED",
              why ? ": " : "", why ? why : "",
              (unsigned long long) f, (unsigned long long) m);
}

static void
pons_csf_unwatch(int pair, uint64_t seq)
{
   std::lock_guard<std::mutex> g(s_csfa.mtx);
   if (s_csfa.watch_seq[pair] == seq) {
      s_csfa.watch_seq[pair] = 0;
      s_csfa.watch_lo[pair] = 0;
      s_csfa.watch_hi[pair] = 0;
   }
}

static void
pons_csf_restore(struct tu_cmd_buffer *cmd, int pair, const char *why)
{
   auto &st = cmd->pons_csf.p[pair];
   if (!st.skip_on)
      return;
   st.skip_on = false;
   *st.skip_val = st.skip_orig;
   pons_csf_unwatch(pair, st.skip_seq);
   pons_csf_refresh_flags(cmd);
   uint64_t n;
   {
      std::lock_guard<std::mutex> g(s_csfa.mtx);
      n = ++s_csfa.restored[pair];
   }
   if (pons_csf_log_on(pair) || n <= 8 || !(n & 1023))
      fprintf(stderr, "[%s] #%llu RESTORED (%s; restored=%llu)\n",
              pons_csf_pair_name(pair), (unsigned long long) st.skip_seq,
              why ? why : "?", (unsigned long long) n);
}

static bool
pons_csf_tag_allowed_between(const char *t)
{
   if (!t)
      return false;
   return t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' ||
          !strcmp(t, "TS") ||
          !strcmp(t, "tu_CmdBeginQueryIndexedEXT") ||
          !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
          !strcmp(t, "tu_CmdResetQueryPool") ||
          !strcmp(t, "tu_CmdWriteTimestamp2") ||
          !strcmp(t, "tu_CmdWriteBufferMarker2AMD");
}

static void
pons_csf_check_rp(struct tu_cmd_buffer *cmd, const VkRenderingInfo *ri)
{
   if (!cmd->pons_csf.any_skip || !ri)
      return;
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
      auto &st = cmd->pons_csf.p[p];
      if (!st.skip_on)
         continue;
      for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
         VK_FROM_HANDLE(tu_image_view, iv, ri->pColorAttachments[i].imageView);
         if (iv && iv->image &&
             iv->image->iova <= st.skip_va &&
             st.skip_va < iv->image->iova + iv->image->total_size) {
            pons_csf_restore(cmd, p, "later dynamic render pass uses skipped UAV as color attachment");
            break;
         }
      }
      if (st.skip_on && ri->pDepthAttachment) {
         VK_FROM_HANDLE(tu_image_view, iv, ri->pDepthAttachment->imageView);
         if (iv && iv->image &&
             iv->image->iova <= st.skip_va &&
             st.skip_va < iv->image->iova + iv->image->total_size)
            pons_csf_restore(cmd, p, "later dynamic render pass uses skipped UAV as depth attachment");
      }
   }
}

template <chip CHIP>
static void
pons_csf_scan_draw(struct tu_cmd_buffer *cmd)
{
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      if (!cmd->pons_csf.any_skip)
         return;
      for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
         auto &st = cmd->pons_csf.p[p];
         if (!st.skip_on)
            continue;
         struct pons_touch_hit h = {};
         if (pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        st.skip_lo, st.skip_hi, 0, NULL, &h)) {
            pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
            pons_csf_restore(cmd, p, pons_c2h_why(cmd, "primary draw reads skipped CS UAV", NULL, &h));
         }
      }
      return;
   }
   uint64_t seq[PONS_CSF_NUM_PAIRS], lo[PONS_CSF_NUM_PAIRS], hi[PONS_CSF_NUM_PAIRS];
   {
      std::lock_guard<std::mutex> g(s_csfa.mtx);
      for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
         seq[p] = s_csfa.watch_seq[p];
         lo[p] = s_csfa.watch_lo[p];
         hi[p] = s_csfa.watch_hi[p];
      }
   }
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
      if (pons_csf_mode(p) != 2)
         continue;
      if (!seq[p]) {
         cmd->pons_csf.sk_unscanned[p]++;
         continue;
      }
      if (cmd->pons_csf.sk_seq[p] && cmd->pons_csf.sk_seq[p] != seq[p])
         cmd->pons_csf.sk_mixed[p] = true;
      cmd->pons_csf.sk_seq[p] = seq[p];
      struct pons_touch_hit h = {};
      if (pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     lo[p], hi[p], 0, NULL, &h)) {
         if (!cmd->pons_csf.sk_hit[p].kind) {
            pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
            cmd->pons_csf.sk_hit[p] = h;
         }
         cmd->pons_csf.sk_hits[p]++;
      }
   }
}

static void
pons_csf_on_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++)
         cmd->pons_csf.sk_unscanned[p]++;
      return;
   }
   if (!cmd->pons_csf.any_skip || cmd->pons_csf.in_g2)
      return;
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
      auto &st = cmd->pons_csf.p[p];
      if (!st.skip_on)
         continue;
      const uint64_t n = st.skip_seq;
      const char *why = NULL;
      const struct pons_touch_hit *h = NULL;
      if (!(sec->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
         why = "non-render-pass secondary executed after skipped CS producer";
      } else if (sec->pons_csf.sk_hits[p] && sec->pons_csf.sk_seq[p] == n &&
                 !sec->pons_csf.sk_mixed[p]) {
         why = "draw in later secondary reads skipped CS UAV";
         h = &sec->pons_csf.sk_hit[p];
      } else if (sec->pons_csf.sk_unscanned[p] || sec->pons_csf.sk_mixed[p] ||
                 (sec->state.rp.drawcall_count && sec->pons_csf.sk_seq[p] != n)) {
         why = "later secondary with draws not scanned against skipped CS UAV";
      }
      if (why)
         pons_csf_restore(cmd, p, h ? pons_c2h_why(cmd, why, sec, h) : why);
   }
}

void
pons_csf_on_op(struct tu_cmd_buffer *cmd, const char *t)
{
   if (!t || cmd->pons_csf.in_g2)
      return;
   /* 1. Check armed pairs waiting for their consumer */
   if (cmd->pons_csf.any_armed) {
      for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
         auto &st = cmd->pons_csf.p[p];
         if (!st.armed || st.decided)
            continue;
         st.btw[st.nbtw & 7] = t;
         st.nbtw++;
         if (!pons_csf_tag_allowed_between(t) || st.nbtw > 8) {
            static __thread char s_op[96];
            snprintf(s_op, sizeof(s_op), "intervening op %s (n=%u)", t, st.nbtw);
            st.decided = true;
            st.armed = false;
            pons_csf_decision(cmd, p, false, s_op);
         }
      }
      pons_csf_refresh_flags(cmd);
   }
   /* 2. Check active mode-2 skip slots against subsequent ops */
   if (!cmd->pons_csf.any_skip)
      return;
   if (!strcmp(t, "RP")) {
      const struct tu_render_pass *pass = cmd->state.pass;
      for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
         auto &st = cmd->pons_csf.p[p];
         if (!st.skip_on)
            continue;
         for (uint32_t a = 0; pass && cmd->state.attachments && a < pass->attachment_count; a++) {
            const struct tu_image_view *iv = cmd->state.attachments[a];
            if (iv && iv->image &&
                iv->image->iova <= st.skip_va &&
                st.skip_va < iv->image->iova + iv->image->total_size) {
               pons_csf_restore(cmd, p, "render pass uses skipped CS UAV as attachment");
               break;
            }
         }
      }
      return;
   }
   if (t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' || !strcmp(t, "TS") ||
       !strcmp(t, "c") || !strcmp(t, "C") || !strcmp(t, "tu_CmdExecuteCommands") ||
       !strcmp(t, "tu_CmdBeginQueryIndexedEXT") || !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
       !strcmp(t, "tu_CmdResetQueryPool") || !strcmp(t, "tu_CmdCopyQueryPoolResults") ||
       !strcmp(t, "tu_CmdSetEvent2") || !strcmp(t, "tu_CmdResetEvent2") ||
       !strcmp(t, "tu_CmdWaitEvents2") || !strcmp(t, "tu_CmdWriteBufferMarker2AMD") ||
       !strcmp(t, "tu_CmdCopyBuffer2") || !strcmp(t, "tu_CmdUpdateBuffer") ||
       !strcmp(t, "tu_cmd_fill_buffer") || !strcmp(t, "tu_CmdFillBuffer") ||
       !strcmp(t, "tu_CmdBeginConditionalRenderingEXT") ||
       !strcmp(t, "tu_CmdBlitImage2") || !strcmp(t, "tu_CmdCopyBufferToImage2") ||
       !strcmp(t, "tu_CmdCopyImageToBuffer2") || !strcmp(t, "tu_CmdCopyImage2") ||
       !strcmp(t, "tu_CmdResolveImage2") || !strcmp(t, "tu_CmdClearColorImage") ||
       !strcmp(t, "tu_CmdClearDepthStencilImage"))
      return;
   if (!strcmp(t, "d") || !strcmp(t, "D") || !strcmp(t, "di")) {
      for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
         auto &st = cmd->pons_csf.p[p];
         if (!st.skip_on)
            continue;
         struct pons_touch_hit h = {};
         if (TU_CALLX(cmd->device, pons_fuse_sets_touch)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                         st.skip_lo, st.skip_hi, 0, NULL, &h)) {
            pons_c2h_hit_ctx(cmd, MESA_SHADER_COMPUTE, &h);
            pons_csf_restore(cmd, p, pons_c2h_why(cmd, "later dispatch reads skipped CS UAV", NULL, &h));
         }
      }
      return;
   }
   static __thread char s_unk[96];
   snprintf(s_unk, sizeof(s_unk), "unmodelled command %s after skipped CS producer", t);
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++)
      if (cmd->pons_csf.p[p].skip_on)
         pons_csf_restore(cmd, p, s_unk);
}

void
pons_csf_on_xfer(struct tu_cmd_buffer *cmd, const char *op,
                 const struct tu_image *src, const struct tu_image *dst)
{
   (void) dst;
   if (!cmd->pons_csf.any_skip || !src)
      return;
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
      auto &st = cmd->pons_csf.p[p];
      if (!st.skip_on)
         continue;
      if (src->iova <= st.skip_va && st.skip_va < src->iova + src->total_size) {
         static __thread char s_xf[96];
         snprintf(s_xf, sizeof(s_xf), "transfer %s reads skipped CS UAV", op ? op : "?");
         pons_csf_restore(cmd, p, s_xf);
      }
   }
}

static void
pons_csf_on_end_cmdbuf(struct tu_cmd_buffer *cmd)
{
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
      auto &st = cmd->pons_csf.p[p];
      if (st.armed && !st.decided) {
         st.decided = true;
         pons_csf_decision(cmd, p, false, st.why ? st.why : "no consumer dispatch before vkEndCommandBuffer");
      }
      st.armed = false;
      if (st.skip_on) {
         pons_csf_unwatch(p, st.skip_seq);
         st.skip_on = false;
      }
   }
   cmd->pons_csf.any_armed = false;
   cmd->pons_csf.any_skip = false;
}
/* ==== end PONS v131 CS (common & watch) =================================== */



/* ==== PONS v131 C5: SSR full-res RGBA16F copy redirect (TU_FUSE_SSR_COPY) ==
 * Eliminates the 132 MB RGBA16F copy RP fs.035d5a95cdab -> CS cs.0cdb6e2c:
 *  - Mode 1 (safe): validates arm/match/watch, keeps RP + CS untouched.
 *  - Mode 2 (aggressive): patches the 9 SYSMEM MRT0 dwords emitted in draw_cs
 *    by RP fs.035d5a95 to write directly into cs.0cdb6e2c's dst image (mip 0),
 *    flushes CCU->UCHE/TP, and skips cs.0cdb6e2c under PONS_C5_PRED_CS (bit 16).
 *    Watches att0 [skip_lo, skip_hi) for any later reader in the same primary
 *    cmdbuf (C2h-style); if read, restores the 9 original MRT0 dwords and sets
 *    *cs_val = (1u << PONS_C5_PRED_CS) so original RP -> CS runs cleanly.
 *  - Mode 9 (G2): original RP -> CS runs untouched; every N frames, replays
 *    RP fs.035d5a95 into a scratch UBWC mip-0 image matching dst's layout,
 *    copies both to host-visible linear RGBA16F images, and compares all W*H
 *    pixels bit-for-bit on the CPU.
 * ========================================================================= */
#define PONS_C5_PRED_CS 16u

struct pons_c5_view_rec {
   const struct tu_image_view *key;
   const struct tu_image *image;
   VkImage vk_image;
   uint64_t base_addr, ubwc_addr, img_lo, img_hi;
   uint32_t width, height, mip_levels;
   uint32_t rb_mrt_buf_info, pitch, layer_size, sp_ps_mrt_reg, flag_buffer_pitch;
   bool ubwc_enabled;
};

static struct {
   std::mutex mtx;
   std::vector<pons_c5_view_rec> views;
   uint64_t next_seq;
   uint64_t watch_seq, watch_lo, watch_hi;
   uint64_t skipped, restored, kept, matched_safe;
} s_c5;

void
pons_c5_iview_add(const struct tu_image_view *iv)
{
   if (!iv || !iv->image || !iv->view.base_addr)
      return;
   if (iv->vk.format != VK_FORMAT_R16G16B16A16_SFLOAT ||
       iv->vk.view_type != VK_IMAGE_VIEW_TYPE_2D ||
       iv->vk.base_mip_level != 0 || iv->vk.level_count != 1 ||
       iv->vk.base_array_layer != 0 || iv->vk.layer_count != 1)
      return;
   if (iv->image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       !(iv->image->vk.usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT))
      return;
   /* Require identity RGBA swizzle on the view. */
   const VkComponentMapping &sw = iv->vk.swizzle;
   if ((sw.r != VK_COMPONENT_SWIZZLE_IDENTITY && sw.r != VK_COMPONENT_SWIZZLE_R) ||
       (sw.g != VK_COMPONENT_SWIZZLE_IDENTITY && sw.g != VK_COMPONENT_SWIZZLE_G) ||
       (sw.b != VK_COMPONENT_SWIZZLE_IDENTITY && sw.b != VK_COMPONENT_SWIZZLE_B) ||
       (sw.a != VK_COMPONENT_SWIZZLE_IDENTITY && sw.a != VK_COMPONENT_SWIZZLE_A))
      return;
   pons_c5_view_rec rec = {};
   rec.key = iv;
   rec.image = iv->image;
   rec.vk_image = tu_image_to_handle(iv->image);
   rec.base_addr = tu_layer_address(&iv->view, 0);
   rec.ubwc_addr = tu_layer_flag_address(&iv->view, 0);
   rec.img_lo = iv->image->iova;
   rec.img_hi = iv->image->iova + iv->image->total_size;
   rec.width = iv->view.width;
   rec.height = iv->view.height;
   rec.mip_levels = iv->image->vk.mip_levels;
   rec.rb_mrt_buf_info = iv->view.RB_MRT_BUF_INFO;
   rec.pitch = iv->view.pitch;
   rec.layer_size = iv->view.layer_size;
   rec.sp_ps_mrt_reg = iv->view.SP_PS_MRT_REG;
   rec.flag_buffer_pitch = iv->view.FLAG_BUFFER_PITCH;
   rec.ubwc_enabled = iv->view.ubwc_enabled;
   std::lock_guard<std::mutex> g(s_c5.mtx);
   s_c5.views.push_back(rec);
}

void
pons_c5_iview_del(const struct tu_image_view *iv)
{
   if (!iv)
      return;
   std::lock_guard<std::mutex> g(s_c5.mtx);
   for (size_t i = s_c5.views.size(); i > 0; i--) {
      if (s_c5.views[i - 1].key == iv) {
         s_c5.views[i - 1] = s_c5.views.back();
         s_c5.views.pop_back();
         break;
      }
   }
}

static bool
pons_c5_iview_find(uint64_t base_addr, uint64_t ubwc_addr, uint32_t w, uint32_t h,
                   struct pons_c5_view_rec *out)
{
   std::lock_guard<std::mutex> g(s_c5.mtx);
   for (size_t i = s_c5.views.size(); i > 0; i--) {
      const pons_c5_view_rec &r = s_c5.views[i - 1];
      if (r.base_addr == base_addr && r.ubwc_addr == ubwc_addr &&
          r.width == w && r.height == h && r.img_hi > r.img_lo) {
         *out = r;
         return true;
      }
   }
   return false;
}

static void
pons_c5_restore(struct tu_cmd_buffer *cmd, const char *why)
{
   if (!cmd->pons_c5.skip_on)
      return;
   cmd->pons_c5.skip_on = false;
   for (unsigned k = 0; k < 9; k++) {
      if (cmd->pons_c5.skip_mrt_ptrs[k])
         *cmd->pons_c5.skip_mrt_ptrs[k] = cmd->pons_c5.skip_mrt_orig[k];
   }
   if (cmd->pons_c5.cs_val)
      *cmd->pons_c5.cs_val = (1u << PONS_C5_PRED_CS);
   uint64_t nr;
   {
      std::lock_guard<std::mutex> g(s_c5.mtx);
      nr = ++s_c5.restored;
      if (s_c5.watch_seq == cmd->pons_c5.skip_seq) {
         s_c5.watch_lo = s_c5.watch_hi = 0;
         __atomic_store_n(&s_c5.watch_seq, 0ull, __ATOMIC_RELEASE);
      }
   }
   fprintf(stderr, "[TU_FUSE_SSR_COPY] ssr#%llu RESTORED (original RP->CS runs: %s; "
           "restored=%llu)\n", (unsigned long long) cmd->pons_c5.skip_seq,
           why ? why : "?", (unsigned long long) nr);
}

static void
pons_c5_seal(struct tu_cmd_buffer *cmd, const char *at)
{
   if (!cmd->pons_c5.skip_on)
      return;
   cmd->pons_c5.skip_on = false;
   uint64_t sk, rs, kp;
   {
      std::lock_guard<std::mutex> g(s_c5.mtx);
      sk = ++s_c5.skipped;
      rs = s_c5.restored;
      kp = s_c5.kept;
      if (s_c5.watch_seq == cmd->pons_c5.skip_seq) {
         s_c5.watch_lo = s_c5.watch_hi = 0;
         __atomic_store_n(&s_c5.watch_seq, 0ull, __ATOMIC_RELEASE);
      }
   }
   if (pons_c5_log_on() || sk <= 4)
      fprintf(stderr, "[TU_FUSE_SSR_COPY] ssr#%llu FUSED+SKIPPED (v2) at %s "
              "(skipped=%llu restored=%llu kept=%llu)\n",
              (unsigned long long) cmd->pons_c5.skip_seq, at ? at : "?",
              (unsigned long long) sk, (unsigned long long) rs, (unsigned long long) kp);
}

static void
pons_c5_disarm(struct tu_cmd_buffer *cmd, const char *why)
{
   if (!cmd->pons_c5.armed || cmd->pons_c5.decided)
      return;
   cmd->pons_c5.decided = true;
   cmd->pons_c5.armed = false;
   uint64_t kp;
   {
      std::lock_guard<std::mutex> g(s_c5.mtx);
      kp = ++s_c5.kept;
   }
   if (pons_c5_log_on())
      fprintf(stderr, "[TU_FUSE_SSR_COPY] ssr#%llu KEPT (disarmed before cs.0cdb6e2c: %s; "
              "kept=%llu)\n", (unsigned long long) cmd->pons_c5.seq,
              why ? why : "?", (unsigned long long) kp);
}

static void
pons_c5_on_begin_rendering(struct tu_cmd_buffer *cmd, const VkRenderingInfo *ri)
{
   if (cmd->pons_c5.in_g2)
      return;
   if (cmd->pons_c5.armed && !cmd->pons_c5.decided)
      pons_c5_disarm(cmd, "new render pass before cs.0cdb6e2c");

   /* While a skipped copy's att0 is watched, check this RP's attachments. */
   if (cmd->pons_c5.skip_on) {
      bool hit = false;
      auto ov = [&](VkImageView h) -> bool {
         if (!h)
            return false;
         VK_FROM_HANDLE(tu_image_view, iv, h);
         return iv && iv->image &&
                iv->image->iova < cmd->pons_c5.skip_hi &&
                cmd->pons_c5.skip_lo < iv->image->iova + iv->image->total_size;
      };
      for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
         if (ov(ri->pColorAttachments[i].imageView) ||
             ov(ri->pColorAttachments[i].resolveImageView))
            hit = true;
      }
      if (ri->pDepthAttachment &&
          (ov(ri->pDepthAttachment->imageView) || ov(ri->pDepthAttachment->resolveImageView)))
         hit = true;
      if (ri->pStencilAttachment &&
          (ov(ri->pStencilAttachment->imageView) || ov(ri->pStencilAttachment->resolveImageView)))
         hit = true;
      if (hit) {
         bool full_over = (ri->colorAttachmentCount == 1 &&
                           !(ri->pDepthAttachment && ri->pDepthAttachment->imageView) &&
                           !(ri->pStencilAttachment && ri->pStencilAttachment->imageView) &&
                           ri->pColorAttachments[0].resolveMode == VK_RESOLVE_MODE_NONE &&
                           (ri->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_DONT_CARE ||
                            ri->pColorAttachments[0].loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR));
         if (full_over)
            pons_c5_seal(cmd, "att0 overwrite");
         else
            pons_c5_restore(cmd, "a later render pass reads att0 as an attachment");
      }
   }

   /* Reset per-RP candidate state */
   cmd->pons_c5.cur_cand = false;
   cmd->pons_c5.cur_matched = false;
   cmd->pons_c5.mrt_captured = false;
   cmd->pons_c5.rp_sec = NULL;
   cmd->pons_c5.rp_src_va = 0;

   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
       !cmd->device->physical_device->info->props.has_pred_bit ||
       cmd->device->physical_device->info->chip < 7)
      return;
   if (!(ri->flags & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT) ||
       (ri->flags & (VK_RENDERING_SUSPENDING_BIT | VK_RENDERING_RESUMING_BIT)))
      return;
   if (ri->colorAttachmentCount != 1 || ri->layerCount != 1 || ri->viewMask)
      return;
   if ((ri->pDepthAttachment && ri->pDepthAttachment->imageView) ||
       (ri->pStencilAttachment && ri->pStencilAttachment->imageView))
      return;
   const VkRenderingAttachmentInfo *a = &ri->pColorAttachments[0];
   if (!a->imageView || a->resolveMode != VK_RESOLVE_MODE_NONE ||
       a->loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR ||
       a->storeOp != VK_ATTACHMENT_STORE_OP_STORE)
      return;
   VK_FROM_HANDLE(tu_image_view, iv, a->imageView);
   if (!iv || !iv->image ||
       iv->vk.format != VK_FORMAT_R16G16B16A16_SFLOAT ||
       iv->image->vk.samples != VK_SAMPLE_COUNT_1_BIT ||
       iv->vk.base_mip_level != 0 || iv->vk.level_count != 1 ||
       iv->vk.base_array_layer != 0 || iv->vk.layer_count != 1)
      return;
   if (ri->renderArea.offset.x != 0 || ri->renderArea.offset.y != 0 ||
       ri->renderArea.extent.width != iv->view.width ||
       ri->renderArea.extent.height != iv->view.height ||
       !iv->view.width || !iv->view.height)
      return;
   cmd->pons_c5.cur_cand = true;
   cmd->pons_c5.cur_w = iv->view.width;
   cmd->pons_c5.cur_h = iv->view.height;
   cmd->pons_c5.cur_va = tu_layer_address(&iv->view, 0);
   cmd->pons_c5.cur_ubwc = tu_layer_flag_address(&iv->view, 0);
   cmd->pons_c5.cur_lo = iv->image->iova;
   cmd->pons_c5.cur_hi = iv->image->iova + iv->image->total_size;
   cmd->pons_c5.cur_ubwc_en = iv->view.ubwc_enabled;
}

static void
pons_c5_on_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec, uint32_t count)
{
   if (cmd->pons_c5.in_g2)
      return;
   if (cmd->pons_c5.skip_on) {
      const char *why = NULL;
      const struct pons_touch_hit *h = NULL;
      if (sec->pons_c5.sk_hits) {
         why = "a secondary reads the skipped att0";
         h = &sec->pons_c5.sk_hit;
      } else if (sec->pons_c5.sk_mixed) {
         why = "a secondary was recorded across an att0 watch change";
      } else if (sec->pons_c5.sk_unscanned) {
         why = "a secondary had draws not scanned for the skipped att0";
      } else if (sec->state.rp.drawcall_count && sec->pons_c5.sk_seq != cmd->pons_c5.skip_seq) {
         why = "a secondary was recorded before att0 skip was armed";
      }
      if (why) {
         static __thread char s_w[320];
         pons_touch_hit_str(s_w, sizeof(s_w), why, sec, h);
         pons_c5_restore(cmd, s_w);
      }
   }

   if (!cmd->pons_c5.cur_cand)
      return;
   if (count == 1 && sec->pons_c5.has_draw && sec->state.rp.drawcall_count == 1 &&
       sec->pons_c5.draw_w == cmd->pons_c5.cur_w &&
       sec->pons_c5.draw_h == cmd->pons_c5.cur_h &&
       cmd->pons_c5.mrt_captured &&
       (!cmd->lpac_active || cmd->lpac_sealed)) {
      cmd->pons_c5.rp_sec = sec;
      cmd->pons_c5.rp_src_va = sec->pons_c5.src_va;
      cmd->pons_c5.cur_matched = true;
   } else {
      cmd->pons_c5.cur_matched = false;
   }
}

static void
pons_c5_on_render(struct tu_cmd_buffer *cmd, bool is_sysmem)
{
   const bool matched = cmd->pons_c5.cur_matched;
   cmd->pons_c5.cur_cand = false;
   cmd->pons_c5.cur_matched = false;
   if (!matched || cmd->pons_c5.in_g2)
      return;
   if (!is_sysmem) {
      if (pons_c5_log_on())
         fprintf(stderr, "[TU_FUSE_SSR_COPY] RP fs.035d5a95 NOT ARMED: chose GMEM\n");
      return;
   }
   uint64_t seq;
   {
      std::lock_guard<std::mutex> g(s_c5.mtx);
      seq = ++s_c5.next_seq;
   }
   cmd->pons_c5.armed = true;
   cmd->pons_c5.decided = false;
   cmd->pons_c5.seq = seq;
   cmd->pons_c5.arm_w = cmd->pons_c5.cur_w;
   cmd->pons_c5.arm_h = cmd->pons_c5.cur_h;
   cmd->pons_c5.arm_va = cmd->pons_c5.cur_va;
   cmd->pons_c5.arm_ubwc = cmd->pons_c5.cur_ubwc;
   cmd->pons_c5.arm_lo = cmd->pons_c5.cur_lo;
   cmd->pons_c5.arm_hi = cmd->pons_c5.cur_hi;
   cmd->pons_c5.arm_ubwc_en = cmd->pons_c5.cur_ubwc_en;
   if (pons_c5_log_on())
      fprintf(stderr, "[TU_FUSE_SSR_COPY] ssr#%llu armed (RP fs.035d5a95 SYS, att0=0x%llx "
              "va=0x%llx %ux%u ubwc=%d)\n", (unsigned long long) seq,
              (unsigned long long) cmd->pons_c5.arm_lo,
              (unsigned long long) cmd->pons_c5.arm_va,
              cmd->pons_c5.arm_w, cmd->pons_c5.arm_h, (int) cmd->pons_c5.arm_ubwc_en);
}

template <chip CHIP>
static void
pons_c5_scan_draw(struct tu_cmd_buffer *cmd)
{
   if (cmd->pons_c5.in_g2)
      return;
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      if (!cmd->pons_c5.skip_on)
         return;
      struct pons_touch_hit h = {};
      if (pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     cmd->pons_c5.skip_lo, cmd->pons_c5.skip_hi,
                                     0, NULL, &h)) {
         pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
         static __thread char s_w[320];
         pons_touch_hit_str(s_w, sizeof(s_w), "a draw in the primary reads the skipped att0",
                            NULL, &h);
         pons_c5_restore(cmd, s_w);
      }
      return;
   }
   uint64_t seq = __atomic_load_n(&s_c5.watch_seq, __ATOMIC_ACQUIRE);
   uint64_t lo = 0, hi = 0;
   if (!seq) {
      if (cmd->pons_c5.sk_seq)
         cmd->pons_c5.sk_mixed = true;
      cmd->pons_c5.sk_unscanned++;
      return;
   }
   {
      std::lock_guard<std::mutex> g(s_c5.mtx);
      seq = s_c5.watch_seq;
      lo = s_c5.watch_lo;
      hi = s_c5.watch_hi;
   }
   if (!seq) {
      if (cmd->pons_c5.sk_seq)
         cmd->pons_c5.sk_mixed = true;
      cmd->pons_c5.sk_unscanned++;
      return;
   }
   if (cmd->pons_c5.sk_seq && cmd->pons_c5.sk_seq != seq)
      cmd->pons_c5.sk_mixed = true;
   cmd->pons_c5.sk_seq = seq;
   struct pons_touch_hit h = {};
   if (pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lo, hi, 0, NULL, &h)) {
      if (!cmd->pons_c5.sk_hits) {
         pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
         cmd->pons_c5.sk_hit = h;
      }
      cmd->pons_c5.sk_hits++;
   }
}

void
pons_c5_on_op(struct tu_cmd_buffer *cmd, const char *t)
{
   if (cmd->pons_c5.in_g2 || !t)
      return;
   if (cmd->pons_c5.armed && !cmd->pons_c5.decided) {
      /* Between RP fs.035d5a95 and CS cs.0cdb6e2c allow ONLY barriers/queries/events. */
      if (t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' || !strcmp(t, "TS") ||
          !strcmp(t, "tu_CmdBeginQueryIndexedEXT") || !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
          !strcmp(t, "tu_CmdResetQueryPool") || !strcmp(t, "tu_CmdSetEvent2") ||
          !strcmp(t, "tu_CmdResetEvent2") || !strcmp(t, "tu_CmdWaitEvents2") ||
          !strcmp(t, "tu_CmdWriteBufferMarker2AMD"))
         return;
      static __thread char s_d[96];
      snprintf(s_d, sizeof(s_d), "intervening op %s", t);
      pons_c5_disarm(cmd, s_d);
      return;
   }
   if (!cmd->pons_c5.skip_on)
      return;
   if (!strcmp(t, "RP")) {
      const struct tu_render_pass *pass = cmd->state.pass;
      for (uint32_t a = 0; pass && cmd->state.attachments && a < pass->attachment_count; a++) {
         const struct tu_image_view *iv = cmd->state.attachments[a];
         if (iv && iv->image &&
             iv->image->iova < cmd->pons_c5.skip_hi &&
             cmd->pons_c5.skip_lo < iv->image->iova + iv->image->total_size) {
            pons_c5_restore(cmd, "a render pass uses the skipped att0 as an attachment");
            return;
         }
      }
      return;
   }
   if (t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' || !strcmp(t, "TS") ||
       !strcmp(t, "c") || !strcmp(t, "C") || !strcmp(t, "tu_CmdExecuteCommands") ||
       !strcmp(t, "tu_CmdBeginQueryIndexedEXT") || !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
       !strcmp(t, "tu_CmdResetQueryPool") || !strcmp(t, "tu_CmdCopyQueryPoolResults") ||
       !strcmp(t, "tu_CmdSetEvent2") || !strcmp(t, "tu_CmdResetEvent2") ||
       !strcmp(t, "tu_CmdWaitEvents2") || !strcmp(t, "tu_CmdWriteBufferMarker2AMD") ||
       !strcmp(t, "tu_CmdCopyBuffer2") || !strcmp(t, "tu_CmdUpdateBuffer") ||
       !strcmp(t, "tu_cmd_fill_buffer") || !strcmp(t, "tu_CmdFillBuffer") ||
       !strcmp(t, "tu_CmdBeginConditionalRenderingEXT"))
      return;
   if (!strcmp(t, "tu_CmdBlitImage2") || !strcmp(t, "tu_CmdCopyBufferToImage2") ||
       !strcmp(t, "tu_CmdCopyImageToBuffer2") || !strcmp(t, "tu_CmdCopyImage2") ||
       !strcmp(t, "tu_CmdResolveImage2") || !strcmp(t, "tu_CmdClearColorImage") ||
       !strcmp(t, "tu_CmdClearDepthStencilImage"))
      return;
   if (!strcmp(t, "d") || !strcmp(t, "D") || !strcmp(t, "di")) {
      struct pons_touch_hit h = {};
      if (TU_CALLX(cmd->device, pons_fuse_sets_touch)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                       cmd->pons_c5.skip_lo,
                                                       cmd->pons_c5.skip_hi, 0, NULL, &h)) {
         pons_c2h_hit_ctx(cmd, MESA_SHADER_COMPUTE, &h);
         static __thread char s_w[320];
         pons_touch_hit_str(s_w, sizeof(s_w), "a dispatch reads the skipped att0", NULL, &h);
         pons_c5_restore(cmd, s_w);
      }
      return;
   }
   static __thread char s_m[128];
   snprintf(s_m, sizeof(s_m), "unmodelled op after skipped SSR copy (%s)", t);
   pons_c5_restore(cmd, s_m);
}

void
pons_c5_on_xfer(struct tu_cmd_buffer *cmd, const char *op,
                const struct tu_image *src, const struct tu_image *dst)
{
   (void) dst;
   if (cmd->pons_c5.in_g2)
      return;
   if (cmd->pons_c5.armed && !cmd->pons_c5.decided)
      pons_c5_disarm(cmd, op ? op : "transfer");
   if (!cmd->pons_c5.skip_on || !src)
      return;
   if (src->iova < cmd->pons_c5.skip_hi &&
       cmd->pons_c5.skip_lo < src->iova + src->total_size) {
      static __thread char s_m[96];
      snprintf(s_m, sizeof(s_m), "a transfer (%s) reads the skipped att0", op ? op : "?");
      pons_c5_restore(cmd, s_m);
   }
}

static void
pons_c5_on_end_cmdbuf(struct tu_cmd_buffer *cmd)
{
   if (cmd->pons_c5.armed && !cmd->pons_c5.decided)
      pons_c5_disarm(cmd, "end of command buffer");
   if (cmd->pons_c5.skip_on)
      pons_c5_seal(cmd, "end of command buffer");
}
/* ==== end PONS v131 C5 (core & watch) ==================================== */

/* ==== PONS v133 SSR-Blur (TU_FUSE_SSR_BLUR, common & watch) ===============
 * Primary CS->CS fusion of 0675_cs (H-box) + 0676_cs (V-box) across all 5 mips:
 *  - Producer 0675_cs runs under host-patchable CP_REG_TEST bit PONS_SB_PRED_H (17u),
 *    disjoint from Turnip (0..9), v131_cs (11..12), C2b (13..15), v131_ssrcopy (16),
 *    C4 (18..21), C2 (22..25), C1 (26..28).
 *  - Mode 2 maintains up to 8 independent skip watches so all 5 pyramid mips stay
 *    independently guarded against any later reader in the same primary cmdbuf. */
#define PONS_SB_PRED_H 17u
#define PONS_SB_MAX_SKIPS 8u

static struct {
   std::mutex mtx;
   uint64_t next_seq;
   uint64_t fused, materialised, restored;
   uint64_t watch_seq[PONS_SB_MAX_SKIPS];
   uint64_t watch_lo[PONS_SB_MAX_SKIPS];
   uint64_t watch_hi[PONS_SB_MAX_SKIPS];
} s_sba;

static void
pons_sb_refresh_flags(struct tu_cmd_buffer *cmd)
{
   cmd->pons_sb.any_armed = cmd->pons_sb.armed && !cmd->pons_sb.decided;
   bool as = false;
   for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++)
      if (cmd->pons_sb.skips[k].on)
         as = true;
   cmd->pons_sb.any_skip = as;
}

static void
pons_sb_decision(struct tu_cmd_buffer *cmd, bool fused, const char *why)
{
   uint64_t f, m;
   {
      std::lock_guard<std::mutex> g(s_sba.mtx);
      if (fused) s_sba.fused++;
      else       s_sba.materialised++;
      f = s_sba.fused;
      m = s_sba.materialised;
   }
   if (pons_sb_log_on() || (!fused && m <= 10) || (fused && f <= 10))
      fprintf(stderr, "[TU_FUSE_SSR_BLUR] #%llu (%ux%u) %s%s%s (fused=%llu materialised=%llu)\n",
              (unsigned long long) cmd->pons_sb.seq, cmd->pons_sb.W, cmd->pons_sb.H,
              fused ? "FUSED" : "MATERIALISED",
              why ? ": " : "", why ? why : "",
              (unsigned long long) f, (unsigned long long) m);
}

static void
pons_sb_unwatch(unsigned slot, uint64_t seq)
{
   std::lock_guard<std::mutex> g(s_sba.mtx);
   if (slot < PONS_SB_MAX_SKIPS && s_sba.watch_seq[slot] == seq) {
      s_sba.watch_seq[slot] = 0;
      s_sba.watch_lo[slot] = 0;
      s_sba.watch_hi[slot] = 0;
   }
}

static void
pons_sb_restore(struct tu_cmd_buffer *cmd, unsigned slot, const char *why)
{
   if (slot >= PONS_SB_MAX_SKIPS || !cmd->pons_sb.skips[slot].on)
      return;
   auto &sk = cmd->pons_sb.skips[slot];
   sk.on = false;
   *sk.val = sk.orig;
   pons_sb_unwatch(slot, sk.seq);
   pons_sb_refresh_flags(cmd);
   uint64_t n;
   {
      std::lock_guard<std::mutex> g(s_sba.mtx);
      n = ++s_sba.restored;
   }
   if (pons_sb_log_on() || n <= 10 || !(n & 1023))
      fprintf(stderr, "[TU_FUSE_SSR_BLUR] #%llu RESTORED (%s; restored=%llu)\n",
              (unsigned long long) sk.seq, why ? why : "?", (unsigned long long) n);
}

static bool
pons_sb_tag_allowed_between(const char *t)
{
   if (!t)
      return false;
   return t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' ||
          !strcmp(t, "TS") ||
          !strcmp(t, "tu_CmdBeginQueryIndexedEXT") ||
          !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
          !strcmp(t, "tu_CmdResetQueryPool") ||
          !strcmp(t, "tu_CmdWriteTimestamp2") ||
          !strcmp(t, "tu_CmdWriteBufferMarker2AMD");
}

static void
pons_sb_check_rp(struct tu_cmd_buffer *cmd, const VkRenderingInfo *ri)
{
   if (!cmd->pons_sb.any_skip || !ri)
      return;
   for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
      auto &sk = cmd->pons_sb.skips[k];
      if (!sk.on)
         continue;
      for (uint32_t i = 0; i < ri->colorAttachmentCount; i++) {
         VK_FROM_HANDLE(tu_image_view, iv, ri->pColorAttachments[i].imageView);
         if (iv && iv->image &&
             iv->image->iova <= sk.va && sk.va < iv->image->iova + iv->image->total_size) {
            pons_sb_restore(cmd, k, "later dynamic render pass uses skipped 0675 UAV as color attachment");
            break;
         }
      }
      if (sk.on && ri->pDepthAttachment) {
         VK_FROM_HANDLE(tu_image_view, iv, ri->pDepthAttachment->imageView);
         if (iv && iv->image &&
             iv->image->iova <= sk.va && sk.va < iv->image->iova + iv->image->total_size)
            pons_sb_restore(cmd, k, "later dynamic render pass uses skipped 0675 UAV as depth attachment");
      }
   }
}

template <chip CHIP>
static void
pons_sb_scan_draw(struct tu_cmd_buffer *cmd)
{
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      if (!cmd->pons_sb.any_skip)
         return;
      for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
         auto &sk = cmd->pons_sb.skips[k];
         if (!sk.on)
            continue;
         struct pons_touch_hit h = {};
         if (pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                        sk.lo, sk.hi, 0, NULL, &h)) {
            pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
            pons_sb_restore(cmd, k, pons_c2h_why(cmd, "primary draw reads skipped 0675 UAV", NULL, &h));
         }
      }
      return;
   }
   uint64_t seq[PONS_SB_MAX_SKIPS], lo[PONS_SB_MAX_SKIPS], hi[PONS_SB_MAX_SKIPS];
   {
      std::lock_guard<std::mutex> g(s_sba.mtx);
      for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
         seq[k] = s_sba.watch_seq[k];
         lo[k] = s_sba.watch_lo[k];
         hi[k] = s_sba.watch_hi[k];
      }
   }
   for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
      if (!seq[k]) {
         cmd->pons_sb.sk_unscanned[k]++;
         continue;
      }
      if (cmd->pons_sb.sk_seq[k] && cmd->pons_sb.sk_seq[k] != seq[k])
         cmd->pons_sb.sk_mixed[k] = true;
      cmd->pons_sb.sk_seq[k] = seq[k];
      struct pons_touch_hit h = {};
      if (pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                     lo[k], hi[k], 0, NULL, &h)) {
         if (!cmd->pons_sb.sk_hit[k].kind) {
            pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &h);
            cmd->pons_sb.sk_hit[k] = h;
         }
         cmd->pons_sb.sk_hits[k]++;
      }
   }
}

static void
pons_sb_on_exec(struct tu_cmd_buffer *cmd, struct tu_cmd_buffer *sec)
{
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++)
         cmd->pons_sb.sk_unscanned[k]++;
      return;
   }
   if (!cmd->pons_sb.any_skip || cmd->pons_sb.in_g2)
      return;
   for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
      auto &sk = cmd->pons_sb.skips[k];
      if (!sk.on)
         continue;
      const uint64_t n = sk.seq;
      const char *why = NULL;
      const struct pons_touch_hit *h = NULL;
      if (!(sec->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT)) {
         why = "non-render-pass secondary executed after skipped 0675";
      } else if (sec->pons_sb.sk_hits[k] && sec->pons_sb.sk_seq[k] == n &&
                 !sec->pons_sb.sk_mixed[k]) {
         why = "draw in later secondary reads skipped 0675 UAV";
         h = &sec->pons_sb.sk_hit[k];
      } else if (sec->pons_sb.sk_unscanned[k] || sec->pons_sb.sk_mixed[k] ||
                 (sec->state.rp.drawcall_count && sec->pons_sb.sk_seq[k] != n)) {
         why = "later secondary with draws not scanned against skipped 0675 UAV";
      }
      if (why)
         pons_sb_restore(cmd, k, h ? pons_c2h_why(cmd, why, sec, h) : why);
   }
}

void
pons_sb_on_op(struct tu_cmd_buffer *cmd, const char *t)
{
   if (!t || cmd->pons_sb.in_fused || cmd->pons_sb.in_g2)
      return;
   if (cmd->pons_sb.armed && !cmd->pons_sb.decided) {
      cmd->pons_sb.btw[cmd->pons_sb.nbtw & 7] = t;
      cmd->pons_sb.nbtw++;
      if (!pons_sb_tag_allowed_between(t) || cmd->pons_sb.nbtw > 8) {
         static __thread char s_op[96];
         snprintf(s_op, sizeof(s_op), "intervening op %s (n=%u)", t, cmd->pons_sb.nbtw);
         cmd->pons_sb.decided = true;
         cmd->pons_sb.armed = false;
         pons_sb_decision(cmd, false, s_op);
         pons_sb_refresh_flags(cmd);
      }
   }
   if (!cmd->pons_sb.any_skip)
      return;
   if (!strcmp(t, "RP")) {
      const struct tu_render_pass *pass = cmd->state.pass;
      for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
         auto &sk = cmd->pons_sb.skips[k];
         if (!sk.on)
            continue;
         for (uint32_t a = 0; pass && cmd->state.attachments && a < pass->attachment_count; a++) {
            const struct tu_image_view *iv = cmd->state.attachments[a];
            if (iv && iv->image &&
                iv->image->iova <= sk.va && sk.va < iv->image->iova + iv->image->total_size) {
               pons_sb_restore(cmd, k, "render pass uses skipped 0675 UAV as attachment");
               break;
            }
         }
      }
      return;
   }
   if (t[0] == 'B' || t[0] == 'L' || t[0] == 'Q' || !strcmp(t, "TS") ||
       !strcmp(t, "c") || !strcmp(t, "C") || !strcmp(t, "tu_CmdExecuteCommands") ||
       !strcmp(t, "tu_CmdBeginQueryIndexedEXT") || !strcmp(t, "tu_CmdEndQueryIndexedEXT") ||
       !strcmp(t, "tu_CmdResetQueryPool") || !strcmp(t, "tu_CmdCopyQueryPoolResults") ||
       !strcmp(t, "tu_CmdSetEvent2") || !strcmp(t, "tu_CmdResetEvent2") ||
       !strcmp(t, "tu_CmdWaitEvents2") || !strcmp(t, "tu_CmdWriteBufferMarker2AMD") ||
       !strcmp(t, "tu_CmdCopyBuffer2") || !strcmp(t, "tu_CmdUpdateBuffer") ||
       !strcmp(t, "tu_cmd_fill_buffer") || !strcmp(t, "tu_CmdFillBuffer") ||
       !strcmp(t, "tu_CmdBeginConditionalRenderingEXT") ||
       !strcmp(t, "tu_CmdBlitImage2") || !strcmp(t, "tu_CmdCopyBufferToImage2") ||
       !strcmp(t, "tu_CmdCopyImageToBuffer2") || !strcmp(t, "tu_CmdCopyImage2") ||
       !strcmp(t, "tu_CmdResolveImage2") || !strcmp(t, "tu_CmdClearColorImage") ||
       !strcmp(t, "tu_CmdClearDepthStencilImage"))
      return;
   if (!strcmp(t, "d") || !strcmp(t, "D") || !strcmp(t, "di")) {
      for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
         auto &sk = cmd->pons_sb.skips[k];
         if (!sk.on)
            continue;
         struct pons_touch_hit h = {};
         if (TU_CALLX(cmd->device, pons_fuse_sets_touch)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                         sk.lo, sk.hi, 0, NULL, &h)) {
            pons_c2h_hit_ctx(cmd, MESA_SHADER_COMPUTE, &h);
            pons_sb_restore(cmd, k, pons_c2h_why(cmd, "later dispatch reads skipped 0675 UAV", NULL, &h));
         }
      }
      return;
   }
   static __thread char s_unk[96];
   snprintf(s_unk, sizeof(s_unk), "unmodelled command %s after skipped 0675", t);
   for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++)
      if (cmd->pons_sb.skips[k].on)
         pons_sb_restore(cmd, k, s_unk);
}

void
pons_sb_on_xfer(struct tu_cmd_buffer *cmd, const char *op,
                const struct tu_image *src, const struct tu_image *dst)
{
   (void) dst;
   if (!cmd->pons_sb.any_skip || !src)
      return;
   for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
      auto &sk = cmd->pons_sb.skips[k];
      if (!sk.on)
         continue;
      if (src->iova <= sk.va && sk.va < src->iova + src->total_size) {
         static __thread char s_xf[96];
         snprintf(s_xf, sizeof(s_xf), "transfer %s reads skipped 0675 UAV", op ? op : "?");
         pons_sb_restore(cmd, k, s_xf);
      }
   }
}

static void
pons_sb_on_end_cmdbuf(struct tu_cmd_buffer *cmd)
{
   if (cmd->pons_sb.armed && !cmd->pons_sb.decided) {
      cmd->pons_sb.decided = true;
      pons_sb_decision(cmd, false, cmd->pons_sb.why ? cmd->pons_sb.why
                                                    : "no 0676_cs before vkEndCommandBuffer");
   }
   cmd->pons_sb.armed = false;
   for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
      if (cmd->pons_sb.skips[k].on) {
         pons_sb_unwatch(k, cmd->pons_sb.skips[k].seq);
         cmd->pons_sb.skips[k].on = false;
      }
   }
   cmd->pons_sb.any_armed = false;
   cmd->pons_sb.any_skip = false;
}
/* ==== end PONS v133 SSR-Blur (common & watch) ============================= */

template <chip CHIP>
VKAPI_ATTR VkResult VKAPI_CALL
tu_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   if (__builtin_expect(cmd_buffer->pons_c1.armed, 0))   /* PONS v122 C1 */
      pons_c1_on_end_cmdbuf(cmd_buffer);
   if (__builtin_expect(cmd_buffer->pons_c2.armed || cmd_buffer->pons_c2.skip_on ||
                        cmd_buffer->pons_c2b.armed, 0))   /* + PONS v130 C2b */
      pons_c2_on_end_cmdbuf(cmd_buffer);   /* PONS v127 C2; PONS v129 C2h: + skip slot */
   if (__builtin_expect(cmd_buffer->pons_c4.armed, 0))   /* PONS v128 C4 */
      pons_c4_on_end_cmdbuf(cmd_buffer);
   if (__builtin_expect(cmd_buffer->pons_c5.armed || cmd_buffer->pons_c5.skip_on, 0))   /* PONS v131 C5 */
      pons_c5_on_end_cmdbuf(cmd_buffer);
   if (__builtin_expect(cmd_buffer->pons_csf.any_armed || cmd_buffer->pons_csf.any_skip, 0)) /* PONS v131 CS */
      pons_csf_on_end_cmdbuf(cmd_buffer);
   if (__builtin_expect(cmd_buffer->pons_sb.any_armed || cmd_buffer->pons_sb.any_skip, 0))   /* PONS v133 SSR-Blur */
      pons_sb_on_end_cmdbuf(cmd_buffer);

   /* We currently flush CCU at the end of the command buffer, like
    * what the blob does. There's implicit synchronization around every
    * vkQueueSubmit, but the kernel only flushes the UCHE, and we don't
    * know yet if this command buffer will be the last in the submit so we
    * have to defensively flush everything else.
    *
    * TODO: We could definitely do better than this, since these flushes
    * aren't required by Vulkan, but we'd need kernel support to do that.
    * Ideally, we'd like the kernel to flush everything afterwards, so that we
    * wouldn't have to do any flushes here, and when submitting multiple
    * command buffers there wouldn't be any unnecessary flushes in between.
    */
   if (cmd_buffer->state.pass) {
      tu_clean_all_pending(&cmd_buffer->state.renderpass_cache);
      tu_emit_cache_flush_renderpass<CHIP>(cmd_buffer);
   }

   /* A suspended chain is rendered after cs, so in order to not lose the flushes - do them here. */
   if (!cmd_buffer->state.pass ||
       cmd_buffer->state.suspend_resume == SR_IN_CHAIN ||
       cmd_buffer->state.suspend_resume == SR_IN_CHAIN_AFTER_PRE_CHAIN) {
      tu_clean_all_pending(&cmd_buffer->state.cache);
      cmd_buffer->state.cache.flush_bits |=
         TU_CMD_FLAG_CCU_CLEAN_COLOR |
         TU_CMD_FLAG_CCU_CLEAN_DEPTH;
      cmd_buffer->state.wf_in_end_flush = true;
      tu_emit_cache_flush<CHIP>(cmd_buffer);
      cmd_buffer->state.wf_in_end_flush = false;
   }
   if (__builtin_expect(cmd_buffer->state.wf_cmd_iova1 != 0, 0) &&
       cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      tu_cs_emit_wfi(&cmd_buffer->cs);
      cmd_buffer->cs.reg_to_mem(cmd_buffer->state.wf_cmd_iova1, CP_ALWAYS_ON_COUNTER(CHIP));
      cmd_buffer->state.wf_cmd_iova1 = 0;
   }

   if (cmd_buffer->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY) {
      struct u_trace_address addr_preempt_latency = {};
      addr_preempt_latency.offset = global_iova(cmd_buffer, max_preemption_latency);

      struct u_trace_address addr_preempt_latency_rp_hash = {};
      addr_preempt_latency_rp_hash.offset = global_iova(cmd_buffer, max_preemption_latency_rp_hash);

      trace_end_cmd_buffer(&cmd_buffer->trace, &cmd_buffer->cs, cmd_buffer, addr_preempt_latency, addr_preempt_latency_rp_hash);

      cmd_buffer->autotune_ctx.snapshot_preempt_data(&cmd_buffer->cs);
   } else {
      trace_end_secondary_cmd_buffer(
         cmd_buffer->state.pass ? &cmd_buffer->rp_trace : &cmd_buffer->trace,
         cmd_buffer->state.pass ? &cmd_buffer->draw_cs : &cmd_buffer->cs);
   }

   if (!cmd_buffer->lpac_sealed)
      tu_lpac_seal_why(cmd_buffer, "cmd_end");

   if (TU_DEBUG_START(CHECK_CMD_BUFFER_STATUS))
      tu_cmd_buffer_status_gpu_write(cmd_buffer, TU_CMD_BUFFER_STATUS_IDLE);

   tu_cs_end(&cmd_buffer->cs);
   tu_cs_end(&cmd_buffer->draw_cs);
   tu_cs_end(&cmd_buffer->draw_epilogue_cs);

   for (struct tu_cs *cs : { &cmd_buffer->cs, &cmd_buffer->lpac_cs, &cmd_buffer->draw_cs,
                             &cmd_buffer->draw_epilogue_cs, &cmd_buffer->tile_store_cs, &cmd_buffer->sub_cs }) {
      VkResult result = tu_cs_get_status(cs);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd_buffer->vk, result);
         break;
      }
   }

   return vk_command_buffer_end(&cmd_buffer->vk);
}
TU_GENX(tu_EndCommandBuffer);

static void
tu_bind_vs(struct tu_cmd_buffer *cmd, struct tu_shader *vs)
{
   if (cmd->state.shaders[MESA_SHADER_VERTEX] != vs) {
      cmd->state.shaders[MESA_SHADER_VERTEX] = vs;
      cmd->state.dirty |= TU_CMD_DIRTY_VS;
   }
}

static void
tu_bind_tcs(struct tu_cmd_buffer *cmd, struct tu_shader *tcs)
{
   if (cmd->state.shaders[MESA_SHADER_TESS_CTRL] != tcs) {
      cmd->state.shaders[MESA_SHADER_TESS_CTRL] = tcs;
      cmd->state.dirty |= TU_CMD_DIRTY_TCS;
   }
}

static void
tu_bind_tes(struct tu_cmd_buffer *cmd, struct tu_shader *tes)
{
   if (cmd->state.shaders[MESA_SHADER_TESS_EVAL] != tes) {
      cmd->state.shaders[MESA_SHADER_TESS_EVAL] = tes;
      cmd->state.dirty |= TU_CMD_DIRTY_TES;

      if (!cmd->state.tess_params.valid ||
          cmd->state.tess_params.output_upper_left !=
          tes->tes.tess_output_upper_left ||
          cmd->state.tess_params.output_lower_left !=
          tes->tes.tess_output_lower_left ||
          cmd->state.tess_params.spacing != tes->tes.tess_spacing) {
         cmd->state.tess_params.output_upper_left =
            tes->tes.tess_output_upper_left;
         cmd->state.tess_params.output_lower_left =
            tes->tes.tess_output_lower_left;
         cmd->state.tess_params.spacing = tes->tes.tess_spacing;
         cmd->state.tess_params.valid = true;
         cmd->state.dirty |= TU_CMD_DIRTY_TESS_PARAMS;
      }
   }
}

static void
tu_bind_gs(struct tu_cmd_buffer *cmd, struct tu_shader *gs)
{
   cmd->state.shaders[MESA_SHADER_GEOMETRY] = gs;
}

static void
tu_bind_fs(struct tu_cmd_buffer *cmd, struct tu_shader *fs)
{
   if (cmd->state.shaders[MESA_SHADER_FRAGMENT] != fs) {
      cmd->state.shaders[MESA_SHADER_FRAGMENT] = fs;
      cmd->state.dirty |= TU_CMD_DIRTY_LRZ | TU_CMD_DIRTY_FS;
   }
}

/* We cannot do this only at pipeline bind time since pipeline
 * could have been bound at any time before current renderpass,
 * e.g. in the previous renderpass.
 */
static void
tu_pipeline_update_rp_state(struct tu_cmd_state *cmd_state)
{
   if (cmd_state->pipeline_disable_gmem &&
       !cmd_state->rp.disable_gmem) {
      /* VK_EXT_attachment_feedback_loop_layout allows feedback loop to involve
       * not only input attachments but also sampled images or image resources.
       * But we cannot just patch gmem for image in the descriptors.
       *
       * At the moment, in context of DXVK, it is expected that only a few
       * drawcalls in a frame would use feedback loop and they would be wrapped
       * in their own renderpasses, so it should be ok to force sysmem.
       *
       * However, there are two further possible optimizations if need would
       * arise for other translation layer:
       * - Tiling could be enabled if we ensure that there is no barrier in
       *   the renderpass;
       * - Check that both pipeline and attachments agree that feedback loop
       *   is needed.
       */
      perf_debug(
         cmd->device,
         "Disabling gmem due to VK_EXT_attachment_feedback_loop_layout");
      cmd_state->rp.disable_gmem = true;
      cmd_state->rp.force_render_mode_reason =
         "VK_EXT_attachment_feedback_loop_layout may involve textures";
   }

   if (cmd_state->pipeline_sysmem_single_prim_mode &&
       !cmd_state->rp.sysmem_single_prim_mode) {
      perf_debug(cmd->device, "single_prim_mode due to pipeline settings");
      cmd_state->rp.sysmem_single_prim_mode = true;
   }

   if (cmd_state->pipeline_has_tess) {
      cmd_state->rp.has_tess = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdBindPipeline(VkCommandBuffer commandBuffer,
                   VkPipelineBindPoint pipelineBindPoint,
                   VkPipeline _pipeline)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_pipeline, pipeline, _pipeline);

   if (pipelineBindPoint == VK_PIPELINE_BIND_POINT_COMPUTE) {
      cmd->state.shaders[MESA_SHADER_COMPUTE] =
         pipeline->shaders[MESA_SHADER_COMPUTE];
      cmd->state.compute_load_state = pipeline->load_state;
      if (cmd->lpac_active && !cmd->lpac_sealed) {
         cmd->state.cs_pipeline_dirty = true;
      } else {
         tu_cs_emit_state_ib(&cmd->cs,
                             pipeline->shaders[MESA_SHADER_COMPUTE]->state);
         cmd->state.cs_pipeline_dirty = false;
      }
      return;
   }

   assert(pipelineBindPoint == VK_PIPELINE_BIND_POINT_GRAPHICS);

   struct tu_graphics_pipeline *gfx_pipeline = tu_pipeline_to_graphics(pipeline);
   cmd->pons_gfx_pipeline = pipeline;   /* PONS v129 C2h: its static blend state */
   cmd->state.dirty |= TU_CMD_DIRTY_DESC_SETS | TU_CMD_DIRTY_SHADER_CONSTS |
                       TU_CMD_DIRTY_VS_PARAMS | TU_CMD_DIRTY_PROGRAM;

   tu_bind_vs(cmd, pipeline->shaders[MESA_SHADER_VERTEX]);
   tu_bind_tcs(cmd, pipeline->shaders[MESA_SHADER_TESS_CTRL]);
   tu_bind_tes(cmd, pipeline->shaders[MESA_SHADER_TESS_EVAL]);
   tu_bind_gs(cmd, pipeline->shaders[MESA_SHADER_GEOMETRY]);
   tu_bind_fs(cmd, pipeline->shaders[MESA_SHADER_FRAGMENT]);

   /* We precompile static state and count it as dynamic, so we have to
    * manually clear bitset that tells which dynamic state is set, in order to
    * make sure that future dynamic state will be emitted. The issue is that
    * framework remembers only a past REAL dynamic state and compares a new
    * dynamic state against it, and not against our static state masquaraded
    * as dynamic.
    */
   BITSET_ANDNOT(cmd->vk.dynamic_graphics_state.set,
                 cmd->vk.dynamic_graphics_state.set,
                 pipeline->static_state_mask);

   vk_cmd_set_dynamic_graphics_state(&cmd->vk,
                                     &gfx_pipeline->dynamic_state);
   cmd->state.program = &pipeline->program;

   cmd->state.load_state = pipeline->load_state;
   cmd->state.prim_order_gmem = pipeline->prim_order.state_gmem;
   cmd->state.pipeline_sysmem_single_prim_mode = pipeline->prim_order.sysmem_single_prim_mode;
   cmd->state.pipeline_has_tess = pipeline->active_stages & VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
   cmd->state.pipeline_disable_gmem = gfx_pipeline->feedback_loop_may_involve_textures;

   tu_pipeline_update_rp_state(&cmd->state);

   if (pipeline->lrz_blend.valid) {
      if (cmd->state.lrz_blend_status !=
          pipeline->lrz_blend.lrz_blend_status) {
         cmd->state.lrz_blend_status = pipeline->lrz_blend.lrz_blend_status;
         cmd->state.dirty |= TU_CMD_DIRTY_LRZ;
      }
   }
   cmd->state.pipeline_blend_lrz = pipeline->lrz_blend.valid;

   if (pipeline->disable_fs.valid) {
      if (cmd->state.disable_fs != pipeline->disable_fs.disable_fs) {
         cmd->state.disable_fs = pipeline->disable_fs.disable_fs;
         cmd->state.dirty |= TU_CMD_DIRTY_RAST | TU_CMD_DIRTY_LRZ;
      }
   }
   cmd->state.pipeline_disable_fs = pipeline->disable_fs.valid;

   if (pipeline->bandwidth.valid)
      cmd->state.bandwidth = pipeline->bandwidth;
   cmd->state.pipeline_bandwidth = pipeline->bandwidth.valid;

   /* Ignore pipeline's enabled depth/stencil state if render pass doesn't provide
    * depth/stencil attachments, or if pipeline was bound outside of renderpass.
    * That way the correct state can be computed based on the presence of the
    * relevant attachments.
    */
   uint32_t set_state_mask = pipeline->set_state_mask;
   if (cmd->vk.dynamic_graphics_state.ds.depth.test_enable &&
       (!cmd->state.pass || !(cmd->state.vk_rp.attachments & MESA_VK_RP_ATTACHMENT_DEPTH_BIT)))
      set_state_mask &= ~(1u << TU_DYNAMIC_STATE_RB_DEPTH_CNTL);
   if (cmd->vk.dynamic_graphics_state.ds.stencil.test_enable &&
       (!cmd->state.pass || !(cmd->state.vk_rp.attachments & MESA_VK_RP_ATTACHMENT_STENCIL_BIT)))
      set_state_mask &= ~(1u << TU_DYNAMIC_STATE_DS);

   /* note: this also avoids emitting draw states before renderpass clears,
    * which may use the 3D clear path (for MSAA cases)
    */
   if (!(cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      struct tu_cs *cs = &cmd->draw_cs;

      tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3 * (10 + util_bitcount(set_state_mask)));
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_PROGRAM_CONFIG, pipeline->program.config_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS, pipeline->program.vs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_BINNING, pipeline->program.vs_binning_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_HS, pipeline->program.hs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DS, pipeline->program.ds_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_GS, pipeline->program.gs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_GS_BINNING, pipeline->program.gs_binning_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_FS, pipeline->program.fs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VPC, pipeline->program.vpc_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_PRIM_MODE_GMEM, pipeline->prim_order.state_gmem);

      u_foreach_bit(i, set_state_mask)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DYNAMIC + i, pipeline->dynamic_state[i]);
   }

   cmd->state.pipeline_draw_states = set_state_mask;
   u_foreach_bit(i, set_state_mask)
      cmd->state.dynamic_state[i] = pipeline->dynamic_state[i];

   if (pipeline->shaders[MESA_SHADER_FRAGMENT]->fs.has_fdm !=
       cmd->state.has_fdm) {
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;
      cmd->state.has_fdm =
         pipeline->shaders[MESA_SHADER_FRAGMENT]->fs.has_fdm;
   }

   if (pipeline->program.per_layer_viewport != cmd->state.per_layer_viewport ||
       pipeline->shaders[MESA_SHADER_FRAGMENT]->fs.max_fdm_layers !=
       cmd->state.max_fdm_layers) {
      cmd->state.per_layer_viewport = pipeline->program.per_layer_viewport;
      cmd->state.max_fdm_layers =
         pipeline->shaders[MESA_SHADER_FRAGMENT]->fs.max_fdm_layers;
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;
   }

   if (pipeline->program.per_view_viewport != cmd->state.per_view_viewport ||
       pipeline->program.fake_single_viewport != cmd->state.fake_single_viewport) {
      cmd->state.per_view_viewport = pipeline->program.per_view_viewport;
      cmd->state.fake_single_viewport =
         pipeline->program.fake_single_viewport;
      cmd->state.dirty |= TU_CMD_DIRTY_PER_VIEW_VIEWPORT;
   }

   if (gfx_pipeline->feedback_loops != cmd->state.pipeline_feedback_loops) {
      cmd->state.pipeline_feedback_loops = gfx_pipeline->feedback_loops;
      cmd->state.dirty |= TU_CMD_DIRTY_FEEDBACK_LOOPS | TU_CMD_DIRTY_LRZ;
   }

   if (pipeline->program.writes_shading_rate !=
          cmd->state.pipeline_writes_shading_rate ||
       pipeline->program.reads_shading_rate !=
          cmd->state.pipeline_reads_shading_rate) {
      cmd->state.pipeline_writes_shading_rate =
         pipeline->program.writes_shading_rate;
      cmd->state.pipeline_reads_shading_rate =
         pipeline->program.reads_shading_rate;
      cmd->state.dirty |= TU_CMD_DIRTY_SHADING_RATE;
   }

   bool raster_order_attachment_access =
      pipeline->output.raster_order_attachment_access ||
      pipeline->ds.raster_order_attachment_access;
   if (!cmd->state.raster_order_attachment_access_valid ||
       raster_order_attachment_access !=
       cmd->state.raster_order_attachment_access) {
      cmd->state.raster_order_attachment_access =
         raster_order_attachment_access;
      cmd->state.dirty |= TU_CMD_DIRTY_RAST_ORDER;
      cmd->state.raster_order_attachment_access_valid = true;
   }
}

template <chip CHIP>
void
tu_flush_for_access(struct tu_cache_state *cache,
                    enum tu_cmd_access_mask src_mask,
                    enum tu_cmd_access_mask dst_mask)
{
   BITMASK_ENUM(tu_cmd_flush_bits) flush_bits = 0;

   if (src_mask & TU_ACCESS_SYSMEM_WRITE) {
      cache->pending_flush_bits |= TU_CMD_FLAG_ALL_INVALIDATE;
   }

   if (src_mask & TU_ACCESS_CP_WRITE) {
      /* Flush the CP write queue.
       */
      cache->pending_flush_bits |=
         TU_CMD_FLAG_WAIT_MEM_WRITES |
         TU_CMD_FLAG_ALL_INVALIDATE;
   }

#define SRC_FLUSH(domain, clean, invalidate) \
   if (src_mask & TU_ACCESS_##domain##_WRITE) {                      \
      cache->pending_flush_bits |= TU_CMD_FLAG_##clean |             \
         (TU_CMD_FLAG_ALL_INVALIDATE & ~TU_CMD_FLAG_##invalidate);   \
   }

   SRC_FLUSH(UCHE, CACHE_CLEAN, CACHE_INVALIDATE)
   SRC_FLUSH(CCU_COLOR, CCU_CLEAN_COLOR, CCU_INVALIDATE_COLOR)
   SRC_FLUSH(CCU_DEPTH, CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH)

#undef SRC_FLUSH

#define SRC_INCOHERENT_FLUSH(domain, clean, invalidate)              \
   if (src_mask & TU_ACCESS_##domain##_INCOHERENT_WRITE) {           \
      flush_bits |= TU_CMD_FLAG_##clean;                             \
      cache->pending_flush_bits |=                                   \
         (TU_CMD_FLAG_ALL_INVALIDATE & ~TU_CMD_FLAG_##invalidate);   \
   }

   SRC_INCOHERENT_FLUSH(CCU_COLOR, CCU_CLEAN_COLOR, CCU_INVALIDATE_COLOR)
   SRC_INCOHERENT_FLUSH(CCU_DEPTH, CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH)
   SRC_INCOHERENT_FLUSH(UCHE, CACHE_CLEAN, CACHE_INVALIDATE)

#undef SRC_INCOHERENT_FLUSH

   /* Treat host & sysmem write accesses the same, since the kernel implicitly
    * drains the queue before signalling completion to the host.
    */
   if (dst_mask & (TU_ACCESS_SYSMEM_READ | TU_ACCESS_SYSMEM_WRITE)) {
      flush_bits |= cache->pending_flush_bits & TU_CMD_FLAG_ALL_CLEAN;
   }

#define DST_FLUSH(domain, clean, invalidate) \
   if (dst_mask & (TU_ACCESS_##domain##_READ |                 \
                   TU_ACCESS_##domain##_WRITE)) {              \
      flush_bits |= cache->pending_flush_bits &                \
         (TU_CMD_FLAG_##invalidate |                           \
          (TU_CMD_FLAG_ALL_CLEAN & ~TU_CMD_FLAG_##clean));     \
   }

   DST_FLUSH(UCHE, CACHE_CLEAN, CACHE_INVALIDATE)
   DST_FLUSH(CCU_COLOR, CCU_CLEAN_COLOR, CCU_INVALIDATE_COLOR)
   DST_FLUSH(CCU_DEPTH, CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH)

#undef DST_FLUSH

#define DST_INCOHERENT_FLUSH(domain, flush, invalidate) \
   if (dst_mask & (TU_ACCESS_##domain##_INCOHERENT_READ |      \
                   TU_ACCESS_##domain##_INCOHERENT_WRITE)) {   \
      flush_bits |= TU_CMD_FLAG_##invalidate |                 \
          (cache->pending_flush_bits &                         \
           (TU_CMD_FLAG_ALL_CLEAN & ~TU_CMD_FLAG_##flush));    \
   }

   DST_INCOHERENT_FLUSH(CCU_COLOR, CCU_CLEAN_COLOR, CCU_INVALIDATE_COLOR)
   DST_INCOHERENT_FLUSH(CCU_DEPTH, CCU_CLEAN_DEPTH, CCU_INVALIDATE_DEPTH)
   DST_INCOHERENT_FLUSH(UCHE, CACHE_CLEAN, CACHE_INVALIDATE)

   if (dst_mask & TU_ACCESS_BINDLESS_DESCRIPTOR_READ) {
      flush_bits |= TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE;
   }

   /* There are multiple incoherent copies of CCHE, so any read through it may
    * require invalidating it and we cannot optimize away invalidates.
    */
   if (dst_mask & TU_ACCESS_CCHE_READ) {
      flush_bits |= TU_CMD_FLAG_CCHE_INVALIDATE;
   }

   if (dst_mask & TU_ACCESS_UCHE_READ_GMEM) {
      /* On a7xx+, use SUBPASS_FENCE (SUBPASS_SLICE_FENCE on a8xx) which
       * guarantees accesses for GMEM accesses through UCHE instead of
       * invalidating all of UCHE.
       */
      if (CHIP >= A7XX) {
         flush_bits |= TU_CMD_FLAG_CACHE_INVALIDATE_GMEM;
      } else {
         flush_bits |= TU_CMD_FLAG_CACHE_INVALIDATE;
      }
   }

   /* The blit cache is a special case dependency between CP_EVENT_WRITE::BLIT
    * (from GMEM loads/clears) to any GMEM attachment reads done via the UCHE
    * (Eg: Input attachments/CP_BLIT) which needs an explicit BLIT_CACHE_CLEAN
    * for the event blit writes to land, it has the following properties:
    * - Set on reads rather than on writes, like flushes.
    * - Not executed automatically if pending, like invalidates.
    * - Pending bits passed through to secondary command buffers, if they're
    *   continuing the render pass.
    */
   if (src_mask & TU_ACCESS_BLIT_WRITE_GMEM) {
      cache->pending_flush_bits |= TU_CMD_FLAG_BLIT_CACHE_CLEAN;
   }

   if ((dst_mask & TU_ACCESS_UCHE_READ_GMEM) &&
       (cache->pending_flush_bits & TU_CMD_FLAG_BLIT_CACHE_CLEAN)) {
      flush_bits |= TU_CMD_FLAG_BLIT_CACHE_CLEAN;
   }

   /* Nothing writes through the RTU cache so there's no point trying to
    * optimize this. Just always invalidate.
    */
   if (dst_mask & TU_ACCESS_RTU_READ)
      flush_bits |= TU_CMD_FLAG_RTU_INVALIDATE;

#undef DST_INCOHERENT_FLUSH

   cache->flush_bits |= flush_bits;
   cache->pending_flush_bits &= ~flush_bits;
}
TU_GENX(tu_flush_for_access);

/* When translating Vulkan access flags to which cache is accessed
 * (CCU/UCHE/sysmem), we should take into account both the access flags and
 * the stage so that accesses with MEMORY_READ_BIT/MEMORY_WRITE_BIT + a
 * specific stage return something sensible. The specification for
 * VK_KHR_synchronization2 says that we should do this:
 *
 *    Additionally, scoping the pipeline stages into the barrier structs
 *    allows the use of the MEMORY_READ and MEMORY_WRITE flags without
 *    sacrificing precision. The per-stage access flags should be used to
 *    disambiguate specific accesses in a given stage or set of stages - for
 *    instance, between uniform reads and sampling operations.
 *
 * Note that while in all known cases the stage is actually enough, we should
 * still narrow things down based on the access flags to handle "old-style"
 * barriers that may specify a wider range of stages but more precise access
 * flags. These helpers allow us to do both.
 */

static bool
filter_read_access(VkAccessFlags2 flags, VkPipelineStageFlags2 stages,
                   VkAccessFlags2 tu_flags, VkPipelineStageFlags2 tu_stages)
{
   return (flags & (tu_flags | VK_ACCESS_2_MEMORY_READ_BIT)) &&
      (stages & (tu_stages | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));
}

static bool
filter_write_access(VkAccessFlags2 flags, VkPipelineStageFlags2 stages,
                    VkAccessFlags2 tu_flags, VkPipelineStageFlags2 tu_stages)
{
   return (flags & (tu_flags | VK_ACCESS_2_MEMORY_WRITE_BIT)) &&
      (stages & (tu_stages | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT));
}

static bool
gfx_read_access(VkAccessFlags2 flags, VkPipelineStageFlags2 stages,
                VkAccessFlags2 tu_flags, VkPipelineStageFlags2 tu_stages)
{
   return filter_read_access(flags, stages, tu_flags,
                             tu_stages | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
}

static bool
gfx_write_access(VkAccessFlags2 flags, VkPipelineStageFlags2 stages,
                 VkAccessFlags2 tu_flags, VkPipelineStageFlags2 tu_stages)
{
   return filter_write_access(flags, stages, tu_flags,
                              tu_stages | VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT);
}

static enum tu_cmd_access_mask
vk2tu_access(VkAccessFlags2 flags, VkAccessFlags3KHR flags2,
             VkPipelineStageFlags2 stages, bool image_only, bool gmem,
             bool sparse_aliasing, int transfer_mode = 0)
{
   BITMASK_ENUM(tu_cmd_access_mask) mask = 0;

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT |
                       VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_READ_BIT_EXT |
                       VK_ACCESS_2_HOST_READ_BIT,
                       VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                       VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT |
                       VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
                       VK_PIPELINE_STAGE_2_HOST_BIT))
      mask |= TU_ACCESS_SYSMEM_READ;

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_TRANSFORM_FEEDBACK_COUNTER_WRITE_BIT_EXT,
                        VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT))
      mask |= TU_ACCESS_CP_WRITE;

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_HOST_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_HOST_BIT))
      mask |= TU_ACCESS_SYSMEM_WRITE;

#define SHADER_STAGES \
   (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT | \
    VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | \
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT)


   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_INDEX_READ_BIT |
                       VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT |
                       VK_ACCESS_2_UNIFORM_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT |
                       VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                       VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                       VK_ACCESS_2_SHADER_BINDING_TABLE_READ_BIT_KHR |
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                       VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
                       VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT |
                       VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT |
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR |
                       SHADER_STAGES)) {
      if (sparse_aliasing)
         mask |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         mask |= TU_ACCESS_UCHE_READ;
      mask |= TU_ACCESS_CCHE_READ;
   }

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                       SHADER_STAGES))
       mask |= TU_ACCESS_UCHE_READ | TU_ACCESS_CCHE_READ | TU_ACCESS_RTU_READ;

   /* Reading the AS for copying involves doing CmdDispatchIndirect with the
    * copy size as a parameter, so it's read by the CP as well as a shader.
    */
   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
                       VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR))
       mask |= TU_ACCESS_SYSMEM_READ | TU_ACCESS_UCHE_READ |
          TU_ACCESS_CCHE_READ;


   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
                       SHADER_STAGES)) {
       mask |= TU_ACCESS_UCHE_READ_GMEM;
   }

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_DESCRIPTOR_BUFFER_READ_BIT_EXT,
                       SHADER_STAGES)) {
      if (sparse_aliasing)
         mask |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         mask |= TU_ACCESS_UCHE_READ;
      mask |= TU_ACCESS_BINDLESS_DESCRIPTOR_READ |
              TU_ACCESS_CCHE_READ;
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_SHADER_WRITE_BIT |
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                        VK_ACCESS_2_TRANSFORM_FEEDBACK_WRITE_BIT_EXT,
                        VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT |
                        SHADER_STAGES)) {
      if (sparse_aliasing)
         mask |= TU_ACCESS_UCHE_INCOHERENT_WRITE;
      else
         mask |= TU_ACCESS_UCHE_WRITE;
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR))
       mask |= TU_ACCESS_UCHE_WRITE | TU_ACCESS_CP_WRITE;

   /* When using GMEM, the CCU is always flushed automatically to GMEM, and
    * then GMEM is flushed to sysmem. Furthermore, we already had to flush any
    * previous writes in sysmem mode when transitioning to GMEM. Therefore we
    * can ignore CCU and pretend that color attachments and transfers use
    * sysmem directly.
    */

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_NONCOHERENT_BIT_EXT,
                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)) {
      if (gmem)
         mask |= TU_ACCESS_SYSMEM_READ;
      else
         mask |= TU_ACCESS_CCU_COLOR_INCOHERENT_READ;
   }

   if (gfx_read_access(flags, stages,
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                       VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)) {
      if (gmem)
         mask |= TU_ACCESS_SYSMEM_READ;
      else
         mask |= TU_ACCESS_CCU_DEPTH_INCOHERENT_READ;
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT)) {
      if (gmem) {
         mask |= TU_ACCESS_SYSMEM_WRITE;
      } else {
         mask |= TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE;
      }
   }

   if (gfx_write_access(flags, stages,
                        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
                        VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)) {
      if (gmem) {
         mask |= TU_ACCESS_SYSMEM_WRITE;
      } else {
         mask |= TU_ACCESS_CCU_DEPTH_INCOHERENT_WRITE;
      }
   }

   if (filter_write_access(flags, stages,
                           VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COPY_BIT |
                           VK_PIPELINE_STAGE_2_BLIT_BIT |
                           VK_PIPELINE_STAGE_2_CLEAR_BIT |
                           VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                           VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)) {
      if (gmem) {
         mask |= TU_ACCESS_SYSMEM_WRITE;
      } else if (transfer_mode == 2) {
         /* Vacuous TRANSFER_WRITE: neither r2d/r3d nor CS copy dirtied this domain */
      } else if (transfer_mode == 1) {
         mask |= sparse_aliasing ? TU_ACCESS_UCHE_INCOHERENT_WRITE : TU_ACCESS_UCHE_WRITE;
      } else if (image_only && !sparse_aliasing) {
         /* Because we always split up blits/copies of images involving
          * multiple layers, we always access each layer in the same way, with
          * the same base address, same format, etc. This means we can avoid
          * flushing between multiple writes to the same image. This elides
          * flushes between e.g. multiple blits to the same image.
          */
         mask |= TU_ACCESS_CCU_COLOR_WRITE;
      } else {
         mask |= TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE;
      }
   }

   if (filter_read_access(flags, stages,
                          VK_ACCESS_2_TRANSFER_READ_BIT,
                          VK_PIPELINE_STAGE_2_COPY_BIT |
                          VK_PIPELINE_STAGE_2_BLIT_BIT |
                          VK_PIPELINE_STAGE_2_RESOLVE_BIT |
                          VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT)) {
      if (sparse_aliasing)
         mask |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         mask |= TU_ACCESS_UCHE_READ;
      mask |= TU_ACCESS_CCHE_READ;
   }

   return mask;
}

/* These helpers deal with legacy BOTTOM_OF_PIPE/TOP_OF_PIPE stages.
 */

static VkPipelineStageFlags2
sanitize_src_stage(VkPipelineStageFlags2 stage_mask)
{
   /* From the Vulkan spec:
    *
    *    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT is ...  equivalent to
    *    VK_PIPELINE_STAGE_2_NONE in the first scope.
    *
    *    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT is equivalent to
    *    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT with VkAccessFlags2 set to 0
    *    when specified in the first synchronization scope, ...
    */
   if (stage_mask & VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
      return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

   return stage_mask & ~VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
}

static VkPipelineStageFlags2
sanitize_dst_stage(VkPipelineStageFlags2 stage_mask)
{
   /* From the Vulkan spec:
    *
    *    VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT is equivalent to
    *    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT with VkAccessFlags2 set to 0
    *    when specified in the second synchronization scope, ...
    *
    *    VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT is ... equivalent to
    *    VK_PIPELINE_STAGE_2_NONE in the second scope.
    *
    */
   if (stage_mask & VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
      return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

   return stage_mask & ~VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
}

static enum tu_stage
vk2tu_single_stage(struct tu_device *dev,
                   VkPipelineStageFlags2 vk_stage, bool dst)
{
   /* If the destination stage is executed on the CP, then the CP also has to
    * wait for any WFI's to finish. This is already done for draw calls,
    * including before indirect param reads, for the most part, so we just
    * need to WFI and can use TU_STAGE_GPU.
    *
    * However, some indirect draw opcodes, depending on firmware, don't have
    * implicit CP_WAIT_FOR_ME so we have to handle it manually.
    *
    * Transform feedback counters are read via CP_MEM_TO_REG, which implicitly
    * does CP_WAIT_FOR_ME, so we don't include them here.
    *
    * Currently we read the draw predicate using CP_MEM_TO_MEM, which
    * also implicitly does CP_WAIT_FOR_ME. However CP_SET_DRAW_PREDICATE does *not*
    * implicitly do CP_WAIT_FOR_ME, it seems to only wait for counters to
    * complete since it's written for DX11 where you can only predicate on the
    * result of a query object. So if we implement 64-bit comparisons in the
    * future, or if CP_SET_DRAW_PREDICATE grows the capability to do 32-bit
    * comparisons, then this will have to be dealt with.
    */
   if (vk_stage == VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT ||
       vk_stage == VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT ||
       vk_stage == VK_PIPELINE_STAGE_2_FRAGMENT_DENSITY_PROCESS_BIT_EXT)
      return TU_STAGE_BV_CP;

   if (vk_stage == VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT ||
       vk_stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
      return dst ? TU_STAGE_BV_CP : TU_STAGE_BR;

   if (vk_stage == VK_PIPELINE_STAGE_2_HOST_BIT)
      return dst ? TU_STAGE_BOTTOM : TU_STAGE_BV_CP;

   if (dev->physical_device->info->chip >= 7) {
      if (vk_stage == VK_PIPELINE_STAGE_2_VERTEX_INPUT_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT ||
          vk_stage == VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT ||
          vk_stage == VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT) {
         return dst ? TU_STAGE_BV : TU_STAGE_BR;
      }
   }

   return TU_STAGE_BR;
}

static enum tu_stage
vk2tu_src_stage(struct tu_device *dev,
                VkPipelineStageFlags2 vk_stages)
{
   enum tu_stage stage = TU_STAGE_BV_CP;
   u_foreach_bit64 (bit, vk_stages) {
      enum tu_stage new_stage = vk2tu_single_stage(dev, 1ull << bit, false);
      stage = MAX2(stage, new_stage);
   }

   return stage;
}

enum tu_stage
vk2tu_dst_stage(struct tu_device *dev,
                VkPipelineStageFlags2 vk_stages)
{
   enum tu_stage stage = TU_STAGE_BOTTOM;
   u_foreach_bit64 (bit, vk_stages) {
      enum tu_stage new_stage = vk2tu_single_stage(dev, 1ull << bit, true);
      stage = MIN2(stage, new_stage);
   }

   return stage;
}

template <chip CHIP>
static void
tu_flush_for_stage(struct tu_cache_state *cache,
                   enum tu_stage src_stage, enum tu_stage dst_stage,
                   bool by_region)
{
   /* Even if the source is the host or CP, the destination access could
    * generate invalidates that we have to wait to complete.
    */
   if (src_stage < TU_STAGE_BR &&
       (cache->flush_bits & TU_CMD_FLAG_ALL_INVALIDATE))
      src_stage = TU_STAGE_BR;

   if (src_stage >= dst_stage) {
      if (dst_stage <= TU_STAGE_BV) {
         cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
         cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_BR;

         /* Extending on the comment in vk2tu_single_stage(), up to a8xx,
          * indirect opcodes rely on an implicit wait before reading indirect
          * parameters, which can help avoid emitting CP_WAIT_FOR_ME. Exception
          * to this are devices with bugged firmware that enable indirect_draw_wfm_quirk.
          * a8xx removes this implicit wait, so CP_WAIT_FOR_ME should be emitted
          * without delay, which also matches proprietary driver.
          */
         if (dst_stage == TU_STAGE_BV_CP) {
            if (CHIP >= A8XX)
               cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_ME;
            else
               cache->pending_flush_bits |= TU_CMD_FLAG_WAIT_FOR_ME;
         }
      } else {
         if (CHIP >= A7XX && by_region)
            cache->flush_bits |= TU_CMD_FLAG_SUBPASS_SLICE_FENCE;
         else
            cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
      }
   }
}

static void
tu_render_pass_state_merge(struct tu_cmd_buffer *cmd, const struct tu_render_pass_state *src, struct tu_cs *cs)
{
   tu_lrz_merge_stencil_tag_state_at_rp_boundary(cmd, *src, cs);

   struct tu_render_pass_state *dst = &cmd->state.rp;
   dst->xfb_used |= src->xfb_used;
   dst->has_tess |= src->has_tess;
   dst->has_prim_generated_query_in_rp |= src->has_prim_generated_query_in_rp;
   dst->has_vtx_stats_query_in_rp |= src->has_vtx_stats_query_in_rp;
   dst->has_zpass_done_sample_count_write_in_rp |= src->has_zpass_done_sample_count_write_in_rp;
   dst->disable_gmem |= src->disable_gmem;
   dst->sysmem_single_prim_mode |= src->sysmem_single_prim_mode;
   dst->lrz_disable_for_next_rp |= src->lrz_disable_for_next_rp;
   dst->lrz_write_disabled |= src->lrz_write_disabled;
   dst->draw_cs_writes_to_cond_pred |= src->draw_cs_writes_to_cond_pred;
   dst->shared_viewport |= src->shared_viewport;
   dst->read_only_input_attachments |= src->read_only_input_attachments;
   dst->input_attachment_read_barrier |= src->input_attachment_read_barrier;

   dst->drawcall_bandwidth_per_sample_sum +=
      src->drawcall_bandwidth_per_sample_sum;
   if (!dst->lrz_disable_reason && src->lrz_disable_reason) {
      dst->lrz_disable_reason = src->lrz_disable_reason;
      dst->lrz_disabled_at_draw =
         dst->drawcall_count + src->lrz_disabled_at_draw;
   }
   if (!dst->lrz_write_disable_reason &&
       src->lrz_write_disable_reason) {
      dst->lrz_write_disable_reason = src->lrz_write_disable_reason;
      dst->lrz_write_disabled_at_draw =
         dst->drawcall_count + src->lrz_write_disabled_at_draw;
   }
   if (!dst->force_render_mode_reason && src->force_render_mode_reason) {
      dst->force_render_mode_reason = src->force_render_mode_reason;
   }

   if (!dst->pons_top_fs[0] && src->pons_top_fs[0])
      memcpy(dst->pons_top_fs, src->pons_top_fs, sizeof(dst->pons_top_fs));
   if (src->pons_max_fs_dwords > dst->pons_max_fs_dwords)
      dst->pons_max_fs_dwords = src->pons_max_fs_dwords;
   if (!dst->pons_first_fs_dwords && src->pons_first_fs_dwords)
      dst->pons_first_fs_dwords = src->pons_first_fs_dwords;
   dst->pons_a2c_draws += src->pons_a2c_draws;
   dst->drawcall_count += src->drawcall_count;
}

void
tu_restore_suspended_pass(struct tu_cmd_buffer *cmd,
                          struct tu_cmd_buffer *suspended)
{
   cmd->state.pass = suspended->state.suspended_pass.pass;
   cmd->state.subpass = suspended->state.suspended_pass.subpass;
   cmd->state.framebuffer = suspended->state.suspended_pass.framebuffer;
   cmd->state.attachments = suspended->state.suspended_pass.attachments;
   cmd->state.clear_values = suspended->state.suspended_pass.clear_values;
   memcpy(cmd->state.render_areas,
          suspended->state.suspended_pass.render_areas,
          sizeof(cmd->state.render_areas));
   cmd->state.per_layer_render_area = suspended->state.suspended_pass.per_layer_render_area;
   cmd->state.fdm_any_subsampled = suspended->state.suspended_pass.fdm_any_subsampled;
   cmd->state.fdm_custom_resolve_subsampled =
      suspended->state.suspended_pass.fdm_custom_resolve_subsampled;
   cmd->state.gmem_layout = suspended->state.suspended_pass.gmem_layout;
   cmd->state.gmem_layout_divisor = suspended->state.suspended_pass.gmem_layout_divisor;
   cmd->state.tiling = tu_framebuffer_get_tiling_config(cmd->state.framebuffer, cmd->device, cmd->state.pass,
                                                        cmd->state.gmem_layout, cmd->state.gmem_layout_divisor);
   cmd->state.lrz = suspended->state.suspended_pass.lrz;
   cmd->state.rp.lrz_write_disabled |= suspended->state.suspended_pass.lrz_write_disabled;

#ifdef HAVE_PERFETTO
   cmd->vk.dynamic_graphics_state.vp = suspended->vk.dynamic_graphics_state.vp;
#endif
}

/* Take the saved pre-chain in "secondary" and copy its commands to "cmd",
 * appending it after any saved-up commands in "cmd".
 */
void
tu_append_pre_chain(struct tu_cmd_buffer *cmd,
                    struct tu_cmd_buffer *secondary)
{
   tu_render_pass_state_merge(cmd, &secondary->pre_chain.state, &cmd->draw_cs);

   tu_cs_add_entries(&cmd->draw_cs, &secondary->pre_chain.draw_cs);
   tu_cs_add_entries(&cmd->draw_epilogue_cs,
                     &secondary->pre_chain.draw_epilogue_cs);

   TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->draw_cs, &cmd->rp_trace, &secondary->pre_chain.rp_trace);
   util_dynarray_append_dynarray(&cmd->fdm_bin_patchpoints,
                                 &secondary->pre_chain.fdm_bin_patchpoints);

   cmd->pre_chain.fdm_offset = secondary->pre_chain.fdm_offset;
   if (secondary->pre_chain.fdm_offset) {
      memcpy(cmd->pre_chain.fdm_offsets,
             secondary->pre_chain.fdm_offsets,
             sizeof(cmd->pre_chain.fdm_offsets));
   }
}

/* Take the saved post-chain in "secondary" and copy it to "cmd".
 */
void
tu_append_post_chain(struct tu_cmd_buffer *cmd,
                     struct tu_cmd_buffer *secondary)
{
   tu_cs_add_entries(&cmd->draw_cs, &secondary->draw_cs);
   tu_cs_add_entries(&cmd->draw_epilogue_cs, &secondary->draw_epilogue_cs);

   TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->draw_cs, &cmd->rp_trace, &secondary->rp_trace);
   cmd->state.rp = secondary->state.rp;
   util_dynarray_append_dynarray(&cmd->fdm_bin_patchpoints,
                                 &secondary->fdm_bin_patchpoints);
}

/* Assuming "secondary" is just a sequence of suspended and resuming passes,
 * copy its state to "cmd". This also works instead of tu_append_post_chain(),
 * but it's a bit slower because we don't assume that the chain begins in
 * "secondary" and therefore have to care about the command buffer's
 * renderpass state.
 */
void
tu_append_pre_post_chain(struct tu_cmd_buffer *cmd,
                         struct tu_cmd_buffer *secondary)
{
   tu_render_pass_state_merge(cmd, &secondary->state.rp, &cmd->draw_cs);

   tu_cs_add_entries(&cmd->draw_cs, &secondary->draw_cs);
   tu_cs_add_entries(&cmd->draw_epilogue_cs, &secondary->draw_epilogue_cs);

   TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->draw_cs, &cmd->rp_trace, &secondary->rp_trace);
   util_dynarray_append_dynarray(&cmd->fdm_bin_patchpoints,
                                 &secondary->fdm_bin_patchpoints);
}

/* Take the current render pass state and save it to "pre_chain" to be
 * combined later.
 */
static void
tu_save_pre_chain(struct tu_cmd_buffer *cmd)
{
   tu_cs_add_entries(&cmd->pre_chain.draw_cs,
                     &cmd->draw_cs);
   tu_cs_add_entries(&cmd->pre_chain.draw_epilogue_cs,
                     &cmd->draw_epilogue_cs);
   u_trace_move(&cmd->pre_chain.rp_trace, &cmd->rp_trace);
   cmd->pre_chain.state = cmd->state.rp;
   util_dynarray_append_dynarray(&cmd->pre_chain.fdm_bin_patchpoints,
                                 &cmd->fdm_bin_patchpoints);
   cmd->pre_chain.patchpoints_ctx = cmd->patchpoints_ctx;
   cmd->patchpoints_ctx = NULL;
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdExecuteCommands(VkCommandBuffer commandBuffer,
                      uint32_t commandBufferCount,
                      const VkCommandBuffer *pCmdBuffers)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "ExecuteCommands"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_buf_write = true;
   VkResult result;

   assert(commandBufferCount > 0);

   /* Emit any pending flushes. */
   if (cmd->state.pass) {
      tu_clean_all_pending(&cmd->state.renderpass_cache);
      TU_CALLX(cmd->device, tu_emit_cache_flush_renderpass)(cmd);
   } else {
      tu_clean_all_pending(&cmd->state.cache);
      TU_CALLX(cmd->device, tu_emit_cache_flush)(cmd);
   }

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      VK_FROM_HANDLE(tu_cmd_buffer, secondary, pCmdBuffers[i]);
      if (__builtin_expect(pons_c4_mode() != 0, 0))   /* PONS v128 C4 */
         pons_c4_on_exec(cmd, secondary, commandBufferCount);
      if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
         pons_c2h_on_exec(cmd, secondary);
      if (__builtin_expect(pons_csf_any_skip_mode(), 0)) /* PONS v131 CS */
         pons_csf_on_exec(cmd, secondary);
      if (__builtin_expect(cmd->pons_c2b.armed && !cmd->pons_c2b.decided &&
                           cmd->pons_c2b.ended, 0))   /* PONS v130 C2b */
         pons_c2b_on_window_exec(cmd, secondary);
      if (__builtin_expect(pons_c5_mode() != 0, 0))   /* PONS v131 C5 */
         pons_c5_on_exec(cmd, secondary, commandBufferCount);
      if (__builtin_expect(pons_sb_mode() == 2, 0))   /* PONS v133 SSR-Blur */
         pons_sb_on_exec(cmd, secondary);

#ifdef HAVE_PERFETTO
      /* Propagate viewport/scissor state so that we can emit the correct
       * state for Perfetto's binInfo. Avoid setting dirty flags to prevent
       * unnecessary GPU command re-emission.
       */
      if (BITSET_TEST(secondary->vk.dynamic_graphics_state.set,
                      MESA_VK_DYNAMIC_VP_VIEWPORT_COUNT)) {
         const struct vk_dynamic_graphics_state *sec =
            &secondary->vk.dynamic_graphics_state;
         cmd->vk.dynamic_graphics_state.vp.viewport_count =
            sec->vp.viewport_count;
         typed_memcpy(cmd->vk.dynamic_graphics_state.vp.viewports,
               sec->vp.viewports, sec->vp.viewport_count);
      }

      if (BITSET_TEST(secondary->vk.dynamic_graphics_state.set,
                      MESA_VK_DYNAMIC_VP_SCISSOR_COUNT)) {
         const struct vk_dynamic_graphics_state *sec =
            &secondary->vk.dynamic_graphics_state;
         cmd->vk.dynamic_graphics_state.vp.scissor_count =
            sec->vp.scissor_count;
         typed_memcpy(cmd->vk.dynamic_graphics_state.vp.scissors,
               sec->vp.scissors, sec->vp.scissor_count);
      }
#endif

      if (secondary->usage_flags &
          VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) {
         assert(tu_cs_is_empty(&secondary->cs));

         tu_render_pass_state_merge(cmd, &secondary->state.rp, &cmd->draw_cs);
         if (__builtin_expect(pons_rt_on(), 0))   /* PONS v121 G1 */
            pons_rt_exec(cmd, secondary);

         TU_CALLX(cmd->device, tu_lrz_flush_valid_at_secondary_rp_boundary)(cmd, secondary->state.lrz, &cmd->draw_cs);

         if (__builtin_expect(secondary->pons_c1.has_variant, 0))   /* PONS v122 C1 */
            pons_c1_on_exec(cmd, secondary, commandBufferCount);
         if (__builtin_expect(secondary->pons_c2.has_prod ||
                              secondary->pons_c2.has_cons ||
                              secondary->pons_c2b.has_prod, 0))   /* PONS v127 C2, v130 C2b */
            pons_c2_on_exec(cmd, secondary, commandBufferCount);

         result = tu_cs_add_entries(&cmd->draw_cs, &secondary->draw_cs);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            break;
         }

         result = tu_cs_add_entries(&cmd->draw_epilogue_cs,
               &secondary->draw_epilogue_cs);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            break;
         }

         /* If LRZ was made invalid in secondary - we should disable
          * LRZ retroactively for the whole renderpass.
          */
         if (!secondary->state.lrz.valid)
            cmd->state.lrz.valid = false;
         if (secondary->state.lrz.gpu_dir_set)
            cmd->state.lrz.gpu_dir_set = true;
         if (cmd->state.lrz.prev_direction == TU_LRZ_UNKNOWN &&
             secondary->state.lrz.prev_direction != TU_LRZ_UNKNOWN)
            cmd->state.lrz.prev_direction =
               secondary->state.lrz.prev_direction;

         cmd->state.lrz.color_written_with_z_test |=
            secondary->state.lrz.color_written_with_z_test;

         TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->draw_cs, &cmd->rp_trace, &secondary->rp_trace);
         util_dynarray_append_dynarray(&cmd->fdm_bin_patchpoints,
                                       &secondary->fdm_bin_patchpoints);
      } else {
         struct tu_cs *cs = &cmd->cs;

         /* If the secondary can be used multiple times, we have to set its
          * patchpoints on the GPU. Set them here, and create a new
          * patchpoint pointing to the CP_MEM_WRITE packet. Otherwise just
          * copy them over adjusting the index.
          */
         bool simultaneous_use = secondary->usage_flags &
             VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

         /* If this cmdbuf itself can be used multiple times in a submit then
          * its patchpoint will also be updated on the GPU.
          */
         uint32_t patchpoint_count =
            util_dynarray_num_elements(&secondary->vis_stream_patchpoints, struct tu_vis_stream_patchpoint);
         struct tu_cs patch_cs;
         struct tu_cs *write_cs = simultaneous_use && patchpoint_count
                                     ? tu_vis_stream_patch_begin(cmd, cs, &patch_cs, 5 * patchpoint_count)
                                     : cs;

         util_dynarray_foreach (&secondary->vis_stream_patchpoints,
                                struct tu_vis_stream_patchpoint,
                                secondary_patchpoint) {
            struct tu_vis_stream_patchpoint patchpoint =
               *secondary_patchpoint;
            patchpoint.render_pass_idx += cmd->state.tile_render_pass_count;

            if (simultaneous_use) {
               tu_cs_reserve_space(write_cs, 5);
               tu_cs_emit_pkt7(write_cs, CP_MEM_WRITE, 4);
               tu_cs_emit_qw(write_cs, patchpoint.iova);
               patchpoint.iova = tu_cs_get_cur_iova(write_cs);
               patchpoint.data = write_cs->cur;
               tu_cs_emit_qw(write_cs, 0);
            }

            util_dynarray_append(&cmd->vis_stream_patchpoints,
                                 patchpoint);
         }

         tu_vis_stream_patch_end(cmd, cs, write_cs);

         if (simultaneous_use) {
            tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
            tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

            /* Make BV wait for updates on BR to land */
            if (cmd->device->physical_device->info->chip >= 7) {
               tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
               tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BR) |
                              CP_THREAD_CONTROL_0_SYNC_THREADS);
            }
         }

         cmd->state.tile_render_pass_count +=
            secondary->state.tile_render_pass_count;
         cmd->vsc_size = MAX2(cmd->vsc_size, secondary->vsc_size);

         switch (secondary->state.suspend_resume) {
         case SR_NONE:
            assert(tu_cs_is_empty(&secondary->draw_cs));
            assert(tu_cs_is_empty(&secondary->draw_epilogue_cs));
            TU_CALLX(cmd->device, tu_occlusion_query_execute_begin)(cmd, secondary);
            tu_cs_add_entries(&cmd->cs, &secondary->cs);
            TU_CALLX(cmd->device, tu_occlusion_query_execute_end)(cmd, secondary);
            TU_CALLX(cmd->device, tu_clone_trace)(cmd, &cmd->cs, &cmd->trace, &secondary->trace);
            break;

         case SR_IN_PRE_CHAIN:
            /* cmd may be empty, which means that the chain begins before cmd
             * in which case we have to update its state.
             */
            if (cmd->state.suspend_resume == SR_NONE) {
               cmd->state.suspend_resume = SR_IN_PRE_CHAIN;
            }

            /* The secondary is just a continuous suspend/resume chain so we
             * just have to append it to the the command buffer.
             */
            assert(tu_cs_is_empty(&secondary->cs));
            tu_append_pre_post_chain(cmd, secondary);
            break;

         case SR_AFTER_PRE_CHAIN:
         case SR_IN_CHAIN:
         case SR_IN_CHAIN_AFTER_PRE_CHAIN:
            if (secondary->state.suspend_resume == SR_AFTER_PRE_CHAIN ||
                secondary->state.suspend_resume == SR_IN_CHAIN_AFTER_PRE_CHAIN) {
               tu_append_pre_chain(cmd, secondary);

               /* We're about to render, so we need to end the command stream
                * in case there were any extra commands generated by copying
                * the trace.
                */
               tu_cs_end(&cmd->draw_cs);
               tu_cs_end(&cmd->draw_epilogue_cs);

               switch (cmd->state.suspend_resume) {
               case SR_NONE:
               case SR_IN_PRE_CHAIN:
                  /* The renderpass chain ends in the secondary but isn't
                   * started in the primary, so we have to move the state to
                   * `pre_chain`.
                   */
                  tu_save_pre_chain(cmd);
                  cmd->state.suspend_resume = SR_AFTER_PRE_CHAIN;
                  break;
               case SR_IN_CHAIN:
               case SR_IN_CHAIN_AFTER_PRE_CHAIN: {
                  /* The renderpass ends in the secondary and starts somewhere
                   * earlier in this primary. Since the last render pass in
                   * the chain is in the secondary, we are technically outside
                   * of a render pass.  Fix that here by reusing the dynamic
                   * render pass that was setup for the last suspended render
                   * pass before the secondary.
                   */
                  tu_restore_suspended_pass(cmd, cmd);

                  const struct VkOffset2D *fdm_offsets =
                     cmd->pre_chain.fdm_offset ?
                     cmd->pre_chain.fdm_offsets : NULL;
                  TU_CALLX(cmd->device, tu_cmd_render)(cmd, fdm_offsets);
                  if (cmd->state.suspend_resume == SR_IN_CHAIN)
                     cmd->state.suspend_resume = SR_NONE;
                  else
                     cmd->state.suspend_resume = SR_AFTER_PRE_CHAIN;
                  break;
               }
               case SR_AFTER_PRE_CHAIN:
                  UNREACHABLE("resuming render pass is not preceded by suspending one");
               }

               tu_reset_render_pass(cmd);
            }

            TU_CALLX(cmd->device, tu_occlusion_query_execute_begin)(cmd, secondary);
            tu_cs_add_entries(&cmd->cs, &secondary->cs);
            TU_CALLX(cmd->device, tu_occlusion_query_execute_end)(cmd, secondary);

            if (secondary->state.suspend_resume == SR_IN_CHAIN_AFTER_PRE_CHAIN ||
                secondary->state.suspend_resume == SR_IN_CHAIN) {
               /* The secondary ends in a "post-chain" (the opposite of a
                * pre-chain) that we need to copy into the current command
                * buffer.
                */
               tu_append_post_chain(cmd, secondary);
               cmd->state.suspended_pass = secondary->state.suspended_pass;

               switch (cmd->state.suspend_resume) {
               case SR_NONE:
                  cmd->state.suspend_resume = SR_IN_CHAIN;
                  break;
               case SR_AFTER_PRE_CHAIN:
                  cmd->state.suspend_resume = SR_IN_CHAIN_AFTER_PRE_CHAIN;
                  break;
               default:
                  UNREACHABLE("suspending render pass is followed by a not resuming one");
               }
            }
         }

         cmd->state.total_renderpasses += secondary->state.total_renderpasses;
         cmd->state.total_dispatches += secondary->state.total_dispatches;
         cmd->state.transfer_ccu_dirty |= secondary->state.transfer_ccu_dirty;
         cmd->state.buf_transfer_ccu_dirty |= secondary->state.buf_transfer_ccu_dirty;
         cmd->state.cs_buf_uche_dirty |= secondary->state.cs_buf_uche_dirty;
         cmd->state.pending_r2d_inval |= secondary->state.pending_r2d_inval;
         cmd->state.cs_pipeline_dirty |= secondary->state.cs_pipeline_dirty;
      }

      cmd->state.index_size = secondary->state.index_size; /* for restart index update */
   }
   cmd->state.dirty = ~0u; /* TODO: set dirty only what needs to be */

   if (!cmd->state.lrz.gpu_dir_tracking && cmd->state.pass) {
      /* After a secondary command buffer is executed, LRZ is not valid
       * until it is cleared again.
       */
      cmd->state.lrz.valid = false;
   }

   /* After executing secondary command buffers, there may have been arbitrary
    * flushes executed, so when we encounter a pipeline barrier with a
    * srcMask, we have to assume that we need to invalidate. Therefore we need
    * to re-initialize the cache with all pending invalidate bits set.
    */
   if (cmd->state.pass) {
      struct tu_cache_state *cache = &cmd->state.renderpass_cache;
      BITMASK_ENUM(tu_cmd_flush_bits) retained_pending_flush_bits =
         cache->pending_flush_bits & TU_CMD_FLAG_BLIT_CACHE_CLEAN;
      tu_cache_init(cache);
      cache->pending_flush_bits |= retained_pending_flush_bits;
   } else {
      tu_cache_init(&cmd->state.cache);
   }
}

template <chip CHIP>
static void
tu_subpass_barrier(struct tu_cmd_buffer *cmd_buffer,
                   const struct tu_subpass_barrier *barrier,
                   bool external)
{
   /* Note: we don't know until the end of the subpass whether we'll use
    * sysmem, so assume sysmem here to be safe.
    */
   struct tu_cache_state *cache =
      external ? &cmd_buffer->state.cache : &cmd_buffer->state.renderpass_cache;
   VkPipelineStageFlags2 src_stage_vk =
      sanitize_src_stage(barrier->src_stage_mask);
   VkPipelineStageFlags2 dst_stage_vk =
      sanitize_dst_stage(barrier->dst_stage_mask);
   BITMASK_ENUM(tu_cmd_access_mask) src_flags =
      vk2tu_access(barrier->src_access_mask, barrier->src_access_mask2,
                   src_stage_vk, false, false,
                   tu_device_has_sparse_aliasing(cmd_buffer->device));
   BITMASK_ENUM(tu_cmd_access_mask) dst_flags =
      vk2tu_access(barrier->dst_access_mask, barrier->dst_access_mask2,
                   dst_stage_vk, false, false,
                   tu_device_has_sparse_aliasing(cmd_buffer->device));

   if (barrier->incoherent_ccu_color)
      src_flags |= TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE;
   if (barrier->incoherent_ccu_depth)
      src_flags |= TU_ACCESS_CCU_DEPTH_INCOHERENT_WRITE;

   /* If there may be accesses to input attachments not in GMEM, expand the
    * invalidate to all of UCHE.
    */
   if (barrier->read_only_input_attachments &&
       (dst_flags & TU_ACCESS_UCHE_READ_GMEM)) {
      if (tu_device_has_sparse_aliasing(cmd_buffer->device))
         dst_flags |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         dst_flags |= TU_ACCESS_UCHE_READ;
   }

   tu_flush_for_access<CHIP>(cache, src_flags, dst_flags);

   enum tu_stage src_stage = vk2tu_src_stage(cmd_buffer->device, src_stage_vk);
   enum tu_stage dst_stage = vk2tu_dst_stage(cmd_buffer->device, dst_stage_vk);
   tu_flush_for_stage<CHIP>(cache, src_stage, dst_stage, !barrier->non_fb_local);
}

template <chip CHIP>
static void
tu_emit_subpass_begin_gmem(struct tu_cmd_buffer *cmd, struct tu_resolve_group *resolve_group)
{
   struct tu_cs *cs = &cmd->draw_cs;
   const struct tu_subpass *subpass = cmd->state.subpass;
   uint32_t subpass_idx = subpass - cmd->state.pass->subpasses;
   const struct tu_vsc_config *vsc = tu_vsc_config(cmd, cmd->state.tiling);
   bool per_layer_render_area = cmd->state.per_layer_render_area;

   /* Shader resolve subpasses don't use GMEM */
   if (subpass->custom_resolve)
      return;

   /* If we might choose to bin, then put the loads under a check for geometry
    * having been binned to this tile.  If we don't choose to bin in the end,
    * then we will have manually set those registers to say geometry is present.
    *
    * However, if the draw CS has a write to the condition for some other reason
    * (perf queries), then we can't do this optimization since the
    * start-of-the-CS geometry condition will have been overwritten.
    */
   bool cond_load_allowed = vsc->binning_possible &&
                            cmd->state.pass->has_cond_load_store &&
                            !cmd->state.rp.draw_cs_writes_to_cond_pred;

   if (cmd->state.pass->has_fdm)
      tu_cs_set_writeable(cs, true);

   tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_GMEM);

   /* This appears to be necessary when stores are followed by loads to the
    * same memory in GMEM, to prevent the loads from starting before the
    * stores have completed. See
    * dEQP-VK.pipeline.monolithic.multisample.multisampled_render_to_single_sampled.input_attachments.initialize.r8g8b8a8_unorm_r16g16b16a16_sfloat_r16g16b16a16_sint_d16_unorm.2x.ds_resolve_sample_zero.whole_framebuffer
    * for a testcase.
    *
    * TODO: why is this not necessary between the end of one tile and the
    * start of another?
    */
   if (subpass_idx != 0) {
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_BLIT_CACHE);
   }

   /* Emit gmem loads that are first used in this subpass. */
   bool emitted_scissor = false;
   for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
      struct tu_render_pass_attachment *att = &cmd->state.pass->attachments[i];
      if ((att->load || att->load_stencil) && att->first_subpass_idx == subpass_idx) {
         if (!emitted_scissor && !per_layer_render_area) {
            tu6_emit_blit_scissor(cmd, cs, 0, true);
            emitted_scissor = true;
         }
         tu_load_gmem_attachment<CHIP>(cmd, cs, resolve_group, i, i,
                                       per_layer_render_area,
                                       cond_load_allowed, false);
      }
   }


   /* Emit unresolves that replicate single-sampled attachments into
    * multisampled GMEM attachments.
    */
   for (uint32_t i = 0; i < cmd->state.subpass->unresolve_count; ++i) {
      uint32_t a = cmd->state.subpass->unresolve_attachments[i].attachment;
      if (a == VK_ATTACHMENT_UNUSED)
         continue;

      if (!emitted_scissor && !per_layer_render_area) {
         tu6_emit_blit_scissor(cmd, cs, 0, true);
         emitted_scissor = true;
      }

      uint32_t gmem_a =
         tu_subpass_get_attachment_to_unresolve(cmd->state.subpass, i);

      tu_load_gmem_attachment<CHIP>(cmd, cs, resolve_group, a, gmem_a,
                                    per_layer_render_area,
                                    cond_load_allowed, true);
   }

   if (!cmd->device->physical_device->info->props.has_generic_clear) {
      /* Emit gmem clears that are first used in this subpass. */
      emitted_scissor = false;
      for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
         struct tu_render_pass_attachment *att =
            &cmd->state.pass->attachments[i];
         if (att->clear_mask && att->first_subpass_idx == subpass_idx) {
            if (!emitted_scissor && !per_layer_render_area) {
               tu6_emit_blit_scissor(cmd, cs, 0, false);
               emitted_scissor = true;
            }
            tu_clear_gmem_attachment<CHIP>(cmd, cs, resolve_group,
                                           per_layer_render_area, i);
         }
      }
   }

   tu_cond_exec_end(cs); /* CP_COND_EXEC_0_RENDER_MODE_GMEM */

   if (cmd->state.pass->has_fdm)
      tu_cs_set_writeable(cs, false);

}

/* Emits sysmem clears that are first used in this subpass. */
template <chip CHIP>
static void
tu_emit_subpass_begin_sysmem(struct tu_cmd_buffer *cmd)
{
   if (cmd->device->physical_device->info->props.has_generic_clear &&
       !cmd->state.subpass->unresolve_count)
      return;

   struct tu_cs *cs = &cmd->draw_cs;
   const struct tu_subpass *subpass = cmd->state.subpass;
   uint32_t subpass_idx = subpass - cmd->state.pass->subpasses;

   if (!subpass->custom_resolve)
      tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_SYSMEM);

   tu6_emit_sysmem_unresolves<CHIP>(cmd, cs, cmd->state.subpass);

   for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
      struct tu_render_pass_attachment *att = &cmd->state.pass->attachments[i];
      if (att->clear_mask && att->first_subpass_idx == subpass_idx)
         tu_clear_sysmem_attachment<CHIP>(cmd, cs, i);
   }

   if (!subpass->custom_resolve)
      tu_cond_exec_end(cs); /* sysmem */
}

static void
tu7_emit_subpass_clear(struct tu_cmd_buffer *cmd, struct tu_resolve_group *resolve_group)
{
   bool emit_blit_scissor = !cmd->state.per_layer_render_area;

   if (emit_blit_scissor &&
       (cmd->state.render_areas[0].extent.width == 0 ||
        cmd->state.render_areas[0].extent.height == 0))
      return;

   struct tu_cs *cs = &cmd->draw_cs;
   uint32_t subpass_idx = cmd->state.subpass - cmd->state.pass->subpasses;

   if (cmd->state.fdm_enabled)
      tu_cs_set_writeable(cs, true);

   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(RENDER_MODE) |
                          CP_COND_REG_EXEC_0_GMEM |
                          CP_COND_REG_EXEC_0_SYSMEM);

   bool emitted_scissor = false;
   for (uint32_t i = 0; i < cmd->state.pass->attachment_count; ++i) {
      struct tu_render_pass_attachment *att =
         &cmd->state.pass->attachments[i];
      if (att->clear_mask && att->first_subpass_idx == subpass_idx) {
         if (!emitted_scissor && emit_blit_scissor) {
            tu6_emit_blit_scissor(cmd, cs, 0, false);
            emitted_scissor = true;
         }
         tu7_generic_clear_attachment(cmd, cs, resolve_group,
                                      cmd->state.per_layer_render_area, i);
      }
   }

   tu_cond_exec_end(cs);

   if (cmd->state.fdm_enabled)
      tu_cs_set_writeable(cs, false);
}

template <chip CHIP>
static void
tu7_emit_subpass_shading_rate(struct tu_cmd_buffer *cmd,
                              const struct tu_subpass *subpass,
                              struct tu_cs *cs)
{
   if (subpass->fsr_attachment == VK_ATTACHMENT_UNUSED) {
      tu_cs_emit_regs(cs, GRAS_QUALITY_BUFFER_INFO(CHIP),
                      GRAS_QUALITY_BUFFER_DIMENSION(CHIP));
      tu_cs_emit_regs(cs, GRAS_QUALITY_BUFFER_PITCH(CHIP));
      tu_cs_emit_regs(cs, GRAS_QUALITY_BUFFER_BASE(CHIP));
      /* We need to invalidate cache when changing to NULL FSR attachment, but
       * only once.
       */
      if (!cmd->prev_fsr_is_null) {
         tu_emit_raw_event_write<A7XX>(cmd, cs, LRZ_Q_CACHE_INVALIDATE,
                                       false);
         cmd->prev_fsr_is_null = true;
      }
      return;
   }

   const struct tu_image_view *iview =
      cmd->state.attachments[subpass->fsr_attachment];
   assert(iview->vk.format == VK_FORMAT_R8_UINT);

   tu_cs_emit_regs(
      cs,
      GRAS_QUALITY_BUFFER_INFO(
         CHIP, .layered = true,
         .tile_mode = static_cast<a6xx_tile_mode>(iview->image->layout[0].tile_mode), ),
      GRAS_QUALITY_BUFFER_DIMENSION(CHIP, .width = iview->view.width,
                                    .height = iview->view.height));
   tu_cs_emit_regs(
      cs, GRAS_QUALITY_BUFFER_PITCH(CHIP, .pitch = iview->view.pitch,
                                    .array_pitch = iview->view.layer_size));
   tu_cs_emit_regs(
      cs, GRAS_QUALITY_BUFFER_BASE(CHIP, .qword = iview->view.base_addr));

   tu_emit_raw_event_write<A7XX>(cmd, cs, LRZ_Q_CACHE_INVALIDATE, false);
   cmd->prev_fsr_is_null = false;
}

/* If this is a shader resolve subpass, switch to writing to sysmem.
 */
template <chip CHIP>
static void
tu_emit_subpass_custom_resolve(struct tu_cmd_buffer *cmd)
{
   struct tu_cs *cs = &cmd->draw_cs;
   const struct tu_subpass *subpass = cmd->state.subpass;
   const struct tu_framebuffer *fb = cmd->state.framebuffer;
   const struct tu_tiling_config *tiling = cmd->state.tiling;

   if (!subpass->custom_resolve)
      return;

   trace_start_custom_resolve(&cmd->rp_trace, cs, cmd);

   /* Since a7xx, buffer location can be controlled per-buffer. We also have
    * to update the steering register so that generic clears use sysmem.
    */
   if (CHIP >= A7XX) {
      tu7_emit_sysmem_render_begin_regs<CHIP>(cmd, cs);

      /* Disable foveation offset here. It's not necessary for custom resolve.
       */
      tu_cs_emit_regs(cs, GRAS_BIN_FOVEAT(CHIP));
      tu_cs_emit_regs(cs, RB_BIN_FOVEAT(CHIP));
   } else {
      tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_GMEM);

      /* On a6xx the location is set in *_BIN_CONTROL */
      tu6_emit_bin_size_gmem<CHIP>(cmd, cs, (VkExtent2D) {1, 1},
                                   BUFFERS_IN_SYSMEM, false);

      tu_cond_exec_end(cs);
   }

   /* With FDM and non-subsampled images, we switch from rendering space to
    * framebuffer space in the custom resolve subpass when not in the binning
    * pass because we are writing directly to the user-visible attachment. We
    * already aren't relying on the window scissor whenever FDM is enabled,
    * but it can get in the way if FDM offset is being used because it is
    * specified in rendering space, so the origin is shifted to the right and
    * down compared to the framebuffer-space bin coordinates and part of the
    * bin gets incorrectly clipped. Just disable it here by setting it to the
    * entire framebuffer. Add an extra tile size for when we are in the
    * binning pass and still using rendering space.
    */
   if (tu_enable_fdm_offset(cmd)) {
      tu6_emit_window_scissor<CHIP>(cs, 0, 0,
                                    fb->width + tiling->tile0.width - 1,
                                    fb->height + tiling->tile0.height - 1);
   }

   /* If FDM is enabled, we need to re-emit all FDM-related state. */
   if (cmd->state.pass->fragment_density_map.attachment !=
       VK_ATTACHMENT_UNUSED) {
      cmd->state.dirty |= TU_CMD_DIRTY_FDM;
   }
}

/* If the last subpass is a shader resolve pass, emit flushes after switching
 * to sysmem, similar to fixed-function 3D resolves. Our flushing code assumes
 * that when in GMEM mode CCU isn't in use so we have to flush it ourselves.
 */
template<chip CHIP>
static void
tu_emit_custom_resolve_end(struct tu_cmd_buffer *cmd)
{
   struct tu_cs *cs = &cmd->draw_cs;

   const struct tu_subpass *subpass = cmd->state.subpass;

   if (!subpass->custom_resolve)
      return;

   if (subpass->color_count)
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_COLOR);
   if (subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED)
      tu_emit_event_write<CHIP>(cmd, cs, FD_CCU_CLEAN_DEPTH);

   trace_end_custom_resolve(&cmd->rp_trace, cs);
}

/* emit loads, clears, and mrt/zs/msaa/ubwc state for the subpass that is
 * starting (either at vkCmdBeginRenderPass2() or vkCmdNextSubpass2())
 *
 * Clears and loads have to happen at this point, because with
 * VK_ATTACHMENT_DESCRIPTION_MAY_ALIAS_BIT the loads may depend on the output of
 * a previous aliased attachment's store.
 */
template <chip CHIP>
static void
tu_emit_subpass_begin(struct tu_cmd_buffer *cmd)
{
   struct tu_resolve_group resolve_group = {};

   tu_emit_subpass_custom_resolve<CHIP>(cmd);
   tu_emit_subpass_begin_gmem<CHIP>(cmd, &resolve_group);
   tu_emit_subpass_begin_sysmem<CHIP>(cmd);
   if (cmd->device->physical_device->info->props.has_generic_clear) {
      tu7_emit_subpass_clear(cmd, &resolve_group);
   }

   tu_emit_resolve_group<CHIP>(cmd, &cmd->draw_cs, &resolve_group);

   tu6_emit_zs<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs);
   tu6_emit_mrt<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs);
   tu6_emit_render_cntl<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs, false);

   if (CHIP >= A7XX) {
      tu7_emit_subpass_shading_rate<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs);
   }

   tu_set_input_attachments<CHIP>(cmd, cmd->state.subpass);

   vk_cmd_set_cb_attachment_count(&cmd->vk, cmd->state.subpass->color_count);

   cmd->state.dirty |= TU_CMD_DIRTY_SUBPASS;
}

static void
tu_set_render_area(struct tu_cmd_buffer *cmd,
                   const VkRect2D *render_area,
                   const void *pNext)
{
   const struct VkMultiviewPerViewRenderAreasRenderPassBeginInfoQCOM *info =
      vk_find_struct_const(pNext,
                           MULTIVIEW_PER_VIEW_RENDER_AREAS_RENDER_PASS_BEGIN_INFO_QCOM);

   if (info && info->perViewRenderAreaCount != 0) {
      memcpy(cmd->state.render_areas, info->pPerViewRenderAreas,
             sizeof(VkRect2D) * info->perViewRenderAreaCount);

      /* It's not clear from the spec, but if multiview isn't enabled then
       * presumably we should use the first area as the render area for all
       * layers, as if it wasn't specified. Use the name per_layer_render_area
       * to denote that it's actually per-layer and not per-view, because
       * there may be only one view but more than one layer when multiview is
       * disabled.
       */
      cmd->state.per_layer_render_area = cmd->state.pass->num_views;
   } else {
      cmd->state.render_areas[0] = *render_area;
      cmd->state.per_layer_render_area = false;
   }
}

/* Sometimes, due to feedback loops, input attachments may read the result of
 * clears or resolve events without any intervening draw that would otherwise
 * require a pipeline barrier/dependency. When this happens we have to
 * invalidate ourselves.
 */
template <chip CHIP>
static void
tu_feedback_invalidate(struct tu_cmd_buffer *cmd)
{
   tu_flush_for_access<CHIP>(&cmd->state.renderpass_cache,
                             TU_ACCESS_BLIT_WRITE_GMEM,
                             TU_ACCESS_UCHE_READ_GMEM);
   tu_flush_for_stage<CHIP>(&cmd->state.renderpass_cache,
                            TU_STAGE_BR, TU_STAGE_BR, true);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginRenderPass2(VkCommandBuffer commandBuffer,
                       const VkRenderPassBeginInfo *pRenderPassBegin,
                       const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (TU_DEBUG(DYNAMIC)) {
      vk_common_CmdBeginRenderPass2(commandBuffer, pRenderPassBegin,
                                    pSubpassBeginInfo);
      return;
   }

   VK_FROM_HANDLE(tu_render_pass, pass, pRenderPassBegin->renderPass);
   VK_FROM_HANDLE(tu_framebuffer, fb, pRenderPassBegin->framebuffer);

   const struct VkRenderPassAttachmentBeginInfo *pAttachmentInfo =
      vk_find_struct_const(pRenderPassBegin->pNext,
                           RENDER_PASS_ATTACHMENT_BEGIN_INFO);

   cmd->state.pass = pass;
   cmd->state.subpass = pass->subpasses;
   cmd->state.framebuffer = fb;
   tu_set_render_area(cmd, &pRenderPassBegin->renderArea,
                      pRenderPassBegin->pNext);
   cmd->state.fdm_per_layer = pass->has_layered_fdm;

   if (pass->attachment_count > 0) {
      VK_MULTIALLOC(ma);
      vk_multialloc_add(&ma, &cmd->state.attachments,
                        const struct tu_image_view *, pass->attachment_count);
      vk_multialloc_add(&ma, &cmd->state.clear_values, VkClearValue,
                        pass->attachment_count);
      if (!vk_multialloc_alloc(&ma, &cmd->vk.pool->alloc,
                               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT)) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
   }

   if (cmd->device->dbg_renderpass_stomp_cs) {
      tu_cs_emit_call(&cmd->cs, cmd->device->dbg_renderpass_stomp_cs);
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   }

   for (unsigned i = 0; i < pass->user_attachment_count; i++) {
      cmd->state.attachments[i] = pAttachmentInfo ?
         tu_image_view_from_handle(pAttachmentInfo->pAttachments[i]) :
         cmd->state.framebuffer->attachments[i];
   }

   for (unsigned i = 0; i < pass->attachment_count - pass->user_attachment_count; i++) {
      /* With imageless attachments, the only attachments in the framebuffer
       * are MSRTSS attachments. Without imageless attachments, they are after
       * the user's attachments.
       */
      unsigned fb_idx = i + (pAttachmentInfo ? 0 : pass->user_attachment_count);
      cmd->state.attachments[i + pass->user_attachment_count] =
         cmd->state.framebuffer->attachments[fb_idx];
   }

   if (pass->attachment_count) {
      for (unsigned i = 0; i < MIN2(pRenderPassBegin->clearValueCount,
                                    pass->user_attachment_count); i++) {
         struct tu_render_pass_attachment *att = &pass->attachments[i];
         uint32_t idx = i;
         /* Clear values have to be remapped for MSRTSS, because they may be
          * moved to the multisample attachment.
          */
         if (att->remapped_clear_att != VK_ATTACHMENT_UNUSED)
            idx = att->remapped_clear_att;
         cmd->state.clear_values[idx] = pRenderPassBegin->pClearValues[i];
      }
   }

   tu_choose_gmem_layout(cmd);

   /* Note: because this is external, any flushes will happen before draw_cs
    * gets called. However deferred flushes could have to happen later as part
    * of the subpass.
    */
   tu_subpass_barrier<CHIP>(cmd, &pass->subpasses[0].start_barrier, true);
   cmd->state.renderpass_cache.pending_flush_bits =
      cmd->state.cache.pending_flush_bits;
   cmd->state.renderpass_cache.flush_bits = 0;

   if (pass->subpasses[0].feedback_invalidate) {
      tu_feedback_invalidate<CHIP>(cmd);
   }

   tu_lrz_begin_renderpass<CHIP>(cmd);

   tu_fill_render_pass_state(&cmd->state.vk_rp,
                             &cmd->state.vk_mv,
                             pass, cmd->state.subpass);
   tu_renderpass_begin(cmd);

   cmd->patchpoints_ctx = ralloc_context(NULL);

   tu_emit_subpass_begin<CHIP>(cmd);
}
TU_GENX(tu_CmdBeginRenderPass2);

template <chip CHIP>
static void
tu_emit_rendering_attachment_locations(struct tu_cmd_buffer *cmd)
{
   tu6_emit_mrt<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs);
   tu6_emit_render_cntl<CHIP>(cmd, cmd->state.subpass, &cmd->draw_cs, false);

   bool skips_att = false;
   for (unsigned i = 0; i < cmd->state.subpass->color_count; i++) {
      if (cmd->state.subpass->color_attachments[i].attachment == VK_ATTACHMENT_UNUSED)
         continue;

      if (cmd->vk.dynamic_graphics_state.cal.color_map[i] == MESA_VK_ATTACHMENT_UNUSED) {
         skips_att = true;
         break;
      }
   }

   /* Same case as a drawcall not writing to some color attachments. */
   if (skips_att && cmd->state.lrz.valid && !cmd->state.rp.lrz_write_disabled) {
      tu_lrz_disable_write_for_rp(cmd, "CmdSetRenderingAttachmentLocations with skipped color attachments");
      cmd->state.dirty |= TU_CMD_DIRTY_LRZ;
   }

   /* Because this is just a remapping and not a different "reference", there
    * doesn't need to be a barrier between accesses to the same attachment
    * with a different index. This is different from "classic" renderpasses.
    * Before a7xx the CCU includes the render target ID in the cache location
    * calculation, so we need to manually flush/invalidate color CCU here
    * since the same render target/attachment may be in a different location.
    */
   if (cmd->device->physical_device->info->chip == 6) {
      struct tu_cache_state *cache = &cmd->state.renderpass_cache;
      tu_flush_for_access<CHIP>(cache, TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE,
                                TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE);
      cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
   }
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginRendering(VkCommandBuffer commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (__builtin_expect(cmd->pons_c1.armed, 0))   /* PONS v122 C1 */
      pons_c1_on_begin_rendering(cmd, pRenderingInfo);
   if (__builtin_expect(pons_c2_mode() != 0, 0))   /* PONS v127 C2 */
      pons_c2_on_begin_rendering(cmd, pRenderingInfo);
   if (__builtin_expect(pons_c4_mode() != 0, 0))   /* PONS v128 C4 */
      pons_c4_on_begin_rendering(cmd, pRenderingInfo);
   if (__builtin_expect(pons_c5_mode() != 0, 0))   /* PONS v131 C5 */
      pons_c5_on_begin_rendering(cmd, pRenderingInfo);
   if (__builtin_expect(cmd->pons_csf.any_skip, 0)) /* PONS v131 CS */
      pons_csf_check_rp(cmd, pRenderingInfo);
   if (__builtin_expect(pons_sb_mode() == 2 && cmd->pons_sb.any_skip, 0))   /* PONS v133 SSR-Blur */
      pons_sb_check_rp(cmd, pRenderingInfo);

   tu_setup_dynamic_render_pass(cmd, pRenderingInfo);
   tu_setup_dynamic_framebuffer(cmd, pRenderingInfo);

   cmd->state.pass = &cmd->dynamic_pass;
   cmd->state.subpass = &cmd->dynamic_subpasses[0];
   cmd->state.framebuffer = &cmd->dynamic_framebuffer;
   tu_set_render_area(cmd, &pRenderingInfo->renderArea,
                      pRenderingInfo->pNext);
   cmd->state.fdm_per_layer =
      pRenderingInfo->flags & VK_RENDERING_PER_LAYER_FRAGMENT_DENSITY_BIT_VALVE;
   cmd->state.blit_cache_cleaned = false;

   cmd->state.attachments = cmd->dynamic_attachments;
   cmd->state.clear_values = cmd->dynamic_clear_values;

   for (unsigned i = 0; i < pRenderingInfo->colorAttachmentCount; i++) {
      if (!pRenderingInfo->pColorAttachments[i].imageView)
         continue;
      uint32_t a = cmd->dynamic_subpasses[0].color_attachments[i].attachment;

      cmd->state.clear_values[a] =
         pRenderingInfo->pColorAttachments[i].clearValue;

      /* With MSRTSS, the user's attachment corresponds to the
       * resolve/unresolve attachment, not the color attachment. The color
       * attachment is the transient multisample attachment. However the clear
       * happens on the multisample attachment, so we don't remap the
       * clear_values assignment above.
       */
      bool msrtss = false;
      if (a >= cmd->dynamic_pass.user_attachment_count) {
         a = cmd->dynamic_pass.attachments[a].user_att;
         msrtss = true;
      }
      VK_FROM_HANDLE(tu_image_view, view,
                     pRenderingInfo->pColorAttachments[i].imageView);
      cmd->state.attachments[a] = view;

      /* A fixed-function resolve mixed into a custom resolve pass lives on
       * the main subpass, not the custom resolve subpass.
       */
      if (cmd->dynamic_pass.subpass_count > 1 &&
          cmd->dynamic_subpasses[1].color_attachments[i].attachment !=
             VK_ATTACHMENT_UNUSED) {
         a = cmd->dynamic_subpasses[1].color_attachments[i].attachment;
      } else {
         a = cmd->dynamic_subpasses[0].resolve_attachments[i].attachment;
      }

      if (!msrtss && a != VK_ATTACHMENT_UNUSED) {
         VK_FROM_HANDLE(tu_image_view, resolve_view,
                        pRenderingInfo->pColorAttachments[i].resolveImageView);
         cmd->state.attachments[a] = resolve_view;
      }
   }

   uint32_t a = cmd->dynamic_subpasses[0].depth_stencil_attachment.attachment;
   if (pRenderingInfo->pDepthAttachment || pRenderingInfo->pStencilAttachment) {
      const struct VkRenderingAttachmentInfo *common_info =
         (pRenderingInfo->pDepthAttachment &&
          pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE) ?
         pRenderingInfo->pDepthAttachment :
         pRenderingInfo->pStencilAttachment;
      if (common_info && common_info->imageView != VK_NULL_HANDLE) {
         VK_FROM_HANDLE(tu_image_view, view, common_info->imageView);
         if (pRenderingInfo->pDepthAttachment) {
            cmd->state.clear_values[a].depthStencil.depth =
               pRenderingInfo->pDepthAttachment->clearValue.depthStencil.depth;
         }

         if (pRenderingInfo->pStencilAttachment) {
            cmd->state.clear_values[a].depthStencil.stencil =
               pRenderingInfo->pStencilAttachment->clearValue.depthStencil.stencil;
         }

         bool msrtss = false;
         if (a >= cmd->dynamic_pass.user_attachment_count) {
            a = cmd->dynamic_pass.attachments[a].user_att;
            msrtss = true;
         }

         cmd->state.attachments[a] = view;

         if (!msrtss && cmd->dynamic_subpasses[0].resolve_count >
             cmd->dynamic_subpasses[0].color_count) {
            VK_FROM_HANDLE(tu_image_view, resolve_view,
                           common_info->resolveImageView);
            a = cmd->dynamic_subpasses[0].resolve_attachments[cmd->dynamic_subpasses[0].color_count].attachment;
            cmd->state.attachments[a] = resolve_view;
         }

         /* A fixed-function resolve mixed into a custom resolve pass lives on
          * the main subpass, not the custom resolve subpass.
          */
         if (cmd->dynamic_pass.subpass_count > 1 &&
             cmd->dynamic_subpasses[1].depth_stencil_attachment.attachment !=
             VK_ATTACHMENT_UNUSED) {
            a = cmd->dynamic_subpasses[1].depth_stencil_attachment.attachment;
            if (a != VK_ATTACHMENT_UNUSED) {
               VK_FROM_HANDLE(tu_image_view, resolve_view,
                              common_info->resolveImageView);
               cmd->state.attachments[a] = resolve_view;
            }
         }
      }
   }

   a = cmd->dynamic_pass.fragment_density_map.attachment;
   if (a != VK_ATTACHMENT_UNUSED) {
      const VkRenderingFragmentDensityMapAttachmentInfoEXT *fdm_info =
         vk_find_struct_const(pRenderingInfo->pNext,
                              RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_INFO_EXT);
      VK_FROM_HANDLE(tu_image_view, view, fdm_info->imageView);
      cmd->state.attachments[a] = view;
   }

   const VkRenderingAttachmentLocationInfoKHR ral_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_cmd_set_rendering_attachment_locations(&cmd->vk, &ral_info);

   const VkRenderingInputAttachmentIndexInfoKHR rial_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR,
      .colorAttachmentCount = pRenderingInfo->colorAttachmentCount,
   };
   vk_common_CmdSetRenderingInputAttachmentIndicesKHR(commandBuffer, &rial_info);

   a = cmd->dynamic_subpasses[0].fsr_attachment;
   if (a != VK_ATTACHMENT_UNUSED) {
      const VkRenderingFragmentShadingRateAttachmentInfoKHR *fsr_info =
         vk_find_struct_const(pRenderingInfo->pNext,
                              RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR);
      VK_FROM_HANDLE(tu_image_view, view, fsr_info->imageView);
      cmd->state.attachments[a] = view;
   }

   VkResult result = tu_setup_dynamic_msrtss(cmd);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_choose_gmem_layout(cmd);

   cmd->state.renderpass_cache.pending_flush_bits =
      cmd->state.cache.pending_flush_bits;
   cmd->state.renderpass_cache.flush_bits = 0;

   bool resuming = pRenderingInfo->flags & VK_RENDERING_RESUMING_BIT;
   bool suspending = pRenderingInfo->flags & VK_RENDERING_SUSPENDING_BIT;
   cmd->state.suspending = suspending;
   cmd->state.resuming = resuming;

   if (!resuming && cmd->device->dbg_renderpass_stomp_cs) {
      tu_cs_emit_call(&cmd->cs, cmd->device->dbg_renderpass_stomp_cs);
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   }

   /* We can't track LRZ across command buffer boundaries, so we have to
    * disable LRZ when resuming/suspending unless we can track on the GPU.
    */
   if ((resuming || suspending) &&
       !cmd->device->physical_device->info->props.has_lrz_dir_tracking) {
      cmd->state.lrz.valid = false;
   } else {
      if (resuming)
         tu_lrz_begin_resumed_renderpass<CHIP>(cmd);
      else
         tu_lrz_begin_renderpass<CHIP>(cmd);
   }

   tu_renderpass_begin(cmd);

   if (suspending) {
      cmd->state.suspended_pass.pass = cmd->state.pass;
      cmd->state.suspended_pass.subpass = cmd->state.subpass;
      cmd->state.suspended_pass.framebuffer = cmd->state.framebuffer;
      memcpy(cmd->state.suspended_pass.render_areas,
             cmd->state.render_areas, sizeof(cmd->state.render_areas));
      cmd->state.suspended_pass.per_layer_render_area =
         cmd->state.per_layer_render_area;
      cmd->state.suspended_pass.fdm_any_subsampled =
         cmd->state.fdm_any_subsampled;
      cmd->state.suspended_pass.fdm_custom_resolve_subsampled =
         cmd->state.fdm_custom_resolve_subsampled;
      cmd->state.suspended_pass.attachments = cmd->state.attachments;
      cmd->state.suspended_pass.clear_values = cmd->state.clear_values;
      cmd->state.suspended_pass.gmem_layout = cmd->state.gmem_layout;
      cmd->state.suspended_pass.gmem_layout_divisor = cmd->state.gmem_layout_divisor;
   }

   tu_fill_render_pass_state(&cmd->state.vk_rp,
                             &cmd->state.vk_mv,
                             cmd->state.pass, cmd->state.subpass);

   if (!cmd->patchpoints_ctx)
      cmd->patchpoints_ctx = ralloc_context(NULL);

   if (!resuming) {
      tu_emit_subpass_begin<CHIP>(cmd);
   } else {
      /* Even resuming vkCmdBeginRendering resets RT and input attachment locations, so we have to re-emit them. */
      tu_emit_rendering_attachment_locations<CHIP>(cmd);
      tu_set_input_attachments<CHIP>(cmd, cmd->state.subpass);
   }

   if (suspending && !resuming) {
      /* entering a chain */
      switch (cmd->state.suspend_resume) {
      case SR_NONE:
         cmd->state.suspend_resume = SR_IN_CHAIN;
         break;
      case SR_AFTER_PRE_CHAIN:
         cmd->state.suspend_resume = SR_IN_CHAIN_AFTER_PRE_CHAIN;
         break;
      case SR_IN_PRE_CHAIN:
      case SR_IN_CHAIN:
      case SR_IN_CHAIN_AFTER_PRE_CHAIN:
         UNREACHABLE("suspending render pass not followed by resuming pass");
         break;
      }
   }

   if (resuming && cmd->state.suspend_resume == SR_NONE)
      cmd->state.suspend_resume = SR_IN_PRE_CHAIN;
}
TU_GENX(tu_CmdBeginRendering);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdSetRenderingAttachmentLocationsKHR(
   VkCommandBuffer commandBuffer,
   const VkRenderingAttachmentLocationInfoKHR *pLocationInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   vk_common_CmdSetRenderingAttachmentLocationsKHR(commandBuffer, pLocationInfo);

   tu_emit_rendering_attachment_locations<CHIP>(cmd);
}
TU_GENX(tu_CmdSetRenderingAttachmentLocationsKHR);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdSetRenderingInputAttachmentIndicesKHR(
   VkCommandBuffer commandBuffer,
   const VkRenderingInputAttachmentIndexInfoKHR *pLocationInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   const uint8_t old_depth_att = cmd->vk.dynamic_graphics_state.ial.depth_att;
   const uint8_t old_stencil_att = cmd->vk.dynamic_graphics_state.ial.stencil_att;

   vk_common_CmdSetRenderingInputAttachmentIndicesKHR(commandBuffer, pLocationInfo);

   const struct vk_input_attachment_location_state *ial =
      &cmd->vk.dynamic_graphics_state.ial;

   if (old_depth_att != ial->depth_att ||
       old_stencil_att != ial->stencil_att)
      cmd->state.dirty |= TU_CMD_DIRTY_LRZ;

   struct tu_subpass *subpass = &cmd->dynamic_subpasses[0];

   for (unsigned i = 0; i < ARRAY_SIZE(cmd->dynamic_input_attachments); i++) {
      subpass->input_attachments[i].attachment = VK_ATTACHMENT_UNUSED;
   }

   unsigned input_count = 0;
   for (unsigned i = 0; i < subpass->color_count; i++) {
      if (ial->color_map[i] == MESA_VK_ATTACHMENT_UNUSED)
         continue;
      subpass->input_attachments[ial->color_map[i] + TU_DYN_INPUT_ATT_OFFSET].attachment =
         subpass->color_attachments[i].attachment;
      input_count = MAX2(input_count, ial->color_map[i] + TU_DYN_INPUT_ATT_OFFSET + 1);
   }

   if (ial->depth_att != MESA_VK_ATTACHMENT_UNUSED) {
      if (ial->depth_att == MESA_VK_ATTACHMENT_NO_INDEX) {
         subpass->input_attachments[0].attachment =
            subpass->depth_stencil_attachment.attachment;
         input_count = MAX2(input_count, 1);
      } else {
         subpass->input_attachments[ial->depth_att + TU_DYN_INPUT_ATT_OFFSET].attachment =
            subpass->depth_stencil_attachment.attachment;
         input_count = MAX2(input_count, ial->depth_att + TU_DYN_INPUT_ATT_OFFSET + 1);
      }
   }

   if (ial->stencil_att != MESA_VK_ATTACHMENT_UNUSED) {
      if (ial->stencil_att == MESA_VK_ATTACHMENT_NO_INDEX) {
         subpass->input_attachments[0].attachment =
            subpass->depth_stencil_attachment.attachment;
         input_count = MAX2(input_count, 1);
      } else {
         subpass->input_attachments[ial->stencil_att + TU_DYN_INPUT_ATT_OFFSET].attachment =
            subpass->depth_stencil_attachment.attachment;
         input_count = MAX2(input_count, ial->stencil_att + TU_DYN_INPUT_ATT_OFFSET + 1);
      }
   }

   subpass->input_count = input_count;
   /* input_attachments point to the same cmd_buffer->dynamic_input_attachments for main and custom resolve subpasses,
    * while input_count needs to be explicitly set for both.
    */
   if (cmd->dynamic_pass.subpass_count > 1) {
      cmd->dynamic_subpasses[1].input_count = input_count;
   }

   tu_set_input_attachments<CHIP>(cmd, cmd->state.subpass);
}
TU_GENX(tu_CmdSetRenderingInputAttachmentIndicesKHR);

template <chip CHIP>
static void
tu_next_subpass_lrz(struct tu_cmd_buffer *cmd,
                    const struct tu_subpass *subpass,
                    const struct tu_subpass *new_subpass)
{
   /* If custom resolve writes depth LRZ shouldn't be used for it. */
   if (new_subpass->custom_resolve) {
      if (new_subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED) {
         tu_lrz_disable_during_renderpass<CHIP>(cmd, "Custom resolve writes depth");
      } else {
         cmd->state.dirty |= TU_CMD_DIRTY_LRZ;
      }
      return;
   }

   /* Track LRZ valid state
    *
    * TODO: Improve this tracking for keeping the state of the past depth/stencil images,
    * so if they become active again, we reuse its old state.
    */
   if (new_subpass->depth_stencil_attachment.attachment != subpass->depth_stencil_attachment.attachment) {
      tu_lrz_disable_during_renderpass<CHIP>(cmd, "Depth/stencil attachment changed between subpasses");
   }
}

template <chip CHIP>
static void
tu_emit_subpass_stores(struct tu_cmd_buffer *cmd,
                       const struct tu_subpass *subpass)
{
   struct tu_cs *cs = &cmd->draw_cs;

   if (cmd->state.tiling->possible) {
      if (cmd->state.pass->has_fdm)
         tu_cs_set_writeable(cs, true);

      tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_GMEM);

      struct tu_resolve_group resolve_group = {};

      tu6_emit_gmem_stores<CHIP>(cmd, &cmd->draw_cs, &resolve_group, subpass);

      tu_emit_resolve_group<CHIP>(cmd, cs, &resolve_group);

      tu_cond_exec_end(cs);

      if (cmd->state.pass->has_fdm)
         tu_cs_set_writeable(cs, false);

      tu_cond_exec_start(cs, CP_COND_EXEC_0_RENDER_MODE_SYSMEM);
   }

   tu6_emit_sysmem_resolves<CHIP>(cmd, cs, subpass);

   if (cmd->state.tiling->possible)
      tu_cond_exec_end(cs);
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdNextSubpass2(VkCommandBuffer commandBuffer,
                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   if (TU_DEBUG(DYNAMIC)) {
      vk_common_CmdNextSubpass2(commandBuffer, pSubpassBeginInfo,
                                pSubpassEndInfo);
      return;
   }

   const struct tu_subpass *subpass = cmd->state.subpass++;
   const struct tu_subpass *new_subpass = cmd->state.subpass;

   tu_next_subpass_lrz<CHIP>(cmd, subpass, new_subpass);

   tu_emit_subpass_stores<CHIP>(cmd, subpass);

   /* Handle dependencies for the next subpass */
   tu_subpass_barrier<CHIP>(cmd, &cmd->state.subpass->start_barrier, false);

   if (cmd->state.subpass->feedback_invalidate) {
      tu_feedback_invalidate<CHIP>(cmd);
   }

   tu_fill_render_pass_state(&cmd->state.vk_rp,
                             &cmd->state.vk_mv,
                             cmd->state.pass, new_subpass);
   tu_emit_subpass_begin<CHIP>(cmd);
}
TU_GENX(tu_CmdNextSubpass2);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginCustomResolveEXT(VkCommandBuffer commandBuffer,
                            const VkBeginCustomResolveInfoEXT *pBeginShaderResolveInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   const struct tu_subpass *subpass = &cmd->dynamic_subpasses[0];

   const struct tu_subpass *new_subpass = &cmd->dynamic_subpasses[1];
   cmd->state.subpass = new_subpass;

   tu_next_subpass_lrz<CHIP>(cmd, subpass, new_subpass);
   tu_emit_subpass_stores<CHIP>(cmd, subpass);

   tu_fill_render_pass_state(&cmd->state.vk_rp,
                             &cmd->state.vk_mv,
                             cmd->state.pass, new_subpass);
   tu_emit_subpass_begin<CHIP>(cmd);
}
TU_GENX(tu_CmdBeginCustomResolveEXT);

static uint32_t
tu6_user_consts_size(const struct tu_const_state *const_state,
                     bool ldgk,
                     bool load_shader_consts_via_preamble,
                     mesa_shader_stage type)
{
   uint32_t dwords = 0;

   if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE) {
      unsigned num_units = const_state->push_consts.dwords;
      dwords += 4 + num_units;
      assert(num_units > 0);
   }

   if (ldgk) {
      dwords += 6 + (2 * const_state->num_inline_ubos + 4);
   } else {
      dwords += 8 * const_state->num_inline_ubos;
   }

   if (const_state->num_bindless_base_addresses > 0) {
      if (load_shader_consts_via_preamble) {
         if (const_state->bindless_base_addrs_ubo.idx != -1)
            dwords += 6 + (2 * const_state->num_bindless_base_addresses + 4);
      } else {
         dwords += 4 + align(const_state->num_bindless_base_addresses * 2, 4);
      }
   }

   return dwords;
}

static void
tu6_emit_per_stage_push_consts(struct tu_cs *cs,
                               const struct tu_const_state *const_state,
                               const struct ir3_const_state *ir_const_state,
                               mesa_shader_stage type,
                               uint32_t *push_constants)
{
   if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE) {
      unsigned num_units = const_state->push_consts.dwords;
      unsigned offset_vec4 =
         ir_const_state->allocs.consts[IR3_CONST_ALLOC_PUSH_CONSTS]
            .offset_vec4;
      assert(num_units > 0);

      /* DST_OFF and NUM_UNIT requires vec4 units */
      tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3 + num_units);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset_vec4) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(num_units / 4));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);

      unsigned lo = const_state->push_consts.lo_dwords;
      for (unsigned i = 0; i < num_units; i++)
         tu_cs_emit(cs, push_constants[i + lo]);
   }
}

static void
tu6_emit_inline_ubo(struct tu_cs *cs,
                    const struct tu_const_state *const_state,
                    unsigned constlen,
                    mesa_shader_stage type,
                    struct tu_descriptor_state *descriptors)
{
   assert(const_state->num_inline_ubos == 0 || !cs->device->physical_device->info->props.load_shader_consts_via_preamble);

   /* Emit loads of inline uniforms. These load directly from the uniform's
    * storage space inside the descriptor set.
    */
   for (unsigned i = 0; i < const_state->num_inline_ubos; i++) {
      const struct tu_inline_ubo *ubo = &const_state->ubos[i];

      if (constlen <= ubo->const_offset_vec4)
         continue;

      uint64_t va = descriptors->set_iova[ubo->base] & ~0x3f;

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), ubo->push_address ? 7 : 3);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(ubo->const_offset_vec4) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
            CP_LOAD_STATE6_0_STATE_SRC(ubo->push_address ? SS6_DIRECT : SS6_INDIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(MIN2(ubo->size_vec4, constlen - ubo->const_offset_vec4)));
      if (ubo->push_address) {
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit_qw(cs, va + ubo->offset);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
      } else {
         tu_cs_emit_qw(cs, va + ubo->offset);
      }
   }
}

static void
tu7_emit_inline_ubo(struct tu_cs *cs,
                    const struct tu_const_state *const_state,
                    const struct ir3_const_state *ir_const_state,
                    unsigned constlen,
                    mesa_shader_stage type,
                    struct tu_descriptor_state *descriptors)
{
   uint64_t addresses[7] = {0};
   unsigned offset = const_state->inline_uniforms_ubo.idx;

   if (offset == -1)
      return;

   for (unsigned i = 0; i < const_state->num_inline_ubos; i++) {
      const struct tu_inline_ubo *ubo = &const_state->ubos[i];

      uint64_t va = descriptors->set_iova[ubo->base] & ~0x3f;
      addresses[i] = va + ubo->offset;
   }

   /* A7XX TODO: Emit data via sub_cs instead of NOP */
   uint64_t iova = tu_cs_emit_data_nop(cs, reinterpret_cast<uint32_t *>(addresses),
                                       const_state->num_inline_ubos * 2, 4);

   tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 5);
   tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(1));
   tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
   tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
   int size_vec4s = DIV_ROUND_UP(const_state->num_inline_ubos * 2, 4);
   tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));
}

static void
tu_emit_inline_ubo(struct tu_cs *cs,
                   const struct tu_const_state *const_state,
                   const struct ir3_const_state *ir_const_state,
                   unsigned constlen,
                   mesa_shader_stage type,
                   struct tu_descriptor_state *descriptors)
{
   if (!const_state->num_inline_ubos)
      return;

   if (cs->device->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk) {
      tu7_emit_inline_ubo(cs, const_state, ir_const_state, constlen, type, descriptors);
   } else {
      tu6_emit_inline_ubo(cs, const_state, constlen, type, descriptors);
   }
}

static void
tu6_emit_shared_consts(struct tu_cs *cs,
                       const struct tu_push_constant_range *shared_consts,
                       uint32_t *push_constants,
                       bool compute)
{
   if (shared_consts->dwords > 0) {
      /* Offset and num_units for shared consts are in units of dwords. */
      unsigned num_units = shared_consts->dwords;
      unsigned offset = shared_consts->lo_dwords;

      enum a6xx_state_type st = compute ? ST6_UBO : ST6_CONSTANTS;
      uint32_t cp_load_state = compute ? CP_LOAD_STATE6_FRAG : CP_LOAD_STATE6;

      tu_cs_emit_pkt7(cs, cp_load_state, 3 + num_units);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
            CP_LOAD_STATE6_0_STATE_TYPE(st) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(SB6_UAV) |
            CP_LOAD_STATE6_0_NUM_UNIT(num_units));
      tu_cs_emit(cs, 0);
      tu_cs_emit(cs, 0);

      for (unsigned i = 0; i < num_units; i++)
         tu_cs_emit(cs, push_constants[i + offset]);
   }
}

template <chip CHIP>
static void
tu7_emit_shared_preamble_consts(
   struct tu_cs *cs,
   const struct tu_push_constant_range *shared_consts,
   uint32_t *push_constants)
{
   tu_cs_emit_pkt4(cs, SP_SHARED_CONSTANT_GFX_REG(CHIP, shared_consts->lo_dwords).reg,
                   shared_consts->dwords);
   tu_cs_emit_array(cs, push_constants + shared_consts->lo_dwords,
                    shared_consts->dwords);
}

static uint32_t
tu6_const_size(struct tu_cmd_buffer *cmd,
               const struct tu_push_constant_range *shared_consts,
               bool compute)
{
   uint32_t dwords = 0;

   if (shared_consts->type == IR3_PUSH_CONSTS_SHARED) {
      dwords += shared_consts->dwords + 4;
   } else if (shared_consts->type == IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
      dwords += shared_consts->dwords + 1;
   }

   bool ldgk = cmd->device->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk;
   bool load_shader_consts_via_preamble =
      cmd->device->physical_device->info->props.load_shader_consts_via_preamble;
   if (compute) {
      dwords +=
         tu6_user_consts_size(&cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state,
                              ldgk,
                              load_shader_consts_via_preamble,
                              MESA_SHADER_COMPUTE);
   } else {
      for (uint32_t type = MESA_SHADER_VERTEX; type <= MESA_SHADER_FRAGMENT; type++)
         dwords += tu6_user_consts_size(&cmd->state.shaders[type]->const_state,
                                        ldgk,
                                        load_shader_consts_via_preamble,
                                        static_cast<mesa_shader_stage>(type));
   }

   return dwords;
}

static void
fill_bindless_base_addresses(const struct tu_const_state *const_state,
                             struct tu_descriptor_state *descriptors,
                             uint64_t *addresses)
{
   assert(const_state->num_bindless_base_addresses <= MAX_SETS);

   for (unsigned i = 0; i < const_state->num_bindless_base_addresses; i++)
      addresses[i] = descriptors->set_iova[i] & ~0x3f;
}

static void
tu6_emit_bindless_base_addresses(struct tu_cs *cs,
                                 const struct tu_const_state *const_state,
                                 const struct ir3_const_state *ir_const_state,
                                 mesa_shader_stage type,
                                 struct tu_descriptor_state *descriptors)
{
   uint64_t addresses[MAX_SETS] = {0};
   fill_bindless_base_addresses(const_state, descriptors, addresses);

   uint32_t offset =
      ir_const_state->allocs.consts[IR3_CONST_ALLOC_BINDLESS_BASE_ADDRS]
         .offset_vec4;
   unsigned num_dwords = align(const_state->num_bindless_base_addresses * 2, 4);

   tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3 + num_dwords);
   tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(num_dwords / 4));
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   for (unsigned i = 0; i < const_state->num_bindless_base_addresses; i++)
      tu_cs_emit_qw(cs, addresses[i]);

   for (unsigned i = const_state->num_bindless_base_addresses * 2;
        i < num_dwords; i++)
      tu_cs_emit(cs, 0);
}

static void
tu7_emit_bindless_base_addresses(struct tu_cs *cs,
                                 const struct tu_const_state *const_state,
                                 mesa_shader_stage type,
                                 struct tu_descriptor_state *descriptors)
{
   uint64_t addresses[MAX_SETS] = {0};
   int ubo_offset = const_state->bindless_base_addrs_ubo.idx;
   if (ubo_offset < 0)
      return;

   fill_bindless_base_addresses(const_state, descriptors, addresses);

   /* A7XX TODO: Emit data via sub_cs instead of NOP */
   uint64_t iova = tu_cs_emit_data_nop(
      cs, reinterpret_cast<uint32_t *>(addresses), const_state->num_bindless_base_addresses * 2, 4);
   unsigned size_vec4s =
      DIV_ROUND_UP(const_state->num_bindless_base_addresses * 2, 4);

   tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 5);
   tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(ubo_offset) |
            CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
            CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
            CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
            CP_LOAD_STATE6_0_NUM_UNIT(1));
   tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
   tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
   tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));
}

static void
tu_emit_bindless_base_addresses(struct tu_cs *cs,
                                const struct tu_const_state *const_state,
                                const struct ir3_const_state *ir_const_state,
                                mesa_shader_stage type,
                                struct tu_descriptor_state *descriptors)
{
   if (!const_state->num_bindless_base_addresses)
      return;

   if (cs->device->physical_device->info->props.load_shader_consts_via_preamble) {
      tu7_emit_bindless_base_addresses(cs, const_state, type, descriptors);
   } else {
      tu6_emit_bindless_base_addresses(cs, const_state, ir_const_state, type,
                                       descriptors);
   }
}

template <chip CHIP>
static struct tu_draw_state
tu_emit_consts(struct tu_cmd_buffer *cmd, bool compute)
{
   uint32_t dwords = 0;
   const struct tu_push_constant_range *shared_consts =
      compute ? &cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state.push_consts :
      &cmd->state.program->shared_consts;

   dwords = tu6_const_size(cmd, shared_consts, compute);

   if (dwords == 0)
      return (struct tu_draw_state) {};

   struct tu_cs cs;
   tu_cs_begin_sub_stream(&cmd->sub_cs, dwords, &cs);

   if (shared_consts->type == IR3_PUSH_CONSTS_SHARED) {
      tu6_emit_shared_consts(&cs, shared_consts, cmd->push_constants, compute);
   } else if (shared_consts->type == IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
      tu7_emit_shared_preamble_consts<CHIP>(&cs, shared_consts, cmd->push_constants);
   }

   if (compute) {
      tu6_emit_per_stage_push_consts(
         &cs, &cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state,
         cmd->state.shaders[MESA_SHADER_COMPUTE]->variant->const_state,
         MESA_SHADER_COMPUTE, cmd->push_constants);
      tu_emit_inline_ubo(
         &cs, &cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state,
         cmd->state.shaders[MESA_SHADER_COMPUTE]->variant->const_state,
         cmd->state.shaders[MESA_SHADER_COMPUTE]->variant->constlen,
         MESA_SHADER_COMPUTE,
         tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_COMPUTE));
      tu_emit_bindless_base_addresses(
         &cs, &cmd->state.shaders[MESA_SHADER_COMPUTE]->const_state,
         cmd->state.shaders[MESA_SHADER_COMPUTE]->variant->const_state,
         MESA_SHADER_COMPUTE,
         tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_COMPUTE));
   } else {
      struct tu_descriptor_state *descriptors =
         tu_get_descriptors_state(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
      for (uint32_t type = MESA_SHADER_VERTEX; type <= MESA_SHADER_FRAGMENT; type++) {
         const struct tu_program_descriptor_linkage *link =
            &cmd->state.program->link[type];
         tu6_emit_per_stage_push_consts(&cs, &link->tu_const_state,
                                        &link->const_state,
                                        static_cast<mesa_shader_stage>(type),
                                        cmd->push_constants);
         tu_emit_inline_ubo(&cs, &link->tu_const_state,
                            &link->const_state, link->constlen,
                            static_cast<mesa_shader_stage>(type), descriptors);
         tu_emit_bindless_base_addresses(&cs, &link->tu_const_state,
                                         &link->const_state,
                                         static_cast<mesa_shader_stage>(type),
                                         descriptors);
      }
   }

   return tu_cs_end_draw_state(&cmd->sub_cs, &cs);
}

/* Returns true if stencil may be written when depth test fails.
 * This could be either from stencil written on depth test fail itself,
 * or stencil written on the stencil test failure where subsequent depth
 * test may also fail.
 */
static bool
tu6_stencil_written_on_depth_fail(
   const struct vk_stencil_test_face_state *face)
{
   switch (face->op.compare) {
   case VK_COMPARE_OP_ALWAYS:
      /* The stencil op always passes, no need to worry about failOp. */
      return face->op.depth_fail != VK_STENCIL_OP_KEEP;
   case VK_COMPARE_OP_NEVER:
      /* The stencil op always fails, so failOp will always be used. */
      return face->op.fail != VK_STENCIL_OP_KEEP;
   default:
      /* If the stencil test fails, depth may fail as well, so we can write
       * stencil when the depth fails if failOp is not VK_STENCIL_OP_KEEP.
       */
      return face->op.fail != VK_STENCIL_OP_KEEP ||
             face->op.depth_fail != VK_STENCIL_OP_KEEP;
   }
}

/* Returns true if the stencil write result may change based on the result of a
 * depth test.
 */
static bool
tu6_stencil_written_based_on_depth_test(
   const struct vk_stencil_test_face_state *face)
{
   switch (face->op.compare) {
   case VK_COMPARE_OP_ALWAYS:
      /* The stencil op always passes, no need to worry about failOp. */
      return face->op.depth_fail != VK_STENCIL_OP_KEEP ||
             face->op.pass != VK_STENCIL_OP_KEEP;
   case VK_COMPARE_OP_NEVER:
      /* The stencil op always fails, so failOp will always be used. */
      return face->op.fail != VK_STENCIL_OP_KEEP;
   default:
      /* If the stencil test fails, depth may fail as well, so we can write
       * stencil when the depth fails if failOp is not VK_STENCIL_OP_KEEP.
       */
      return face->op.fail != VK_STENCIL_OP_KEEP ||
             face->op.pass != VK_STENCIL_OP_KEEP ||
             face->op.depth_fail != VK_STENCIL_OP_KEEP;
   }
}

/* Various frontends (ANGLE, zink at least) will enable stencil testing with
 * what works out to be no-op writes.  Simplify what they give us into flags
 * that LRZ can use.
 */
static void
tu6_update_simplified_stencil_state(struct tu_cmd_buffer *cmd)
{
   const struct vk_depth_stencil_state *ds =
      &cmd->vk.dynamic_graphics_state.ds;
   bool stencil_test_enable = ds->stencil.test_enable;

   if (!stencil_test_enable) {
      cmd->state.stencil_front_write = false;
      cmd->state.stencil_back_write = false;
      cmd->state.stencil_written_on_depth_fail = false;
      cmd->state.stencil_written_based_on_depth_test = false;
      return;
   }

   bool stencil_front_writemask = ds->stencil.front.write_mask;
   bool stencil_back_writemask = ds->stencil.back.write_mask;

   VkStencilOp front_fail_op = static_cast<VkStencilOp>(ds->stencil.front.op.fail);
   VkStencilOp front_pass_op = static_cast<VkStencilOp>(ds->stencil.front.op.pass);
   VkStencilOp front_depth_fail_op = static_cast<VkStencilOp>(ds->stencil.front.op.depth_fail);
   VkStencilOp back_fail_op = static_cast<VkStencilOp>(ds->stencil.back.op.fail);
   VkStencilOp back_pass_op = static_cast<VkStencilOp>(ds->stencil.back.op.pass);
   VkStencilOp back_depth_fail_op = static_cast<VkStencilOp>(ds->stencil.back.op.depth_fail);

   bool stencil_front_op_writes =
      front_pass_op != VK_STENCIL_OP_KEEP ||
      front_fail_op != VK_STENCIL_OP_KEEP ||
      front_depth_fail_op != VK_STENCIL_OP_KEEP;

   bool stencil_back_op_writes =
      back_pass_op != VK_STENCIL_OP_KEEP ||
      back_fail_op != VK_STENCIL_OP_KEEP ||
      back_depth_fail_op != VK_STENCIL_OP_KEEP;

   cmd->state.stencil_front_write =
      stencil_front_op_writes && stencil_front_writemask;
   cmd->state.stencil_back_write =
      stencil_back_op_writes && stencil_back_writemask;
   cmd->state.stencil_written_on_depth_fail =
      (cmd->state.stencil_front_write &&
       tu6_stencil_written_on_depth_fail(&ds->stencil.front)) ||
      (cmd->state.stencil_back_write &&
       tu6_stencil_written_on_depth_fail(&ds->stencil.back));
   cmd->state.stencil_written_based_on_depth_test =
      (cmd->state.stencil_front_write &&
       tu6_stencil_written_based_on_depth_test(&ds->stencil.front)) ||
      (cmd->state.stencil_back_write &&
       tu6_stencil_written_based_on_depth_test(&ds->stencil.back));
}

static bool
tu6_writes_depth(struct tu_cmd_buffer *cmd, bool depth_test_enable)
{
   bool depth_write_enable =
      cmd->vk.dynamic_graphics_state.ds.depth.write_enable;

   VkCompareOp depth_compare_op = static_cast<VkCompareOp>(
      cmd->vk.dynamic_graphics_state.ds.depth.compare_op);

   bool depth_compare_op_writes = depth_compare_op != VK_COMPARE_OP_NEVER;

   return depth_test_enable && depth_write_enable && depth_compare_op_writes;
}

static bool
tu6_writes_stencil(struct tu_cmd_buffer *cmd)
{
   return cmd->state.stencil_front_write || cmd->state.stencil_back_write;
}

static bool
tu_fs_reads_dynamic_ds_input_attachment(struct tu_cmd_buffer *cmd,
                                        const struct tu_shader *fs)
{
   uint8_t depth_att = cmd->vk.dynamic_graphics_state.ial.depth_att;
   if (depth_att == MESA_VK_ATTACHMENT_UNUSED)
      return false;
   unsigned depth_idx = (depth_att == MESA_VK_ATTACHMENT_NO_INDEX) ? 0 : depth_att + TU_DYN_INPUT_ATT_OFFSET;
   return fs->fs.dynamic_input_attachments_used & (1u << depth_idx);
}

template <chip CHIP>
static void
tu6_build_depth_plane_z_mode(struct tu_cmd_buffer *cmd, struct tu_cs *cs)
{
   enum a6xx_ztest_mode zmode = A6XX_EARLY_Z;
   bool depth_test_enable = cmd->vk.dynamic_graphics_state.ds.depth.test_enable;
   bool stencil_test_enable = cmd->vk.dynamic_graphics_state.ds.stencil.test_enable;
   bool ds_test_enable = depth_test_enable || stencil_test_enable;
   bool depth_write = tu6_writes_depth(cmd, depth_test_enable);
   bool stencil_write = tu6_writes_stencil(cmd);
   const struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   const struct tu_render_pass *pass = cmd->state.pass;
   const struct tu_subpass *subpass = cmd->state.subpass;

   VkFormat depth_format = VK_FORMAT_UNDEFINED;
   if (subpass->depth_stencil_attachment.attachment != VK_ATTACHMENT_UNUSED)
      depth_format = pass->attachments[subpass->depth_stencil_attachment.attachment].format;

   bool fs_kill_fragments =
      fs->variant->has_kill ||
      /* EARLY_Z causes D/S to be written before FS but gl_SampleMask can
       * kill fragments, we cannot have EARLY_Z + gl_SampleMask + D/S writes.
       */
      fs->variant->writes_smask ||
      /* Alpha-to-coverage behaves like a discard. */
      cmd->vk.dynamic_graphics_state.ms.alpha_to_coverage_enable;

   if ((fs_kill_fragments ||
        (cmd->state.pipeline_feedback_loops & VK_IMAGE_ASPECT_DEPTH_BIT) ||
        (cmd->vk.dynamic_graphics_state.feedback_loops &
         VK_IMAGE_ASPECT_DEPTH_BIT) ||
        tu_fs_reads_dynamic_ds_input_attachment(cmd, fs)) &&
       (depth_write || stencil_write)) {
      zmode = A6XX_EARLY_Z_LATE_Z;
   }

   /* If there is explicit depth direction in FS writing gl_FragDepth
    * may be compatible with LRZ test.
    */
   if (cmd->state.lrz.enabled && fs->variant->writes_pos &&
       zmode == A6XX_EARLY_Z) {
      zmode = A6XX_EARLY_Z_LATE_Z;
   }

   /* "EARLY_Z + discard" would yield incorrect occlusion query result,
    * since Vulkan expects occlusion query to happen after fragment shader.
    */
   if (zmode == A6XX_EARLY_Z && fs_kill_fragments &&
       cmd->state.occlusion_query_may_be_running)
      zmode = A6XX_EARLY_Z_LATE_Z;

   VkCompareOp compare_op =
      cmd->vk.dynamic_graphics_state.ds.depth.compare_op;
   /* This state combination wedges something in GPU causing hang.
    * Forcing A6XX_LATE_Z prevents it. Prop driver does the same.
    */
   if (zmode == A6XX_EARLY_Z_LATE_Z && !depth_write &&
       cmd->state.occlusion_query_may_be_running &&
       (compare_op == VK_COMPARE_OP_ALWAYS ||
        compare_op == VK_COMPARE_OP_NEVER)) {
      zmode = A6XX_LATE_Z;
   }

   if (zmode == A6XX_EARLY_Z_LATE_Z &&
       (cmd->state.stencil_written_on_depth_fail || fs->fs.sample_shading ||
        !vk_format_has_depth(depth_format) || !ds_test_enable)) {
      zmode = A6XX_LATE_Z;
   }

   /* A630/A650 hangs with this combination of states. */
   if (CHIP == A6XX && zmode == A6XX_EARLY_Z_LATE_Z && depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT &&
       fs_kill_fragments)
      zmode = A6XX_LATE_Z;

   if (CHIP == A6XX && FD_QUIRK(cmd->device->physical_device->info, QCTDD05884411_stencil_toggle) &&
       zmode == A6XX_EARLY_Z_LATE_Z && depth_format == VK_FORMAT_D32_SFLOAT_S8_UINT && stencil_test_enable)
      zmode = A6XX_LATE_Z;

   if ((stencil_test_enable && depth_format == VK_FORMAT_S8_UINT) ||
       (ds_test_enable &&
        (fs->fs.lrz.force_late_z || cmd->state.lrz.force_late_z)))
      zmode = A6XX_LATE_Z;

   /* User defined early tests take precedence above all else */
   if (fs->variant->fs.early_fragment_tests)
      zmode = A6XX_EARLY_Z;

   /* FS bypass requires early Z */
   if (cmd->state.disable_fs)
      zmode = A6XX_EARLY_Z;

   tu_cs_emit_regs(cs, GRAS_SU_DEPTH_PLANE_CNTL(CHIP, .z_mode = zmode));
   tu_cs_emit_regs(cs, A6XX_RB_DEPTH_PLANE_CNTL(.z_mode = zmode));
}

static uint32_t
fs_params_offset(struct tu_cmd_buffer *cmd)
{
   const struct tu_program_descriptor_linkage *link =
      &cmd->state.program->link[MESA_SHADER_FRAGMENT];
   const struct ir3_const_state *const_state = &link->const_state;

   if (const_state->num_driver_params <= IR3_DP_FS_DYNAMIC)
      return 0;

   uint32_t param_offset =
      const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;

   if (param_offset + IR3_DP_FS_DYNAMIC / 4 >= link->constlen)
      return 0;

   return param_offset + IR3_DP_FS_DYNAMIC / 4;
}

static uint32_t
fs_params_size(struct tu_cmd_buffer *cmd)
{
   const struct tu_program_descriptor_linkage *link =
      &cmd->state.program->link[MESA_SHADER_FRAGMENT];
   const struct ir3_const_state *const_state = &link->const_state;

   return DIV_ROUND_UP(const_state->num_driver_params - IR3_DP_FS_DYNAMIC, 4);
}

struct apply_fs_params_state {
   unsigned num_consts;
   bool custom_resolve;
};

static void
fdm_apply_fs_params(struct tu_cmd_buffer *cmd,
                    struct tu_cs *cs,
                    void *data,
                    VkOffset2D common_bin_offset,
                    const VkOffset2D *hw_viewport_offsets,
                    unsigned views,
                    const struct tu_tile_config *config,
                    const VkRect2D *bins,
                    bool binning)
{
   const struct apply_fs_params_state *state =
      static_cast<const struct apply_fs_params_state *>(data);
   unsigned num_consts = state->num_consts;

   for (unsigned i = 0; i < DIV_ROUND_UP(num_consts, 2); i++) {
      /* FDM per layer may be enabled in the shader but not in the renderpass,
       * in which case views will be 1 and we have to replicate the one view
       * to all of the layers.
       */
      unsigned view = MIN2(i, views - 1);
      VkExtent2D tile_frag_area = config->frag_areas[view];
      VkRect2D bin = bins[MIN2(i, views - 1)];
      /* The space HW FragCoord (as well as viewport and scissor) is in is:
       *   - Without custom resolve, rendering space as usual.
       *   - With custom resolve to non-subsampled images, framebuffer
       *     space.
       *   - With custom resolve to subsampled images, subsampled space. Its
       *     origin is subsampled_pos.offset, and it may or may not be scaled
       *     down depending on whether the view is subsampled.
       *
       * For user FragCoord, we need to transform from this space to
       * framebuffer space. However the transform in the shader performs the
       * opposite, so we actually need to transform from framebuffer space to
       * this "custom rendering space". For GMEM FragCoord, we need to
       * transform this space to rendering space.
       */
      VkOffset2D tile_start = common_bin_offset;
      VkExtent2D rendering_frag_area = tile_frag_area;
      VkExtent2D gmem_frag_area = (VkExtent2D) { 1, 1 };
      if (state->custom_resolve) {
         if (config->custom_resolve_subsampled)
            tile_start = config->subsampled_pos[view].offset;
         else
            tile_start = bin.offset;
         if (!(config->subsampled_views & (1u << view)) ||
             !config->custom_resolve_subsampled) {
            rendering_frag_area = (VkExtent2D){ 1, 1 };
            gmem_frag_area = tile_frag_area;
         }
      }
      VkRect2D gmem_bin = bin;
      gmem_bin.offset = tile_start;

      VkOffset2D offset = tu_fdm_per_bin_offset(rendering_frag_area, bin, tile_start);
      VkOffset2D gmem_offset = tu_fdm_per_bin_offset(gmem_frag_area, gmem_bin,
                                                     common_bin_offset);

      tu_cs_emit(cs, rendering_frag_area.width);
      tu_cs_emit(cs, rendering_frag_area.height);
      tu_cs_emit(cs, fui(offset.x));
      tu_cs_emit(cs, fui(offset.y));

      if (i * 2 + 1 < num_consts) {
         tu_cs_emit(cs, fui(1. / gmem_frag_area.width));
         tu_cs_emit(cs, fui(1. / gmem_frag_area.height));
         tu_cs_emit(cs, fui(gmem_offset.x));
         tu_cs_emit(cs, fui(gmem_offset.y));
      }
   }
}

static void
tu_emit_fdm_params(struct tu_cmd_buffer *cmd,
                   struct tu_cs *cs, struct tu_shader *fs,
                   unsigned num_units)
{
   STATIC_ASSERT(IR3_DP_FS(frag_invocation_count) == IR3_DP_FS_DYNAMIC);
   tu_cs_emit(cs, fs->fs.sample_shading ?
              cmd->vk.dynamic_graphics_state.ms.rasterization_samples : 1);
   tu_cs_emit(cs, cmd->vk.dynamic_graphics_state.ms.alpha_to_coverage_enable);
   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);

   STATIC_ASSERT(IR3_DP_FS(frag_size) == IR3_DP_FS_DYNAMIC + 4);
   STATIC_ASSERT(IR3_DP_FS(frag_offset) == IR3_DP_FS_DYNAMIC + 6);
   if (num_units > 1) {
      if (fs->fs.has_fdm) {
         struct apply_fs_params_state state = {
            .num_consts = num_units - 1,
            .custom_resolve = cmd->state.subpass->custom_resolve,
         };
         tu_create_fdm_bin_patchpoint(cmd, cs, 4 * (num_units - 1),
                                      TU_FDM_SKIP_BINNING,
                                      fdm_apply_fs_params, state);
      } else {
         for (unsigned i = 0; i < DIV_ROUND_UP((num_units - 1), 2); i++) {
            tu_cs_emit(cs, 1);
            tu_cs_emit(cs, 1);
            tu_cs_emit(cs, fui(0.0f));
            tu_cs_emit(cs, fui(0.0f));
            if (i * 2 + 1 < num_units - 1) {
               tu_cs_emit(cs, fui(1.0));
               tu_cs_emit(cs, fui(1.0));
               tu_cs_emit(cs, fui(0.0));
               tu_cs_emit(cs, fui(0.0));
            }
         }
      }
   }
}

static void
tu6_emit_fs_params(struct tu_cmd_buffer *cmd)
{
   uint32_t offset = fs_params_offset(cmd);

   if (offset == 0) {
      cmd->state.fs_params = (struct tu_draw_state) {};
      return;
   }

   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   unsigned num_units = fs_params_size(cmd);

   if (fs->fs.has_fdm)
      tu_cs_set_writeable(&cmd->sub_cs, true);

   struct tu_cs cs;
   VkResult result = tu_cs_begin_sub_stream(&cmd->sub_cs, 4 + 4 * num_units, &cs);
   if (result != VK_SUCCESS) {
      tu_cs_set_writeable(&cmd->sub_cs, false);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_cs_emit_pkt7(&cs, CP_LOAD_STATE6_FRAG, 3 + 4 * num_units);
   tu_cs_emit(&cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
         CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
         CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
         CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_SHADER) |
         CP_LOAD_STATE6_0_NUM_UNIT(num_units));
   tu_cs_emit(&cs, 0);
   tu_cs_emit(&cs, 0);

   tu_emit_fdm_params(cmd, &cs, fs, num_units);

   cmd->state.fs_params = tu_cs_end_draw_state(&cmd->sub_cs, &cs);

   if (fs->fs.has_fdm)
      tu_cs_set_writeable(&cmd->sub_cs, false);
}

static void
tu7_emit_fs_params(struct tu_cmd_buffer *cmd)
{
   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   int ubo_offset = fs->const_state.fdm_ubo.idx;
   if (ubo_offset < 0) {
      cmd->state.fs_params = (struct tu_draw_state) {};
      return;
   }

   unsigned num_units = DIV_ROUND_UP(fs->const_state.fdm_ubo.size, 4);

   if (fs->fs.has_fdm)
      tu_cs_set_writeable(&cmd->sub_cs, true);

   struct tu_cs cs;
   VkResult result =
      tu_cs_begin_sub_stream_aligned(&cmd->sub_cs, num_units, 4, &cs);
   if (result != VK_SUCCESS) {
      tu_cs_set_writeable(&cmd->sub_cs, false);
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_emit_fdm_params(cmd, &cs, fs, num_units);

   struct tu_draw_state fdm_ubo = tu_cs_end_draw_state(&cmd->sub_cs, &cs);

   if (fs->fs.has_fdm)
      tu_cs_set_writeable(&cmd->sub_cs, false);

   result = tu_cs_begin_sub_stream(&cmd->sub_cs, 6, &cs);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   tu_cs_emit_pkt7(&cs, CP_LOAD_STATE6_FRAG, 5);
   tu_cs_emit(&cs,
              CP_LOAD_STATE6_0_DST_OFF(ubo_offset) |
              CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO)|
              CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
              CP_LOAD_STATE6_0_STATE_BLOCK(SB6_FS_SHADER) |
              CP_LOAD_STATE6_0_NUM_UNIT(1));
   tu_cs_emit(&cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
   tu_cs_emit(&cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
   tu_cs_emit_qw(&cs,
                 fdm_ubo.iova |
                 static_cast<uint64_t>(A6XX_UBO_1_SIZE(num_units)) << 32);

   cmd->state.fs_params = tu_cs_end_draw_state(&cmd->sub_cs, &cs);
}

static void
tu_emit_fs_params(struct tu_cmd_buffer *cmd)
{
   if (cmd->device->compiler->info->props.load_shader_consts_via_preamble)
      tu7_emit_fs_params(cmd);
   else
      tu6_emit_fs_params(cmd);
}

template<chip CHIP>
static void
tu_flush_dynamic_input_attachments(struct tu_cmd_buffer *cmd)
{
   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];

   if (fs->fs.read_only_input_attachments)
      cmd->state.rp.read_only_input_attachments = true;

   if (!fs->fs.dynamic_input_attachments_used)
      return;

   /* Input attachments may read data from a load op, so we have to invalidate
    * UCHE and force pending blits to complete unless we know it's already
    * been invalidated. This is the same as tu_subpass::feedback_invalidate
    * but for dynamic renderpasses.
    */
   if (!cmd->state.blit_cache_cleaned) {
      tu_feedback_invalidate<CHIP>(cmd);
   }
}


#include <mutex>
#include <unordered_map>
namespace {
struct PonsShaderProf {
   uint32_t stage;
   uint64_t calls;
   uint64_t units; /* verts or workgroups */
   uint64_t indirect;
   uint32_t instrs, nops, pre, ep, waves, stp, ldp, sstall, systall, pf, constlen;
   int32_t max_reg;
   uint32_t lx, ly, lz;
   char name[40];
   char blake3[16];
};
static int s_pons_gpu_prof = -1;
static std::mutex s_pons_prof_mtx;
static std::unordered_map<uint64_t, PonsShaderProf> s_pons_prof_map;
static uint64_t s_pons_prof_events = 0;

static inline bool pons_gpu_prof_enabled() {
   if (__builtin_expect(s_pons_gpu_prof < 0, 0)) {
      const char *v = getenv("TU_GPU_PROF");
      s_pons_gpu_prof = (v && v[0] == '1') ? 1 : 0;
   }
   return s_pons_gpu_prof == 1;
}

static void pons_prof_dump_locked() {
   FILE *f = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/gpu_prof_shaders.tsv", "w");
   if (!f) return;
   fprintf(f, "stage\tcalls\tunits\tindirect\tinstrs\tnops\tpre\tep\tmax_reg\twaves\tstp\tldp\tsstall\tsystall\tpf\tconstlen\tlx\tly\tlz\tname\tblake3\n");
   for (const auto &kv : s_pons_prof_map) {
      const auto &e = kv.second;
      fprintf(f, "%u\t%llu\t%llu\t%llu\t%u\t%u\t%u\t%u\t%d\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%s\t%s\n",
              e.stage, (unsigned long long)e.calls, (unsigned long long)e.units,
              (unsigned long long)e.indirect, e.instrs, e.nops, e.pre, e.ep,
              e.max_reg, e.waves, e.stp, e.ldp, e.sstall, e.systall, e.pf, e.constlen,
              e.lx, e.ly, e.lz, e.name, e.blake3);
   }
   fclose(f);
}

static void pons_prof_record(const struct ir3_shader_variant *v, uint64_t units, bool is_indirect) {
   if (!v) return;
   uint64_t key = ((uint64_t)v->type << 56) ^ (uint64_t)(uintptr_t)v;
   std::lock_guard<std::mutex> lk(s_pons_prof_mtx);
   auto it = s_pons_prof_map.find(key);
   if (it == s_pons_prof_map.end()) {
      PonsShaderProf e = {};
      e.stage = (uint32_t)v->type;
      e.instrs = v->info.instrs_count;
      e.nops = v->info.nops_count;
      e.pre = v->info.preamble_instrs_count;
      e.ep = v->info.early_preamble ? 1 : 0;
      e.max_reg = (int32_t)v->info.max_reg;
      e.waves = (uint32_t)v->info.max_waves;
      e.stp = v->info.stp_count;
      e.ldp = v->info.ldp_count;
      e.sstall = v->info.sstall;
      e.systall = v->info.systall;
      e.pf = v->num_sampler_prefetch;
      e.constlen = v->info.constlen;
      e.lx = v->local_size[0]; e.ly = v->local_size[1]; e.lz = v->local_size[2];
      snprintf(e.name, sizeof(e.name), "%s", v->name ? v->name : "?");
      snprintf(e.blake3, sizeof(e.blake3), "%.12s", v->blake3_str);
      it = s_pons_prof_map.emplace(key, e).first;
   }
   it->second.calls++;
   it->second.units += units;
   if (is_indirect) it->second.indirect++;
   if ((++s_pons_prof_events & 32767u) == 0u)
      pons_prof_dump_locked();
}
} // anonymous namespace

template <chip CHIP>
static VkResult
tu6_draw_common(struct tu_cmd_buffer *cmd,
                struct tu_cs *cs,
                bool indexed,
                /* note: draw_count is 0 for indirect */
                uint32_t draw_count)
{
   const struct tu_program_state *program = cmd->state.program;
   struct tu_render_pass_state *rp = &cmd->state.rp;
   if (__builtin_expect(pons_c4_mode() != 0, 0) && !cmd->pons_c4.in_region)   /* PONS v128 C4 */
      pons_c4_scan_draw<CHIP>(cmd);
   if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
      pons_c2h_scan_draw<CHIP>(cmd);
   if (__builtin_expect(pons_c5_mode() == 2, 0))   /* PONS v131 C5 */
      pons_c5_scan_draw<CHIP>(cmd);
   if (__builtin_expect(pons_csf_any_skip_mode(), 0)) /* PONS v131 CS */
      pons_csf_scan_draw<CHIP>(cmd);
   if (__builtin_expect(pons_sb_mode() == 2, 0))   /* PONS v133 SSR-Blur */
      pons_sb_scan_draw<CHIP>(cmd);
   if (__builtin_expect(pons_c2b_mode() != 0, 0) &&
       cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)   /* PONS v130 C2b */
      pons_c2b_note_draw(cmd);
   if (__builtin_expect(pons_gpu_prof_enabled(), 0)) {
      if (cmd->state.shaders[MESA_SHADER_FRAGMENT])
         pons_prof_record(cmd->state.shaders[MESA_SHADER_FRAGMENT]->variant, draw_count, draw_count == 0);
      if (cmd->state.shaders[MESA_SHADER_VERTEX])
         pons_prof_record(cmd->state.shaders[MESA_SHADER_VERTEX]->variant, draw_count, draw_count == 0);
   }

   trace_start_draw(
      &cmd->rp_trace, &cmd->draw_cs, cmd, draw_count,
      const_cast<char *>(program->stage_blake3[MESA_SHADER_VERTEX]),
      const_cast<char *>(program->stage_blake3[MESA_SHADER_TESS_CTRL]),
      const_cast<char *>(program->stage_blake3[MESA_SHADER_TESS_EVAL]),
      const_cast<char *>(program->stage_blake3[MESA_SHADER_GEOMETRY]),
      const_cast<char *>(program->stage_blake3[MESA_SHADER_FRAGMENT]));

   /* Emit state first, because it's needed for bandwidth calculations */
   uint32_t dynamic_draw_state_dirty = 0;
   if (!BITSET_IS_EMPTY(cmd->vk.dynamic_graphics_state.dirty) ||
       (cmd->state.dirty & ~TU_CMD_DIRTY_COMPUTE_DESC_SETS)) {
      dynamic_draw_state_dirty = tu_emit_draw_state<CHIP>(cmd);
   }

   /* Primitive restart value works in non-indexed draws, we have to disable
    * prim restart for such draws since we may read stale restart index.
    */
   if (cmd->state.last_draw_indexed != indexed) {
      cmd->state.last_draw_indexed = indexed;
      BITSET_SET(cmd->vk.dynamic_graphics_state.dirty,
                 MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE);
   }

   /* Fill draw stats for autotuner */
   {
      const struct tu_shader *fsh = cmd->state.shaders[MESA_SHADER_FRAGMENT];
      const struct ir3_shader_variant *fv = fsh ? fsh->variant : NULL;
      if (fv) {
         if (!rp->pons_first_fs_dwords)
            rp->pons_first_fs_dwords = fv->info.sizedwords;
         if (fv->info.sizedwords > rp->pons_max_fs_dwords)
            rp->pons_max_fs_dwords = fv->info.sizedwords;
      }
      {
         static int s_diag_ui = -1;
         if (s_diag_ui < 0) { const char *e = getenv("TU_DIAG_V112"); s_diag_ui = (e && e[0] == '1') ? 1 : 0; }
         if (__builtin_expect(s_diag_ui, 0) && rp->pons_top_fs[0] &&
             strstr(rp->pons_top_fs, "ac6cdd946453")) {
            static uint32_t s_ui_draws = 0;
            if (s_ui_draws < 400u) {
               const char *fn = (fv && fv->name && fv->name[0]) ? fv->name : ((fv && fv->blake3_str[0]) ? fv->blake3_str : "none");
               const struct vk_color_blend_state *cb = &cmd->vk.dynamic_graphics_state.cb;
               const struct vk_color_blend_attachment_state *att = (cb->attachment_count > 0) ? &cb->attachments[0] : NULL;
               VkRect2D sc = (cmd->vk.dynamic_graphics_state.vp.scissor_count > 0) ? cmd->vk.dynamic_graphics_state.vp.scissors[0] : (VkRect2D){{0,0},{0,0}};
               if (s_ui_draws >= 250u && s_ui_draws < 310u) {
                  const struct tu_shader *vsh = cmd->state.shaders[MESA_SHADER_VERTEX];
                  const struct ir3_shader_variant *vv = vsh ? vsh->variant : NULL;
                  const char *vn = (vv && vv->name && vv->name[0]) ? vv->name : ((vv && vv->blake3_str[0]) ? vv->blake3_str : "none");
                  fprintf(stderr, "[TU_DIAG_UI dr=%u rp_dr=%u] fs=%s vs=%s idx=%d cnt=%u dw=%u sc=%d,%d+%ux%u\n",
                          s_ui_draws, rp->drawcall_count, fn, vn, (int)indexed, draw_count,
                          fv ? fv->info.sizedwords : 0u,
                          sc.offset.x, sc.offset.y, sc.extent.width, sc.extent.height);
               }
               s_ui_draws++;
            }
         }
      }
      if (__builtin_expect(pons_rp_timing_enabled(), 0)) {
         if (!rp->pons_top_fs[0]) {
            const char *fn = (fv && fv->name && fv->name[0]) ? fv->name : ((fv && fv->blake3_str[0]) ? fv->blake3_str : "none");
            snprintf(rp->pons_top_fs, sizeof(rp->pons_top_fs), "%.15s", fn);
            const struct tu_render_pass *p = cmd->state.pass;
            if (p && p->attachment_count == 1 && !vk_format_has_depth(p->attachments[0].format)) {
               const auto &cb = cmd->vk.dynamic_graphics_state.cb;
               if (cb.attachment_count > 0) {
                  const auto &a0 = cb.attachments[0];
                  static uint32_t s_blend_logged = 0;
                  if (!strncmp(rp->pons_top_fs, "fs.ac6cdd94", 11) &&
                      __atomic_fetch_add(&s_blend_logged, 1u, __ATOMIC_RELAXED) < 8u) {
                     fprintf(stderr, "[TU_PONS_D0_BLEND] fs=%s be=%u sc=%u dc=%u cop=%u sa=%u da=%u aop=%u wm=0x%x a2c=%u\n",
                             rp->pons_top_fs, (unsigned)a0.blend_enable,
                             (unsigned)a0.src_color_blend_factor, (unsigned)a0.dst_color_blend_factor,
                             (unsigned)a0.color_blend_op,
                             (unsigned)a0.src_alpha_blend_factor, (unsigned)a0.dst_alpha_blend_factor,
                             (unsigned)a0.alpha_blend_op,
                             (unsigned)a0.write_mask,
                             (unsigned)cmd->vk.dynamic_graphics_state.ms.alpha_to_coverage_enable);
                  }
               }
            }
         }
         if (cmd->vk.dynamic_graphics_state.ms.alpha_to_coverage_enable) {
            rp->pons_a2c_draws++;
            static uint32_t s_a2c_logged = 0;
            if (__atomic_fetch_add(&s_a2c_logged, 1u, __ATOMIC_RELAXED) < 16u) {
               const char *fn = (fv && fv->name && fv->name[0]) ? fv->name : ((fv && fv->blake3_str[0]) ? fv->blake3_str : "none");
               fprintf(stderr, "[TU_PONS_A2C_DRAW] fs=%.15s dr=%u\n", fn, rp->drawcall_count);
            }
         }
      }
   }
   if (__builtin_expect(pons_rt_on(), 0))   /* PONS v121 G1 */
      pons_rt_draw<CHIP>(cmd, indexed, draw_count);
   rp->drawcall_count++;
   {
      static int s_fs_prof = -1;
      if (__builtin_expect(s_fs_prof < 0, 0)) {
         const char *v = getenv("TU_GPU_PROF");
         s_fs_prof = (v && v[0] == '2') ? 1 : 0;
      }
      if (__builtin_expect(s_fs_prof == 1, 0)) {
         struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
         const struct ir3_shader_variant *fv = fs ? fs->variant : NULL;
         const char *fname = (fv && fv->name && fv->name[0]) ? fv->name : ((fv && fv->blake3_str[0]) ? fv->blake3_str : "null_fs");
         uint32_t w = cmd->state.framebuffer ? cmd->state.framebuffer->width : cmd->state.render_areas[0].extent.width;
         uint32_t h = cmd->state.framebuffer ? cmd->state.framebuffer->height : cmd->state.render_areas[0].extent.height;
         uint32_t att = cmd->state.pass ? cmd->state.pass->attachment_count : 0;
         uint32_t waves = fv ? fv->info.max_waves : 0;
         uint32_t dwords = fv ? fv->info.sizedwords : 0;
         uint64_t rph = cmd->state.pass ? cmd->state.pass->autotune_hash : 0;
         static pthread_mutex_t s_fsp_mtx = PTHREAD_MUTEX_INITIALIZER;
         struct fsp_ent { uint64_t rph; uint32_t w, h, att, waves, dwords; uint64_t draws; char name[48]; };
         static struct fsp_ent s_fsp[512];
         static uint32_t s_fsp_n = 0;
         static uint64_t s_fsp_tot = 0;
         pthread_mutex_lock(&s_fsp_mtx);
         uint32_t found = s_fsp_n;
         for (uint32_t k = 0; k < s_fsp_n; k++) {
            if (s_fsp[k].rph == rph && s_fsp[k].w == w && s_fsp[k].h == h &&
                strncmp(s_fsp[k].name, fname, 47) == 0) {
               found = k; break;
            }
         }
         if (found < s_fsp_n) {
            s_fsp[found].draws++;
         } else if (s_fsp_n < 512) {
            struct fsp_ent *e = &s_fsp[s_fsp_n++];
            e->rph = rph; e->w = w; e->h = h; e->att = att; e->waves = waves; e->dwords = dwords; e->draws = 1;
            snprintf(e->name, sizeof(e->name), "%.47s", fname);
         }
         s_fsp_tot++;
         if ((s_fsp_tot % 1000u) == 0u) {
            FILE *ff = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/gpu_prof_fs.tsv", "w");
            if (ff) {
               fprintf(ff, "rp_base_hash\twxh\tatt\tdraws\twaves\tdwords\tfs_name\n");
               for (uint32_t k = 0; k < s_fsp_n; k++) {
                  fprintf(ff, "%016" PRIx64 "\t%ux%u\t%u\t%" PRIu64 "\t%u\t%u\t%s\n",
                          s_fsp[k].rph, s_fsp[k].w, s_fsp[k].h, s_fsp[k].att,
                          s_fsp[k].draws, s_fsp[k].waves, s_fsp[k].dwords, s_fsp[k].name);
               }
               fclose(ff);
            }
         }
         pthread_mutex_unlock(&s_fsp_mtx);
      }
   }

   rp->drawcall_bandwidth_per_sample_sum +=
      cmd->state.bandwidth.color_bandwidth_per_sample;

   /* add depth memory bandwidth cost */
   const uint32_t depth_bandwidth = cmd->state.bandwidth.depth_cpp_per_sample;
   if (cmd->vk.dynamic_graphics_state.ds.depth.write_enable)
      rp->drawcall_bandwidth_per_sample_sum += depth_bandwidth;
   if (cmd->vk.dynamic_graphics_state.ds.depth.test_enable)
      rp->drawcall_bandwidth_per_sample_sum += depth_bandwidth;

   /* add stencil memory bandwidth cost */
   const uint32_t stencil_bandwidth =
      cmd->state.bandwidth.stencil_cpp_per_sample;
   if (cmd->vk.dynamic_graphics_state.ds.stencil.test_enable)
      rp->drawcall_bandwidth_per_sample_sum += stencil_bandwidth * 2;

   if (cmd->state.dirty & TU_CMD_DIRTY_FS)
      tu_flush_dynamic_input_attachments<CHIP>(cmd);

   tu_emit_cache_flush_renderpass<CHIP>(cmd);

  if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX) ||
      (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      bool primitive_restart_enabled =
         cmd->vk.dynamic_graphics_state.ia.primitive_restart_enable;

      bool primitive_restart = primitive_restart_enabled && indexed;
      bool provoking_vtx_last =
         cmd->vk.dynamic_graphics_state.rs.provoking_vertex ==
         VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT;

      uint32_t primitive_cntl_0 =
         PC_CNTL(CHIP, .primitive_restart = primitive_restart,
                 .provoking_vtx_last = provoking_vtx_last)
            .value;
      tu_cs_emit_regs(cs, PC_CNTL(CHIP, .dword = primitive_cntl_0));
      if (CHIP >= A7XX) {
         tu_cs_emit_regs(cs, VPC_PC_CNTL(CHIP, .dword = primitive_cntl_0));
      }
   }

   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_IA_PRIMITIVE_RESTART_INDEX) ||
       (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      tu_cs_emit_regs(cs, PC_RESTART_INDEX(CHIP,
         cmd->vk.dynamic_graphics_state.ia.primitive_restart_index));
   }

   if (FD_QUIRK(cmd->device->physical_device->info, QCTDD10497382_rt_workaround) &&
       cmd->state.program->uses_ray_intersection) {
      tu_set_render_mode<CHIP>(cs, { .shader_uses_rt = true });
   }

   /* Early exit if there is nothing to emit, saves CPU cycles */
   uint32_t dirty = cmd->state.dirty;
   if (!dynamic_draw_state_dirty && !(dirty & ~TU_CMD_DIRTY_COMPUTE_DESC_SETS))
      return VK_SUCCESS;

   struct tu_tess_params *tess_params = &cmd->state.tess_params;
   if ((dirty & TU_CMD_DIRTY_TESS_PARAMS) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_TS_DOMAIN_ORIGIN) ||
       (dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      bool tess_upper_left_domain_origin =
         static_cast<VkTessellationDomainOrigin>(cmd->vk.dynamic_graphics_state.ts.domain_origin) ==
         VK_TESSELLATION_DOMAIN_ORIGIN_UPPER_LEFT;
      tu_cs_emit_regs(cs, PC_DS_PARAM(CHIP,
            .spacing = tess_params->spacing,
            .output = tess_upper_left_domain_origin ?
               tess_params->output_upper_left :
               tess_params->output_lower_left));
   }

   if (((cmd->state.dirty & (TU_CMD_DIRTY_TES | TU_CMD_DIRTY_TCS)) ||
        BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                    MESA_VK_DYNAMIC_TS_PATCH_CONTROL_POINTS)) &&
       cmd->state.shaders[MESA_SHADER_TESS_CTRL]->variant) {
      const struct tu_shader *tes = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
      const struct tu_shader *tcs = cmd->state.shaders[MESA_SHADER_TESS_CTRL];

      /* maximum number of patches that can fit in tess factor/param buffers */
      uint32_t subdraw_size =
         tcs->variant->output_size != 0
            ? MIN2(
                 TU_TESS<CHIP>::FACTOR_SIZE /
                    ir3_tess_factor_stride(tes->variant->key.tessellation),
                 TU_TESS<CHIP>::PARAM_SIZE / (tcs->variant->output_size * 4))
            : 0;

      /* For gen8 tess_bo is sized for two draws, adjust subdraw size accordingly: */
      if (CHIP >= A8XX)
         subdraw_size /= 2;

      /* convert from # of patches to draw count */
      subdraw_size *= cmd->vk.dynamic_graphics_state.ts.patch_control_points;

      tu_cs_emit_pkt7(cs, CP_SET_SUBDRAW_SIZE, 1);
      tu_cs_emit(cs, subdraw_size);
   }

   bool dirty_lrz =
      (dirty & (TU_CMD_DIRTY_LRZ | TU_CMD_DIRTY_DISABLE_FS)) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_DEPTH_WRITE_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_DEPTH_BOUNDS_TEST_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_STENCIL_TEST_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_STENCIL_OP) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_DS_STENCIL_WRITE_MASK) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
      BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                  MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE);

   if (dirty_lrz) {
      struct tu_cs cs;
      uint32_t size = 8 +
                      (cmd->device->physical_device->info->props.lrz_track_quirk ? 2 : 0) +
                      (CHIP >= A7XX ? 2 : 0); // A7XX has extra packets from LRZ_CNTL2.

      cmd->state.lrz_and_depth_plane_state =
         tu_cs_draw_state(&cmd->sub_cs, &cs, size);
      tu6_update_simplified_stencil_state(cmd);
      tu6_emit_lrz<CHIP>(cmd, &cs);
      tu6_build_depth_plane_z_mode<CHIP>(cmd, &cs);
   }

   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE)) {
      if (cmd->vk.dynamic_graphics_state.feedback_loops &&
          !cmd->state.rp.disable_gmem) {
         perf_debug(
            cmd->device,
            "Disabling gmem due to VK_EXT_attachment_feedback_loop_layout");
         cmd->state.rp.disable_gmem = true;
         cmd->state.rp.force_render_mode_reason =
            "MESA_VK_DYNAMIC_ATTACHMENT_FEEDBACK_LOOP_ENABLE";
      }
   }

   if (dirty & TU_CMD_DIRTY_SHADER_CONSTS)
      cmd->state.shader_const = tu_emit_consts<CHIP>(cmd, false);

   if (dirty & TU_CMD_DIRTY_DESC_SETS)
      tu6_emit_descriptor_sets<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

   if ((dirty & TU_CMD_DIRTY_VERTEX_BUFFERS) && pons_vb_fast_enabled()) {
      struct tu_cs vb_cs;
      cmd->state.vertex_buffers.size = 4 * cmd->state.max_vbs_bound;
      cmd->state.vertex_buffers.iova =
         tu_cs_draw_state(&cmd->sub_cs, &vb_cs, cmd->state.vertex_buffers.size).iova;
      for (uint32_t i = 0; i < cmd->state.max_vbs_bound; i++) {
         tu_cs_emit_regs(&vb_cs,
                         A6XX_VFD_VERTEX_BUFFER_BASE(i, .qword = cmd->state.vb[i].base),
                         A6XX_VFD_VERTEX_BUFFER_SIZE(i, cmd->state.vb[i].size));
      }
   }

   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_RS_LINE_MODE) ||
       (cmd->state.dirty & TU_CMD_DIRTY_TES) ||
       (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      tu6_update_msaa_disable<CHIP>(cmd);
   }

   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       (cmd->state.dirty & TU_CMD_DIRTY_DRAW_STATE)) {
      tu6_update_msaa<CHIP>(cmd);
   }

   bool dirty_fs_params = false;
   if (BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_MS_RASTERIZATION_SAMPLES) ||
       BITSET_TEST(cmd->vk.dynamic_graphics_state.dirty,
                   MESA_VK_DYNAMIC_MS_ALPHA_TO_COVERAGE_ENABLE) ||
       (cmd->state.dirty & (TU_CMD_DIRTY_PROGRAM | TU_CMD_DIRTY_FDM))) {
      tu_emit_fs_params(cmd);
      dirty_fs_params = true;
   }

   /* for the first draw in a renderpass, re-emit all the draw states
    *
    * and if a draw-state disabling path (CmdClearAttachments 3D fallback) was
    * used, then draw states must be re-emitted. note however this only happens
    * in the sysmem path, so this can be skipped this for the gmem path (TODO)
    *
    * the two input attachment states are excluded because secondary command
    * buffer doesn't have a state ib to restore it, and not re-emitting them
    * is OK since CmdClearAttachments won't disable/overwrite them
    */
   if (dirty & TU_CMD_DIRTY_DRAW_STATE) {
      tu_pipeline_update_rp_state(&cmd->state);

      tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3 * (TU_DRAW_STATE_COUNT - 2));

      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_PROGRAM_CONFIG, program->config_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS, program->vs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_BINNING, program->vs_binning_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_HS, program->hs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DS, program->ds_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_GS, program->gs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_GS_BINNING, program->gs_binning_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_FS, program->fs_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VPC, program->vpc_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_PRIM_MODE_GMEM, cmd->state.prim_order_gmem);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_CONST, cmd->state.shader_const);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DESC_SETS, cmd->state.desc_sets);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DESC_SETS_LOAD, cmd->state.load_state);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VB, cmd->state.vertex_buffers);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, cmd->state.vs_params);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_FS_PARAMS, cmd->state.fs_params);
      tu_cs_emit_draw_state(cs, TU_DRAW_STATE_LRZ_AND_DEPTH_PLANE, cmd->state.lrz_and_depth_plane_state);

      for (uint32_t i = 0; i < ARRAY_SIZE(cmd->state.dynamic_state); i++) {
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DYNAMIC + i,
                               cmd->state.dynamic_state[i]);
      }
   } else {
      /* emit draw states that were just updated */
      uint32_t draw_state_count =
         util_bitcount(dynamic_draw_state_dirty) +
         ((dirty & TU_CMD_DIRTY_SHADER_CONSTS) ? 1 : 0) +
         ((dirty & TU_CMD_DIRTY_DESC_SETS) ? 1 : 0) +
         ((dirty & TU_CMD_DIRTY_VERTEX_BUFFERS) ? 1 : 0) +
         ((dirty & TU_CMD_DIRTY_VS_PARAMS) ? 1 : 0) +
         (dirty_fs_params ? 1 : 0) +
         (dirty_lrz ? 1 : 0);

      if (draw_state_count > 0)
         tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3 * draw_state_count);

      if (dirty & TU_CMD_DIRTY_SHADER_CONSTS)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_CONST, cmd->state.shader_const);
      if (dirty & TU_CMD_DIRTY_DESC_SETS) {
         /* tu6_emit_descriptor_sets emitted the cmd->state.desc_sets draw state. */
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DESC_SETS_LOAD, cmd->state.load_state);
      }
      if (dirty & TU_CMD_DIRTY_VERTEX_BUFFERS)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VB, cmd->state.vertex_buffers);
      u_foreach_bit (i, dynamic_draw_state_dirty) {
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_DYNAMIC + i,
                               cmd->state.dynamic_state[i]);
      }
      if (dirty & TU_CMD_DIRTY_VS_PARAMS)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, cmd->state.vs_params);
      if (dirty_fs_params)
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_FS_PARAMS, cmd->state.fs_params);
      if (dirty_lrz) {
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_LRZ_AND_DEPTH_PLANE, cmd->state.lrz_and_depth_plane_state);
      }
   }

   tu_cs_sanity_check(cs);

   /* There are too many graphics dirty bits to list here, so just list the
    * bits to preserve instead. The only things not emitted here are
    * compute-related state.
    */
   cmd->state.dirty &= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   BITSET_ZERO(cmd->vk.dynamic_graphics_state.dirty);
   return VK_SUCCESS;
}

static uint32_t
tu_draw_initiator(struct tu_cmd_buffer *cmd, enum pc_di_src_sel src_sel)
{
   enum pc_di_primtype primtype =
      tu6_primtype(static_cast<VkPrimitiveTopology>(cmd->vk.dynamic_graphics_state.ia.primitive_topology));

   if (primtype == DI_PT_PATCHES0)
      primtype = static_cast<enum pc_di_primtype>(primtype +
                                        cmd->vk.dynamic_graphics_state.ts.patch_control_points);

   uint32_t initiator =
      CP_DRAW_INDX_OFFSET_0_PRIM_TYPE(primtype) |
      CP_DRAW_INDX_OFFSET_0_SOURCE_SELECT(src_sel) |
      CP_DRAW_INDX_OFFSET_0_INDEX_SIZE(static_cast<enum a4xx_index_size>(cmd->state.index_size)) |
      CP_DRAW_INDX_OFFSET_0_VIS_CULL(USE_VISIBILITY);

   if (cmd->state.shaders[MESA_SHADER_GEOMETRY]->variant)
      initiator |= CP_DRAW_INDX_OFFSET_0_GS_ENABLE;

   const struct tu_shader *tes = cmd->state.shaders[MESA_SHADER_TESS_EVAL];
   if (tes->variant) {
      switch (tes->variant->key.tessellation) {
      case IR3_TESS_TRIANGLES:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_TRIANGLES) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      case IR3_TESS_ISOLINES:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_ISOLINES) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      case IR3_TESS_QUADS:
         initiator |= CP_DRAW_INDX_OFFSET_0_PATCH_TYPE(TESS_QUADS) |
                      CP_DRAW_INDX_OFFSET_0_TESS_ENABLE;
         break;
      }
   }
   return initiator;
}


static uint32_t
vs_params_offset(struct tu_cmd_buffer *cmd)
{
   const struct tu_program_descriptor_linkage *link =
      &cmd->state.program->link[MESA_SHADER_VERTEX];
   const struct ir3_const_state *const_state = &link->const_state;

   uint32_t param_offset =
      const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;

   if (!ir3_const_can_upload(&const_state->allocs,
                             IR3_CONST_ALLOC_DRIVER_PARAMS, link->constlen))
      return 0;

   /* this layout is required by CP_DRAW_INDIRECT_MULTI */
   STATIC_ASSERT(IR3_DP_VS(draw_id) == 0);
   STATIC_ASSERT(IR3_DP_VS(vtxid_base) == 1);
   STATIC_ASSERT(IR3_DP_VS(instid_base) == 2);
   STATIC_ASSERT(sizeof(struct ir3_driver_params_vs) % 16 == 0);
   STATIC_ASSERT(sizeof(struct ir3_driver_params_vs) == 40 * sizeof(uint32_t));
   /* SW multiview relies on view_index living in the second vec4 (dword 5)
    * so that it survives the zeroing of dwords 0-3 that
    * CP_DRAW_INDIRECT_MULTI does at DST_OFF for indirect draws.
    */
   STATIC_ASSERT(IR3_DP_VS(view_index) == 5);
   STATIC_ASSERT(IR3_DP_VS(draw_id_offset) == 6);

   /* 0 means disabled for CP_DRAW_INDIRECT_MULTI */
   assert(param_offset != 0);

   return param_offset;
}

static struct ir3_driver_params_vs
tu6_build_driver_params_vs(uint32_t draw_id,
                           uint32_t vertex_offset,
                           uint32_t first_instance,
                           uint32_t view_index,
                           uint32_t draw_id_offset)
{
   return (struct ir3_driver_params_vs) {
      .draw_id = draw_id,
      .vtxid_base = vertex_offset,
      .instid_base = first_instance,
      .view_index = view_index,
      .draw_id_offset = draw_id_offset,
   };
}

static void
tu6_get_driver_params_ubo_info(struct tu_cmd_buffer *cmd,
                               int32_t *driver_params_ubo_idx,
                               uint32_t *driver_params_size_vec4)
{
   const struct tu_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   const struct ir3_shader_variant *variant = vs->variant;
   const struct ir3_const_state *const_state = variant->const_state;

   *driver_params_ubo_idx = const_state->driver_params_ubo.idx;
   *driver_params_size_vec4 = DIV_ROUND_UP(const_state->driver_params_ubo.size, 4);
}

static void
tu6_emit_driver_params_ubo(struct tu_cs *cs,
                           uint64_t driver_params_iova,
                           int32_t driver_params_ubo_idx,
                           uint32_t driver_params_size_vec4)
{
   tu_cs_emit_pkt7(cs, CP_LOAD_STATE6_GEOM, 5);
   tu_cs_emit(cs,
              CP_LOAD_STATE6_0_DST_OFF(driver_params_ubo_idx) |
              CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
              CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
              CP_LOAD_STATE6_0_STATE_BLOCK(SB6_VS_SHADER) |
              CP_LOAD_STATE6_0_NUM_UNIT(1));

   tu_cs_emit(cs, 0);
   tu_cs_emit(cs, 0);
   tu_cs_emit_qw(cs, driver_params_iova |
                 ((uint64_t)A6XX_UBO_1_SIZE(driver_params_size_vec4) << 32));
}

static bool
tu6_allocate_driver_params_vs(struct tu_cmd_buffer *cmd,
                              const struct ir3_driver_params_vs *params,
                              uint64_t *iova)
{
   const unsigned num_vec4 = DIV_ROUND_UP(sizeof(*params), 16);
   struct tu_cs_memory mem;
   VkResult result = tu_cs_alloc(&cmd->sub_cs, num_vec4, 4, &mem);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return false;
   }

   memcpy(mem.map, params, sizeof(*params));
   *iova = mem.iova;
   return true;
}

static void
tu6_emit_driver_params_consts(struct tu_cs *cs,
                              uint32_t offset,
                              unsigned num_vec4,
                              uint64_t consts_iova)
{
   tu_cs_emit_pkt7(cs, CP_LOAD_STATE6_GEOM, 3);
   tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
                   CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                   CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                   CP_LOAD_STATE6_0_STATE_BLOCK(SB6_VS_SHADER) |
                   CP_LOAD_STATE6_0_NUM_UNIT(num_vec4));
   tu_cs_emit_qw(cs, consts_iova);
}

static void
tu6_emit_vs_params(struct tu_cmd_buffer *cmd,
                   struct tu_cs *indirect_draw_cs,
                   uint32_t draw_id,
                   uint32_t vertex_offset,
                   uint32_t first_instance,
                   uint32_t draw_id_offset = 0,
                   bool indirect = false)
{
   uint32_t offset = vs_params_offset(cmd);

   const bool lower_draw_id = cmd->device->compiler->options.lower_draw_id;
   const bool load_shader_consts_via_preamble =
      cmd->device->physical_device->info->props.load_shader_consts_via_preamble;

   /* When emulating multiview in software the current view index is passed to
    * the VS as a driver param, see tu_sw_multiview_draw(). It lives in the
    * second vec4 so that CP_DRAW_INDIRECT_MULTI, which overwrites the first
    * vec4 at DST_OFF, cannot clobber it.
    */
   const bool sw_multiview = cmd->state.sw_multiview;
   const uint32_t view_index = sw_multiview ? cmd->state.sw_view_index : 0;
   const unsigned num_vec4 = (sw_multiview || lower_draw_id) ? 2 : 1;

   /* Beside re-emitting params when they are changed, we should re-emit
    * them after constants are invalidated via SP_UPDATE_CNTL or after we
    * emit an empty vs params.
    */
   if (!(cmd->state.dirty & (TU_CMD_DIRTY_DRAW_STATE | TU_CMD_DIRTY_VS_PARAMS |
                             TU_CMD_DIRTY_PROGRAM)) &&
       !cmd->state.last_vs_params.empty &&
       (offset == 0 || draw_id == cmd->state.last_vs_params.draw_id) &&
       vertex_offset == cmd->state.last_vs_params.vertex_offset &&
       first_instance == cmd->state.last_vs_params.first_instance &&
       sw_multiview == cmd->state.last_vs_params.sw_multiview &&
       view_index == cmd->state.last_vs_params.view_index &&
       draw_id_offset == cmd->state.last_vs_params.draw_id_offset &&
       indirect == cmd->state.last_vs_params.indirect) {
      return;
   }

   struct ir3_driver_params_vs params = tu6_build_driver_params_vs(
      draw_id, vertex_offset, first_instance, view_index, draw_id_offset);

   uint64_t iova = 0;
   int32_t driver_params_ubo_idx = -1;
   uint32_t driver_params_size_vec4 = 0;
   bool need_ubo = load_shader_consts_via_preamble;
   const bool need_consts = !load_shader_consts_via_preamble || !indirect;

   if (offset) {
      if (need_ubo) {
         tu6_get_driver_params_ubo_info(cmd, &driver_params_ubo_idx,
                                        &driver_params_size_vec4);
         need_ubo = driver_params_ubo_idx >= 0 && driver_params_size_vec4 > 0;
      }

      if (need_ubo || need_consts) {
         if (!tu6_allocate_driver_params_vs(cmd, &params, &iova)) {
            return;
         }
      }
   }

   uint32_t vs_params_size = 0;
   if (!indirect)
      vs_params_size += 3; /* VFD regs (3) */
   if (offset) {
      if (need_consts)
         vs_params_size += 4; /* CONSTS packet (4) */
      if (need_ubo)
         vs_params_size += 6; /* UBO packet (6) */
   }

   struct tu_cs cs;
   VkResult result = tu_cs_begin_sub_stream(&cmd->sub_cs, vs_params_size, &cs);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   if (!indirect) {
      tu_cs_emit_regs(&cs,
                      A6XX_VFD_INDEX_OFFSET(vertex_offset),
                      A6XX_VFD_INSTANCE_START_OFFSET(first_instance));
   }

   /* It is implemented as INDIRECT load even on a750+ because with UBO
    * lowering it would be tricky to get const offset for to use in multidraw,
    * also we would need to ensure the offset is not 0.
    */
   if (offset) {
      if (need_ubo) {
         tu6_emit_driver_params_ubo(&cs, iova,
                             driver_params_ubo_idx, driver_params_size_vec4);
      }
      if (need_consts)
         tu6_emit_driver_params_consts(&cs, offset,
                                       need_ubo ? 1 : num_vec4, iova);
   }

   cmd->state.last_vs_params.vertex_offset = vertex_offset;
   cmd->state.last_vs_params.first_instance = first_instance;
   cmd->state.last_vs_params.draw_id = draw_id;
   cmd->state.last_vs_params.view_index = view_index;
   cmd->state.last_vs_params.draw_id_offset = draw_id_offset;
   cmd->state.last_vs_params.sw_multiview = sw_multiview;
   cmd->state.last_vs_params.indirect = indirect;
   cmd->state.last_vs_params.empty = false;

   struct tu_cs_entry entry = tu_cs_end_sub_stream(&cmd->sub_cs, &cs);
   cmd->state.vs_params = (struct tu_draw_state) {entry.bo->iova + entry.offset, entry.size / 4};

   cmd->state.dirty |= TU_CMD_DIRTY_VS_PARAMS;

   if (need_ubo && indirect_draw_cs) {
      tu_cs_emit_pkt7(indirect_draw_cs, CP_SET_DRAW_STATE, 3);
      tu_cs_emit_draw_state(indirect_draw_cs, TU_DRAW_STATE_VS_PARAMS,
                            cmd->state.vs_params);
   }
}

template <chip CHIP>
static void
tu6_emit_empty_vs_params(struct tu_cmd_buffer *cmd)
{
   if (cmd->state.sw_multiview && vs_params_offset(cmd)) {
      /* We still have to upload the view index of the current replay. Skip the
       * VFD registers though: CP_DRAW_INDIRECT_MULTI sources VFD_INDEX_OFFSET
       * and VFD_INSTANCE_START_OFFSET from the indirect buffer, and a draw
       * state writing them would clobber those values.
       */
      tu6_emit_vs_params(cmd, NULL, 0, 0, 0, 0, /* indirect = */ true);
      return;
   }

   if (cmd->state.last_vs_params.empty)
      return;

   if (cmd->device->physical_device->info->props.load_shader_consts_via_preamble) {
      struct tu_cs cs;
      cmd->state.vs_params = tu_cs_draw_state(&cmd->sub_cs, &cs, 2);

      /* CP_LOAD_STATE6_GEOM from previous draws can override consts loaded for
       * indirect draws, causing problems like incorrect vertex index computation.
       * VS state invalidation avoids that.
       */
      tu_cs_emit_regs(&cs, SP_UPDATE_CNTL(CHIP,
         .vs_state = true));
      assert(cs.cur == cs.end);
   } else {
      cmd->state.vs_params = (struct tu_draw_state) {};
   }
   cmd->state.dirty |= TU_CMD_DIRTY_VS_PARAMS;

   cmd->state.last_vs_params.empty = true;
}

/* ==== PONS v122 C1: tonemap draw, orig + fused regions (secondary) ======= */
template <chip CHIP>
static void
pons_c1_emit_draw(struct tu_cmd_buffer *cmd, uint32_t vertexCount,
                  uint32_t instanceCount, uint32_t firstVertex,
                  uint32_t firstInstance)
{
   struct tu_cs *cs = &cmd->draw_cs;
   tu6_emit_vs_params(cmd, NULL, 0, firstVertex, firstInstance);
   tu6_draw_common<CHIP>(cmd, cs, false, vertexCount);
   tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
   tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
   tu_cs_emit(cs, instanceCount);
   tu_cs_emit(cs, vertexCount);
   trace_end_draw(&cmd->rp_trace, cs);
}

/* PONS v126: where the tonemap FS reads the CAS output u0 */
struct pons_c1_loc {
   uint32_t set, binding, elem, desc;   /* desc = bindless descriptor index */
};

/* PONS v127: the image descriptor whose base address is va among the bound
 * graphics sets (set S skipped): exactly one SAMPLED_IMAGE may hold it and
 * no other image-type descriptor may alias it.  Shared by C1 (CAS output u0)
 * and C2 (bloom RT). */
template <chip CHIP>
static const char *
pons_fuse_find_sampled(struct tu_cmd_buffer *cmd, uint64_t va, unsigned S,
                       struct pons_c1_loc *loc, const char *what)
{
   static __thread char s_m[160];
   if (!va) {
      snprintf(s_m, sizeof(s_m), "%s iova is 0", what);
      return s_m;
   }
   struct tu_descriptor_state *ds =
      &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   unsigned hits = 0, other = 0, scanned = 0;
   for (unsigned s = 0; s < ds->max_sets_bound && s < MAX_SETS; s++) {
      const struct tu_descriptor_set *set = ds->sets[s];
      if (s == S || !set || !set->layout || !set->mapped_ptr)
         continue;
      const struct tu_descriptor_set_layout *L = set->layout;
      for (uint32_t b = 0; b < L->binding_count; b++) {
         const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
         const bool sampled = B->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
         if (!sampled && B->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             B->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
             B->type != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
            continue;
         for (uint32_t e = 0; e < B->array_size; e++) {
            const uint32_t off = B->offset + e * B->size;
            if (off % desc_bytes || off + desc_bytes > set->size)
               break;
            if (++scanned > 4096) {
               snprintf(s_m, sizeof(s_m), "too many image descriptors bound to scan for %s",
                        what);
               return s_m;
            }
            if (tu_desc_get_addr<CHIP>(set->mapped_ptr + off / 4) != va)
               continue;
            if (!sampled) {
               other++;
            } else if (hits++ == 0) {
               loc->set = s;
               loc->binding = b;
               loc->elem = e;
               loc->desc = off / desc_bytes;
            }
         }
      }
   }
   if (hits == 1 && !other)
      return NULL;
   snprintf(s_m, sizeof(s_m), "%s in %u sampled-image + %u other image descriptors, "
            "expected 1 + 0 (sets bound=%u, %u descriptors scanned)",
            what, hits, other, ds->max_sets_bound, scanned);
   return s_m;
}

template <chip CHIP>
static const char *
pons_c1_check_draw(struct tu_cmd_buffer *cmd, uint64_t u0, uint32_t W, uint32_t H,
                   unsigned S, struct pons_c1_loc *loc)
{
   const struct vk_dynamic_graphics_state *dy = &cmd->vk.dynamic_graphics_state;
   const struct vk_render_pass_state *rp = &cmd->state.vk_rp;
   if (rp->color_attachment_count != 1 ||
       rp->color_attachment_formats[0] != VK_FORMAT_R8G8B8A8_UNORM ||
       rp->depth_attachment_format != VK_FORMAT_UNDEFINED ||
       rp->stencil_attachment_format != VK_FORMAT_UNDEFINED)
      return "tonemap RT layout is not 1 x RGBA8_UNORM";
   if (dy->vp.viewport_count < 1 || dy->vp.scissor_count < 1)
      return "no viewport/scissor";
   const VkViewport &v = dy->vp.viewports[0];
   const float fw = (float) W, fh = (float) H;
   if (v.x != 0.0f || v.width != fw ||
       !((v.y == 0.0f && v.height == fh) || (v.y == fh && v.height == -fh)))
      return "viewport is not full-screen";
   const VkRect2D &sc = dy->vp.scissors[0];
   if (sc.offset.x || sc.offset.y || sc.extent.width < W || sc.extent.height < H)
      return "scissor is not full-screen";
   /* PONS v122e: blend / write mask / a2c are not checked: the fused draw
    * reuses the exact same fixed-function state and only swaps the FS, whose
    * outputs are bit-identical (G2), so the RB result is identical too.
    * (dynamic cb state reads write_mask=0 for some DXVK pipelines.) */
   if (dy->ms.rasterization_samples > VK_SAMPLE_COUNT_1_BIT)
      return "MSAA";
   /* PONS v126: find the armed u0 among the bound image descriptors instead
    * of assuming set 1 / binding 2 (DXVK's merged layout and its GPL
    * independent-sets layout bind the tonemap's resources differently).
    * Exactly one sampled-image descriptor must hold u0 (same base iova parse
    * as before) and no other image descriptor may alias it.
    * PONS v127: the scan is pons_fuse_find_sampled, shared with C2. */
   return pons_fuse_find_sampled<CHIP>(cmd, u0, S, loc, "u0");
}

#define PONS_C1_GFX_DIRTY                                                     \
   (TU_CMD_DIRTY_DRAW_STATE | TU_CMD_DIRTY_DESC_SETS |                       \
    TU_CMD_DIRTY_SHADER_CONSTS | TU_CMD_DIRTY_VS_PARAMS |                    \
    TU_CMD_DIRTY_PROGRAM | TU_CMD_DIRTY_LRZ | TU_CMD_DIRTY_FS |              \
    TU_CMD_DIRTY_RAST)

/* PONS v127: predicated draw regions, shared by C1 and C2.  The original
 * draw under predicate bit pred: */
template <chip CHIP>
static void
pons_fuse_emit_orig_region(struct tu_cmd_buffer *cmd, unsigned pred,
                           uint32_t vertexCount, uint32_t instanceCount,
                           uint32_t firstVertex, uint32_t firstInstance)
{
   struct tu_cs *cs = &cmd->draw_cs;
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                          CP_COND_REG_EXEC_0_PRED_BIT(pred));
   pons_c1_emit_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                           firstInstance);
   tu_cond_exec_end(cs);
}

/* ... and a fused draw: FS swapped for `fused` (program state fprog),
 * bindless slots slot[0..n) bound to iova[0..n) (PONS v127c: C2 binds one
 * slot per producer descriptor set; the slots are above every bound set),
 * everything re-emitted (an earlier region may have been skipped); then
 * back to the original state, which later draws re-emit. */
template <chip CHIP>
static void
pons_fuse_emit_fused_region_n(struct tu_cmd_buffer *cmd, unsigned pred,
                              const struct tu_program_state *fprog,
                              struct tu_shader *fused, unsigned n,
                              const unsigned *slot, const uint64_t *iova,
                              uint32_t vertexCount, uint32_t instanceCount,
                              uint32_t firstVertex, uint32_t firstInstance)
{
   struct tu_cs *cs = &cmd->draw_cs;
   struct tu_descriptor_state *ds =
      &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   const struct tu_program_state *oprog = cmd->state.program;
   struct tu_shader *ofs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   uint64_t oiova[MAX_SETS];
   const uint32_t omax = ds->max_sets_bound;
   uint32_t top = 0;
   assert(n >= 1 && n <= MAX_SETS);
   cmd->state.program = fprog;
   cmd->state.shaders[MESA_SHADER_FRAGMENT] = fused;
   for (unsigned i = 0; i < n; i++) {
      oiova[i] = ds->set_iova[slot[i]];
      ds->set_iova[slot[i]] = iova[i];
      top = MAX2(top, slot[i] + 1);
   }
   ds->max_sets_bound = top;
   /* PONS v129b: these slots hold the producer's sets by raw iova (ds->sets[]
    * is not theirs): the reader scans (pons_fuse_sets_touch) skip them */
   const uint32_t oraw = cmd->pons_c2.fuse_raw;
   for (unsigned i = 0; i < n; i++)
      cmd->pons_c2.fuse_raw |= 1u << slot[i];
   cmd->state.dirty |= PONS_C1_GFX_DIRTY;
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                          CP_COND_REG_EXEC_0_PRED_BIT(pred));
   pons_c1_emit_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                           firstInstance);
   tu_cond_exec_end(cs);
   cmd->state.program = oprog;
   cmd->state.shaders[MESA_SHADER_FRAGMENT] = ofs;
   for (unsigned i = n; i-- > 0;)
      ds->set_iova[slot[i]] = oiova[i];
   ds->max_sets_bound = omax;
   cmd->pons_c2.fuse_raw = oraw;   /* PONS v129b */
   cmd->state.dirty |= PONS_C1_GFX_DIRTY;
}

/* the single-slot form (C1: the CAS set at bindless set S), same commands */
template <chip CHIP>
static void
pons_fuse_emit_fused_region(struct tu_cmd_buffer *cmd, unsigned pred,
                            const struct tu_program_state *fprog,
                            struct tu_shader *fused, unsigned S, uint64_t set_iova,
                            uint32_t vertexCount, uint32_t instanceCount,
                            uint32_t firstVertex, uint32_t firstInstance)
{
   pons_fuse_emit_fused_region_n<CHIP>(cmd, pred, fprog, fused, 1, &S, &set_iova,
                                       vertexCount, instanceCount, firstVertex,
                                       firstInstance);
}

template <chip CHIP>
static bool
pons_c1_try_draw(struct tu_cmd_buffer *cmd, uint32_t vertexCount,
                 uint32_t instanceCount, uint32_t firstVertex,
                 uint32_t firstInstance)
{
   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   if (!fs || !__atomic_load_n(&fs->pons_c1, __ATOMIC_ACQUIRE))
      return false;   /* not the tonemap FS (or C1 data missing) */
   if (CHIP < A7XX || !cmd->device->physical_device->info->props.has_pred_bit)
      return false;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY ||
       !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) ||
       cmd->state.rp.drawcall_count != 0 || cmd->pons_c1.has_variant) {
      if (pons_c1_log_on())
         fprintf(stderr, "[TU_FUSE_CAS] tonemap draw: plain (not the first draw "
                 "of a render-pass secondary)\n");
      return false;
   }
   const char *why = NULL;
   uint64_t seq = 0, set_iova = 0, u0 = 0;
   uint32_t W = 0, H = 0;
   {
      std::lock_guard<std::mutex> g(s_c1a.mtx);
      if (!s_c1a.valid)
         why = "no armed CAS dispatch";
      else if (s_c1a.claimed)
         why = "armed CAS dispatch already claimed";
      else {
         seq = s_c1a.seq;
         set_iova = s_c1a.set_iova;
         u0 = s_c1a.u0_va;
         W = s_c1a.W;
         H = s_c1a.H;
      }
   }
   const unsigned S = pons_c1_set_idx(cmd->device);
   struct tu_descriptor_state *ds =
      &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   /* PONS v126: S must be free whichever DXVK layout this pipeline uses
    * (merged, or GPL independent sets with more sets): nothing bound at or
    * above S and no bound graphics shader using set S */
   if (!why && (ds->max_sets_bound > S || ds->sets[S]))
      why = "bindless set S is used by the pipeline";
   for (unsigned st = MESA_SHADER_VERTEX; !why && st <= MESA_SHADER_FRAGMENT; st++) {
      const struct tu_shader *sh = cmd->state.shaders[st];
      if (sh && (sh->active_desc_sets & (1u << S)))
         why = "bindless set S is used by a bound shader";
   }
   struct pons_c1_loc loc = {};
   if (!why)
      why = pons_c1_check_draw<CHIP>(cmd, u0, W, H, S, &loc);
   /* aggressive mode leaves u0 unwritten: only the FS may use u0's set */
   for (unsigned st = MESA_SHADER_VERTEX; !why && st < MESA_SHADER_FRAGMENT; st++) {
      const struct tu_shader *sh = cmd->state.shaders[st];
      if (sh && (sh->active_desc_sets & (1u << loc.set)))
         why = "another graphics stage uses the set holding u0";
   }
   unsigned lay_nsets = 0;
   const char *lay = pons_c1_fs_layout(fs, &lay_nsets);
   const int variant = pons_c1_variant_wanted();
   struct tu_shader *fused = NULL;
   const struct tu_program_state *fprog = NULL;
   if (!why)
      fprog = pons_c1_fused_program(cmd->device, fs, variant, loc.set, loc.desc,
                                    cmd->state.shaders, &fused, &why);
   if (!why) {
      std::lock_guard<std::mutex> g(s_c1a.mtx);
      if (s_c1a.valid && s_c1a.seq == seq && !s_c1a.claimed)
         s_c1a.claimed = true;
      else
         why = "lost the claim";
   }
   if (why) {
      if (pons_c1_log_on())
         fprintf(stderr, "[TU_FUSE_CAS] tonemap draw: plain (%s) [layout %s nsets=%u, "
                 "sets bound=%u]\n", why, lay, lay_nsets, ds->max_sets_bound);
      return false;
   }

   const uint32_t omax = ds->max_sets_bound;
   /* pending flushes must not depend on which region runs */
   tu_emit_cache_flush_renderpass<CHIP>(cmd);

   /* 1) original draw */
   pons_fuse_emit_orig_region<CHIP>(cmd, PONS_C1_PRED_ORIG, vertexCount,
                                    instanceCount, firstVertex, firstInstance);

   /* 2) fused draw: FS variant, its program state, CAS set at bindless set S,
    *    everything re-emitted (the first region may have been skipped);
    * 3) then back to the original state, later draws re-emit everything
    * (PONS v127: pons_fuse_emit_fused_region, shared with C2) */
   pons_fuse_emit_fused_region<CHIP>(cmd, PONS_C1_PRED_FUSED, fprog, fused, S,
                                     set_iova, vertexCount, instanceCount,
                                     firstVertex, firstInstance);

   /* predicate bits are set by the primary right before this secondary; keep
    * it to a single sysmem pass (no binning/BV replay of the regions) */
   cmd->state.rp.disable_gmem = true;
   cmd->state.rp.force_render_mode_reason = "PONS C1 fused tonemap";
   cmd->pons_c1.has_variant = true;
   cmd->pons_c1.variant = (uint8_t) variant;
   cmd->pons_c1.claim_seq = seq;
   cmd->pons_c1.tex_set = (uint8_t) loc.set;
   cmd->pons_c1.tex_desc = (uint16_t) loc.desc;
   cmd->pons_c1.lay_indep = lay[0] == 'i';
   if (pons_c1_log_on())
      fprintf(stderr, "[TU_FUSE_CAS] tonemap draw: orig+fused v%d regions for cas#%llu "
              "(u0 = set %u binding %u [%u] desc %u, layout %s nsets=%u, sets bound=%u, "
              "S=%u)\n", variant, (unsigned long long) seq, loc.set, loc.binding,
              loc.elem, loc.desc, lay, lay_nsets, omax, S);
   return true;
}
/* ==== end PONS v122 C1 (draw) ============================================= */

/* ==== PONS v127 C2: producer region / consumer regions (secondaries) ====== */
/* 1 x B10G11R11 RT, no depth/stencil, full-screen viewport (W x H when
 * given, otherwise taken from the viewport), covering scissor, 1x. */
template <chip CHIP>
static const char *
pons_c2_check_rt_vp(struct tu_cmd_buffer *cmd, uint32_t W, uint32_t H,
                    uint32_t *w_out, uint32_t *h_out)
{
   const struct vk_dynamic_graphics_state *dy = &cmd->vk.dynamic_graphics_state;
   const struct vk_render_pass_state *rp = &cmd->state.vk_rp;
   if (rp->color_attachment_count != 1 ||
       rp->color_attachment_formats[0] != VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
       rp->depth_attachment_format != VK_FORMAT_UNDEFINED ||
       rp->stencil_attachment_format != VK_FORMAT_UNDEFINED)
      return "RT layout is not 1 x B10G11R11";
   if (dy->vp.viewport_count < 1 || dy->vp.scissor_count < 1)
      return "no viewport/scissor";
   const VkViewport &v = dy->vp.viewports[0];
   const float fw = W ? (float) W : v.width;
   const float fh = H ? (float) H : (v.height < 0.0f ? -v.height : v.height);
   if (!(fw >= 1.0f && fh >= 1.0f && fw <= 16384.0f && fh <= 16384.0f) ||
       fw != (float) (uint32_t) fw || fh != (float) (uint32_t) fh)
      return "viewport size";
   if (v.x != 0.0f || v.width != fw ||
       !((v.y == 0.0f && v.height == fh) || (v.y == fh && v.height == -fh)))
      return "viewport is not full-screen";
   const VkRect2D &sc = dy->vp.scissors[0];
   if (sc.offset.x || sc.offset.y || sc.extent.width < (uint32_t) fw ||
       sc.extent.height < (uint32_t) fh)
      return "scissor is not full-screen";
   if (dy->ms.rasterization_samples > VK_SAMPLE_COUNT_1_BIT)
      return "MSAA";
   *w_out = (uint32_t) fw;
   *h_out = (uint32_t) fh;
   return NULL;
}

/* PONS v129 C2h: the colour-output state the hardware gets for attachment 0
 * of the next draw.  A static blend state is compiled into the bound
 * pipeline's TU_DYNAMIC_STATE_BLEND draw state and Turnip keeps it out of
 * cmd->vk.dynamic_graphics_state (which then reads e.g. write_mask=0 for
 * DXVK pipelines): its values come from tu_pipeline::pons_blend, recorded at
 * pipeline creation.  Otherwise the values are the dynamic state that
 * tu_emit_draw_state emits.  Returns NULL and fills *b, or why the state is
 * unknown. */
struct pons_fuse_blend {
   bool logic_op_enable, blend_enable0, alpha_to_coverage;
   uint32_t attachment_count, color_write_enables, write_mask0;
   const char *src;
};

static const char *
pons_fuse_get_blend(const struct tu_cmd_buffer *cmd, struct pons_fuse_blend *b)
{
   if (cmd->state.pipeline_draw_states & (1u << TU_DYNAMIC_STATE_BLEND)) {
      const struct tu_pipeline *p = cmd->pons_gfx_pipeline;
      if (!p || cmd->state.program != &p->program)
         return "blend state unknown (static, the bound pipeline is not known)";
      if (!p->pons_blend.valid)
         return "blend state unknown (static, not recorded for the bound pipeline)";
      b->logic_op_enable = p->pons_blend.logic_op_enable;
      b->blend_enable0 = p->pons_blend.blend_enable0;
      b->alpha_to_coverage = p->pons_blend.alpha_to_coverage;
      b->attachment_count = p->pons_blend.attachment_count;
      b->color_write_enables = p->pons_blend.color_write_enables;
      b->write_mask0 = p->pons_blend.write_mask0;
      b->src = "pipeline";
      return NULL;
   }
   const struct vk_dynamic_graphics_state *dy = &cmd->vk.dynamic_graphics_state;
   b->logic_op_enable = dy->cb.logic_op_enable;
   b->attachment_count = dy->cb.attachment_count;
   b->color_write_enables = dy->cb.color_write_enables;
   b->blend_enable0 = dy->cb.attachment_count > 0 && dy->cb.attachments[0].blend_enable;
   b->write_mask0 = dy->cb.attachment_count > 0 ? dy->cb.attachments[0].write_mask : 0;
   b->alpha_to_coverage = dy->ms.alpha_to_coverage_enable;
   b->src = "dynamic";
   return NULL;
}

/* PONS v129 C2h: the FS colour output reaches attachment 0 unchanged: no
 * blending, rgb write mask 0x7, colour write enabled, no logic op, no alpha
 * to coverage.  *src (optional): where the state was read. */
static const char *
pons_fuse_check_plain_rgb(const struct tu_cmd_buffer *cmd, const char **src)
{
   static __thread char s_m[200];
   struct pons_fuse_blend b = {};
   const char *why = pons_fuse_get_blend(cmd, &b);
   if (why)
      return why;
   if (src)
      *src = b.src;
   if (b.attachment_count >= 1 && !b.logic_op_enable && (b.color_write_enables & 1u) &&
       !b.blend_enable0 && (b.write_mask0 & 7u) == 7u && !b.alpha_to_coverage)
      return NULL;
   snprintf(s_m, sizeof(s_m), "blend / write mask is not a plain rgb write (%s state: "
            "attachments=%u logic_op=%u colour_write_enables=0x%x blend0=%u write_mask0=0x%x "
            "a2c=%u)", b.src, b.attachment_count, (unsigned) b.logic_op_enable,
            b.color_write_enables, (unsigned) b.blend_enable0, b.write_mask0,
            (unsigned) b.alpha_to_coverage);
   return s_m;
}

/* PONS v127c: identity of the bound VS, binary hash + output slots (FNV-1a).
 * A linked pipeline (DXVK's merged layout) compiles its own VS, and
 * nir_opt_varyings_bulk may move / compact / rewrite the varyings: the
 * producer's and the consumer's FS inputs at the same slot are the same
 * value only when both pipelines run the same VS. */
static uint64_t
pons_c2_vs_fp(const struct tu_cmd_buffer *cmd)
{
   const struct tu_shader *vs = cmd->state.shaders[MESA_SHADER_VERTEX];
   const struct ir3_shader_variant *v = vs ? vs->variant : NULL;
   if (!v)
      return 0;
   uint64_t h = 0xcbf29ce484222325ull;
   const uint8_t *p = (const uint8_t *) v->blake3_str;
   for (size_t i = 0; i < sizeof(v->blake3_str) && p[i]; i++)
      h = (h ^ p[i]) * 0x100000001b3ull;
   const unsigned n = MIN2(v->outputs_count, (unsigned) ARRAY_SIZE(v->outputs));
   h = (h ^ n) * 0x100000001b3ull;
   for (unsigned i = 0; i < n; i++) {
      const struct ir3_shader_output *o = &v->outputs[i];
      const uint8_t f[5] = { o->slot, o->regid, o->view, o->aliased_components,
                             (uint8_t) (o->half ? 1 : 0) };
      for (unsigned j = 0; j < 5; j++)
         h = (h ^ f[j]) * 0x100000001b3ull;
   }
   return h | 1;
}

/* PONS v127d: what the bound FS variant (the producer's real compile, GPL
 * library or linked pipeline) hands to the RB for DATA0 -- half (f16) or
 * full (fp32) registers -- its size and blake3, for the log */
static const char *
pons_c2_variant_out_str(const struct tu_cmd_buffer *cmd, char *buf, size_t n)
{
   const struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   const struct ir3_shader_variant *v = fs ? fs->variant : NULL;
   if (!v) {
      snprintf(buf, n, "no variant");
      return buf;
   }
   int half = -1;
   const unsigned no = MIN2(v->outputs_count, (unsigned) ARRAY_SIZE(v->outputs));
   for (unsigned i = 0; i < no; i++) {
      if (v->outputs[i].slot == FRAG_RESULT_DATA0)
         half = v->outputs[i].half ? 1 : 0;
   }
   snprintf(buf, n, "DATA0 %s, instrs=%u, blake3 %.12s",
            half < 0 ? "not written" : half ? "half regs (f16)" : "full regs (fp32)",
            v->info.instrs_count, v->blake3_str);
   return buf;
}

/* producer (6b5fcec3): the draw under PONS_C2_PRED_PROD.  PONS v127c: the
 * iova of every descriptor set its FS reads is kept (DXVK's merged layout:
 * views + samplers in set 0, UBOs in set 1; GPL independent sets: set 1). */
template <chip CHIP>
static bool
pons_c2_prod_draw(struct tu_cmd_buffer *cmd, uint64_t id, uint32_t pmask, bool indep,
                  uint32_t vertexCount, uint32_t instanceCount,
                  uint32_t firstVertex, uint32_t firstInstance)
{
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   const unsigned usable = MIN2(cmd->device->physical_device->usable_sets, (unsigned) MAX_SETS);
   uint32_t w = 0, h = 0;
   const char *why = pons_c2_check_rt_vp<CHIP>(cmd, 0, 0, &w, &h);
   /* PONS v129 C2h: the RB emulation in the fused FS is exact only if the
    * producer's output reaches R71 unchanged (effective state: the bound
    * pipeline's static blend state or the dynamic one) */
   const char *bsrc = "?";
   if (!why)
      why = pons_fuse_check_plain_rgb(cmd, &bsrc);
   if (!why && !pmask)
      why = "producer FS reads no descriptor set";
   if (!why && (pmask >> usable))
      why = "producer FS reads a set beyond the usable ones (dynamic descriptors)";
   for (unsigned s = 0; !why && s < MAX_SETS; s++) {
      if ((pmask & (1u << s)) &&
          (s >= ds->max_sets_bound || !ds->sets[s] || !ds->set_iova[s]))
         why = "a producer set is not bound";
   }
   if (why) {
      if (pons_c2_log_on())
         fprintf(stderr, "[TU_FUSE_BLOOM] producer draw: plain (%s) [layout %s, reads sets "
                 "0x%x, sets bound=%u]\n", why, indep ? "independent" : "merged",
                 (unsigned) pmask, ds->max_sets_bound);
      return false;
   }
   /* pending flushes must not depend on whether the region runs */
   tu_emit_cache_flush_renderpass<CHIP>(cmd);
   pons_fuse_emit_orig_region<CHIP>(cmd, PONS_C2_PRED_PROD, vertexCount, instanceCount,
                                    firstVertex, firstInstance);
   /* the predicate is set by the primary right before this secondary; keep
    * it to a single sysmem pass (no binning/BV replay of the region) */
   cmd->state.rp.disable_gmem = true;
   cmd->state.rp.force_render_mode_reason = "PONS C2 bloom producer";
   cmd->pons_c2.has_prod = true;
   cmd->pons_c2.prod_w = w;
   cmd->pons_c2.prod_h = h;
   cmd->pons_c2.prod_mask = pmask;
   cmd->pons_c2.prod_indep = indep;
   cmd->pons_c2.prod_vs_fp = pons_c2_vs_fp(cmd);
   for (unsigned s = 0; s < MAX_SETS; s++)
      cmd->pons_c2.prod_set_iova[s] = (pmask & (1u << s)) ? ds->set_iova[s] : 0;
   cmd->pons_c2.prod_id = id;
   if (pons_c2_log_on()) {
      char vo[96];
      fprintf(stderr, "[TU_FUSE_BLOOM] producer draw: region for producer #%llu "
              "(layout %s, sets 0x%x, sets bound=%u, %ux%u; variant: %s; blend: %s state, "
              "plain rgb)\n",   /* PONS v129 C2h */
              (unsigned long long) id, indep ? "independent" : "merged", (unsigned) pmask,
              ds->max_sets_bound, w, h, pons_c2_variant_out_str(cmd, vo, sizeof(vo)), bsrc);
   }
   return true;
}

/* PONS v127c: a free bindless slot for every producer set, highest set
 * first, from S down (a GPL-independent producer, set 1 only, keeps S; the
 * merged one gets set 1 -> S, set 0 -> S - 1).  A slot is free when it is
 * at or above max_sets_bound, nothing is bound there and no bound shader
 * uses it; not enough free slots -> NULL map and the original path. */
static const char *
pons_c2_pick_slots(struct tu_cmd_buffer *cmd, uint32_t pmask, unsigned S, uint32_t *slots_out)
{
   static __thread char s_m[160];
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   uint32_t used = 0;
   for (unsigned st = MESA_SHADER_VERTEX; st <= MESA_SHADER_FRAGMENT; st++) {
      const struct tu_shader *sh = cmd->state.shaders[st];
      if (sh)
         used |= sh->active_desc_sets;
   }
   if (!pmask || (pmask >> MAX_SETS) || S >= MAX_SETS)
      return "producer descriptor sets / S out of range";
   uint32_t slots = ~0u;
   int k = (int) S;
   for (int s = MAX_SETS - 1; s >= 0; s--) {
      if (!(pmask & (1u << s)))
         continue;
      while (k >= 0 && ((unsigned) k < ds->max_sets_bound || ds->sets[k] ||
                        (used & (1u << k))))
         k--;
      if (k < 0) {
         snprintf(s_m, sizeof(s_m), "not enough free bindless slots for producer sets 0x%x "
                  "(S=%u, sets bound=%u, bound shaders use 0x%x)", (unsigned) pmask, S,
                  ds->max_sets_bound, (unsigned) used);
         return s_m;
      }
      slots = (slots & ~(0xfu << (4 * s))) | ((uint32_t) k << (4 * s));
      k--;
   }
   *slots_out = slots;
   return NULL;
}

/* ==== PONS v130 C2b: MB producer region / consumer MB regions ============= */
/* MB#2 (fs.98748a8e): the draw under PONS_C2B_PRED_PROD; the iova of every
 * set its FS reads and the base address of every image descriptor in them
 * (its inputs, for the window check) are kept */
template <chip CHIP>
static bool
pons_c2b_prod_draw(struct tu_cmd_buffer *cmd, uint64_t id, uint32_t pmask, bool indep,
                   uint32_t vertexCount, uint32_t instanceCount,
                   uint32_t firstVertex, uint32_t firstInstance)
{
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   const unsigned usable = MIN2(cmd->device->physical_device->usable_sets, (unsigned) MAX_SETS);
   uint32_t w = 0, h = 0;
   const char *why = pons_c2_check_rt_vp<CHIP>(cmd, 0, 0, &w, &h);
   /* plain rgb write and no alpha to coverage: the B10G11R11 emulation is
    * exact and the splice may drop the A2C sample-mask store */
   const char *bsrc = "?";
   if (!why)
      why = pons_fuse_check_plain_rgb(cmd, &bsrc);
   if (!why && !pmask)
      why = "MB FS reads no descriptor set";
   if (!why && (pmask >> usable))
      why = "MB FS reads a set beyond the usable ones (dynamic descriptors)";
   for (unsigned s = 0; !why && s < MAX_SETS; s++) {
      if ((pmask & (1u << s)) &&
          (s >= ds->max_sets_bound || !ds->sets[s] || !ds->set_iova[s]))
         why = "an MB set is not bound";
   }
   if (why) {
      if (pons_c2b_log_on())
         fprintf(stderr, "[TU_FUSE_MB] MB draw: plain (%s) [layout %s, reads sets 0x%x]\n", why,
                 indep ? "independent" : "merged", (unsigned) pmask);
      return false;
   }
   bool in_ok = true;
   uint32_t nin = 0;
   uint64_t in_va[16] = {};
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   for (unsigned s = 0; s < MAX_SETS && in_ok; s++) {
      if (!(pmask & (1u << s)))
         continue;
      const struct tu_descriptor_set *set = ds->sets[s];
      if (!set || !set->layout || !set->mapped_ptr) {
         in_ok = false;
         break;
      }
      const struct tu_descriptor_set_layout *L = set->layout;
      for (uint32_t b = 0; b < L->binding_count && in_ok; b++) {
         const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
         if (B->type == VK_DESCRIPTOR_TYPE_MUTABLE_EXT) {
            in_ok = false;
            break;
         }
         if (B->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
             B->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             B->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE &&
             B->type != VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT)
            continue;
         for (uint32_t e = 0; e < B->array_size && in_ok; e++) {
            const uint32_t off = B->offset + e * B->size;
            if (off % desc_bytes || off + desc_bytes > set->size)
               break;
            const uint64_t va = tu_desc_get_addr<CHIP>(set->mapped_ptr + off / 4);
            if (!va)
               continue;
            bool dup = false;
            for (uint32_t i = 0; i < nin; i++)
               dup |= in_va[i] == va;
            if (dup)
               continue;
            if (nin == ARRAY_SIZE(in_va))
               in_ok = false;
            else
               in_va[nin++] = va;
         }
      }
   }
   tu_emit_cache_flush_renderpass<CHIP>(cmd);
   pons_fuse_emit_orig_region<CHIP>(cmd, PONS_C2B_PRED_PROD, vertexCount, instanceCount,
                                    firstVertex, firstInstance);
   cmd->state.rp.disable_gmem = true;
   cmd->state.rp.force_render_mode_reason = "PONS C2b MB#2 producer";
   cmd->pons_c2b.has_prod = true;
   cmd->pons_c2b.prod_w = w;
   cmd->pons_c2b.prod_h = h;
   cmd->pons_c2b.prod_mask = pmask;
   cmd->pons_c2b.prod_indep = indep;
   cmd->pons_c2b.prod_vs_fp = pons_c2_vs_fp(cmd);
   for (unsigned s = 0; s < MAX_SETS; s++)
      cmd->pons_c2b.prod_set_iova[s] = (pmask & (1u << s)) ? ds->set_iova[s] : 0;
   cmd->pons_c2b.prod_id = id;
   cmd->pons_c2b.in_ok = in_ok;
   cmd->pons_c2b.snin = nin;
   memcpy(cmd->pons_c2b.sin_va, in_va, sizeof(in_va));
   if (pons_c2b_log_on()) {
      char vo[96];
      fprintf(stderr, "[TU_FUSE_MB] MB draw: region for MB producer #%llu (layout %s, sets 0x%x, "
              "%ux%u, %u input images%s; variant: %s; blend: %s state, plain rgb)\n",
              (unsigned long long) id, indep ? "independent" : "merged", (unsigned) pmask, w, h,
              nin, in_ok ? "" : " (INCOMPLETE)", pons_c2_variant_out_str(cmd, vo, sizeof(vo)),
              bsrc);
   }
   return true;
}

struct pons_c2b_cons {
   uint64_t seq, set_iova[MAX_SETS];
   uint32_t mask, slots;
   struct pons_c1_loc loc;
   struct tu_shader *f, *pf;
   const struct tu_program_state *fp, *pp;
};

/* consumer draw, C2's claim held: the armed MB producer, its RT among the
 * bound sets, MB slots below the bloom ones, the fused+MB program(s), the
 * MB claim.  NULL = MB regions go in. */
template <chip CHIP>
static const char *
pons_c2b_cons_prepare(struct tu_cmd_buffer *cmd, struct tu_shader *fs, bool indep,
                      uint64_t prod_id, const struct pons_c1_loc *bloc, uint32_t bslots,
                      uint32_t W, uint32_t H, unsigned S, struct pons_c2b_cons *o)
{
   uint64_t rt = 0, mb_id = 0, mvs = 0;
   uint32_t mw = 0, mh = 0;
   bool mindep = false;
   {
      std::lock_guard<std::mutex> g(s_c2b.mtx);
      if (!s_c2b.valid)
         return "no armed MB producer";
      if (s_c2b.claimed)
         return "armed MB producer already claimed";
      o->seq = s_c2b.seq;
      memcpy(o->set_iova, s_c2b.set_iova, sizeof(o->set_iova));
      o->mask = s_c2b.prod_mask;
      mindep = s_c2b.prod_indep;
      mvs = s_c2b.prod_vs_fp;
      rt = s_c2b.rt_va;
      mb_id = s_c2b.prod_id;
      mw = s_c2b.W;
      mh = s_c2b.H;
   }
   if (mw != W || mh != H)
      return "MB extent != bloom / consumer extent";
   if (!indep || !mindep) {
      const uint64_t cvs = pons_c2_vs_fp(cmd);
      if (!mvs || cvs != mvs)
         return "MB and consumer VS differ (linked-pipeline varyings)";
   }
   unsigned lo = MAX_SETS;
   for (unsigned s = 0; s < 8; s++) {
      const unsigned k = pons_c2_slot(bslots, s);
      if (k != PONS_C2_NO_SLOT && k < lo)
         lo = k;
   }
   if (lo == 0 || lo >= MAX_SETS)
      return "no bindless slot below the bloom slots";
   const char *why = pons_c2_pick_slots(cmd, o->mask, lo - 1, &o->slots);
   if (why)
      return why;
   why = pons_fuse_find_sampled<CHIP>(cmd, rt, S, &o->loc, "MB RT");
   if (why)
      return why;
   if (o->loc.set == bloc->set && o->loc.desc == bloc->desc)
      return "MB RT is the bloom RT";
   o->fp = pons_c2b_fused_program(cmd->device, fs, prod_id, bloc->set, bloc->desc, bslots,
                                  mb_id, o->loc.set, o->loc.desc, o->slots, false,
                                  cmd->state.shaders, &o->f, &why);
   if (!o->fp)
      return why ? why : "fused+MB program not built";
   if (pons_c2b_probe_on()) {
      const char *pwhy = NULL;
      o->pp = pons_c2b_fused_program(cmd->device, fs, prod_id, bloc->set, bloc->desc, bslots,
                                     mb_id, o->loc.set, o->loc.desc, o->slots, true,
                                     cmd->state.shaders, &o->pf, &pwhy);
      if (!o->pp)
         fprintf(stderr, "[TU_FUSE_MB] consumer draw: no MB probe region (%s)\n",
                 pwhy ? pwhy : "?");
   }
   {
      std::lock_guard<std::mutex> g(s_c2b.mtx);
      if (s_c2b.valid && s_c2b.seq == o->seq && !s_c2b.claimed)
         s_c2b.claimed = true;
      else
         return "lost the MB claim";
   }
   return NULL;
}
/* ==== end PONS v130 C2b (draw) ============================================ */

/* consumer (fadeed33): ORIG + FUSED (+ PROBE) regions */
template <chip CHIP>
static bool
pons_c2_cons_draw(struct tu_cmd_buffer *cmd, struct tu_shader *fs, bool indep,
                  uint32_t vertexCount, uint32_t instanceCount,
                  uint32_t firstVertex, uint32_t firstInstance)
{
   const char *why = NULL;
   uint64_t seq = 0, set_iova[MAX_SETS] = {}, rt = 0, prod_id = 0, pvs = 0;
   uint32_t W = 0, H = 0, pmask = 0;
   bool pindep = false;
   uint64_t wseq = 0, wlo = 0, whi = 0;   /* PONS v129 C2h: the watched producer RT */
   uint64_t wlo2 = 0, whi2 = 0;           /* PONS v130 C2b: the watched MB#2 RT */
   {
      std::lock_guard<std::mutex> g(s_c2a.mtx);
      wseq = s_c2a.watch_seq;
      wlo = s_c2a.watch_lo;
      whi = s_c2a.watch_hi;
      wlo2 = s_c2a.watch_lo2;
      whi2 = s_c2a.watch_hi2;
      if (!s_c2a.valid)
         why = "no armed producer";
      else if (s_c2a.claimed)
         why = "armed producer already claimed";
      else {
         seq = s_c2a.seq;
         memcpy(set_iova, s_c2a.set_iova, sizeof(set_iova));
         pmask = s_c2a.prod_mask;
         pindep = s_c2a.prod_indep;
         pvs = s_c2a.prod_vs_fp;
         rt = s_c2a.rt_va;
         prod_id = s_c2a.prod_id;
         W = s_c2a.W;
         H = s_c2a.H;
      }
   }
   const unsigned S = pons_c2_set_idx(cmd->device);
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   /* PONS v127c: one free bindless slot per producer set (was: set S) */
   uint32_t slots = ~0u;
   if (!why)
      why = pons_c2_pick_slots(cmd, pmask, S, &slots);
   /* PONS v127c: with a linked (merged-layout) pipeline on either side the
    * varyings are the same only with the same VS (pons_c2_vs_fp); GPL
    * independent libraries share the VS and keep v127's behaviour */
   if (!why && (!indep || !pindep)) {
      const uint64_t cvs = pons_c2_vs_fp(cmd);
      if (!pvs || cvs != pvs) {
         static __thread char s_vs[128];
         snprintf(s_vs, sizeof(s_vs), "producer and consumer VS differ (linked-pipeline "
                  "varyings; VS 0x%llx vs 0x%llx)", (unsigned long long) pvs,
                  (unsigned long long) cvs);
         why = s_vs;
      }
   }
   uint32_t w = 0, h = 0;
   if (!why)
      why = pons_c2_check_rt_vp<CHIP>(cmd, W, H, &w, &h);
   struct pons_c1_loc loc = {};
   if (!why)
      why = pons_fuse_find_sampled<CHIP>(cmd, rt, S, &loc, "bloom RT");
   struct tu_shader *fused = NULL, *pfs = NULL;
   const struct tu_program_state *fprog = NULL, *pprog = NULL;
   if (!why)
      fprog = pons_c2_fused_program(cmd->device, fs, prod_id, loc.set, loc.desc, slots,
                                    false, cmd->state.shaders, &fused, &why);
   if (!why && pons_c2_probe_on()) {
      const char *pwhy = NULL;
      pprog = pons_c2_fused_program(cmd->device, fs, prod_id, loc.set, loc.desc, slots,
                                    true, cmd->state.shaders, &pfs, &pwhy);
      if (!pprog && pons_c2_log_on())
         fprintf(stderr, "[TU_FUSE_BLOOM] consumer draw: no probe region (%s)\n",
                 pwhy ? pwhy : "?");
   }
   if (!why) {
      std::lock_guard<std::mutex> g(s_c2a.mtx);
      if (s_c2a.valid && s_c2a.seq == seq && !s_c2a.claimed)
         s_c2a.claimed = true;
      else
         why = "lost the claim";
   }
   if (why) {
      /* PONS v129 C2h: the plain draw samples what is bound; if that is the
       * watched producer RT (e.g. another consumer holds the claim), the
       * primary must not keep that producer skipped (pons_c2h_on_exec) */
      struct pons_touch_hit ph = {};   /* PONS v129b: + where */
      if (wseq && pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wlo, whi, 0,
                                             NULL, &ph)) {
         cmd->pons_c2.plain_seq = wseq;
         cmd->pons_c2.plain_claimed = !strcmp(why, "armed producer already claimed");
         if (!cmd->pons_c2.sk_hit.kind) {
            pons_c2h_hit_ctx(cmd, MESA_SHADER_FRAGMENT, &ph);
            cmd->pons_c2.sk_hit = ph;
         }
      }
      if (wseq && whi2 && pons_fuse_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, wlo2,
                                                     whi2, 0, NULL, NULL))
         cmd->pons_c2b.plain_seq = wseq;   /* PONS v130 C2b */
      if (pons_c2_log_on())
         fprintf(stderr, "[TU_FUSE_BLOOM] consumer draw: plain (%s) [layout %s, sets bound=%u, "
                 "producer sets 0x%x]\n", why, indep ? "independent" : "merged",
                 ds->max_sets_bound, (unsigned) pmask);
      return false;
   }

   /* PONS v130 C2b: + MB#2 (C2 holds its claim; MB failing keeps C2 as is) */
   struct pons_c2b_cons mc = {};
   const char *mwhy = pons_c2b_mode() ?
      pons_c2b_cons_prepare<CHIP>(cmd, fs, indep, prod_id, &loc, slots, W, H, S, &mc) :
      "TU_FUSE_MB off";
   if (mwhy && pons_c2b_mode() && (pons_c2b_log_on() || pons_c2_log_on()))
      fprintf(stderr, "[TU_FUSE_MB] consumer draw: no MB regions (%s)\n", mwhy);

   /* PONS v127c: producer set s -> bindless slot pons_c2_slot(slots, s) */
   unsigned nsl = 0, sl[MAX_SETS];
   uint64_t si[MAX_SETS];
   for (unsigned s = 0; s < MAX_SETS; s++) {
      if (pmask & (1u << s)) {
         sl[nsl] = pons_c2_slot(slots, s);
         si[nsl] = set_iova[s];
         nsl++;
      }
   }
   /* pending flushes must not depend on which region runs */
   tu_emit_cache_flush_renderpass<CHIP>(cmd);
   pons_fuse_emit_orig_region<CHIP>(cmd, PONS_C2_PRED_ORIG, vertexCount, instanceCount,
                                    firstVertex, firstInstance);
   pons_fuse_emit_fused_region_n<CHIP>(cmd, PONS_C2_PRED_FUSED, fprog, fused, nsl, sl, si,
                                       vertexCount, instanceCount, firstVertex,
                                       firstInstance);
   if (pprog)
      pons_fuse_emit_fused_region_n<CHIP>(cmd, PONS_C2_PRED_PROBE, pprog, pfs, nsl, sl, si,
                                          vertexCount, instanceCount, firstVertex,
                                          firstInstance);
   if (!mwhy) {   /* PONS v130 C2b: bloom + MB sets, all bound by raw iova (fuse_raw) */
      unsigned msl[MAX_SETS], mn = 0;
      uint64_t msi[MAX_SETS];
      for (unsigned i = 0; i < nsl && mn < MAX_SETS; i++) {
         msl[mn] = sl[i];
         msi[mn++] = si[i];
      }
      for (unsigned s = 0; s < MAX_SETS && mn < MAX_SETS; s++) {
         if (mc.mask & (1u << s)) {
            msl[mn] = pons_c2_slot(mc.slots, s);
            msi[mn++] = mc.set_iova[s];
         }
      }
      pons_fuse_emit_fused_region_n<CHIP>(cmd, PONS_C2B_PRED_FUSED, mc.fp, mc.f, mn, msl, msi,
                                          vertexCount, instanceCount, firstVertex,
                                          firstInstance);
      if (mc.pp)
         pons_fuse_emit_fused_region_n<CHIP>(cmd, PONS_C2B_PRED_PROBE, mc.pp, mc.pf, mn, msl,
                                             msi, vertexCount, instanceCount, firstVertex,
                                             firstInstance);
      cmd->pons_c2b.cons_mb = true;
      cmd->pons_c2b.mb_probe = mc.pp != NULL;
      cmd->pons_c2b.claim_seq = mc.seq;
      cmd->pons_c2b.mb_set = (uint8_t) mc.loc.set;
      cmd->pons_c2b.mb_desc = (uint16_t) mc.loc.desc;
      if (pons_c2b_log_on()) {
         char sm[96];
         fprintf(stderr, "[TU_FUSE_MB] consumer draw: fused+MB%s regions for mb#%llu (MB rt = "
                 "set %u binding %u [%u] desc %u, MB sets 0x%x -> slots %s)\n",
                 mc.pp ? "+probe" : "", (unsigned long long) mc.seq, mc.loc.set,
                 mc.loc.binding, mc.loc.elem, mc.loc.desc, (unsigned) mc.mask,
                 pons_c2_slots_str(mc.slots, sm, sizeof(sm)));
      }
   }
   cmd->state.rp.disable_gmem = true;
   cmd->state.rp.force_render_mode_reason = "PONS C2 fused bloom composite";
   cmd->pons_c2.has_cons = true;
   cmd->pons_c2.has_probe = pprog != NULL;
   cmd->pons_c2.claim_seq = seq;
   cmd->pons_c2.tex_set = (uint8_t) loc.set;
   cmd->pons_c2.tex_desc = (uint16_t) loc.desc;
   cmd->pons_c2.lay_indep = indep;
   cmd->pons_c2.claim_prod_indep = pindep;
   cmd->pons_c2.claim_prod_mask = (uint8_t) pmask;
   if (pons_c2_log_on()) {
      char sm[96];
      fprintf(stderr, "[TU_FUSE_BLOOM] consumer draw: orig+fused%s regions for bloom#%llu "
              "(rt = set %u binding %u [%u] desc %u, layout %s, sets bound=%u, producer "
              "layout %s sets 0x%x -> slots %s, S=%u)\n",
              pprog ? "+probe" : "", (unsigned long long) seq, loc.set, loc.binding,
              loc.elem, loc.desc, indep ? "independent" : "merged", ds->max_sets_bound,
              pindep ? "independent" : "merged", (unsigned) pmask,
              pons_c2_slots_str(slots, sm, sizeof(sm)), S);
   }
   return true;
}

template <chip CHIP>
static bool
pons_c2_try_draw(struct tu_cmd_buffer *cmd, uint32_t vertexCount,
                 uint32_t instanceCount, uint32_t firstVertex,
                 uint32_t firstInstance)
{
   struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   uint64_t id = 0;
   uint32_t smask = 0;   /* PONS v127c: descriptor sets the FS reads */
   bool indep = false;
   const int kind = fs ? pons_c2_fs_info(fs, &id, &smask, &indep) : 0;
   if (!kind)
      return false;
   if (CHIP < A7XX || !cmd->device->physical_device->info->props.has_pred_bit)
      return false;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY ||
       !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) ||
       cmd->state.rp.drawcall_count != 0 || cmd->pons_c2.has_prod ||
       cmd->pons_c2.has_cons || cmd->pons_c2b.has_prod) {   /* + PONS v130 C2b */
      if (pons_c2_log_on() || (kind == 3 && pons_c2b_log_on()))
         fprintf(stderr, "[TU_FUSE_BLOOM] %s draw: plain (not the first draw of a "
                 "render-pass secondary)\n",
                 kind == 1 ? "producer" : kind == 3 ? "MB producer" : "consumer");
      return false;
   }
   if (kind == 3)   /* PONS v130 C2b */
      return pons_c2b_prod_draw<CHIP>(cmd, id, smask, indep, vertexCount, instanceCount,
                                      firstVertex, firstInstance);
   if (kind == 1)
      return pons_c2_prod_draw<CHIP>(cmd, id, smask, indep, vertexCount, instanceCount,
                                     firstVertex, firstInstance);
   return pons_c2_cons_draw<CHIP>(cmd, fs, indep, vertexCount, instanceCount,
                                  firstVertex, firstInstance);
}
/* ==== end PONS v127 C2 (draw) ============================================= */

/* ==== PONS v128 C4: copy region / reader regions (secondaries) ============ */
/* The draw with graphics set `set` rebound to set_iova (a private copy of that
 * set with one descriptor changed), under predicate bit pred; everything is
 * re-emitted (an earlier region may have been skipped), then back to the
 * original state, which later draws re-emit. */
template <chip CHIP>
static void
pons_c4_emit_set_region(struct tu_cmd_buffer *cmd, unsigned pred, unsigned set,
                        uint64_t set_iova, uint32_t vertexCount, uint32_t instanceCount,
                        uint32_t firstVertex, uint32_t firstInstance)
{
   struct tu_cs *cs = &cmd->draw_cs;
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   const uint64_t oiova = ds->set_iova[set];
   ds->set_iova[set] = set_iova | (oiova & 0x3full);
   cmd->state.dirty |= PONS_C1_GFX_DIRTY;
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                          CP_COND_REG_EXEC_0_PRED_BIT(pred));
   pons_c1_emit_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                           firstInstance);
   tu_cond_exec_end(cs);
   ds->set_iova[set] = oiova;
   cmd->state.dirty |= PONS_C1_GFX_DIRTY;
}

/* A private copy (sub_cs, lives as long as this command buffer) of bound
 * graphics set `set`, with descriptor index desc replaced by d (16 dwords). */
static const char *
pons_c4_set_copy(struct tu_cmd_buffer *cmd, unsigned set, uint32_t desc,
                 const uint32_t *d, uint64_t *iova)
{
   const struct tu_descriptor_set *s =
      cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS].sets[set];
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   if (!s || !s->mapped_ptr || !s->size)
      return "set not readable";
   if ((desc + 1) * desc_bytes > s->size)
      return "descriptor outside its set";
   struct tu_cs_memory mem;
   if (tu_cs_alloc(&cmd->sub_cs, DIV_ROUND_UP(s->size, desc_bytes),
                   FDL6_TEX_CONST_DWORDS, &mem) != VK_SUCCESS)
      return "out of command memory";
   memcpy(mem.map, s->mapped_ptr, s->size);
   memcpy(mem.map + desc * FDL6_TEX_CONST_DWORDS, d, desc_bytes);
   *iova = mem.iova;
   return NULL;
}

/* rgb channels of a texture descriptor are not swizzled */
template <chip CHIP>
static bool
pons_c4_rgb_identity(uint32_t *d)
{
   if (CHIP >= A8XX) {
      const uint32_t x = pkt_field_get(A8XX_TEX_MEMOBJ_3_SWIZ_X, d[3]);
      const uint32_t y = pkt_field_get(A8XX_TEX_MEMOBJ_3_SWIZ_Y, d[3]);
      const uint32_t z = pkt_field_get(A8XX_TEX_MEMOBJ_3_SWIZ_Z, d[3]);
      return (x == A8XX_SWIZ_IDENTITY || x == A8XX_SWIZ_X) &&
             (y == A8XX_SWIZ_IDENTITY || y == A8XX_SWIZ_Y) &&
             (z == A8XX_SWIZ_IDENTITY || z == A8XX_SWIZ_Z) &&
             !(d[4] & A8XX_TEX_MEMOBJ_4_SRGB);
   }
   return pkt_field_get(A6XX_TEX_MEMOBJ_0_SWIZ_X, d[0]) == A6XX_TEX_X &&
          pkt_field_get(A6XX_TEX_MEMOBJ_0_SWIZ_Y, d[0]) == A6XX_TEX_Y &&
          pkt_field_get(A6XX_TEX_MEMOBJ_0_SWIZ_Z, d[0]) == A6XX_TEX_Z &&
          !(d[0] & A6XX_TEX_MEMOBJ_0_SRGB);
}

/* the reader's descriptor of the copy RT equals the source descriptor once
 * its base and UBWC flag addresses are the source's */
template <chip CHIP>
static bool
pons_c4_desc_equiv(const uint32_t *rd, const uint32_t *sd)
{
   uint32_t t[FDL6_TEX_CONST_DWORDS], s[FDL6_TEX_CONST_DWORDS];
   memcpy(t, rd, sizeof(t));
   memcpy(s, sd, sizeof(s));
   tu_desc_set_addr<CHIP>(t, tu_desc_get_addr<CHIP>(s));
   tu_desc_set_ubwc<CHIP>(t, tu_desc_get_ubwc<CHIP>(s));
   return !memcmp(t, s, sizeof(t));
}

/* the copy draw's source: the only image descriptor bound (and, for the G2
 * probe, the only sampler) */
struct pons_c4_src {
   uint32_t desc[FDL6_TEX_CONST_DWORDS];
   unsigned nimg, nsamp, samp_set;
   uint32_t samp_off;   /* byte offset in its set */
};

template <chip CHIP>
static const char *
pons_c4_find_src(struct tu_cmd_buffer *cmd, struct pons_c4_src *f)
{
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   unsigned scanned = 0;
   bool sampled = false;
   for (unsigned s = 0; s < ds->max_sets_bound && s < MAX_SETS; s++) {
      const struct tu_descriptor_set *set = ds->sets[s];
      if (!set || !set->layout || !set->mapped_ptr) {
         if (ds->set_iova[s] & ~0x3full)
            return "a bound set is not readable";
         continue;
      }
      const struct tu_descriptor_set_layout *L = set->layout;
      for (uint32_t b = 0; b < L->binding_count; b++) {
         const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
         const bool img = B->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                          B->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                          B->type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                          B->type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
         const bool smp = B->type == VK_DESCRIPTOR_TYPE_SAMPLER;
         if (!img && !smp)
            continue;
         for (uint32_t e = 0; e < B->array_size; e++) {
            const uint32_t off = B->offset + e * B->size;
            if (off % desc_bytes || off + desc_bytes > set->size)
               break;
            /* PONS v129 C2h: samplers do not decide which image the copy
             * reads and are not capped: DXVK 3.2 binds its global sampler
             * heap (one SAMPLER binding of 2048) at set 0 of every layout
             * that uses samplers, which v128 refused ("too many") */
            if (smp) {
               if (f->nsamp++ == 0) {
                  f->samp_set = s;
                  f->samp_off = off;
               }
               if (f->nsamp > 16384)
                  return "too many sampler descriptors bound";
               continue;
            }
            if (++scanned > 64)
               return "too many image descriptors bound";
            if (f->nimg++ == 0) {
               memcpy(f->desc, set->mapped_ptr + off / 4, sizeof(f->desc));
               sampled = B->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            }
         }
      }
   }
   if (f->nimg != 1 || !sampled)
      return "copy FS does not see exactly one sampled image";
   return NULL;
}

/* the copy (fs.7757ee30): COPY region (+ PROBE region in G2 mode) */
template <chip CHIP>
static bool
pons_c4_copy_draw(struct tu_cmd_buffer *cmd, uint32_t vertexCount,
                  uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   uint32_t w = 0, h = 0;
   const char *why = pons_c2_check_rt_vp<CHIP>(cmd, 0, 0, &w, &h);
   /* PONS v129 C2h: the effective blend state (the bound pipeline's static
    * one, or the dynamic one); v128 read cmd->vk.dynamic_graphics_state only,
    * which holds write_mask=0 for DXVK's static-blend pipelines: never armed */
   if (!why)
      why = pons_fuse_check_plain_rgb(cmd, NULL);
   struct pons_c4_src f = {};
   if (!why)
      why = pons_c4_find_src<CHIP>(cmd, &f);
   if (!why) {
      uint32_t sw = 0, sh = 0;
      tu_desc_get_dim<CHIP>(f.desc, &sw, &sh);
      if (tu_desc_get_format<CHIP>(f.desc) != FMT6_11_11_10_FLOAT)
         why = "source is not 11_11_10_FLOAT";
      else if (tu_desc_get_type<CHIP>(f.desc) != A6XX_TEX_2D)
         why = "source is not 2D";
      else if (sw != w || sh != h)
         why = "source extent != RT extent";
      else if (!pons_c4_rgb_identity<CHIP>(f.desc))
         why = "source view swizzles rgb or is sRGB";
      else if (!tu_desc_get_addr<CHIP>(f.desc))
         why = "source address is 0";
   }
   if (why) {
      if (pons_c4_log_on())
         fprintf(stderr, "[TU_FUSE_COPY] copy draw: plain (%s)\n", why);
      return false;
   }
   /* G2 probe: the same draw with the (only) sampler set to nearest, which
    * returns the exact source texel at the pixel centre */
   uint64_t probe_iova = 0;
   const char *pwhy = NULL;
   if (pons_c4_mode() == 9) {
      if (f.nsamp != 1) {
         static __thread char s_p[96];   /* PONS v129 C2h: with the count */
         snprintf(s_p, sizeof(s_p), "not exactly one sampler bound (%u, e.g. DXVK's sampler "
                  "heap): G2 takes reader samples only", f.nsamp);
         pwhy = s_p;
      } else {
         const struct tu_descriptor_set *ss =
            cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS].sets[f.samp_set];
         uint32_t sd[FDL6_TEX_CONST_DWORDS];
         memcpy(sd, ss->mapped_ptr + f.samp_off / 4, sizeof(sd));
         if (CHIP >= A8XX)
            sd[0] &= ~(A8XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR | A8XX_TEX_SAMP_0_XY_MAG__MASK |
                       A8XX_TEX_SAMP_0_XY_MIN__MASK | A8XX_TEX_SAMP_0_ANISO__MASK);
         else
            sd[0] &= ~(A6XX_TEX_SAMP_0_MIPFILTER_LINEAR_NEAR | A6XX_TEX_SAMP_0_XY_MAG__MASK |
                       A6XX_TEX_SAMP_0_XY_MIN__MASK | A6XX_TEX_SAMP_0_ANISO__MASK);
         pwhy = pons_c4_set_copy(cmd, f.samp_set, f.samp_off / (FDL6_TEX_CONST_DWORDS * 4),
                                 sd, &probe_iova);
      }
   }
   tu_emit_cache_flush_renderpass<CHIP>(cmd);
   cmd->pons_c4.in_region = true;
   pons_fuse_emit_orig_region<CHIP>(cmd, PONS_C4_PRED_COPY, vertexCount, instanceCount,
                                    firstVertex, firstInstance);
   if (probe_iova)
      pons_c4_emit_set_region<CHIP>(cmd, PONS_C4_PRED_PROBE, f.samp_set, probe_iova,
                                    vertexCount, instanceCount, firstVertex,
                                    firstInstance);
   cmd->pons_c4.in_region = false;
   /* the predicate is set by the primary right before this secondary; keep
    * it to a single sysmem pass (no binning/BV replay of the region) */
   cmd->state.rp.disable_gmem = true;
   cmd->state.rp.force_render_mode_reason = "PONS C4 copy";
   cmd->pons_c4.has_copy = true;
   cmd->pons_c4.has_probe = probe_iova != 0;
   cmd->pons_c4.copy_w = w;
   cmd->pons_c4.copy_h = h;
   cmd->pons_c4.src_va = tu_desc_get_addr<CHIP>(f.desc);
   memcpy(cmd->pons_c4.src_desc, f.desc, sizeof(cmd->pons_c4.src_desc));
   if (pons_c4_log_on())
      fprintf(stderr, "[TU_FUSE_COPY] copy draw: region (src 0x%llx %ux%u%s)\n",
              (unsigned long long) cmd->pons_c4.src_va, w, h,
              probe_iova ? ", G2 probe region" : "");
   if (pwhy && pons_c4_log_on())
      fprintf(stderr, "[TU_FUSE_COPY] copy draw: no G2 probe region (%s)\n", pwhy);
   return true;
}

/* a reader of the armed copy's RT: ORIG + FUSED regions */
template <chip CHIP>
static bool
pons_c4_reader_draw(struct tu_cmd_buffer *cmd, uint32_t vertexCount,
                    uint32_t instanceCount, uint32_t firstVertex, uint32_t firstInstance)
{
   uint64_t seq = 0, dst_va = 0, lo = 0, hi = 0;
   uint32_t sd[FDL6_TEX_CONST_DWORDS];
   {
      std::lock_guard<std::mutex> g(s_c4a.mtx);
      if (!s_c4a.valid)
         return false;
      seq = s_c4a.seq;
      dst_va = s_c4a.dst_va;
      lo = s_c4a.dst_lo;
      hi = s_c4a.dst_hi;
      memcpy(sd, s_c4a.src_desc, sizeof(sd));
   }
   const unsigned touch =
      pons_c4_sets_touch<CHIP>(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lo, hi, 0, NULL);
   if (!touch)
      return false;   /* does not read the copy RT */
   const char *why = NULL;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY ||
       !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) ||
       cmd->state.rp.drawcall_count != 0 || cmd->pons_c4.has_reader ||
       cmd->pons_c4.has_copy)
      why = "not the first draw of a render-pass secondary";
   struct pons_c1_loc loc = {};
   if (!why)
      why = pons_fuse_find_sampled<CHIP>(cmd, dst_va, MAX_SETS, &loc, "copy RT");
   if (!why && touch != 1)
      why = "the copy RT image is bound more than once";
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   if (!why && !pons_c4_desc_equiv<CHIP>(ds->sets[loc.set]->mapped_ptr +
                                            loc.desc * FDL6_TEX_CONST_DWORDS, sd))
      why = "its descriptor of the copy RT differs from the source descriptor "
            "beyond the addresses";
   uint64_t iova = 0;
   if (!why)
      why = pons_c4_set_copy(cmd, loc.set, loc.desc, sd, &iova);
   if (why) {
      if (pons_c4_log_on())
         fprintf(stderr, "[TU_FUSE_COPY] reader draw: plain (%s) for copy#%llu\n", why,
                 (unsigned long long) seq);
      return false;   /* tu6_draw_common flags it as a plain read */
   }
   tu_emit_cache_flush_renderpass<CHIP>(cmd);
   cmd->pons_c4.in_region = true;
   pons_fuse_emit_orig_region<CHIP>(cmd, PONS_C4_PRED_ORIG, vertexCount, instanceCount,
                                    firstVertex, firstInstance);
   pons_c4_emit_set_region<CHIP>(cmd, PONS_C4_PRED_FUSED, loc.set, iova, vertexCount,
                                 instanceCount, firstVertex, firstInstance);
   cmd->pons_c4.in_region = false;
   cmd->state.rp.disable_gmem = true;
   cmd->state.rp.force_render_mode_reason = "PONS C4 copy reader";
   cmd->pons_c4.has_reader = true;
   cmd->pons_c4.claim_seq = seq;
   cmd->pons_c4.rd_set = (uint8_t) loc.set;
   cmd->pons_c4.rd_desc = (uint16_t) loc.desc;
   if (pons_c4_log_on())
      fprintf(stderr, "[TU_FUSE_COPY] reader draw: orig+fused regions for copy#%llu "
              "(rt = set %u binding %u [%u] desc %u, sets bound=%u)\n",
              (unsigned long long) seq, loc.set, loc.binding, loc.elem, loc.desc,
              ds->max_sets_bound);
   return true;
}

template <chip CHIP>
static bool
pons_c4_try_draw(struct tu_cmd_buffer *cmd, uint32_t vertexCount,
                 uint32_t instanceCount, uint32_t firstVertex,
                 uint32_t firstInstance)
{
   if (CHIP < A7XX || !cmd->device->physical_device->info->props.has_pred_bit)
      return false;
   const struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   if (fs && fs->pons_c4_kind == 1) {
      if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY ||
          !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) ||
          cmd->state.rp.drawcall_count != 0 || cmd->pons_c4.has_copy ||
          cmd->pons_c4.has_reader) {
         if (pons_c4_log_on())
            fprintf(stderr, "[TU_FUSE_COPY] copy draw: plain (not the first draw of a "
                    "render-pass secondary)\n");
         return false;
      }
      return pons_c4_copy_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                                     firstInstance);
   }
   return pons_c4_reader_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                                    firstInstance);
}
/* ==== end PONS v128 C4 (draw) ============================================= */

/* ==== PONS v131 C5: secondary draw check for fs.035d5a95cdab ============= */
template <chip CHIP>
static void
pons_c5_note_draw(struct tu_cmd_buffer *cmd)
{
   const struct tu_shader *fs = cmd->state.shaders[MESA_SHADER_FRAGMENT];
   if (!fs || fs->pons_c5_kind != 1)
      return;
   const char *why = NULL;
   uint32_t w = 0, h = 0;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_SECONDARY ||
       !(cmd->usage_flags & VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT) ||
       cmd->state.rp.drawcall_count != 0)
      why = "not the first draw of a render-pass secondary";
   if (!why) {
      const struct vk_render_pass_state *rp = &cmd->state.vk_rp;
      const struct vk_dynamic_graphics_state *dy = &cmd->vk.dynamic_graphics_state;
      if (rp->color_attachment_count != 1 ||
          rp->color_attachment_formats[0] != VK_FORMAT_R16G16B16A16_SFLOAT ||
          rp->depth_attachment_format != VK_FORMAT_UNDEFINED ||
          rp->stencil_attachment_format != VK_FORMAT_UNDEFINED)
         why = "RT layout is not 1 x R16G16B16A16_SFLOAT";
      else if (dy->vp.viewport_count < 1 || dy->vp.scissor_count < 1)
         why = "no viewport/scissor";
      else {
         const VkViewport &v = dy->vp.viewports[0];
         const float fw = v.width;
         const float fh = v.height < 0.0f ? -v.height : v.height;
         if (!(fw >= 1.0f && fh >= 1.0f && fw <= 16384.0f && fh <= 16384.0f) ||
             fw != (float) (uint32_t) fw || fh != (float) (uint32_t) fh)
            why = "viewport size";
         else if (v.x != 0.0f || v.width != fw ||
                  !((v.y == 0.0f && v.height == fh) || (v.y == fh && v.height == -fh)))
            why = "viewport is not full-screen";
         else {
            const VkRect2D &sc = dy->vp.scissors[0];
            if (sc.offset.x || sc.offset.y || sc.extent.width < (uint32_t) fw ||
                sc.extent.height < (uint32_t) fh)
               why = "scissor is not full-screen";
            else if (dy->ms.rasterization_samples > VK_SAMPLE_COUNT_1_BIT)
               why = "MSAA";
            else {
               w = (uint32_t) fw;
               h = (uint32_t) fh;
            }
         }
      }
   }
   if (!why) {
      struct pons_fuse_blend b = {};
      why = pons_fuse_get_blend(cmd, &b);
      if (!why && !(b.attachment_count >= 1 && !b.logic_op_enable &&
                    (b.color_write_enables & 1u) && !b.blend_enable0 &&
                    (b.write_mask0 & 0xfu) == 0xfu && !b.alpha_to_coverage))
         why = "blend / write mask is not plain RGBA (0xf)";
   }
   if (why) {
      if (pons_c5_log_on())
         fprintf(stderr, "[TU_FUSE_SSR_COPY] RP draw fs.035d5a95 skipped (%s)\n", why);
      return;
   }
   uint64_t src_va = 0;
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_GRAPHICS];
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   for (unsigned s = 0; s < ds->max_sets_bound && s < MAX_SETS && !src_va; s++) {
      const struct tu_descriptor_set *set = ds->sets[s];
      if (!set || !set->layout || !set->mapped_ptr)
         continue;
      const struct tu_descriptor_set_layout *L = set->layout;
      for (uint32_t b = 0; b < L->binding_count && !src_va; b++) {
         const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
         if (B->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
             B->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
            continue;
         if (B->offset + desc_bytes <= set->size)
            src_va = tu_desc_get_addr<CHIP>(set->mapped_ptr + B->offset / 4);
      }
   }
   cmd->pons_c5.has_draw = true;
   cmd->pons_c5.draw_w = w;
   cmd->pons_c5.draw_h = h;
   cmd->pons_c5.src_va = src_va;
}
/* ==== end PONS v131 C5 (draw) ============================================ */

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDraw(VkCommandBuffer commandBuffer,
           uint32_t vertexCount,
           uint32_t instanceCount,
           uint32_t firstVertex,
           uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   if (__builtin_expect(pons_c1_mode() != 0, 0) &&   /* PONS v122 C1 */
       pons_c1_try_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                              firstInstance))
      return;
   if (__builtin_expect(pons_c2_mode() != 0, 0) &&   /* PONS v127 C2 */
       pons_c2_try_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                              firstInstance))
      return;
   if (__builtin_expect(pons_c4_mode() != 0, 0) &&   /* PONS v128 C4 */
       pons_c4_try_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                              firstInstance))
      return;
   if (__builtin_expect(pons_c5_mode() != 0, 0))     /* PONS v131 C5 */
      pons_c5_note_draw<CHIP>(cmd);

   tu6_emit_vs_params(cmd, NULL, 0, firstVertex, firstInstance);

   tu6_draw_common<CHIP>(cmd, cs, false, vertexCount);

   uint64_t fst_i0 = 0, fst_i1 = 0;
   bool fst_on = false;
   if (__builtin_expect(pons_fs_timing_enabled(), 0)) {
      if (pons_fs_timing_alloc(cmd, vertexCount * instanceCount, &fst_i0, &fst_i1) != UINT32_MAX) {
         tu_cs_emit_wfi(cs);
         cs->reg_to_mem(fst_i0, CP_ALWAYS_ON_COUNTER(CHIP));
         fst_on = true;
      }
   }
   tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
   tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
   tu_cs_emit(cs, instanceCount);
   tu_cs_emit(cs, vertexCount);
   if (__builtin_expect(fst_on, 0)) {
      tu_cs_emit_wfi(cs);
      cs->reg_to_mem(fst_i1, CP_ALWAYS_ON_COUNTER(CHIP));
   }

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDraw);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMultiEXT(VkCommandBuffer commandBuffer,
                   uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount,
                   uint32_t firstInstance,
                   uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   if (!drawCount)
      return;

   bool has_tess = cmd->state.shaders[MESA_SHADER_TESS_CTRL]->variant;

   uint32_t max_vertex_count = 0;
   if (has_tess) {
      uint32_t i = 0;
      vk_foreach_multi_draw(draw, i, pVertexInfo, drawCount, stride) {
         max_vertex_count = MAX2(max_vertex_count, draw->vertexCount);
      }
   }

   uint32_t i = 0;
   vk_foreach_multi_draw(draw, i, pVertexInfo, drawCount, stride) {
      tu6_emit_vs_params(cmd, NULL, i, draw->firstVertex, firstInstance);

      if (i == 0)
         tu6_draw_common<CHIP>(cmd, cs, false, max_vertex_count);

      if (cmd->state.dirty & TU_CMD_DIRTY_VS_PARAMS) {
         tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, cmd->state.vs_params);
         cmd->state.dirty &= ~TU_CMD_DIRTY_VS_PARAMS;
      }

      tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 3);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
      tu_cs_emit(cs, instanceCount);
      tu_cs_emit(cs, draw->vertexCount);
   }

   if (i != 0)
      trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawMultiEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndexed(VkCommandBuffer commandBuffer,
                  uint32_t indexCount,
                  uint32_t instanceCount,
                  uint32_t firstIndex,
                  int32_t vertexOffset,
                  uint32_t firstInstance)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu6_emit_vs_params(cmd, NULL, 0, vertexOffset, firstInstance);

   tu6_draw_common<CHIP>(cmd, cs, true, indexCount);

   uint64_t fst_i0 = 0, fst_i1 = 0;
   bool fst_on = false;
   if (__builtin_expect(pons_fs_timing_enabled(), 0)) {
      if (pons_fs_timing_alloc(cmd, indexCount * instanceCount, &fst_i0, &fst_i1) != UINT32_MAX) {
         tu_cs_emit_wfi(cs);
         cs->reg_to_mem(fst_i0, CP_ALWAYS_ON_COUNTER(CHIP));
         fst_on = true;
      }
   }
   {
      static int s_diag_di = -1;
      if (s_diag_di < 0) { const char *e = getenv("TU_DIAG_V112"); s_diag_di = (e && e[0] == '1') ? 1 : 0; }
      if (__builtin_expect(s_diag_di, 0) && cmd->state.rp.pons_top_fs[0] &&
          strstr(cmd->state.rp.pons_top_fs, "ac6cdd946453")) {
         static uint32_t s_di_n = 0;
         if (s_di_n >= 250u && s_di_n < 285u)
            fprintf(stderr, "[TU_DIAG_UI_DI #%u] idxCnt=%u instCnt=%u firstIdx=%u vOff=%d firstInst=%u\n",
                    s_di_n, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
         s_di_n++;
      }
   }
   tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
   tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
   tu_cs_emit(cs, instanceCount);
   tu_cs_emit(cs, indexCount);
   tu_cs_emit(cs, firstIndex);
   tu_cs_emit_qw(cs, cmd->state.index_va);
   tu_cs_emit(cs, cmd->state.max_index_count);
   if (__builtin_expect(fst_on, 0)) {
      tu_cs_emit_wfi(cs);
      cs->reg_to_mem(fst_i1, CP_ALWAYS_ON_COUNTER(CHIP));
   }

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawIndexed);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawMultiIndexedEXT(VkCommandBuffer commandBuffer,
                          uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount,
                          uint32_t firstInstance,
                          uint32_t stride,
                          const int32_t *pVertexOffset)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   if (!drawCount)
      return;

   bool has_tess = cmd->state.shaders[MESA_SHADER_TESS_CTRL]->variant;

   uint32_t max_index_count = 0;
   if (has_tess) {
      uint32_t i = 0;
      vk_foreach_multi_draw_indexed(draw, i, pIndexInfo, drawCount, stride) {
         max_index_count = MAX2(max_index_count, draw->indexCount);
      }
   }

   uint32_t i = 0;
   vk_foreach_multi_draw_indexed(draw, i, pIndexInfo, drawCount, stride) {
      int32_t vertexOffset = pVertexOffset ? *pVertexOffset : draw->vertexOffset;
      tu6_emit_vs_params(cmd, NULL, i, vertexOffset, firstInstance);

      if (i == 0)
         tu6_draw_common<CHIP>(cmd, cs, true, max_index_count);

      if (cmd->state.dirty & TU_CMD_DIRTY_VS_PARAMS) {
         tu_cs_emit_pkt7(cs, CP_SET_DRAW_STATE, 3);
         tu_cs_emit_draw_state(cs, TU_DRAW_STATE_VS_PARAMS, cmd->state.vs_params);
         cmd->state.dirty &= ~TU_CMD_DIRTY_VS_PARAMS;
      }

      tu_cs_emit_pkt7(cs, CP_DRAW_INDX_OFFSET, 7);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
      tu_cs_emit(cs, instanceCount);
      tu_cs_emit(cs, draw->indexCount);
      tu_cs_emit(cs, draw->firstIndex);
      tu_cs_emit_qw(cs, cmd->state.index_va);
      tu_cs_emit(cs, cmd->state.max_index_count);
   }

   if (i != 0)
      trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawMultiIndexedEXT);

/* Various firmware bugs/inconsistencies mean that some indirect draw opcodes
 * do not wait for WFI's to complete before executing. Add a WAIT_FOR_ME if
 * pending for these opcodes. This may result in a few extra WAIT_FOR_ME's
 * with these opcodes, but the alternative would add unnecessary WAIT_FOR_ME's
 * before draw opcodes that don't need it.
 */
static void
draw_wfm(struct tu_cmd_buffer *cmd)
{
   cmd->state.renderpass_cache.flush_bits |=
      cmd->state.renderpass_cache.pending_flush_bits & TU_CMD_FLAG_WAIT_FOR_ME;
   cmd->state.renderpass_cache.pending_flush_bits &= ~TU_CMD_FLAG_WAIT_FOR_ME;
}

template <chip CHIP>
static uint32_t
tu_indirect_draw_max_count(uint32_t stride)
{
   if (CHIP < A8XX)
      return UINT32_MAX;

   if (stride == 0)
      return UINT32_MAX;

   const uint32_t max_fetch_size = ((1 << 20) - 1) * 4;
   /* Emit at least one draw per packet, even when stride exceeds max_fetch_size. */
   return MAX2(max_fetch_size / stride, 1);
}

/* See indirect_multi_binning_quirk. Returns true if legacy packets must be used. */
template <chip CHIP>
static bool
tu6_indirect_draw_quirk(struct tu_cmd_buffer *cmd, bool can_use_legacy)
{
   if (CHIP > A6XX || !cmd->device->physical_device->info->props.indirect_multi_binning_quirk)
      return false;

   if (cmd->state.rp.disable_gmem)
      return false;

   if (can_use_legacy && cmd->device->a6xx_use_legacy_indirect_draws && !vs_params_offset(cmd))
      return true;

   cmd->state.rp.disable_gmem = true;
   cmd->state.rp.force_render_mode_reason = "Indirect draw on a630_sqe firmware (CP_DRAW_INDIRECT_MULTI hang)";
   return false;
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirect(VkCommandBuffer commandBuffer,
                   VkBuffer _buffer,
                   VkDeviceSize offset,
                   uint32_t drawCount,
                   uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   struct tu_cs *cs = &cmd->draw_cs;

   const bool legacy = tu6_indirect_draw_quirk<CHIP>(cmd, true);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   if (cmd->device->physical_device->info->props.indirect_draw_wfm_quirk)
      draw_wfm(cmd);

   tu6_draw_common<CHIP>(cmd, cs, false, 0);

   if (legacy) {
      uint64_t indirect_va = vk_buffer_address(&buf->vk, offset);
      for (uint32_t i = 0; i < drawCount; i++) {
         tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT, 3);
         tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
         tu_cs_emit_qw(cs, indirect_va + (uint64_t) i * stride);
      }
      trace_end_draw(&cmd->rp_trace, cs);
      return;
   }

   const uint32_t dst_off = vs_params_offset(cmd);
   const uint32_t limit = tu_indirect_draw_max_count<CHIP>(stride);
   uint32_t remaining = drawCount;
   uint64_t indirect_va = vk_buffer_address(&buf->vk, offset);
   uint32_t draw_id_offset = 0;
   do {
      uint32_t chunk = MIN2(remaining, limit);

      if (dst_off)
         tu6_emit_vs_params(cmd, cs, 0, 0, 0, draw_id_offset, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, 6);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_NORMAL) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, chunk);
      tu_cs_emit_qw(cs, indirect_va);
      tu_cs_emit(cs, stride);

      remaining -= chunk;
      indirect_va += (uint64_t)chunk * stride;
      draw_id_offset += chunk;
   } while (remaining > 0);

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawIndirect);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndexedIndirect(VkCommandBuffer commandBuffer,
                          VkBuffer _buffer,
                          VkDeviceSize offset,
                          uint32_t drawCount,
                          uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   struct tu_cs *cs = &cmd->draw_cs;

   const bool legacy = tu6_indirect_draw_quirk<CHIP>(cmd, true);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   if (cmd->device->physical_device->info->props.indirect_draw_wfm_quirk)
      draw_wfm(cmd);

   tu6_draw_common<CHIP>(cmd, cs, true, 0);
   uint64_t fst_i0 = 0, fst_i1 = 0;
   bool fst_on = false;
   if (__builtin_expect(pons_fs_timing_enabled(), 0)) {
      if (pons_fs_timing_alloc(cmd, drawCount, &fst_i0, &fst_i1) != UINT32_MAX) {
         tu_cs_emit_wfi(cs);
         cs->reg_to_mem(fst_i0, CP_ALWAYS_ON_COUNTER(CHIP));
         fst_on = true;
      }
   }

   if (legacy) {
      uint64_t indirect_va = vk_buffer_address(&buf->vk, offset);
      for (uint32_t i = 0; i < drawCount; i++) {
         tu_cs_emit_pkt7(cs, CP_DRAW_INDX_INDIRECT, 6);
         tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
         tu_cs_emit_qw(cs, cmd->state.index_va);
         tu_cs_emit(cs, cmd->state.max_index_count);
         tu_cs_emit_qw(cs, indirect_va + (uint64_t) i * stride);
      }
      if (__builtin_expect(fst_on, 0)) {
      tu_cs_emit_wfi(cs);
      cs->reg_to_mem(fst_i1, CP_ALWAYS_ON_COUNTER(CHIP));
   }
   trace_end_draw(&cmd->rp_trace, cs);
      return;
   }

   const uint32_t dst_off = vs_params_offset(cmd);
   const uint32_t limit = tu_indirect_draw_max_count<CHIP>(stride);
   uint32_t remaining = drawCount;
   uint64_t indirect_va = vk_buffer_address(&buf->vk, offset);
   uint32_t draw_id_offset = 0;
   do {
      uint32_t chunk = MIN2(remaining, limit);

      if (dst_off)
         tu6_emit_vs_params(cmd, cs, 0, 0, 0, draw_id_offset, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, 9);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_INDEXED) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, chunk);
      tu_cs_emit_qw(cs, cmd->state.index_va);
      tu_cs_emit(cs, cmd->state.max_index_count);
      tu_cs_emit_qw(cs, indirect_va);
      tu_cs_emit(cs, stride);

      remaining -= chunk;
      indirect_va += (uint64_t)chunk * stride;
      draw_id_offset += chunk;
   } while (remaining > 0);

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawIndexedIndirect);

/* Split an *IndirectCount draw into multiple CP_DRAW_INDIRECT_MULTI packets,
 * each processing at most `limit` draws.
 *
 * The hardware reads the actual draw count from a GPU-side count buffer and
 * clamps it to the application's max_draw_count. Since the final count is
 * only known at execution time, per-packet counts are computed on the GPU:
 *
 *   slot[0] = min(count_buffer_value, max_draw_count)
 *   slot[i] = max(slot[0] - i * limit, 0)
 *
 * Each packet then uses INDIRECT_OP_INDIRECT_COUNT with slot[i] as its count
 * buffer and `limit` as the packet's maxDrawCount, so the hardware executes
 * min(slot[i], limit) draws from the corresponding slice of the indirect buffer
 */
template <chip CHIP>
static void
tu6_emit_indirect_count_split(struct tu_cmd_buffer *cmd,
                              struct tu_cs *cs,
                              enum a6xx_draw_indirect_opcode opcode,
                              uint32_t draw_initiator,
                              uint64_t indirect_va,
                              uint64_t count_va,
                              uint32_t stride,
                              uint32_t max_draw_count,
                              uint32_t limit,
                              uint32_t dst_off)
{
   assert(CHIP >= A8XX);

   max_draw_count = MIN2(max_draw_count, UINT32_MAX - limit);

   const uint32_t packets = max_draw_count ? 1 + (max_draw_count - 1) / limit : 0;
   const bool indexed = opcode == INDIRECT_OP_INDIRECT_COUNT_INDEXED;

   tu_cs_set_writeable(&cmd->sub_cs, true);
   struct tu_cs_memory counts;
   VkResult result = tu_cs_alloc(&cmd->sub_cs, packets, 1, &counts);
   tu_cs_set_writeable(&cmd->sub_cs, false);
   if (result != VK_SUCCESS) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return;
   }

   const struct tu_reg_value pipe_scratch = CP_SCRATCH_PIPE_REG(CHIP, 0, 0);

   /* Slot 0 = min(count, max_draw_count). */
   cs->mem_to_reg(pipe_scratch, count_va);
   cs->cond_write(pipe_scratch, pipe_scratch, {
                     .function = WRITE_GT,
                     .ref = max_draw_count,
                     .write_data = max_draw_count,
                  });
   cs->reg_to_mem(counts.iova, pipe_scratch);

   /* Slots 1.. hold max(clamped_count - i*limit, 0). */
   for (uint32_t i = 1; i < packets; i++) {
      const uint64_t slot_va = counts.iova + (uint64_t)i * sizeof(uint32_t);

      cs->rmw(pipe_scratch, {
                 .src1_add = true,
                 .src0 = 0xffffffff,
                 .src1 = -limit,
              });

      /* Underflow wraps above max_draw_count, so reset it to 0. */
      cs->cond_write(pipe_scratch, pipe_scratch, {
                        .function = WRITE_GT,
                        .ref = max_draw_count,
                        .write_data = 0,
                     });

      cs->reg_to_mem(slot_va, pipe_scratch);
   }

   /* Ensure count writes are visible before indirect draws read them. */
   tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

   for (uint32_t i = 0; i < packets; i++) {
      const uint64_t slot_va = counts.iova + (uint64_t)i * sizeof(uint32_t);
      const uint64_t indirect_slice_va = indirect_va + (uint64_t)i * limit * stride;

      if (dst_off)
         tu6_emit_vs_params(cmd, cs, 0, 0, 0, i * limit, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, indexed ? 11 : 8);
      tu_cs_emit(cs, draw_initiator);
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(opcode) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, limit);
      if (indexed) {
         tu_cs_emit_qw(cs, cmd->state.index_va);
         tu_cs_emit(cs, cmd->state.max_index_count);
      }
      tu_cs_emit_qw(cs, indirect_slice_va);
      tu_cs_emit_qw(cs, slot_va);
      tu_cs_emit(cs, stride);
   }
}

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirectCount(VkCommandBuffer commandBuffer,
                        VkBuffer _buffer,
                        VkDeviceSize offset,
                        VkBuffer countBuffer,
                        VkDeviceSize countBufferOffset,
                        uint32_t drawCount,
                        uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   VK_FROM_HANDLE(tu_buffer, count_buf, countBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu6_indirect_draw_quirk<CHIP>(cmd, false);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   /* It turns out that the firmware we have for a650 only partially fixed the
    * problem with CP_DRAW_INDIRECT_MULTI not waiting for WFI's to complete
    * before reading indirect parameters. It waits for WFI's before reading
    * the draw parameters, but after reading the indirect count :(.
    */
   draw_wfm(cmd);

   tu6_draw_common<CHIP>(cmd, cs, false, 0);

   const uint32_t dst_off = vs_params_offset(cmd);
   const uint32_t limit = tu_indirect_draw_max_count<CHIP>(stride);
   const uint64_t indirect_va = vk_buffer_address(&buf->vk, offset);
   const uint64_t count_va = vk_buffer_address(&count_buf->vk, countBufferOffset);

   if (limit < drawCount) {
      tu6_emit_indirect_count_split<CHIP>(cmd, cs,
                                    INDIRECT_OP_INDIRECT_COUNT,
                                    tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX),
                                    indirect_va, count_va, stride, drawCount,
                                    limit, dst_off);
   } else {
      if (dst_off)
         tu6_emit_vs_params(cmd, cs, 0, 0, 0, 0, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, 8);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_INDEX));
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_INDIRECT_COUNT) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, drawCount);
      tu_cs_emit_qw(cs, indirect_va);
      tu_cs_emit_qw(cs, count_va);
      tu_cs_emit(cs, stride);
   }

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawIndirectCount);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndexedIndirectCount(VkCommandBuffer commandBuffer,
                               VkBuffer _buffer,
                               VkDeviceSize offset,
                               VkBuffer countBuffer,
                               VkDeviceSize countBufferOffset,
                               uint32_t drawCount,
                               uint32_t stride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _buffer);
   VK_FROM_HANDLE(tu_buffer, count_buf, countBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   tu6_indirect_draw_quirk<CHIP>(cmd, false);
   tu6_emit_empty_vs_params<CHIP>(cmd);

   draw_wfm(cmd);

   tu6_draw_common<CHIP>(cmd, cs, true, 0);

   const uint32_t dst_off = vs_params_offset(cmd);
   const uint32_t limit = tu_indirect_draw_max_count<CHIP>(stride);
   const uint64_t indirect_va = vk_buffer_address(&buf->vk, offset);
   const uint64_t count_va = vk_buffer_address(&count_buf->vk, countBufferOffset);

   if (limit < drawCount) {
      tu6_emit_indirect_count_split<CHIP>(cmd, cs,
                                    INDIRECT_OP_INDIRECT_COUNT_INDEXED,
                                    tu_draw_initiator(cmd, DI_SRC_SEL_DMA),
                                    indirect_va, count_va, stride, drawCount,
                                    limit, dst_off);
   } else {
      if (dst_off)
         tu6_emit_vs_params(cmd, cs, 0, 0, 0, 0, true);

      tu_cs_emit_pkt7(cs, CP_DRAW_INDIRECT_MULTI, 11);
      tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_DMA));
      tu_cs_emit(cs, A6XX_CP_DRAW_INDIRECT_MULTI_1_OPCODE(INDIRECT_OP_INDIRECT_COUNT_INDEXED) |
                     A6XX_CP_DRAW_INDIRECT_MULTI_1_DST_OFF(dst_off));
      tu_cs_emit(cs, drawCount);
      tu_cs_emit_qw(cs, cmd->state.index_va);
      tu_cs_emit(cs, cmd->state.max_index_count);
      tu_cs_emit_qw(cs, indirect_va);
      tu_cs_emit_qw(cs, count_va);
      tu_cs_emit(cs, stride);
   }

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawIndexedIndirectCount);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDrawIndirectByteCountEXT(VkCommandBuffer commandBuffer,
                               uint32_t instanceCount,
                               uint32_t firstInstance,
                               VkBuffer _counterBuffer,
                               VkDeviceSize counterBufferOffset,
                               uint32_t counterOffset,
                               uint32_t vertexStride)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buf, _counterBuffer);
   struct tu_cs *cs = &cmd->draw_cs;

   /* All known firmware versions do not wait for WFI's with CP_DRAW_AUTO.
    * Plus, for the common case where the counter buffer is written by
    * vkCmdEndTransformFeedback, we need to wait for the CP_WAIT_MEM_WRITES to
    * complete which means we need a WAIT_FOR_ME anyway.
    */
   draw_wfm(cmd);

   tu6_emit_vs_params(cmd, NULL, 0, 0, firstInstance);

   tu6_draw_common<CHIP>(cmd, cs, false, 0);

   if (cmd->device->physical_device->info->props.draw_auto_stale_stride_quirk)
      tu_cs_emit_regs(cs, A6XX_PC_AUTO_VERTEX_STRIDE(vertexStride));

   tu_cs_emit_pkt7(cs, CP_DRAW_AUTO, 6);
   tu_cs_emit(cs, tu_draw_initiator(cmd, DI_SRC_SEL_AUTO_XFB));
   if (CHIP >= A7XX) {
      /* On a7xx the counter value and offset are shifted right by 2, so
       * the vertexStride should also be in units of dwords.
       */
      vertexStride = vertexStride >> 2;
   } else {
      /* On a6xx only the offset is shifted right by 2, so scale it up to
       * match the byte counter and stride.
       */
      counterOffset = counterOffset << 2;
   }
   tu_cs_emit(cs, instanceCount);
   tu_cs_emit_qw(cs, vk_buffer_address(&buf->vk, counterBufferOffset));
   tu_cs_emit(cs, counterOffset);
   tu_cs_emit(cs, vertexStride);

   trace_end_draw(&cmd->rp_trace, cs);
}
TU_GENX(tu_CmdDrawIndirectByteCountEXT);

/* Devices without HW multiview emulate it by replaying every draw once per
 * view, with the view index handed to the VS through a driver param which the
 * shader forwards to gl_Layer (see tu_nir_lower_multiview()).
 *
 * Instead of open-coding that loop in every draw entrypoint, the normal
 * entrypoints are wrapped in the dispatch table, so that rendering outside of
 * a multiview render pass - which is the vast majority of it - keeps taking
 * the exact same path as on devices with HW multiview.
 */
template <auto DRAW, typename... Args>
static VKAPI_ATTR void VKAPI_CALL
tu_sw_multiview_draw(VkCommandBuffer commandBuffer, Args... args)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   uint32_t view_mask = cmd->state.vk_mv.view_mask;
   if (!view_mask) {
      DRAW(commandBuffer, args...);
      return;
   }

   assert(!cmd->state.sw_multiview);
   cmd->state.sw_multiview = true;
   u_foreach_bit(view, view_mask) {
      cmd->state.sw_view_index = view;
      DRAW(commandBuffer, args...);
   }
   cmd->state.sw_multiview = false;
}

template <chip CHIP>
static void
tu_install_sw_multiview_draws(struct vk_device_dispatch_table *dispatch_table)
{
   dispatch_table->CmdDraw =
      tu_sw_multiview_draw<tu_CmdDraw<CHIP>>;
   dispatch_table->CmdDrawMultiEXT =
      tu_sw_multiview_draw<tu_CmdDrawMultiEXT<CHIP>>;
   dispatch_table->CmdDrawIndexed =
      tu_sw_multiview_draw<tu_CmdDrawIndexed<CHIP>>;
   dispatch_table->CmdDrawMultiIndexedEXT =
      tu_sw_multiview_draw<tu_CmdDrawMultiIndexedEXT<CHIP>>;
   dispatch_table->CmdDrawIndirect =
      tu_sw_multiview_draw<tu_CmdDrawIndirect<CHIP>>;
   dispatch_table->CmdDrawIndexedIndirect =
      tu_sw_multiview_draw<tu_CmdDrawIndexedIndirect<CHIP>>;
   dispatch_table->CmdDrawIndirectCount =
      tu_sw_multiview_draw<tu_CmdDrawIndirectCount<CHIP>>;
   dispatch_table->CmdDrawIndexedIndirectCount =
      tu_sw_multiview_draw<tu_CmdDrawIndexedIndirectCount<CHIP>>;
   dispatch_table->CmdDrawIndirectByteCountEXT =
      tu_sw_multiview_draw<tu_CmdDrawIndirectByteCountEXT<CHIP>>;
}

void
tu_install_sw_multiview_draw_entrypoints(
   struct vk_device_dispatch_table *dispatch_table,
   const struct fd_dev_info *info)
{
   assert(!info->props.has_hw_multiview);
   FD_CALLX(info, tu_install_sw_multiview_draws)(dispatch_table);
}

struct tu_dispatch_info
{
   /**
    * Determine the layout of the grid (in block units) to be used.
    */
   uint32_t blocks[3];

   /**
    * A starting offset for the grid. If unaligned is set, the offset
    * must still be aligned.
    */
   uint32_t offsets[3];
   /**
    * Whether it's an unaligned compute dispatch.
    */
   bool unaligned;

   /**
    * Indirect compute parameters resource.
    */
   VkDeviceAddress indirect;
};

static inline struct ir3_driver_params_cs
build_driver_params_cs(const struct ir3_shader_variant *variant,
                       const struct tu_dispatch_info *info)
{
   unsigned subgroup_size = variant->info.subgroup_size;
   unsigned subgroup_shift = util_logbase2(subgroup_size);

   return (struct ir3_driver_params_cs) {
      .num_work_groups_x = info->blocks[0],
      .num_work_groups_y = info->blocks[1],
      .num_work_groups_z = info->blocks[2],
      .work_dim = 0,
      .base_group_x = info->offsets[0],
      .base_group_y = info->offsets[1],
      .base_group_z = info->offsets[2],
      .subgroup_size = subgroup_size,
      .local_group_size_x = 0,
      .local_group_size_y = 0,
      .local_group_size_z = 0,
      .subgroup_id_shift = subgroup_shift,
   };
}

template <chip CHIP>
static void
tu_emit_compute_driver_params(struct tu_cmd_buffer *cmd,
                              struct tu_cs *cs,
                              const struct tu_dispatch_info *info)
{
   mesa_shader_stage type = MESA_SHADER_COMPUTE;
   const struct tu_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   const struct ir3_shader_variant *variant = shader->variant;
   const struct ir3_const_state *const_state = variant->const_state;
   unsigned subgroup_size = variant->info.subgroup_size;
   unsigned subgroup_shift = util_logbase2(subgroup_size);

   if (cmd->device->physical_device->info->props.load_shader_consts_via_preamble) {
      uint32_t num_consts = const_state->driver_params_ubo.size;
      if (num_consts == 0)
         return;

      bool direct_indirect_load =
         !(info->indirect & 0xf) &&
         !(info->indirect && num_consts > IR3_DP_CS(base_group_x));

      uint64_t iova = 0;

      if (!info->indirect) {
         struct ir3_driver_params_cs driver_params =
            build_driver_params_cs(variant, info);

         assert(num_consts <= dword_sizeof(driver_params));

         struct tu_cs_memory consts;
         uint32_t consts_vec4 = DIV_ROUND_UP(num_consts, 4);
         VkResult result = tu_cs_alloc(&cmd->sub_cs, consts_vec4, 4, &consts);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return;
         }
         memcpy(consts.map, &driver_params, num_consts * sizeof(uint32_t));
         iova = consts.iova;
      } else if (direct_indirect_load) {
         iova = info->indirect;
      } else {
         /* Vulkan guarantees only 4 byte alignment for indirect_offset.
          * However, CP_LOAD_STATE.EXT_SRC_ADDR needs 16 byte alignment.
          */

         uint64_t indirect_iova = info->indirect;

         /* Wait for any previous uses to finish. */
         tu_cs_emit_wfi(cs);

         for (uint32_t i = 0; i < 3; i++) {
            tu_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(cs, 0);
            tu_cs_emit_qw(cs, global_iova_arr(cmd, cs_indirect_xyz, i));
            tu_cs_emit_qw(cs, indirect_iova + i * sizeof(uint32_t));
         }

         /* Fill out IR3_DP_CS_SUBGROUP_SIZE and IR3_DP_SUBGROUP_ID_SHIFT for
          * indirect dispatch.
          */
         if (info->indirect && num_consts > IR3_DP_CS(base_group_x)) {
            uint32_t indirect_driver_params[8] = {
               0, 0, 0, subgroup_size,
               0, 0, 0, subgroup_shift,
            };
            bool emit_local = num_consts > IR3_DP_CS(local_group_size_x);
            uint32_t emit_size = emit_local ? 8 : 4;

            tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + emit_size);
            tu_cs_emit_qw(cs, global_iova_arr(cmd, cs_indirect_xyz, 0) + 4 * sizeof(uint32_t));
            for (uint32_t i = 0; i < emit_size; i++) {
               tu_cs_emit(cs, indirect_driver_params[i]);
            }
         }

         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
         tu_cs_emit_wfi(cs);

         iova = global_iova(cmd, cs_indirect_xyz[0]);
      }

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 5);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(const_state->driver_params_ubo.idx) |
               CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
               CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
               CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
               CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      int size_vec4s = DIV_ROUND_UP(num_consts, 4);
      tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));

   } else {
      uint32_t offset =
         const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
      if (!ir3_const_can_upload(&const_state->allocs,
                                IR3_CONST_ALLOC_DRIVER_PARAMS,
                                variant->constlen))
         return;

      uint32_t num_consts = MIN2(const_state->num_driver_params,
                                 (variant->constlen - offset) * 4);

      if (!info->indirect) {
         struct ir3_driver_params_cs driver_params =
            build_driver_params_cs(variant, info);

         assert(num_consts <= dword_sizeof(driver_params));

         /* push constants */
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3 + num_consts);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
                  CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                  CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                  CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
                  CP_LOAD_STATE6_0_NUM_UNIT(num_consts / 4));
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit_array(cs, reinterpret_cast<uint32_t *>(&driver_params), num_consts);
      } else if (!(info->indirect & 0xf)) {
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
                     CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                     CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                     CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
                     CP_LOAD_STATE6_0_NUM_UNIT(1));
         tu_cs_emit_qw(cs, info->indirect);
      } else {
         /* Vulkan guarantees only 4 byte alignment for indirect_offset.
          * However, CP_LOAD_STATE.EXT_SRC_ADDR needs 16 byte alignment.
          */

         /* Wait for any previous uses to finish. */
         tu_cs_emit_wfi(cs);

         for (uint32_t i = 0; i < 3; i++) {
            tu_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 5);
            tu_cs_emit(cs, 0);
            tu_cs_emit_qw(cs, global_iova_arr(cmd, cs_indirect_xyz, i));
            tu_cs_emit_qw(cs, info->indirect + i * 4);
         }

         tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
         tu_emit_event_write<CHIP>(cmd, cs, FD_CACHE_INVALIDATE);
         tu_cs_emit_wfi(cs);

         tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 3);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset) |
                     CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                     CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                     CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
                     CP_LOAD_STATE6_0_NUM_UNIT(1));
         tu_cs_emit_qw(cs, global_iova(cmd, cs_indirect_xyz[0]));
      }

      /* Fill out IR3_DP_CS_SUBGROUP_SIZE and IR3_DP_SUBGROUP_ID_SHIFT for
       * indirect dispatch.
       */
      if (info->indirect && num_consts > IR3_DP_CS(base_group_x)) {
         bool emit_local = num_consts > IR3_DP_CS(local_group_size_x);
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(type), 7 + (emit_local ? 4 : 0));
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(offset + (IR3_DP_CS(base_group_x) / 4)) |
                  CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                  CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                  CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(type)) |
                  CP_LOAD_STATE6_0_NUM_UNIT((num_consts - IR3_DP_CS(base_group_x)) / 4));
         tu_cs_emit_qw(cs, 0);
         tu_cs_emit(cs, 0); /* BASE_GROUP_X */
         tu_cs_emit(cs, 0); /* BASE_GROUP_Y */
         tu_cs_emit(cs, 0); /* BASE_GROUP_Z */
         tu_cs_emit(cs, subgroup_size);
         if (emit_local) {
            assert(num_consts == align(IR3_DP_CS(subgroup_id_shift), 4));
            tu_cs_emit(cs, 0); /* LOCAL_GROUP_SIZE_X */
            tu_cs_emit(cs, 0); /* LOCAL_GROUP_SIZE_Y */
            tu_cs_emit(cs, 0); /* LOCAL_GROUP_SIZE_Z */
            tu_cs_emit(cs, subgroup_shift);
         }
      }
   }
}

/* num_groups is NULL when it is not known. */
namespace {
struct PonsCsTimingSlot {
   char blake3[16];
   uint32_t wg_x, wg_y, wg_z, instrs, waves, lx, ly, lz;
};
struct PonsCsTimingState {
   pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
   struct tu_bo *bo = NULL;
   uint64_t *ts = NULL;
   PonsCsTimingSlot *meta = NULL;
   uint32_t cap = 65536;
   uint32_t cursor = 0;
   int enabled = -1;
};
static PonsCsTimingState s_cst;

static bool pons_cs_timing_enabled() {
   if (__builtin_expect(s_cst.enabled < 0, 0)) {
      const char *v = getenv("TU_CS_TIMING");
      s_cst.enabled = (v && v[0] == '1') ? 1 : 0;
   }
   return s_cst.enabled == 1;
}

/* PONS v119e: RP timeline restricted to the exact time window of the CS dump */
static void pons_tl_sync_rp(uint32_t start, uint32_t slot)
{
   uint64_t tmin = UINT64_MAX, tmax = 0;
   for (uint32_t i = start; i < slot; i++) {
      uint64_t t0 = __atomic_load_n(&s_cst.ts[2u * i], __ATOMIC_RELAXED);
      uint64_t t1 = __atomic_load_n(&s_cst.ts[2u * i + 1u], __ATOMIC_RELAXED);
      if (t0 && t1 && t1 >= t0 && (t1 - t0) < 19200000ull * 2ull) {
         if (t0 < tmin) tmin = t0;
         if (t1 > tmax) tmax = t1;
      }
   }
   if (!s_rpt.ts || !s_rpt.meta || tmax == 0)
      return;
   pthread_mutex_lock(&s_rpt.mtx);
   FILE *tf = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/frame_timeline_rp_sync.tsv", "w");
   if (tf) {
      fprintf(tf, "type\tidx\tt0\tt1\tdur_us\tinfo\textra\n");
      uint32_t n = s_rpt.cursor < s_rpt.cap ? s_rpt.cursor : s_rpt.cap;
      for (uint32_t i = 0; i < n; i++) {
         uint64_t t0 = __atomic_load_n(&s_rpt.ts[2u * i], __ATOMIC_RELAXED);
         uint64_t t1 = __atomic_load_n(&s_rpt.ts[2u * i + 1u], __ATOMIC_RELAXED);
         if (t0 && t1 && t1 >= t0 && t0 >= tmin && t0 <= tmax && (t1 - t0) < 19200000ull * 2ull)
            fprintf(tf, "RP\t%u\t%llu\t%llu\t%.1f\t%s\tdraws=%u\n", i,
                    (unsigned long long)t0, (unsigned long long)t1,
                    (double)(t1 - t0) / 19.2, s_rpt.meta[i].key, s_rpt.meta[i].draws);
      }
      fclose(tf);
   }
   pthread_mutex_unlock(&s_rpt.mtx);
}

static uint32_t pons_cs_timing_alloc(struct tu_device *dev, const struct ir3_shader_variant *v,
                                     const struct tu_dispatch_info *info, uint64_t *out_iova0, uint64_t *out_iova1) {
   pthread_mutex_lock(&s_cst.mtx);
   if (!s_cst.bo) {
      if (tu_bo_init_new(dev, NULL, &s_cst.bo, (uint64_t)s_cst.cap * 16ull, TU_BO_ALLOC_NO_FLAGS, "pons_cs_timing") == VK_SUCCESS &&
          tu_bo_map(dev, s_cst.bo, NULL) == VK_SUCCESS) {
         s_cst.ts = (uint64_t *)s_cst.bo->map;
         memset(s_cst.ts, 0, (size_t)s_cst.cap * 16u);
         s_cst.meta = (PonsCsTimingSlot *)calloc(s_cst.cap, sizeof(PonsCsTimingSlot));
      } else {
         s_cst.enabled = 0;
         pthread_mutex_unlock(&s_cst.mtx);
         return UINT32_MAX;
      }
   }
   uint32_t slot = s_cst.cursor++;
   if (slot >= s_cst.cap) {
      pthread_mutex_unlock(&s_cst.mtx);
      return UINT32_MAX;
   }
   PonsCsTimingSlot *m = &s_cst.meta[slot];
   snprintf(m->blake3, sizeof(m->blake3), "%.12s", v ? v->blake3_str : "?");
   m->wg_x = info->indirect ? 0 : info->blocks[0];
   m->wg_y = info->indirect ? 0 : info->blocks[1];
   m->wg_z = info->indirect ? 0 : info->blocks[2];
   m->instrs = v ? v->info.instrs_count : 0;
   m->waves = v ? v->info.max_waves : 0;
   m->lx = v ? v->local_size[0] : 0;
   m->ly = v ? v->local_size[1] : 0;
   m->lz = v ? v->local_size[2] : 0;
   *out_iova0 = s_cst.bo->iova + (uint64_t)slot * 16ull;
   *out_iova1 = *out_iova0 + 8ull;

   if (slot > 0 && (slot & 1023u) == 0u) {
      struct Agg { uint64_t ticks = 0, calls = 0, wg = 0; uint32_t instrs = 0, waves = 0, lx = 0, ly = 0; };
      std::unordered_map<std::string, Agg> agg;
      for (uint32_t i = 0; i < slot; i++) {
         uint64_t t0 = __atomic_load_n(&s_cst.ts[2u * i], __ATOMIC_RELAXED);
         uint64_t t1 = __atomic_load_n(&s_cst.ts[2u * i + 1u], __ATOMIC_RELAXED);
         if (t0 && t1 && t1 >= t0 && (t1 - t0) < 19200000ull * 2ull) {
            auto &a = agg[s_cst.meta[i].blake3];
            a.ticks += (t1 - t0);
            a.calls++;
            a.wg += (uint64_t)s_cst.meta[i].wg_x * s_cst.meta[i].wg_y * s_cst.meta[i].wg_z;
            a.instrs = s_cst.meta[i].instrs;
            a.waves = s_cst.meta[i].waves;
            a.lx = s_cst.meta[i].lx;
            a.ly = s_cst.meta[i].ly;
         }
      }
      FILE *f = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/gpu_prof_cs_timing.tsv", "w");
      if (f) {
         fprintf(f, "blake3\ttotal_us\tcalls\tavg_us\ttotal_wg\tinstrs\twaves\tlx\tly\n");
         for (const auto &kv : agg) {
            double us = (double)kv.second.ticks / 19.2;
            fprintf(f, "%s\t%.1f\t%llu\t%.1f\t%llu\t%u\t%u\t%u\t%u\n",
                    kv.first.c_str(), us, (unsigned long long)kv.second.calls,
                    kv.second.calls ? us / kv.second.calls : 0.0,
                    (unsigned long long)kv.second.wg,
                    kv.second.instrs, kv.second.waves, kv.second.lx, kv.second.ly);
         }
         fclose(f);
      }
      const char *tlv = getenv("TU_FRAME_TIMELINE");
      if (tlv && tlv[0] == '1' && slot >= 512u) {
         FILE *tf = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/frame_timeline_cs.tsv", "w");
         if (tf) {
            fprintf(tf, "type\tidx\tt0\tt1\tdur_us\tinfo\textra\n");
            uint32_t start = (slot > 2400u) ? (slot - 2400u) : 0u;
            for (uint32_t i = start; i < slot; i++) {
               uint64_t t0 = __atomic_load_n(&s_cst.ts[2u * i], __ATOMIC_RELAXED);
               uint64_t t1 = __atomic_load_n(&s_cst.ts[2u * i + 1u], __ATOMIC_RELAXED);
               if (t0 && t1 && t1 >= t0 && (t1 - t0) < 19200000ull * 2ull) {
                  fprintf(tf, "CS\t%u\t%llu\t%llu\t%.1f\tcs.%s\twg=%ux%ux%u_w%u_i%u\n",
                          i, (unsigned long long)t0, (unsigned long long)t1,
                          (double)(t1 - t0) / 19.2, s_cst.meta[i].blake3,
                          s_cst.meta[i].wg_x, s_cst.meta[i].wg_y, s_cst.meta[i].wg_z,
                          s_cst.meta[i].waves, s_cst.meta[i].instrs);
               }
            }
            fclose(tf);
         }
         pons_tl_sync_rp((slot > 2400u) ? (slot - 2400u) : 0u, slot);
      }
   }
   pthread_mutex_unlock(&s_cst.mtx);
   return slot;
}
} // anonymous namespace

template <chip CHIP>
static struct tu_reg_value
tu_cs_wge_cntl(const struct tu_device *dev, const struct ir3_shader_variant *v, const uint32_t *num_groups)
{
   enum a6xx_threadsize thrsz = v->info.double_threadsize ? THREAD128 : THREAD64;
   enum a6xx_threadsize thrsz_cs = dev->physical_device->info->props.supports_double_threadsize ? thrsz : THREAD128;
   bool z_column_order = ir3_cs_z_column_order(v, v->local_size, num_groups);
   unsigned tile_height = ir3_cs_wg_tile_height(v->local_size[1], z_column_order);
   return SP_CS_WGE_CNTL(CHIP, .linearlocalidregid = regid(63, 0), .threadsize = thrsz_cs,
                         .workgrouprastorderzfirsten = z_column_order, .wgtilewidth = 4, .wgtileheight = tile_height);
}

/* PONS v135: LPAC v2 Stage 2 — provably sound buffer-only compute classifier.
 * Once COPY_BUF2IMG has been bypassed onto GFX cmd->cs (lpac_saw_img_xfer), a
 * compute dispatch may only route to lpac_cs if:
 *  1) zero active descriptor sets use VK_EXT_descriptor_buffer (dbuf_mask[1]),
 *  2) every active descriptor set is bound with a valid layout,
 *  3) zero compute-stage bindings are image/AS/mutable descriptors (disjoint from
 *     all COPY_BUF2IMG dstImages),
 *  4) every writable buffer descriptor (SSBO/SSBOD/STB) is CPU-readable and
 *     disjoint in GPU VA from all bypassed COPY_BUF2IMG srcBuffer ranges (zero WAR). */
template <chip CHIP>
static bool
pons_lpac_dispatch_is_buf_only(struct tu_cmd_buffer *cmd,
                               const struct tu_shader *shader,
                               const char **out_why)
{
   if (!shader) {
      *out_why = "no_shader";
      return false;
   }
   if (cmd->lpac_b2i_src_overflow) {
      *out_why = "b2i_src_overflow";
      return false;
   }
   const uint32_t mask = shader->active_desc_sets;
   if (mask >> MAX_SETS) {
      *out_why = "set_mask_oob";
      return false;
   }
   if (mask & cmd->pons_c2.dbuf_mask[1]) {
      *out_why = "desc_buffer";
      return false;
   }
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   uint32_t dyn_base = 0;
   for (uint32_t s = 0; s < MAX_SETS; s++) {
      const struct tu_descriptor_set *set = ds->sets[s];
      const struct tu_descriptor_set_layout *L = set ? set->layout : NULL;
      uint32_t my_dyn = dyn_base;
      if (L)
         dyn_base += L->dynamic_offset_size;
      if (!(mask & (1u << s)))
         continue;
      if (!set || !L) {
         *out_why = "unbound_set";
         return false;
      }
      const uint32_t set_bytes = (set == &ds->push_set) ? set->host_size : set->size;
      for (uint32_t b = 0; b < L->binding_count; b++) {
         const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
         if (!B->array_size)
            continue;
         if (!(B->shader_stages & VK_SHADER_STAGE_COMPUTE_BIT))
            continue;
         switch (B->type) {
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
         case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
         case VK_DESCRIPTOR_TYPE_SAMPLER:
         case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
            break;
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
         case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
         case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: {
            if (cmd->lpac_b2i_src_count == 0)
               break;
            if (B->array_size > 64) {
               *out_why = "ssbo_arr_large";
               return false;
            }
            const bool is_dyn = vk_descriptor_type_is_dynamic(B->type);
            if (!is_dyn && !set->mapped_ptr) {
               *out_why = "ssbo_unmapped";
               return false;
            }
            for (uint32_t e = 0; e < B->array_size; e++) {
               const uint32_t *cd;
               if (is_dyn) {
                  uint32_t off_dw = (my_dyn + B->dynamic_offset_offset) / 4 + e * (B->size / 4);
                  if (off_dw + FDL6_TEX_CONST_DWORDS > ARRAY_SIZE(ds->dynamic_descriptors)) {
                     *out_why = "dyn_oob";
                     return false;
                  }
                  cd = ds->dynamic_descriptors + off_dw;
               } else {
                  uint32_t off_b = B->offset + e * B->size;
                  if (off_b + FDL6_TEX_CONST_DWORDS * 4 > set_bytes) {
                     *out_why = "desc_oob";
                     return false;
                  }
                  cd = set->mapped_ptr + off_b / 4;
               }
               uint32_t *d = const_cast<uint32_t *>(cd);
               uint64_t va = tu_desc_get_buffer_addr<CHIP>(d);
               if (!va)
                  continue;
               enum a6xx_format fmt = tu_desc_get_format<CHIP>(d);
               uint64_t bs = fmt == FMT6_32_UINT ? 4 : fmt == FMT6_16_UINT ? 2 : fmt == FMT6_8_UINT ? 1 : 16;
               uint64_t elems;
               if (CHIP >= A8XX) {
                  elems = pkt_field_get(A8XX_TEX_MEMOBJ_2_NUM_ELEMENTS, d[2]);
               } else {
                  elems = pkt_field_get(A6XX_TEX_MEMOBJ_1_WIDTH, d[1]) |
                          ((uint64_t)pkt_field_get(A6XX_TEX_MEMOBJ_1_HEIGHT, d[1]) << 15);
                  va += (uint64_t)pkt_field_get(A6XX_TEX_MEMOBJ_2_STARTOFFSETTEXELS, d[2]) * (bs <= 4 ? bs : 1);
               }
               uint64_t sz = elems * bs;
               uint64_t end = sz ? (va + sz) : (va + 1);
               if (end < va) {
                  *out_why = "va_wrap";
                  return false;
               }
               for (uint32_t r = 0; r < cmd->lpac_b2i_src_count; r++) {
                  if (va < cmd->lpac_b2i_src_hi[r] && end > cmd->lpac_b2i_src_lo[r]) {
                     *out_why = "war_b2i_src";
                     return false;
                  }
               }
            }
            break;
         }
         case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
            *out_why = "cs_sampled_img";
            return false;
         case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
            *out_why = "cs_storage_img";
            return false;
         case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
            *out_why = "cs_combined_img";
            return false;
         case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
            *out_why = "cs_input_att";
            return false;
         case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
            *out_why = "cs_accel_struct";
            return false;
         default:
            *out_why = "cs_unknown_desc";
            return false;
         }
      }
   }
   return true;
}

template <chip CHIP>
static void
tu_dispatch(struct tu_cmd_buffer *cmd,
            const struct tu_dispatch_info *info)
{
   if (!info->indirect &&
       (info->blocks[0] == 0 || info->blocks[1] == 0 || info->blocks[2] == 0))
      return;

   struct tu_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   const char *lpac_reject_why = NULL;
   bool use_lpac = cmd->lpac_active && !cmd->lpac_sealed &&
                   !info->indirect && (!pons_lpac_v2() || !info->unaligned) &&
                   shader && !shader->variant->info.uses_ray_intersection &&
                   !cmd->device->dbg_renderpass_stomp_cs;
   if (use_lpac && cmd->lpac_saw_img_xfer) {
      if (!pons_lpac_dispatch_is_buf_only<CHIP>(cmd, shader, &lpac_reject_why))
         use_lpac = false;
   }
   if (!use_lpac && !cmd->lpac_sealed) {
      const char *why = lpac_reject_why ? lpac_reject_why :
                        (info->indirect ? "dispatch_indirect" :
                         (info->unaligned ? "dispatch_unaligned" : "dispatch_ineligible"));
      tu_lpac_seal_why(cmd, why);
   }
   if (!use_lpac)
      cmd->lpac_has_gfx_compute = true;
   if (__builtin_expect(PONS_FUSE_WATCH(cmd), 0))
      pons_lpac_trace(cmd, use_lpac ? "D" : (info->indirect ? "di" : "d"));

   struct tu_cs *cs = use_lpac ? tu_lpac_acquire_cs(cmd) : &cmd->cs;
   if (__builtin_expect(pons_gpu_prof_enabled(), 0) && shader) {
      uint64_t wg = info->indirect ? 0ull : ((uint64_t)info->blocks[0] * info->blocks[1] * info->blocks[2]);
      pons_prof_record(shader->variant, wg, info->indirect != 0);
   }

   bool emit_instrlen_workaround =
      !use_lpac &&
      shader->variant->instrlen >
      cmd->device->physical_device->info->props.instr_cache_size;

   if (use_lpac) {
      if (cmd->lpac_bound_shader != shader || cmd->state.cs_pipeline_dirty) {
         tu_cs_emit_state_ib(cs, shader->state);
         cmd->lpac_bound_shader = shader;
         cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
         cmd->state.cs_pipeline_dirty = false;
      }
      cmd->lpac_dispatches++;
      if (cmd->lpac_saw_img_xfer)
         cmd->lpac_cloth_dispatches++;
      cmd->lpac_total_wgs += (uint64_t)info->blocks[0] * info->blocks[1] * info->blocks[2];
   } else if ((pons_lpac_log_enabled() && cmd->lpac_seal_ra && (cmd->lpac_post_seal_disp++, cmd->lpac_post_seal_wgs += info->indirect ? 0ull : (uint64_t)info->blocks[0] * info->blocks[1] * info->blocks[2], false)) ||
              cmd->device->dbg_renderpass_stomp_cs || cmd->state.cs_pipeline_dirty) {
      tu_cs_emit_state_ib(&cmd->cs, shader->state);
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
      cmd->state.cs_pipeline_dirty = false;
   }

   if (emit_instrlen_workaround) {
      tu_cs_emit_regs(cs, A6XX_SP_PS_INSTR_SIZE(shader->variant->instrlen));
      tu_emit_event_write<CHIP>(cmd, cs, FD_LABEL);
   }

   if (!use_lpac) {
      cmd->device->autotune->emit_reset_rp_hash_draw_state(cmd, cs);
      tu_emit_cache_flush<CHIP>(cmd);
   } else {
      tu6_emit_lpac_flushes_impl<CHIP>(cmd, cs);
   }

   /* note: no reason to have this in a separate IB */
   tu_cs_emit_state_ib(cs, tu_emit_consts<CHIP>(cmd, true));

   tu_emit_compute_driver_params<CHIP>(cmd, cs, info);

   if (cmd->state.dirty & TU_CMD_DIRTY_COMPUTE_DESC_SETS) {
      tu6_emit_descriptor_sets<CHIP>(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cs);
      tu_cs_emit_state_ib(cs, cmd->state.compute_load_state);
   }

   cmd->state.dirty &= ~TU_CMD_DIRTY_COMPUTE_DESC_SETS;

   tu_set_render_mode<CHIP>(cs, {RM6_COMPUTE});

   const uint16_t *local_size = shader->variant->local_size;
   const uint32_t *num_groups = info->blocks;

   if (CHIP >= A7XX) {
      bool num_groups_known = !info->indirect && !info->unaligned;
      tu_cs_emit_regs(cs, tu_cs_wge_cntl<CHIP>(cmd->device, shader->variant, num_groups_known ? num_groups : NULL));
   }

   if (info->unaligned) {
      assert(CHIP >= A7XX);

      if (info->indirect) {
         /* This path is tailored for BVH building and currently only supports
          * 1-dimensional dispatches with a power-of-two local size. We use
          * CP_RUN_OPENCL instead of CP_EXEC_CS in order to dynamically set
          * SP_CS_KERNEL_GROUP_X, which is usually set implicitly by the
          * packet, to the number of workgroups. The registers for Y and Z
          * dimensions should be unused because we set the kernel dimension to
          * 1.
          */
         assert(local_size[1] == 1 && local_size[2] == 1);
         assert(util_is_power_of_two_nonzero(local_size[0]));

         tu_cs_emit_regs(cs,
                         SP_CS_NDRANGE_0(CHIP, .kerneldim = 1,
                                                 .localsizex = local_size[0] - 1));

         tu_cs_emit_regs(cs, SP_CS_NDRANGE_2(CHIP, .globaloff_x = 0));

         /* This does:
          * - waits for pending cache flushes to finish
          * - CP_WAIT_FOR_ME
          *
          * In a sequence of indirect dispatches this shouldn't wait for the
          * previous dispatches to finish.
          */
         cs->mem_to_reg(SP_CS_NDRANGE_1(CHIP), info->indirect);

         cs->scratch_write(tu_scratch(tu_dispatch.scratch0), ~0);

         /* CP_REG_RMW and CP_REG_TO_SCRATCH implicitly do a CP_WAIT_FOR_ME
          * and on A750 CP_WAIT_FOR_IDLE (which is a full pipeline stall) that
          * we don't want, so manually wait for the CP_MEM_TO_REG write to land
          * and then skip waiting below with SKIP_WAIT_FOR_ME.
          *
          * On A8XX, the RMWs may still read a stale SP_CS_NDRANGE_1 without a WFI.
          */
         if (CHIP >= A8XX)
            tu_cs_emit_wfi(cs);
         tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

         /* scratch0 = ((scratch0 & CS_NDRANGE_1) + -1
          *          = ((~0 & CS_NDRANGE_1) + -1
          *          =  CS_NDRANGE_1 - 1
          */
         cs->rmw(tu_scratch(tu_dispatch.scratch0), {
            .skip_wfm = true,
            .src1_add = true,
            .src0 = SP_CS_NDRANGE_1(CHIP),
            .src1 = -1,
         });

         /* scratch0 = ((scratch0 & (local_size - 1)) rot 2
          *          = ((scratch0 & (local_size - 1)) << 2
          */
         cs->rmw(tu_scratch(tu_dispatch.scratch0), {
            .skip_wfm = true,
            .rotate = A7XX_SP_CS_NDRANGE_7_LOCALSIZEX__SHIFT,
            .src0 = local_size[0] - 1,
            .src1 = 0,
         });

         /* write scratch0 to SP_CS_NDRANGE_7 */
         cs->scratch_to_reg(SP_CS_NDRANGE_7(CHIP), tu_scratch(tu_dispatch.scratch0), 1);

         cs->scratch_write(tu_scratch(tu_dispatch.scratch0), ~0);


         /* scratch0 = (scratch0 & CS_NDRANGE_1) + local_size - 1
          *          = (~0u & CS_NDRANGE_1) + local_size - 1
          *          = CS_NDRANGE_1 + local_size - 1
          */
         cs->rmw(tu_scratch(tu_dispatch.scratch0), {
            .skip_wfm = true,
            .src1_add = true,
            .src0 = SP_CS_NDRANGE_1(CHIP),
            .src1 = local_size[0] - 1,
         });

         unsigned local_size_log2 = util_logbase2(local_size[0]);

         /* scratch0 = (scratch0 & (~(local_size - 1)) rot (32 - log2(local_size))
          *          = scratch0 >> log2(local_size)
          *          = scratch0 / local_size
          *          = (CS_NDRANGE_1 + local_size - 1) / local_size
          */
         cs->rmw(tu_scratch(tu_dispatch.scratch0), {
            .skip_wfm = true,
            .rotate = (32 - local_size_log2) & 0x1f,
            .src0 = ~(local_size[0] - 1),
            .src1 = 0,
         });

         /* write scratch0 to SP_CS_KERNEL_GROUP_X */
         cs->scratch_to_reg(SP_CS_KERNEL_GROUP_X(CHIP), tu_scratch(tu_dispatch.scratch0), 1);
      } else {
         tu_cs_emit_regs(cs,
                         SP_CS_NDRANGE_0(CHIP, .kerneldim = 3,
                                                 .localsizex = local_size[0] - 1,
                                                 .localsizey = local_size[1] - 1,
                                                 .localsizez = local_size[2] - 1),
                         SP_CS_NDRANGE_1(CHIP, .globalsize_x = num_groups[0]),
                         SP_CS_NDRANGE_2(CHIP, .globaloff_x = 0),
                         SP_CS_NDRANGE_3(CHIP, .globalsize_y = num_groups[1]),
                         SP_CS_NDRANGE_4(CHIP, .globaloff_y = 0),
                         SP_CS_NDRANGE_5(CHIP, .globalsize_z = num_groups[2]),
                         SP_CS_NDRANGE_6(CHIP, .globaloff_z = 0));
         uint32_t last_local_size[3];
         for (unsigned i = 0; i < 3; i++)
            last_local_size[i] = ((num_groups[i] - 1) % local_size[i]) + 1;
         tu_cs_emit_regs(cs,
                         SP_CS_NDRANGE_7(CHIP, .localsizex = last_local_size[0] - 1,
                                                      .localsizey = last_local_size[1] - 1,
                                                      .localsizez = last_local_size[2] - 1));
      }
   } else {
      tu_cs_emit_regs(cs,
                      SP_CS_NDRANGE_0(CHIP, .kerneldim = 3,
                                              .localsizex = local_size[0] - 1,
                                              .localsizey = local_size[1] - 1,
                                              .localsizez = local_size[2] - 1),
                      SP_CS_NDRANGE_1(CHIP, .globalsize_x = local_size[0] * num_groups[0]),
                      SP_CS_NDRANGE_2(CHIP, .globaloff_x = 0),
                      SP_CS_NDRANGE_3(CHIP, .globalsize_y = local_size[1] * num_groups[1]),
                      SP_CS_NDRANGE_4(CHIP, .globaloff_y = 0),
                      SP_CS_NDRANGE_5(CHIP, .globalsize_z = local_size[2] * num_groups[2]),
                      SP_CS_NDRANGE_6(CHIP, .globaloff_z = 0));
      if (CHIP >= A7XX) {
         tu_cs_emit_regs(cs,
                         SP_CS_NDRANGE_7(CHIP, .localsizex = local_size[0] - 1,
                                                      .localsizey = local_size[1] - 1,
                                                      .localsizez = local_size[2] - 1));
      }
   }

   if (FD_QUIRK(cmd->device->physical_device->info, QCTDD10497382_rt_workaround) &&
       shader->variant->info.uses_ray_intersection) {
      tu_set_render_mode<CHIP>(cs, { .shader_uses_rt = true });
   }

   if (__builtin_expect(pons_rt_on(), 0) && shader)   /* PONS v121 G1 */
      pons_rt_dispatch<CHIP>(cmd, info->blocks, info->indirect != 0, use_lpac);
   uint64_t pons_cs_iova0 = 0, pons_cs_iova1 = 0;
   bool pons_cs_timed = false;
   if (__builtin_expect(pons_cs_timing_enabled(), 0) && shader) {
      if (pons_cs_timing_alloc(cmd->device, shader->variant, info, &pons_cs_iova0, &pons_cs_iova1) != UINT32_MAX) {
         tu_cs_emit_wfi(cs);
         cs->reg_to_mem(pons_cs_iova0, CP_ALWAYS_ON_COUNTER(CHIP));
         pons_cs_timed = true;
      }
   }
   uint64_t wf_cs_i0 = 0, wf_cs_i1 = 0;
   bool wf_cs_timed = false;
   if (__builtin_expect(pons_wf_enabled(), 0) && shader) {
      if (pons_wf_alloc(cmd->device, PONS_WF_DISPATCH, 0, 0, &wf_cs_i0, &wf_cs_i1)) {
         tu_cs_emit_wfi(cs);
         cs->reg_to_mem(wf_cs_i0, CP_ALWAYS_ON_COUNTER(CHIP));
         wf_cs_timed = true;
      }
   }

   if (info->indirect) {
      trace_start_compute_indirect(&cmd->trace, cs, cmd, info->unaligned,
                                   const_cast<char *>(shader->variant->blake3_str));

      if (info->unaligned) {
         tu_cs_emit_pkt7(cs, CP_RUN_OPENCL, 1);
         tu_cs_emit(cs, 0x00000000);
      } else {
         tu_cs_emit_pkt7(cs, CP_EXEC_CS_INDIRECT, 4);
         tu_cs_emit(cs, 0x00000000);
         tu_cs_emit_qw(cs, info->indirect);
         tu_cs_emit(cs,
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEX(local_size[0] - 1) |
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEY(local_size[1] - 1) |
                    A5XX_CP_EXEC_CS_INDIRECT_3_LOCALSIZEZ(local_size[2] - 1));

      }

      trace_end_compute_indirect(&cmd->trace, cs,
                                 (struct u_trace_address) {
                                    .bo = NULL,
                                    .offset = info->indirect,
                                 });
   } else {
      trace_start_compute(&cmd->trace, cs, cmd, info->indirect != 0,
                          info->unaligned, local_size[0], local_size[1],
                          local_size[2], info->blocks[0], info->blocks[1],
                          info->blocks[2], const_cast<char *>(shader->variant->blake3_str));

      if (info->unaligned) {
         tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
         tu_cs_emit(cs, 0x00000000);
         tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(DIV_ROUND_UP(info->blocks[0],
                                                            local_size[0])));
         tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(DIV_ROUND_UP(info->blocks[1],
                                                            local_size[1])));
         tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(DIV_ROUND_UP(info->blocks[2],
                                                            local_size[2])));
      } else {
         tu_cs_emit_pkt7(cs, CP_EXEC_CS, 4);
         tu_cs_emit(cs, 0x00000000);
         tu_cs_emit(cs, CP_EXEC_CS_1_NGROUPS_X(info->blocks[0]));
         tu_cs_emit(cs, CP_EXEC_CS_2_NGROUPS_Y(info->blocks[1]));
         tu_cs_emit(cs, CP_EXEC_CS_3_NGROUPS_Z(info->blocks[2]));
      }

      trace_end_compute(&cmd->trace, cs);
   }
   if (__builtin_expect(pons_cs_timed, 0)) {
      tu_cs_emit_wfi(cs);
      cs->reg_to_mem(pons_cs_iova1, CP_ALWAYS_ON_COUNTER(CHIP));
   }
   if (__builtin_expect(wf_cs_timed, 0)) {
      tu_cs_emit_wfi(cs);
      cs->reg_to_mem(wf_cs_i1, CP_ALWAYS_ON_COUNTER(CHIP));
   }

   /* For the workaround above, because it's using the "wrong" context for
    * SP_PS_INSTR_SIZE we should emit another dummy event write to avoid a
    * potential race between writing the register and the CP_EXEC_CS we just
    * did. We don't need to reset the register because it will be re-emitted
    * anyway when the next renderpass starts.
    */
   if (emit_instrlen_workaround) {
      tu_emit_event_write<CHIP>(cmd, cs, FD_LABEL);
   }

   cmd->state.total_dispatches++;
}

/* ==== PONS v122 C1: CAS dispatch under a host-patchable predicate ======== */
template <chip CHIP>
static const char *
pons_c1_check_dispatch(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info,
                       struct tu_shader *sh, uint64_t *u0, uint64_t *t0,
                       uint64_t *set_iova, uint32_t *W, uint32_t *H)
{
   if (CHIP < A7XX || !cmd->device->physical_device->info->props.has_pred_bit)
      return "no CP predicate bits on this GPU";
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return "secondary command buffer";
   if (cmd->state.pass)
      return "inside a render pass";
   if (cmd->lpac_active && !cmd->lpac_sealed)
      return "v119 LPAC prefix still open";
   if (info->indirect || info->unaligned)
      return "indirect/unaligned dispatch";
   const uint16_t *ls = sh->variant->local_size;
   if (ls[0] != 64 || ls[1] != 1 || ls[2] != 1)
      return "local size != 64x1x1";
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   struct tu_descriptor_set *set = ds->sets[0];
   if (!set || !set->layout || !set->mapped_ptr || set->layout->binding_count < 3)
      return "CAS set 0 not bound/mapped";
   const struct tu_descriptor_set_binding_layout *B = set->layout->binding;
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   if (B[0].type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
       B[1].type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
       B[2].type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
       B[0].offset != 0 * desc_bytes || B[1].offset != 1 * desc_bytes ||
       B[2].offset != 2 * desc_bytes)
      return "CAS set 0 layout";
   uint32_t *d0 = set->mapped_ptr + B[0].offset / 4;
   uint32_t *d1 = set->mapped_ptr + B[1].offset / 4;
   if (tu_desc_get_format<CHIP>(d0) != FMT6_11_11_10_FLOAT)
      return "t0 is not B10G11R11";
   if (tu_desc_get_format<CHIP>(d1) != FMT6_16_16_16_16_FLOAT)
      return "u0 is not RGBA16F";
   uint32_t w0 = 0, h0 = 0, w1 = 0, h1 = 0;
   tu_desc_get_dim<CHIP>(d0, &w0, &h0);
   tu_desc_get_dim<CHIP>(d1, &w1, &h1);
   if (!w0 || w0 != w1 || h0 != h1)
      return "t0/u0 extent mismatch";
   if (info->blocks[0] * 16 != w0 || info->blocks[1] * 16 != h0 ||
       info->blocks[2] != 1)
      return "grid != extent/16";
   *u0 = tu_desc_get_addr<CHIP>(d1);
   *t0 = tu_desc_get_addr<CHIP>(d0);
   *set_iova = ds->set_iova[0];
   *W = w0;
   *H = h0;
   return NULL;
}

template <chip CHIP>
static bool
pons_c1_dispatch(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info)
{
   struct tu_shader *sh = cmd->state.shaders[MESA_SHADER_COMPUTE];
   if (!sh || sh->pons_c1_kind != 1)
      return false;
   if (pons_c1_mode() == 9)
      pons_c1_g2_poll(cmd->device);
   if (cmd->pons_c1.armed && !cmd->pons_c1.decided) {
      cmd->pons_c1.decided = true;
      pons_c1_decision(cmd, false, "another CAS dispatch before the tonemap");
   }
   cmd->pons_c1.armed = false;

   uint64_t u0 = 0, t0 = 0, set_iova = 0;
   uint32_t W = 0, H = 0;
   const char *why = pons_c1_check_dispatch<CHIP>(cmd, info, sh, &u0, &t0,
                                                  &set_iova, &W, &H);
   uint64_t seq;
   {
      std::lock_guard<std::mutex> g(s_c1a.mtx);
      seq = ++s_c1a.next_seq;
      if (why)
         s_c1a.valid = false;
   }
   if (why) {
      if (pons_c1_log_on())
         fprintf(stderr, "[TU_FUSE_CAS] cas#%llu NOT ARMED: %s\n",
                 (unsigned long long) seq, why);
      return false;
   }

   if (__builtin_expect(!cmd->lpac_sealed, 0))
      tu_lpac_seal_why(cmd, "pons_c1");
   struct tu_cs *cs = &cmd->cs;
   /* barrier flushes before the CAS must happen whether or not it runs */
   tu_emit_cache_flush<CHIP>(cmd);
   tu7_set_pred_mask(cs, 1u << PONS_C1_PRED_CS, 1u << PONS_C1_PRED_CS);
   uint32_t *run_val = cs->cur - 1;
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                          CP_COND_REG_EXEC_0_PRED_BIT(PONS_C1_PRED_CS));
   tu_dispatch<CHIP>(cmd, info);
   tu_cond_exec_end(cs);
   /* the region may be skipped on the GPU: the next dispatch must re-emit
    * whatever tu_dispatch() emits only when dirty (descriptors, and the
    * program state when it was bound lazily, e.g. after an LPAC seal) */
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   cmd->state.cs_pipeline_dirty = true;

   cmd->pons_c1.armed = true;
   cmd->pons_c1.nbtw = 0;
   cmd->pons_c1.decided = false;
   cmd->pons_c1.rp_seen = false;
   cmd->pons_c1.rp_ok = false;
   cmd->pons_c1.why = NULL;
   cmd->pons_c1.seq = seq;
   cmd->pons_c1.run_val = run_val;
   cmd->pons_c1.cs_mark = cs->cur;
   cmd->pons_c1.cs_mark_entries = cs->entry_count;
   cmd->pons_c1.W = W;
   cmd->pons_c1.H = H;
   {
      std::lock_guard<std::mutex> g(s_c1a.mtx);
      s_c1a.valid = true;
      s_c1a.claimed = false;
      s_c1a.seq = seq;
      s_c1a.u0_va = u0;
      s_c1a.t0_va = t0;
      s_c1a.set_iova = set_iova;
      s_c1a.W = W;
      s_c1a.H = H;
   }
   return true;
}
/* ==== end PONS v122 C1 (dispatch) ========================================= */

/* ==== PONS v131 CS: primary CS->CS dispatch & G2 byte-exact verification == */
static bool
pons_csf_hwfmt_to_vk(enum a6xx_format hw, VkFormat *vk_out, uint32_t *bpp_out)
{
   switch (hw) {
   case FMT6_16_16_16_16_FLOAT: *vk_out = VK_FORMAT_R16G16B16A16_SFLOAT; *bpp_out = 8; return true;
   case FMT6_8_8_8_8_UNORM:     *vk_out = VK_FORMAT_R8G8B8A8_UNORM;      *bpp_out = 4; return true;
   case FMT6_11_11_10_FLOAT:    *vk_out = VK_FORMAT_B10G11R11_UFLOAT_PACK32; *bpp_out = 4; return true;
   case FMT6_16_16_FLOAT:       *vk_out = VK_FORMAT_R16G16_SFLOAT;       *bpp_out = 4; return true;
   case FMT6_32_FLOAT:          *vk_out = VK_FORMAT_R32_SFLOAT;          *bpp_out = 4; return true;
   case FMT6_16_FLOAT:          *vk_out = VK_FORMAT_R16_SFLOAT;          *bpp_out = 2; return true;
   case FMT6_8_8_UNORM:         *vk_out = VK_FORMAT_R8G8_UNORM;          *bpp_out = 2; return true;
   case FMT6_8_UNORM:           *vk_out = VK_FORMAT_R8_UNORM;            *bpp_out = 1; return true;
   default: return false;
   }
}

static bool
pons_csf_scratch_storage_image(struct tu_device *dev, uint32_t W, uint32_t H, VkFormat fmt,
                               VkImage *img, VkDeviceMemory *mem, VkImageView *view,
                               uint8_t **map, VkDeviceSize *off, VkDeviceSize *pitch)
{
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkImageCreateInfo ci = {};
   ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
   ci.imageType = VK_IMAGE_TYPE_2D;
   ci.format = fmt;
   ci.extent = { W, H, 1 };
   ci.mipLevels = 1;
   ci.arrayLayers = 1;
   ci.samples = VK_SAMPLE_COUNT_1_BIT;
   ci.tiling = VK_IMAGE_TILING_LINEAR;
   ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   if (d->CreateImage(dh, &ci, NULL, img) != VK_SUCCESS)
      return false;
   VkMemoryRequirements mr;
   d->GetImageMemoryRequirements(dh, *img, &mr);
   int type = -1;
   for (uint32_t i = 0; i < dev->physical_device->memory.type_count; i++) {
      if (!(mr.memoryTypeBits & (1u << i)))
         continue;
      VkMemoryPropertyFlags f = dev->physical_device->memory.types[i];
      if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         continue;
      if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
         type = (int) i;
         break;
      }
      if (type < 0)
         type = (int) i;
   }
   if (type < 0)
      return false;
   VkMemoryAllocateInfo ai = {};
   ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
   ai.allocationSize = mr.size;
   ai.memoryTypeIndex = (uint32_t) type;
   if (d->AllocateMemory(dh, &ai, NULL, mem) != VK_SUCCESS)
      return false;
   if (d->BindImageMemory(dh, *img, *mem, 0) != VK_SUCCESS)
      return false;
   void *p = NULL;
   if (d->MapMemory(dh, *mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p)
      return false;
   *map = (uint8_t *) p;
   VkImageSubresource sub = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
   VkSubresourceLayout lay;
   d->GetImageSubresourceLayout(dh, *img, &sub, &lay);
   *off = lay.offset;
   *pitch = lay.rowPitch;
   VkImageViewCreateInfo vi = {};
   vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
   vi.image = *img;
   vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
   vi.format = fmt;
   vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   return d->CreateImageView(dh, &vi, NULL, view) == VK_SUCCESS;
}

static struct {
   std::mutex mtx;
   struct {
      bool ready, init_failed;
      struct tu_device *dev;
      unsigned nuav;
      uint32_t W[PONS_CSF_MAX_UAVS], H[PONS_CSF_MAX_UAVS], bpp[PONS_CSF_MAX_UAVS];
      VkFormat fmt[PONS_CSF_MAX_UAVS];
      /* [0] = orig, [1] = fused */
      VkImage img[2][PONS_CSF_MAX_UAVS];
      VkDeviceMemory mem[2][PONS_CSF_MAX_UAVS];
      VkImageView view[2][PONS_CSF_MAX_UAVS];
      uint8_t *map[2][PONS_CSF_MAX_UAVS];
      VkDeviceSize off[2][PONS_CSF_MAX_UAVS], pitch[2][PONS_CSF_MAX_UAVS];
      struct tu_bo *desc_bo;
      uint32_t desc_stride;
      struct tu_bo *done_bo;
      uint32_t pending, next_id, every, since, first;
      uint64_t samples, bad_samples, empty_samples;
   } p[PONS_CSF_NUM_PAIRS];
} s_csf_g2;

static void
pons_csf_g2_poll(struct tu_device *dev, int pair)
{
   std::lock_guard<std::mutex> g(s_csf_g2.mtx);
   auto &G = s_csf_g2.p[pair];
   if (!G.pending || !G.ready || G.dev != dev)
      return;
   uint32_t done = *(volatile uint32_t *) G.done_bo->map;
   if (done != G.pending)
      return;
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkMappedMemoryRange r[2 * PONS_CSF_MAX_UAVS] = {};
   uint32_t nr = 0;
   for (unsigned side = 0; side < 2; side++) {
      for (unsigned u = 0; u < G.nuav; u++) {
         r[nr].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
         r[nr].memory = G.mem[side][u];
         r[nr].size = VK_WHOLE_SIZE;
         nr++;
      }
   }
   d->InvalidateMappedMemoryRanges(dh, nr, r);

   uint64_t total_bad = 0, total_nz = 0;
   char summary[512] = "";
   size_t sl = 0;
   for (unsigned u = 0; u < G.nuav; u++) {
      const uint32_t W = G.W[u], H = G.H[u], bpp = G.bpp[u];
      uint64_t bad = 0, nz = 0;
      int fx = -1, fy = -1;
      uint64_t fo = 0, ff = 0;
      for (uint32_t y = 0; y < H; y++) {
         const uint8_t *a = G.map[0][u] + G.off[0][u] + y * G.pitch[0][u];
         const uint8_t *b = G.map[1][u] + G.off[1][u] + y * G.pitch[1][u];
         if ((y & 7) == 0) {
            for (uint32_t x = 0; x < W; x += 8) {
               uint64_t v = 0;
               memcpy(&v, a + (size_t) x * bpp, bpp);
               if (v != 0)
                  nz++;
            }
         }
         if (!memcmp(a, b, (size_t) W * bpp))
            continue;
         for (uint32_t x = 0; x < W; x++) {
            if (!memcmp(a + (size_t) x * bpp, b + (size_t) x * bpp, bpp))
               continue;
            if (!bad) {
               fx = (int) x; fy = (int) y;
               memcpy(&fo, a + (size_t) x * bpp, bpp);
               memcpy(&ff, b + (size_t) x * bpp, bpp);
            }
            bad++;
         }
      }
      total_bad += bad;
      total_nz += nz;
      sl += (size_t) snprintf(summary + sl, sizeof(summary) - sl,
                              "%su%u(%ux%u %uB): %llu/%llu diff (nz=%llu)",
                              u ? ", " : "", u, W, H, bpp,
                              (unsigned long long) bad, (unsigned long long) W * H,
                              (unsigned long long) nz);
      if (bad)
         sl += (size_t) snprintf(summary + sl, sizeof(summary) - sl,
                                 " [first (%d,%d) orig=0x%llx fused=0x%llx]",
                                 fx, fy, (unsigned long long) fo, (unsigned long long) ff);
   }
   const uint32_t sid = G.pending;
   G.pending = 0;
   if (total_nz == 0) {
      G.empty_samples++;
      fprintf(stderr, "[%s G2] sample #%u EMPTY (%s; empty=%llu)\n",
              pons_csf_pair_name(pair), sid, summary, (unsigned long long) G.empty_samples);
      return;
   }
   G.samples++;
   if (total_bad)
      G.bad_samples++;
   fprintf(stderr, "[%s G2] sample #%u %s: %s (pass=%llu/%llu)\n",
           pons_csf_pair_name(pair), sid, total_bad ? "FAIL" : "PASS", summary,
           (unsigned long long) (G.samples - G.bad_samples),
           (unsigned long long) G.samples);
}

static bool
pons_csf_g2_want(int pair, uint32_t *sample_out)
{
   std::lock_guard<std::mutex> g(s_csf_g2.mtx);
   auto &G = s_csf_g2.p[pair];
   if (!G.every) {
      const char *ev = pair == PONS_CSF_SSR ? getenv("TU_FUSE_SSR_G2_EVERY")
                                            : getenv("TU_FUSE_SSAO_G2_EVERY");
      const char *fv = pair == PONS_CSF_SSR ? getenv("TU_FUSE_SSR_G2_FIRST")
                                            : getenv("TU_FUSE_SSAO_G2_FIRST");
      int e = ev && ev[0] ? atoi(ev) : 30;
      int f = fv && fv[0] ? atoi(fv) : 3;
      G.every = e > 0 ? (uint32_t) e : 30;
      G.first = f >= 0 ? (uint32_t) f : 3;
   }
   if (G.init_failed || G.pending)
      return false;
   if (G.samples < G.first || ++G.since >= G.every) {
      G.since = 0;
      G.pending = ++G.next_id;
      *sample_out = G.pending;
      return true;
   }
   return false;
}

static bool
pons_csf_g2_init_locked(struct tu_device *dev, int pair, unsigned nuav,
                        const uint32_t *W, const uint32_t *H,
                        const VkFormat *fmt, const uint32_t *bpp, uint32_t set_sz)
{
   auto &G = s_csf_g2.p[pair];
   if (G.ready) {
      if (G.nuav != nuav || set_sz > G.desc_stride)
         return false;
      for (unsigned u = 0; u < nuav; u++)
         if (G.W[u] != W[u] || G.H[u] != H[u] || G.fmt[u] != fmt[u])
            return false;
      return true;
   }
   if (G.init_failed)
      return false;
   G.init_failed = true;
   for (unsigned side = 0; side < 2; side++) {
      for (unsigned u = 0; u < nuav; u++) {
         if (!pons_csf_scratch_storage_image(dev, W[u], H[u], fmt[u],
                                             &G.img[side][u], &G.mem[side][u], &G.view[side][u],
                                             &G.map[side][u], &G.off[side][u], &G.pitch[side][u]))
            return false;
      }
   }
   uint32_t stride = align(MAX2(set_sz, 4096u), 256u);
   if (tu_bo_init_new(dev, NULL, &G.desc_bo, (uint64_t) stride * 2u,
                      TU_BO_ALLOC_NO_FLAGS, "pons_csf_g2_desc") != VK_SUCCESS ||
       tu_bo_map(dev, G.desc_bo, NULL) != VK_SUCCESS)
      return false;
   if (tu_bo_init_new(dev, NULL, &G.done_bo, 4096, TU_BO_ALLOC_NO_FLAGS,
                      "pons_csf_g2_done") != VK_SUCCESS ||
       tu_bo_map(dev, G.done_bo, NULL) != VK_SUCCESS)
      return false;
   *(volatile uint32_t *) G.done_bo->map = 0;
   G.dev = dev;
   G.nuav = nuav;
   G.desc_stride = stride;
   for (unsigned u = 0; u < nuav; u++) {
      G.W[u] = W[u]; G.H[u] = H[u]; G.fmt[u] = fmt[u]; G.bpp[u] = bpp[u];
   }
   G.ready = true;
   G.init_failed = false;
   fprintf(stderr, "[%s G2] scratch ready: nuav=%u u0=%ux%u(%uB)%s\n",
           pons_csf_pair_name(pair), nuav, W[0], H[0], bpp[0],
           nuav > 1 ? " + u1" : "");
   return true;
}

template <chip CHIP>
static uint32_t *
pons_csf_desc_at(const struct tu_descriptor_set *set, unsigned desc_idx,
                 VkDescriptorType *type_out)
{
   if (!set || !set->layout || !set->mapped_ptr)
      return NULL;
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   const uint32_t want_off = desc_idx * desc_bytes;
   if (want_off + desc_bytes > set->layout->size)
      return NULL;
   const struct tu_descriptor_set_layout *L = set->layout;
   for (uint32_t b = 0; b < L->binding_count; b++) {
      const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
      if (!B->size || !B->array_size)
         continue;
      if (want_off >= B->offset && want_off < B->offset + (uint32_t) B->size * B->array_size) {
         if ((want_off - B->offset) % B->size != 0)
            return NULL;
         if (type_out)
            *type_out = B->type;
         return set->mapped_ptr + want_off / 4;
      }
   }
   return NULL;
}

template <chip CHIP>
static bool
pons_csf_sampler_is_nearest(const uint32_t *sd)
{
   if (CHIP >= A8XX) {
      return (sd[0] & (A8XX_TEX_SAMP_0_XY_MAG__MASK | A8XX_TEX_SAMP_0_XY_MIN__MASK)) == 0;
   } else {
      return (sd[0] & (A6XX_TEX_SAMP_0_XY_MAG__MASK | A6XX_TEX_SAMP_0_XY_MIN__MASK)) == 0;
   }
}

/* Allocate spare bindless slots for producer's sets (prod_mask) above
 * cons_used and below reserved_set_idx (preferring slots >= 4 when free). */
static bool
pons_csf_alloc_slots(struct tu_device *dev, uint32_t prod_mask,
                     uint32_t cons_used, uint32_t *slots_out)
{
   unsigned usable = MAX_SETS;
   int res = dev->physical_device->reserved_set_idx;
   if (res >= 0 && (unsigned) res < usable)
      usable = (unsigned) res;
   uint32_t slots = 0xffffffffu;
   uint32_t taken = cons_used;
   for (unsigned s = 0; s < MAX_SETS; s++) {
      if (!(prod_mask & (1u << s)))
         continue;
      unsigned pick = PONS_C2_NO_SLOT;
      for (unsigned cand = 4; cand < usable; cand++) {
         if (!(taken & (1u << cand))) {
            pick = cand;
            break;
         }
      }
      if (pick == PONS_C2_NO_SLOT) {
         for (unsigned cand = 0; cand < usable; cand++) {
            if (!(taken & (1u << cand))) {
               pick = cand;
               break;
            }
         }
      }
      if (pick == PONS_C2_NO_SLOT)
         return false;
      taken |= 1u << pick;
      slots = (slots & ~(0xfu << (4 * s))) | (pick << (4 * s));
   }
   *slots_out = slots;
   return true;
}

template <chip CHIP>
static void
pons_csf_emit_fused_dispatch(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info,
                             struct tu_shader *fused_sh, uint32_t prod_mask, uint32_t slots,
                             const uint64_t *prod_set_iova)
{
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   struct tu_shader *osh = cmd->state.shaders[MESA_SHADER_COMPUTE];
   const uint32_t omax = ds->max_sets_bound;
   uint64_t oiova[MAX_SETS];
   struct tu_descriptor_set *osets[MAX_SETS];
   uint32_t top = omax;
   const uint32_t oraw = cmd->pons_csf.fuse_raw;

   cmd->state.shaders[MESA_SHADER_COMPUTE] = fused_sh;
   cmd->state.cs_pipeline_dirty = true;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   for (unsigned s = 0; s < MAX_SETS; s++) {
      oiova[s] = ds->set_iova[s];
      osets[s] = ds->sets[s];
   }
   for (unsigned s = 0; s < MAX_SETS; s++) {
      if (!(prod_mask & (1u << s)))
         continue;
      unsigned sl = pons_c2_slot(slots, s);
      ds->set_iova[sl] = prod_set_iova[s];
      ds->sets[sl] = NULL;
      cmd->pons_csf.fuse_raw |= 1u << sl;
      top = MAX2(top, sl + 1);
   }
   ds->max_sets_bound = top;

   tu_dispatch<CHIP>(cmd, info);

   cmd->state.shaders[MESA_SHADER_COMPUTE] = osh;
   cmd->state.cs_pipeline_dirty = true;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   for (unsigned s = 0; s < MAX_SETS; s++) {
      ds->set_iova[s] = oiova[s];
      ds->sets[s] = osets[s];
   }
   ds->max_sets_bound = omax;
   cmd->pons_csf.fuse_raw = oraw;
}

template <chip CHIP>
static bool
pons_csf_dispatch_producer(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info,
                           const struct pons_csf_shader_info *si)
{
   const int pair = si->pair;
   auto &st = cmd->pons_csf.p[pair];
   if (pons_csf_mode(pair) == 9)
      pons_csf_g2_poll(cmd->device, pair);

   if (st.armed && !st.decided) {
      st.decided = true;
      st.armed = false;
      pons_csf_decision(cmd, pair, false, "another producer dispatch before consumer");
      pons_csf_refresh_flags(cmd);
   }

   const char *why = NULL;
   if (CHIP < A7XX || !cmd->device->physical_device->info->props.has_pred_bit)
      why = "no CP predicate bits";
   else if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      why = "secondary cmdbuf";
   else if (cmd->state.pass)
      why = "inside render pass";
   else if (cmd->lpac_active && !cmd->lpac_sealed)
      why = "LPAC prefix open";
   else if (info->indirect || info->unaligned)
      why = "indirect/unaligned dispatch";
   else if (si->nuav != 1)
      why = "producer nuav != 1";

   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   uint32_t *duav = NULL;
   VkDescriptorType uav_type = VK_DESCRIPTOR_TYPE_MAX_ENUM;
   uint32_t W = 0, H = 0;
   enum a6xx_format hw_fmt = FMT6_NONE;
   uint64_t uav_va = 0;
   if (!why) {
      for (unsigned s = 0; s < MAX_SETS; s++) {
         if (!(si->set_mask & (1u << s)))
            continue;
         if (!ds->sets[s] || !ds->sets[s]->layout || !ds->sets[s]->mapped_ptr) {
            why = "producer descriptor set not bound/mapped";
            break;
         }
      }
   }
   if (!why) {
      duav = pons_csf_desc_at<CHIP>(ds->sets[si->uav_set[0]], si->uav_desc[0], &uav_type);
      if (!duav || uav_type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
         why = "producer UAV descriptor not STORAGE_IMAGE";
      } else {
         hw_fmt = tu_desc_get_format<CHIP>(duav);
         tu_desc_get_dim<CHIP>(duav, &W, &H);
         uav_va = tu_desc_get_addr<CHIP>(duav);
         enum a6xx_format want_fmt = (pair == PONS_CSF_SSR) ? FMT6_16_16_16_16_FLOAT
                                                            : FMT6_8_8_8_8_UNORM;
         if (hw_fmt != want_fmt)
            why = "producer UAV format mismatch";
         else if (!W || !H || info->blocks[0] * si->local_size[0] != W ||
                  info->blocks[1] * si->local_size[1] != H || info->blocks[2] != 1)
            why = "producer grid != UAV extent / local_size";
         else if (!uav_va)
            why = "producer UAV addr 0";
      }
   }

   uint64_t seq;
   {
      std::lock_guard<std::mutex> g(s_csfa.mtx);
      seq = ++s_csfa.next_seq[pair];
   }
   if (why) {
      if (pons_csf_log_on(pair))
         fprintf(stderr, "[%s] #%llu NOT ARMED: %s\n",
                 pons_csf_pair_name(pair), (unsigned long long) seq, why);
      return false;
   }

   /* Collect producer input image/buffer VAs (excluding its own UAV) */
   uint32_t nin = 0;
   uint64_t in_va[24];
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   for (unsigned s = 0; s < MAX_SETS; s++) {
      if (!(si->set_mask & (1u << s)))
         continue;
      const struct tu_descriptor_set *set = ds->sets[s];
      const struct tu_descriptor_set_layout *L = set->layout;
      for (uint32_t b = 0; b < L->binding_count && nin < ARRAY_SIZE(in_va); b++) {
         const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
         if (B->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
             B->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER &&
             B->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
            continue;
         for (uint32_t e = 0; e < B->array_size && nin < ARRAY_SIZE(in_va); e++) {
            uint32_t off = B->offset + e * (uint32_t) B->size;
            if (off + desc_bytes > L->size)
               break;
            uint32_t *d = set->mapped_ptr + off / 4;
            uint64_t va = tu_desc_get_addr<CHIP>(d);
            if (va && va != uav_va)
               in_va[nin++] = va;
         }
      }
   }

   /* If an earlier skip of the same pair wrote this exact UAV and this producer
    * does not read it, the old UAV is being cleanly overwritten -> retire skip. */
   if (st.skip_on && st.skip_va == uav_va) {
      bool reads_old = false;
      for (uint32_t i = 0; i < nin; i++)
         if (in_va[i] == uav_va)
            reads_old = true;
      if (!reads_old) {
         pons_csf_unwatch(pair, st.skip_seq);
         st.skip_on = false;
         pons_csf_refresh_flags(cmd);
      }
   }

   if (__builtin_expect(!cmd->lpac_sealed, 0))
      tu_lpac_seal_why(cmd, "pons_csf");
   const uint32_t pred_bit = PONS_CSF_PRED_BASE + (uint32_t) pair;
   struct tu_cs *cs = &cmd->cs;
   tu_emit_cache_flush<CHIP>(cmd);
   tu7_set_pred_mask(cs, 1u << pred_bit, 1u << pred_bit);
   uint32_t *run_val = cs->cur - 1;
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                          CP_COND_REG_EXEC_0_PRED_BIT(pred_bit));
   tu_dispatch<CHIP>(cmd, info);
   tu_cond_exec_end(cs);
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   cmd->state.cs_pipeline_dirty = true;

   st.armed = true;
   st.decided = false;
   st.seq = seq;
   st.prod_id = si->id;
   st.run_val = run_val;
   st.pred_bit = pred_bit;
   for (unsigned i = 0; i < 3; i++) {
      st.blocks[i] = info->blocks[i];
      st.offsets[i] = info->offsets[i];
   }
   st.W = W; st.H = H; st.hw_fmt = (uint32_t) hw_fmt;
   st.uav_set = si->uav_set[0];
   st.uav_desc = si->uav_desc[0];
   st.uav_va = uav_va;
   uint32_t bpp = (pair == PONS_CSF_SSR) ? 8u : 4u;
   st.uav_lo = uav_va;
   st.uav_hi = uav_va + (uint64_t) W * H * bpp;
   st.prod_mask = si->set_mask;
   for (unsigned s = 0; s < MAX_SETS; s++)
      st.prod_set_iova[s] = (si->set_mask & (1u << s)) ? ds->set_iova[s] : 0;
   st.nin = nin;
   memcpy(st.in_va, in_va, nin * sizeof(uint64_t));
   st.nbtw = 0;
   st.why = NULL;
   pons_csf_refresh_flags(cmd);
   return true;
}

template <chip CHIP>
static bool
pons_csf_dispatch_consumer(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info,
                           struct tu_shader *cons_sh, const struct pons_csf_shader_info *si)
{
   const int pair = si->pair;
   auto &st = cmd->pons_csf.p[pair];
   if (pons_csf_mode(pair) == 9)
      pons_csf_g2_poll(cmd->device, pair);
   if (!st.armed || st.decided)
      return false;

   st.decided = true;
   st.armed = false;
   pons_csf_refresh_flags(cmd);

   const char *why = NULL;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      why = "consumer in secondary cmdbuf";
   else if (cmd->state.pass)
      why = "consumer inside render pass";
   else if (info->indirect || info->unaligned)
      why = "consumer indirect/unaligned";
   else if (info->blocks[0] != st.blocks[0] || info->blocks[1] != st.blocks[1] ||
            info->blocks[2] != st.blocks[2] ||
            info->offsets[0] != st.offsets[0] || info->offsets[1] != st.offsets[1] ||
            info->offsets[2] != st.offsets[2])
      why = "consumer grid/offset mismatch";

   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   unsigned tex_set = 0, tex_desc = 0;
   unsigned tex_hits = 0;
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   if (!why) {
      for (unsigned s = 0; s < MAX_SETS; s++) {
         if (!(si->set_mask & (1u << s)))
            continue;
         if (!ds->sets[s] || !ds->sets[s]->layout || !ds->sets[s]->mapped_ptr) {
            why = "consumer set not bound/mapped";
            break;
         }
         const struct tu_descriptor_set *set = ds->sets[s];
         const struct tu_descriptor_set_layout *L = set->layout;
         for (uint32_t b = 0; b < L->binding_count; b++) {
            const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
            if (B->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                B->type != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
               continue;
            for (uint32_t e = 0; e < B->array_size; e++) {
               uint32_t off = B->offset + e * (uint32_t) B->size;
               if (off + desc_bytes > L->size)
                  break;
               uint32_t *d = set->mapped_ptr + off / 4;
               if (tu_desc_get_addr<CHIP>(d) != st.uav_va)
                  continue;
               uint32_t tw = 0, th = 0;
               tu_desc_get_dim<CHIP>(d, &tw, &th);
               if ((uint32_t) tu_desc_get_format<CHIP>(d) != st.hw_fmt ||
                   tw != st.W || th != st.H) {
                  why = "consumer SAMPLED_IMAGE format/extent mismatch";
                  break;
               }
               tex_set = s;
               tex_desc = off / desc_bytes;
               tex_hits++;
            }
            if (why) break;
         }
         if (why) break;
      }
      if (!why && tex_hits != 1)
         why = "consumer does not bind producer UAV as 1 SAMPLED_IMAGE";
   }

   /* Verify sampler is NEAREST for SSR (txl) */
   if (!why && pair == PONS_CSF_SSR) {
      bool has_samp = false;
      unsigned sset = 0, sdesc = 0;
      if (!pons_csf_consumer_sampler(cons_sh, tex_set, tex_desc, &has_samp, &sset, &sdesc)) {
         why = "could not identify consumer sampler for target read";
      } else if (has_samp) {
         VkDescriptorType stype = VK_DESCRIPTOR_TYPE_MAX_ENUM;
         uint32_t *sd = pons_csf_desc_at<CHIP>(ds->sets[sset], sdesc, &stype);
         if (!sd || (stype != VK_DESCRIPTOR_TYPE_SAMPLER &&
                     stype != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER))
            why = "consumer sampler descriptor not mapped";
         else if (!pons_csf_sampler_is_nearest<CHIP>(sd))
            why = "consumer sampler is not NEAREST";
      }
   }

   /* Check consumer UAV outputs don't alias producer UAV or producer inputs */
   uint32_t uav_W[PONS_CSF_MAX_UAVS] = {}, uav_H[PONS_CSF_MAX_UAVS] = {}, uav_bpp[PONS_CSF_MAX_UAVS] = {};
   VkFormat uav_vkfmt[PONS_CSF_MAX_UAVS] = {};
   if (!why) {
      if (si->nuav == 0 || si->nuav > PONS_CSF_MAX_UAVS) {
         why = "consumer has unexpected UAV count";
      } else {
         for (unsigned u = 0; u < si->nuav; u++) {
            VkDescriptorType utype = VK_DESCRIPTOR_TYPE_MAX_ENUM;
            uint32_t *du = pons_csf_desc_at<CHIP>(ds->sets[si->uav_set[u]], si->uav_desc[u], &utype);
            if (!du || utype != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
               why = "consumer UAV not STORAGE_IMAGE";
               break;
            }
            uint64_t uva = tu_desc_get_addr<CHIP>(du);
            if (uva == st.uav_va) {
               why = "consumer UAV aliases producer UAV";
               break;
            }
            for (uint32_t k = 0; k < st.nin; k++) {
               if (uva == st.in_va[k]) {
                  why = "consumer UAV aliases producer input";
                  break;
               }
            }
            if (why) break;
            tu_desc_get_dim<CHIP>(du, &uav_W[u], &uav_H[u]);
            pons_csf_hwfmt_to_vk(tu_desc_get_format<CHIP>(du), &uav_vkfmt[u], &uav_bpp[u]);
         }
      }
   }

   uint32_t slots = 0xffffffffu;
   if (!why) {
      uint32_t cons_used = si->set_mask;
      for (unsigned s = 0; s < ds->max_sets_bound && s < MAX_SETS; s++)
         cons_used |= 1u << s;
      if (!pons_csf_alloc_slots(cmd->device, st.prod_mask, cons_used, &slots))
         why = "no spare bindless slot for producer sets";
   }

   struct tu_shader *fused_sh = NULL;
   if (!why) {
      const char *bwhy = NULL;
      fused_sh = pons_csf_fused_shader(cmd->device, cons_sh, st.prod_id,
                                       st.uav_set, st.uav_desc,
                                       tex_set, tex_desc, slots, &bwhy);
      if (!fused_sh)
         why = bwhy ? bwhy : "fused CS build failed";
   }

   if (why) {
      pons_csf_decision(cmd, pair, false, why);
      return false;
   }

   if (__builtin_expect(!cmd->lpac_sealed, 0))
      tu_lpac_seal_why(cmd, "pons_csf");
   const int mode = pons_csf_mode(pair);
   if (mode == 9) {
      /* G2 mode: run original consumer into real outputs first (frame untouched) */
      tu_dispatch<CHIP>(cmd, info);
      pons_csf_decision(cmd, pair, true, "G2 mode 9 (orig frame + scratch verify)");

      /* Verify all consumer UAVs are in the same descriptor set & supported format */
      bool g2_ok = true;
      for (unsigned u = 0; u < si->nuav; u++) {
         if (si->uav_set[u] != si->uav_set[0] || !uav_bpp[u] || !uav_W[u] || !uav_H[u])
            g2_ok = false;
      }
      uint32_t sample = 0;
      if (!g2_ok || !pons_csf_g2_want(pair, &sample))
         return true;

      const unsigned uset = si->uav_set[0];
      const struct tu_descriptor_set *orig_set = ds->sets[uset];
      const uint32_t set_sz = orig_set->layout->size;
      uint64_t desc_iova0 = 0, desc_iova1 = 0, done_iova = 0;
      {
         std::lock_guard<std::mutex> g(s_csf_g2.mtx);
         auto &G = s_csf_g2.p[pair];
         if (!pons_csf_g2_init_locked(cmd->device, pair, si->nuav, uav_W, uav_H,
                                      uav_vkfmt, uav_bpp, set_sz)) {
            fprintf(stderr, "[%s G2] scratch init failed, G2 disabled\n",
                    pons_csf_pair_name(pair));
            G.pending = 0;
            return true;
         }
         uint8_t *m0 = (uint8_t *) G.desc_bo->map;
         uint8_t *m1 = m0 + G.desc_stride;
         memcpy(m0, orig_set->mapped_ptr, set_sz);
         memcpy(m1, orig_set->mapped_ptr, set_sz);
         for (unsigned u = 0; u < si->nuav; u++) {
            VK_FROM_HANDLE(tu_image_view, va, G.view[0][u]);
            VK_FROM_HANDLE(tu_image_view, vb, G.view[1][u]);
            uint32_t off = (uint32_t) si->uav_desc[u] * desc_bytes;
            memcpy(m0 + off, va->view.storage_descriptor, sizeof(va->view.storage_descriptor));
            memcpy(m1 + off, vb->view.storage_descriptor, sizeof(vb->view.storage_descriptor));
         }
         desc_iova0 = G.desc_bo->iova | BINDLESS_DESCRIPTOR_64B;
         desc_iova1 = (G.desc_bo->iova + G.desc_stride) | BINDLESS_DESCRIPTOR_64B;
         done_iova = G.done_bo->iova;
      }

      cmd->pons_csf.in_g2 = true;
      const uint64_t saved_iova = ds->set_iova[uset];
      /* PONS v134: flush/invalidate UCHE so reused G.desc_bo never serves stale descriptors */
      tu_emit_cache_flush<CHIP>(cmd);
      /* Replay 1: ORIGINAL consumer into scratch A */
      ds->set_iova[uset] = desc_iova0;
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
      tu_dispatch<CHIP>(cmd, info);

      /* Replay 2: FUSED consumer into scratch B */
      ds->set_iova[uset] = desc_iova1;
      pons_csf_emit_fused_dispatch<CHIP>(cmd, info, fused_sh, st.prod_mask, slots,
                                         st.prod_set_iova);
      ds->set_iova[uset] = saved_iova;
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
      cmd->state.cs_pipeline_dirty = true;
      cmd->pons_csf.in_g2 = false;

      /* Flush compute writes to host and write completion marker */
      VkCommandBuffer h = tu_cmd_buffer_to_handle(cmd);
      VkMemoryBarrier2 mb = {};
      mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
      mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo di = {};
      di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      tu_CmdPipelineBarrier2(h, &di);
      tu_emit_cache_flush<CHIP>(cmd);
      struct tu_cs *cs = &cmd->cs;
      tu_cs_emit_wfi(cs);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
      tu_cs_emit_qw(cs, done_iova);
      tu_cs_emit(cs, sample);
      return true;
   }

   /* Mode 1 (safe: producer stays enabled) or Mode 2 (aggressive: skip producer) */
   if (mode == 2)
      *st.run_val = 0;

   pons_csf_emit_fused_dispatch<CHIP>(cmd, info, fused_sh, st.prod_mask, slots,
                                      st.prod_set_iova);

   if (mode == 2) {
      /* Arm mode-2 later-reader watch AFTER emitting fused consumer */
      st.skip_on = true;
      st.skip_val = st.run_val;
      st.skip_orig = 1u << st.pred_bit;
      st.skip_seq = st.seq;
      st.skip_va = st.uav_va;
      st.skip_lo = st.uav_lo;
      st.skip_hi = st.uav_hi;
      {
         std::lock_guard<std::mutex> g(s_csfa.mtx);
         s_csfa.watch_seq[pair] = st.seq;
         s_csfa.watch_lo[pair] = st.uav_lo;
         s_csfa.watch_hi[pair] = st.uav_hi;
      }
      pons_csf_refresh_flags(cmd);
   }
   pons_csf_decision(cmd, pair, true, mode == 2 ? "mode 2 (producer skipped)" : "mode 1 (safe, producer kept)");
   return true;
}

template <chip CHIP>
static bool
pons_csf_dispatch(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info)
{
   struct tu_shader *sh = cmd->state.shaders[MESA_SHADER_COMPUTE];
   if (!sh || !sh->pons_csf_role)
      return false;
   struct pons_csf_shader_info si;
   if (!pons_csf_get_info(sh, &si) || !pons_csf_mode(si.pair))
      return false;
   if (si.kind == 1)
      return pons_csf_dispatch_producer<CHIP>(cmd, info, &si);
   if (si.kind == 2)
      return pons_csf_dispatch_consumer<CHIP>(cmd, info, sh, &si);
   return false;
}
/* ==== end PONS v131 CS (dispatch & G2) ==================================== */



/* ==== PONS v131 C5: cs.0cdb6e2c dispatch intercept & MRT0 patch ========== */
static void pons_c5_g2_poll(struct tu_device *dev);
static bool pons_c5_g2_want(uint32_t *sample);
template <chip CHIP>
static void pons_c5_g2_capture(struct tu_cmd_buffer *cmd, uint32_t sample,
                               const struct pons_c5_view_rec *dst_rec);

template <chip CHIP>
static const char *
pons_c5_check_dispatch(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info,
                       struct tu_shader *sh, struct pons_c5_view_rec *dst_out)
{
   if (CHIP < A7XX || !cmd->device->physical_device->info->props.has_pred_bit)
      return "no CP predicate bits on this GPU";
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      return "secondary command buffer";
   if (cmd->state.pass)
      return "inside a render pass";
   if (cmd->lpac_active && !cmd->lpac_sealed)
      return "v119 LPAC prefix still open";
   if (info->indirect || info->unaligned)
      return "indirect/unaligned dispatch";
   if (!cmd->pons_c5.armed || cmd->pons_c5.decided)
      return "no armed RP fs.035d5a95 immediately preceding";
   const uint16_t *ls = sh->variant->local_size;
   if (ls[0] != 32 || ls[1] != 32 || ls[2] != 1)
      return "local size != 32x32x1";
   const uint32_t W = cmd->pons_c5.arm_w, H = cmd->pons_c5.arm_h;
   if (info->blocks[0] * 32 != W || info->blocks[1] * 32 != H || info->blocks[2] != 1)
      return "grid * 32 != att0 extent";
   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   struct tu_descriptor_set *set = ds->sets[0];
   if (!set || !set->layout || !set->mapped_ptr || set->layout->binding_count < 3)
      return "CS set 0 not bound/mapped";
   const struct tu_descriptor_set_binding_layout *B = set->layout->binding;
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   if (B[0].type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
       B[1].type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
       B[2].type != VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER ||
       B[0].offset != 0 * desc_bytes || B[1].offset != 1 * desc_bytes ||
       B[2].offset != 2 * desc_bytes)
      return "CS set 0 binding layout mismatch";
   uint32_t *d0 = set->mapped_ptr + B[0].offset / 4;
   uint32_t *d1 = set->mapped_ptr + B[1].offset / 4;
   if (tu_desc_get_format<CHIP>(d0) != FMT6_16_16_16_16_FLOAT ||
       tu_desc_get_type<CHIP>(d0) != A6XX_TEX_2D)
      return "src (s0.b0) is not 2D RGBA16F";
   if (tu_desc_get_format<CHIP>(d1) != FMT6_16_16_16_16_FLOAT ||
       tu_desc_get_type<CHIP>(d1) != A6XX_TEX_2D)
      return "dst (s0.b1) is not 2D RGBA16F";
   uint32_t sw = 0, sh0 = 0, dw = 0, dh = 0;
   tu_desc_get_dim<CHIP>(d0, &sw, &sh0);
   tu_desc_get_dim<CHIP>(d1, &dw, &dh);
   if (sw != W || sh0 != H || dw != W || dh != H)
      return "src/dst extent != att0 extent";
   const uint64_t src_va = tu_desc_get_addr<CHIP>(d0);
   const uint64_t src_ubwc = tu_desc_get_ubwc<CHIP>(d0);
   if (src_va != cmd->pons_c5.arm_va || src_ubwc != cmd->pons_c5.arm_ubwc)
      return "src (s0.b0) != RP att0";
   const uint64_t dst_va = tu_desc_get_addr<CHIP>(d1);
   const uint64_t dst_ubwc = tu_desc_get_ubwc<CHIP>(d1);
   if (!dst_va || dst_va == cmd->pons_c5.arm_va)
      return "dst (s0.b1) invalid or aliases att0";
   if (!pons_c5_iview_find(dst_va, dst_ubwc, W, H, dst_out))
      return "dst image view not found (needs COLOR_ATTACHMENT_BIT, mip 0, RGBA16F, identity swizzle)";
   if (dst_out->ubwc_enabled != cmd->pons_c5.arm_ubwc_en)
      return "dst UBWC state != att0 UBWC state";
   if (dst_out->img_lo < cmd->pons_c5.arm_hi && cmd->pons_c5.arm_lo < dst_out->img_hi)
      return "dst image overlaps att0 image";
   if (cmd->pons_c5.rp_src_va &&
       cmd->pons_c5.rp_src_va >= dst_out->img_lo && cmd->pons_c5.rp_src_va < dst_out->img_hi)
      return "dst image overlaps RP input image";
   return NULL;
}

template <chip CHIP>
static bool
pons_c5_dispatch(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info)
{
   struct tu_shader *sh = cmd->state.shaders[MESA_SHADER_COMPUTE];
   if (!sh || sh->pons_c5_kind != 2 || cmd->pons_c5.in_g2)
      return false;
   const int mode = pons_c5_mode();
   if (mode == 9)
      pons_c5_g2_poll(cmd->device);

   struct pons_c5_view_rec dst = {};
   const uint64_t seq = cmd->pons_c5.seq;
   const char *why = pons_c5_check_dispatch<CHIP>(cmd, info, sh, &dst);
   if (why) {
      if (cmd->pons_c5.armed && !cmd->pons_c5.decided)
         pons_c5_disarm(cmd, why);
      else if (pons_c5_log_on())
         fprintf(stderr, "[TU_FUSE_SSR_COPY] cs.0cdb6e2c NOT FUSED: %s\n", why);
      return false;
   }

   /* Consumed the armed RP */
   cmd->pons_c5.decided = true;
   cmd->pons_c5.armed = false;

   if (mode == 1) {
      uint64_t ms;
      {
         std::lock_guard<std::mutex> g(s_c5.mtx);
         ms = ++s_c5.matched_safe;
      }
      if (pons_c5_log_on() || ms <= 4)
         fprintf(stderr, "[TU_FUSE_SSR_COPY] ssr#%llu MATCHED (mode 1 safe: RP+CS untouched, "
                 "att0=0x%llx -> dst=0x%llx va=0x%llx %ux%u mips=%u ubwc=%d; matched=%llu)\n",
                 (unsigned long long) seq, (unsigned long long) cmd->pons_c5.arm_lo,
                 (unsigned long long) dst.img_lo, (unsigned long long) dst.base_addr,
                 dst.width, dst.height, dst.mip_levels, (int) dst.ubwc_enabled,
                 (unsigned long long) ms);
      return false;
   }

   if (__builtin_expect(!cmd->lpac_sealed, 0))
      tu_lpac_seal_why(cmd, "pons_c5");
   if (mode == 9) {
      /* Original CS runs completely untouched, then G2 replays RP into scratch UBWC mip0. */
      tu_dispatch<CHIP>(cmd, info);
      uint32_t sample = 0;
      if (cmd->pons_c5.rp_sec && pons_c5_g2_want(&sample))
         pons_c5_g2_capture<CHIP>(cmd, sample, &dst);
      return true;
   }

   /* Mode 2 (aggressive): patch SYSMEM MRT0 in draw_cs -> dst mip 0, flush CCU->UCHE/TP,
    * wrap cs.0cdb6e2c in host-patchable CP_COND_REG_EXEC(PONS_C5_PRED_CS = 0). */
   if (cmd->pons_c5.skip_on)
      pons_c5_seal(cmd, "next SSR copy");

   const uint32_t patched[9] = {
      (uint32_t) RB_MRT_BUF_INFO(CHIP, 0, .dword = dst.rb_mrt_buf_info).value,
      (uint32_t) A6XX_RB_MRT_PITCH(0, dst.pitch).value,
      (uint32_t) A6XX_RB_MRT_ARRAY_PITCH(0, dst.layer_size).value,
      (uint32_t) dst.base_addr,
      (uint32_t) (dst.base_addr >> 32),
      (uint32_t) A6XX_SP_PS_MRT_REG(0, .dword = dst.sp_ps_mrt_reg).value,
      (uint32_t) dst.ubwc_addr,
      (uint32_t) (dst.ubwc_addr >> 32),
      (uint32_t) A6XX_RB_COLOR_FLAG_BUFFER_PITCH(0, .dword = dst.flag_buffer_pitch).value,
   };
   for (unsigned k = 0; k < 9; k++) {
      cmd->pons_c5.skip_mrt_ptrs[k] = cmd->pons_c5.mrt_ptrs[k];
      cmd->pons_c5.skip_mrt_orig[k] = cmd->pons_c5.mrt_orig[k];
      *cmd->pons_c5.mrt_ptrs[k] = patched[k];
   }

   /* Ensure RB CCU writes to dst mip 0 are flushed to memory and UCHE/TP is
    * invalidated before any consumer reads dst, whether or not CS runs. */
   cmd->state.cache.flush_bits |= TU_CMD_FLAG_CCU_CLEAN_COLOR |
                                  TU_CMD_FLAG_CACHE_INVALIDATE |
                                  TU_CMD_FLAG_WAIT_FOR_IDLE;
   tu_emit_cache_flush<CHIP>(cmd);

   struct tu_cs *cs = &cmd->cs;
   tu7_set_pred_mask(cs, 1u << PONS_C5_PRED_CS, 0);   /* default: skip cs.0cdb6e2c */
   uint32_t *cs_val = cs->cur - 1;
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                          CP_COND_REG_EXEC_0_PRED_BIT(PONS_C5_PRED_CS));
   tu_dispatch<CHIP>(cmd, info);
   tu_cond_exec_end(cs);
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   cmd->state.cs_pipeline_dirty = true;

   /* Arm reader watch on att0 AFTER tu_dispatch (so cs.0cdb6e2c's own s0.b0
    * is not counted as a later reader!). */
   cmd->pons_c5.cs_val = cs_val;
   cmd->pons_c5.skip_seq = seq;
   cmd->pons_c5.skip_lo = cmd->pons_c5.arm_lo;
   cmd->pons_c5.skip_hi = cmd->pons_c5.arm_hi;
   cmd->pons_c5.skip_on = true;
   {
      std::lock_guard<std::mutex> g(s_c5.mtx);
      s_c5.watch_lo = cmd->pons_c5.skip_lo;
      s_c5.watch_hi = cmd->pons_c5.skip_hi;
      __atomic_store_n(&s_c5.watch_seq, seq, __ATOMIC_RELEASE);
   }
   if (pons_c5_log_on())
      fprintf(stderr, "[TU_FUSE_SSR_COPY] ssr#%llu PATCHED MRT0 -> dst=0x%llx va=0x%llx "
              "(%ux%u mips=%u), cs.0cdb6e2c predicated OFF, watching att0 [0x%llx, 0x%llx)\n",
              (unsigned long long) seq, (unsigned long long) dst.img_lo,
              (unsigned long long) dst.base_addr, dst.width, dst.height, dst.mip_levels,
              (unsigned long long) cmd->pons_c5.skip_lo,
              (unsigned long long) cmd->pons_c5.skip_hi);
   return true;
}
/* ==== end PONS v131 C5 (dispatch) ======================================== */

/* ==== PONS v133 SSR-Blur: dispatch + multi-mip G2 byte-exact verify ======= */
#define PONS_SB_G2_MAX_MIPS 8u

static bool
pons_sb_scratch_rgba16f(struct tu_device *dev, uint32_t W, uint32_t H,
                        VkImage *img, VkDeviceMemory *mem, VkImageView *view,
                        uint8_t **map, VkDeviceSize *off, VkDeviceSize *pitch)
{
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkImageCreateInfo ci = {};
   ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
   ci.imageType = VK_IMAGE_TYPE_2D;
   ci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
   ci.extent = { W, H, 1 };
   ci.mipLevels = 1;
   ci.arrayLayers = 1;
   ci.samples = VK_SAMPLE_COUNT_1_BIT;
   ci.tiling = VK_IMAGE_TILING_LINEAR;
   ci.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   if (d->CreateImage(dh, &ci, NULL, img) != VK_SUCCESS)
      return false;
   VkMemoryRequirements mr;
   d->GetImageMemoryRequirements(dh, *img, &mr);
   int type = -1;
   for (uint32_t i = 0; i < dev->physical_device->memory.type_count; i++) {
      if (!(mr.memoryTypeBits & (1u << i)))
         continue;
      VkMemoryPropertyFlags f = dev->physical_device->memory.types[i];
      if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         continue;
      if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
         type = (int) i;
         break;
      }
      if (type < 0)
         type = (int) i;
   }
   if (type < 0)
      return false;
   VkMemoryAllocateInfo ai = {};
   ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
   ai.allocationSize = mr.size;
   ai.memoryTypeIndex = (uint32_t) type;
   if (d->AllocateMemory(dh, &ai, NULL, mem) != VK_SUCCESS)
      return false;
   if (d->BindImageMemory(dh, *img, *mem, 0) != VK_SUCCESS)
      return false;
   void *p = NULL;
   if (d->MapMemory(dh, *mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p)
      return false;
   *map = (uint8_t *) p;
   VkImageSubresource sub = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
   VkSubresourceLayout lay;
   d->GetImageSubresourceLayout(dh, *img, &sub, &lay);
   *off = lay.offset;
   *pitch = lay.rowPitch;
   VkImageViewCreateInfo vi = {};
   vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
   vi.image = *img;
   vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
   vi.format = VK_FORMAT_R16G16B16A16_SFLOAT;
   vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   return d->CreateImageView(dh, &vi, NULL, view) == VK_SUCCESS;
}

static struct {
   std::mutex mtx;
   uint32_t every, first;
   struct {
      bool used, ready, init_failed;
      struct tu_device *dev;
      uint32_t W, H;
      /* [0] = orig 0676, [1] = fused 32x16 */
      VkImage img[2];
      VkDeviceMemory mem[2];
      VkImageView view[2];
      uint8_t *map[2];
      VkDeviceSize off[2], pitch[2];
      struct tu_bo *desc_bo;
      uint32_t desc_stride;
      struct tu_bo *done_bo;
      uint32_t pending, next_id, since;
      uint64_t samples, bad_samples, empty_samples;
   } m[PONS_SB_G2_MAX_MIPS];
} s_sb_g2;

static void
pons_sb_g2_poll_all(struct tu_device *dev)
{
   std::lock_guard<std::mutex> g(s_sb_g2.mtx);
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   for (unsigned idx = 0; idx < PONS_SB_G2_MAX_MIPS; idx++) {
      auto &G = s_sb_g2.m[idx];
      if (!G.used || !G.ready || !G.pending || G.dev != dev)
         continue;
      uint32_t done = *(volatile uint32_t *) G.done_bo->map;
      if (done != G.pending)
         continue;
      VkMappedMemoryRange r[2] = {};
      for (unsigned side = 0; side < 2; side++) {
         r[side].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
         r[side].memory = G.mem[side];
         r[side].size = VK_WHOLE_SIZE;
      }
      d->InvalidateMappedMemoryRanges(dh, 2, r);

      const uint32_t W = G.W, H = G.H, bpp = 8u;
      uint64_t bad = 0, nz = 0;
      int fx = -1, fy = -1;
      uint64_t fo = 0, ff = 0;
      for (uint32_t y = 0; y < H; y++) {
         const uint8_t *a = G.map[0] + G.off[0] + y * G.pitch[0];
         const uint8_t *b = G.map[1] + G.off[1] + y * G.pitch[1];
         if ((y & 3) == 0) {
            for (uint32_t x = 0; x < W; x += 4) {
               uint64_t v = 0;
               memcpy(&v, a + (size_t) x * bpp, bpp);
               if (v != 0) nz++;
            }
         }
         if (!memcmp(a, b, (size_t) W * bpp))
            continue;
         for (uint32_t x = 0; x < W; x++) {
            if (!memcmp(a + (size_t) x * bpp, b + (size_t) x * bpp, bpp))
               continue;
            if (!bad) {
               fx = (int) x; fy = (int) y;
               memcpy(&fo, a + (size_t) x * bpp, bpp);
               memcpy(&ff, b + (size_t) x * bpp, bpp);
            }
            bad++;
         }
      }
      const uint32_t sid = G.pending;
      G.pending = 0;
      if (nz == 0) {
         G.empty_samples++;
         fprintf(stderr, "[TU_FUSE_SSR_BLUR G2] mip %ux%u sample #%u EMPTY (empty=%llu)\n",
                 W, H, sid, (unsigned long long) G.empty_samples);
         continue;
      }
      G.samples++;
      if (bad) G.bad_samples++;
      if (bad)
         fprintf(stderr, "[TU_FUSE_SSR_BLUR G2] mip %ux%u sample #%u FAIL: %llu/%llu diff "
                 "(nz=%llu) [first (%d,%d) orig=0x%016llx fused=0x%016llx] (pass=%llu/%llu)\n",
                 W, H, sid, (unsigned long long) bad, (unsigned long long) W * H,
                 (unsigned long long) nz, fx, fy, (unsigned long long) fo, (unsigned long long) ff,
                 (unsigned long long) (G.samples - G.bad_samples), (unsigned long long) G.samples);
      else
         fprintf(stderr, "[TU_FUSE_SSR_BLUR G2] mip %ux%u sample #%u PASS: 0/%llu diff "
                 "(nz=%llu) (pass=%llu/%llu)\n",
                 W, H, sid, (unsigned long long) W * H, (unsigned long long) nz,
                 (unsigned long long) (G.samples - G.bad_samples), (unsigned long long) G.samples);
   }
}

static int
pons_sb_g2_find_or_alloc_locked(struct tu_device *dev, uint32_t W, uint32_t H, uint32_t set_sz)
{
   for (unsigned i = 0; i < PONS_SB_G2_MAX_MIPS; i++) {
      if (s_sb_g2.m[i].used && s_sb_g2.m[i].dev == dev &&
          s_sb_g2.m[i].W == W && s_sb_g2.m[i].H == H) {
         if (s_sb_g2.m[i].ready && set_sz <= s_sb_g2.m[i].desc_stride)
            return (int) i;
         return -1;
      }
   }
   int slot = -1;
   for (unsigned i = 0; i < PONS_SB_G2_MAX_MIPS; i++) {
      if (!s_sb_g2.m[i].used) { slot = (int) i; break; }
   }
   if (slot < 0)
      return -1;
   auto &G = s_sb_g2.m[slot];
   G.used = true;
   G.dev = dev;
   G.W = W;
   G.H = H;
   G.init_failed = true;
   for (unsigned side = 0; side < 2; side++) {
      if (!pons_sb_scratch_rgba16f(dev, W, H, &G.img[side], &G.mem[side], &G.view[side],
                                   &G.map[side], &G.off[side], &G.pitch[side]))
         return -1;
   }
   uint32_t stride = align(MAX2(set_sz, 4096u), 256u);
   if (tu_bo_init_new(dev, NULL, &G.desc_bo, (uint64_t) stride * 2u,
                      TU_BO_ALLOC_NO_FLAGS, "pons_sb_g2_desc") != VK_SUCCESS ||
       tu_bo_map(dev, G.desc_bo, NULL) != VK_SUCCESS)
      return -1;
   if (tu_bo_init_new(dev, NULL, &G.done_bo, 4096, TU_BO_ALLOC_NO_FLAGS,
                      "pons_sb_g2_done") != VK_SUCCESS ||
       tu_bo_map(dev, G.done_bo, NULL) != VK_SUCCESS)
      return -1;
   *(volatile uint32_t *) G.done_bo->map = 0;
   G.desc_stride = stride;
   G.ready = true;
   G.init_failed = false;
   fprintf(stderr, "[TU_FUSE_SSR_BLUR G2] scratch slot %d ready: %ux%u RGBA16F (pitch=%llu)\n",
           slot, W, H, (unsigned long long) G.pitch[0]);
   return slot;
}

template <chip CHIP>
static uint32_t *
pons_sb_desc_at(const struct tu_descriptor_set *set, unsigned desc_idx,
                VkDescriptorType *type_out)
{
   if (!set || !set->layout || !set->mapped_ptr)
      return NULL;
   const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
   const uint32_t want_off = desc_idx * desc_bytes;
   if (want_off + desc_bytes > set->layout->size)
      return NULL;
   const struct tu_descriptor_set_layout *L = set->layout;
   for (uint32_t b = 0; b < L->binding_count; b++) {
      const struct tu_descriptor_set_binding_layout *B = &L->binding[b];
      if (!B->size || !B->array_size)
         continue;
      if (want_off >= B->offset && want_off < B->offset + (uint32_t) B->size * B->array_size) {
         if ((want_off - B->offset) % B->size != 0)
            return NULL;
         if (type_out)
            *type_out = B->type;
         return set->mapped_ptr + want_off / 4;
      }
   }
   return NULL;
}

static bool
pons_sb_alloc_slot(struct tu_device *dev, uint32_t cons_used, unsigned *slot_out)
{
   unsigned usable = MAX_SETS;
   int res = dev->physical_device->reserved_set_idx;
   if (res >= 0 && (unsigned) res < usable)
      usable = (unsigned) res;
   for (unsigned cand = 4; cand < usable; cand++) {
      if (!(cons_used & (1u << cand))) {
         *slot_out = cand;
         return true;
      }
   }
   for (unsigned cand = 0; cand < usable; cand++) {
      if (!(cons_used & (1u << cand))) {
         *slot_out = cand;
         return true;
      }
   }
   return false;
}

template <chip CHIP>
static void
pons_sb_emit_fused_dispatch(struct tu_cmd_buffer *cmd, uint32_t W, uint32_t H,
                            struct tu_shader *fused_sh, unsigned prod_slot,
                            uint64_t prod_set_iova)
{
   struct tu_dispatch_info finfo = {};
   finfo.blocks[0] = DIV_ROUND_UP(W, PONS_SB_TW);
   finfo.blocks[1] = DIV_ROUND_UP(H, PONS_SB_TH);
   finfo.blocks[2] = 1u;

   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   struct tu_shader *osh = cmd->state.shaders[MESA_SHADER_COMPUTE];
   const uint32_t omax = ds->max_sets_bound;
   const uint64_t oiova = ds->set_iova[prod_slot];
   struct tu_descriptor_set *oset = ds->sets[prod_slot];
   const uint32_t oraw = cmd->pons_sb.fuse_raw;
   const bool oinf = cmd->pons_sb.in_fused;

   cmd->pons_sb.in_fused = true;
   cmd->state.shaders[MESA_SHADER_COMPUTE] = fused_sh;
   cmd->state.cs_pipeline_dirty = true;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   ds->set_iova[prod_slot] = prod_set_iova;
   ds->sets[prod_slot] = NULL;
   cmd->pons_sb.fuse_raw |= 1u << prod_slot;
   ds->max_sets_bound = MAX2(omax, prod_slot + 1u);

   tu_dispatch<CHIP>(cmd, &finfo);

   cmd->state.shaders[MESA_SHADER_COMPUTE] = osh;
   cmd->state.cs_pipeline_dirty = true;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   ds->set_iova[prod_slot] = oiova;
   ds->sets[prod_slot] = oset;
   ds->max_sets_bound = omax;
   cmd->pons_sb.fuse_raw = oraw;
   cmd->pons_sb.in_fused = oinf;
}

template <chip CHIP>
static bool
pons_sb_dispatch_producer(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info,
                          const struct pons_sb_shader_info *si)
{
   if (pons_sb_mode() == 9)
      pons_sb_g2_poll_all(cmd->device);

   if (cmd->pons_sb.armed && !cmd->pons_sb.decided) {
      cmd->pons_sb.decided = true;
      cmd->pons_sb.armed = false;
      pons_sb_decision(cmd, false, "another 0675_cs before 0676_cs");
      pons_sb_refresh_flags(cmd);
   }

   const char *why = NULL;
   if (CHIP < A7XX || !cmd->device->physical_device->info->props.has_pred_bit)
      why = "no CP predicate bits";
   else if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      why = "secondary cmdbuf";
   else if (cmd->state.pass)
      why = "inside render pass";
   else if (cmd->lpac_active && !cmd->lpac_sealed)
      why = "LPAC prefix open";
   else if (info->indirect || info->unaligned)
      why = "indirect/unaligned dispatch";
   else if (info->offsets[0] || info->offsets[1] || info->offsets[2] || info->blocks[2] != 1)
      why = "nonzero dispatch offsets or blocks.z != 1";
   else if (si->local_size[0] != 128 || si->local_size[1] != 1 || si->local_size[2] != 1)
      why = "0675 local_size != 128x1x1";

   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   uint32_t W = 0, H = 0;
   uint64_t uav_va = 0, in_va = 0;
   if (!why) {
      const struct tu_descriptor_set *set = ds->sets[si->h_set];
      if (!set || !set->layout || !set->mapped_ptr) {
         why = "0675 descriptor set not bound/mapped";
      } else {
         VkDescriptorType ut = VK_DESCRIPTOR_TYPE_MAX_ENUM, it = VK_DESCRIPTOR_TYPE_MAX_ENUM;
         uint32_t *duav = pons_sb_desc_at<CHIP>(set, si->uav_desc, &ut);
         uint32_t *din  = pons_sb_desc_at<CHIP>(set, si->h_tex_desc, &it);
         if (!duav || ut != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            why = "0675 UAV descriptor not STORAGE_IMAGE";
         } else if (!din || (it != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                             it != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
            why = "0675 input descriptor not SAMPLED_IMAGE";
         } else {
            enum a6xx_format hw_fmt = tu_desc_get_format<CHIP>(duav);
            tu_desc_get_dim<CHIP>(duav, &W, &H);
            uav_va = tu_desc_get_addr<CHIP>(duav);
            in_va  = tu_desc_get_addr<CHIP>(din);
            if (hw_fmt != FMT6_16_16_16_16_FLOAT)
               why = "0675 UAV format != RGBA16F";
            else if (!W || !H || info->blocks[0] != DIV_ROUND_UP(W, 128u) || info->blocks[1] != H)
               why = "0675 grid != (ceil(W/128), H, 1)";
            else if (!uav_va || !in_va || uav_va == in_va)
               why = "0675 UAV/input VA invalid or aliased";
         }
      }
   }

   uint64_t seq;
   {
      std::lock_guard<std::mutex> g(s_sba.mtx);
      seq = ++s_sba.next_seq;
   }
   if (why) {
      if (pons_sb_log_on())
         fprintf(stderr, "[TU_FUSE_SSR_BLUR] #%llu NOT ARMED: %s\n",
                 (unsigned long long) seq, why);
      return false;
   }

   /* If an earlier skipped 0675 wrote this exact UAV and we don't read it, retire that skip */
   for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
      auto &sk = cmd->pons_sb.skips[k];
      if (sk.on && sk.va == uav_va && in_va != uav_va) {
         pons_sb_unwatch(k, sk.seq);
         sk.on = false;
      }
   }
   pons_sb_refresh_flags(cmd);

   if (__builtin_expect(!cmd->lpac_sealed, 0))
      tu_lpac_seal_why(cmd, "pons_sb");
   struct tu_cs *cs = &cmd->cs;
   tu_emit_cache_flush<CHIP>(cmd);
   tu7_set_pred_mask(cs, 1u << PONS_SB_PRED_H, 1u << PONS_SB_PRED_H);
   uint32_t *run_val = cs->cur - 1;
   tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(PRED_TEST) |
                          CP_COND_REG_EXEC_0_PRED_BIT(PONS_SB_PRED_H));
   tu_dispatch<CHIP>(cmd, info);
   tu_cond_exec_end(cs);
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
   cmd->state.cs_pipeline_dirty = true;

   cmd->pons_sb.armed = true;
   cmd->pons_sb.decided = false;
   cmd->pons_sb.seq = seq;
   cmd->pons_sb.prod_id = si->id;
   cmd->pons_sb.run_val = run_val;
   cmd->pons_sb.W = W;
   cmd->pons_sb.H = H;
   cmd->pons_sb.uav_va = uav_va;
   cmd->pons_sb.in_va = in_va;
   cmd->pons_sb.prod_set = si->h_set;
   cmd->pons_sb.uav_desc = si->uav_desc;
   cmd->pons_sb.prod_set_iova = ds->set_iova[si->h_set];
   cmd->pons_sb.nbtw = 0;
   cmd->pons_sb.why = NULL;
   pons_sb_refresh_flags(cmd);
   return true;
}

template <chip CHIP>
static bool
pons_sb_dispatch_consumer(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info,
                          struct tu_shader *cons_sh, const struct pons_sb_shader_info *si)
{
   if (pons_sb_mode() == 9)
      pons_sb_g2_poll_all(cmd->device);

   if (!cmd->pons_sb.armed || cmd->pons_sb.decided)
      return false;

   cmd->pons_sb.decided = true;
   cmd->pons_sb.armed = false;
   pons_sb_refresh_flags(cmd);

   const uint32_t W = cmd->pons_sb.W, H = cmd->pons_sb.H;
   const char *why = NULL;
   if (cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY)
      why = "0676 in secondary cmdbuf";
   else if (cmd->state.pass)
      why = "0676 inside render pass";
   else if (info->indirect || info->unaligned)
      why = "0676 indirect/unaligned";
   else if (info->offsets[0] || info->offsets[1] || info->offsets[2] || info->blocks[2] != 1)
      why = "0676 nonzero offsets or blocks.z != 1";
   else if (si->local_size[0] != 1 || si->local_size[1] != 128 || si->local_size[2] != 1)
      why = "0676 local_size != 1x128x1";
   else if (info->blocks[0] != W || info->blocks[1] != DIV_ROUND_UP(H, 128u))
      why = "0676 grid != (W, ceil(H/128), 1)";

   struct tu_descriptor_state *ds = &cmd->descriptors[VK_PIPELINE_BIND_POINT_COMPUTE];
   if (!why) {
      const struct tu_descriptor_set *set = ds->sets[si->h_set];
      if (!set || !set->layout || !set->mapped_ptr) {
         why = "0676 descriptor set not bound/mapped";
      } else {
         VkDescriptorType tt = VK_DESCRIPTOR_TYPE_MAX_ENUM, ut = VK_DESCRIPTOR_TYPE_MAX_ENUM;
         uint32_t *dtex = pons_sb_desc_at<CHIP>(set, si->h_tex_desc, &tt);
         uint32_t *duav = pons_sb_desc_at<CHIP>(set, si->uav_desc, &ut);
         if (!dtex || (tt != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE &&
                       tt != VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
            why = "0676 input descriptor not SAMPLED_IMAGE";
         } else if (!duav || ut != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            why = "0676 UAV descriptor not STORAGE_IMAGE";
         } else {
            uint32_t tw = 0, th = 0, uw = 0, uh = 0;
            tu_desc_get_dim<CHIP>(dtex, &tw, &th);
            tu_desc_get_dim<CHIP>(duav, &uw, &uh);
            uint64_t tva = tu_desc_get_addr<CHIP>(dtex);
            uint64_t uva = tu_desc_get_addr<CHIP>(duav);
            if (tva != cmd->pons_sb.uav_va)
               why = "0676 input VA != 0675 UAV VA";
            else if (tu_desc_get_format<CHIP>(dtex) != FMT6_16_16_16_16_FLOAT || tw != W || th != H)
               why = "0676 input format/extent mismatch";
            else if (tu_desc_get_format<CHIP>(duav) != FMT6_16_16_16_16_FLOAT || uw != W || uh != H)
               why = "0676 UAV format/extent mismatch";
            else if (!uva || uva == cmd->pons_sb.uav_va || uva == cmd->pons_sb.in_va)
               why = "0676 UAV aliases 0675 UAV or input";
         }
      }
   }

   unsigned prod_slot = 0;
   if (!why) {
      uint32_t cons_used = si->set_mask;
      for (unsigned s = 0; s < ds->max_sets_bound && s < MAX_SETS; s++)
         cons_used |= 1u << s;
      if (!pons_sb_alloc_slot(cmd->device, cons_used, &prod_slot))
         why = "no spare bindless slot for 0675 set";
   }

   struct tu_shader *fused_sh = NULL;
   if (!why) {
      const char *bwhy = NULL;
      fused_sh = pons_sb_fused_shader(cmd->device, cons_sh, cmd->pons_sb.prod_id,
                                      prod_slot, &bwhy);
      if (!fused_sh)
         why = bwhy ? bwhy : "fused CS build failed";
   }

   if (why) {
      pons_sb_decision(cmd, false, why);
      return false;
   }

   if (__builtin_expect(!cmd->lpac_sealed, 0))
      tu_lpac_seal_why(cmd, "pons_sb");
   const int mode = pons_sb_mode();
   if (mode == 9) {
      /* G2 mode: run untouched original 0676 into real output first */
      tu_dispatch<CHIP>(cmd, info);
      pons_sb_decision(cmd, true, "G2 mode 9 (orig frame + per-mip scratch verify)");

      const unsigned uset = si->uav_set;
      const struct tu_descriptor_set *orig_set = ds->sets[uset];
      const uint32_t set_sz = orig_set->layout->size;
      const uint32_t desc_bytes = FDL6_TEX_CONST_DWORDS * 4;
      uint32_t sample = 0;
      uint64_t desc_iova0 = 0, desc_iova1 = 0, done_iova = 0;
      {
         std::lock_guard<std::mutex> g(s_sb_g2.mtx);
         if (!s_sb_g2.every) {
            const char *ev = getenv("TU_FUSE_SSR_BLUR_G2_EVERY");
            const char *fv = getenv("TU_FUSE_SSR_BLUR_G2_FIRST");
            int e = ev && ev[0] ? atoi(ev) : 30;
            int f = fv && fv[0] ? atoi(fv) : 3;
            s_sb_g2.every = e > 0 ? (uint32_t) e : 30;
            s_sb_g2.first = f >= 0 ? (uint32_t) f : 3;
         }
         int slot = pons_sb_g2_find_or_alloc_locked(cmd->device, W, H, set_sz);
         if (slot >= 0) {
            auto &G = s_sb_g2.m[slot];
            if (!G.pending && (G.samples < s_sb_g2.first || ++G.since >= s_sb_g2.every)) {
               G.since = 0;
               G.pending = ++G.next_id;
               sample = G.pending;
               uint8_t *m0 = (uint8_t *) G.desc_bo->map;
               uint8_t *m1 = m0 + G.desc_stride;
               memcpy(m0, orig_set->mapped_ptr, set_sz);
               memcpy(m1, orig_set->mapped_ptr, set_sz);
               VK_FROM_HANDLE(tu_image_view, va, G.view[0]);
               VK_FROM_HANDLE(tu_image_view, vb, G.view[1]);
               uint32_t off = (uint32_t) si->uav_desc * desc_bytes;
               memcpy(m0 + off, va->view.storage_descriptor, sizeof(va->view.storage_descriptor));
               memcpy(m1 + off, vb->view.storage_descriptor, sizeof(vb->view.storage_descriptor));
               desc_iova0 = G.desc_bo->iova | BINDLESS_DESCRIPTOR_64B;
               desc_iova1 = (G.desc_bo->iova + G.desc_stride) | BINDLESS_DESCRIPTOR_64B;
               done_iova = G.done_bo->iova;
            }
         }
      }
      if (!sample)
         return true;

      cmd->pons_sb.in_g2 = true;
      const uint64_t saved_iova = ds->set_iova[uset];
      /* Replay 1: original 0676_cs into scratch A */
      ds->set_iova[uset] = desc_iova0;
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
      tu_dispatch<CHIP>(cmd, info);

      /* Replay 2: fused 32x16 2D LDS CS into scratch B */
      ds->set_iova[uset] = desc_iova1;
      pons_sb_emit_fused_dispatch<CHIP>(cmd, W, H, fused_sh, prod_slot,
                                        cmd->pons_sb.prod_set_iova);
      ds->set_iova[uset] = saved_iova;
      cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;
      cmd->state.cs_pipeline_dirty = true;
      cmd->pons_sb.in_g2 = false;

      VkCommandBuffer h = tu_cmd_buffer_to_handle(cmd);
      VkMemoryBarrier2 mb = {};
      mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
      mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
      mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
      mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
      mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
      VkDependencyInfo di = {};
      di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
      di.memoryBarrierCount = 1;
      di.pMemoryBarriers = &mb;
      tu_CmdPipelineBarrier2(h, &di);
      tu_emit_cache_flush<CHIP>(cmd);
      struct tu_cs *cs = &cmd->cs;
      tu_cs_emit_wfi(cs);
      tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
      tu_cs_emit_qw(cs, done_iova);
      tu_cs_emit(cs, sample);
      return true;
   }

   /* Mode 1 (safe: 0675 kept) or Mode 2 (aggressive: 0675 skipped + watched) */
   bool skipped = false;
   int skip_slot = -1;
   if (mode == 2) {
      for (unsigned k = 0; k < PONS_SB_MAX_SKIPS; k++) {
         if (!cmd->pons_sb.skips[k].on) {
            skip_slot = (int) k;
            break;
         }
      }
      if (skip_slot >= 0) {
         *cmd->pons_sb.run_val = 0;
         skipped = true;
      }
   }

   pons_sb_emit_fused_dispatch<CHIP>(cmd, W, H, fused_sh, prod_slot,
                                     cmd->pons_sb.prod_set_iova);

   if (skipped) {
      auto &sk = cmd->pons_sb.skips[skip_slot];
      sk.on = true;
      sk.val = cmd->pons_sb.run_val;
      sk.orig = 1u << PONS_SB_PRED_H;
      sk.seq = cmd->pons_sb.seq;
      sk.va = cmd->pons_sb.uav_va;
      sk.lo = cmd->pons_sb.uav_va;
      sk.hi = cmd->pons_sb.uav_va + (uint64_t) W * H * 8u;
      {
         std::lock_guard<std::mutex> g(s_sba.mtx);
         s_sba.watch_seq[skip_slot] = sk.seq;
         s_sba.watch_lo[skip_slot] = sk.lo;
         s_sba.watch_hi[skip_slot] = sk.hi;
      }
      pons_sb_refresh_flags(cmd);
   }
   pons_sb_decision(cmd, true, skipped ? "mode 2 (0675 skipped, 32x16 2D LDS fused)"
                                       : "mode 1 (safe, 0675 kept, 32x16 2D LDS fused)");
   return true;
}

template <chip CHIP>
static bool
pons_sb_dispatch(struct tu_cmd_buffer *cmd, const struct tu_dispatch_info *info)
{
   struct tu_shader *sh = cmd->state.shaders[MESA_SHADER_COMPUTE];
   if (!sh || !sh->pons_sb_role)
      return false;
   struct pons_sb_shader_info si;
   if (!pons_sb_get_info(sh, &si))
      return false;
   if (si.kind == 1)
      return pons_sb_dispatch_producer<CHIP>(cmd, info, &si);
   if (si.kind == 2)
      return pons_sb_dispatch_consumer<CHIP>(cmd, info, sh, &si);
   return false;
}
/* ==== end PONS v133 SSR-Blur (dispatch + G2) ============================== */

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDispatchBase(VkCommandBuffer commandBuffer,
                   uint32_t base_x,
                   uint32_t base_y,
                   uint32_t base_z,
                   uint32_t x,
                   uint32_t y,
                   uint32_t z)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu_dispatch_info info = {};

   info.blocks[0] = x;
   info.blocks[1] = y;
   info.blocks[2] = z;

   info.offsets[0] = base_x;
   info.offsets[1] = base_y;
   info.offsets[2] = base_z;
   if (__builtin_expect(pons_c1_mode() != 0, 0) &&   /* PONS v122 C1 */
       pons_c1_dispatch<CHIP>(cmd_buffer, &info))
      return;
   if (__builtin_expect(pons_csf_any_mode() != 0, 0) && !cmd_buffer->pons_csf.in_g2 && /* PONS v131 CS */
       pons_csf_dispatch<CHIP>(cmd_buffer, &info))
      return;
   if (__builtin_expect(pons_c5_mode() != 0, 0) &&   /* PONS v131 C5 */
       pons_c5_dispatch<CHIP>(cmd_buffer, &info))
      return;
   if (__builtin_expect(pons_sb_mode() != 0, 0) && !cmd_buffer->pons_sb.in_g2 && /* PONS v133 SSR-Blur */
       pons_sb_dispatch<CHIP>(cmd_buffer, &info))
      return;
   tu_dispatch<CHIP>(cmd_buffer, &info);
}
TU_GENX(tu_CmdDispatchBase);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDispatchIndirect(VkCommandBuffer commandBuffer,
                       VkBuffer _buffer,
                       VkDeviceSize offset)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   VK_FROM_HANDLE(tu_buffer, buffer, _buffer);
   struct tu_dispatch_info info = {};

   info.indirect = vk_buffer_address(&buffer->vk, offset);

   tu_dispatch<CHIP>(cmd_buffer, &info);
}
TU_GENX(tu_CmdDispatchIndirect);

void
tu_dispatch_unaligned(VkCommandBuffer commandBuffer,
                      uint32_t x, uint32_t y, uint32_t z)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu_dispatch_info info = {};

   info.unaligned = true;
   info.blocks[0] = x;
   info.blocks[1] = y;
   info.blocks[2] = z;
   TU_CALLX(cmd_buffer->device, tu_dispatch)(cmd_buffer, &info);
}

void
tu_dispatch_unaligned_indirect(VkCommandBuffer commandBuffer,
                               VkDeviceAddress size_addr)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);
   struct tu_dispatch_info info = {};

   info.unaligned = true;
   info.indirect = size_addr;

   TU_CALLX(cmd_buffer->device, tu_dispatch)(cmd_buffer, &info);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdEndRenderPass2(VkCommandBuffer commandBuffer,
                     const VkSubpassEndInfo *pSubpassEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);

   if (TU_DEBUG(DYNAMIC)) {
      vk_common_CmdEndRenderPass2(commandBuffer, pSubpassEndInfo);
      return;
   }

   const VkRenderPassFragmentDensityMapOffsetEndInfoEXT *fdm_offset_info =
      vk_find_struct_const(pSubpassEndInfo->pNext,
                           RENDER_PASS_FRAGMENT_DENSITY_MAP_OFFSET_END_INFO_EXT);
   const VkOffset2D *fdm_offsets =
      (fdm_offset_info && fdm_offset_info->fragmentDensityOffsetCount > 0) ?
      fdm_offset_info->pFragmentDensityOffsets : NULL;

   VkOffset2D test_offsets[MAX_VIEWS];
   if (TU_DEBUG(FDM) && TU_DEBUG(FDM_OFFSET)) {
      for (unsigned i = 0; i < tu_fdm_num_layers(cmd_buffer); i++) {
         test_offsets[i] = { 64, 64 };
      }
      fdm_offsets = test_offsets;
   }

   TU_CALLX(cmd_buffer->device, tu_emit_custom_resolve_end)(cmd_buffer);

   tu_cs_end(&cmd_buffer->draw_cs);
   tu_cs_end(&cmd_buffer->draw_epilogue_cs);
   TU_CALLX(cmd_buffer->device, tu_cmd_render)(cmd_buffer, fdm_offsets);

   cmd_buffer->state.cache.pending_flush_bits |=
      cmd_buffer->state.renderpass_cache.pending_flush_bits;
   TU_CALLX(cmd_buffer->device, tu_subpass_barrier)(cmd_buffer, &cmd_buffer->state.pass->end_barrier, true);

   vk_free(&cmd_buffer->vk.pool->alloc, cmd_buffer->state.attachments);

   tu_reset_render_pass(cmd_buffer);

   cmd_buffer->state.total_renderpasses++;
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdEndRendering2EXT(VkCommandBuffer commandBuffer,
                       const VkRenderingEndInfoEXT *pRenderingEndInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);

   if (cmd_buffer->state.suspending) {
      cmd_buffer->state.suspended_pass.lrz = cmd_buffer->state.lrz;
      cmd_buffer->state.suspended_pass.lrz_write_disabled = cmd_buffer->state.rp.lrz_write_disabled;
      /* Flush LRZ validity and sticky write-disable state across the
       * resuming renderpass, which cannot inherit our CPU-tracked LRZ state.
       */
      TU_CALLX(cmd_buffer->device, tu_lrz_flush_valid_at_suspending_rp_boundary)(cmd_buffer, &cmd_buffer->draw_cs);
   } else {
      TU_CALLX(cmd_buffer->device, tu_emit_custom_resolve_end)(cmd_buffer);
   }

   const VkRenderPassFragmentDensityMapOffsetEndInfoEXT *fdm_offset_info =
      vk_find_struct_const(pRenderingEndInfo,
                           RENDER_PASS_FRAGMENT_DENSITY_MAP_OFFSET_END_INFO_EXT);
   const VkOffset2D *fdm_offsets =
      (fdm_offset_info && fdm_offset_info->fragmentDensityOffsetCount > 0) ?
      fdm_offset_info->pFragmentDensityOffsets : NULL;

   VkOffset2D test_offsets[MAX_VIEWS];
   if (TU_DEBUG(FDM) && TU_DEBUG(FDM_OFFSET)) {
      for (unsigned i = 0; i < tu_fdm_num_layers(cmd_buffer); i++) {
         test_offsets[i] = { 64, 64 };
      }
      fdm_offsets = test_offsets;
   }

   if (!cmd_buffer->state.suspending) {
      tu_cs_end(&cmd_buffer->draw_cs);
      tu_cs_end(&cmd_buffer->draw_epilogue_cs);

      if (cmd_buffer->state.suspend_resume == SR_IN_PRE_CHAIN) {
         tu_save_pre_chain(cmd_buffer);
         cmd_buffer->pre_chain.fdm_offset = !!fdm_offsets;
         if (fdm_offsets) {
            memcpy(cmd_buffer->pre_chain.fdm_offsets,
                   fdm_offsets, sizeof(VkOffset2D) *
                   tu_fdm_num_layers(cmd_buffer));
         }

         /* Even we don't call tu_cmd_render here, renderpass is finished
          * and draw states should be disabled.
          */
         tu_disable_draw_states(cmd_buffer, &cmd_buffer->cs);
      } else {
         TU_CALLX(cmd_buffer->device, tu_cmd_render)(cmd_buffer, fdm_offsets);
      }

      tu_reset_render_pass(cmd_buffer);
   }

   if (cmd_buffer->state.resuming && !cmd_buffer->state.suspending) {
      /* exiting suspend/resume chain */
      switch (cmd_buffer->state.suspend_resume) {
      case SR_IN_CHAIN:
         cmd_buffer->state.suspend_resume = SR_NONE;
         break;
      case SR_IN_PRE_CHAIN:
      case SR_IN_CHAIN_AFTER_PRE_CHAIN:
         cmd_buffer->state.suspend_resume = SR_AFTER_PRE_CHAIN;
         break;
      default:
         UNREACHABLE("suspending render pass not followed by resuming pass");
      }
   }

   if (!cmd_buffer->state.suspending) {
      cmd_buffer->state.total_renderpasses++;
   }

   if (__builtin_expect(cmd_buffer->pons_c1.g2_sec != NULL, 0))   /* PONS v122 C1 */
      pons_c1_g2_after_rp(cmd_buffer);
   if (__builtin_expect(cmd_buffer->pons_c2.armed || cmd_buffer->pons_c2b.armed, 0))
      pons_c2_on_end_rendering(cmd_buffer);   /* PONS v127 C2, v130 C2b */
   if (__builtin_expect(cmd_buffer->pons_c2.g2_sec != NULL, 0))   /* PONS v127 C2 */
      pons_c2_g2_after_rp(cmd_buffer);
   if (__builtin_expect(cmd_buffer->pons_c4.cur_r11, 0))   /* PONS v128 C4 */
      pons_c4_on_end_rendering(cmd_buffer);
   if (__builtin_expect(cmd_buffer->pons_c4.g2_sec != NULL, 0))   /* PONS v128 C4 */
      pons_c4_g2_after_rp(cmd_buffer);
}

void
tu_barrier(struct tu_cmd_buffer *cmd,
           uint32_t dep_count,
           const VkDependencyInfo *dep_infos,
           bool no_sync)
{
   VkPipelineStageFlags2 srcStage = 0;
   VkPipelineStageFlags2 dstStage = 0;
   BITMASK_ENUM(tu_cmd_access_mask) src_flags = 0;
   BITMASK_ENUM(tu_cmd_access_mask) dst_flags = 0;

   /* Inside a renderpass, we don't know yet whether we'll be using sysmem
    * so we have to use the sysmem flushes.
    */
   bool gmem = cmd->state.ccu_state == TU_CMD_CCU_GMEM &&
      !cmd->state.pass;

   for (uint32_t dep_idx = 0; dep_idx < dep_count; dep_idx++) {
      const VkDependencyInfo *dep_info = &dep_infos[dep_idx];

      for (uint32_t i = 0; i < dep_info->memoryBarrierCount; i++) {
         const VkMemoryBarrier2 *barrier = &dep_info->pMemoryBarriers[i];
         VkPipelineStageFlags2 sanitized_src_stage =
            sanitize_src_stage(barrier->srcStageMask);
         VkPipelineStageFlags2 sanitized_dst_stage =
            sanitize_dst_stage(barrier->dstStageMask);

         VkAccessFlags3KHR src_access_mask2 = 0, dst_access_mask2 = 0;
         const VkMemoryBarrierAccessFlags3KHR *access3 =
            vk_find_struct_const(barrier->pNext, MEMORY_BARRIER_ACCESS_FLAGS_3_KHR);
         if (access3) {
            src_access_mask2 = access3->srcAccessMask3;
            dst_access_mask2 = access3->dstAccessMask3;
         }

         int cb_mode = cmd->state.pass ? 0 : pons_cs_copy_buf_mode();
         int src_tmode = 0;
         if (cb_mode >= 3)
            src_tmode = cmd->state.transfer_ccu_dirty ? 0 : (cmd->state.cs_buf_uche_dirty ? 1 : 2);
         else if (cb_mode >= 1 && !cmd->state.transfer_ccu_dirty)
            src_tmode = 1;
         int dst_tmode = (cb_mode >= 1) ? 1 : 0;
         if (dst_tmode == 1 && (barrier->dstAccessMask & (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)))
            cmd->state.pending_r2d_inval = true;
         src_flags |= vk2tu_access(barrier->srcAccessMask, src_access_mask2,
                                   sanitized_src_stage, false, gmem,
                                   tu_device_has_sparse_aliasing(cmd->device),
                                   src_tmode);
         dst_flags |= vk2tu_access(barrier->dstAccessMask, dst_access_mask2,
                                   sanitized_dst_stage, false, gmem,
                                   tu_device_has_sparse_aliasing(cmd->device),
                                   dst_tmode);
         srcStage |= sanitized_src_stage;
         dstStage |= sanitized_dst_stage;
      }

      for (uint32_t i = 0; i < dep_info->bufferMemoryBarrierCount; i++) {
         const VkBufferMemoryBarrier2 *barrier =
            &dep_info->pBufferMemoryBarriers[i];
         VK_FROM_HANDLE(tu_buffer, buffer, barrier->buffer);
         bool sparse_aliasing =
            buffer->vk.create_flags & VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
         VkPipelineStageFlags2 sanitized_src_stage =
            sanitize_src_stage(barrier->srcStageMask);
         VkPipelineStageFlags2 sanitized_dst_stage =
            sanitize_dst_stage(barrier->dstStageMask);

         VkAccessFlags3KHR src_access_mask2 = 0, dst_access_mask2 = 0;
         const VkMemoryBarrierAccessFlags3KHR *access3 =
            vk_find_struct_const(barrier->pNext, MEMORY_BARRIER_ACCESS_FLAGS_3_KHR);
         if (access3) {
            src_access_mask2 = access3->srcAccessMask3;
            dst_access_mask2 = access3->dstAccessMask3;
         }

         int cb_mode = cmd->state.pass ? 0 : pons_cs_copy_buf_mode();
         int src_tmode = 0;
         if (cb_mode >= 3)
            src_tmode = cmd->state.buf_transfer_ccu_dirty ? 0 : (cmd->state.cs_buf_uche_dirty ? 1 : 2);
         else if (cb_mode >= 1 && !cmd->state.buf_transfer_ccu_dirty)
            src_tmode = 1;
         int dst_tmode = (cb_mode >= 1) ? 1 : 0;
         if (dst_tmode == 1 && (barrier->dstAccessMask & (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)))
            cmd->state.pending_r2d_inval = true;
         src_flags |= vk2tu_access(barrier->srcAccessMask, src_access_mask2,
                                   sanitized_src_stage, false, gmem,
                                   sparse_aliasing, src_tmode);
         dst_flags |= vk2tu_access(barrier->dstAccessMask, dst_access_mask2,
                                   sanitized_dst_stage, false, gmem,
                                   sparse_aliasing, dst_tmode);
         srcStage |= sanitized_src_stage;
         dstStage |= sanitized_dst_stage;
      }

      for (uint32_t i = 0; i < dep_info->imageMemoryBarrierCount; i++) {
         const VkImageMemoryBarrier2 *barrier =
            &dep_info->pImageMemoryBarriers[i];
         VK_FROM_HANDLE(tu_image, image, barrier->image);

         VkImageLayout old_layout = barrier->oldLayout;

         bool sparse_aliasing =
            image->vk.create_flags & VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
         static int s_no_undef_incoh = -1;
         if (__builtin_expect(s_no_undef_incoh < 0, 0)) {
            const char *uv = getenv("TU_NO_UNDEF_INCOH");
            s_no_undef_incoh = (uv && uv[0] == '1') ? 1 : 0;
         }
         if (!s_no_undef_incoh &&
             (old_layout == VK_IMAGE_LAYOUT_UNDEFINED ||
              old_layout == VK_IMAGE_LAYOUT_ZERO_INITIALIZED_EXT)) {
            /* The underlying memory for this image may have been used earlier
             * within the same queue submission for a different image, which
             * means that there may be old, stale cache entries which are in the
             * "wrong" location, which could cause problems later after writing
             * to the image. We don't want these entries being flushed later and
             * overwriting the actual image, so we need to flush the CCU.
             */
            if (vk_format_is_depth_or_stencil(image->vk.format)) {
               src_flags |= TU_ACCESS_CCU_DEPTH_INCOHERENT_WRITE;
            } else {
               src_flags |= TU_ACCESS_CCU_COLOR_INCOHERENT_WRITE;
            }
         }
         VkPipelineStageFlags2 sanitized_src_stage =
            sanitize_src_stage(barrier->srcStageMask);
         VkPipelineStageFlags2 sanitized_dst_stage =
            sanitize_dst_stage(barrier->dstStageMask);

         VkAccessFlags3KHR src_access_mask2 = 0, dst_access_mask2 = 0;
         const VkMemoryBarrierAccessFlags3KHR *access3 =
            vk_find_struct_const(barrier->pNext, MEMORY_BARRIER_ACCESS_FLAGS_3_KHR);
         if (access3) {
            src_access_mask2 = access3->srcAccessMask3;
            dst_access_mask2 = access3->dstAccessMask3;
         }

         int cb_mode = cmd->state.pass ? 0 : pons_cs_copy_buf_mode();
         int src_tmode = 0;
         if (cb_mode >= 3)
            src_tmode = cmd->state.transfer_ccu_dirty ? 0 : 2;
         else if (cb_mode >= 2 && !cmd->state.transfer_ccu_dirty)
            src_tmode = 1;
         int dst_tmode = (cb_mode >= 2) ? 1 : 0;
         if (dst_tmode == 1 && (barrier->dstAccessMask & (VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT)))
            cmd->state.pending_r2d_inval = true;
         src_flags |= vk2tu_access(barrier->srcAccessMask, src_access_mask2,
                                   sanitized_src_stage, true, gmem,
                                   sparse_aliasing, src_tmode);
         dst_flags |= vk2tu_access(barrier->dstAccessMask, dst_access_mask2,
                                   sanitized_dst_stage, true, gmem,
                                   sparse_aliasing, dst_tmode);
         srcStage |= sanitized_src_stage;
         dstStage |= sanitized_dst_stage;
      }
   }

   bool by_region = false;
   if (cmd->state.pass) {
      const VkPipelineStageFlags2 framebuffer_space_stages =
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
         VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
         VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT |
         VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

      /* We cannot have non-by-region "fb-space to fb-space" barriers.
       *
       * From the Vulkan 1.2.185 spec, section 7.6.1 "Subpass Self-dependency":
       *
       *    If the source and destination stage masks both include
       *    framebuffer-space stages, then dependencyFlags must include
       *    VK_DEPENDENCY_BY_REGION_BIT.
       *    [...]
       *    Each of the synchronization scopes and access scopes of a
       *    vkCmdPipelineBarrier2 or vkCmdPipelineBarrier command inside
       *    a render pass instance must be a subset of the scopes of one of
       *    the self-dependencies for the current subpass.
       *
       *    If the self-dependency has VK_DEPENDENCY_BY_REGION_BIT or
       *    VK_DEPENDENCY_VIEW_LOCAL_BIT set, then so must the pipeline barrier.
       *
       * By-region barriers are ok for gmem. All other barriers would involve
       * vtx stages which are NOT ok for gmem rendering.
       * See dep_invalid_for_gmem().
       */
      if ((srcStage & ~framebuffer_space_stages) ||
          (dstStage & ~framebuffer_space_stages)) {
         cmd->state.rp.disable_gmem = true;
         cmd->state.rp.force_render_mode_reason = "Non-framebuffer-space barrier";
         by_region = false;
      } else {
         by_region = true;
      }
   }

   struct tu_cache_state *cache =
      cmd->state.pass ? &cmd->state.renderpass_cache : &cmd->state.cache;

   /* Assume that pipeline barriers outside of the renderpass that use
    * INPUT_ATTACHMENT_READ_BIT refer to read-only input attachments.
    */
   if (!cmd->state.pass && (dst_flags & TU_ACCESS_UCHE_READ_GMEM)) {
      if (tu_device_has_sparse_aliasing(cmd->device))
         dst_flags |= TU_ACCESS_UCHE_INCOHERENT_READ;
      else
         dst_flags |= TU_ACCESS_UCHE_READ;
   }

   /* a750 has a HW bug where writing a UBWC compressed image with a compute
    * shader followed by reading it as a texture (or readonly image) requires
    * a CACHE_CLEAN event. Some notes about this bug:
    * - It only happens after a blit happens.
    * - It's fast-clear related, it happens when the image is fast cleared
    *   before the write and the value read is (incorrectly) the fast clear
    *   color.
    * - CACHE_FLUSH is supposed to be the same as CACHE_CLEAN +
    *   CACHE_INVALIDATE, but it doesn't work whereas CACHE_CLEAN +
    *   CACHE_INVALIDATE does.
    *
    * The srcAccess can be replaced by a OpMemoryBarrier(MakeAvailable), so
    * we can't use that to insert the flush. Instead we use the shader source
    * stage.
    */
   static int s_no_ubwc_q = -1;
   if (__builtin_expect(s_no_ubwc_q < 0, 0)) {
      const char *qv = getenv("TU_NO_UBWC_QUIRK");
      s_no_ubwc_q = (qv && qv[0] == '1') ? 1 : 0;
   }
   if (cmd->device->physical_device->info->props.ubwc_coherency_quirk &&
       !(s_no_ubwc_q && cmd->device->physical_device->info->chip >= 8) &&
       (srcStage &
        (VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT |
         VK_PIPELINE_STAGE_2_TESSELLATION_CONTROL_SHADER_BIT |
         VK_PIPELINE_STAGE_2_TESSELLATION_EVALUATION_SHADER_BIT |
         VK_PIPELINE_STAGE_2_GEOMETRY_SHADER_BIT |
         VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
         VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT |
         VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))) {
      cache->flush_bits |= TU_CMD_FLAG_CACHE_CLEAN;
      cache->pending_flush_bits &= ~TU_CMD_FLAG_CACHE_CLEAN;
   }

   if (cmd->state.pass && (dst_flags & TU_ACCESS_UCHE_READ_GMEM))
      cmd->state.rp.input_attachment_read_barrier = true;

   TU_CALLX(cmd->device, tu_flush_for_access)(cache, src_flags, dst_flags);

   if (!no_sync) {
      enum tu_stage src_stage = vk2tu_src_stage(cmd->device, srcStage);
      enum tu_stage dst_stage = vk2tu_dst_stage(cmd->device, dstStage);
      TU_CALLX(cmd->device, tu_flush_for_stage)(cache, src_stage, dst_stage,
                                                by_region);
      pons_bt_record(srcStage, dstStage, (uint32_t)src_flags, (uint32_t)dst_flags, (uint32_t)cache->flush_bits, cmd->state.pass != NULL, gmem);
   }
   /* PONS v135: mirror LPAC-relevant barrier flushes so bypassed GFX ops on cmd->cs
    * cannot steal cache flushes needed by subsequent LPAC dispatches. */
   if (pons_lpac_v2() && cmd->lpac_active && !cmd->lpac_sealed && !cmd->state.pass) {
      const BITMASK_ENUM(tu_cmd_flush_bits) lpac_mask =
         TU_CMD_FLAG_CACHE_CLEAN | TU_CMD_FLAG_CACHE_INVALIDATE |
         TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE |
         TU_CMD_FLAG_WAIT_FOR_IDLE | TU_CMD_FLAG_WAIT_FOR_ME |
         TU_CMD_FLAG_WAIT_MEM_WRITES | TU_CMD_FLAG_CCHE_INVALIDATE;
      cmd->lpac_flush_bits |= cache->flush_bits & lpac_mask;
   }
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd_buffer, commandBuffer);

   if (__builtin_expect(pons_lpac_log_enabled() || (cmd_buffer->pons_c1.armed && !cmd_buffer->pons_c1.decided) ||
                        (cmd_buffer->pons_c2.armed && !cmd_buffer->pons_c2.decided), 0))   /* PONS v127 C2 */
      pons_lpac_trace(cmd_buffer, pons_barrier_tag(pDependencyInfo));
   tu_barrier(cmd_buffer, 1, pDependencyInfo, false);
}

template <chip CHIP>
void
tu_write_event(struct tu_cmd_buffer *cmd, struct tu_event *event,
               VkPipelineStageFlags2 stageMask, unsigned value)
{
   struct tu_cs *cs = &cmd->cs;

   /* vkCmdSetEvent/vkCmdResetEvent cannot be called inside a render pass */
   assert(!cmd->state.pass);

   tu_emit_cache_flush<CHIP>(cmd);

   /* Flags that only require a top-of-pipe event. DrawIndirect parameters are
    * read by the CP, so the draw indirect stage counts as top-of-pipe too.
    */
   VkPipelineStageFlags2 top_of_pipe_flags =
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;

   if (!(stageMask & ~top_of_pipe_flags)) {
      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
      tu_cs_emit_qw(cs, event->bo.iova); /* ADDR_LO/HI */
      tu_cs_emit(cs, value);
   } else {
      /* Use a RB_DONE_TS event to wait for everything to complete. */
      if (CHIP == A6XX) {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(RB_DONE_TS));
      } else {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE7_0(.event = RB_DONE_TS,
                                          .write_src = EV_WRITE_USER_32B,
                                          .write_dst = EV_DST_RAM,
                                          .write_enabled = true).value);
      }

      tu_cs_emit_qw(cs, event->bo.iova);
      tu_cs_emit(cs, value);
   }
}
TU_GENX(tu_write_event);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdBeginConditionalRenderingEXT(VkCommandBuffer commandBuffer,
                                   const VkConditionalRenderingBeginInfoEXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "CondRender"); pons_lpac_trace(cmd, __func__);

   cmd->state.predication_active = true;

   /* Conditional rendering inside a renderpass predicates only some of its draws,
    * which hangs hw binning with some a630_sqe.fw versions (see predicated_binning_quirk).
    * XFB and primitives-generated queries require hw binning, and gmem rendering without
    * binning almost never makes sense anyway.
    */
   if (cmd->state.pass && cmd->device->physical_device->info->props.predicated_binning_quirk &&
       !cmd->state.rp.disable_gmem) {
      cmd->state.rp.disable_gmem = true;
      cmd->state.rp.force_render_mode_reason = "Conditional rendering inside a renderpass with buggy a630_sqe.fw";
   }

   struct tu_cs *cs = cmd->state.pass ? &cmd->draw_cs : &cmd->cs;

   /* Wait for any writes to the predicate to land */
   if (cmd->state.pass)
      tu_emit_cache_flush_renderpass<CHIP>(cmd);
   else
      tu_emit_cache_flush<CHIP>(cmd);

   VK_FROM_HANDLE(tu_buffer, buf, pConditionalRenderingBegin->buffer);
   uint64_t iova = vk_buffer_address(&buf->vk, pConditionalRenderingBegin->offset);

   /* qcom doesn't support 32-bit reference values, only 64-bit, but Vulkan
    * mandates 32-bit comparisons. Our workaround is to copy the the reference
    * value to the low 32-bits of a location where the high 32 bits are known
    * to be 0 and then compare that.
    *
    * BR and BV use separate predicate values so that setting the predicate
    * doesn't have to be synchronized between them.
    */
   if (CHIP >= A7XX) {
      if (!cmd->state.pass) {
         tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
         tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH));
      }
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             CP_COND_REG_EXEC_0_BR);
   }

   tu_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 5);
   tu_cs_emit(cs, 0);
   tu_cs_emit_qw(cs, global_iova(cmd, predicate));
   tu_cs_emit_qw(cs, iova);

   if (CHIP >= A7XX) {
      tu_cond_exec_end(cs);
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             CP_COND_REG_EXEC_0_BV);
      tu_cs_emit_pkt7(cs, CP_MEM_TO_MEM, 5);
      tu_cs_emit(cs, 0);
      tu_cs_emit_qw(cs, global_iova(cmd, bv_predicate));
      tu_cs_emit_qw(cs, iova);
      tu_cond_exec_end(cs);
   }

   tu_cs_emit_pkt7(cs, CP_WAIT_MEM_WRITES, 0);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);

   tu_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 1);

   bool inv = pConditionalRenderingBegin->flags & VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;

   if (CHIP >= A7XX) {
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             CP_COND_REG_EXEC_0_BR);
   }
   tu_cs_emit_pkt7(cs, CP_SET_DRAW_PREDICATE, 3);
   tu_cs_emit(cs, CP_SET_DRAW_PREDICATE_0_SRC(PRED_SRC_MEM) |
                  CP_SET_DRAW_PREDICATE_0_TEST(inv ? EQ_0_PASS : NE_0_PASS));
   tu_cs_emit_qw(cs, global_iova(cmd, predicate));

   if (CHIP >= A7XX) {
      tu_cond_exec_end(cs);
      tu_cond_exec_start(cs, CP_COND_REG_EXEC_0_MODE(THREAD_MODE) |
                             CP_COND_REG_EXEC_0_BV);
      tu_cs_emit_pkt7(cs, CP_SET_DRAW_PREDICATE, 3);
      tu_cs_emit(cs, CP_SET_DRAW_PREDICATE_0_SRC(PRED_SRC_MEM) |
                     CP_SET_DRAW_PREDICATE_0_TEST(inv ? EQ_0_PASS : NE_0_PASS));
      tu_cs_emit_qw(cs, global_iova(cmd, bv_predicate));
      tu_cond_exec_end(cs);
   }

   /* Restore original BR thread after setting BOTH */
   if (CHIP >= A7XX && !cmd->state.pass) {
      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }
}
TU_GENX(tu_CmdBeginConditionalRenderingEXT);

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   cmd->state.predication_active = false;

   struct tu_cs *cs = cmd->state.pass ? &cmd->draw_cs : &cmd->cs;

   if (CHIP >= A7XX && !cmd->state.pass) {
      tu_cs_emit_pkt7(cs, CP_THREAD_CONTROL, 1);
      tu_cs_emit(cs, CP_THREAD_CONTROL_0_THREAD(CP_SET_THREAD_BOTH));
   }

   tu_cs_emit_pkt7(cs, CP_DRAW_PRED_ENABLE_GLOBAL, 1);
   tu_cs_emit(cs, 0);

   if (CHIP >= A7XX && !cmd->state.pass) {
      tu7_set_thread_br_patchpoint(cmd, cs, false);
   }
}
TU_GENX(tu_CmdEndConditionalRenderingEXT);

template <chip CHIP>
void
tu_CmdWriteBufferMarker2AMD(VkCommandBuffer commandBuffer,
                            VkPipelineStageFlagBits2 pipelineStage,
                            VkBuffer dstBuffer,
                            VkDeviceSize dstOffset,
                            uint32_t marker)
{
   /* Almost the same as tu_write_event, but also allowed in renderpass */
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "WriteBufMarker"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_buf_write = true;
   VK_FROM_HANDLE(tu_buffer, buffer, dstBuffer);

   uint64_t va = vk_buffer_address(&buffer->vk, dstOffset);

   struct tu_cs *cs = cmd->state.pass ? &cmd->draw_cs : &cmd->cs;
   struct tu_cache_state *cache =
      cmd->state.pass ? &cmd->state.renderpass_cache : &cmd->state.cache;

   /* From the Vulkan 1.2.203 spec:
    *
    *    The access scope for buffer marker writes falls under
    *    the VK_ACCESS_TRANSFER_WRITE_BIT, and the pipeline stages for
    *    identifying the synchronization scope must include both pipelineStage
    *    and VK_PIPELINE_STAGE_TRANSFER_BIT.
    *
    * Transfer operations use CCU however here we write via CP.
    * Flush CCU in order to make the results of previous transfer
    * operation visible to CP.
    */
   tu_flush_for_access<CHIP>(cache, TU_ACCESS_NONE, TU_ACCESS_SYSMEM_WRITE);

   /* Flags that only require a top-of-pipe event. DrawIndirect parameters are
    * read by the CP, so the draw indirect stage counts as top-of-pipe too.
    */
   VkPipelineStageFlags2 top_of_pipe_flags =
      VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;

   bool is_top_of_pipe = !(pipelineStage & ~top_of_pipe_flags);

   /* We have to WFI only if we flushed CCU here and are using CP_MEM_WRITE.
    * Otherwise:
    * - We do CP_EVENT_WRITE(RB_DONE_TS) which should wait for flushes;
    * - There was a barrier to synchronize other writes with WriteBufferMarkerAMD
    *   and they had to include our pipelineStage which forces the WFI.
    */
   if (cache->flush_bits && is_top_of_pipe) {
      cache->flush_bits |= TU_CMD_FLAG_WAIT_FOR_IDLE;
   }

   if (cmd->state.pass) {
      tu_emit_cache_flush_renderpass<CHIP>(cmd);
   } else {
      tu_emit_cache_flush<CHIP>(cmd);
   }

   if (is_top_of_pipe) {
      tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
      tu_cs_emit_qw(cs, va); /* ADDR_LO/HI */
      tu_cs_emit(cs, marker);
   } else {
      /* Use a RB_DONE_TS event to wait for everything to complete. */
      if (CHIP == A6XX) {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE_0_EVENT(RB_DONE_TS));
      } else {
         tu_cs_emit_pkt7(cs, CP_EVENT_WRITE7, 4);
         tu_cs_emit(cs, CP_EVENT_WRITE7_0(.event = RB_DONE_TS,
                                          .write_src = EV_WRITE_USER_32B,
                                          .write_dst = EV_DST_RAM,
                                          .write_enabled = true).value);
      }
      tu_cs_emit_qw(cs, va);
      tu_cs_emit(cs, marker);
   }

   /* Make sure the result of this write is visible to others. */
   tu_flush_for_access<CHIP>(cache, TU_ACCESS_CP_WRITE, TU_ACCESS_NONE);
}
TU_GENX(tu_CmdWriteBufferMarker2AMD);

void
tu_write_buffer_cp(VkCommandBuffer commandBuffer,
                   VkDeviceAddress addr,
                   void *data, uint32_t size)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   TU_CALLX(cmd->device, tu_emit_cache_flush)(cmd);

   struct tu_cs *cs = &cmd->cs;

   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 2 + size / 4);
   tu_cs_emit_qw(cs, addr);
   tu_cs_emit_array(cs, static_cast<uint32_t *>(data), size / 4);
}

void
tu_flush_buffer_write_cp(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);

   struct tu_cache_state *cache = &cmd->state.cache;
   TU_CALLX(cmd->device, tu_flush_for_access)(cache, TU_ACCESS_CP_WRITE,
                                              static_cast<enum tu_cmd_access_mask>(0));
}

/* ==== PONS v122 C1: G2 check (TU_FUSE_CAS=9) ===============================
 * The real frame keeps the original path (CAS dispatch + original tonemap).
 * Every TU_FUSE_CAS_G2_EVERY tonemap passes (default 30), right after the
 * tonemap pass, the same secondary is executed twice more into two linear,
 * host-visible RGBA8 scratch images: once with the ORIG region, once with the
 * FUSED region (variant TU_FUSE_CAS_G2_VARIANT, default 2).  When the GPU
 * has written a marker, the CPU compares both images byte-exactly at the next
 * CAS dispatch and prints one line.  (The comparison runs on the CPU instead of
 * a compute pass: no extra internal pipeline, same result.)
 * PONS v126: each line names the layout kind and (set, desc) of u0 of the
 * sampled secondary; the first TU_FUSE_CAS_G2_FIRST (3) passes of every new
 * (layout, set, desc) are sampled regardless of the period.
 */
static struct {
   std::mutex mtx;
   bool ready, init_failed;
   uint32_t W, H;
   VkImage img[2];
   VkDeviceMemory mem[2];
   VkImageView view[2];
   uint8_t *map[2];
   VkDeviceSize off[2], pitch[2];
   struct tu_bo *done_bo;
   uint32_t pending, next_id, every, since;
   uint64_t pending_age;
   uint64_t samples, bad_samples;
   struct tu_device *dev;
   /* PONS v126: per key (layout kind << 24 | set << 16 | desc) stats; the
    * first TU_FUSE_CAS_G2_FIRST (3) passes of each new key are sampled
    * regardless of the period, so a short-lived GPL fast-link variant is
    * checked too */
   uint32_t first, nkeys, pending_key, pending_k;
   uint32_t keys[8], key_taken[8], key_samples[8], key_bad[8];
} s_g2;

static bool
pons_c1_g2_want(uint32_t *sample, uint32_t key)
{
   std::lock_guard<std::mutex> g(s_g2.mtx);
   if (!s_g2.every) {
      const char *e = getenv("TU_FUSE_CAS_G2_EVERY");
      int v = e ? atoi(e) : 30;
      s_g2.every = v > 0 ? (uint32_t) v : 30;
      s_g2.since = s_g2.every;   /* first eligible pass is sampled */
      const char *f = getenv("TU_FUSE_CAS_G2_FIRST");
      int n = f ? atoi(f) : 3;
      s_g2.first = n > 0 ? (uint32_t) n : 0;
   }
   if (s_g2.init_failed)
      return false;
   if (s_g2.pending) {
      if (++s_g2.pending_age > 600) {   /* never submitted? give up on it */
         fprintf(stderr, "[TU_FUSE_CAS G2] sample %u never completed, dropped\n",
                 s_g2.pending);
         s_g2.pending = 0;
      }
      return false;
   }
   uint32_t k = 0;
   while (k < s_g2.nkeys && s_g2.keys[k] != key)
      k++;
   if (k == s_g2.nkeys && k < ARRAY_SIZE(s_g2.keys)) {
      s_g2.keys[k] = key;
      s_g2.nkeys++;
   }
   const bool known = k < s_g2.nkeys;
   const bool first = known && s_g2.key_taken[k] < s_g2.first;
   if (++s_g2.since < s_g2.every && !first)
      return false;
   s_g2.since = 0;
   if (known)
      s_g2.key_taken[k]++;
   s_g2.pending_key = key;
   s_g2.pending_k = known ? k : UINT32_MAX;
   s_g2.pending = ++s_g2.next_id;
   s_g2.pending_age = 0;
   *sample = s_g2.pending;
   return true;
}

/* PONS v127: a linear, host-visible (cached when possible), mapped 2D
 * colour scratch image + view; shared by the C1 and C2 G2 checks. */
static bool
pons_fuse_scratch_image(struct tu_device *dev, uint32_t W, uint32_t H, VkFormat fmt,
                        VkImage *img, VkDeviceMemory *mem, VkImageView *view,
                        uint8_t **map, VkDeviceSize *off, VkDeviceSize *pitch)
{
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkImageCreateInfo ci = {};
   ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
   ci.imageType = VK_IMAGE_TYPE_2D;
   ci.format = fmt;
   ci.extent = { W, H, 1 };
   ci.mipLevels = 1;
   ci.arrayLayers = 1;
   ci.samples = VK_SAMPLE_COUNT_1_BIT;
   ci.tiling = VK_IMAGE_TILING_LINEAR;
   ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
   ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   if (d->CreateImage(dh, &ci, NULL, img) != VK_SUCCESS)
      return false;
   VkMemoryRequirements mr;
   d->GetImageMemoryRequirements(dh, *img, &mr);
   int type = -1;
   for (uint32_t i = 0; i < dev->physical_device->memory.type_count; i++) {
      if (!(mr.memoryTypeBits & (1u << i)))
         continue;
      VkMemoryPropertyFlags f = dev->physical_device->memory.types[i];
      if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         continue;
      if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
         type = (int) i;
         break;
      }
      if (type < 0)
         type = (int) i;
   }
   if (type < 0)
      return false;
   VkMemoryAllocateInfo ai = {};
   ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
   ai.allocationSize = mr.size;
   ai.memoryTypeIndex = (uint32_t) type;
   if (d->AllocateMemory(dh, &ai, NULL, mem) != VK_SUCCESS)
      return false;
   if (d->BindImageMemory(dh, *img, *mem, 0) != VK_SUCCESS)
      return false;
   void *p = NULL;
   if (d->MapMemory(dh, *mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p)
      return false;
   *map = (uint8_t *) p;
   VkImageSubresource sub = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
   VkSubresourceLayout lay;
   d->GetImageSubresourceLayout(dh, *img, &sub, &lay);
   *off = lay.offset;
   *pitch = lay.rowPitch;
   VkImageViewCreateInfo vi = {};
   vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
   vi.image = *img;
   vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
   vi.format = fmt;
   vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   return d->CreateImageView(dh, &vi, NULL, view) == VK_SUCCESS;
}

/* s_g2.mtx held */
static bool
pons_c1_g2_init_locked(struct tu_device *dev, uint32_t W, uint32_t H)
{
   if (s_g2.ready)
      return s_g2.W == W && s_g2.H == H;
   if (s_g2.init_failed)
      return false;
   s_g2.init_failed = true;   /* until proven otherwise */
   for (unsigned k = 0; k < 2; k++) {
      if (!pons_fuse_scratch_image(dev, W, H, VK_FORMAT_R8G8B8A8_UNORM, &s_g2.img[k],
                                   &s_g2.mem[k], &s_g2.view[k], &s_g2.map[k],
                                   &s_g2.off[k], &s_g2.pitch[k]))
         return false;
   }
   if (tu_bo_init_new(dev, NULL, &s_g2.done_bo, 4096, TU_BO_ALLOC_NO_FLAGS,
                      "pons_c1_g2") != VK_SUCCESS)
      return false;
   if (tu_bo_map(dev, s_g2.done_bo, NULL) != VK_SUCCESS)
      return false;
   *(volatile uint32_t *) s_g2.done_bo->map = 0;
   s_g2.W = W;
   s_g2.H = H;
   s_g2.dev = dev;
   s_g2.ready = true;
   s_g2.init_failed = false;
   fprintf(stderr, "[TU_FUSE_CAS G2] scratch images %ux%u ready (pitch %llu)\n",
           W, H, (unsigned long long) s_g2.pitch[0]);
   return true;
}

static void
pons_c1_g2_poll(struct tu_device *dev)
{
   std::lock_guard<std::mutex> g(s_g2.mtx);
   if (!s_g2.pending || !s_g2.ready || s_g2.dev != dev)
      return;
   uint32_t done = *(volatile uint32_t *) s_g2.done_bo->map;
   if (done != s_g2.pending)
      return;
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkMappedMemoryRange r[2] = {};
   for (unsigned k = 0; k < 2; k++) {
      r[k].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      r[k].memory = s_g2.mem[k];
      r[k].size = VK_WHOLE_SIZE;
   }
   d->InvalidateMappedMemoryRanges(dh, 2, r);
   const uint32_t W = s_g2.W, H = s_g2.H;
   uint64_t bad = 0, nonzero = 0;
   uint32_t maxd = 0, fo = 0, ff = 0;
   int fx = -1, fy = -1;
   for (uint32_t y = 0; y < H; y++) {
      const uint32_t *a = (const uint32_t *) (s_g2.map[0] + s_g2.off[0] + y * s_g2.pitch[0]);
      const uint32_t *b = (const uint32_t *) (s_g2.map[1] + s_g2.off[1] + y * s_g2.pitch[1]);
      if ((y & 7) == 0) {
         for (uint32_t x = 0; x < W; x += 8)
            nonzero += a[x] != 0;
      }
      if (!memcmp(a, b, W * 4))
         continue;
      for (uint32_t x = 0; x < W; x++) {
         if (a[x] == b[x])
            continue;
         if (!bad) {
            fx = (int) x;
            fy = (int) y;
            fo = a[x];
            ff = b[x];
         }
         bad++;
         for (unsigned c = 0; c < 4; c++) {
            int da = (int) ((a[x] >> (8 * c)) & 0xff) - (int) ((b[x] >> (8 * c)) & 0xff);
            uint32_t ad = (uint32_t) (da < 0 ? -da : da);
            if (ad > maxd)
               maxd = ad;
         }
      }
   }
   s_g2.samples++;
   if (bad)
      s_g2.bad_samples++;
   uint32_t ks = 0, kb = 0;
   if (s_g2.pending_k < s_g2.nkeys) {
      if (bad)
         s_g2.key_bad[s_g2.pending_k]++;
      ks = ++s_g2.key_samples[s_g2.pending_k];
      kb = s_g2.key_bad[s_g2.pending_k];
   }
   const uint32_t key = s_g2.pending_key;
   fprintf(stderr, "[TU_FUSE_CAS G2] sample=%u variant=%d layout=%s set=%u desc=%u "
           "mismatched_px=%llu/%llu "
           "max_channel_diff=%u first=(%d,%d) orig=%08x fused=%08x "
           "orig_nonzero_1of64=%llu | key_samples=%u key_bad=%u samples=%llu "
           "bad_samples=%llu %s\n",
           s_g2.pending, pons_c1_variant_wanted(),
           (key >> 24) ? "independent" : "merged", (key >> 16) & 0xffu, key & 0xffffu,
           (unsigned long long) bad,
           (unsigned long long) W * H, maxd, fx, fy, fo, ff,
           (unsigned long long) nonzero, ks, kb, (unsigned long long) s_g2.samples,
           (unsigned long long) s_g2.bad_samples, bad ? "MISMATCH" : "EXACT");
   s_g2.pending = 0;
}

template <chip CHIP>
static void
pons_c1_g2_after_rp_impl(struct tu_cmd_buffer *cmd)
{
   struct tu_cmd_buffer *sec = cmd->pons_c1.g2_sec;
   const uint32_t sample = cmd->pons_c1.g2_sample;
   const uint32_t W = cmd->pons_c1.W, H = cmd->pons_c1.H;
   cmd->pons_c1.g2_sec = NULL;
   VkImageView views[2];
   uint64_t done_iova;
   {
      std::lock_guard<std::mutex> g(s_g2.mtx);
      if (!pons_c1_g2_init_locked(cmd->device, W, H)) {
         fprintf(stderr, "[TU_FUSE_CAS G2] scratch image setup failed, G2 disabled\n");
         s_g2.init_failed = true;
         s_g2.pending = 0;
         return;
      }
      views[0] = s_g2.view[0];
      views[1] = s_g2.view[1];
      done_iova = s_g2.done_bo->iova;
   }
   VkCommandBuffer h = tu_cmd_buffer_to_handle(cmd);
   VkCommandBuffer sh = tu_cmd_buffer_to_handle(sec);
   for (unsigned k = 0; k < 2; k++) {
      VkRenderingAttachmentInfo att = {};
      att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      att.imageView = views[k];
      att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      att.resolveMode = VK_RESOLVE_MODE_NONE;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      VkRenderingInfo ri = {};
      ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
      ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      ri.renderArea = { { 0, 0 }, { W, H } };
      ri.layerCount = 1;
      ri.colorAttachmentCount = 1;
      ri.pColorAttachments = &att;
      cmd->pons_c1.force = k == 0 ? 1 : 2;
      tu_CmdBeginRendering<CHIP>(h, &ri);
      tu_CmdExecuteCommands(h, 1, &sh);
      tu_CmdEndRendering2EXT(h, NULL);
   }
   cmd->pons_c1.force = 0;

   VkMemoryBarrier2 mb = {};
   mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
   mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   VkDependencyInfo di = {};
   di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
   di.memoryBarrierCount = 1;
   di.pMemoryBarriers = &mb;
   tu_CmdPipelineBarrier2(h, &di);
   tu_emit_cache_flush<CHIP>(cmd);
   struct tu_cs *cs = &cmd->cs;
   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   tu_cs_emit_qw(cs, done_iova);
   tu_cs_emit(cs, sample);
}

void
pons_c1_g2_after_rp(struct tu_cmd_buffer *cmd)
{
   TU_CALLX(cmd->device, pons_c1_g2_after_rp_impl)(cmd);
}
/* ==== end PONS v122 C1 (G2) =============================================== */
#include "util/format_r11g11b10f.h"   /* PONS v127 C2 G2: uf11/uf10 decode */

/* ==== PONS v127 C2: G2 check (TU_FUSE_BLOOM=9) =============================
 * The real frame keeps the original path (producer draw + original
 * consumer).  Every TU_FUSE_BLOOM_G2_EVERY consumer passes (default 30; the
 * first TU_FUSE_BLOOM_G2_FIRST (3) passes of every new (layout, set, desc)
 * always), right after the consumer pass, its secondary is executed again
 * into linear, host-visible B10G11R11 scratch images: ORIG -> A, FUSED -> B
 * and, when built (TU_FUSE_BLOOM_G2_PROBE, default 1), PROBE -> D.  At the
 * next producer the CPU compares A and B byte-exactly (end to end: inline
 * bloom + quantiser + composite + RB) and decodes D: per channel 0 when the
 * emulated B10G11R11 value equals the texel the RB wrote for the producer,
 * else the signed ulp distance (quantiser + producer slice only).  PONS
 * v127d: D also says, per channel, whether the other rounding direction
 * (rb ^ 1) would give the texel (alt_px / alt_bad), and a sample whose ORIG
 * render is all zero is EMPTY (no evidence; not counted).
 */
static struct {
   std::mutex mtx;
   bool ready, init_failed, pending_probe;
   bool pending_mb;                 /* PONS v130 C2b: an MB sample (orig vs bloom+MB) */
   uint32_t W, H;
   VkImage img[3];
   VkDeviceMemory mem[3];
   VkImageView view[3];
   uint8_t *map[3];
   VkDeviceSize off[3], pitch[3];
   struct tu_bo *done_bo;
   uint32_t pending, next_id, every, since, first;
   uint64_t pending_age, samples, bad_samples, probe_bad;
   struct tu_device *dev;
   uint32_t nkeys, pending_key, pending_k;
   uint32_t keys[8], key_taken[8], key_samples[8], key_bad[8];
   uint32_t key_empty[8];           /* PONS v127d: EMPTY samples per key */
   uint64_t empty_samples;
} s_g2b;

static bool
pons_c2_g2_want(uint32_t *sample, uint32_t key)
{
   std::lock_guard<std::mutex> g(s_g2b.mtx);
   if (!s_g2b.every) {
      /* PONS v130 C2b: TU_FUSE_MB=9 takes TU_FUSE_MB_G2_EVERY / _FIRST */
      const bool mbg = pons_c2b_mode() == 9;
      const char *e = mbg && getenv("TU_FUSE_MB_G2_EVERY") ? getenv("TU_FUSE_MB_G2_EVERY")
                                                           : getenv("TU_FUSE_BLOOM_G2_EVERY");
      int v = e ? atoi(e) : 30;
      s_g2b.every = v > 0 ? (uint32_t) v : 30;
      s_g2b.since = s_g2b.every;   /* first eligible pass is sampled */
      const char *f = mbg && getenv("TU_FUSE_MB_G2_FIRST") ? getenv("TU_FUSE_MB_G2_FIRST")
                                                           : getenv("TU_FUSE_BLOOM_G2_FIRST");
      int n = f ? atoi(f) : 3;
      s_g2b.first = n > 0 ? (uint32_t) n : 0;
   }
   if (s_g2b.init_failed)
      return false;
   if (s_g2b.pending) {
      if (++s_g2b.pending_age > 600) {   /* never submitted? give up on it */
         fprintf(stderr, "[TU_FUSE_BLOOM G2] sample %u never completed, dropped\n",
                 s_g2b.pending);
         s_g2b.pending = 0;
      }
      return false;
   }
   uint32_t k = 0;
   while (k < s_g2b.nkeys && s_g2b.keys[k] != key)
      k++;
   if (k == s_g2b.nkeys && k < ARRAY_SIZE(s_g2b.keys)) {
      s_g2b.keys[k] = key;
      s_g2b.nkeys++;
   }
   const bool known = k < s_g2b.nkeys;
   const bool first = known && s_g2b.key_taken[k] < s_g2b.first;
   if (++s_g2b.since < s_g2b.every && !first)
      return false;
   s_g2b.since = 0;
   if (known)
      s_g2b.key_taken[k]++;
   s_g2b.pending_key = key;
   s_g2b.pending_k = known ? k : UINT32_MAX;
   s_g2b.pending = ++s_g2b.next_id;
   s_g2b.pending_age = 0;
   *sample = s_g2b.pending;
   return true;
}

/* s_g2b.mtx held */
static bool
pons_c2_g2_init_locked(struct tu_device *dev, uint32_t W, uint32_t H)
{
   if (s_g2b.ready)
      return s_g2b.W == W && s_g2b.H == H;
   if (s_g2b.init_failed)
      return false;
   s_g2b.init_failed = true;   /* until proven otherwise */
   for (unsigned k = 0; k < 3; k++) {
      if (!pons_fuse_scratch_image(dev, W, H, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                                   &s_g2b.img[k], &s_g2b.mem[k], &s_g2b.view[k],
                                   &s_g2b.map[k], &s_g2b.off[k], &s_g2b.pitch[k]))
         return false;
   }
   if (tu_bo_init_new(dev, NULL, &s_g2b.done_bo, 4096, TU_BO_ALLOC_NO_FLAGS,
                      "pons_c2_g2") != VK_SUCCESS)
      return false;
   if (tu_bo_map(dev, s_g2b.done_bo, NULL) != VK_SUCCESS)
      return false;
   *(volatile uint32_t *) s_g2b.done_bo->map = 0;
   s_g2b.W = W;
   s_g2b.H = H;
   s_g2b.dev = dev;
   s_g2b.ready = true;
   s_g2b.init_failed = false;
   fprintf(stderr, "[TU_FUSE_BLOOM G2] scratch images %ux%u B10G11R11 ready (pitch %llu)\n",
           W, H, (unsigned long long) s_g2b.pitch[0]);
   return true;
}

/* pattern of channel c (0: R 11 bit, 1: G 11 bit, 2: B 10 bit) of a texel */
static inline uint32_t
pons_c2_chan(uint32_t px, unsigned c)
{
   return c == 0 ? (px & 0x7ff) : c == 1 ? ((px >> 11) & 0x7ff) : (px >> 22);
}

static void
pons_c2_g2_poll(struct tu_device *dev)
{
   std::lock_guard<std::mutex> g(s_g2b.mtx);
   if (!s_g2b.pending || !s_g2b.ready || s_g2b.dev != dev)
      return;
   uint32_t done = *(volatile uint32_t *) s_g2b.done_bo->map;
   if (done != s_g2b.pending)
      return;
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkMappedMemoryRange r[3] = {};
   for (unsigned k = 0; k < 3; k++) {
      r[k].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      r[k].memory = s_g2b.mem[k];
      r[k].size = VK_WHOLE_SIZE;
   }
   d->InvalidateMappedMemoryRanges(dh, 3, r);
   const uint32_t W = s_g2b.W, H = s_g2b.H;
   const bool probe = s_g2b.pending_probe;
   uint64_t bad = 0, nonzero = 0, pbad = 0;
   uint32_t up[3] = {}, down[3] = {}, maxd[3] = {};
   uint32_t pup[3] = {}, pdown[3] = {}, pmax[3] = {};
   uint64_t apx = 0;                /* PONS v127d: px where rb ^ 1 misses too */
   uint32_t abad[3] = {};
   uint32_t fo = 0, ff = 0, po = 0;
   int fx = -1, fy = -1, px = -1, py = -1;
   for (uint32_t y = 0; y < H; y++) {
      const uint32_t *a = (const uint32_t *) (s_g2b.map[0] + s_g2b.off[0] + y * s_g2b.pitch[0]);
      const uint32_t *b = (const uint32_t *) (s_g2b.map[1] + s_g2b.off[1] + y * s_g2b.pitch[1]);
      const uint32_t *p = (const uint32_t *) (s_g2b.map[2] + s_g2b.off[2] + y * s_g2b.pitch[2]);
      if ((y & 7) == 0) {
         for (uint32_t x = 0; x < W; x += 8)
            nonzero += a[x] != 0;
      }
      if (memcmp(a, b, W * 4)) {
         for (uint32_t x = 0; x < W; x++) {
            if (a[x] == b[x])
               continue;
            if (!bad) {
               fx = (int) x;
               fy = (int) y;
               fo = a[x];
               ff = b[x];
            }
            bad++;
            for (unsigned c = 0; c < 3; c++) {
               const int dd = (int) pons_c2_chan(b[x], c) - (int) pons_c2_chan(a[x], c);
               if (dd > 0)
                  up[c]++;
               else if (dd < 0)
                  down[c]++;
               const uint32_t ad = (uint32_t) (dd < 0 ? -dd : dd);
               if (ad > maxd[c])
                  maxd[c] = ad;
            }
         }
      }
      if (!probe)
         continue;
      for (uint32_t x = 0; x < W; x++) {
         if (!p[x])
            continue;
         bool any = false, aany = false;
         for (unsigned c = 0; c < 3; c++) {
            const uint32_t pat = pons_c2_chan(p[x], c);
            const float fv = c < 2 ? uf11_to_f32((uint16_t) pat) : uf10_to_f32((uint16_t) pat);
            const uint32_t e = (fv >= 0.0f && fv < 64.0f) ? (uint32_t) fv : 63u;
            /* PONS v127d: d (0 equal, 1..15 above, 16 + n below) | 32 (alt) */
            if (e & 32) {
               abad[c]++;
               aany = true;
            }
            const uint32_t dc = e & 31;
            if (!dc)
               continue;
            any = true;
            const uint32_t n = dc < 16 ? dc : dc - 16;
            if (dc < 16)
               pup[c]++;
            else
               pdown[c]++;
            if (n > pmax[c])
               pmax[c] = n;
         }
         apx += aany ? 1 : 0;
         if (any) {
            if (!pbad) {
               px = (int) x;
               py = (int) y;
               po = p[x];
            }
            pbad++;
         }
      }
   }
   /* PONS v127d: an all-zero ORIG render (1 of 64 px) is no evidence (the
    * v127c GPL samples were black loading frames): EMPTY, not counted, and
    * its key gets its G2_FIRST slot back (at most 64 times) */
   const bool empty = nonzero == 0;
   uint32_t ks = 0, kb = 0;
   if (empty) {
      s_g2b.empty_samples++;
      if (s_g2b.pending_k < s_g2b.nkeys) {
         if (s_g2b.key_taken[s_g2b.pending_k] > 0 && s_g2b.key_empty[s_g2b.pending_k] < 64) {
            s_g2b.key_taken[s_g2b.pending_k]--;
            s_g2b.key_empty[s_g2b.pending_k]++;
         }
         ks = s_g2b.key_samples[s_g2b.pending_k];
         kb = s_g2b.key_bad[s_g2b.pending_k];
      }
   } else {
      s_g2b.samples++;
      if (bad)
         s_g2b.bad_samples++;
      if (pbad)
         s_g2b.probe_bad++;
      if (s_g2b.pending_k < s_g2b.nkeys) {
         if (bad)
            s_g2b.key_bad[s_g2b.pending_k]++;
         ks = ++s_g2b.key_samples[s_g2b.pending_k];
         kb = s_g2b.key_bad[s_g2b.pending_k];
      }
   }
   const uint32_t key = s_g2b.pending_key;
   fprintf(stderr, "[%s] sample=%u rb=%u layout=%s set=%u desc=%u "
           "prod_layout=%s prod_sets=0x%x "
           "mismatched_px=%llu/%llu ulp_up(r,g,b)=%u,%u,%u ulp_down=%u,%u,%u "
           "max_ulp=%u,%u,%u first=(%d,%d) orig=%08x fused=%08x | probe=%s "
           "px=%llu q_above=%u,%u,%u q_below=%u,%u,%u max=%u,%u,%u pfirst=(%d,%d) "
           "penc=%08x alt_rb=%u alt_px=%llu alt_bad(r,g,b)=%u,%u,%u | "
           "orig_nonzero_1of64=%llu key_samples=%u key_bad=%u "
           "samples=%llu bad_samples=%llu probe_bad=%llu empty=%llu %s\n",
           s_g2b.pending_mb ? "TU_FUSE_MB G2 bloom+MB#2" : "TU_FUSE_BLOOM G2",   /* v130 */
           s_g2b.pending, pons_c2_rb(), (key >> 31) ? "independent" : "merged",
           (key >> 16) & 7u, key & 0xffffu, ((key >> 30) & 1u) ? "independent" : "merged",
           (key >> 19) & 0xffu, (unsigned long long) bad,
           (unsigned long long) W * H, up[0], up[1], up[2], down[0], down[1], down[2],
           maxd[0], maxd[1], maxd[2], fx, fy, fo, ff, probe ? "on" : "off",
           (unsigned long long) pbad, pup[0], pup[1], pup[2], pdown[0], pdown[1],
           pdown[2], pmax[0], pmax[1], pmax[2], px, py, po, pons_c2_rb() ^ 1u,
           (unsigned long long) apx, abad[0], abad[1], abad[2],
           (unsigned long long) nonzero, ks, kb, (unsigned long long) s_g2b.samples,
           (unsigned long long) s_g2b.bad_samples, (unsigned long long) s_g2b.probe_bad,
           (unsigned long long) s_g2b.empty_samples,
           empty ? "EMPTY" : bad ? "MISMATCH" : (pbad ? "EXACT (probe mismatch)" : "EXACT"));
   s_g2b.pending = 0;
}

template <chip CHIP>
static void
pons_c2_g2_after_rp_impl(struct tu_cmd_buffer *cmd)
{
   struct tu_cmd_buffer *sec = cmd->pons_c2.g2_sec;
   const uint32_t sample = cmd->pons_c2.g2_sample;
   const uint32_t W = cmd->pons_c2.W, H = cmd->pons_c2.H;
   cmd->pons_c2.g2_sec = NULL;
   /* PONS v130 C2b: an MB consumer under TU_FUSE_MB=9 replays ORIG, FUSED_MB
    * (bloom + MB fused) and PROBE_MB (MB probe) instead */
   const bool mbs = pons_c2b_mode() == 9 && sec->pons_c2b.cons_mb;
   const unsigned nk = mbs ? (sec->pons_c2b.mb_probe ? 3 : 2) : (sec->pons_c2.has_probe ? 3 : 2);
   VkImageView views[3];
   uint64_t done_iova;
   {
      std::lock_guard<std::mutex> g(s_g2b.mtx);
      if (!pons_c2_g2_init_locked(cmd->device, W, H)) {
         fprintf(stderr, "[TU_FUSE_BLOOM G2] scratch image setup failed, G2 disabled\n");
         s_g2b.init_failed = true;
         s_g2b.pending = 0;
         return;
      }
      for (unsigned k = 0; k < 3; k++)
         views[k] = s_g2b.view[k];
      done_iova = s_g2b.done_bo->iova;
      s_g2b.pending_probe = nk == 3;
      s_g2b.pending_mb = mbs;
   }
   VkCommandBuffer h = tu_cmd_buffer_to_handle(cmd);
   VkCommandBuffer sh = tu_cmd_buffer_to_handle(sec);
   for (unsigned k = 0; k < nk; k++) {
      VkRenderingAttachmentInfo att = {};
      att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      att.imageView = views[k];
      att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      att.resolveMode = VK_RESOLVE_MODE_NONE;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      VkRenderingInfo ri = {};
      ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
      ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      ri.renderArea = { { 0, 0 }, { W, H } };
      ri.layerCount = 1;
      ri.colorAttachmentCount = 1;
      ri.pColorAttachments = &att;
      cmd->pons_c2.force = (uint8_t) (mbs && k ? k + 3 : k + 1);   /* v130 C2b: 1, 4, 5 */
      tu_CmdBeginRendering<CHIP>(h, &ri);
      tu_CmdExecuteCommands(h, 1, &sh);
      tu_CmdEndRendering2EXT(h, NULL);
   }
   cmd->pons_c2.force = 0;

   VkMemoryBarrier2 mb = {};
   mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
   mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   VkDependencyInfo di = {};
   di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
   di.memoryBarrierCount = 1;
   di.pMemoryBarriers = &mb;
   tu_CmdPipelineBarrier2(h, &di);
   tu_emit_cache_flush<CHIP>(cmd);
   struct tu_cs *cs = &cmd->cs;
   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   tu_cs_emit_qw(cs, done_iova);
   tu_cs_emit(cs, sample);
}

void
pons_c2_g2_after_rp(struct tu_cmd_buffer *cmd)
{
   TU_CALLX(cmd->device, pons_c2_g2_after_rp_impl)(cmd);
}
/* ==== end PONS v127 C2 (G2) =============================================== */

/* ==== PONS v128 C4: G2 check (TU_FUSE_COPY=9) ==============================
 * The real frame keeps the original path (copy draw + original readers).
 * Every TU_FUSE_COPY_G2_EVERY copies (default 30; the first
 * TU_FUSE_COPY_G2_FIRST (3) of each kind always) one sample, alternately:
 *  - kind copy: right after the copy pass, its secondary runs again into two
 *    linear, host-visible B10G11R11 scratch images: as recorded (linear
 *    sampler at the pixel centre) -> A, PROBE (the same draw with the sampler
 *    set to nearest: the exact source texel) -> B.  A == B <=> the copy is
 *    bit-exact (copy RT == source), which is all the redirect relies on.
 *  - kind reader: right after the first reader pass with a 1 x B10G11R11 WxH
 *    RT (SMAA neighbourhood b96dbac3), its secondary runs again ORIG -> A and
 *    FUSED (reads the source) -> B: end-to-end check of the redirect.
 * When the GPU has written a marker, the CPU compares A and B byte-exactly at
 * the next copy and prints one line. */
static struct {
   std::mutex mtx;
   bool ready, init_failed;
   uint32_t W, H;
   VkImage img[2];
   VkDeviceMemory mem[2];
   VkImageView view[2];
   uint8_t *map[2];
   VkDeviceSize off[2], pitch[2];
   struct tu_bo *done_bo;
   uint32_t pending, pending_kind, next_id, every, since, first, next_kind;
   uint64_t pending_age;
   uint32_t taken[3], samples[3], bad[3];
   struct tu_device *dev;
} s_g2c;

static bool
pons_c4_g2_want(uint32_t *sample, unsigned *kind, bool probe_ok)
{
   std::lock_guard<std::mutex> g(s_g2c.mtx);
   if (!s_g2c.every) {
      const char *e = getenv("TU_FUSE_COPY_G2_EVERY");
      int v = e ? atoi(e) : 30;
      s_g2c.every = v > 0 ? (uint32_t) v : 30;
      s_g2c.since = s_g2c.every;   /* first eligible copy is sampled */
      const char *f = getenv("TU_FUSE_COPY_G2_FIRST");
      int n = f ? atoi(f) : 3;
      s_g2c.first = n > 0 ? (uint32_t) n : 0;
      s_g2c.next_kind = 1;
   }
   if (s_g2c.init_failed)
      return false;
   if (s_g2c.pending) {
      if (++s_g2c.pending_age > 600) {   /* never submitted? give up on it */
         fprintf(stderr, "[TU_FUSE_COPY G2] sample %u never completed, dropped\n",
                 s_g2c.pending);
         s_g2c.pending = 0;
      }
      return false;
   }
   unsigned k = s_g2c.next_kind == 2 || !probe_ok ? 2 : 1;
   const bool first = s_g2c.taken[k] < s_g2c.first;
   if (++s_g2c.since < s_g2c.every && !first)
      return false;
   s_g2c.since = 0;
   s_g2c.taken[k]++;
   s_g2c.next_kind = k == 1 ? 2 : 1;
   s_g2c.pending = ++s_g2c.next_id;
   s_g2c.pending_kind = k;
   s_g2c.pending_age = 0;
   *sample = s_g2c.pending;
   *kind = k;
   return true;
}

static void
pons_c4_g2_drop(uint32_t sample, const char *why)
{
   std::lock_guard<std::mutex> g(s_g2c.mtx);
   if (s_g2c.pending != sample)
      return;
   s_g2c.pending = 0;
   if (pons_c4_log_on())
      fprintf(stderr, "[TU_FUSE_COPY G2] sample %u dropped (%s)\n", sample, why);
}

/* s_g2c.mtx held */
static bool
pons_c4_g2_init_locked(struct tu_device *dev, uint32_t W, uint32_t H)
{
   if (s_g2c.ready)
      return s_g2c.W == W && s_g2c.H == H;
   if (s_g2c.init_failed)
      return false;
   s_g2c.init_failed = true;   /* until proven otherwise */
   for (unsigned k = 0; k < 2; k++) {
      if (!pons_fuse_scratch_image(dev, W, H, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                                   &s_g2c.img[k], &s_g2c.mem[k], &s_g2c.view[k],
                                   &s_g2c.map[k], &s_g2c.off[k], &s_g2c.pitch[k]))
         return false;
   }
   if (tu_bo_init_new(dev, NULL, &s_g2c.done_bo, 4096, TU_BO_ALLOC_NO_FLAGS,
                      "pons_c4_g2") != VK_SUCCESS)
      return false;
   if (tu_bo_map(dev, s_g2c.done_bo, NULL) != VK_SUCCESS)
      return false;
   *(volatile uint32_t *) s_g2c.done_bo->map = 0;
   s_g2c.W = W;
   s_g2c.H = H;
   s_g2c.dev = dev;
   s_g2c.ready = true;
   s_g2c.init_failed = false;
   fprintf(stderr, "[TU_FUSE_COPY G2] scratch images %ux%u B10G11R11 ready (pitch %llu)\n",
           W, H, (unsigned long long) s_g2c.pitch[0]);
   return true;
}

static void
pons_c4_g2_poll(struct tu_device *dev)
{
   std::lock_guard<std::mutex> g(s_g2c.mtx);
   if (!s_g2c.pending || !s_g2c.ready || s_g2c.dev != dev)
      return;
   uint32_t done = *(volatile uint32_t *) s_g2c.done_bo->map;
   if (done != s_g2c.pending)
      return;
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkMappedMemoryRange r[2] = {};
   for (unsigned k = 0; k < 2; k++) {
      r[k].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      r[k].memory = s_g2c.mem[k];
      r[k].size = VK_WHOLE_SIZE;
   }
   d->InvalidateMappedMemoryRanges(dh, 2, r);
   const uint32_t W = s_g2c.W, H = s_g2c.H;
   uint64_t bad = 0, nonzero = 0;
   uint32_t up[3] = {}, down[3] = {}, maxd[3] = {};
   uint32_t fa = 0, fb = 0;
   int fx = -1, fy = -1;
   for (uint32_t y = 0; y < H; y++) {
      const uint32_t *a = (const uint32_t *) (s_g2c.map[0] + s_g2c.off[0] + y * s_g2c.pitch[0]);
      const uint32_t *b = (const uint32_t *) (s_g2c.map[1] + s_g2c.off[1] + y * s_g2c.pitch[1]);
      if ((y & 7) == 0) {
         for (uint32_t x = 0; x < W; x += 8)
            nonzero += a[x] != 0;
      }
      if (!memcmp(a, b, W * 4))
         continue;
      for (uint32_t x = 0; x < W; x++) {
         if (a[x] == b[x])
            continue;
         if (!bad) {
            fx = (int) x;
            fy = (int) y;
            fa = a[x];
            fb = b[x];
         }
         bad++;
         for (unsigned c = 0; c < 3; c++) {
            const int dd = (int) pons_c2_chan(b[x], c) - (int) pons_c2_chan(a[x], c);
            if (dd > 0)
               up[c]++;
            else if (dd < 0)
               down[c]++;
            const uint32_t ad = (uint32_t) (dd < 0 ? -dd : dd);
            if (ad > maxd[c])
               maxd[c] = ad;
         }
      }
   }
   const unsigned k = s_g2c.pending_kind == 1 ? 1 : 2;
   s_g2c.samples[k]++;
   if (bad)
      s_g2c.bad[k]++;
   fprintf(stderr, "[TU_FUSE_COPY G2] sample=%u kind=%s mismatched_px=%llu/%llu "
           "ulp_up(r,g,b)=%u,%u,%u ulp_down=%u,%u,%u max_ulp=%u,%u,%u first=(%d,%d) "
           "%s=%08x %s=%08x | a_nonzero_1of64=%llu | copy: samples=%u bad=%u "
           "reader: samples=%u bad=%u %s\n",
           s_g2c.pending, k == 1 ? "copy" : "reader", (unsigned long long) bad,
           (unsigned long long) W * H, up[0], up[1], up[2], down[0], down[1], down[2],
           maxd[0], maxd[1], maxd[2], fx, fy, k == 1 ? "linear" : "orig", fa,
           k == 1 ? "nearest" : "fused", fb, (unsigned long long) nonzero,
           s_g2c.samples[1], s_g2c.bad[1], s_g2c.samples[2], s_g2c.bad[2],
           bad ? "MISMATCH" : "EXACT");
   s_g2c.pending = 0;
}

template <chip CHIP>
static void
pons_c4_g2_after_rp_impl(struct tu_cmd_buffer *cmd)
{
   struct tu_cmd_buffer *sec = cmd->pons_c4.g2_sec;
   const uint32_t sample = cmd->pons_c4.g2_sample;
   const unsigned kind = cmd->pons_c4.g2_kind;
   const uint32_t W = cmd->pons_c4.W, H = cmd->pons_c4.H;
   cmd->pons_c4.g2_sec = NULL;
   cmd->pons_c4.g2_kind = 0;
   VkImageView views[2];
   uint64_t done_iova;
   {
      std::lock_guard<std::mutex> g(s_g2c.mtx);
      if (s_g2c.pending != sample)
         return;
      if (!pons_c4_g2_init_locked(cmd->device, W, H)) {
         fprintf(stderr, "[TU_FUSE_COPY G2] scratch image setup failed, G2 disabled\n");
         s_g2c.init_failed = true;
         s_g2c.pending = 0;
         return;
      }
      views[0] = s_g2c.view[0];
      views[1] = s_g2c.view[1];
      done_iova = s_g2c.done_bo->iova;
   }
   VkCommandBuffer h = tu_cmd_buffer_to_handle(cmd);
   VkCommandBuffer sh = tu_cmd_buffer_to_handle(sec);
   for (unsigned k = 0; k < 2; k++) {
      VkRenderingAttachmentInfo att = {};
      att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
      att.imageView = views[k];
      att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
      att.resolveMode = VK_RESOLVE_MODE_NONE;
      att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
      att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
      VkRenderingInfo ri = {};
      ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
      ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
      ri.renderArea = { { 0, 0 }, { W, H } };
      ri.layerCount = 1;
      ri.colorAttachmentCount = 1;
      ri.pColorAttachments = &att;
      /* copy: 1 = as recorded, 3 = nearest probe; reader: 1 = orig, 2 = fused */
      cmd->pons_c4.force = (uint8_t) (k == 0 ? 1 : (kind == 1 ? 3 : 2));
      tu_CmdBeginRendering<CHIP>(h, &ri);
      tu_CmdExecuteCommands(h, 1, &sh);
      tu_CmdEndRendering2EXT(h, NULL);
   }
   cmd->pons_c4.force = 0;

   VkMemoryBarrier2 mb = {};
   mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
   mb.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   VkDependencyInfo di = {};
   di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
   di.memoryBarrierCount = 1;
   di.pMemoryBarriers = &mb;
   tu_CmdPipelineBarrier2(h, &di);
   tu_emit_cache_flush<CHIP>(cmd);
   struct tu_cs *cs = &cmd->cs;
   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   tu_cs_emit_qw(cs, done_iova);
   tu_cs_emit(cs, sample);
}

void
pons_c4_g2_after_rp(struct tu_cmd_buffer *cmd)
{
   TU_CALLX(cmd->device, pons_c4_g2_after_rp_impl)(cmd);
}
/* ==== end PONS v128 C4 (G2) =============================================== */

/* ==== PONS v131 C5: G2 bit-exact compare (TU_FUSE_SSR_COPY=9) ============ */
static struct {
   std::mutex mtx;
   struct tu_device *dev;
   bool ready, init_failed;
   uint32_t W, H, mips;
   VkImage scratch_img;
   VkDeviceMemory scratch_mem;
   VkImageView scratch_view;
   VkImage lin_img[2];
   VkDeviceMemory lin_mem[2];
   VkImageView lin_view[2];
   uint8_t *lin_map[2];
   VkDeviceSize lin_off[2], lin_pitch[2];
   struct tu_bo *done_bo;
   uint32_t seen, pending;
   uint64_t samples, bad_samples, empty_samples;
} s_g2c5;

static bool
pons_c5_g2_want(uint32_t *sample)
{
   static uint32_t every = 0, first = 0;
   if (!every) {
      const char *e = getenv("TU_FUSE_SSR_COPY_G2_EVERY");
      const char *f = getenv("TU_FUSE_SSR_COPY_G2_FIRST");
      every = (e && atoi(e) > 0) ? (uint32_t) atoi(e) : 30u;
      first = (f && atoi(f) >= 0) ? (uint32_t) atoi(f) : 3u;
   }
   std::lock_guard<std::mutex> g(s_g2c5.mtx);
   if (s_g2c5.init_failed || s_g2c5.pending)
      return false;
   const uint32_t n = ++s_g2c5.seen;
   if (n > first && ((n - 1) % every) != 0)
      return false;
   s_g2c5.pending = n;
   *sample = n;
   return true;
}

static bool
pons_c5_g2_lin_image(struct tu_device *dev, uint32_t W, uint32_t H,
                     VkImage *img, VkDeviceMemory *mem, VkImageView *view,
                     uint8_t **map, VkDeviceSize *off, VkDeviceSize *pitch)
{
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkImageCreateInfo ci = {};
   ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
   ci.imageType = VK_IMAGE_TYPE_2D;
   ci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
   ci.extent = { W, H, 1 };
   ci.mipLevels = 1;
   ci.arrayLayers = 1;
   ci.samples = VK_SAMPLE_COUNT_1_BIT;
   ci.tiling = VK_IMAGE_TILING_LINEAR;
   ci.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
   ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   if (d->CreateImage(dh, &ci, NULL, img) != VK_SUCCESS)
      return false;
   VkMemoryRequirements mr;
   d->GetImageMemoryRequirements(dh, *img, &mr);
   int type = -1;
   for (uint32_t i = 0; i < dev->physical_device->memory.type_count; i++) {
      if (!(mr.memoryTypeBits & (1u << i)))
         continue;
      VkMemoryPropertyFlags f = dev->physical_device->memory.types[i];
      if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
         continue;
      if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) {
         type = (int) i;
         break;
      }
      if (type < 0)
         type = (int) i;
   }
   if (type < 0)
      return false;
   VkMemoryAllocateInfo ai = {};
   ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
   ai.allocationSize = mr.size;
   ai.memoryTypeIndex = (uint32_t) type;
   if (d->AllocateMemory(dh, &ai, NULL, mem) != VK_SUCCESS)
      return false;
   if (d->BindImageMemory(dh, *img, *mem, 0) != VK_SUCCESS)
      return false;
   void *p = NULL;
   if (d->MapMemory(dh, *mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p)
      return false;
   *map = (uint8_t *) p;
   VkImageSubresource sub = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0 };
   VkSubresourceLayout lay;
   d->GetImageSubresourceLayout(dh, *img, &sub, &lay);
   *off = lay.offset;
   *pitch = lay.rowPitch;
   VkImageViewCreateInfo vi = {};
   vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
   vi.image = *img;
   vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
   vi.format = VK_FORMAT_R16G16B16A16_SFLOAT;
   vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   return d->CreateImageView(dh, &vi, NULL, view) == VK_SUCCESS;
}

static bool
pons_c5_g2_init_locked(struct tu_device *dev, uint32_t W, uint32_t H, uint32_t mips)
{
   if (s_g2c5.ready)
      return s_g2c5.W == W && s_g2c5.H == H && s_g2c5.mips == mips;
   if (s_g2c5.init_failed)
      return false;
   s_g2c5.init_failed = true;
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   /* Create UBWC OPTIMAL image with exact same mip count & usage as dst (0x410a15b000) */
   VkImageCreateInfo ci = {};
   ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
   ci.imageType = VK_IMAGE_TYPE_2D;
   ci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
   ci.extent = { W, H, 1 };
   ci.mipLevels = mips ? mips : 1;
   ci.arrayLayers = 1;
   ci.samples = VK_SAMPLE_COUNT_1_BIT;
   ci.tiling = VK_IMAGE_TILING_OPTIMAL;
   ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
   ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
   ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
   if (d->CreateImage(dh, &ci, NULL, &s_g2c5.scratch_img) != VK_SUCCESS)
      return false;
   VkMemoryRequirements mr;
   d->GetImageMemoryRequirements(dh, s_g2c5.scratch_img, &mr);
   int type = -1;
   for (uint32_t i = 0; i < dev->physical_device->memory.type_count; i++) {
      if (!(mr.memoryTypeBits & (1u << i)))
         continue;
      if (dev->physical_device->memory.types[i] & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
         type = (int) i;
         break;
      }
      if (type < 0)
         type = (int) i;
   }
   if (type < 0)
      return false;
   VkMemoryAllocateInfo ai = {};
   ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
   ai.allocationSize = mr.size;
   ai.memoryTypeIndex = (uint32_t) type;
   if (d->AllocateMemory(dh, &ai, NULL, &s_g2c5.scratch_mem) != VK_SUCCESS)
      return false;
   if (d->BindImageMemory(dh, s_g2c5.scratch_img, s_g2c5.scratch_mem, 0) != VK_SUCCESS)
      return false;
   VkImageViewCreateInfo vi = {};
   vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
   vi.image = s_g2c5.scratch_img;
   vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
   vi.format = VK_FORMAT_R16G16B16A16_SFLOAT;
   vi.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
   if (d->CreateImageView(dh, &vi, NULL, &s_g2c5.scratch_view) != VK_SUCCESS)
      return false;
   for (unsigned k = 0; k < 2; k++) {
      if (!pons_c5_g2_lin_image(dev, W, H, &s_g2c5.lin_img[k], &s_g2c5.lin_mem[k],
                                &s_g2c5.lin_view[k], &s_g2c5.lin_map[k],
                                &s_g2c5.lin_off[k], &s_g2c5.lin_pitch[k]))
         return false;
   }
   if (tu_bo_init_new(dev, NULL, &s_g2c5.done_bo, 4096, TU_BO_ALLOC_NO_FLAGS,
                      "pons_c5_g2") != VK_SUCCESS)
      return false;
   if (tu_bo_map(dev, s_g2c5.done_bo, NULL) != VK_SUCCESS)
      return false;
   *(volatile uint32_t *) s_g2c5.done_bo->map = 0;
   s_g2c5.W = W;
   s_g2c5.H = H;
   s_g2c5.mips = mips;
   s_g2c5.dev = dev;
   s_g2c5.ready = true;
   s_g2c5.init_failed = false;
   fprintf(stderr, "[TU_FUSE_SSR_COPY G2] scratch %ux%u RGBA16F mips=%u ready (lin pitch=%llu)\n",
           W, H, mips, (unsigned long long) s_g2c5.lin_pitch[0]);
   return true;
}

static void
pons_c5_g2_poll(struct tu_device *dev)
{
   std::lock_guard<std::mutex> g(s_g2c5.mtx);
   if (!s_g2c5.pending || !s_g2c5.ready || s_g2c5.dev != dev)
      return;
   uint32_t done = *(volatile uint32_t *) s_g2c5.done_bo->map;
   if (done != s_g2c5.pending)
      return;
   VkDevice dh = tu_device_to_handle(dev);
   const struct vk_device_dispatch_table *d = &dev->vk.dispatch_table;
   VkMappedMemoryRange r[2] = {};
   for (unsigned k = 0; k < 2; k++) {
      r[k].sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
      r[k].memory = s_g2c5.lin_mem[k];
      r[k].size = VK_WHOLE_SIZE;
   }
   d->InvalidateMappedMemoryRanges(dh, 2, r);
   const uint32_t W = s_g2c5.W, H = s_g2c5.H;
   uint64_t bad = 0, nonzero = 0;
   uint32_t max_ulp = 0;
   uint64_t fo = 0, ff = 0;
   int fx = -1, fy = -1;
   for (uint32_t y = 0; y < H; y++) {
      const uint64_t *a = (const uint64_t *) (s_g2c5.lin_map[0] + s_g2c5.lin_off[0] +
                                              y * s_g2c5.lin_pitch[0]);
      const uint64_t *b = (const uint64_t *) (s_g2c5.lin_map[1] + s_g2c5.lin_off[1] +
                                              y * s_g2c5.lin_pitch[1]);
      if ((y & 7) == 0) {
         for (uint32_t x = 0; x < W; x += 8)
            nonzero += a[x] != 0;
      }
      if (!memcmp(a, b, (size_t) W * 8))
         continue;
      for (uint32_t x = 0; x < W; x++) {
         if (a[x] == b[x])
            continue;
         if (!bad) {
            fx = (int) x;
            fy = (int) y;
            fo = a[x];
            ff = b[x];
         }
         bad++;
         for (unsigned c = 0; c < 4; c++) {
            uint16_t ha = (uint16_t) ((a[x] >> (16 * c)) & 0xffffu);
            uint16_t hb = (uint16_t) ((b[x] >> (16 * c)) & 0xffffu);
            if (ha == hb)
               continue;
            uint32_t du = ((ha ^ hb) & 0x8000u) ? 65535u :
                          (uint32_t) (ha > hb ? ha - hb : hb - ha);
            if (du > max_ulp)
               max_ulp = du;
         }
      }
   }
   const bool empty = nonzero == 0;
   if (empty) {
      s_g2c5.empty_samples++;
   } else {
      s_g2c5.samples++;
      if (bad)
         s_g2c5.bad_samples++;
   }
   fprintf(stderr, "[TU_FUSE_SSR_COPY G2] sample=%u dim=%ux%u mips=%u "
           "mismatched_px=%llu/%llu max_f16_ulp=%u first=(%d,%d) "
           "orig=%016llx fused=%016llx orig_nonzero_1of64=%llu "
           "samples=%llu bad=%llu empty=%llu %s\n",
           s_g2c5.pending, W, H, s_g2c5.mips,
           (unsigned long long) bad, (unsigned long long) W * H, max_ulp,
           fx, fy, (unsigned long long) fo, (unsigned long long) ff,
           (unsigned long long) nonzero,
           (unsigned long long) s_g2c5.samples,
           (unsigned long long) s_g2c5.bad_samples,
           (unsigned long long) s_g2c5.empty_samples,
           empty ? "EMPTY" : bad ? "MISMATCH" : "EXACT");
   s_g2c5.pending = 0;
}

template <chip CHIP>
static void
pons_c5_g2_capture(struct tu_cmd_buffer *cmd, uint32_t sample,
                   const struct pons_c5_view_rec *dst_rec)
{
   const uint32_t W = dst_rec->width, H = dst_rec->height, mips = dst_rec->mip_levels;
   VkImage scratch_img = VK_NULL_HANDLE, lin0 = VK_NULL_HANDLE, lin1 = VK_NULL_HANDLE;
   VkImageView scratch_view = VK_NULL_HANDLE;
   uint64_t done_iova = 0;
   {
      std::lock_guard<std::mutex> g(s_g2c5.mtx);
      if (!pons_c5_g2_init_locked(cmd->device, W, H, mips)) {
         fprintf(stderr, "[TU_FUSE_SSR_COPY G2] scratch setup failed, G2 disabled\n");
         s_g2c5.init_failed = true;
         s_g2c5.pending = 0;
         return;
      }
      scratch_img = s_g2c5.scratch_img;
      scratch_view = s_g2c5.scratch_view;
      lin0 = s_g2c5.lin_img[0];
      lin1 = s_g2c5.lin_img[1];
      done_iova = s_g2c5.done_bo->iova;
   }

   VkCommandBuffer h = tu_cmd_buffer_to_handle(cmd);
   VkCommandBuffer sh = tu_cmd_buffer_to_handle(cmd->pons_c5.rp_sec);
   const struct vk_device_dispatch_table *d = &cmd->device->vk.dispatch_table;
   cmd->pons_c5.in_g2 = true;

   /* 1. Copy real cs.0cdb6e2c output (dst mip 0) -> lin0 */
   VkMemoryBarrier2 mb1 = {};
   mb1.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
   mb1.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
   mb1.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
   mb1.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   mb1.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   VkDependencyInfo di1 = {};
   di1.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
   di1.memoryBarrierCount = 1;
   di1.pMemoryBarriers = &mb1;
   tu_CmdPipelineBarrier2(h, &di1);

   VkImageCopy2 reg = {};
   reg.sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2;
   reg.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
   reg.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
   reg.extent = { W, H, 1 };

   VkCopyImageInfo2 c0 = {};
   c0.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
   c0.srcImage = dst_rec->vk_image;
   c0.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
   c0.dstImage = lin0;
   c0.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   c0.regionCount = 1;
   c0.pRegions = &reg;
   d->CmdCopyImage2(h, &c0);

   /* 2. Replay RP fs.035d5a95 directly into scratch UBWC mip 0 */
   VkRenderingAttachmentInfo att = {};
   att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
   att.imageView = scratch_view;
   att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   att.resolveMode = VK_RESOLVE_MODE_NONE;
   att.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
   att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
   VkRenderingInfo ri = {};
   ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
   ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
   ri.renderArea = { { 0, 0 }, { W, H } };
   ri.layerCount = 1;
   ri.colorAttachmentCount = 1;
   ri.pColorAttachments = &att;
   tu_CmdBeginRendering<CHIP>(h, &ri);
   tu_CmdExecuteCommands(h, 1, &sh);
   tu_CmdEndRendering2EXT(h, NULL);

   /* 3. Copy scratch UBWC mip 0 -> lin1 */
   VkMemoryBarrier2 mb2 = {};
   mb2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
   mb2.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
   mb2.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
   mb2.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   mb2.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
   VkDependencyInfo di2 = {};
   di2.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
   di2.memoryBarrierCount = 1;
   di2.pMemoryBarriers = &mb2;
   tu_CmdPipelineBarrier2(h, &di2);

   VkCopyImageInfo2 c1 = {};
   c1.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2;
   c1.srcImage = scratch_img;
   c1.srcImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   c1.dstImage = lin1;
   c1.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
   c1.regionCount = 1;
   c1.pRegions = &reg;
   d->CmdCopyImage2(h, &c1);

   /* 4. Flush for host read + write fence */
   VkMemoryBarrier2 mb3 = {};
   mb3.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
   mb3.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
   mb3.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
   mb3.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
   mb3.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
   VkDependencyInfo di3 = {};
   di3.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
   di3.memoryBarrierCount = 1;
   di3.pMemoryBarriers = &mb3;
   tu_CmdPipelineBarrier2(h, &di3);
   tu_emit_cache_flush<CHIP>(cmd);
   struct tu_cs *cs = &cmd->cs;
   tu_cs_emit_wfi(cs);
   tu_cs_emit_pkt7(cs, CP_WAIT_FOR_ME, 0);
   tu_cs_emit_pkt7(cs, CP_MEM_WRITE, 3);
   tu_cs_emit_qw(cs, done_iova);
   tu_cs_emit(cs, sample);
   cmd->pons_c5.in_g2 = false;
}
/* ==== end PONS v131 C5 (G2) ============================================== */

