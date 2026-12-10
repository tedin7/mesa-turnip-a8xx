#!/usr/bin/env python3
"""
PONS v135 LPAC v2:
- Stage 1 (TU_LPAC=2 TU_LPAC_V2=1, default OFF):
  1. Bug #1 fix: empty-GFX submit with wait_lpac injects a 2-dword CP_NOP GFX IB
     from device->global_bo->lpac_nop_ib (never takes empty-GFX fast path / never drops wait_lpac).
     Also aligns kgsl_lpac_submit .gpuaddr/.offset with kgsl_submit_add_entries.
  2. Bug #2 fix: forwards vk_submit->waits to kgsl_lpac_submit when first_gfx_sub is true;
     hardens postfx_active_window (forbids overlap when has_pending_gfx, clears on any
     non-UI/Present GFX submit or >2 submits since split).
  3. Bug #3 fix: confirms CCHE_INVALIDATE on lpac_cs, emits A6XX_SP_CS_BINDLESS_INVALIDATE(1)
     in tu6_init_lpac_cs, and adds CCHE_INVALIDATE on GFX seal.
  4. Bug #4 fix: forces TU_LPAC_ROUTE_COPY=0 by default under TU_LPAC_V2=1.
  5. Safety guard: refuses TU_LPAC=1 when TU_LPAC_V2=1 (forces mode=0).
- Stage 2 (TU_LPAC_CLOTH=1, default OFF, requires TU_LPAC=2 TU_LPAC_V2=1):
  - Passes COPY_BUF2IMG, SetEvent2, and Begin/EndQuery(PIPELINE_STATISTICS) onto GFX cmd->cs
    without sealing lpac_cs; mirrors barrier flush_bits into cmd->lpac_flush_bits so neither
    stream steals flushes from the other.
  - Once COPY_BUF2IMG is bypassed (lpac_saw_img_xfer), checks every subsequent compute dispatch
    for ZERO image descriptors, ZERO descriptor-buffer sets, readable sets, and ZERO WAR overlap
    of writable storage buffers with bypassed COPY_BUF2IMG srcBuffer ranges; seals immediately
    on any image-binding CS or any RP / non-bypassed transfer / ResetQueryPool / WaitEvents2.
  - Adds TU_LPAC_LOG=1 counters: cloth, b2i, seal_reason, waits, nop_sub.

Idempotent: safe to re-run; supports ROOT=/path and DRY=1.
"""
import os
import sys

ROOT = os.environ.get("ROOT", "/root/pons-work/wt-v135-lpac2")
DRY = os.environ.get("DRY", "0") == "1"
VK = os.path.join(ROOT, "src", "freedreno", "vulkan")


def patch_file(rel, edits):
    path = os.path.join(VK, rel)
    with open(path, "r") as f:
        orig = f.read()
    text = orig
    applied = 0
    skipped = 0
    for name, old, new in edits:
        if new in text:
            skipped += 1
            continue
        cnt = text.count(old)
        if cnt != 1:
            raise RuntimeError(f"{rel} [{name}]: expected 1 occurrence, found {cnt}\nOLD:\n{old[:240]}")
        text = text.replace(old, new, 1)
        applied += 1
    if text != orig and not DRY:
        with open(path, "w") as f:
            f.write(text)
    mode = "DRY-OK" if DRY else "APPLIED"
    print(f"[{mode}] {rel}: applied={applied} already={skipped}")


# 1. tu_device.h: add lpac_nop_ib[4] to struct tu6_global
patch_file("tu_device.h", [
    ("tu6_global_lpac_nop_ib",
     """   uint64_t preemption_latency_cmp_scratch;
   uint64_t zero_64b;

   struct bcolor_entry bcolor_builtin[TU_BORDER_COLOR_BUILTIN];""",
     """   uint64_t preemption_latency_cmp_scratch;
   uint64_t zero_64b;

   /* PONS v135: LPAC v2 pre-allocated 2-dword CP_NOP IB1 for empty-GFX LPAC wait submits */
   alignas(16) uint32_t lpac_nop_ib[4];

   struct bcolor_entry bcolor_builtin[TU_BORDER_COLOR_BUILTIN];"""),
])

# 2. tu_device.cc: initialize global->lpac_nop_ib
patch_file("tu_device.cc", [
    ("init_lpac_nop_ib",
     """   global->zero_64b = 0;

   for (int i = 0; i < TU_BORDER_COLOR_BUILTIN; i++) {""",
     """   global->zero_64b = 0;
   /* PONS v135: LPAC v2 2-dword CP_NOP IB1 for empty-GFX LPAC sync submits */
   global->lpac_nop_ib[0] = pm4_pkt7_hdr(CP_NOP, 1);
   global->lpac_nop_ib[1] = 0;
   global->lpac_nop_ib[2] = pm4_pkt7_hdr(CP_NOP, 0);
   global->lpac_nop_ib[3] = 0;

   for (int i = 0; i < TU_BORDER_COLOR_BUILTIN; i++) {"""),
])

# 3. tu_queue.h: add LPAC v2 fields + env helpers + safety guard + route_copy default=0
patch_file("tu_queue.h", [
    ("queue_lpac_v2_fields_and_envs",
     """   /* PONS v119: KGSL_CONTEXT_LPAC companion async compute context */
   uint32_t lpac_queue_id;
   uint32_t lpac_last_ts;
   uint32_t gfx_geom_done_ts;
   bool     has_lpac_last_ts;
   bool     has_gfx_geom_done_ts;
   bool     postfx_active_window;
};

static inline int pons_lpac_mode(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC");
      s_v = (e && e[0] >= '0' && e[0] <= '9') ? atoi(e) : 0;
   }
   return s_v;
}
static inline int pons_lpac_log_enabled(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_LOG");
      s_v = (e && e[0] == '1') ? 1 : 0;
   }
   return s_v;
}
static inline uint64_t pons_lpac_min_wgs(void) {
   static int64_t s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_MIN_WGS");
      s_v = (e && e[0]) ? (int64_t)strtoull(e, NULL, 10) : 64;
   }
   return (uint64_t)s_v;
}
static inline int pons_lpac_ts_in_prefix(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_TS");
      s_v = (e && e[0] == '0') ? 0 : 1;
   }
   return s_v;
}
static inline int pons_lpac_route_copy(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_ROUTE_COPY");
      s_v = (e && e[0] == '0') ? 0 : 1;
   }
   return s_v;
}""",
     """   /* PONS v119/v135: KGSL_CONTEXT_LPAC companion async compute context */
   uint32_t lpac_queue_id;
   uint32_t lpac_last_ts;
   uint32_t gfx_geom_done_ts;
   uint32_t postfx_submits_since_split;
   uint32_t lpac_empty_gfx_nop_submits;
   bool     has_lpac_last_ts;
   bool     has_gfx_geom_done_ts;
   bool     postfx_active_window;
};

/* PONS v135: LPAC v2 toggle (fixes all 4 v119 EDEADLK bugs; default OFF) */
static inline int pons_lpac_v2(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_V2");
      s_v = (e && e[0] == '1') ? 1 : 0;
   }
   return s_v;
}
static inline int pons_lpac_mode(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC");
      int m = (e && e[0] >= '0' && e[0] <= '9') ? atoi(e) : 0;
      if (m == 1 && pons_lpac_v2()) {
         fprintf(stderr, "[TU_LPAC] REFUSING TU_LPAC=1 under TU_LPAC_V2=1 (mode 1 degrades device clocks until reboot); forcing mode=0\\n");
         m = 0;
      }
      s_v = m;
   }
   return s_v;
}
static inline int pons_lpac_cloth(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_CLOTH");
      s_v = (e && e[0] == '1' && pons_lpac_v2() && pons_lpac_mode() >= 2) ? 1 : 0;
   }
   return s_v;
}
static inline int pons_lpac_log_enabled(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_LOG");
      s_v = (e && e[0] == '1') ? 1 : 0;
   }
   return s_v;
}
static inline uint64_t pons_lpac_min_wgs(void) {
   static int64_t s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_MIN_WGS");
      s_v = (e && e[0]) ? (int64_t)strtoull(e, NULL, 10) : 64;
   }
   return (uint64_t)s_v;
}
static inline int pons_lpac_ts_in_prefix(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_TS");
      s_v = (e && e[0] == '0') ? 0 : 1;
   }
   return s_v;
}
static inline int pons_lpac_route_copy(void) {
   static int s_v = -1;
   if (__builtin_expect(s_v < 0, 0)) {
      const char *e = getenv("TU_LPAC_ROUTE_COPY");
      if (pons_lpac_v2())
         s_v = (e && e[0] == '1') ? 1 : 0;
      else
         s_v = (e && e[0] == '0') ? 0 : 1;
   }
   return s_v;
}"""),
])

# 4. tu_knl.h: update lpac_submit signature to accept vk_sync_wait list
patch_file("tu_knl.h", [
    ("lpac_submit_waits_sig",
     """   VkResult (*lpac_submit)(struct tu_queue *queue,
                           const struct tu_cs_entry *entries,
                           unsigned num_entries,
                           bool wait_gfx, uint32_t wait_gfx_ts,
                           uint32_t *out_lpac_ts);""",
     """   VkResult (*lpac_submit)(struct tu_queue *queue,
                           const struct tu_cs_entry *entries,
                           unsigned num_entries,
                           struct vk_sync_wait *waits, uint32_t wait_count,
                           bool wait_gfx, uint32_t wait_gfx_ts,
                           uint32_t *out_lpac_ts);"""),
])

# 5. tu_knl_kgsl.cc: startup log, kgsl_lpac_submit waits + .gpuaddr fix, Bug #1 CP_NOP GFX IB
patch_file("tu_knl_kgsl.cc", [
    ("kgsl_lpac_startup_log",
     """            fprintf(stderr, "[TU_LPAC] enabled! gfx_ctx=%u lpac_ctx=%u mode=%d min_wgs=%llu route_copy=%d\\n",
                    queue->msm_queue_id, queue->lpac_queue_id, pons_lpac_mode(),
                    (unsigned long long)pons_lpac_min_wgs(), pons_lpac_route_copy());""",
     """            fprintf(stderr, "[TU_LPAC] enabled! gfx_ctx=%u lpac_ctx=%u mode=%d v2=%d cloth=%d min_wgs=%llu route_copy=%d\\n",
                    queue->msm_queue_id, queue->lpac_queue_id, pons_lpac_mode(),
                    pons_lpac_v2(), pons_lpac_cloth(),
                    (unsigned long long)pons_lpac_min_wgs(), pons_lpac_route_copy());"""),
    ("kgsl_lpac_submit_waits_and_gpuaddr",
     """static VkResult
kgsl_lpac_submit(struct tu_queue *queue,
                 const struct tu_cs_entry *entries,
                 unsigned num_entries,
                 bool wait_gfx, uint32_t wait_gfx_ts,
                 uint32_t *out_lpac_ts)
{
   if (!queue->lpac_queue_id || num_entries == 0)
      return VK_SUCCESS;

   struct kgsl_command_object stack_cmds[64];
   struct kgsl_command_object *cmds = stack_cmds;
   if (num_entries > 64) {
      cmds = static_cast<struct kgsl_command_object *>(
         malloc(num_entries * sizeof(struct kgsl_command_object)));
      if (!cmds)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   for (unsigned i = 0; i < num_entries; i++) {
      cmds[i] = (struct kgsl_command_object) {
         .offset = entries[i].offset,
         .gpuaddr = entries[i].bo->iova,
         .size = entries[i].size,
         .flags = KGSL_CMDLIST_IB,
         .id = entries[i].bo->gem_handle,
      };
   }

   struct kgsl_cmd_syncpoint_timestamp ts = {
      .context_id = queue->msm_queue_id,
      .timestamp = wait_gfx_ts,
   };
   struct kgsl_command_syncpoint sync = {
      .type = KGSL_CMD_SYNCPOINT_TYPE_TIMESTAMP,
      .priv = reinterpret_cast<uintptr_t>(&ts),
      .size = sizeof(ts),
   };

   struct kgsl_gpu_command req = {
      .flags = KGSL_CMDBATCH_SUBMIT_IB_LIST,
      .cmdlist = reinterpret_cast<uintptr_t>(cmds),
      .cmdsize = sizeof(struct kgsl_command_object),
      .numcmds = num_entries,
      .synclist = wait_gfx ? reinterpret_cast<uintptr_t>(&sync) : 0,
      .syncsize = sizeof(sync),
      .numsyncs = wait_gfx ? 1u : 0u,
      .context_id = queue->lpac_queue_id,
   };

   int ret = safe_ioctl(queue->device->physical_device->local_fd,
                        IOCTL_KGSL_GPU_COMMAND, &req);
   const int error = errno;
   if (cmds != stack_cmds)
      free(cmds);
   if (ret) {
      fprintf(stderr, "[TU_LPAC] lpac_submit failed: %s (num_entries=%u wait_gfx=%d ts=%u)\\n",
              strerror(error), num_entries, wait_gfx ? 1 : 0, wait_gfx_ts);
      return vk_device_set_lost(&queue->device->vk, "lpac submit failed: %s\\n", strerror(error));
   }

   queue->lpac_last_ts = req.timestamp;
   queue->has_lpac_last_ts = true;
   if (out_lpac_ts)
      *out_lpac_ts = req.timestamp;
   return VK_SUCCESS;
}""",
     """static VkResult
kgsl_lpac_submit(struct tu_queue *queue,
                 const struct tu_cs_entry *entries,
                 unsigned num_entries,
                 struct vk_sync_wait *waits, uint32_t wait_count,
                 bool wait_gfx, uint32_t wait_gfx_ts,
                 uint32_t *out_lpac_ts)
{
   if (!queue->lpac_queue_id || num_entries == 0)
      return VK_SUCCESS;

   struct kgsl_command_object stack_cmds[64];
   struct kgsl_command_object *cmds = stack_cmds;
   if (num_entries > 64) {
      cmds = static_cast<struct kgsl_command_object *>(
         malloc(num_entries * sizeof(struct kgsl_command_object)));
      if (!cmds)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   for (unsigned i = 0; i < num_entries; i++) {
      cmds[i] = (struct kgsl_command_object) {
         .offset = 0,
         .gpuaddr = entries[i].bo->iova + entries[i].offset,
         .size = entries[i].size,
         .flags = KGSL_CMDLIST_IB,
         .id = entries[i].bo->gem_handle,
      };
   }

   /* PONS v135: LPAC v2 Bug #2 fix — forward external Vulkan wait semaphores
    * onto the LPAC submit so LPAC never bypasses an un-waited vk_submit->waits. */
   struct kgsl_syncobj wait_sync;
   kgsl_syncobj_init(&wait_sync, true);
   if (wait_count > 0 && waits != NULL) {
      const struct kgsl_syncobj *wait_semaphores[wait_count];
      for (uint32_t i = 0; i < wait_count; i++) {
         wait_semaphores[i] = &container_of(waits[i].sync, struct vk_kgsl_syncobj, vk)->syncobj;
      }
      VkResult res = kgsl_syncobj_merge(queue->device, wait_semaphores, wait_count, &wait_sync);
      if (res != VK_SUCCESS) {
         if (cmds != stack_cmds)
            free(cmds);
         return res;
      }
      assert(wait_sync.state != KGSL_SYNCOBJ_STATE_UNSIGNALED);
   }

   struct kgsl_cmd_syncpoint_timestamp ext_ts_sp;
   struct kgsl_cmd_syncpoint_fence ext_fn_sp;
   struct kgsl_cmd_syncpoint_timestamp gfx_ts_sp;
   struct kgsl_command_syncpoint syncs[2] = {};
   uint32_t num_syncs = 0;
   bool gfx_merged = false;

   switch (wait_sync.state) {
   case KGSL_SYNCOBJ_STATE_SIGNALED:
      break;
   case KGSL_SYNCOBJ_STATE_TS:
      ext_ts_sp.context_id = wait_sync.queue->msm_queue_id;
      ext_ts_sp.timestamp = wait_sync.timestamp;
      if (wait_gfx && wait_sync.queue == queue) {
         ext_ts_sp.timestamp = max_ts(ext_ts_sp.timestamp, wait_gfx_ts);
         gfx_merged = true;
      }
      syncs[num_syncs].type = KGSL_CMD_SYNCPOINT_TYPE_TIMESTAMP;
      syncs[num_syncs].priv = reinterpret_cast<uintptr_t>(&ext_ts_sp);
      syncs[num_syncs].size = sizeof(ext_ts_sp);
      num_syncs++;
      break;
   case KGSL_SYNCOBJ_STATE_FD:
      ext_fn_sp.fd = wait_sync.fd;
      syncs[num_syncs].type = KGSL_CMD_SYNCPOINT_TYPE_FENCE;
      syncs[num_syncs].priv = reinterpret_cast<uintptr_t>(&ext_fn_sp);
      syncs[num_syncs].size = sizeof(ext_fn_sp);
      num_syncs++;
      break;
   default:
      UNREACHABLE("invalid syncobj state");
   }

   if (wait_gfx && !gfx_merged) {
      gfx_ts_sp.context_id = queue->msm_queue_id;
      gfx_ts_sp.timestamp = wait_gfx_ts;
      syncs[num_syncs].type = KGSL_CMD_SYNCPOINT_TYPE_TIMESTAMP;
      syncs[num_syncs].priv = reinterpret_cast<uintptr_t>(&gfx_ts_sp);
      syncs[num_syncs].size = sizeof(gfx_ts_sp);
      num_syncs++;
   }

   struct kgsl_gpu_command req = {
      .flags = KGSL_CMDBATCH_SUBMIT_IB_LIST,
      .cmdlist = reinterpret_cast<uintptr_t>(cmds),
      .cmdsize = sizeof(struct kgsl_command_object),
      .numcmds = num_entries,
      .synclist = num_syncs ? reinterpret_cast<uintptr_t>(syncs) : 0,
      .syncsize = sizeof(syncs[0]),
      .numsyncs = num_syncs,
      .context_id = queue->lpac_queue_id,
   };

   int ret = safe_ioctl(queue->device->physical_device->local_fd,
                        IOCTL_KGSL_GPU_COMMAND, &req);
   const int error = errno;
   kgsl_syncobj_destroy(&wait_sync);
   if (cmds != stack_cmds)
      free(cmds);
   if (ret) {
      fprintf(stderr, "[TU_LPAC] lpac_submit failed: %s (num_entries=%u waits=%u wait_gfx=%d ts=%u)\\n",
              strerror(error), num_entries, wait_count, wait_gfx ? 1 : 0, wait_gfx_ts);
      return vk_device_set_lost(&queue->device->vk, "lpac submit failed: %s\\n", strerror(error));
   }

   queue->lpac_last_ts = req.timestamp;
   queue->has_lpac_last_ts = true;
   if (out_lpac_ts)
      *out_lpac_ts = req.timestamp;
   return VK_SUCCESS;
}"""),
    ("kgsl_empty_gfx_nop_ib",
     """   if (submit->commands.size == 0 && submit->bind_cmds.size == 0) {
      /* This handles the case where we have a wait and no commands to submit.""",
     """   /* PONS v135: LPAC v2 Bug #1 fix — when wait_lpac is true and GFX has 0 commands,
    * NEVER take the empty-GFX fast path (which drops wait_lpac and signals DXVK's
    * submit fence early -> UAF while LPAC executes -> EDEADLK). Inject a 2-dword
    * CP_NOP GFX IB1 from device->global_bo so GFX waits on lpac_ts, advances
    * queue->fence monotonically, and keeps all signal syncobjs ordered after LPAC. */
   if (pons_lpac_v2() && wait_lpac && queue->lpac_queue_id &&
       submit->commands.size == 0 && submit->bind_cmds.size == 0) {
      struct kgsl_command_object *nop_cmd = static_cast<struct kgsl_command_object *>(
         util_dynarray_grow(&submit->commands, struct kgsl_command_object, 1));
      *nop_cmd = (struct kgsl_command_object) {
         .offset = 0,
         .gpuaddr = queue->device->global_bo->iova + gb_offset(lpac_nop_ib),
         .size = 2 * sizeof(uint32_t),
         .flags = KGSL_CMDLIST_IB,
         .id = queue->device->global_bo->gem_handle,
      };
      queue->lpac_empty_gfx_nop_submits++;
   }

   if (submit->commands.size == 0 && submit->bind_cmds.size == 0) {
      /* This handles the case where we have a wait and no commands to submit."""),
])

# 6. tu_cmd_buffer.h: add LPAC v2 + Cloth fields & tu_lpac_seal_why declaration
patch_file("tu_cmd_buffer.h", [
    ("cmd_lpac_v2_fields",
     """   bool lpac_trace_done;
   bool has_3d_scene_depth_rp;""",
     """   bool lpac_trace_done;
   bool has_3d_scene_depth_rp;
   /* PONS v135: LPAC v2 + Cloth/Skinning pass-through state */
   BITMASK_ENUM(tu_cmd_flush_bits) lpac_flush_bits;
   bool lpac_saw_img_xfer;
   bool lpac_has_gfx_side_ops;
   bool lpac_has_gfx_compute;
   bool lpac_has_gfx_buf_write;
   bool lpac_has_gfx_img_op;
   bool lpac_b2i_src_overflow;
   uint32_t lpac_b2i_src_count;
   uint64_t lpac_b2i_src_lo[16];
   uint64_t lpac_b2i_src_hi[16];
   uint32_t lpac_cloth_dispatches;
   uint32_t lpac_bypassed_img_xfers;
   const char *lpac_seal_reason;"""),
    ("cmd_lpac_seal_why_decl",
     """void tu_lpac_seal(struct tu_cmd_buffer *cmd);""",
     """void tu_lpac_seal(struct tu_cmd_buffer *cmd);
static inline void tu_lpac_seal_why(struct tu_cmd_buffer *cmd, const char *reason) {
   if (!cmd->lpac_sealed) {
      if (!cmd->lpac_seal_reason)
         cmd->lpac_seal_reason = reason;
      tu_lpac_seal(cmd);
   }
}"""),
])

# 7. tu_cmd_buffer.cc
patch_file("tu_cmd_buffer.cc", [
    ("init_lpac_cs_bindless_inval",
     """   tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .cs_state = true,
         .cs_uav = true,
         .cs_shared_const = true,
         .cs_bindless = CHIP == A6XX ? 0x1f : 0xff));
   tu_set_render_mode<CHIP>(cs, {RM6_COMPUTE});
   tu_cs_emit_wfi(cs);""",
     """   tu_cs_emit_regs(cs, SP_UPDATE_CNTL(CHIP,
         .cs_state = true,
         .cs_uav = true,
         .cs_shared_const = true,
         .cs_bindless = CHIP == A6XX ? 0x1f : 0xff));
   /* PONS v135: LPAC v2 Bug #3 fix — start every LPAC IB1 with clean CS bindless caches */
   if (pons_lpac_v2())
      tu_cs_emit_regs(cs, A6XX_SP_CS_BINDLESS_INVALIDATE(1));
   tu_set_render_mode<CHIP>(cs, {RM6_COMPUTE});
   tu_cs_emit_wfi(cs);"""),
    ("lpac_flushes_separate_bits",
     """   struct tu_cache_state *cache = &cmd->state.cache;
   BITMASK_ENUM(tu_cmd_flush_bits) flushes = cache->flush_bits;
   if (!flushes)
      return;
   BITMASK_ENUM(tu_cmd_flush_bits) lpac_mask =
      TU_CMD_FLAG_CACHE_CLEAN | TU_CMD_FLAG_CACHE_INVALIDATE |
      TU_CMD_FLAG_BINDLESS_DESCRIPTOR_INVALIDATE |
      TU_CMD_FLAG_WAIT_FOR_IDLE | TU_CMD_FLAG_WAIT_FOR_ME |
      TU_CMD_FLAG_WAIT_MEM_WRITES | TU_CMD_FLAG_CCHE_INVALIDATE;
   BITMASK_ENUM(tu_cmd_flush_bits) lf = flushes & lpac_mask;
   cache->flush_bits &= ~lpac_mask;""",
     """   struct tu_cache_state *cache = &cmd->state.cache;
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
      return;"""),
    ("lpac_seal_cche_inval",
     """   cmd->state.cache.flush_bits |= TU_CMD_FLAG_CACHE_INVALIDATE | TU_CMD_FLAG_WAIT_FOR_IDLE;
   cmd->state.cs_pipeline_dirty = true;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;""",
     """   cmd->state.cache.flush_bits |= TU_CMD_FLAG_CACHE_INVALIDATE | TU_CMD_FLAG_WAIT_FOR_IDLE;
   if (pons_lpac_v2())
      cmd->state.cache.flush_bits |= TU_CMD_FLAG_CCHE_INVALIDATE;
   cmd->state.cs_pipeline_dirty = true;
   cmd->state.dirty |= TU_CMD_DIRTY_COMPUTE_DESC_SETS;"""),
    ("cmd_render_seal_why",
     """   if (__builtin_expect(!cmd_buffer->lpac_sealed, 0))
      tu_lpac_seal(cmd_buffer);""",
     """   if (__builtin_expect(!cmd_buffer->lpac_sealed, 0))
      tu_lpac_seal_why(cmd_buffer, "RP");"""),
    ("reset_cmd_lpac_v2_fields",
     """   cmd_buffer->lpac_active = false;
   cmd_buffer->lpac_started = false;
   cmd_buffer->lpac_sealed = true;
   cmd_buffer->has_3d_scene_depth_rp = false;""",
     """   cmd_buffer->lpac_active = false;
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
   cmd_buffer->lpac_seal_reason = NULL;"""),
    ("begin_cmd_lpac_v2_fields",
     """   cmd_buffer->lpac_trace_len = 0;
   cmd_buffer->lpac_trace_done = false;""",
     """   cmd_buffer->lpac_trace_len = 0;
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
   cmd_buffer->lpac_seal_reason = NULL;"""),
    ("cmd_end_seal_why",
     """   if (!cmd_buffer->lpac_sealed)
      tu_lpac_seal(cmd_buffer);""",
     """   if (!cmd_buffer->lpac_sealed)
      tu_lpac_seal_why(cmd_buffer, "cmd_end");"""),
    ("exec_cmds_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VkResult result;

   assert(commandBufferCount > 0);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "ExecuteCommands"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_buf_write = true;
   VkResult result;

   assert(commandBufferCount > 0);"""),
    ("dispatch_buf_only_classifier",
     """template <chip CHIP>
static void
tu_dispatch(struct tu_cmd_buffer *cmd,
            const struct tu_dispatch_info *info)
{
   if (!info->indirect &&
       (info->blocks[0] == 0 || info->blocks[1] == 0 || info->blocks[2] == 0))
      return;

   struct tu_shader *shader = cmd->state.shaders[MESA_SHADER_COMPUTE];
   bool use_lpac = cmd->lpac_active && !cmd->lpac_sealed &&
                   !info->indirect &&
                   shader && !shader->variant->info.uses_ray_intersection &&
                   !cmd->device->dbg_renderpass_stomp_cs;
   if (!use_lpac && !cmd->lpac_sealed)
      tu_lpac_seal(cmd);
   if (__builtin_expect(PONS_FUSE_WATCH(cmd), 0))
      pons_lpac_trace(cmd, use_lpac ? "D" : (info->indirect ? "di" : "d"));""",
     """/* PONS v135: LPAC v2 Stage 2 — provably sound buffer-only compute classifier.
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
      pons_lpac_trace(cmd, use_lpac ? "D" : (info->indirect ? "di" : "d"));"""),
    ("dispatch_cloth_counter",
     """      cmd->lpac_dispatches++;
      cmd->lpac_total_wgs += (uint64_t)info->blocks[0] * info->blocks[1] * info->blocks[2];""",
     """      cmd->lpac_dispatches++;
      if (cmd->lpac_saw_img_xfer)
         cmd->lpac_cloth_dispatches++;
      cmd->lpac_total_wgs += (uint64_t)info->blocks[0] * info->blocks[1] * info->blocks[2];"""),
    ("barrier_mirror_lpac_flushes",
     """      pons_bt_record(srcStage, dstStage, (uint32_t)src_flags, (uint32_t)dst_flags, (uint32_t)cache->flush_bits, cmd->state.pass != NULL, gmem);
   }
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdPipelineBarrier2""",
     """      pons_bt_record(srcStage, dstStage, (uint32_t)src_flags, (uint32_t)dst_flags, (uint32_t)cache->flush_bits, cmd->state.pass != NULL, gmem);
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
tu_CmdPipelineBarrier2"""),
    ("cond_render_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);

   cmd->state.predication_active = true;""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "CondRender"); pons_lpac_trace(cmd, __func__);

   cmd->state.predication_active = true;"""),
    ("write_buf_marker_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_buffer, buffer, dstBuffer);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "WriteBufMarker"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_buf_write = true;
   VK_FROM_HANDLE(tu_buffer, buffer, dstBuffer);"""),
])

# 8. tu_clear_blit.cc
patch_file("tu_clear_blit.cc", [
    ("blit_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_image, src_image, pBlitImageInfo->srcImage);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "BlitImage2"); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_image, src_image, pBlitImageInfo->srcImage);"""),
    ("copy_buf2img_bypass",
     """   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_image, dst_image, pCopyBufferToImageInfo->dstImage);
   if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */
      pons_rt_xfer(cmd, "COPY_BUF2IMG", NULL, dst_image);
   VK_FROM_HANDLE(tu_buffer, src_buffer, pCopyBufferToImageInfo->srcBuffer);""",
     """   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_image, dst_image, pCopyBufferToImageInfo->dstImage);
   VK_FROM_HANDLE(tu_buffer, src_buffer, pCopyBufferToImageInfo->srcBuffer);
   /* PONS v135: LPAC v2 Stage 2 (TU_LPAC_CLOTH=1) — let COPY_BUF2IMG record onto
    * GFX cmd->cs without sealing lpac_cs, and track srcBuffer VA ranges so later
    * buffer-only compute dispatches (Cloth/Skinning) are proven disjoint. */
   if (pons_lpac_cloth() && cmd->lpac_active && !cmd->lpac_sealed && !cmd->state.pass) {
      if (!cmd->lpac_saw_img_xfer) {
         cmd->state.cache.flush_bits |= TU_CMD_FLAG_CACHE_INVALIDATE | TU_CMD_FLAG_WAIT_FOR_IDLE;
         cmd->lpac_flush_bits |= TU_CMD_FLAG_CACHE_CLEAN | TU_CMD_FLAG_CACHE_INVALIDATE | TU_CMD_FLAG_WAIT_FOR_IDLE;
      }
      cmd->lpac_saw_img_xfer = true;
      cmd->lpac_has_gfx_side_ops = true;
      cmd->lpac_bypassed_img_xfers++;
      uint64_t slo = vk_buffer_address(&src_buffer->vk, 0);
      uint64_t shi = slo + src_buffer->vk.size;
      if (shi < slo) {
         cmd->lpac_b2i_src_overflow = true;
      } else {
         bool merged = false;
         for (uint32_t r = 0; r < cmd->lpac_b2i_src_count; r++) {
            if (slo <= cmd->lpac_b2i_src_hi[r] && shi >= cmd->lpac_b2i_src_lo[r]) {
               cmd->lpac_b2i_src_lo[r] = MIN2(cmd->lpac_b2i_src_lo[r], slo);
               cmd->lpac_b2i_src_hi[r] = MAX2(cmd->lpac_b2i_src_hi[r], shi);
               merged = true;
               break;
            }
         }
         if (!merged) {
            if (cmd->lpac_b2i_src_count < ARRAY_SIZE(cmd->lpac_b2i_src_lo)) {
               cmd->lpac_b2i_src_lo[cmd->lpac_b2i_src_count] = slo;
               cmd->lpac_b2i_src_hi[cmd->lpac_b2i_src_count] = shi;
               cmd->lpac_b2i_src_count++;
            } else {
               cmd->lpac_b2i_src_overflow = true;
            }
         }
      }
   } else if (!cmd->lpac_sealed) {
      tu_lpac_seal_why(cmd, "CopyBufferToImage2");
   }
   cmd->lpac_has_gfx_img_op = true;
   pons_lpac_trace(cmd, __func__);
   if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */
      pons_rt_xfer(cmd, "COPY_BUF2IMG", NULL, dst_image);"""),
    ("copy_img2buf_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_image, src_image, pCopyImageToBufferInfo->srcImage);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "CopyImageToBuffer2"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_buf_write = true;
   VK_FROM_HANDLE(tu_image, src_image, pCopyImageToBufferInfo->srcImage);"""),
    ("copy_img_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_image, src_image, pCopyImageInfo->srcImage);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "CopyImage2"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_img_op = true;
   VK_FROM_HANDLE(tu_image, src_image, pCopyImageInfo->srcImage);"""),
    ("cs_buf_op_setup_v2",
     """   bool use_lpac = cmd->lpac_active && !cmd->lpac_sealed && pons_lpac_route_copy();
   if (__builtin_expect(PONS_FUSE_WATCH(cmd), 0))
      pons_lpac_trace(cmd, use_lpac ? "C" : "c");
   if (!use_lpac && !cmd->lpac_sealed)
      tu_lpac_seal(cmd);""",
     """   bool use_lpac = cmd->lpac_active && !cmd->lpac_sealed &&
                   pons_lpac_route_copy() && !cmd->lpac_saw_img_xfer;
   if (__builtin_expect(PONS_FUSE_WATCH(cmd), 0))
      pons_lpac_trace(cmd, use_lpac ? "C" : "c");
   if (!use_lpac && !cmd->lpac_sealed)
      tu_lpac_seal_why(cmd, "CopyBufCS");
   if (!use_lpac)
      cmd->lpac_has_gfx_buf_write = true;"""),
    ("copy_buf_r2d_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   bool unaligned_store = false;
   uint32_t total_size = 0;""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "CopyBuffer2"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_buf_write = true;
   bool unaligned_store = false;
   uint32_t total_size = 0;"""),
    ("update_buf_r2d_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   copy_buffer<CHIP>(cmd, vk_buffer_address(&buffer->vk, dstOffset),""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "UpdateBuffer"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_buf_write = true;
   copy_buffer<CHIP>(cmd, vk_buffer_address(&buffer->vk, dstOffset),"""),
    ("fill_buf_r2d_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   cmd->state.buf_transfer_ccu_dirty = true;""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "FillBuffer"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_buf_write = true;
   cmd->state.buf_transfer_ccu_dirty = true;"""),
    ("resolve_img_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_image, src_image, pResolveImageInfo->srcImage);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "ResolveImage2"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_img_op = true;
   VK_FROM_HANDLE(tu_image, src_image, pResolveImageInfo->srcImage);"""),
    ("clear_color_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_image, image, image_h);
   if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */
      pons_rt_xfer(cmd, "CLEAR_COLOR", NULL, image);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "ClearColorImage"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_img_op = true;
   VK_FROM_HANDLE(tu_image, image, image_h);
   if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */
      pons_rt_xfer(cmd, "CLEAR_COLOR", NULL, image);"""),
    ("clear_ds_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_image, image, image_h);
   if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */
      pons_rt_xfer(cmd, "CLEAR_DS", NULL, image);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "ClearDSImage"); pons_lpac_trace(cmd, __func__);
   cmd->lpac_has_gfx_img_op = true;
   VK_FROM_HANDLE(tu_image, image, image_h);
   if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */
      pons_rt_xfer(cmd, "CLEAR_DS", NULL, image);"""),
])

# 9. tu_event.cc: Stage 2 SetEvent2 pass-through onto GFX cmd->cs; ResetEvent2 & WaitEvents2 seal
patch_file("tu_event.cc", [
    ("set_event2_bypass",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_event, event, _event);
   VkPipelineStageFlags2 src_stage_mask =""",
     """   /* PONS v135: Stage 2 (TU_LPAC_CLOTH=1) — SetEvent2 stays on GFX cmd->cs
    * (which executes strictly AFTER lpac_cs completes), so signaling the event
    * on GFX guarantees all LPAC + prior GFX work is done. Never emits on lpac_cs. */
   if (pons_lpac_cloth() && cmd->lpac_active && !cmd->lpac_sealed && !cmd->state.pass) {
      cmd->lpac_has_gfx_side_ops = true;
   } else if (!cmd->lpac_sealed) {
      tu_lpac_seal_why(cmd, "SetEvent2");
   }
   pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_event, event, _event);
   VkPipelineStageFlags2 src_stage_mask ="""),
    ("reset_event2_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_event, event, _event);

   tu_write_event<CHIP>(cmd, event, stageMask, 0);""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "ResetEvent2"); pons_lpac_trace(cmd, __func__);
   VK_FROM_HANDLE(tu_event, event, _event);

   tu_write_event<CHIP>(cmd, event, stageMask, 0);"""),
    ("wait_events2_seal_why",
     """   if (!cmd->lpac_sealed) tu_lpac_seal(cmd); pons_lpac_trace(cmd, __func__);
   struct tu_cs *cs = cmd->state.pass ? &cmd->draw_cs : &cmd->cs;""",
     """   if (!cmd->lpac_sealed) tu_lpac_seal_why(cmd, "WaitEvents2"); pons_lpac_trace(cmd, __func__);
   struct tu_cs *cs = cmd->state.pass ? &cmd->draw_cs : &cmd->cs;"""),
])

# 10. tu_query_pool.cc
patch_file("tu_query_pool.cc", [
    ("copy_query_seal_why",
     """   if (!cmdbuf->lpac_sealed) tu_lpac_seal(cmdbuf); pons_lpac_trace(cmdbuf, __func__);
   VK_FROM_HANDLE(tu_query_pool, pool, queryPool);
   VK_FROM_HANDLE(tu_buffer, buffer, dstBuffer);""",
     """   if (!cmdbuf->lpac_sealed) tu_lpac_seal_why(cmdbuf, "CopyQueryPoolResults"); pons_lpac_trace(cmdbuf, __func__);
   cmdbuf->lpac_has_gfx_buf_write = true;
   VK_FROM_HANDLE(tu_query_pool, pool, queryPool);
   VK_FROM_HANDLE(tu_buffer, buffer, dstBuffer);"""),
    ("reset_query_seal_why",
     """   if (!cmdbuf->lpac_sealed) tu_lpac_seal(cmdbuf); pons_lpac_trace(cmdbuf, __func__);
   VK_FROM_HANDLE(tu_query_pool, pool, queryPool);

   switch (pool->vk.query_type) {""",
     """   if (!cmdbuf->lpac_sealed) tu_lpac_seal_why(cmdbuf, "ResetQueryPool"); pons_lpac_trace(cmdbuf, __func__);
   VK_FROM_HANDLE(tu_query_pool, pool, queryPool);

   switch (pool->vk.query_type) {"""),
    ("begin_query_stat_bypass",
     """   VK_FROM_HANDLE(tu_cmd_buffer, cmdbuf, commandBuffer);
   if (!cmdbuf->lpac_sealed) tu_lpac_seal(cmdbuf);
   VK_FROM_HANDLE(tu_query_pool, pool, queryPool);
   assert(query < pool->size);""",
     """   VK_FROM_HANDLE(tu_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(tu_query_pool, pool, queryPool);
   assert(query < pool->size);
   /* PONS v135: Stage 2 (TU_LPAC_CLOTH=1) — keep PIPELINE_STATISTICS queries on
    * GFX cmd->cs (emit_begin_stat_query uses GFX-only counter/pred packets and
    * NEVER emits on lpac_cs) without sealing lpac_cs. All other query types seal. */
   if (pons_lpac_cloth() && cmdbuf->lpac_active && !cmdbuf->lpac_sealed &&
       !cmdbuf->state.pass && pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      cmdbuf->lpac_has_gfx_side_ops = true;
   } else if (!cmdbuf->lpac_sealed) {
      tu_lpac_seal_why(cmdbuf, "BeginQuery");
   }"""),
    ("end_query_stat_bypass",
     """   VK_FROM_HANDLE(tu_cmd_buffer, cmdbuf, commandBuffer);
   if (!cmdbuf->lpac_sealed) tu_lpac_seal(cmdbuf); pons_lpac_trace(cmdbuf, __func__);
   VK_FROM_HANDLE(tu_query_pool, pool, queryPool);
   assert(query < pool->size);""",
     """   VK_FROM_HANDLE(tu_cmd_buffer, cmdbuf, commandBuffer);
   VK_FROM_HANDLE(tu_query_pool, pool, queryPool);
   assert(query < pool->size);
   if (pons_lpac_cloth() && cmdbuf->lpac_active && !cmdbuf->lpac_sealed &&
       !cmdbuf->state.pass && pool->vk.query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS) {
      cmdbuf->lpac_has_gfx_side_ops = true;
   } else if (!cmdbuf->lpac_sealed) {
      tu_lpac_seal_why(cmdbuf, "EndQuery");
   }
   pons_lpac_trace(cmdbuf, __func__);"""),
    ("write_ts_seal_why",
     """      tu_lpac_seal(cmd);
   }

   /* Inside a render pass, just write the timestamp multiple times so that""",
     """      tu_lpac_seal_why(cmd, "WriteTimestamp2");
   }

   /* Inside a render pass, just write the timestamp multiple times so that"""),
])

# 11. tu_queue.cc
patch_file("tu_queue.cc", [
    ("queue_lpac_v2_scheduler",
     """      bool has_pending_gfx = false;
      bool submit_had_postfx_split = false;
      bool submit_had_3d_depth = false;

      auto flush_gfx_chunk = [&](bool is_final) -> VkResult {
         VkResult r = device->instance->knl->gfx_submit_with_lpac_wait(
            queue, submit,
            first_gfx_sub ? vk_submit->waits : NULL,
            first_gfx_sub ? vk_submit->wait_count : 0,
            is_final ? vk_submit->signals : NULL,
            is_final ? vk_submit->signal_count : 0,
            NULL,
            pending_lpac_wait, pending_lpac_ts);
         first_gfx_sub = false;
         pending_lpac_wait = false;
         has_pending_gfx = false;
         return r;
      };

      for (uint32_t i = 0; i < cmdbuf_count; i++) {
         struct tu_cmd_buffer *cmd = cmd_buffers[i];
         if (cmd->has_3d_scene_depth_rp)
            submit_had_3d_depth = true;

         if (cmd->lpac_started && cmd->lpac_cs.entry_count > 0) {
            bool can_overlap = (mode >= 2) && queue->postfx_active_window &&
                               queue->has_gfx_geom_done_ts &&
                               (cmd->lpac_total_wgs >= min_wgs);
            bool do_offload = (mode == 1 && cmd->lpac_total_wgs >= min_wgs) || can_overlap;
            if (do_log && (cmd->lpac_dispatches > 0 || cmd->lpac_copy_ops > 0)) {
               Dl_info di = {};
               unsigned long ra_off = (unsigned long)cmd->lpac_seal_ra;
               if (cmd->lpac_seal_ra && dladdr((void *)cmd->lpac_seal_ra, &di) && di.dli_fbase)
                  ra_off -= (unsigned long)(uintptr_t)di.dli_fbase;
               fprintf(stderr, "[TU_LPAC] sub=%u cb=%u/%u seal_ra=+0x%lx post_disp=%u post_wgs=%llu ts=%u disp=%u copy=%u wgs=%llu offload=%d overlap=%d postfx_win=%d split=%u 3d=%d\\n",
                       device->submit_count, i, cmdbuf_count, ra_off,
                       cmd->lpac_post_seal_disp, (unsigned long long)cmd->lpac_post_seal_wgs,
                       cmd->lpac_ts_ops,
                       cmd->lpac_dispatches, cmd->lpac_copy_ops,
                       (unsigned long long)cmd->lpac_total_wgs,
                       do_offload ? 1 : 0, can_overlap ? 1 : 0,
                       queue->postfx_active_window ? 1 : 0,
                       cmd->postfx_split_entry, cmd->has_3d_scene_depth_rp ? 1 : 0);
               if (cmd->lpac_post_seal_disp > 0)
                  pons_lpac_trace_print(cmd, device->submit_count, i);
            }
            if (do_offload) {
               /* v119b: GFX work recorded earlier in this same vkQueueSubmit (e.g. a
                * DXVK init/upload cmdbuf) may produce data the LPAC prefix consumes:
                * in that case LPAC must wait for it, not just for Frame N geometry. */
               bool flushed_gfx_here = has_pending_gfx;
               if (has_pending_gfx) {
                  result = flush_gfx_chunk(false);
                  if (result != VK_SUCCESS) { mtx_unlock(&device->submit_mutex); goto out; }
                  tu_submit_finish(device, submit);
                  submit = tu_submit_create(device);
                  if (!submit) { mtx_unlock(&device->submit_mutex); result = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail_create_submit; }
               }
               bool wait_gfx = false;
               uint32_t wait_gfx_ts = 0;
               if (can_overlap && !flushed_gfx_here) {
                  wait_gfx = true;
                  wait_gfx_ts = queue->gfx_geom_done_ts;
                  queue->postfx_active_window = false;
               } else if (can_overlap && queue->fence >= 0) {
                  wait_gfx = true;
                  wait_gfx_ts = (uint32_t)queue->fence;
                  queue->postfx_active_window = false;
                  if (do_log)
                     fprintf(stderr, "[TU_LPAC] sub=%u cb=%u overlap dg=1 (gfx flushed earlier in submit, wait fence=%u)\\n",
                             device->submit_count, i, wait_gfx_ts);
               } else if (queue->fence >= 0) {
                  wait_gfx = true;
                  wait_gfx_ts = (uint32_t)queue->fence;
               }
               uint32_t lpac_ts = 0;
               result = device->instance->knl->lpac_submit(
                  queue, cmd->lpac_cs.entries, cmd->lpac_cs.entry_count,
                  wait_gfx, wait_gfx_ts, &lpac_ts);
               if (result != VK_SUCCESS) { mtx_unlock(&device->submit_mutex); goto out; }
               pending_lpac_wait = true;
               pending_lpac_ts = lpac_ts;
            } else {
               submit_add_entries(device, submit, &dump_cmds,
                                  cmd->lpac_cs.entries, cmd->lpac_cs.entry_count);
               has_pending_gfx = true;
            }
         } else if (do_log && cmd->postfx_split_entry > 0) {
            fprintf(stderr, "[TU_LPAC] sub=%u cb=%u/%u split=%u entries=%u 3d=%d (no lpac prefix)\\n",
                    device->submit_count, i, cmdbuf_count, cmd->postfx_split_entry,
                    cmd->cs.entry_count, cmd->has_3d_scene_depth_rp ? 1 : 0);
         }

         if (mode >= 2 && cmd->postfx_split_entry > 0 && cmd->postfx_split_entry < cmd->cs.entry_count) {
            /* Part A: everything up to end of Transparents */
            submit_add_entries(device, submit, &dump_cmds,
                               cmd->cs.entries, cmd->postfx_split_entry);
            has_pending_gfx = true;
            result = flush_gfx_chunk(false);
            if (result != VK_SUCCESS) { mtx_unlock(&device->submit_mutex); goto out; }
            queue->gfx_geom_done_ts = (uint32_t)queue->fence;
            queue->has_gfx_geom_done_ts = true;
            queue->postfx_active_window = true;
            submit_had_postfx_split = true;
            if (do_log) {
               fprintf(stderr, "[TU_LPAC] SPLIT sub=%u geom_done_ts=%u partB_entries=%u\\n",
                       device->submit_count, queue->gfx_geom_done_ts,
                       cmd->cs.entry_count - cmd->postfx_split_entry);
            }
            tu_submit_finish(device, submit);
            submit = tu_submit_create(device);
            if (!submit) { mtx_unlock(&device->submit_mutex); result = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail_create_submit; }
            /* Part B: 19ms pure screen-space Post-FX */
            submit_add_entries(device, submit, &dump_cmds,
                               cmd->cs.entries + cmd->postfx_split_entry,
                               cmd->cs.entry_count - cmd->postfx_split_entry);
            has_pending_gfx = true;
         } else if (cmd->cs.entry_count > 0) {
            submit_add_entries(device, submit, &dump_cmds,
                               cmd->cs.entries, cmd->cs.entry_count);
            has_pending_gfx = true;
         }
      }

      autotune_cs = device->autotune->on_submit(cmd_buffers, cmdbuf_count);
      if (autotune_cs) {
         submit_add_entries(device, submit, &dump_cmds, autotune_cs->entries,
                            autotune_cs->entry_count);
         has_pending_gfx = true;
      }

      util_dynarray_fini(&dump_cmds);

      result = flush_gfx_chunk(true);
      if (result != VK_SUCCESS) {
         mtx_unlock(&device->submit_mutex);
         goto out;
      }

      if (!submit_had_postfx_split && submit_had_3d_depth) {
         queue->postfx_active_window = false;
      }""",
     """      bool v2 = pons_lpac_v2() != 0;
      bool has_pending_gfx = false;
      bool submit_had_postfx_split = false;
      bool submit_had_3d_depth = false;
      bool submit_had_non_ui_gfx = false;

      auto flush_gfx_chunk = [&](bool is_final) -> VkResult {
         VkResult r = device->instance->knl->gfx_submit_with_lpac_wait(
            queue, submit,
            first_gfx_sub ? vk_submit->waits : NULL,
            first_gfx_sub ? vk_submit->wait_count : 0,
            is_final ? vk_submit->signals : NULL,
            is_final ? vk_submit->signal_count : 0,
            NULL,
            pending_lpac_wait, pending_lpac_ts);
         first_gfx_sub = false;
         pending_lpac_wait = false;
         has_pending_gfx = false;
         return r;
      };

      for (uint32_t i = 0; i < cmdbuf_count; i++) {
         struct tu_cmd_buffer *cmd = cmd_buffers[i];
         if (cmd->has_3d_scene_depth_rp)
            submit_had_3d_depth = true;
         if (cmd->lpac_has_gfx_compute || cmd->lpac_has_gfx_buf_write || cmd->lpac_has_gfx_img_op)
            submit_had_non_ui_gfx = true;

         if (cmd->lpac_started && cmd->lpac_cs.entry_count > 0) {
            bool can_overlap = (mode >= 2) && queue->postfx_active_window &&
                               queue->has_gfx_geom_done_ts &&
                               (cmd->lpac_total_wgs >= min_wgs) &&
                               (!v2 || (cmd->lpac_dispatches > 0 && !has_pending_gfx));
            bool do_offload = (mode == 1 && cmd->lpac_total_wgs >= min_wgs) || can_overlap;
            if (do_log && (cmd->lpac_dispatches > 0 || cmd->lpac_copy_ops > 0)) {
               Dl_info di = {};
               unsigned long ra_off = (unsigned long)cmd->lpac_seal_ra;
               if (cmd->lpac_seal_ra && dladdr((void *)cmd->lpac_seal_ra, &di) && di.dli_fbase)
                  ra_off -= (unsigned long)(uintptr_t)di.dli_fbase;
               fprintf(stderr, "[TU_LPAC] sub=%u cb=%u/%u seal=%s(+0x%lx) post_disp=%u post_wgs=%llu ts=%u disp=%u cloth=%u b2i=%u copy=%u wgs=%llu offload=%d overlap=%d postfx_win=%d pg=%d waits=%u nop_sub=%u split=%u 3d=%d\\n",
                       device->submit_count, i, cmdbuf_count,
                       cmd->lpac_seal_reason ? cmd->lpac_seal_reason : "-", ra_off,
                       cmd->lpac_post_seal_disp, (unsigned long long)cmd->lpac_post_seal_wgs,
                       cmd->lpac_ts_ops,
                       cmd->lpac_dispatches, cmd->lpac_cloth_dispatches,
                       cmd->lpac_bypassed_img_xfers, cmd->lpac_copy_ops,
                       (unsigned long long)cmd->lpac_total_wgs,
                       do_offload ? 1 : 0, can_overlap ? 1 : 0,
                       queue->postfx_active_window ? 1 : 0,
                       has_pending_gfx ? 1 : 0,
                       first_gfx_sub ? vk_submit->wait_count : 0u,
                       queue->lpac_empty_gfx_nop_submits,
                       cmd->postfx_split_entry, cmd->has_3d_scene_depth_rp ? 1 : 0);
               if (cmd->lpac_post_seal_disp > 0)
                  pons_lpac_trace_print(cmd, device->submit_count, i);
            }
            if (do_offload) {
               /* v119b: GFX work recorded earlier in this same vkQueueSubmit (e.g. a
                * DXVK init/upload cmdbuf) may produce data the LPAC prefix consumes:
                * in that case LPAC must wait for it, not just for Frame N geometry. */
               bool flushed_gfx_here = has_pending_gfx;
               if (has_pending_gfx) {
                  result = flush_gfx_chunk(false);
                  if (result != VK_SUCCESS) { queue->postfx_active_window = false; mtx_unlock(&device->submit_mutex); goto out; }
                  tu_submit_finish(device, submit);
                  submit = tu_submit_create(device);
                  if (!submit) { queue->postfx_active_window = false; mtx_unlock(&device->submit_mutex); result = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail_create_submit; }
               }
               bool wait_gfx = false;
               uint32_t wait_gfx_ts = 0;
               if (can_overlap && !flushed_gfx_here) {
                  wait_gfx = true;
                  wait_gfx_ts = queue->gfx_geom_done_ts;
                  queue->postfx_active_window = false;
                  queue->postfx_submits_since_split = 0;
               } else if (can_overlap && queue->fence >= 0) {
                  wait_gfx = true;
                  wait_gfx_ts = (uint32_t)queue->fence;
                  queue->postfx_active_window = false;
                  queue->postfx_submits_since_split = 0;
                  if (do_log)
                     fprintf(stderr, "[TU_LPAC] sub=%u cb=%u overlap dg=1 (gfx flushed earlier in submit, wait fence=%u)\\n",
                             device->submit_count, i, wait_gfx_ts);
               } else if (queue->fence >= 0) {
                  wait_gfx = true;
                  wait_gfx_ts = (uint32_t)queue->fence;
               }
               uint32_t lpac_ts = 0;
               result = device->instance->knl->lpac_submit(
                  queue, cmd->lpac_cs.entries, cmd->lpac_cs.entry_count,
                  (v2 && first_gfx_sub) ? vk_submit->waits : NULL,
                  (v2 && first_gfx_sub) ? vk_submit->wait_count : 0,
                  wait_gfx, wait_gfx_ts, &lpac_ts);
               if (result != VK_SUCCESS) { queue->postfx_active_window = false; mtx_unlock(&device->submit_mutex); goto out; }
               pending_lpac_wait = true;
               pending_lpac_ts = lpac_ts;
            } else {
               submit_add_entries(device, submit, &dump_cmds,
                                  cmd->lpac_cs.entries, cmd->lpac_cs.entry_count);
               has_pending_gfx = true;
               if (cmd->lpac_dispatches > 0 || cmd->lpac_copy_ops > 0)
                  submit_had_non_ui_gfx = true;
            }
         } else if (do_log && cmd->postfx_split_entry > 0) {
            fprintf(stderr, "[TU_LPAC] sub=%u cb=%u/%u split=%u entries=%u 3d=%d (no lpac prefix)\\n",
                    device->submit_count, i, cmdbuf_count, cmd->postfx_split_entry,
                    cmd->cs.entry_count, cmd->has_3d_scene_depth_rp ? 1 : 0);
         }

         if (mode >= 2 && cmd->postfx_split_entry > 0 && cmd->postfx_split_entry < cmd->cs.entry_count) {
            /* Part A: everything up to end of Transparents */
            submit_add_entries(device, submit, &dump_cmds,
                               cmd->cs.entries, cmd->postfx_split_entry);
            has_pending_gfx = true;
            result = flush_gfx_chunk(false);
            if (result != VK_SUCCESS) { queue->postfx_active_window = false; mtx_unlock(&device->submit_mutex); goto out; }
            queue->gfx_geom_done_ts = (uint32_t)queue->fence;
            queue->has_gfx_geom_done_ts = true;
            queue->postfx_active_window = true;
            queue->postfx_submits_since_split = 0;
            submit_had_postfx_split = true;
            if (do_log) {
               fprintf(stderr, "[TU_LPAC] SPLIT sub=%u geom_done_ts=%u partB_entries=%u\\n",
                       device->submit_count, queue->gfx_geom_done_ts,
                       cmd->cs.entry_count - cmd->postfx_split_entry);
            }
            tu_submit_finish(device, submit);
            submit = tu_submit_create(device);
            if (!submit) { queue->postfx_active_window = false; mtx_unlock(&device->submit_mutex); result = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail_create_submit; }
            /* Part B: 19ms pure screen-space Post-FX */
            submit_add_entries(device, submit, &dump_cmds,
                               cmd->cs.entries + cmd->postfx_split_entry,
                               cmd->cs.entry_count - cmd->postfx_split_entry);
            has_pending_gfx = true;
         } else if (cmd->cs.entry_count > 0) {
            submit_add_entries(device, submit, &dump_cmds,
                               cmd->cs.entries, cmd->cs.entry_count);
            has_pending_gfx = true;
         }
      }

      autotune_cs = device->autotune->on_submit(cmd_buffers, cmdbuf_count);
      if (autotune_cs) {
         submit_add_entries(device, submit, &dump_cmds, autotune_cs->entries,
                            autotune_cs->entry_count);
         has_pending_gfx = true;
      }

      util_dynarray_fini(&dump_cmds);

      result = flush_gfx_chunk(true);
      if (result != VK_SUCCESS) {
         queue->postfx_active_window = false;
         mtx_unlock(&device->submit_mutex);
         goto out;
      }

      if (v2) {
         /* PONS v135: Bug #2 fix — clear postfx_active_window on ANY intervening
          * non-UI/Present GFX submit (3D depth, GFX compute, buffer write, image op)
          * or after >2 intervening UI/Present submits so gfx_geom_done_ts never goes stale. */
         if (!submit_had_postfx_split && queue->postfx_active_window) {
            if (submit_had_3d_depth || submit_had_non_ui_gfx) {
               queue->postfx_active_window = false;
               queue->postfx_submits_since_split = 0;
            } else if (cmdbuf_count > 0) {
               queue->postfx_submits_since_split++;
               if (queue->postfx_submits_since_split > 2) {
                  queue->postfx_active_window = false;
                  queue->postfx_submits_since_split = 0;
               }
            }
         }
      } else if (!submit_had_postfx_split && submit_had_3d_depth) {
         queue->postfx_active_window = false;
      }"""),
])

print("patch_v135_lpac2.py complete.")
