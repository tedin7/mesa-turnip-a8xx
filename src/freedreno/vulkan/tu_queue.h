/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * SPDX-License-Identifier: MIT
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 */

#ifndef TU_QUEUE_H
#define TU_QUEUE_H

#include "tu_common.h"

enum tu_queue_type
{
   TU_QUEUE_GFX,
   TU_QUEUE_SPARSE,
};

struct tu_queue
{
   struct vk_queue vk;

   struct tu_device *device;

   enum tu_queue_type type;
   uint32_t msm_queue_id;
   uint32_t priority;

   uint32_t sparse_queue_id;

   uint32_t sparse_syncobj, gfx_syncobj;
   uint64_t sparse_timepoint, gfx_timepoint;

   unsigned render_pass_idx;

   int fence;           /* timestamp/fence of the last queue submission */

   /* PONS v119/v135: KGSL_CONTEXT_LPAC companion async compute context */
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
         fprintf(stderr, "[TU_LPAC] REFUSING TU_LPAC=1 under TU_LPAC_V2=1 (mode 1 degrades device clocks until reboot); forcing mode=0\n");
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
}
VK_DEFINE_HANDLE_CASTS(tu_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)

VkResult
tu_queue_init(struct tu_device *device,
              struct tu_queue *queue,
              enum tu_queue_type type,
              const VkQueueGlobalPriorityKHR global_priority,
              int idx,
              const VkDeviceQueueCreateInfo *create_info,
              struct tu_queue *shared_queue);

void
tu_queue_finish(struct tu_queue *queue);

#endif
