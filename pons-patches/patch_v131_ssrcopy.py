#!/usr/bin/env python3
"""
PONS v131 C5 (TU_FUSE_SSR_COPY=0/1/2/9, TU_FUSE_SSR_COPY_LOG=1):
Eliminate the 132 MB RGBA16F full-res copy RP fs.035d5a95cdab -> CS cs.0cdb6e2c
(24bab1b12147) by patching the SYSMEM MRT0 descriptors in cmd->draw_cs in-place
to write directly into cs.0cdb6e2c's destination image (mip 0 of 0x410a15b000)
and skipping cs.0cdb6e2c under a host-patchable CP_REG_TEST predicate, with
C2h-style reader watch + transparent restore.

Zero shader edits, zero overhead when TU_FUSE_SSR_COPY is unset (default OFF).
"""
import os
import sys

MESA_ROOT = os.environ.get("MESA_ROOT", "/root/pons-work/wt-v131-copy")
DRY = os.environ.get("DRY", "0") == "1"

EDITS = []


def E(rel, old, new):
    EDITS.append((rel, old, new))


SH = "src/freedreno/vulkan/tu_shader.h"
SC = "src/freedreno/vulkan/tu_shader.cc"
PC = "src/freedreno/vulkan/tu_pipeline.cc"
IC = "src/freedreno/vulkan/tu_image.cc"
CH = "src/freedreno/vulkan/tu_cmd_buffer.h"
CC = "src/freedreno/vulkan/tu_cmd_buffer.cc"
CB = "src/freedreno/vulkan/tu_clear_blit.cc"

# 1. tu_shader.h: pons_c5_kind + declarations
E(SH, """   /* PONS v128 C4 (TU_FUSE_COPY, default off): 1 on the 1:1 copy FS
    * (fs.7757ee30), tagged at pipeline creation; nothing else changes. */
   uint8_t pons_c4_kind;
};""", """   /* PONS v128 C4 (TU_FUSE_COPY, default off): 1 on the 1:1 copy FS
    * (fs.7757ee30), tagged at pipeline creation; nothing else changes. */
   uint8_t pons_c4_kind;
   /* PONS v131 C5 (TU_FUSE_SSR_COPY, default off): 1 on fs.035d5a95cdab,
    * 2 on cs.0cdb6e2cb6ec; tagged at pipeline creation, zero shader edits. */
   uint8_t pons_c5_kind;
};""")

E(SH, """/* PONS v128 C4: 1:1 copy (fs.7757ee30) elision, see c4_howto.md */
int pons_c4_mode(void);
bool pons_c4_log_on(void);
bool pons_c4_is_copy_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir);

#endif /* TU_SHADER_H */""", """/* PONS v128 C4: 1:1 copy (fs.7757ee30) elision, see c4_howto.md */
int pons_c4_mode(void);
bool pons_c4_log_on(void);
bool pons_c4_is_copy_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir);

/* PONS v131 C5: SSR copy redirect (fs.035d5a95 -> cs.0cdb6e2c) */
int pons_c5_mode(void);
bool pons_c5_log_on(void);
bool pons_c5_is_ssr_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir);
bool pons_c5_is_ssr_cs(const VkPipelineShaderStageCreateInfo *si);

#endif /* TU_SHADER_H */""")

# 2. tu_shader.cc: pons_c5_mode / log / spirv taggers
E(SC, """bool
pons_c4_is_copy_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir)
{
   if (pons_fuse_spirv_has(si, PONS_C4_COPY_FS))
      return true;
   return nir && nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.name &&
          !strcmp(nir->info.name, PONS_C4_COPY_FS);
}
/* ==== end PONS v128 C4 (shader side) ====================================== */""", """bool
pons_c4_is_copy_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir)
{
   if (pons_fuse_spirv_has(si, PONS_C4_COPY_FS))
      return true;
   return nir && nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.name &&
          !strcmp(nir->info.name, PONS_C4_COPY_FS);
}
/* ==== end PONS v128 C4 (shader side) ====================================== */

/* ==== PONS v131 C5: SSR full-res RGBA16F copy redirect (TU_FUSE_SSR_COPY) = */
static const char PONS_C5_SSR_FS[] = "fs.035d5a95cdabd55a465e576bb12be07c";
static const char PONS_C5_SSR_CS[] = "cs.0cdb6e2cb6ec8c08e409cfbdaa1719ec";

int
pons_c5_mode(void)
{
   static int s = -1;
   if (__builtin_expect(s < 0, 0)) {
      int m = pons_c1_env_int("TU_FUSE_SSR_COPY", 0);
      if (m != 1 && m != 2 && m != 9)
         m = 0;
      if (m)
         fprintf(stderr, "[TU_FUSE_SSR_COPY] mode=%d (%s) (PONS v131)\\n", m,
                 m == 1 ? "safe: validate arm/match/watch, RP+CS untouched" :
                 m == 2 ? "aggressive: patch SYSMEM MRT0 -> dst mip0, skip cs.0cdb6e2c" :
                          "G2: original path + UBWC mip0 scratch replay & bit-exact compare");
      s = m;
   }
   return s;
}

bool
pons_c5_log_on(void)
{
   static int s = -1;
   if (s < 0)
      s = pons_c1_env_int("TU_FUSE_SSR_COPY_LOG", 0) ? 1 : 0;
   return s == 1;
}

bool
pons_c5_is_ssr_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir)
{
   if (pons_fuse_spirv_has(si, PONS_C5_SSR_FS))
      return true;
   return nir && nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.name &&
          !strcmp(nir->info.name, PONS_C5_SSR_FS);
}

bool
pons_c5_is_ssr_cs(const VkPipelineShaderStageCreateInfo *si)
{
   return pons_fuse_spirv_has(si, PONS_C5_SSR_CS);
}
/* ==== end PONS v131 C5 (shader side) ====================================== */""")

# 3. tu_pipeline.cc: tag fs.035d5a95 and cs.0cdb6e2c
E(PC, """   const bool pons_c4_copy_fs = __builtin_expect(pons_c4_mode() != 0, 0) &&
      pons_c4_is_copy_fs(stage_infos[MESA_SHADER_FRAGMENT], nir[MESA_SHADER_FRAGMENT]);""", """   const bool pons_c4_copy_fs = __builtin_expect(pons_c4_mode() != 0, 0) &&
      pons_c4_is_copy_fs(stage_infos[MESA_SHADER_FRAGMENT], nir[MESA_SHADER_FRAGMENT]);
   /* PONS v131 C5: tag fs.035d5a95cdab (SSR copy producer); zero shader edits. */
   const bool pons_c5_ssr_fs = __builtin_expect(pons_c5_mode() != 0, 0) &&
      pons_c5_is_ssr_fs(stage_infos[MESA_SHADER_FRAGMENT], nir[MESA_SHADER_FRAGMENT]);""")

E(PC, """   /* PONS v128 C4: tag the (possibly cached, shared) copy FS object; library
    * links (goto done) reuse the library's already tagged object. */
   if (pons_c4_copy_fs && shaders[MESA_SHADER_FRAGMENT])
      shaders[MESA_SHADER_FRAGMENT]->pons_c4_kind = 1;""", """   /* PONS v128 C4: tag the (possibly cached, shared) copy FS object; library
    * links (goto done) reuse the library's already tagged object. */
   if (pons_c4_copy_fs && shaders[MESA_SHADER_FRAGMENT])
      shaders[MESA_SHADER_FRAGMENT]->pons_c4_kind = 1;
   if (pons_c5_ssr_fs && shaders[MESA_SHADER_FRAGMENT])   /* PONS v131 C5 */
      shaders[MESA_SHADER_FRAGMENT]->pons_c5_kind = 1;""")

E(PC, """   /* PONS v122 C1: tag the CAS CS; compile it in-process once (NIR capture). */
   bool pons_c1_is_cas;   /* no initializer: 'goto fail' may cross it */
   pons_c1_is_cas = __builtin_expect(pons_c1_mode() != 0, 0) &&
                    pons_c1_spirv_has(stage_info, true);""", """   /* PONS v122 C1: tag the CAS CS; compile it in-process once (NIR capture). */
   bool pons_c1_is_cas;   /* no initializer: 'goto fail' may cross it */
   pons_c1_is_cas = __builtin_expect(pons_c1_mode() != 0, 0) &&
                    pons_c1_spirv_has(stage_info, true);
   /* PONS v131 C5: tag cs.0cdb6e2cb6ec (SSR RGBA16F copy CS). */
   bool pons_c5_is_cs;    /* no initializer: 'goto fail' may cross it */
   pons_c5_is_cs = __builtin_expect(pons_c5_mode() != 0, 0) &&
                   pons_c5_is_ssr_cs(stage_info);""")

E(PC, """   if (pons_c1_is_cas && shader)   /* PONS v122 C1 */
      shader->pons_c1_kind = 1;""", """   if (pons_c1_is_cas && shader)   /* PONS v122 C1 */
      shader->pons_c1_kind = 1;
   if (pons_c5_is_cs && shader)    /* PONS v131 C5 */
      shader->pons_c5_kind = 2;""")

# 4. tu_image.cc: track eligible RGBA16F 2D mip-0 views when TU_FUSE_SSR_COPY != 0
E(IC, """/* PONS v121 G1 (tu_cmd_buffer.cc): no-ops unless TU_RES_TRACE=1. */
void pons_rt_img_bind(const struct tu_image *image);
void pons_rt_img_unbind(const struct tu_image *image);""", """/* PONS v121 G1 (tu_cmd_buffer.cc): no-ops unless TU_RES_TRACE=1. */
void pons_rt_img_bind(const struct tu_image *image);
void pons_rt_img_unbind(const struct tu_image *image);
/* PONS v131 C5 (tu_cmd_buffer.cc): no-ops unless TU_FUSE_SSR_COPY != 0. */
int pons_c5_mode(void);
void pons_c5_iview_add(const struct tu_image_view *iview);
void pons_c5_iview_del(const struct tu_image_view *iview);""")

E(IC, """   tu_image_view_init(device, view, pCreateInfo);

   *pView = tu_image_view_to_handle(view);

   return VK_SUCCESS;
}""", """   tu_image_view_init(device, view, pCreateInfo);

   if (__builtin_expect(pons_c5_mode() != 0, 0))   /* PONS v131 C5 */
      pons_c5_iview_add(view);

   *pView = tu_image_view_to_handle(view);

   return VK_SUCCESS;
}""")

E(IC, """   if (!iview)
      return;

   vk_object_free(&device->vk, pAllocator, iview);""", """   if (!iview)
      return;

   if (__builtin_expect(pons_c5_mode() != 0, 0))   /* PONS v131 C5 */
      pons_c5_iview_del(iview);

   vk_object_free(&device->vk, pAllocator, iview);""")

# 5. tu_cmd_buffer.h: pons_c5 state + PONS_FUSE_WATCH + declarations
E(CH, """   /* PONS v129 C2h: the bound graphics pipeline, for its static blend state */
   const struct tu_pipeline *pons_gfx_pipeline;""", """   /* PONS v131 C5 (TU_FUSE_SSR_COPY): RP fs.035d5a95 -> CS cs.0cdb6e2c redirect */
   struct {
      /* primary: current render pass candidate + captured SYSMEM MRT0 dwords */
      bool cur_cand, cur_matched, mrt_captured;
      uint32_t cur_w, cur_h;
      uint64_t cur_va, cur_ubwc, cur_lo, cur_hi;
      bool cur_ubwc_en;
      uint32_t *mrt_ptrs[9];
      uint32_t mrt_orig[9];
      struct tu_cmd_buffer *rp_sec;
      uint64_t rp_src_va;
      /* primary: armed after RP ends (waiting for immediate cs.0cdb6e2c) */
      bool armed, decided;
      uint64_t seq;
      uint32_t arm_w, arm_h;
      uint64_t arm_va, arm_ubwc, arm_lo, arm_hi;
      bool arm_ubwc_en;
      /* primary: mode-2 active skip + watch on att0 [skip_lo, skip_hi) */
      bool skip_on;
      uint32_t *cs_val;
      uint64_t skip_seq, skip_lo, skip_hi;
      uint32_t *skip_mrt_ptrs[9];
      uint32_t skip_mrt_orig[9];
      /* secondary: fs.035d5a95 draw info */
      bool has_draw;
      uint32_t draw_w, draw_h;
      uint64_t src_va;
      /* any: draws scanned against s_c5.watch_* */
      bool sk_mixed;
      uint32_t sk_hits, sk_unscanned;
      uint64_t sk_seq;
      struct pons_touch_hit sk_hit;
      /* primary: G2 replay recursion guard */
      bool in_g2;
   } pons_c5;
   /* PONS v129 C2h: the bound graphics pipeline, for its static blend state */
   const struct tu_pipeline *pons_gfx_pipeline;""")

E(CH, """#define PONS_FUSE_WATCH(c) (pons_lpac_log_enabled() || \\
   ((c)->pons_c1.armed && !(c)->pons_c1.decided) || \\
   ((c)->pons_c2.armed && !(c)->pons_c2.decided) || \\
   ((c)->pons_c4.armed && !(c)->pons_c4.decided) || \\
   ((c)->pons_c2b.armed && !(c)->pons_c2b.decided) || \\
   (c)->pons_c2.skip_on)   /* PONS v128 C4; PONS v129 C2h: skipped producer RT;
                            * PONS v130 C2b: MB#2 armed */""", """#define PONS_FUSE_WATCH(c) (pons_lpac_log_enabled() || \\
   ((c)->pons_c1.armed && !(c)->pons_c1.decided) || \\
   ((c)->pons_c2.armed && !(c)->pons_c2.decided) || \\
   ((c)->pons_c4.armed && !(c)->pons_c4.decided) || \\
   ((c)->pons_c2b.armed && !(c)->pons_c2b.decided) || \\
   (c)->pons_c2.skip_on || \\
   ((c)->pons_c5.armed && !(c)->pons_c5.decided) || \\
   (c)->pons_c5.skip_on)   /* PONS v128-v131 C1/C2/C2h/C2b/C4/C5 */""")

E(CH, """void pons_c2h_on_xfer(struct tu_cmd_buffer *cmd, const char *op,
                      const struct tu_image *src, const struct tu_image *dst);""", """void pons_c2h_on_xfer(struct tu_cmd_buffer *cmd, const char *op,
                      const struct tu_image *src, const struct tu_image *dst);
/* PONS v131 C5: SSR copy redirect watch hooks + view registry */
void pons_c5_on_op(struct tu_cmd_buffer *cmd, const char *tag);
void pons_c5_on_xfer(struct tu_cmd_buffer *cmd, const char *op,
                     const struct tu_image *src, const struct tu_image *dst);
void pons_c5_iview_add(const struct tu_image_view *iview);
void pons_c5_iview_del(const struct tu_image_view *iview);""")

# 6. tu_clear_blit.cc: extend the 7 pons_rt_xfer gates with C5
for op in ["BLIT", "COPY_BUF2IMG", "COPY_IMG2BUF", "COPY_IMG", "RESOLVE", "CLEAR_COLOR", "CLEAR_DS"]:
    if op == "BLIT":
        call = '      pons_rt_xfer(cmd, "BLIT", src_image, dst_image);'
    elif op == "COPY_BUF2IMG":
        call = '      pons_rt_xfer(cmd, "COPY_BUF2IMG", NULL, dst_image);'
    elif op == "COPY_IMG2BUF":
        call = '      pons_rt_xfer(cmd, "COPY_IMG2BUF", src_image, NULL);'
    elif op == "COPY_IMG":
        call = '      pons_rt_xfer(cmd, "COPY_IMG", src_image, dst_image);'
    elif op == "RESOLVE":
        call = '      pons_rt_xfer(cmd, "RESOLVE", src_image, dst_image);'
    elif op == "CLEAR_COLOR":
        call = '      pons_rt_xfer(cmd, "CLEAR_COLOR", NULL, image);'
    else:
        call = '      pons_rt_xfer(cmd, "CLEAR_DS", NULL, image);'
    E(CB,
      '   if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */\n' + call,
      '   if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on || cmd->pons_c5.armed || cmd->pons_c5.skip_on, 0))   /* PONS v121-v131 */\n' + call)

# 7. tu_cmd_buffer.cc
# 7a. tu6_emit_mrt: flush crb and emit patchable MRT0 CRB block when cur_cand
E(CC, """   tu_crb crb = cs->crb(10 * MAX_RTS + 6);

   uint32_t written = 0;""", """   {
   tu_crb crb = cs->crb(10 * MAX_RTS + 6);

   uint32_t written = 0;""")

E(CC, """   crb.add(A6XX_RB_SRGB_CNTL(.dword = subpass->srgb_cntl));
   crb.add(A6XX_SP_SRGB_CNTL(.dword = subpass->srgb_cntl));
   unsigned layers = MAX2(fb->layers, util_logbase2(subpass->multiview_mask) + 1);
   crb.add(GRAS_CL_ARRAY_SIZE(CHIP, layers - 1));
}""", """   crb.add(A6XX_RB_SRGB_CNTL(.dword = subpass->srgb_cntl));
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
}""")

# 7b. pons_lpac_trace hook
E(CC, """   if (__builtin_expect(cmd->pons_c2b.armed && !cmd->pons_c2b.decided &&
                        cmd->pons_c2b.ended, 0))   /* PONS v130 C2b */
      pons_c2b_on_op(cmd, tag);""", """   if (__builtin_expect(cmd->pons_c2b.armed && !cmd->pons_c2b.decided &&
                        cmd->pons_c2b.ended, 0))   /* PONS v130 C2b */
      pons_c2b_on_op(cmd, tag);
   if (__builtin_expect((cmd->pons_c5.armed && !cmd->pons_c5.decided) ||
                        cmd->pons_c5.skip_on, 0))   /* PONS v131 C5 */
      pons_c5_on_op(cmd, tag);""")

# 7c. pons_rt_xfer hook
E(CC, """   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_xfer(cmd, op, src, dst);""", """   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_xfer(cmd, op, src, dst);
   if (__builtin_expect((cmd->pons_c5.armed && !cmd->pons_c5.decided) ||
                        cmd->pons_c5.skip_on, 0))   /* PONS v131 C5 */
      pons_c5_on_xfer(cmd, op, src, dst);""")

# 7d. tu_cmd_render: arm C5 ONLY when SYSMEM is chosen!
E(CC, """   bool is_sysmem = use_sysmem_rendering(cmd_buffer, &rp_ctx, rp_key);""", """   bool is_sysmem = use_sysmem_rendering(cmd_buffer, &rp_ctx, rp_key);
   if (__builtin_expect(cmd_buffer->pons_c5.cur_cand, 0))   /* PONS v131 C5 */
      pons_c5_on_render(cmd_buffer, is_sysmem);""")

# Forward declaration of pons_c5_on_render before tu_cmd_render
E(CC, """template <chip CHIP>
void
tu_cmd_render(struct tu_cmd_buffer *cmd_buffer,
              const VkOffset2D *fdm_offsets)""", """static void pons_c5_on_render(struct tu_cmd_buffer *cmd, bool is_sysmem);

template <chip CHIP>
void
tu_cmd_render(struct tu_cmd_buffer *cmd_buffer,
              const VkOffset2D *fdm_offsets)""")

# 7e. tu_cmd_buffer_begin: zero pons_c5
E(CC, """   memset(&cmd_buffer->pons_c4, 0, sizeof(cmd_buffer->pons_c4));   /* PONS v128 C4 */""", """   memset(&cmd_buffer->pons_c4, 0, sizeof(cmd_buffer->pons_c4));   /* PONS v128 C4 */
   memset(&cmd_buffer->pons_c5, 0, sizeof(cmd_buffer->pons_c5));   /* PONS v131 C5 */""")

# 7f. Main C5 state + view registry + primary/watch/restore logic right before tu_EndCommandBuffer
C5_CORE = r"""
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
"""

E(CC, """template <chip CHIP>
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
      pons_c4_on_end_cmdbuf(cmd_buffer);""", C5_CORE + """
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
      pons_c5_on_end_cmdbuf(cmd_buffer);""")

# 7g. tu_CmdExecuteCommands hook
E(CC, """      if (__builtin_expect(cmd->pons_c2b.armed && !cmd->pons_c2b.decided &&
                           cmd->pons_c2b.ended, 0))   /* PONS v130 C2b */
         pons_c2b_on_window_exec(cmd, secondary);""", """      if (__builtin_expect(cmd->pons_c2b.armed && !cmd->pons_c2b.decided &&
                           cmd->pons_c2b.ended, 0))   /* PONS v130 C2b */
         pons_c2b_on_window_exec(cmd, secondary);
      if (__builtin_expect(pons_c5_mode() != 0, 0))   /* PONS v131 C5 */
         pons_c5_on_exec(cmd, secondary, commandBufferCount);""")

# 7h. tu_CmdBeginRendering hook
E(CC, """   if (__builtin_expect(pons_c4_mode() != 0, 0))   /* PONS v128 C4 */
      pons_c4_on_begin_rendering(cmd, pRenderingInfo);""", """   if (__builtin_expect(pons_c4_mode() != 0, 0))   /* PONS v128 C4 */
      pons_c4_on_begin_rendering(cmd, pRenderingInfo);
   if (__builtin_expect(pons_c5_mode() != 0, 0))   /* PONS v131 C5 */
      pons_c5_on_begin_rendering(cmd, pRenderingInfo);""")

# 7i. tu6_draw_common: scan draws for skipped att0
E(CC, """   if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
      pons_c2h_scan_draw<CHIP>(cmd);""", """   if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
      pons_c2h_scan_draw<CHIP>(cmd);
   if (__builtin_expect(pons_c5_mode() == 2, 0))   /* PONS v131 C5 */
      pons_c5_scan_draw<CHIP>(cmd);""")

# 7j. Secondary draw annotation in tu_CmdDraw (for fs.035d5a95)
C5_DRAW = r"""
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
"""

E(CC, """/* ==== end PONS v128 C4 (draw) ============================================= */

template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDraw(VkCommandBuffer commandBuffer,""", """/* ==== end PONS v128 C4 (draw) ============================================= */
""" + C5_DRAW + """
template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDraw(VkCommandBuffer commandBuffer,""")

E(CC, """   if (__builtin_expect(pons_c4_mode() != 0, 0) &&   /* PONS v128 C4 */
       pons_c4_try_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                              firstInstance))
      return;

   tu6_emit_vs_params(cmd, NULL, 0, firstVertex, firstInstance);""", """   if (__builtin_expect(pons_c4_mode() != 0, 0) &&   /* PONS v128 C4 */
       pons_c4_try_draw<CHIP>(cmd, vertexCount, instanceCount, firstVertex,
                              firstInstance))
      return;
   if (__builtin_expect(pons_c5_mode() != 0, 0))     /* PONS v131 C5 */
      pons_c5_note_draw<CHIP>(cmd);

   tu6_emit_vs_params(cmd, NULL, 0, firstVertex, firstInstance);""")

# 7k. Dispatch hook in tu_CmdDispatchBase + G2 forward decls
C5_DISPATCH = r"""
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
"""

E(CC, """   if (__builtin_expect(pons_c1_mode() != 0, 0) &&   /* PONS v122 C1 */
       pons_c1_dispatch<CHIP>(cmd_buffer, &info))
      return;
   tu_dispatch<CHIP>(cmd_buffer, &info);""", """   if (__builtin_expect(pons_c1_mode() != 0, 0) &&   /* PONS v122 C1 */
       pons_c1_dispatch<CHIP>(cmd_buffer, &info))
      return;
   if (__builtin_expect(pons_c5_mode() != 0, 0) &&   /* PONS v131 C5 */
       pons_c5_dispatch<CHIP>(cmd_buffer, &info))
      return;
   tu_dispatch<CHIP>(cmd_buffer, &info);""")

E(CC, """template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDispatchBase(VkCommandBuffer commandBuffer,""", C5_DISPATCH + """
template <chip CHIP>
VKAPI_ATTR void VKAPI_CALL
tu_CmdDispatchBase(VkCommandBuffer commandBuffer,""")

# 7l. G2 implementation at the end of tu_cmd_buffer.cc
C5_G2 = r"""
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
"""

E(CC, """void
pons_c4_g2_after_rp(struct tu_cmd_buffer *cmd)
{
   TU_CALLX(cmd->device, pons_c4_g2_after_rp_impl)(cmd);
}
/* ==== end PONS v128 C4 (G2) =============================================== */""", """void
pons_c4_g2_after_rp(struct tu_cmd_buffer *cmd)
{
   TU_CALLX(cmd->device, pons_c4_g2_after_rp_impl)(cmd);
}
/* ==== end PONS v128 C4 (G2) =============================================== */
""" + C5_G2)


def main():
    by_file = {}
    for rel, old, new in EDITS:
        by_file.setdefault(rel, []).append((old, new))

    # First pass: verify all anchors and marker before touching anything
    staged = {}
    for rel, edits in by_file.items():
        path = os.path.join(MESA_ROOT, rel)
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        if "PONS v131 C5" in txt:
            print(f"ERROR: {rel} already contains 'PONS v131 C5' marker; refusing to re-apply.")
            sys.exit(2)
        for i, (old, new) in enumerate(edits):
            cnt = txt.count(old)
            if cnt != 1:
                print(f"ERROR: {rel} edit #{i}: expected 1 match, got {cnt}")
                print("--- anchor ---")
                print(old[:300])
                sys.exit(1)
            txt = txt.replace(old, new, 1)
        staged[path] = (rel, len(edits), txt)

    total = sum(v[1] for v in staged.values())
    if DRY:
        print(f"DRY RUN OK on {MESA_ROOT}: {total} edits across {len(staged)} files verified (nothing written).")
        for rel, n, _ in staged.values():
            print(f"  {rel}: {n} edits")
        return

    for path, (rel, n, txt) in staged.items():
        with open(path, "w", encoding="utf-8") as f:
            f.write(txt)
        print(f"PATCHED {rel}: {n} edits")
    print(f"DONE: {total} edits applied cleanly to {MESA_ROOT}.")


if __name__ == "__main__":
    main()
