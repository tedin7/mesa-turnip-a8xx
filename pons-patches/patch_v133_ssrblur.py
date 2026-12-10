#!/usr/bin/env python3
"""
PONS v133 SSR Pyramid Separable Box H+V Fusion (TU_FUSE_SSR_BLUR=0/1/2/9, default OFF):
  Fuses the 5 back-to-back SSR Pyramid Separable Box H+V CS->CS pairs:
    0675_cs (cs.41e70bb81fac6e255c7775693643c9dd, 128x1 H-box, shared=2176B)
    -> 0676_cs (cs.6d76140e2b52366e4acd65aa32b791ab, 1x128 V-box, shared=2176B)
  into a single 2D LDS-tiled 32x16 compute shader (512 threads = 8 waves/WG,
  2 WGs/SP = 16 waves, 14336 B LDS in fp16 / 15360 B in fp32, 0 spills, 2 samls):
    - Eliminates all 5x intermediate RGBA16F DRAM write+read passes (0x4104a18000, ~44 MB/fr)
      and all 5x 1x128 vertical UBWC cache-thrashing passes.
    - Bit-exact under both WR env (TU_V116_OPT & 128 fp16 tree) and stock env (fp32 + f2f16_rtne),
      including exact unsigned-wrap top-halo -> row H-1 clamping.
    - Primary cmdbuf only, predicate bit 17u (PONS_SB_PRED_H, disjoint from C1/C2/C2b/C4/v131_cs/v131_ssrcopy).
    - Modes:
        0 = OFF (default, zero overhead)
        1 = safe (0675 stays enabled, fused 32x16 CS runs in place of 0676)
        2 = aggressive (0675 skipped via CP_REG_TEST bit 17u; 8-slot later-reader watch restores on any read)
        9 = G2 bit-exact proof (original path untouched; replays orig 0676 vs fused 32x16 into
            per-mip linear host-visible RGBA16F scratch images and byte-compares every pixel across all 5 mips)
    - Logging: TU_FUSE_SSR_BLUR_LOG=1
    - G2 cadence: TU_FUSE_SSR_BLUR_G2_FIRST (default 3), TU_FUSE_SSR_BLUR_G2_EVERY (default 30)

Idempotent; supports DRY=1 and MESA_ROOT=...
"""
import os, sys

ROOT = os.environ.get("MESA_ROOT", "/root/pons-work/wt-v133-ssrblur")
DRY = os.environ.get("DRY", "0") == "1"

def patch_file(rel, marker, edits):
    path = os.path.join(ROOT, rel)
    with open(path, "r") as f:
        src = f.read()
    if marker in src:
        print(f"[SKIP] {rel}: already patched ({marker})")
        return
    out = src
    for idx, (old, new, count) in enumerate(edits, 1):
        n = out.count(old)
        if n != count:
            sys.exit(f"[FAIL] {rel} edit #{idx}: expected {count} matches, found {n}\nANCHOR:\n{old[:240]}")
        out = out.replace(old, new, count)
    if DRY:
        print(f"[DRY-OK] {rel}: {len(edits)} edit(s) verified")
    else:
        with open(path, "w") as f:
            f.write(out)
        print(f"[PATCHED] {rel}: {len(edits)} edit(s) applied")

# ============================================================================
# 1. src/freedreno/vulkan/tu_shader.h
# ============================================================================
SH_H_FIELD_OLD = '''   /* PONS v128 C4 (TU_FUSE_COPY, default off): 1 on the 1:1 copy FS
    * (fs.7757ee30), tagged at pipeline creation; nothing else changes. */
   uint8_t pons_c4_kind;
};'''

SH_H_FIELD_NEW = '''   /* PONS v128 C4 (TU_FUSE_COPY, default off): 1 on the 1:1 copy FS
    * (fs.7757ee30), tagged at pipeline creation; nothing else changes. */
   uint8_t pons_c4_kind;
   /* PONS v133 SSR-Blur (TU_FUSE_SSR_BLUR, default off):
    * pons_sb = struct pons_sb_ext * on 0675_cs (role=1) and 0676_cs (role=2). */
   void *pons_sb;
   uint8_t pons_sb_role;
};'''

SH_H_DECL_OLD = '''/* PONS v128 C4: 1:1 copy (fs.7757ee30) elision, see c4_howto.md */
int pons_c4_mode(void);
bool pons_c4_log_on(void);
bool pons_c4_is_copy_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir);

#endif /* TU_SHADER_H */'''

SH_H_DECL_NEW = '''/* PONS v128 C4: 1:1 copy (fs.7757ee30) elision, see c4_howto.md */
int pons_c4_mode(void);
bool pons_c4_log_on(void);
bool pons_c4_is_copy_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir);

/* PONS v133 SSR-Blur: 2D LDS fusion of 0675_cs + 0676_cs (TU_FUSE_SSR_BLUR).
 * Default off (0); zero overhead when unset. */
#define PONS_SB_TW 32u
#define PONS_SB_TH 16u
int pons_sb_mode(void);
bool pons_sb_log_on(void);
uint8_t pons_sb_spirv_role(const VkPipelineShaderStageCreateInfo *si);
bool pons_sb_need_compile(const struct tu_shader *sh, uint8_t role);
void pons_sb_ext_free(struct tu_device *dev, void *p);
void *pons_sb_detach(struct tu_shader *s);
void pons_sb_attach(struct tu_device *dev, struct tu_shader *s, void *ext);
struct pons_sb_shader_info {
   uint64_t id;
   uint8_t kind;            /* 1 = 0675_cs (H), 2 = 0676_cs (V) */
   uint32_t local_size[3];
   uint32_t set_mask;
   uint8_t uav_set, h_set;
   uint16_t uav_desc, h_samp_desc, h_tex_desc, h_ubo_desc;
};
bool pons_sb_get_info(const struct tu_shader *sh, struct pons_sb_shader_info *out);
struct tu_shader *
pons_sb_fused_shader(struct tu_device *dev, struct tu_shader *cons,
                     uint64_t prod_id, unsigned prod_slot, const char **why_out);

#endif /* TU_SHADER_H */'''

# ============================================================================
# 2. src/freedreno/vulkan/tu_shader.cc
# ============================================================================
SH_CC_IMPL = r'''
/* ==== PONS v133 SSR-Blur: 0675_cs + 0676_cs -> 32x16 2D LDS CS ============
 * Env: TU_FUSE_SSR_BLUR=0|1|2|9 (default 0), TU_FUSE_SSR_BLUR_LOG=1.
 * Producer: cs.41e70bb81fac6e255c7775693643c9dd (0675_cs, 128x1 H-box)
 * Consumer: cs.6d76140e2b52366e4acd65aa32b791ab (0676_cs, 1x128 V-box) */
#define PONS_SB_PROD_NAME "cs.41e70bb81fac6e255c7775693643c9dd"
#define PONS_SB_CONS_NAME "cs.6d76140e2b52366e4acd65aa32b791ab"
#define PONS_SB_RAW_W 40u
#define PONS_SB_RAW_H 24u
#define PONS_SB_RAW_COL_FP16 25u
#define PONS_SB_RAW_COL_FP32 24u
#define PONS_SB_HBUF_STRIDE 33u
#define PONS_SB_HBUF_BYTES     (PONS_SB_RAW_H * PONS_SB_HBUF_STRIDE * 8u)     /* 6336 B */
#define PONS_SB_RAW_FP16_BYTES (PONS_SB_RAW_W * PONS_SB_RAW_COL_FP16 * 8u)    /* 8000 B */
#define PONS_SB_RAW_FP32_BYTES (PONS_SB_RAW_W * PONS_SB_RAW_COL_FP32 * 16u)   /* 15360 B */

int
pons_sb_mode(void)
{
   static int mode = -1;
   if (mode < 0) {
      int m = pons_c1_env_int("TU_FUSE_SSR_BLUR", 0);
      mode = (m == 1 || m == 2 || m == 9) ? m : 0;
      if (mode)
         fprintf(stderr, "[TU_FUSE_SSR_BLUR] mode=%d (%s) (PONS v133 32x16 2D LDS)\n", mode,
                 mode == 1 ? "safe: 0675 kept, fused 32x16 runs" :
                 mode == 2 ? "aggressive: 0675 skipped + later-reader watch" :
                             "G2 bit-exact compare across all mips");
   }
   return mode;
}

bool
pons_sb_log_on(void)
{
   static int s = -1;
   if (s < 0)
      s = pons_c1_env_int("TU_FUSE_SSR_BLUR_LOG", 0) ? 1 : 0;
   return s != 0;
}

uint8_t
pons_sb_spirv_role(const VkPipelineShaderStageCreateInfo *si)
{
   if (!pons_sb_mode() || !si)
      return 0;
   if (pons_fuse_spirv_has(si, PONS_SB_PROD_NAME))
      return 1;
   if (pons_fuse_spirv_has(si, PONS_SB_CONS_NAME))
      return 2;
   return 0;
}

struct pons_sb_fused_entry {
   uint64_t prod_id;
   unsigned prod_slot;
   bool fp16_mode;
   struct tu_shader *sh;
   char why[160];
};

struct pons_sb_ext {
   uint64_t id;
   uint8_t kind;   /* 1 = 0675_cs, 2 = 0676_cs */
   nir_shader *nir;
   struct tu_shader_key key;
   struct ir3_shader_key ir3_key;
   struct ir3_shader_nir_options nir_options;
   struct ir3_const_allocations const_allocs;
   struct tu_const_state const_state;
   uint32_t dynamic_descriptor_sizes[MAX_SETS];
   uint8_t active_desc_sets;
   uint32_t local_size[3];
   uint32_t set_mask;
   uint8_t uav_set, h_set;
   uint16_t uav_desc, h_samp_desc, h_tex_desc, h_ubo_desc;
   bool bindings_ok;
   unsigned nfused;
   struct pons_sb_fused_entry fused[8];
};

static struct {
   std::mutex mtx;
   uint64_t next_id;
   std::vector<struct pons_sb_ext *> exts;
} s_sb;

bool
pons_sb_need_compile(const struct tu_shader *sh, uint8_t role)
{
   if (!role || !pons_sb_mode())
      return false;
   return sh && !__atomic_load_n(&sh->pons_sb, __ATOMIC_ACQUIRE);
}

static bool
pons_sb_bindless_const(const nir_def *def, unsigned *set_out, unsigned *desc_out)
{
   if (!def)
      return false;
   const nir_instr *ins = nir_def_instr(def);
   if (ins->type != nir_instr_type_intrinsic)
      return false;
   const nir_intrinsic_instr *ii = nir_instr_as_intrinsic(ins);
   if (ii->intrinsic != nir_intrinsic_bindless_resource_ir3)
      return false;
   if (!nir_src_is_const(ii->src[0]))
      return false;
   *set_out = nir_intrinsic_desc_set(ii);
   *desc_out = nir_src_as_uint(ii->src[0]);
   return true;
}

static bool
pons_sb_extract_bindings(const nir_shader *nir, struct pons_sb_ext *ext)
{
   bool have_uav = false, have_tex = false, have_samp = false, have_ubo = false;
   uint32_t set_mask = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(ins, blk) {
            if (ins->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *ii = nir_instr_as_intrinsic(ins);
               if (ii->intrinsic == nir_intrinsic_bindless_resource_ir3) {
                  set_mask |= 1u << nir_intrinsic_desc_set(ii);
               } else if (ii->intrinsic == nir_intrinsic_bindless_image_store) {
                  unsigned s = 0, d = 0;
                  if (!pons_sb_bindless_const(ii->src[0].ssa, &s, &d))
                     return false;
                  if (have_uav && (ext->uav_set != s || ext->uav_desc != d))
                     return false;
                  ext->uav_set = (uint8_t) s;
                  ext->uav_desc = (uint16_t) d;
                  have_uav = true;
               } else if (ii->intrinsic == nir_intrinsic_load_ubo) {
                  unsigned s = 0, d = 0;
                  if (pons_sb_bindless_const(ii->src[0].ssa, &s, &d)) {
                     if (have_ubo && (ext->h_set != s || ext->h_ubo_desc != d))
                        return false;
                     ext->h_set = (uint8_t) s;
                     ext->h_ubo_desc = (uint16_t) d;
                     have_ubo = true;
                  }
               }
            } else if (ins->type == nir_instr_type_tex) {
               nir_tex_instr *t = nir_instr_as_tex(ins);
               if (t->op != nir_texop_txl)
                  continue;
               int ti = nir_tex_instr_src_index(t, nir_tex_src_texture_handle);
               int si = nir_tex_instr_src_index(t, nir_tex_src_sampler_handle);
               if (ti < 0 || si < 0)
                  return false;
               unsigned ts = 0, td = 0, ss = 0, sd = 0;
               if (!pons_sb_bindless_const(t->src[ti].src.ssa, &ts, &td) ||
                   !pons_sb_bindless_const(t->src[si].src.ssa, &ss, &sd))
                  return false;
               if (ts != ss)
                  return false;
               if (have_tex && (ext->h_set != ts || ext->h_tex_desc != td))
                  return false;
               if (have_samp && (ext->h_set != ss || ext->h_samp_desc != sd))
                  return false;
               ext->h_set = (uint8_t) ts;
               ext->h_tex_desc = (uint16_t) td;
               ext->h_samp_desc = (uint16_t) sd;
               have_tex = true;
               have_samp = true;
            }
         }
      }
   }
   ext->set_mask = set_mask;
   if (!have_uav || !have_tex || !have_samp || !have_ubo)
      return false;
   /* Producer (0675) and consumer (0676) both use a single descriptor set for their resources */
   if (ext->set_mask != (1u << ext->h_set) || ext->uav_set != ext->h_set)
      return false;
   return true;
}

static nir_def *
pons_sb_emit_box9(nir_builder *b, nir_def *taps[9], bool fp16_mode)
{
   if (fp16_mode) {
      nir_def *wh = nir_imm_float16(b, 0.11111111f);
      nir_def *acc[4];
      for (unsigned c = 0; c < 4; c++)
         acc[c] = nir_fmul(b, nir_channel(b, taps[0], c), wh);
      for (unsigned k = 1; k < 9; k++) {
         for (unsigned c = 0; c < 4; c++)
            acc[c] = nir_fmad(b, nir_channel(b, taps[k], c), wh, acc[c]);
      }
      return nir_vec4(b, acc[0], acc[1], acc[2], acc[3]);
   } else {
      nir_def *acc[4];
      for (unsigned c = 0; c < 4; c++)
         acc[c] = nir_channel(b, taps[0], c);
      for (unsigned k = 1; k < 9; k++) {
         for (unsigned c = 0; c < 4; c++)
            acc[c] = nir_fadd(b, acc[c], nir_channel(b, taps[k], c));
      }
      nir_def *w = nir_imm_float(b, 0.11111111f);
      for (unsigned c = 0; c < 4; c++)
         acc[c] = nir_fmul(b, acc[c], w);
      return nir_vec4(b, acc[0], acc[1], acc[2], acc[3]);
   }
}

static nir_def *
pons_sb_emit_hrow(nir_builder *b, nir_def *row, nir_def *lx,
                  uint32_t raw_base, bool fp16_mode)
{
   const unsigned bsize = fp16_mode ? 16u : 32u;
   const unsigned shift = fp16_mode ? 3u : 4u;
   const unsigned elem_bytes = fp16_mode ? 8u : 16u;
   const unsigned col_stride = fp16_mode ? PONS_SB_RAW_COL_FP16 : PONS_SB_RAW_COL_FP32;
   nir_def *idx = nir_iadd(b, nir_imul_imm(b, lx, col_stride), row);
   nir_def *off = nir_ishl_imm(b, idx, shift);
   if (raw_base)
      off = nir_iadd_imm(b, off, raw_base);

   nir_def *taps[9];
   for (unsigned k = 0; k < 9; k++) {
      taps[k] = nir_load_shared(b, 4, bsize, off,
                                .base = (int) (k * col_stride * elem_bytes),
                                .align_mul = elem_bytes,
                                .align_offset = 0);
   }
   nir_def *h = pons_sb_emit_box9(b, taps, fp16_mode);
   if (!fp16_mode)
      h = nir_f2f16_rtne(b, h);
   return h;
}

static void
pons_sb_emit_fetch(nir_builder *b, nir_def *idx, nir_def *base_x, nir_def *base_y,
                   nir_def *H_m1, nir_def *scale_h, nir_def *cmax_x, nir_def *cmax_y,
                   nir_def *h_tex, nir_def *h_samp, uint32_t raw_base, bool fp16_mode)
{
   /* Exact divmod by 40 for idx in [0..959]: ry = (idx * 1639) >> 16, rx = idx - ry * 40 */
   nir_def *ry = nir_ushr_imm(b, nir_imul_imm(b, idx, 1639u), 16u);
   nir_def *rx = nir_isub(b, idx, nir_imul_imm(b, ry, PONS_SB_RAW_W));

   /* x_tap wraps mod 2^32 when base_x==0 && rx<4 (exact match with 0675 u2f32(2*gx - 7)).
    * y_raw wraps mod 2^32 when base_y==0 && ry<4; umin(y_raw, H-1) maps both y<0 and y>=H
    * to row H-1 (exact match with 0676 u2f32(2*gy - 7) clamped to 1 - 0.5/H). */
   nir_def *x_tap = nir_iadd_imm(b, nir_iadd(b, base_x, rx), -4);
   nir_def *y_raw = nir_iadd_imm(b, nir_iadd(b, base_y, ry), -4);
   nir_def *y_src = nir_umin(b, y_raw, H_m1);

   nir_def *x2p1 = nir_iadd_imm(b, nir_ishl_imm(b, x_tap, 1u), 1);
   nir_def *y2p1 = nir_iadd_imm(b, nir_ishl_imm(b, y_src, 1u), 1);
   nir_def *fx = nir_fmul(b, nir_u2f32(b, x2p1), nir_channel(b, scale_h, 0));
   nir_def *fy = nir_fmul(b, nir_u2f32(b, y2p1), nir_channel(b, scale_h, 1));
   nir_def *zero_f = nir_imm_float(b, 0.0f);
   nir_def *u = nir_fmin(b, cmax_x, nir_fmax(b, fx, zero_f));
   nir_def *v = nir_fmin(b, cmax_y, nir_fmax(b, fy, zero_f));
   nir_def *coord = nir_vec2(b, u, v);

   nir_tex_instr *tx = nir_tex_instr_create(b->shader, 4);
   tx->op = nir_texop_txl;
   tx->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tx->is_array = false;
   tx->is_shadow = false;
   tx->coord_components = 2;
   tx->dest_type = fp16_mode ? nir_type_float16 : nir_type_float32;
   tx->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, h_tex);
   tx->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, h_samp);
   tx->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tx->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, zero_f);
   nir_def_init(&tx->instr, &tx->def, 4, fp16_mode ? 16u : 32u);
   nir_builder_instr_insert(b, &tx->instr);

   const unsigned shift = fp16_mode ? 3u : 4u;
   const unsigned align = fp16_mode ? 8u : 16u;
   const unsigned col_stride = fp16_mode ? PONS_SB_RAW_COL_FP16 : PONS_SB_RAW_COL_FP32;
   nir_def *slot = nir_iadd(b, nir_imul_imm(b, rx, col_stride), ry);
   nir_def *off = nir_ishl_imm(b, slot, shift);
   if (raw_base)
      off = nir_iadd_imm(b, off, raw_base);
   nir_store_shared(b, &tx->def, off,
                    .base = 0, .write_mask = 0xf,
                    .align_mul = align, .align_offset = 0);
}

static nir_shader *
pons_sb_build_fused_nir(const nir_shader *n676,
                        unsigned prod_slot,
                        unsigned h_samp_desc, unsigned h_tex_desc, unsigned h_ubo_desc,
                        unsigned u0_set, unsigned u0_desc,
                        bool fp16_mode,
                        char *why, size_t why_sz)
{
   nir_shader *s = nir_shader_create(NULL, MESA_SHADER_COMPUTE, n676->options);
   if (!s) {
      if (why && why_sz) snprintf(why, why_sz, "nir_shader_create failed");
      return NULL;
   }
   s->info.name = ralloc_strdup(s, "cs.pons_ssr_blur_fused");
   s->info.workgroup_size[0] = PONS_SB_TW;
   s->info.workgroup_size[1] = PONS_SB_TH;
   s->info.workgroup_size[2] = 1u;
   s->info.workgroup_size_variable = false;
   s->info.num_images = 1u;
   s->info.float_controls_execution_mode = n676->info.float_controls_execution_mode;
   s->info.max_subgroup_size = n676->info.max_subgroup_size;
   s->info.min_subgroup_size = n676->info.min_subgroup_size;
   s->info.uses_resource_info_query = true;
   s->info.bit_sizes_float = fp16_mode ? (0x10 | 0x20) : 0x20;
   s->info.bit_sizes_int = 0x21;
   s->info.flrp_lowered = true;
   s->info.io_lowered = true;
   s->info.writes_memory = true;
   s->info.shared_size = fp16_mode ? (PONS_SB_HBUF_BYTES + PONS_SB_RAW_FP16_BYTES)
                                   : PONS_SB_RAW_FP32_BYTES;

   nir_function *fn = nir_function_create(s, "main");
   fn->is_entrypoint = true;
   nir_function_impl *impl = nir_function_impl_create(fn);
   nir_builder b = nir_builder_at(nir_before_impl(impl));

   nir_def *zero_i = nir_imm_int(&b, 0);
   nir_def *undef32 = nir_undef(&b, 1, 32);

   nir_def *h_samp = nir_bindless_resource_ir3(&b, 32, nir_imm_int(&b, h_samp_desc),
                                               .desc_set = prod_slot);
   nir_def *h_tex  = nir_bindless_resource_ir3(&b, 32, nir_imm_int(&b, h_tex_desc),
                                               .desc_set = prod_slot);
   nir_def *h_ubo  = nir_bindless_resource_ir3(&b, 32, nir_imm_int(&b, h_ubo_desc),
                                               .desc_set = prod_slot);
   nir_def *u0_res = nir_bindless_resource_ir3(&b, 32, nir_imm_int(&b, u0_desc),
                                               .desc_set = u0_set);

   nir_def *scale_h = nir_load_ubo(&b, 2, 32, h_ubo, nir_imm_int(&b, 8),
                                   .access = ACCESS_CAN_SPECULATE,
                                   .align_mul = 64, .align_offset = 8,
                                   .range_base = 8, .range = 8);

   nir_tex_instr *ql = nir_tex_instr_create(s, 1);
   ql->op = nir_texop_query_levels;
   ql->sampler_dim = GLSL_SAMPLER_DIM_2D;
   ql->dest_type = nir_type_int32;
   ql->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, h_tex);
   nir_def_init(&ql->instr, &ql->def, 1, 32);
   nir_builder_instr_insert(&b, &ql->instr);

   nir_tex_instr *txs = nir_tex_instr_create(s, 2);
   txs->op = nir_texop_txs;
   txs->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txs->dest_type = nir_type_int32;
   txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, h_tex);
   txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, zero_i);
   nir_def_init(&txs->instr, &txs->def, 2, 32);
   nir_builder_instr_insert(&b, &txs->instr);

   nir_def *has_lvl = nir_ine(&b, &ql->def, zero_i);
   nir_def *sw = nir_u2f32(&b, nir_bcsel(&b, has_lvl, nir_channel(&b, &txs->def, 0), zero_i));
   nir_def *sh = nir_u2f32(&b, nir_bcsel(&b, has_lvl, nir_channel(&b, &txs->def, 1), zero_i));
   nir_def *cmax_x = nir_fadd_imm(&b, nir_fneg(&b, nir_fmul_imm(&b, nir_frcp(&b, sw), 0.5f)), 1.0f);
   nir_def *cmax_y = nir_fadd_imm(&b, nir_fneg(&b, nir_fmul_imm(&b, nir_frcp(&b, sh), 0.5f)), 1.0f);

   nir_def *u0_sz = nir_bindless_image_size(&b, 2, 32, u0_res, zero_i,
                                            .image_dim = GLSL_SAMPLER_DIM_2D,
                                            .image_array = false,
                                            .access = (enum gl_access_qualifier)(ACCESS_RESTRICT | ACCESS_NON_READABLE));
   nir_def *H_m1 = nir_iadd_imm(&b, nir_channel(&b, u0_sz, 1), -1);

   nir_def *lid = nir_load_local_invocation_id(&b);
   nir_def *lx = nir_channel(&b, lid, 0);
   nir_def *ly = nir_channel(&b, lid, 1);
   nir_def *wg = nir_iadd(&b, nir_load_workgroup_id(&b), nir_load_base_workgroup_id(&b, 32));
   nir_def *base_x = nir_ishl_imm(&b, nir_channel(&b, wg, 0), 5u);
   nir_def *base_y = nir_ishl_imm(&b, nir_channel(&b, wg, 1), 4u);
   nir_def *tid = nir_iadd(&b, nir_ishl_imm(&b, ly, 5u), lx);

   const uint32_t raw_base = fp16_mode ? PONS_SB_HBUF_BYTES : 0u;

   /* Phase 1: cooperative fetch 40x24 = 960 texels into column-major raw LDS */
   pons_sb_emit_fetch(&b, tid, base_x, base_y, H_m1, scale_h, cmax_x, cmax_y,
                      h_tex, h_samp, raw_base, fp16_mode);
   nir_push_if(&b, nir_ult_imm(&b, tid, 448u));
   pons_sb_emit_fetch(&b, nir_iadd_imm(&b, tid, 512u), base_x, base_y, H_m1, scale_h, cmax_x, cmax_y,
                      h_tex, h_samp, raw_base, fp16_mode);
   nir_pop_if(&b, NULL);

   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                   .memory_scope = SCOPE_WORKGROUP,
                   .memory_semantics = NIR_MEMORY_ACQ_REL,
                   .memory_modes = nir_var_mem_shared);

   /* Phase 2: horizontal 9-tap box blur for 24 rows x 32 cols -> hbuf[24][33] at offset 0 */
   nir_def *h0 = pons_sb_emit_hrow(&b, ly, lx, raw_base, fp16_mode);
   nir_def *h0_off = nir_ishl_imm(&b, nir_iadd(&b, nir_imul_imm(&b, ly, PONS_SB_HBUF_STRIDE), lx), 3u);

   if (fp16_mode) {
      nir_store_shared(&b, h0, h0_off, .base = 0, .write_mask = 0xf, .align_mul = 8, .align_offset = 0);
      nir_push_if(&b, nir_ult_imm(&b, ly, 8u));
      nir_def *row1 = nir_iadd_imm(&b, ly, PONS_SB_TH);
      nir_def *h1 = pons_sb_emit_hrow(&b, row1, lx, raw_base, true);
      nir_def *h1_off = nir_ishl_imm(&b, nir_iadd(&b, nir_imul_imm(&b, row1, PONS_SB_HBUF_STRIDE), lx), 3u);
      nir_store_shared(&b, h1, h1_off, .base = 0, .write_mask = 0xf, .align_mul = 8, .align_offset = 0);
      nir_pop_if(&b, NULL);
   } else {
      nir_def *cond_h1 = nir_ult_imm(&b, ly, 8u);
      nir_push_if(&b, cond_h1);
      nir_def *row1 = nir_iadd_imm(&b, ly, PONS_SB_TH);
      nir_def *h1_t = pons_sb_emit_hrow(&b, row1, lx, raw_base, false);
      nir_push_else(&b, NULL);
      nir_def *h1_f = nir_undef(&b, 4, 16);
      nir_pop_if(&b, NULL);
      nir_def *h1_val = nir_if_phi(&b, h1_t, h1_f);

      nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                      .memory_scope = SCOPE_WORKGROUP,
                      .memory_semantics = NIR_MEMORY_ACQ_REL,
                      .memory_modes = nir_var_mem_shared);

      nir_store_shared(&b, h0, h0_off, .base = 0, .write_mask = 0xf, .align_mul = 8, .align_offset = 0);
      nir_push_if(&b, cond_h1);
      nir_def *row1_s = nir_iadd_imm(&b, ly, PONS_SB_TH);
      nir_def *h1_off = nir_ishl_imm(&b, nir_iadd(&b, nir_imul_imm(&b, row1_s, PONS_SB_HBUF_STRIDE), lx), 3u);
      nir_store_shared(&b, h1_val, h1_off, .base = 0, .write_mask = 0xf, .align_mul = 8, .align_offset = 0);
      nir_pop_if(&b, NULL);
   }

   nir_barrier(&b, .execution_scope = SCOPE_WORKGROUP,
                   .memory_scope = SCOPE_WORKGROUP,
                   .memory_semantics = NIR_MEMORY_ACQ_REL,
                   .memory_modes = nir_var_mem_shared);

   /* Phase 3: vertical 9-tap box blur for 16 rows x 32 cols -> imageStore(u0) */
   nir_def *vtaps[9];
   for (unsigned k = 0; k < 9; k++) {
      nir_def *v = nir_load_shared(&b, 4, 16u, h0_off,
                                   .base = (int) (k * PONS_SB_HBUF_STRIDE * 8u),
                                   .align_mul = 8, .align_offset = 0);
      vtaps[k] = fp16_mode ? v : nir_f2f32(&b, v);
   }
   nir_def *out = pons_sb_emit_box9(&b, vtaps, fp16_mode);

   nir_def *gx = nir_iadd(&b, base_x, lx);
   nir_def *gy = nir_iadd(&b, base_y, ly);
   nir_def *icoord = nir_vec4(&b, gx, gy, undef32, undef32);
   nir_bindless_image_store(&b, u0_res, icoord, undef32, out, zero_i,
                            .image_dim = GLSL_SAMPLER_DIM_2D,
                            .image_array = false,
                            .format = PIPE_FORMAT_NONE,
                            .access = (enum gl_access_qualifier)(ACCESS_RESTRICT | ACCESS_NON_READABLE),
                            .src_type = fp16_mode ? nir_type_float16 : nir_type_float32);

   nir_progress(true, impl, nir_metadata_none);
   nir_shader_gather_info(s, impl);
   if (why && why_sz)
      snprintf(why, why_sz, "32x16 2D LDS (%s, shared=%uB, slot=%u)",
               fp16_mode ? "fp16" : "fp32", s->info.shared_size, prod_slot);
   return s;
}

static void
pons_sb_capture(struct tu_device *dev, struct tu_shader *shader, nir_shader *nir,
                const struct tu_shader_key *key, const struct ir3_shader_key *ir3_key,
                const struct ir3_shader_nir_options *nir_options,
                const struct ir3_const_allocations *const_allocs,
                const struct tu_pipeline_layout *layout)
{
   (void) dev; (void) layout;
   if (!pons_sb_mode() || !nir || nir->info.stage != MESA_SHADER_COMPUTE || !nir->info.name)
      return;
   uint8_t kind = 0;
   if (!strcmp(nir->info.name, PONS_SB_PROD_NAME))
      kind = 1;
   else if (!strcmp(nir->info.name, PONS_SB_CONS_NAME))
      kind = 2;
   else
      return;

   shader->pons_sb_role = kind;
   if (__atomic_load_n(&shader->pons_sb, __ATOMIC_ACQUIRE))
      return;

   struct pons_sb_ext *ext = (struct pons_sb_ext *) calloc(1, sizeof(*ext));
   if (!ext)
      return;
   ext->kind = kind;
   ext->nir = nir_shader_clone(NULL, nir);
   ext->key = *key;
   ext->ir3_key = *ir3_key;
   ext->nir_options = *nir_options;
   ext->const_allocs = *const_allocs;
   ext->const_state = shader->const_state;
   memcpy(ext->dynamic_descriptor_sizes, shader->dynamic_descriptor_sizes,
          sizeof(ext->dynamic_descriptor_sizes));
   ext->active_desc_sets = shader->active_desc_sets;
   for (unsigned i = 0; i < 3; i++)
      ext->local_size[i] = nir->info.workgroup_size[i];
   nir_opt_copy_prop(ext->nir);
   nir_opt_constant_folding(ext->nir);
   ext->bindings_ok = pons_sb_extract_bindings(ext->nir, ext);

   {
      std::lock_guard<std::mutex> g(s_sb.mtx);
      ext->id = ++s_sb.next_id;
      s_sb.exts.push_back(ext);
   }
   __atomic_store_n(&shader->pons_sb, (void *) ext, __ATOMIC_RELEASE);
   fprintf(stderr, "[TU_FUSE_SSR_BLUR] captured %s CS #%llu (local=%ux%ux%u, set_mask=0x%x, "
           "set=%u samp=%u tex=%u uav=%u ubo=%u, ok=%d)\n",
           kind == 1 ? "0675 (H)" : "0676 (V)", (unsigned long long) ext->id,
           ext->local_size[0], ext->local_size[1], ext->local_size[2], ext->set_mask,
           ext->h_set, ext->h_samp_desc, ext->h_tex_desc, ext->uav_desc, ext->h_ubo_desc,
           ext->bindings_ok ? 1 : 0);
}

void
pons_sb_ext_free(struct tu_device *dev, void *p)
{
   struct pons_sb_ext *ext = (struct pons_sb_ext *) p;
   if (!ext)
      return;
   {
      std::lock_guard<std::mutex> g(s_sb.mtx);
      for (size_t i = 0; i < s_sb.exts.size(); i++) {
         if (s_sb.exts[i] == ext) {
            s_sb.exts[i] = s_sb.exts.back();
            s_sb.exts.pop_back();
            break;
         }
      }
   }
   for (unsigned i = 0; i < ext->nfused; i++) {
      if (ext->fused[i].sh)
         tu_shader_destroy(dev, ext->fused[i].sh);
   }
   if (ext->nir)
      ralloc_free(ext->nir);
   free(ext);
}

void *
pons_sb_detach(struct tu_shader *s)
{
   if (!s)
      return NULL;
   return __atomic_exchange_n(&s->pons_sb, (void *) NULL, __ATOMIC_ACQ_REL);
}

void
pons_sb_attach(struct tu_device *dev, struct tu_shader *s, void *ext)
{
   if (!ext)
      return;
   void *expected = NULL;
   if (!s || !__atomic_compare_exchange_n(&s->pons_sb, &expected, ext, false,
                                          __ATOMIC_ACQ_REL, __ATOMIC_RELAXED))
      pons_sb_ext_free(dev, ext);
}

bool
pons_sb_get_info(const struct tu_shader *sh, struct pons_sb_shader_info *out)
{
   const struct pons_sb_ext *ext = sh ?
      (const struct pons_sb_ext *) __atomic_load_n(&sh->pons_sb, __ATOMIC_ACQUIRE) : NULL;
   if (!ext || !ext->bindings_ok)
      return false;
   out->id = ext->id;
   out->kind = ext->kind;
   for (unsigned i = 0; i < 3; i++)
      out->local_size[i] = ext->local_size[i];
   out->set_mask = ext->set_mask;
   out->uav_set = ext->uav_set;
   out->uav_desc = ext->uav_desc;
   out->h_set = ext->h_set;
   out->h_samp_desc = ext->h_samp_desc;
   out->h_tex_desc = ext->h_tex_desc;
   out->h_ubo_desc = ext->h_ubo_desc;
   return true;
}

struct tu_shader *
pons_sb_fused_shader(struct tu_device *dev, struct tu_shader *cons,
                     uint64_t prod_id, unsigned prod_slot, const char **why_out)
{
   *why_out = NULL;
   struct pons_sb_ext *cext = cons ?
      (struct pons_sb_ext *) __atomic_load_n(&cons->pons_sb, __ATOMIC_ACQUIRE) : NULL;
   if (!cext || cext->kind != 2 || !cext->bindings_ok) {
      *why_out = "0676_cs NIR not captured";
      return NULL;
   }
   /* Match 0675/0676 precision mode: TU_V116_OPT & 128 runs pons_cs_opt_0675_blur_fp16_v116 */
   const char *v116_env = getenv("TU_V116_OPT");
   const bool fp16_mode = (v116_env && (atoi(v116_env) & 128) != 0);

   std::lock_guard<std::mutex> g(s_sb.mtx);
   for (unsigned i = 0; i < cext->nfused; i++) {
      struct pons_sb_fused_entry *f = &cext->fused[i];
      if (f->prod_id == prod_id && f->prod_slot == prod_slot && f->fp16_mode == fp16_mode) {
         if (!f->sh)
            *why_out = f->why;
         return f->sh;
      }
   }
   struct pons_sb_ext *pext = NULL;
   for (auto *e : s_sb.exts) {
      if (e->id == prod_id && e->kind == 1 && e->bindings_ok) {
         pext = e;
         break;
      }
   }
   if (!pext) {
      *why_out = "0675_cs NIR not found";
      return NULL;
   }
   if (cext->nfused >= ARRAY_SIZE(cext->fused)) {
      *why_out = "fused CS cache full";
      return NULL;
   }
   struct pons_sb_fused_entry *e = &cext->fused[cext->nfused++];
   memset(e, 0, sizeof(*e));
   e->prod_id = prod_id;
   e->prod_slot = prod_slot;
   e->fp16_mode = fp16_mode;
   *why_out = e->why;

   char bwhy[140] = "";
   nir_shader *n = pons_sb_build_fused_nir(cext->nir, prod_slot,
                                           pext->h_samp_desc, pext->h_tex_desc, pext->h_ubo_desc,
                                           cext->uav_set, cext->uav_desc,
                                           fp16_mode, bwhy, sizeof(bwhy));
   if (!n) {
      snprintf(e->why, sizeof(e->why), "build: %s", bwhy);
      fprintf(stderr, "[TU_FUSE_SSR_BLUR] fused CS NOT built: %s\n", e->why);
      return NULL;
   }

   static const char obj_key[] = "pons-v133-ssrblur-fused-cs";
   struct tu_shader *sh = tu_shader_init(dev, obj_key, sizeof(obj_key));
   if (!sh) {
      ralloc_free(n);
      snprintf(e->why, sizeof(e->why), "out of memory");
      return NULL;
   }
   sh->const_state = cext->const_state;
   memcpy(sh->dynamic_descriptor_sizes, cext->dynamic_descriptor_sizes,
          sizeof(sh->dynamic_descriptor_sizes));
   sh->active_desc_sets = cext->active_desc_sets | (uint8_t) (1u << prod_slot);

   struct ir3_shader_nir_options no = cext->nir_options;
   struct ir3_const_allocations ca = cext->const_allocs;
   int64_t t0 = os_time_get_nano();
   VkResult r = pons_tu_shader_create_tail(dev, sh, n, &cext->key, &cext->ir3_key,
                                           no, ca, false);
   if (r != VK_SUCCESS) {
      snprintf(e->why, sizeof(e->why), "ir3 compile/upload failed (%d)", (int) r);
      fprintf(stderr, "[TU_FUSE_SSR_BLUR] fused CS NOT built: %s\n", e->why);
      return NULL;
   }
   const struct ir3_info *in = &sh->variant->info;
   fprintf(stderr, "[TU_FUSE_SSR_BLUR] fused CS built in %.1f ms (%s): waves=%d max_reg=%d "
           "max_hreg=%d instrs=%u pre=%u nops=%u constlen=%u stp=%u ldp=%u\n",
           (os_time_get_nano() - t0) / 1e6, bwhy,
           (int) in->max_waves, (int) in->max_reg, (int) in->max_half_reg,
           in->instrs_count, in->preamble_instrs_count, in->nops_count,
           in->constlen, in->stp_count, in->ldp_count);
   e->sh = sh;
   *why_out = NULL;
   return sh;
}
/* ==== end PONS v133 SSR-Blur (shader side) ================================ */
'''

SH_CC_CAP_OLD = '''   /* PONS v127 C2: same for the bloom upsample / bloom composite FS. */
   if (__builtin_expect(pons_c2_mode() != 0, 0))
      pons_c2_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs,
                      layout);'''

SH_CC_CAP_NEW = SH_CC_CAP_OLD + '''
   /* PONS v133 SSR-Blur: capture 0675_cs / 0676_cs post-lowering NIR. */
   if (__builtin_expect(pons_sb_mode() != 0, 0))
      pons_sb_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs,
                      layout);'''

SH_CC_FREE_OLD = '''   if (shader->pons_c2)   /* PONS v127 C2 */
      pons_c2_ext_free(dev, shader->pons_c2);'''

SH_CC_FREE_NEW = SH_CC_FREE_OLD + '''
   if (shader->pons_sb)   /* PONS v133 SSR-Blur */
      pons_sb_ext_free(dev, shader->pons_sb);'''

# ============================================================================
# 3. src/freedreno/vulkan/tu_pipeline.cc
# ============================================================================
PIPE_1_OLD = '''   /* PONS v122 C1: tag the CAS CS; compile it in-process once (NIR capture). */
   bool pons_c1_is_cas;   /* no initializer: 'goto fail' may cross it */
   pons_c1_is_cas = __builtin_expect(pons_c1_mode() != 0, 0) &&
                    pons_c1_spirv_has(stage_info, true);
   if (shader && pons_c1_is_cas && pons_c1_need_compile_cs()) {
      vk_pipeline_cache_object_unref(&dev->vk, &shader->base);
      shader = NULL;
   }'''

PIPE_1_NEW = PIPE_1_OLD + '''
   /* PONS v133 SSR-Blur: tag 0675_cs / 0676_cs; compile once in-process to capture NIR. */
   uint8_t pons_sb_role;   /* no initializer: 'goto fail' may cross it */
   pons_sb_role = __builtin_expect(pons_sb_mode() != 0, 0) ? pons_sb_spirv_role(stage_info) : 0;
   if (shader && pons_sb_need_compile(shader, pons_sb_role)) {
      vk_pipeline_cache_object_unref(&dev->vk, &shader->base);
      shader = NULL;
   }'''

PIPE_2_OLD = '''      shader = tu_pipeline_cache_insert(cache, shader);
   }
   if (pons_c1_is_cas && shader)   /* PONS v122 C1 */
      shader->pons_c1_kind = 1;'''

PIPE_2_NEW = '''      void *pons_sb_ext = pons_sb_detach(shader);
      shader = tu_pipeline_cache_insert(cache, shader);
      pons_sb_attach(dev, shader, pons_sb_ext);
   }
   if (pons_c1_is_cas && shader)   /* PONS v122 C1 */
      shader->pons_c1_kind = 1;
   if (pons_sb_role && shader)     /* PONS v133 SSR-Blur */
      shader->pons_sb_role = pons_sb_role;'''

# ============================================================================
# 4. src/freedreno/vulkan/tu_cmd_buffer.h
# ============================================================================
CMD_H_STRUCT_OLD = '''   /* PONS v129 C2h: the bound graphics pipeline, for its static blend state */
   const struct tu_pipeline *pons_gfx_pipeline;'''

CMD_H_STRUCT_NEW = '''   /* PONS v133 SSR-Blur (TU_FUSE_SSR_BLUR): primary 0675->0676 2D LDS fusion */
   struct {
      bool armed, decided;
      uint64_t seq, prod_id;
      uint32_t *run_val;
      uint32_t W, H;
      uint64_t uav_va, in_va;
      uint8_t prod_set;
      uint16_t uav_desc;
      uint64_t prod_set_iova;
      uint32_t nbtw;
      const char *btw[8];
      const char *why;
      /* Mode-2 multi-mip skip watches (all 5 mips watched independently) */
      struct {
         bool on;
         uint32_t *val;
         uint32_t orig;
         uint64_t seq, va, lo, hi;
      } skips[8];
      bool any_armed, any_skip, in_fused, in_g2;
      uint32_t fuse_raw;
      /* Secondary cmdbuf scan state against active skipped mips */
      uint64_t sk_seq[8];
      uint32_t sk_hits[8], sk_unscanned[8];
      bool sk_mixed[8];
      struct pons_touch_hit sk_hit[8];
   } pons_sb;
   /* PONS v129 C2h: the bound graphics pipeline, for its static blend state */
   const struct tu_pipeline *pons_gfx_pipeline;'''

CMD_H_WATCH_OLD = '''   ((c)->pons_c2b.armed && !(c)->pons_c2b.decided) || \\
   (c)->pons_c2.skip_on)   /* PONS v128 C4; PONS v129 C2h: skipped producer RT;
                            * PONS v130 C2b: MB#2 armed */'''

CMD_H_WATCH_NEW = '''   ((c)->pons_c2b.armed && !(c)->pons_c2b.decided) || \\
   (c)->pons_c2.skip_on || \\
   (c)->pons_sb.any_armed || (c)->pons_sb.any_skip) /* PONS v128-v133 */
/* PONS v133 SSR-Blur: watch hooks */
void pons_sb_on_op(struct tu_cmd_buffer *cmd, const char *tag);
void pons_sb_on_xfer(struct tu_cmd_buffer *cmd, const char *op,
                     const struct tu_image *src, const struct tu_image *dst);'''

# ============================================================================
# 5. src/freedreno/vulkan/tu_clear_blit.cc
# ============================================================================
CB_OLD = '''if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */'''
CB_NEW = '''if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on || cmd->pons_sb.any_skip, 0))   /* PONS v121 G1, v128 C4, v129 C2h, v133 SSR-Blur */'''

# ============================================================================
# 6. src/freedreno/vulkan/tu_cmd_buffer.cc
# ============================================================================
CMD_CC_TRACE_OLD = '''   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_op(cmd, tag);'''

CMD_CC_TRACE_NEW = CMD_CC_TRACE_OLD + '''
   if (__builtin_expect((cmd->pons_sb.any_armed || cmd->pons_sb.any_skip) &&
                        !cmd->pons_sb.in_fused && !cmd->pons_sb.in_g2, 0))   /* PONS v133 SSR-Blur */
      pons_sb_on_op(cmd, tag);'''

CMD_CC_XFER_OLD = '''   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_xfer(cmd, op, src, dst);'''

CMD_CC_XFER_NEW = CMD_CC_XFER_OLD + '''
   if (__builtin_expect(cmd->pons_sb.any_skip, 0))   /* PONS v133 SSR-Blur */
      pons_sb_on_xfer(cmd, op, src, dst);'''

CMD_CC_RESET_OLD = '''   memset(&cmd_buffer->pons_c4, 0, sizeof(cmd_buffer->pons_c4));   /* PONS v128 C4 */'''
CMD_CC_RESET_NEW = CMD_CC_RESET_OLD + '''
   memset(&cmd_buffer->pons_sb, 0, sizeof(cmd_buffer->pons_sb));   /* PONS v133 SSR-Blur */'''

CMD_CC_RAW_OLD = '''   const uint32_t raw = bp == VK_PIPELINE_BIND_POINT_GRAPHICS ? cmd->pons_c2.fuse_raw : 0;'''
CMD_CC_RAW_NEW = '''   const uint32_t raw = bp == VK_PIPELINE_BIND_POINT_GRAPHICS ? cmd->pons_c2.fuse_raw
                                                              : cmd->pons_sb.fuse_raw;'''

CMD_CC_END_OLD = '''   if (__builtin_expect(cmd_buffer->pons_c4.armed, 0))   /* PONS v128 C4 */
      pons_c4_on_end_cmdbuf(cmd_buffer);'''

CMD_CC_END_NEW = CMD_CC_END_OLD + '''
   if (__builtin_expect(cmd_buffer->pons_sb.any_armed || cmd_buffer->pons_sb.any_skip, 0))   /* PONS v133 SSR-Blur */
      pons_sb_on_end_cmdbuf(cmd_buffer);'''

CMD_CC_EXEC_OLD = '''      if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
         pons_c2h_on_exec(cmd, secondary);'''

CMD_CC_EXEC_NEW = CMD_CC_EXEC_OLD + '''
      if (__builtin_expect(pons_sb_mode() == 2, 0))   /* PONS v133 SSR-Blur */
         pons_sb_on_exec(cmd, secondary);'''

CMD_CC_BR_OLD = '''   if (__builtin_expect(pons_c4_mode() != 0, 0))   /* PONS v128 C4 */
      pons_c4_on_begin_rendering(cmd, pRenderingInfo);'''

CMD_CC_BR_NEW = CMD_CC_BR_OLD + '''
   if (__builtin_expect(pons_sb_mode() == 2 && cmd->pons_sb.any_skip, 0))   /* PONS v133 SSR-Blur */
      pons_sb_check_rp(cmd, pRenderingInfo);'''

CMD_CC_DRAW_OLD = '''   if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
      pons_c2h_scan_draw<CHIP>(cmd);'''

CMD_CC_DRAW_NEW = CMD_CC_DRAW_OLD + '''
   if (__builtin_expect(pons_sb_mode() == 2, 0))   /* PONS v133 SSR-Blur */
      pons_sb_scan_draw<CHIP>(cmd);'''

CMD_CC_DISP_OLD = '''   if (__builtin_expect(pons_c1_mode() != 0, 0) &&   /* PONS v122 C1 */
       pons_c1_dispatch<CHIP>(cmd_buffer, &info))
      return;'''

CMD_CC_DISP_NEW = CMD_CC_DISP_OLD + '''
   if (__builtin_expect(pons_sb_mode() != 0, 0) &&   /* PONS v133 SSR-Blur */
       pons_sb_dispatch<CHIP>(cmd_buffer, &info))
      return;'''

CMD_CC_WATCH_IMPL = r'''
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
'''

CMD_CC_DISPATCH_IMPL = r'''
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
               desc_iova0 = G.desc_bo->iova;
               desc_iova1 = G.desc_bo->iova + G.desc_stride;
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
'''

def main():
    print(f"PONS v133 SSR-Blur patcher: MESA_ROOT={ROOT} DRY={int(DRY)}")

    patch_file("src/freedreno/vulkan/tu_shader.h", "pons_sb_mode", [
        (SH_H_FIELD_OLD, SH_H_FIELD_NEW, 1),
        (SH_H_DECL_OLD, SH_H_DECL_NEW, 1),
    ])

    patch_file("src/freedreno/vulkan/tu_shader.cc", "PONS_SB_PROD_NAME", [
        ("/* ==== end PONS v127 C2 (shader side) ===================================== */\n",
         "/* ==== end PONS v127 C2 (shader side) ===================================== */\n" + SH_CC_IMPL, 1),
        (SH_CC_CAP_OLD, SH_CC_CAP_NEW, 1),
        (SH_CC_FREE_OLD, SH_CC_FREE_NEW, 1),
    ])

    patch_file("src/freedreno/vulkan/tu_pipeline.cc", "pons_sb_role", [
        (PIPE_1_OLD, PIPE_1_NEW, 1),
        (PIPE_2_OLD, PIPE_2_NEW, 1),
    ])

    patch_file("src/freedreno/vulkan/tu_cmd_buffer.h", "pons_sb_on_op", [
        (CMD_H_STRUCT_OLD, CMD_H_STRUCT_NEW, 1),
        (CMD_H_WATCH_OLD, CMD_H_WATCH_NEW, 1),
    ])

    patch_file("src/freedreno/vulkan/tu_clear_blit.cc", "cmd->pons_sb.any_skip", [
        (CB_OLD, CB_NEW, 7),
    ])

    patch_file("src/freedreno/vulkan/tu_cmd_buffer.cc", "PONS_SB_PRED_H", [
        (CMD_CC_TRACE_OLD, CMD_CC_TRACE_NEW, 1),
        (CMD_CC_XFER_OLD, CMD_CC_XFER_NEW, 1),
        (CMD_CC_RESET_OLD, CMD_CC_RESET_NEW, 1),
        (CMD_CC_RAW_OLD, CMD_CC_RAW_NEW, 1),
        ("/* ==== end PONS v129 C2h (readers) ========================================= */\n",
         "/* ==== end PONS v129 C2h (readers) ========================================= */\n" + CMD_CC_WATCH_IMPL, 1),
        (CMD_CC_END_OLD, CMD_CC_END_NEW, 1),
        (CMD_CC_EXEC_OLD, CMD_CC_EXEC_NEW, 1),
        (CMD_CC_BR_OLD, CMD_CC_BR_NEW, 1),
        (CMD_CC_DRAW_OLD, CMD_CC_DRAW_NEW, 1),
        ("/* ==== end PONS v122 C1 (dispatch) ========================================= */\n",
         "/* ==== end PONS v122 C1 (dispatch) ========================================= */\n" + CMD_CC_DISPATCH_IMPL, 1),
        (CMD_CC_DISP_OLD, CMD_CC_DISP_NEW, 1),
    ])

    print("ALL DONE.")

if __name__ == "__main__":
    main()
