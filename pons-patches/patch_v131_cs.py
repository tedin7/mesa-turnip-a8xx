#!/usr/bin/env python3
"""
PONS v131 CS patch:
  Target 1: TU_FUSE_SSR=0/1/2/9 (+ TU_FUSE_SSR_LOG=1)
            Primary CS->CS late NIR splice of cs.5b496dba (0673_cs, SSR raymarch)
            into cs.8e3677bd (0674_cs, SSR temporal, 2 UAVs u0+u1).
  Target 2: TU_OPT_HIST=0/1
            Exact zero-skip guard around global ssbo_atomic(iadd) in cs.64ae1807 (0536_cs).
  Target 3: TU_FUSE_SSAO=0/1/2/9 (+ TU_FUSE_SSAO_LOG=1, TU_FUSE_SSAO_ROUND=0/1)
            Primary CS->CS late NIR splice of cs.22fd7326 (0527_cs)
            into cs.13560b80 (0528_cs, 1-ch UNORM8 .x quantizer).
All env-gated, default OFF (0).

Usage:
  DRY=1 MESA_ROOT=/root/pons-work/mesa-src python3 patch_v131_cs.py
  MESA_ROOT=/root/pons-work/wt-v131-cs python3 patch_v131_cs.py
"""
import os
import sys

DRY = os.environ.get("DRY", "0") == "1"
ROOT = os.environ.get("MESA_ROOT", "/root/pons-work/wt-v131-cs")

def patch_file(rel, marker, edits):
    path = os.path.join(ROOT, rel)
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    if marker in src:
        print(f"[SKIP] {rel}: already patched ({marker})")
        return
    cur = src
    for idx, (old, new, expected_count) in enumerate(edits):
        cnt = cur.count(old)
        if cnt != expected_count:
            print(f"[FAIL] {rel} edit#{idx}: expected {expected_count} match(es), found {cnt}", file=sys.stderr)
            print(f"       anchor preview: {old[:120]!r}", file=sys.stderr)
            sys.exit(1)
        cur = cur.replace(old, new)
    if DRY:
        print(f"[DRY OK] {rel}: {len(edits)} anchor(s) verified")
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write(cur)
        print(f"[PATCHED] {rel}: {len(edits)} edit(s) applied")

# ============================================================================
# 1. src/freedreno/ir3/ir3_nir.c  (Target 2: TU_OPT_HIST=0/1)
# ============================================================================
IR3_NIR_HELPER = r'''/* PONS v131 CS (TU_OPT_HIST=0/1, default off): exact zero-skip guard on
 * global ssbo_atomic(iadd) fed by load_shared in histogram compute shaders
 * (e.g. 0536_cs cs.64ae1807).  atomicAdd(dst, 0) with unused return value is
 * a strict no-op, so guarding with if (val != 0) is 100% bit-exact and skips
 * ~85% of global L2 atomics. */
static int
pons_opt_hist_mode(void)
{
   static int s = -1;
   if (s < 0) {
      const char *v = getenv("TU_OPT_HIST");
      s = (v && v[0] >= '1' && v[0] <= '9') ? (v[0] - '0') : 0;
   }
   return s;
}

static bool
pons_cs_opt_hist_v131(nir_shader *s)
{
   if (s->info.stage != MESA_SHADER_COMPUTE || s->info.shared_size == 0)
      return false;

   bool has_shared_atomic = false;
   nir_intrinsic_instr *ssbo_adds[16];
   unsigned n_adds = 0;

   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(in, blk) {
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
            if (ii->intrinsic == nir_intrinsic_shared_atomic &&
                nir_intrinsic_atomic_op(ii) == nir_atomic_op_iadd) {
               has_shared_atomic = true;
            } else if (ii->intrinsic == nir_intrinsic_ssbo_atomic &&
                       nir_intrinsic_atomic_op(ii) == nir_atomic_op_iadd &&
                       nir_def_is_unused(&ii->def) &&
                       !nir_src_is_const(ii->src[2])) {
               nir_instr *si = nir_def_instr(ii->src[2].ssa);
               if (si->type == nir_instr_type_intrinsic &&
                   nir_instr_as_intrinsic(si)->intrinsic == nir_intrinsic_load_shared &&
                   n_adds < ARRAY_SIZE(ssbo_adds)) {
                  ssbo_adds[n_adds++] = ii;
               }
            }
         }
      }
   }

   if (!has_shared_atomic || n_adds == 0)
      return false;

   nir_function_impl *impl = nir_shader_get_entrypoint(s);
   for (unsigned i = 0; i < n_adds; i++) {
      nir_intrinsic_instr *ii = ssbo_adds[i];
      nir_builder b = nir_builder_at(nir_before_instr(&ii->instr));
      nir_def *nz = nir_ine_imm(&b, ii->src[2].ssa, 0);
      nir_if *nif = nir_push_if(&b, nz);
      nir_pop_if(&b, nif);
      nir_instr_move(nir_before_block(nir_if_first_then_block(nif)), &ii->instr);
   }
   nir_progress(true, impl, nir_metadata_none);
   return true;
}

'''

IR3_NIR_CALL_ANCHOR = '''      /* PONS v116b early CS passes (BEFORE TU_CS_OPT=200507391 so 0673_cs & 0675/0676_cs fire cleanly!) */
      if (s->info.stage == MESA_SHADER_COMPUTE) {'''

IR3_NIR_CALL_NEW = '''      /* PONS v116b early CS passes (BEFORE TU_CS_OPT=200507391 so 0673_cs & 0675/0676_cs fire cleanly!) */
      if (s->info.stage == MESA_SHADER_COMPUTE) {
         if (pons_opt_hist_mode() > 0 && OPT(s, pons_cs_opt_hist_v131)) {
            OPT(s, nir_opt_dce);
         }'''

# ============================================================================
# 2. src/freedreno/vulkan/tu_device.cc  (Cache UUID env)
# ============================================================================
DEV_ANCHOR = '''      "TU_V123_CS", "TU_V123_CLOTH", "TU_V123_OPT", "TU_V124_CLOTH",'''
DEV_NEW = '''      "TU_V123_CS", "TU_V123_CLOTH", "TU_V123_OPT", "TU_V124_CLOTH",
      "TU_OPT_HIST", /* PONS v131 CS */'''

# ============================================================================
# 3. src/freedreno/vulkan/tu_shader.h
# ============================================================================
SH_H_FIELD_ANCHOR = '''   /* PONS v128 C4 (TU_FUSE_COPY, default off): 1 on the 1:1 copy FS
    * (fs.7757ee30), tagged at pipeline creation; nothing else changes. */
   uint8_t pons_c4_kind;
};'''

SH_H_FIELD_NEW = '''   /* PONS v128 C4 (TU_FUSE_COPY, default off): 1 on the 1:1 copy FS
    * (fs.7757ee30), tagged at pipeline creation; nothing else changes. */
   uint8_t pons_c4_kind;
   /* PONS v131 CS (TU_FUSE_SSR / TU_FUSE_SSAO, default off):
    * struct pons_csf_ext * on producer/consumer CS; role = (pair<<2)|kind
    * where kind 1 = producer, 2 = consumer. */
   void *pons_csf;
   uint8_t pons_csf_role;
};'''

SH_H_DECL_ANCHOR = '''/* PONS v128 C4: 1:1 copy (fs.7757ee30) elision, see c4_howto.md */
int pons_c4_mode(void);
bool pons_c4_log_on(void);
bool pons_c4_is_copy_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir);

#endif /* TU_SHADER_H */'''

SH_H_DECL_NEW = '''/* PONS v128 C4: 1:1 copy (fs.7757ee30) elision, see c4_howto.md */
int pons_c4_mode(void);
bool pons_c4_log_on(void);
bool pons_c4_is_copy_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir);

/* PONS v131 CS: primary CS->CS late NIR splice (TU_FUSE_SSR / TU_FUSE_SSAO).
 * pair 0 = SSR (0673_cs -> 0674_cs, RGBA16F, 2 consumer UAVs),
 * pair 1 = SSAO (0527_cs -> 0528_cs, UNORM8 .x, 1 consumer UAV). */
#define PONS_CSF_SSR       0
#define PONS_CSF_SSAO      1
#define PONS_CSF_NUM_PAIRS 2
#define PONS_CSF_MAX_UAVS  2

int pons_csf_mode(int pair);
int pons_csf_any_mode(void);
bool pons_csf_any_skip_mode(void);
bool pons_csf_log_on(int pair);
const char *pons_csf_pair_name(int pair);
uint8_t pons_csf_spirv_role(const VkPipelineShaderStageCreateInfo *si);
bool pons_csf_need_compile(const struct tu_shader *sh, uint8_t role);
void pons_csf_ext_free(struct tu_device *dev, void *p);
void *pons_csf_detach(struct tu_shader *s);
void pons_csf_attach(struct tu_device *dev, struct tu_shader *s, void *ext);
struct pons_csf_shader_info {
   int pair;
   int kind;                        /* 0 none, 1 producer, 2 consumer */
   uint64_t id;
   uint32_t set_mask;
   uint16_t local_size[3];
   unsigned nuav;
   uint8_t uav_set[PONS_CSF_MAX_UAVS];
   uint16_t uav_desc[PONS_CSF_MAX_UAVS];
   /* consumer: sampler used on the target texel read (when has_samp) */
   bool has_samp;
   uint8_t samp_set;
   uint16_t samp_desc;
};
bool pons_csf_get_info(const struct tu_shader *sh, struct pons_csf_shader_info *out);
struct tu_shader *
pons_csf_fused_shader(struct tu_device *dev, struct tu_shader *cons,
                      uint64_t prod_id, unsigned prod_uav_set, unsigned prod_uav_desc,
                      unsigned tex_set, unsigned tex_desc, uint32_t slots,
                      const char **why);

#endif /* TU_SHADER_H */'''

# ============================================================================
# 4. src/freedreno/vulkan/tu_shader.cc
# ============================================================================
SH_CC_IMPL = r'''
/* ==== PONS v131 CS (TU_FUSE_SSR / TU_FUSE_SSAO, shader side) ==============
 * Primary CS->CS late NIR splice for:
 *   pair 0 (TU_FUSE_SSR):  cs.5b496dba (0673_cs) -> cs.8e3677bd (0674_cs)
 *   pair 1 (TU_FUSE_SSAO): cs.22fd7326 (0527_cs) -> cs.13560b80 (0528_cs)
 * Default off: every hook is gated behind pons_csf_any_mode() (cached int). */
static const struct {
   const char *name;
   const char *env;
   const char *log_env;
   const char *prod_name;
   const char *cons_name;
   uint8_t quant; /* 1 = RGBA16F, 2 = UNORM8_X */
} k_pons_csf_pairs[PONS_CSF_NUM_PAIRS] = {
   {
      "TU_FUSE_SSR", "TU_FUSE_SSR", "TU_FUSE_SSR_LOG",
      "cs.5b496dbafb2aeb4d250be50fda90d2cc",
      "cs.8e3677bdbffa245a908e02276abecfb4",
      1,
   },
   {
      "TU_FUSE_SSAO", "TU_FUSE_SSAO", "TU_FUSE_SSAO_LOG",
      "cs.22fd7326e41a9a95b1d6d49814be2375",
      "cs.13560b8005b8796476d0b6de791fcd13",
      2,
   },
};

const char *
pons_csf_pair_name(int pair)
{
   return (pair >= 0 && pair < PONS_CSF_NUM_PAIRS) ? k_pons_csf_pairs[pair].name : "TU_FUSE_CS";
}

int
pons_csf_mode(int pair)
{
   static int s[PONS_CSF_NUM_PAIRS] = { -1, -1 };
   if (pair < 0 || pair >= PONS_CSF_NUM_PAIRS)
      return 0;
   if (s[pair] < 0) {
      int m = pons_c1_env_int(k_pons_csf_pairs[pair].env, 0);
      if (m != 1 && m != 2 && m != 9)
         m = 0;
      s[pair] = m;
   }
   return s[pair];
}

int
pons_csf_any_mode(void)
{
   static int s = -1;
   if (s < 0) {
      int any = 0;
      for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++)
         if (pons_csf_mode(p) != 0)
            any = 1;
      s = any;
   }
   return s;
}

bool
pons_csf_any_skip_mode(void)
{
   static int s = -1;
   if (s < 0) {
      int any = 0;
      for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++)
         if (pons_csf_mode(p) == 2)
            any = 1;
      s = any;
   }
   return s == 1;
}

bool
pons_csf_log_on(int pair)
{
   static int s[PONS_CSF_NUM_PAIRS] = { -1, -1 };
   if (pair < 0 || pair >= PONS_CSF_NUM_PAIRS)
      return false;
   if (s[pair] < 0)
      s[pair] = pons_c1_env_int(k_pons_csf_pairs[pair].log_env, 0) ? 1 : 0;
   return s[pair] == 1;
}

uint8_t
pons_csf_spirv_role(const VkPipelineShaderStageCreateInfo *si)
{
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
      if (!pons_csf_mode(p))
         continue;
      if (pons_fuse_spirv_has(si, k_pons_csf_pairs[p].prod_name))
         return (uint8_t) ((p << 2) | 1);
      if (pons_fuse_spirv_has(si, k_pons_csf_pairs[p].cons_name))
         return (uint8_t) ((p << 2) | 2);
   }
   return 0;
}

struct pons_csf_fused_entry {
   uint64_t prod_id;
   uint32_t slots;
   uint8_t prod_uav_set, tex_set;
   uint16_t prod_uav_desc, tex_desc;
   struct tu_shader *sh;
   char why[160];
};

struct pons_csf_ext {
   struct tu_device *dev;
   int pair;
   int kind; /* 1 = producer, 2 = consumer */
   uint64_t id;
   nir_shader *nir;
   struct tu_shader_key key;
   struct ir3_shader_key ir3_key;
   struct ir3_shader_nir_options nir_options;
   struct ir3_const_allocations const_allocs;
   struct tu_const_state const_state;
   uint32_t dynamic_descriptor_sizes[MAX_SETS];
   uint8_t active_desc_sets;
   uint32_t set_mask;
   uint16_t local_size[3];
   unsigned nuav;
   uint8_t uav_set[PONS_CSF_MAX_UAVS];
   uint16_t uav_desc[PONS_CSF_MAX_UAVS];
   struct pons_csf_fused_entry fused[8];
   unsigned nfused;
};

static struct {
   std::mutex mtx;
   uint64_t next_id;
   std::vector<struct pons_csf_ext *> exts;
} s_csf;

bool
pons_csf_need_compile(const struct tu_shader *sh, uint8_t role)
{
   if (!role)
      return false;
   return sh && !__atomic_load_n(&sh->pons_csf, __ATOMIC_ACQUIRE);
}

static bool
pons_csf_tex_reads_texels(const nir_tex_instr *t)
{
   switch (t->op) {
   case nir_texop_txs:
   case nir_texop_lod:
   case nir_texop_query_levels:
   case nir_texop_texture_samples:
   case nir_texop_samples_identical:
   case nir_texop_descriptor_amd:
   case nir_texop_sampler_descriptor_amd:
      return false;
   default:
      return true;
   }
}

static bool
pons_csf_splice(nir_shader *cons, const nir_shader *prod, uint32_t slots,
                unsigned prod_uav_set, unsigned prod_uav_desc,
                unsigned tex_set, unsigned tex_desc,
                unsigned quant, unsigned unorm_round,
                char *why, size_t wl)
{
   const uint32_t slot_mask = pons_c2_slot_mask(slots);
   if (cons->info.stage != MESA_SHADER_COMPUTE ||
       prod->info.stage != MESA_SHADER_COMPUTE) {
      snprintf(why, wl, "not compute shaders");
      return false;
   }
   if (prod->info.shared_size != 0) {
      snprintf(why, wl, "producer uses shared memory (%u B)", prod->info.shared_size);
      return false;
   }
   for (unsigned i = 0; i < 3; i++) {
      if (cons->info.workgroup_size[i] != prod->info.workgroup_size[i]) {
         snprintf(why, wl, "workgroup_size mismatch");
         return false;
      }
   }
   nir_function_impl *ci = nir_shader_get_entrypoint(cons);
   if (!ci || !nir_shader_get_entrypoint((nir_shader *) prod)) {
      snprintf(why, wl, "no entrypoint");
      return false;
   }

   nir_shader *pc = nir_shader_clone(NULL, prod);
   nir_function_impl *pi = nir_shader_get_entrypoint(pc);
   const char *bad = NULL;
   unsigned nstores = 0, nblk = 0;

   NIR_PASS(_, pc, nir_remove_dead_variables, nir_var_function_temp, NULL);
   nir_variable *out_var = nir_local_variable_create(pi, glsl_vec4_type(), "pons_csf_out");
   {
      nir_builder ib = nir_builder_at(nir_before_block(nir_start_block(pi)));
      nir_store_var(&ib, out_var, nir_imm_vec4(&ib, 0.0f, 0.0f, 0.0f, 0.0f), 0xf);
   }

   nir_foreach_block(blk, pi) {
      nblk++;
      nir_foreach_instr_safe(in, blk) {
         if (bad)
            break;
         if (in->type == nir_instr_type_jump) {
            const nir_jump_type jt = nir_instr_as_jump(in)->type;
            if (jt != nir_jump_break && jt != nir_jump_continue)
               bad = "producer has return / halt";
            continue;
         }
         if (in->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
         if (ii->intrinsic == nir_intrinsic_store_deref)
            continue;
         if (ii->intrinsic == nir_intrinsic_bindless_image_store) {
            nir_instr *hi = nir_def_instr(ii->src[0].ssa);
            nir_intrinsic_instr *r = (hi && hi->type == nir_instr_type_intrinsic) ?
                                     nir_instr_as_intrinsic(hi) : NULL;
            if (!r || r->intrinsic != nir_intrinsic_bindless_resource_ir3 ||
                nir_intrinsic_desc_set(r) != prod_uav_set ||
                !nir_src_is_const(r->src[0]) ||
                nir_src_as_uint(r->src[0]) != prod_uav_desc) {
               bad = "producer stores to unexpected UAV";
               break;
            }
            if (ii->src[3].ssa->bit_size != 32 || ii->src[3].ssa->num_components != 4) {
               bad = "producer UAV store is not fp32 vec4";
               break;
            }
            nir_builder sb = nir_builder_at(nir_before_instr(in));
            nir_store_var(&sb, out_var, ii->src[3].ssa, 0xf);
            nir_instr_remove(in);
            nstores++;
            continue;
         }
         if (!(nir_intrinsic_infos[ii->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE)) {
            snprintf(why, wl, "producer has side effect: %s",
                     nir_intrinsic_infos[ii->intrinsic].name);
            bad = why;
            break;
         }
      }
   }
   if (!bad && nstores == 0)
      bad = "producer has no store to target UAV";

   if (!bad) {
      nir_progress(true, pi, nir_metadata_none);
      NIR_PASS(_, pc, nir_opt_dce);
      nir_foreach_block(blk, pi) {
         nir_foreach_instr(in, blk) {
            if (bad)
               break;
            if (in->type == nir_instr_type_tex) {
               nir_tex_instr *t = nir_instr_as_tex(in);
               if (nir_tex_instr_src_index(t, nir_tex_src_texture_handle) < 0 ||
                   nir_tex_instr_src_index(t, nir_tex_src_texture_deref) >= 0 ||
                   nir_tex_instr_src_index(t, nir_tex_src_sampler_deref) >= 0 ||
                   nir_tex_instr_src_index(t, nir_tex_src_texture_offset) >= 0 ||
                   nir_tex_instr_src_index(t, nir_tex_src_sampler_offset) >= 0)
                  bad = "producer has non-bindless texture op";
               continue;
            }
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
            switch (ii->intrinsic) {
            case nir_intrinsic_bindless_resource_ir3:
               if (pons_c2_slot(slots, nir_intrinsic_desc_set(ii)) == PONS_C2_NO_SLOT) {
                  snprintf(why, wl, "producer reads set %u with no slot",
                           nir_intrinsic_desc_set(ii));
                  bad = why;
               }
               break;
            case nir_intrinsic_load_ubo: {
               nir_instr *hi = nir_def_instr(ii->src[0].ssa);
               if (hi->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(hi)->intrinsic != nir_intrinsic_bindless_resource_ir3)
                  bad = "producer UBO load without bindless handle";
               break;
            }
            case nir_intrinsic_load_workgroup_id:
            case nir_intrinsic_load_base_workgroup_id:
            case nir_intrinsic_load_local_invocation_id:
            case nir_intrinsic_load_global_invocation_id:
            case nir_intrinsic_load_num_workgroups:
            case nir_intrinsic_store_deref:
            case nir_intrinsic_load_deref:
               break;
            default:
               snprintf(why, wl, "producer uses unsupported intrinsic %s",
                        nir_intrinsic_infos[ii->intrinsic].name);
               bad = why;
               break;
            }
         }
      }
   }

   nir_tex_instr *txl = NULL;
   unsigned ntxl = 0;
   if (!bad) {
      nir_foreach_block(blk, ci) {
         nir_foreach_instr(in, blk) {
            if (bad)
               break;
            if (in->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *r = nir_instr_as_intrinsic(in);
               if (r->intrinsic == nir_intrinsic_bindless_resource_ir3 &&
                   (nir_intrinsic_desc_set(r) >= 32 ||
                    (slot_mask & (1u << nir_intrinsic_desc_set(r))))) {
                  snprintf(why, wl, "consumer already uses bindless set %u",
                           nir_intrinsic_desc_set(r));
                  bad = why;
               }
               continue;
            }
            if (in->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *t = nir_instr_as_tex(in);
            if (!pons_csf_tex_reads_texels(t))
               continue;
            int hi = nir_tex_instr_src_index(t, nir_tex_src_texture_handle);
            nir_instr *hin = hi >= 0 ? nir_def_instr(t->src[hi].src.ssa) : NULL;
            nir_intrinsic_instr *r = (hin && hin->type == nir_instr_type_intrinsic) ?
                                     nir_instr_as_intrinsic(hin) : NULL;
            if (!r || r->intrinsic != nir_intrinsic_bindless_resource_ir3) {
               bad = "consumer texel read without bindless handle";
               continue;
            }
            if (nir_intrinsic_desc_set(r) != tex_set)
               continue;
            if (!nir_src_is_const(r->src[0])) {
               bad = "consumer dynamic descriptor index in target set";
               continue;
            }
            if (nir_src_as_uint(r->src[0]) != tex_desc)
               continue;
            txl = t;
            ntxl++;
         }
      }
   }
   if (!bad && ntxl != 1) {
      snprintf(why, wl, "consumer has %u reads of (set %u, desc %u), expected 1",
               ntxl, tex_set, tex_desc);
      bad = why;
   }
   if (!bad && ((txl->op != nir_texop_txl && txl->op != nir_texop_tex && txl->op != nir_texop_txf) ||
                txl->is_shadow ||
                nir_alu_type_get_base_type(txl->dest_type) != nir_type_float ||
                nir_tex_instr_src_index(txl, nir_tex_src_offset) >= 0 ||
                txl->def.num_components > 4 ||
                (txl->def.bit_size != 32 && txl->def.bit_size != 16)))
      bad = "consumer read is not plain float txl/tex/txf";

   if (!bad && quant == 2) {
      nir_component_mask_t read_mask = nir_def_components_read(&txl->def);
      if (read_mask != 1u) {
         snprintf(why, wl, "UNORM8_X consumer reads mask 0x%x != 0x1", (unsigned) read_mask);
         bad = why;
      }
   }

   nir_function_impl *copy = NULL;
   nir_variable *cloned_out = NULL;
   unsigned ncl = 0;
   if (!bad) {
      copy = nir_function_impl_clone(cons, pi);
      nir_foreach_function_temp_variable(v, copy) {
         if (v->name && !strcmp(v->name, "pons_csf_out"))
            cloned_out = v;
      }
      if (!cloned_out) {
         bad = "cloned out_var not found";
      } else {
         nir_foreach_block(blk, copy) {
            nir_foreach_instr(in, blk) {
               ncl++;
               if (in->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
               if (ii->intrinsic == nir_intrinsic_bindless_resource_ir3)
                  nir_intrinsic_set_desc_set(ii, pons_c2_slot(slots, nir_intrinsic_desc_set(ii)));
            }
         }
      }
   }
   if (bad) {
      if (bad != why)
         snprintf(why, wl, "%s", bad);
      ralloc_free(pc);
      return false;
   }

   exec_list_append(&ci->locals, &copy->locals);
   nir_cf_list body;
   nir_cf_list_extract(&body, &copy->body);
   nir_cf_reinsert(&body, nir_before_instr(&txl->instr));
   nir_index_ssa_defs(ci);

   nir_builder b = nir_builder_at(nir_before_instr(&txl->instr));
   nir_def *v = nir_load_var(&b, cloned_out);
   nir_def *rep = NULL;
   if (quant == 1) {
      nir_def *q16 = nir_f2f16_rtne(&b, v);
      nir_def *q = txl->def.bit_size == 16 ? q16 : nir_f2f32(&b, q16);
      rep = nir_trim_vector(&b, q, txl->def.num_components);
   } else {
      nir_def *x = nir_fsat(&b, nir_channel(&b, v, 0));
      nir_def *scaled = nir_fmul_imm(&b, x, 255.0);
      nir_def *rounded = unorm_round == 1
                         ? nir_ffloor(&b, nir_fadd_imm(&b, scaled, 0.5))
                         : nir_fround_even(&b, scaled);
      nir_def *qx = nir_fmul_imm(&b, rounded, 1.0 / 255.0);
      if (txl->def.bit_size == 16)
         qx = nir_f2f16_rtne(&b, qx);
      nir_def *zero = nir_imm_floatN_t(&b, 0.0, txl->def.bit_size);
      nir_def *comps[4] = { qx, zero, zero, zero };
      rep = nir_vec(&b, comps, txl->def.num_components);
   }

   nir_def_rewrite_uses(&txl->def, rep);
   nir_instr_remove(&txl->instr);

   nir_progress(true, ci, nir_metadata_none);
   NIR_PASS(_, cons, nir_lower_vars_to_ssa);
   NIR_PASS(_, cons, nir_opt_dce);
   NIR_PASS(_, cons, nir_remove_dead_variables, nir_var_function_temp, NULL);

   BITSET_OR(cons->info.system_values_read, cons->info.system_values_read,
             pc->info.system_values_read);
   cons->info.uses_resource_info_query |= pc->info.uses_resource_info_query;
   cons->info.bit_sizes_float |= pc->info.bit_sizes_float;
   cons->info.bit_sizes_int |= pc->info.bit_sizes_int;
   cons->info.float_controls_execution_mode |= pc->info.float_controls_execution_mode;

   char sm[96];
   snprintf(why, wl, "ok: CS splice %u instrs/%u blks (%u stores -> SSA), prod set->slot %s, quant=%u",
            ncl, nblk, nstores, pons_c2_slots_str(slots, sm, sizeof(sm)), quant);
   ralloc_free(pc);
   return true;
}

static void
pons_csf_capture(struct tu_device *dev, struct tu_shader *shader, nir_shader *nir,
                 const struct tu_shader_key *key, const struct ir3_shader_key *ir3_key,
                 const struct ir3_shader_nir_options *nir_options,
                 const struct ir3_const_allocations *const_allocs)
{
   if (nir->info.stage != MESA_SHADER_COMPUTE || !nir->info.name)
      return;
   int pair = -1, kind = 0;
   for (int p = 0; p < PONS_CSF_NUM_PAIRS; p++) {
      if (!pons_csf_mode(p))
         continue;
      if (!strcmp(nir->info.name, k_pons_csf_pairs[p].prod_name)) {
         pair = p; kind = 1; break;
      }
      if (!strcmp(nir->info.name, k_pons_csf_pairs[p].cons_name)) {
         pair = p; kind = 2; break;
      }
   }
   if (pair < 0)
      return;
   shader->pons_csf_role = (uint8_t) ((pair << 2) | kind);
   if (__atomic_load_n(&shader->pons_csf, __ATOMIC_ACQUIRE))
      return;

   struct pons_csf_ext *ext = (struct pons_csf_ext *) calloc(1, sizeof(*ext));
   if (!ext)
      return;
   ext->dev = dev;
   ext->pair = pair;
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

   /* Collect bound descriptor sets and unique storage image UAV outputs from NIR */
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   if (impl) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(in, blk) {
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
            if (ii->intrinsic == nir_intrinsic_bindless_resource_ir3) {
               unsigned ds = nir_intrinsic_desc_set(ii);
               if (ds < MAX_SETS)
                  ext->set_mask |= 1u << ds;
            } else if (ii->intrinsic == nir_intrinsic_bindless_image_store) {
               nir_instr *hi = nir_def_instr(ii->src[0].ssa);
               nir_intrinsic_instr *r = (hi && hi->type == nir_instr_type_intrinsic) ?
                                        nir_instr_as_intrinsic(hi) : NULL;
               if (r && r->intrinsic == nir_intrinsic_bindless_resource_ir3 &&
                   nir_src_is_const(r->src[0])) {
                  unsigned us = nir_intrinsic_desc_set(r);
                  unsigned ud = nir_src_as_uint(r->src[0]);
                  bool seen = false;
                  for (unsigned k = 0; k < ext->nuav; k++)
                     if (ext->uav_set[k] == us && ext->uav_desc[k] == ud)
                        seen = true;
                  if (!seen && ext->nuav < PONS_CSF_MAX_UAVS) {
                     ext->uav_set[ext->nuav] = (uint8_t) us;
                     ext->uav_desc[ext->nuav] = (uint16_t) ud;
                     ext->nuav++;
                  }
               }
            }
         }
      }
   }

   {
      std::lock_guard<std::mutex> g(s_csf.mtx);
      ext->id = ++s_csf.next_id;
      s_csf.exts.push_back(ext);
   }
   __atomic_store_n(&shader->pons_csf, (void *) ext, __ATOMIC_RELEASE);
   fprintf(stderr, "[%s] captured %s CS NIR #%llu (%s, local=%ux%ux%u, sets=0x%x, nuav=%u)\n",
           k_pons_csf_pairs[pair].name, kind == 1 ? "producer" : "consumer",
           (unsigned long long) ext->id, nir->info.name,
           ext->local_size[0], ext->local_size[1], ext->local_size[2],
           ext->set_mask, ext->nuav);
}

void
pons_csf_ext_free(struct tu_device *dev, void *p)
{
   struct pons_csf_ext *ext = (struct pons_csf_ext *) p;
   if (!ext)
      return;
   {
      std::lock_guard<std::mutex> g(s_csf.mtx);
      for (size_t i = 0; i < s_csf.exts.size(); i++) {
         if (s_csf.exts[i] == ext) {
            s_csf.exts.erase(s_csf.exts.begin() + i);
            break;
         }
      }
   }
   for (unsigned i = 0; i < ext->nfused; i++) {
      if (ext->fused[i].sh)
         vk_pipeline_cache_object_unref(&dev->vk, &ext->fused[i].sh->base);
   }
   ralloc_free(ext->nir);
   free(ext);
}

void *
pons_csf_detach(struct tu_shader *s)
{
   if (!s)
      return NULL;
   return __atomic_exchange_n(&s->pons_csf, (void *) NULL, __ATOMIC_ACQ_REL);
}

void
pons_csf_attach(struct tu_device *dev, struct tu_shader *s, void *ext)
{
   if (!ext)
      return;
   void *expected = NULL;
   if (!s || !__atomic_compare_exchange_n(&s->pons_csf, &expected, ext, false,
                                          __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
      pons_csf_ext_free(dev, ext);
}

bool
pons_csf_get_info(const struct tu_shader *sh, struct pons_csf_shader_info *out)
{
   memset(out, 0, sizeof(*out));
   const struct pons_csf_ext *ext = sh ?
      (const struct pons_csf_ext *) __atomic_load_n(&sh->pons_csf, __ATOMIC_ACQUIRE) : NULL;
   if (!ext)
      return false;
   out->pair = ext->pair;
   out->kind = ext->kind;
   out->id = ext->id;
   out->set_mask = ext->set_mask;
   for (unsigned i = 0; i < 3; i++)
      out->local_size[i] = ext->local_size[i];
   out->nuav = ext->nuav;
   for (unsigned k = 0; k < ext->nuav; k++) {
      out->uav_set[k] = ext->uav_set[k];
      out->uav_desc[k] = ext->uav_desc[k];
   }
   return true;
}

/* Also find the sampler descriptor used by the unique texel read of (tex_set, tex_desc) */
static bool
pons_csf_find_tex_sampler(const nir_shader *nir, unsigned tex_set, unsigned tex_desc,
                          bool *has_samp, unsigned *samp_set, unsigned *samp_desc)
{
   *has_samp = false;
   *samp_set = 0;
   *samp_desc = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint((nir_shader *) nir);
   if (!impl)
      return false;
   unsigned found = 0;
   nir_foreach_block(blk, impl) {
      nir_foreach_instr(in, blk) {
         if (in->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t = nir_instr_as_tex(in);
         if (!pons_csf_tex_reads_texels(t))
            continue;
         int hi = nir_tex_instr_src_index(t, nir_tex_src_texture_handle);
         nir_instr *hin = hi >= 0 ? nir_def_instr(t->src[hi].src.ssa) : NULL;
         nir_intrinsic_instr *r = (hin && hin->type == nir_instr_type_intrinsic) ?
                                  nir_instr_as_intrinsic(hin) : NULL;
         if (!r || r->intrinsic != nir_intrinsic_bindless_resource_ir3 ||
             nir_intrinsic_desc_set(r) != tex_set ||
             !nir_src_is_const(r->src[0]) ||
             nir_src_as_uint(r->src[0]) != tex_desc)
            continue;
         found++;
         int si = nir_tex_instr_src_index(t, nir_tex_src_sampler_handle);
         if (si >= 0) {
            nir_instr *sin = nir_def_instr(t->src[si].src.ssa);
            nir_intrinsic_instr *sr = (sin && sin->type == nir_instr_type_intrinsic) ?
                                      nir_instr_as_intrinsic(sin) : NULL;
            if (!sr || sr->intrinsic != nir_intrinsic_bindless_resource_ir3 ||
                !nir_src_is_const(sr->src[0]))
               return false;
            *has_samp = true;
            *samp_set = nir_intrinsic_desc_set(sr);
            *samp_desc = nir_src_as_uint(sr->src[0]);
         }
      }
   }
   return found == 1;
}

bool
pons_csf_consumer_sampler(const struct tu_shader *cons, unsigned tex_set, unsigned tex_desc,
                          bool *has_samp, unsigned *samp_set, unsigned *samp_desc)
{
   const struct pons_csf_ext *ext = cons ?
      (const struct pons_csf_ext *) __atomic_load_n(&cons->pons_csf, __ATOMIC_ACQUIRE) : NULL;
   if (!ext || ext->kind != 2 || !ext->nir)
      return false;
   return pons_csf_find_tex_sampler(ext->nir, tex_set, tex_desc, has_samp, samp_set, samp_desc);
}

struct tu_shader *
pons_csf_fused_shader(struct tu_device *dev, struct tu_shader *cons,
                      uint64_t prod_id, unsigned prod_uav_set, unsigned prod_uav_desc,
                      unsigned tex_set, unsigned tex_desc, uint32_t slots,
                      const char **why_out)
{
   *why_out = NULL;
   struct pons_csf_ext *cext = cons ?
      (struct pons_csf_ext *) __atomic_load_n(&cons->pons_csf, __ATOMIC_ACQUIRE) : NULL;
   if (!cext || cext->kind != 2) {
      *why_out = "consumer CS NIR not captured";
      return NULL;
   }
   std::lock_guard<std::mutex> g(s_csf.mtx);
   for (unsigned i = 0; i < cext->nfused; i++) {
      struct pons_csf_fused_entry *f = &cext->fused[i];
      if (f->prod_id == prod_id && f->slots == slots &&
          f->prod_uav_set == prod_uav_set && f->prod_uav_desc == prod_uav_desc &&
          f->tex_set == tex_set && f->tex_desc == tex_desc) {
         if (!f->sh)
            *why_out = f->why;
         return f->sh;
      }
   }
   struct pons_csf_ext *pext = NULL;
   for (auto *e : s_csf.exts) {
      if (e->id == prod_id && e->kind == 1 && e->pair == cext->pair) {
         pext = e;
         break;
      }
   }
   if (!pext || !pext->nir) {
      *why_out = "producer CS NIR not found";
      return NULL;
   }
   if (cext->nfused >= ARRAY_SIZE(cext->fused)) {
      *why_out = "fused CS cache full";
      return NULL;
   }
   struct pons_csf_fused_entry *e = &cext->fused[cext->nfused++];
   memset(e, 0, sizeof(*e));
   e->prod_id = prod_id;
   e->slots = slots;
   e->prod_uav_set = (uint8_t) prod_uav_set;
   e->prod_uav_desc = (uint16_t) prod_uav_desc;
   e->tex_set = (uint8_t) tex_set;
   e->tex_desc = (uint16_t) tex_desc;
   *why_out = e->why;

   nir_shader *n = nir_shader_clone(NULL, cext->nir);
   char why[140] = "";
   unsigned unorm_round = (unsigned) pons_c1_env_int("TU_FUSE_SSAO_ROUND", 0);
   if (!pons_csf_splice(n, pext->nir, slots, prod_uav_set, prod_uav_desc,
                        tex_set, tex_desc, k_pons_csf_pairs[cext->pair].quant,
                        unorm_round, why, sizeof(why))) {
      ralloc_free(n);
      snprintf(e->why, sizeof(e->why), "splice: %s", why);
      fprintf(stderr, "[%s] fused CS NOT built: %s\n",
              k_pons_csf_pairs[cext->pair].name, e->why);
      return NULL;
   }

   static const char obj_key[] = "pons-v131-csf-fused-cs";
   struct tu_shader *sh = tu_shader_init(dev, obj_key, sizeof(obj_key));
   if (!sh) {
      ralloc_free(n);
      snprintf(e->why, sizeof(e->why), "out of memory");
      return NULL;
   }
   sh->const_state = cext->const_state;
   memcpy(sh->dynamic_descriptor_sizes, cext->dynamic_descriptor_sizes,
          sizeof(sh->dynamic_descriptor_sizes));
   sh->active_desc_sets = cext->active_desc_sets | (uint8_t) pons_c2_slot_mask(slots);

   struct ir3_shader_nir_options no = cext->nir_options;
   struct ir3_const_allocations ca = cext->const_allocs;
   int64_t t0 = os_time_get_nano();
   VkResult r = pons_tu_shader_create_tail(dev, sh, n, &cext->key, &cext->ir3_key,
                                           no, ca, false);
   if (r != VK_SUCCESS) {
      snprintf(e->why, sizeof(e->why), "ir3 compile/upload failed (%d)", (int) r);
      fprintf(stderr, "[%s] fused CS NOT built: %s\n",
              k_pons_csf_pairs[cext->pair].name, e->why);
      return NULL;
   }
   const struct ir3_info *in = &sh->variant->info;
   fprintf(stderr, "[%s] fused CS built in %.1f ms (%s): waves=%d max_reg=%d "
           "max_hreg=%d instrs=%u pre=%u nops=%u constlen=%u stp=%u ldp=%u\n",
           k_pons_csf_pairs[cext->pair].name, (os_time_get_nano() - t0) / 1e6, why,
           (int) in->max_waves, (int) in->max_reg, (int) in->max_half_reg,
           in->instrs_count, in->preamble_instrs_count, in->nops_count,
           in->constlen, in->stp_count, in->ldp_count);
   e->sh = sh;
   *why_out = NULL;
   return sh;
}
/* ==== end PONS v131 CS (shader side) ====================================== */
'''

SH_CC_CAPTURE_ANCHOR = '''   /* PONS v127 C2: same for the bloom upsample / bloom composite FS. */
   if (__builtin_expect(pons_c2_mode() != 0, 0))
      pons_c2_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs,
                      layout);'''

SH_CC_CAPTURE_NEW = '''   /* PONS v127 C2: same for the bloom upsample / bloom composite FS. */
   if (__builtin_expect(pons_c2_mode() != 0, 0))
      pons_c2_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs,
                      layout);
   /* PONS v131 CS: keep pre-finalize NIR of SSR / SSAO CS pairs. */
   if (__builtin_expect(pons_csf_any_mode() != 0, 0))
      pons_csf_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs);'''

SH_CC_FREE_ANCHOR = '''   if (shader->pons_c2)   /* PONS v127 C2 */
      pons_c2_ext_free(dev, shader->pons_c2);'''

SH_CC_FREE_NEW = '''   if (shader->pons_c2)   /* PONS v127 C2 */
      pons_c2_ext_free(dev, shader->pons_c2);
   if (shader->pons_csf)  /* PONS v131 CS */
      pons_csf_ext_free(dev, shader->pons_csf);'''

# Also declare pons_csf_consumer_sampler in tu_shader.h
SH_H_DECL_NEW = SH_H_DECL_NEW.replace(
    'struct tu_shader *\npons_csf_fused_shader',
    'bool pons_csf_consumer_sampler(const struct tu_shader *cons, unsigned tex_set, unsigned tex_desc,\n'
    '                               bool *has_samp, unsigned *samp_set, unsigned *samp_desc);\n'
    'struct tu_shader *\npons_csf_fused_shader'
)

# ============================================================================
# 5. src/freedreno/vulkan/tu_pipeline.cc  (compute pipeline cache bypass + detach/attach)
# ============================================================================
PIPE_ANCHOR_1 = '''   /* PONS v122 C1: tag the CAS CS; compile it in-process once (NIR capture). */
   bool pons_c1_is_cas;   /* no initializer: 'goto fail' may cross it */
   pons_c1_is_cas = __builtin_expect(pons_c1_mode() != 0, 0) &&
                    pons_c1_spirv_has(stage_info, true);
   if (shader && pons_c1_is_cas && pons_c1_need_compile_cs()) {
      vk_pipeline_cache_object_unref(&dev->vk, &shader->base);
      shader = NULL;
   }'''

PIPE_NEW_1 = '''   /* PONS v122 C1: tag the CAS CS; compile it in-process once (NIR capture). */
   bool pons_c1_is_cas;   /* no initializer: 'goto fail' may cross it */
   pons_c1_is_cas = __builtin_expect(pons_c1_mode() != 0, 0) &&
                    pons_c1_spirv_has(stage_info, true);
   if (shader && pons_c1_is_cas && pons_c1_need_compile_cs()) {
      vk_pipeline_cache_object_unref(&dev->vk, &shader->base);
      shader = NULL;
   }
   /* PONS v131 CS: tag SSR / SSAO CS pairs; compile in-process once for NIR capture. */
   uint8_t pons_csf_role;
   pons_csf_role = __builtin_expect(pons_csf_any_mode() != 0, 0)
                   ? pons_csf_spirv_role(stage_info) : 0;
   if (shader && pons_csf_role && pons_csf_need_compile(shader, pons_csf_role)) {
      vk_pipeline_cache_object_unref(&dev->vk, &shader->base);
      shader = NULL;
   }'''

PIPE_ANCHOR_2 = '''      shader = tu_pipeline_cache_insert(cache, shader);
   }
   if (pons_c1_is_cas && shader)   /* PONS v122 C1 */
      shader->pons_c1_kind = 1;'''

PIPE_NEW_2 = '''      void *pons_csf_ext = pons_csf_detach(shader);   /* PONS v131 CS */
      shader = tu_pipeline_cache_insert(cache, shader);
      pons_csf_attach(dev, shader, pons_csf_ext);
   }
   if (pons_c1_is_cas && shader)   /* PONS v122 C1 */
      shader->pons_c1_kind = 1;
   if (pons_csf_role && shader)    /* PONS v131 CS */
      shader->pons_csf_role = pons_csf_role;'''

# ============================================================================
# 6. src/freedreno/vulkan/tu_cmd_buffer.h
# ============================================================================
CMD_H_STRUCT_ANCHOR = '''   /* PONS v129 C2h: the bound graphics pipeline, for its static blend state */
   const struct tu_pipeline *pons_gfx_pipeline;'''

CMD_H_STRUCT_NEW = '''   /* PONS v131 CS (TU_FUSE_SSR / TU_FUSE_SSAO): primary CS->CS fusion */
   struct {
      struct {
         bool armed, decided;
         uint64_t seq, prod_id;
         uint32_t *run_val;
         uint32_t pred_bit;
         uint32_t blocks[3], offsets[3];
         uint32_t W, H, hw_fmt;
         uint8_t uav_set;
         uint16_t uav_desc;
         uint64_t uav_va, uav_lo, uav_hi;
         uint32_t prod_mask;
         uint64_t prod_set_iova[MAX_SETS];
         uint32_t nin;
         uint64_t in_va[24];
         const char *btw[8];
         uint32_t nbtw;
         const char *why;
         /* mode 2 skip watch */
         bool skip_on;
         uint32_t *skip_val;
         uint32_t skip_orig;
         uint64_t skip_seq, skip_va, skip_lo, skip_hi;
      } p[PONS_CSF_NUM_PAIRS];
      bool any_armed, any_skip, in_g2;
      uint32_t fuse_raw; /* compute bindless slots bound by raw iova */
      /* secondary scan against active primary mode-2 skip ranges */
      bool sk_mixed[PONS_CSF_NUM_PAIRS];
      uint32_t sk_hits[PONS_CSF_NUM_PAIRS];
      uint32_t sk_unscanned[PONS_CSF_NUM_PAIRS];
      uint64_t sk_seq[PONS_CSF_NUM_PAIRS];
      struct pons_touch_hit sk_hit[PONS_CSF_NUM_PAIRS];
   } pons_csf;
   /* PONS v129 C2h: the bound graphics pipeline, for its static blend state */
   const struct tu_pipeline *pons_gfx_pipeline;'''

CMD_H_WATCH_ANCHOR = '''   ((c)->pons_c2b.armed && !(c)->pons_c2b.decided) || \\
   (c)->pons_c2.skip_on)   /* PONS v128 C4; PONS v129 C2h: skipped producer RT;
                            * PONS v130 C2b: MB#2 armed */'''

CMD_H_WATCH_NEW = '''   ((c)->pons_c2b.armed && !(c)->pons_c2b.decided) || \\
   (c)->pons_c2.skip_on || \\
   (c)->pons_csf.any_armed || (c)->pons_csf.any_skip) /* PONS v128 C4; v129 C2h; v130 C2b; v131 CS */
/* PONS v131 CS: primary CS->CS watch hooks */
void pons_csf_on_op(struct tu_cmd_buffer *cmd, const char *tag);
void pons_csf_on_xfer(struct tu_cmd_buffer *cmd, const char *op,
                      const struct tu_image *src, const struct tu_image *dst);'''

# ============================================================================
# 7. src/freedreno/vulkan/tu_clear_blit.cc
# ============================================================================
CB_ANCHOR = '''if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on, 0))   /* PONS v121 G1, v128 C4; PONS v129 C2h */'''
CB_NEW = '''if (__builtin_expect(pons_rt_on() || cmd->pons_c4.armed || cmd->pons_c2.skip_on || cmd->pons_csf.any_skip, 0)) /* PONS v121 G1, v128 C4, v129 C2h, v131 CS */'''

# ============================================================================
# 8. src/freedreno/vulkan/tu_cmd_buffer.cc
# ============================================================================
CMD_CC_TRACE_ANCHOR = '''   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_op(cmd, tag);'''

CMD_CC_TRACE_NEW = '''   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_op(cmd, tag);
   if (__builtin_expect((cmd->pons_csf.any_armed || cmd->pons_csf.any_skip) && !cmd->pons_csf.in_g2, 0)) /* PONS v131 CS */
      pons_csf_on_op(cmd, tag);'''

CMD_CC_XFER_ANCHOR = '''   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_xfer(cmd, op, src, dst);'''

CMD_CC_XFER_NEW = '''   if (__builtin_expect(cmd->pons_c2.skip_on, 0))   /* PONS v129 C2h */
      pons_c2h_on_xfer(cmd, op, src, dst);
   if (__builtin_expect(cmd->pons_csf.any_skip, 0))   /* PONS v131 CS */
      pons_csf_on_xfer(cmd, op, src, dst);'''

CMD_CC_RESET_ANCHOR = '''   memset(&cmd_buffer->pons_c4, 0, sizeof(cmd_buffer->pons_c4));   /* PONS v128 C4 */'''

CMD_CC_RESET_NEW = '''   memset(&cmd_buffer->pons_c4, 0, sizeof(cmd_buffer->pons_c4));   /* PONS v128 C4 */
   memset(&cmd_buffer->pons_csf, 0, sizeof(cmd_buffer->pons_csf)); /* PONS v131 CS */'''

CMD_CC_RAW_ANCHOR = '''   const uint32_t raw = bp == VK_PIPELINE_BIND_POINT_GRAPHICS ? cmd->pons_c2.fuse_raw : 0;'''

CMD_CC_RAW_NEW = '''   const uint32_t raw = bp == VK_PIPELINE_BIND_POINT_GRAPHICS ? cmd->pons_c2.fuse_raw : cmd->pons_csf.fuse_raw;'''

CMD_CC_END_ANCHOR = '''   if (__builtin_expect(cmd_buffer->pons_c4.armed, 0))   /* PONS v128 C4 */
      pons_c4_on_end_cmdbuf(cmd_buffer);'''

CMD_CC_END_NEW = '''   if (__builtin_expect(cmd_buffer->pons_c4.armed, 0))   /* PONS v128 C4 */
      pons_c4_on_end_cmdbuf(cmd_buffer);
   if (__builtin_expect(cmd_buffer->pons_csf.any_armed || cmd_buffer->pons_csf.any_skip, 0)) /* PONS v131 CS */
      pons_csf_on_end_cmdbuf(cmd_buffer);'''

CMD_CC_EXEC_ANCHOR = '''      if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
         pons_c2h_on_exec(cmd, secondary);'''

CMD_CC_EXEC_NEW = '''      if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
         pons_c2h_on_exec(cmd, secondary);
      if (__builtin_expect(pons_csf_any_skip_mode(), 0)) /* PONS v131 CS */
         pons_csf_on_exec(cmd, secondary);'''

CMD_CC_BR_ANCHOR = '''   if (__builtin_expect(pons_c4_mode() != 0, 0))   /* PONS v128 C4 */
      pons_c4_on_begin_rendering(cmd, pRenderingInfo);'''

CMD_CC_BR_NEW = '''   if (__builtin_expect(pons_c4_mode() != 0, 0))   /* PONS v128 C4 */
      pons_c4_on_begin_rendering(cmd, pRenderingInfo);
   if (__builtin_expect(cmd->pons_csf.any_skip, 0)) /* PONS v131 CS */
      pons_csf_check_rp(cmd, pRenderingInfo);'''

CMD_CC_DRAW_ANCHOR = '''   if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
      pons_c2h_scan_draw<CHIP>(cmd);'''

CMD_CC_DRAW_NEW = '''   if (__builtin_expect(pons_c2_mode() == 2, 0))   /* PONS v129 C2h */
      pons_c2h_scan_draw<CHIP>(cmd);
   if (__builtin_expect(pons_csf_any_skip_mode(), 0)) /* PONS v131 CS */
      pons_csf_scan_draw<CHIP>(cmd);'''

CMD_CC_DISP_ANCHOR = '''   if (__builtin_expect(pons_c1_mode() != 0, 0) &&   /* PONS v122 C1 */
       pons_c1_dispatch<CHIP>(cmd_buffer, &info))
      return;'''

CMD_CC_DISP_NEW = '''   if (__builtin_expect(pons_c1_mode() != 0, 0) &&   /* PONS v122 C1 */
       pons_c1_dispatch<CHIP>(cmd_buffer, &info))
      return;
   if (__builtin_expect(pons_csf_any_mode() != 0, 0) && !cmd_buffer->pons_csf.in_g2 && /* PONS v131 CS */
       pons_csf_dispatch<CHIP>(cmd_buffer, &info))
      return;'''

# Main command-side implementation inserted right after pons_c2h_on_xfer (before tu_EndCommandBuffer)
CMD_CC_COMMON = r'''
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
'''

# Dispatch + G2 implementation inserted right after pons_c1_dispatch (before tu_CmdDispatchBase)
CMD_CC_DISPATCH = r'''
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
         desc_iova0 = G.desc_bo->iova;
         desc_iova1 = G.desc_bo->iova + G.desc_stride;
         done_iova = G.done_bo->iova;
      }

      cmd->pons_csf.in_g2 = true;
      const uint64_t saved_iova = ds->set_iova[uset];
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
'''

# ============================================================================
# Apply / dry-check all 8 files
# ============================================================================
patch_file("src/freedreno/ir3/ir3_nir.c", "pons_cs_opt_hist_v131", [
    ("static bool\npons_cs_opt_0674_ssr_v116(nir_shader *s)",
     IR3_NIR_HELPER + "static bool\npons_cs_opt_0674_ssr_v116(nir_shader *s)", 1),
    (IR3_NIR_CALL_ANCHOR, IR3_NIR_CALL_NEW, 1),
])

patch_file("src/freedreno/vulkan/tu_device.cc", "TU_OPT_HIST", [
    (DEV_ANCHOR, DEV_NEW, 1),
])

patch_file("src/freedreno/vulkan/tu_shader.h", "PONS_CSF_NUM_PAIRS", [
    (SH_H_FIELD_ANCHOR, SH_H_FIELD_NEW, 1),
    (SH_H_DECL_ANCHOR, SH_H_DECL_NEW, 1),
])

patch_file("src/freedreno/vulkan/tu_shader.cc", "pons_csf_splice", [
    ("/* ==== end PONS v127 C2 (shader side) ===================================== */",
     "/* ==== end PONS v127 C2 (shader side) ===================================== */\n" + SH_CC_IMPL, 1),
    (SH_CC_CAPTURE_ANCHOR, SH_CC_CAPTURE_NEW, 1),
    (SH_CC_FREE_ANCHOR, SH_CC_FREE_NEW, 1),
])

patch_file("src/freedreno/vulkan/tu_pipeline.cc", "pons_csf_role", [
    (PIPE_ANCHOR_1, PIPE_NEW_1, 1),
    (PIPE_ANCHOR_2, PIPE_NEW_2, 1),
])

patch_file("src/freedreno/vulkan/tu_cmd_buffer.h", "pons_csf_on_op", [
    (CMD_H_STRUCT_ANCHOR, CMD_H_STRUCT_NEW, 1),
    (CMD_H_WATCH_ANCHOR, CMD_H_WATCH_NEW, 1),
])

patch_file("src/freedreno/vulkan/tu_clear_blit.cc", "cmd->pons_csf.any_skip", [
    (CB_ANCHOR, CB_NEW, 7),
])

patch_file("src/freedreno/vulkan/tu_cmd_buffer.cc", "PONS_CSF_PRED_BASE", [
    (CMD_CC_TRACE_ANCHOR, CMD_CC_TRACE_NEW, 1),
    (CMD_CC_XFER_ANCHOR, CMD_CC_XFER_NEW, 1),
    (CMD_CC_RESET_ANCHOR, CMD_CC_RESET_NEW, 1),
    (CMD_CC_RAW_ANCHOR, CMD_CC_RAW_NEW, 1),
    ("/* ==== end PONS v129 C2h (readers) ========================================= */",
     "/* ==== end PONS v129 C2h (readers) ========================================= */\n" + CMD_CC_COMMON, 1),
    (CMD_CC_END_ANCHOR, CMD_CC_END_NEW, 1),
    (CMD_CC_EXEC_ANCHOR, CMD_CC_EXEC_NEW, 1),
    (CMD_CC_BR_ANCHOR, CMD_CC_BR_NEW, 1),
    (CMD_CC_DRAW_ANCHOR, CMD_CC_DRAW_NEW, 1),
    ("/* ==== end PONS v122 C1 (dispatch) ========================================= */",
     "/* ==== end PONS v122 C1 (dispatch) ========================================= */\n" + CMD_CC_DISPATCH, 1),
    (CMD_CC_DISP_ANCHOR, CMD_CC_DISP_NEW, 1),
])

print("ALL DONE (DRY=%d)" % (1 if DRY else 0))
