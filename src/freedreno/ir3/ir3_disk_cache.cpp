/*
 * Copyright © 2020 Google, Inc.
 * SPDX-License-Identifier: MIT
 */

#include "nir_serialize.h"

#include "ir3_compiler.h"
#include "ir3_nir.h"
#include <type_traits>

#define debug 0

/*
 * Shader disk-cache implementation.
 *
 * Note that at least in the EGL_ANDROID_blob_cache, we should never
 * rely on inter-dependencies between different cache entries:
 *
 *    No guarantees are made as to whether a given key/value pair is present in
 *    the cache after the set call.  If a different value has been associated
 *    with the given key in the past then it is undefined which value, if any,
 *    is associated with the key after the set call.  Note that while there are
 *    no guarantees, the cache implementation should attempt to cache the most
 *    recently set value for a given key.
 *
 * for this reason, because binning pass variants share const_state with
 * their draw-pass counterpart, both variants are serialized together.
 */

void
ir3_disk_cache_init(struct ir3_compiler *compiler)
{
   if (ir3_shader_debug & IR3_DBG_NOCACHE)
      return;

   const char *renderer = fd_dev_name(compiler->dev_id);

   blake3_hasher ctx;
   uint8_t blake3[BLAKE3_KEY_LEN];
   _mesa_blake3_init(&ctx);
   if (!disk_cache_get_function_identifier((void *)ir3_disk_cache_init, &ctx))
      return;
   _mesa_blake3_update(&ctx, &compiler->options.uche_trap_base,
                     sizeof(compiler->options.uche_trap_base));
   _mesa_blake3_update(&ctx, &compiler->delay_slots,
                     sizeof(compiler->delay_slots));
   uint32_t pons_flags = 0;
   const char *e_mad = getenv("TU_FAST_MAD");
   if (e_mad && e_mad[0] >= '1' && e_mad[0] <= '3') pons_flags |= (uint32_t)(e_mad[0] - '0') << 4;
   const char *e_strip = getenv("TU_STRIP_DEPTH_ONLY_VS");
   if (e_strip && e_strip[0] == '1') pons_flags |= 2u;
   const char *e_ep = getenv("TU_EARLY_PREAMBLE");
   if (e_ep && e_ep[0] >= '1' && e_ep[0] <= '5') pons_flags |= (uint32_t)(e_ep[0] - '0') << 8;
   const char *e_fp16 = getenv("TU_FAST_FP16");
   if (e_fp16 && e_fp16[0] >= '1' && e_fp16[0] <= '9') pons_flags |= (uint32_t)(e_fp16[0] - '0') << 12;
   const char *e_ps = getenv("TU_POSTSCHED_OPT");
   if (e_ps && e_ps[0] >= '1' && e_ps[0] <= '6') pons_flags |= (uint32_t)(e_ps[0] - '0') << 16;
   uint32_t unroll_cap = compiler->nir_options.max_unroll_iterations;
   pons_flags |= (unroll_cap & 0xffu) << 20;
   const char *e_pow = getenv("TU_POW_MUL");
   if (e_pow && e_pow[0] == '1') pons_flags |= (1u << 29);
   const char *e_tcap = getenv("TU_SCHED_TEX_CAP");
   uint32_t tcap = (e_tcap && e_tcap[0] >= '1' && e_tcap[0] <= '9') ? (uint32_t)atoi(e_tcap) : 8u;
   const char *e_pspec = getenv("TU_PREAMBLE_SPEC");
   uint32_t pspec = (e_pspec && e_pspec[0] == '1') ? 1u : 0u;
   const char *e_rp = getenv("TU_SCHED_READY_PRIO");
   uint32_t rprio = (e_rp && e_rp[0] >= '1' && e_rp[0] <= '2') ? (uint32_t)(e_rp[0] - '0') : 0u;
   const char *e_lmkb = getenv("TU_CS_LM_KB");
   uint32_t lmkb = (e_lmkb && e_lmkb[0] >= '1' && e_lmkb[0] <= '9') ? ((uint32_t)atoi(e_lmkb) & 0x7fu) : 0u;
   uint32_t pons_flags2 = (51u << 24) | ((rprio & 0xfu) << 16) | ((tcap & 0xffu) << 8) | (lmkb << 1) | pspec;
   const char *e_licm = getenv("TU_LICM");
   const char *e_f2u = getenv("TU_FAST_F2U");
   const char *e_nzs = getenv("TU_CS_NO_ZERO_SHARED");
   const char *e_csf = getenv("TU_CS_SHARED_FENCE");
   const char *e_bsy = getenv("TU_BAR_NO_POST_SY");
   const char *e_css = getenv("TU_CS_SS_CAP");
   const char *e_reassoc = getenv("TU_CS_REASSOC");
   uint32_t pons_flags3 =
      (((e_licm && e_licm[0] >= '1' && e_licm[0] <= '6') ? (uint32_t)(e_licm[0] - '0') : 0u)) |
      (((e_f2u && e_f2u[0] >= '1' && e_f2u[0] <= '2') ? (uint32_t)(e_f2u[0] - '0') : 0u) << 4) |
      (((e_nzs && e_nzs[0] == '1') ? 1u : 0u) << 8) |
      (((e_csf && e_csf[0] == '0') ? 1u : 0u) << 12) |
      (((e_bsy && e_bsy[0] == '1') ? 1u : 0u) << 16) |
      (((e_css && e_css[0] >= '1' && e_css[0] <= '8') ? (uint32_t)(e_css[0] - '0') : 8u) << 20) |
      (((e_reassoc && e_reassoc[0] >= '1' && e_reassoc[0] <= '2') ? (uint32_t)(e_reassoc[0] - '0') : 0u) << 24) |
      (((getenv("TU_POSTSCHED_PRED_PRIO") && getenv("TU_POSTSCHED_PRED_PRIO")[0] == '1') ? 1u : 0u) << 26) |
      (((getenv("TU_CS_SINGLE_WAVE_BAR") && getenv("TU_CS_SINGLE_WAVE_BAR")[0] == '1') ? 1u : 0u) << 27) |
      (((getenv("TU_CS_RR") && getenv("TU_CS_RR")[0] == '1') ? 1u : 0u) << 28) |
      (((getenv("TU_ROTATE_LOOPS") && getenv("TU_ROTATE_LOOPS")[0] >= '1' && getenv("TU_ROTATE_LOOPS")[0] <= '2') ? (uint32_t)(getenv("TU_ROTATE_LOOPS")[0] - '0') : 0u) << 29);
   _mesa_blake3_update(&ctx, &pons_flags, sizeof(pons_flags));
   _mesa_blake3_update(&ctx, &pons_flags2, sizeof(pons_flags2));
   const char *e_ftex = getenv("TU_FAST_FP16_TEX");
   const char *e_csdbl = getenv("TU_CS_DBL_TS");
   const char *e_fsdbl = getenv("TU_FS_DBL_TS_MAX");
   const char *e_pftxl = getenv("TU_PREFETCH_TXL0");
   uint32_t fsdbl_v = (e_fsdbl && e_fsdbl[0]) ? ((uint32_t)(atoi(e_fsdbl) & 0x7fu) | 0x80u) : 0u;
   uint32_t pons_flags4 = ((e_ftex && e_ftex[0] >= '1' && e_ftex[0] <= '2') ? (uint32_t)(e_ftex[0] - '0') : 0u) |
      (((getenv("TU_PREFETCH_CHASE") && getenv("TU_PREFETCH_CHASE")[0] == '1') ? 1u : 0u) << 4) |
      (((e_pftxl && e_pftxl[0] == '1') ? 1u : 0u) << 5) |
      (((e_csdbl && e_csdbl[0] >= '1' && e_csdbl[0] <= '2') ? (uint32_t)(e_csdbl[0] - '0') : 0u) << 8) |
      (fsdbl_v << 12) |
      (((getenv("TU_SFU_FOLD") && getenv("TU_SFU_FOLD")[0] >= '1' && getenv("TU_SFU_FOLD")[0] <= '3') ? (uint32_t)(getenv("TU_SFU_FOLD")[0] - '0') : 0u) << 20) |
      (((getenv("TU_PREAMBLE_OPT") && getenv("TU_PREAMBLE_OPT")[0] == '1') ? 1u : 0u) << 22) |
      (((getenv("TU_BLEND_MAT") && getenv("TU_BLEND_MAT")[0] >= '1' && getenv("TU_BLEND_MAT")[0] <= '3') ? (uint32_t)(getenv("TU_BLEND_MAT")[0] - '0') : 0u) << 24) |
      (((getenv("TU_TIGHT_CS_SCHED") && getenv("TU_TIGHT_CS_SCHED")[0] >= '1' && getenv("TU_TIGHT_CS_SCHED")[0] <= '3') ? (uint32_t)(getenv("TU_TIGHT_CS_SCHED")[0] - '0') : 0u) << 26) |
      (((getenv("TU_FP16_PHI") && getenv("TU_FP16_PHI")[0] >= '1' && getenv("TU_FP16_PHI")[0] <= '3') ? (uint32_t)(getenv("TU_FP16_PHI")[0] - '0') : 0u) << 28) |
      (((getenv("TU_VEC_SCALAR_MUL") && getenv("TU_VEC_SCALAR_MUL")[0] >= '1' && getenv("TU_VEC_SCALAR_MUL")[0] <= '2') ? 1u : 0u) << 30) |
      (((getenv("TU_UNIFORM_LDS") && getenv("TU_UNIFORM_LDS")[0] >= '1' && getenv("TU_UNIFORM_LDS")[0] <= '2') ? 1u : 0u) << 31);
   _mesa_blake3_update(&ctx, &pons_flags3, sizeof(pons_flags3));
   _mesa_blake3_update(&ctx, &pons_flags4, sizeof(pons_flags4));
   uint32_t pons_flags5 =
      ((getenv("TU_FS_RR") && getenv("TU_FS_RR")[0] >= '1' && getenv("TU_FS_RR")[0] <= '2') ? (uint32_t)(getenv("TU_FS_RR")[0] - '0') : 0u) |
      (((getenv("TU_SAM_CLUSTER") && getenv("TU_SAM_CLUSTER")[0] >= '1' && getenv("TU_SAM_CLUSTER")[0] <= '4') ? (uint32_t)(getenv("TU_SAM_CLUSTER")[0] - '0') : 0u) << 4) |
      (((getenv("TU_CLIFF_SCHED") && getenv("TU_CLIFF_SCHED")[0] >= '1' && getenv("TU_CLIFF_SCHED")[0] <= '3') ? (uint32_t)(getenv("TU_CLIFF_SCHED")[0] - '0') : 0u) << 8) |
      (((getenv("TU_TREE_BALANCE") && getenv("TU_TREE_BALANCE")[0] >= '1' && getenv("TU_TREE_BALANCE")[0] <= '3') ? (uint32_t)(getenv("TU_TREE_BALANCE")[0] - '0') : 0u) << 10) |
      (((getenv("TU_NIR_SINK") && getenv("TU_NIR_SINK")[0] >= '1' && getenv("TU_NIR_SINK")[0] <= '4') ? (uint32_t)(getenv("TU_NIR_SINK")[0] - '0') : 0u) << 12) |
      (((getenv("TU_UNIFORM_LDS") && getenv("TU_UNIFORM_LDS")[0] >= '3' && getenv("TU_UNIFORM_LDS")[0] <= '4') ? (uint32_t)(getenv("TU_UNIFORM_LDS")[0] - '0') : 0u) << 16) |
      (((getenv("TU_ONEHOT_SEL") && getenv("TU_ONEHOT_SEL")[0] >= '1' && getenv("TU_ONEHOT_SEL")[0] <= '2') ? (uint32_t)(getenv("TU_ONEHOT_SEL")[0] - '0') : 0u) << 20) |
      (((getenv("TU_FP16_TXL") && getenv("TU_FP16_TXL")[0] == '1') ? 1u : 0u) << 22) |
      (((getenv("TU_FP16_SFU_SAFE") && getenv("TU_FP16_SFU_SAFE")[0] >= '1' && getenv("TU_FP16_SFU_SAFE")[0] <= '3') ? (uint32_t)(getenv("TU_FP16_SFU_SAFE")[0] - '0') : 0u) << 24) |
      (((getenv("TU_SSBO_ONEHOT") && getenv("TU_SSBO_ONEHOT")[0] == '1') ? 1u : 0u) << 26) |
      (((getenv("TU_REMAT_SSBO") && getenv("TU_REMAT_SSBO")[0] >= '1' && getenv("TU_REMAT_SSBO")[0] <= '3') ? (uint32_t)(getenv("TU_REMAT_SSBO")[0] - '0') : 0u) << 28);
   if (pons_flags5)
      _mesa_blake3_update(&ctx, &pons_flags5, sizeof(pons_flags5));
   {
      static const char *const extra_envs[] = {
         "TU_CLIFF_SCHED", "TU_REMAT_SSBO", "TU_FP16_UNIT_PACK",
         "TU_EXP2_INT", "TU_EARLY_PRE_SAFE", "TU_FP16_NORM",
         "TU_REMAT_ALU", "TU_FS_WAVE_TARGET", "TU_SAM_FP16", "TU_FS_SAM_HOIST",
         "TU_POSTSCHED_OPT", "TU_PREAMBLE_REASSOC", "TU_VEC_HOLE4", "TU_A1_CSE", "TU_A1_DRAIN", "TU_SSBO_ONEHOT", "TU_REMAT_TXL", "TU_PRED_MODE", "TU_A1_NOSAMP", "TU_SFU_FOLD", "TU_FRAGCOORD_HOIST", "TU_CS_OPT", "TU_FS_SFU_OPT", "TU_FS_LIVEIN_OPT", "TU_POSTSCHED_XBLK", "TU_TREE_BALANCE", "TU_BARY_SCHED", "TU_NIR_SINK", "TU_FS_GVN_CAP", "TU_RPT_OPT", "TU_POSTVEC_SINK", "TU_OCC_RESCUE", "TU_TERRAIN_OPT", "TU_UI_ALPHA_DISCARD", "TU_CLOTH_LDS10K", "TU_V116_OPT", "TU_V134_TILE", "TU_V134_LIGHT",
      };
      uint64_t pons_flags6 = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(extra_envs); i++) {
         const char *ev = getenv(extra_envs[i]);
         if (ev && ev[0]) {
            _mesa_blake3_update(&ctx, extra_envs[i], strlen(extra_envs[i]));
            _mesa_blake3_update(&ctx, ev, strlen(ev));
            pons_flags6 |= (1ull << i);
         }
      }
      if (pons_flags6)
         _mesa_blake3_update(&ctx, &pons_flags6, sizeof(pons_flags6));
   }
   _mesa_blake3_final(&ctx, blake3);

   char timestamp[BLAKE3_HEX_LEN];
   _mesa_blake3_format(timestamp, blake3);

   uint64_t driver_flags = ir3_shader_debug_hash_key();
   compiler->disk_cache = disk_cache_create(renderer, timestamp, driver_flags);
}

void
ir3_disk_cache_init_shader_key(struct ir3_compiler *compiler,
                               struct ir3_shader *shader)
{
   if (!compiler->disk_cache && !ir3_shader_bisect_need_shader_key())
      return;

   blake3_hasher ctx;

   _mesa_blake3_init(&ctx);

   /* Serialize the NIR to a binary blob that we can hash for the disk
    * cache.  Drop unnecessary information (like variable names)
    * so the serialized NIR is smaller, and also to let us detect more
    * isomorphic shaders when hashing, increasing cache hits.
    */
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, shader->nir, true);
   _mesa_blake3_update(&ctx, blob.data, blob.size);
   blob_finish(&blob);

   _mesa_blake3_update(&ctx, &shader->options.api_wavesize,
                     sizeof(shader->options.api_wavesize));
   _mesa_blake3_update(&ctx, &shader->options.real_wavesize,
                     sizeof(shader->options.real_wavesize));
   _mesa_blake3_update(&ctx, &shader->options.nir_options,
                     sizeof(shader->options.nir_options));

   /* Note that on some gens stream-out is lowered in ir3 to stg.  For later
    * gens we maybe don't need to include stream-out in the cache key.
    */
   _mesa_blake3_update(&ctx, &shader->stream_output,
                     sizeof(shader->stream_output));

   _mesa_blake3_final(&ctx, shader->cache_key);
}

static void
compute_variant_key(struct ir3_shader *shader, struct ir3_shader_variant *v,
                    cache_key cache_key)
{
   struct blob blob;
   blob_init(&blob);

   blob_write_bytes(&blob, &shader->cache_key, sizeof(shader->cache_key));
   blob_write_bytes(&blob, &v->key, sizeof(v->key));
   blob_write_uint8(&blob, v->binning_pass);

   disk_cache_compute_key(shader->compiler->disk_cache, blob.data, blob.size,
                          cache_key);

   blob_finish(&blob);
}

template <typename IO>
static void
process_variant(IO &io, struct ir3_shader_variant *v)
{
   io.bytes(VARIANT_CACHE_PTR(v), VARIANT_CACHE_SIZE);

   /*
    * pointers need special handling:
    */

   if constexpr (IO::is_read())
      v->bin = (uint32_t *)rzalloc_size(v, v->info.size);
   io.bytes(v->bin, v->info.size);

   /* No handling of constant_data, it's already baked into bin at this point. */

   if (!v->binning_pass)
      io.bytes(v->const_state, sizeof(*v->const_state));

   if (!v->compiler->info->props.load_shader_consts_via_preamble) {
      io.u32(v->imm_state.size);
      uint32_t immeds_sz = v->imm_state.size * sizeof(v->imm_state.values[0]);

      if constexpr (IO::is_read()) {
         v->imm_state.count = v->imm_state.size;
         v->imm_state.values = (uint32_t *)ralloc_size(v, immeds_sz);
      }

      io.bytes(v->imm_state.values, immeds_sz);
   }
}

static void
ir3_shader_variant_init(struct ir3_shader_variant *v,
                        struct ir3_compiler *compiler)
{
   v->id = 0;
   v->compiler = compiler;
   v->binning_pass = false;
   v->nonbinning = NULL;
   v->binning = NULL;
   v->const_state =
      (struct ir3_const_state *)rzalloc_size(v, sizeof(*v->const_state));
}

static void
ir3_shader_variant_binning_alloc(struct ir3_shader_variant *v)
{
   v->binning =
      (struct ir3_shader_variant *)rzalloc_size(v, sizeof(*v->binning));
   v->binning->id = 0;
   v->binning->compiler = v->compiler;
   v->binning->binning_pass = true;
   v->binning->nonbinning = v;
   v->binning->key = v->key;
   v->binning->type = MESA_SHADER_VERTEX;
   v->binning->mergedregs = v->mergedregs;
   v->binning->const_state = v->const_state;
}

template <typename IO>
void
ir3_process_variant(IO &io, struct ir3_shader_variant *v)
{
   if constexpr (IO::is_read())
      ir3_shader_variant_init(v, io.compiler);

   io.bytes(&v->key, sizeof(v->key));
   io.enum_t(v->type);
   io.boolean(v->mergedregs);
   process_variant(io, v);

   if (v->type == MESA_SHADER_VERTEX && ir3_has_binning_vs(&v->key)) {
      if constexpr (IO::is_read())
         ir3_shader_variant_binning_alloc(v);

      process_variant(io, v->binning);
   }
}

void
ir3_blob_write::variant(const struct ir3_shader_variant *&v)
{
   ir3_process_variant(*this, (struct ir3_shader_variant *)v);
}

void
ir3_blob_read::variant(const struct ir3_shader_variant *&v_out)
{
   struct ir3_shader_variant *v =
      (struct ir3_shader_variant *)rzalloc_size(NULL, sizeof(*v));

   ir3_process_variant(*this, v);
   v_out = v;
}

bool
ir3_disk_cache_retrieve(struct ir3_shader *shader,
                        struct ir3_shader_variant *v)
{
   if ((v->type == MESA_SHADER_COMPUTE && getenv("TU_DUMP_CS_SHA1")) || getenv("TU_DUMP_ANY_SHA1"))
      return false;
   if (!shader->compiler->disk_cache)
      return false;

   cache_key cache_key;

   compute_variant_key(shader, v, cache_key);

   if (debug) {
      char blake3[BLAKE3_HEX_LEN];
      _mesa_blake3_format(blake3, cache_key);
      fprintf(stderr, "[mesa disk cache] retrieving variant %s: ", blake3);
   }

   size_t size;
   void *buffer = disk_cache_get(shader->compiler->disk_cache, cache_key, &size);

   if (debug)
      fprintf(stderr, "%s\n", buffer ? "found" : "missing");

   if (!buffer)
      return false;

   struct blob_reader blob;
   blob_reader_init(&blob, buffer, size);
   ir3_blob_read reader{&blob, shader->compiler};

   process_variant(reader, v);

   if (v->binning)
      process_variant(reader, v->binning);

   free(buffer);

   return true;
}

void
ir3_disk_cache_store(struct ir3_shader *shader,
                     struct ir3_shader_variant *v)
{
   if (!shader->compiler->disk_cache)
      return;

   cache_key cache_key;

   compute_variant_key(shader, v, cache_key);

   if (debug) {
      char blake3[BLAKE3_HEX_LEN];
      _mesa_blake3_format(blake3, cache_key);
      fprintf(stderr, "[mesa disk cache] storing variant %s\n", blake3);
   }

   struct blob blob;
   blob_init(&blob);
   ir3_blob_write writer{&blob};

   process_variant(writer, v);

   if (v->binning)
      process_variant(writer, v->binning);

   disk_cache_put(shader->compiler->disk_cache, cache_key, blob.data, blob.size, NULL);
   blob_finish(&blob);
}
