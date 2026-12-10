/*
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * SPDX-License-Identifier: MIT
 *
 * based in part on anv driver which is:
 * Copyright © 2015 Intel Corporation
 */

#ifndef TU_SHADER_H
#define TU_SHADER_H

#include "tu_common.h"

#include "tu_cs.h"
#include "tu_descriptor_set.h"
#include "tu_suballoc.h"

struct tu_inline_ubo
{
   /* Push the data at BINDLESS_BASE[base] + offset */
   unsigned base;
   unsigned offset;

   /* If true, push the base address instead */
   bool push_address;

   /* Push it to this location in the const file, in vec4s */
   unsigned const_offset_vec4;

   /* How much to push */
   unsigned size_vec4;
};

/* The meaning of the range depends on "type". If it's
 * IR3_PUSH_CONSTS_PER_STAGE, then it's the range used by this shader. If
 * it's IR3_PUSH_CONSTS_SHARED then it's the overall range as provided by
 * the pipeline layout and must match between shaders where it's non-zero.
 */
struct tu_push_constant_range
{
   uint32_t lo_dwords;
   uint32_t dwords;
   enum ir3_push_consts_type type;
};

struct tu_const_state
{
   struct tu_push_constant_range push_consts;
   uint32_t dynamic_offset_loc;
   unsigned num_inline_ubos;
   struct tu_inline_ubo ubos[MAX_INLINE_UBOS];
   uint32_t num_bindless_base_addresses;
   uint32_t bindless_base_const_offset_vec4;

   struct ir3_driver_ubo fdm_ubo;
   struct ir3_driver_ubo dynamic_offsets_ubo;
   struct ir3_driver_ubo inline_uniforms_ubo;
   struct ir3_driver_ubo bindless_base_addrs_ubo;
};

struct tu_shader
{
   struct vk_pipeline_cache_object base;

   const struct ir3_shader_variant *variant;
   const struct ir3_shader_variant *safe_const_variant;

   struct tu_suballoc_bo bo;
   struct tu_cs cs;
   struct tu_bo *pvtmem_bo;

   struct tu_draw_state state;
   struct tu_draw_state safe_const_state;
   struct tu_draw_state binning_state;
   struct tu_draw_state safe_const_binning_state;

   struct tu_const_state const_state;
   uint32_t view_mask;
   uint8_t active_desc_sets;

   /* The dynamic buffer descriptor size for descriptor sets that we know
    * about. This is used when linking to piece together the sizes and from
    * there calculate the offsets. It's -1 if we don't know because the
    * descriptor set layout is NULL.
    */
   int dynamic_descriptor_sizes[MAX_SETS];

   /* For all shader types other than FS, store whether the viewport was
    * rewritten to equal the layer.
    */
   bool per_layer_viewport;

   union {
      struct {
         unsigned patch_type;
         enum a6xx_tess_output tess_output_upper_left, tess_output_lower_left;
         enum a6xx_tess_spacing tess_spacing;
      } tes;

      struct {
         /* Set if the FS should be run at sample rate instead of pixel rate (by
          * sample-rate variable usage, or
          * VkPipelineMultisampleStateCreateInfo->sampleShadingEnable.
          */
         bool sample_shading;
         bool has_fdm;

         uint16_t dynamic_input_attachments_used;

         struct {
            uint32_t status;
            bool force_late_z;
         } lrz;

         /* If per_layer_viewport is true, the maximum number of layers written to.
          */
         uint8_t max_fdm_layers;

         /* Whether there are read-only input attachments, i.e. input
          * attachments that are not patched to read from GMEM. Only used for
          * dynamic rendering.
          */
         bool read_only_input_attachments;
      } fs;
   };

   /* PONS v122 C1 (TU_FUSE_CAS, default off): fusion bookkeeping.
    * pons_c1      = struct pons_c1_fs_ext * on the tonemap FS (0548),
    * pons_c1_kind = 1 on the CAS compute shader (0547). */
   void *pons_c1;
   uint8_t pons_c1_kind;
   /* PONS v127 C2 (TU_FUSE_BLOOM, default off): struct pons_c2_fs_ext * on the
    * bloom upsample (6b5fcec3, producer) and bloom composite (fadeed33,
    * consumer) FS. */
   void *pons_c2;
   /* PONS v128 C4 (TU_FUSE_COPY, default off): 1 on the 1:1 copy FS
    * (fs.7757ee30), tagged at pipeline creation; nothing else changes. */
   uint8_t pons_c4_kind;
   /* PONS v131 CS (TU_FUSE_SSR / TU_FUSE_SSAO, default off):
    * struct pons_csf_ext * on producer/consumer CS; role = (pair<<2)|kind
    * where kind 1 = producer, 2 = consumer. */
   void *pons_csf;
   uint8_t pons_csf_role;
   /* PONS v131 C5 (TU_FUSE_SSR_COPY, default off): 1 on fs.035d5a95cdab,
    * 2 on cs.0cdb6e2cb6ec; tagged at pipeline creation, zero shader edits. */
   uint8_t pons_c5_kind;
   /* PONS v133 SSR-Blur (TU_FUSE_SSR_BLUR, default off):
    * pons_sb = struct pons_sb_ext * on 0675_cs (role=1) and 0676_cs (role=2). */
   void *pons_sb;
   uint8_t pons_sb_role;
};

struct tu_shader_key {
   unsigned multiview_mask;
   uint16_t read_only_input_attachments;
   uint8_t max_fdm_layers;
   uint8_t unscaled_input_fragcoord;

   bool force_sample_interp : 1; /* Set when VkPipelineMultisampleStateCreateInfo->sampleShadingEnable */
   bool fragment_density_map : 1;
   bool fdm_per_layer : 1;
   bool dynamic_renderpass : 1;
   bool robust_storage_access2 : 1;
   bool robust_uniform_access2 : 1;
   bool lower_view_index_to_device_index : 1;
   bool custom_resolve : 1;
   bool emulate_alpha_to_coverage : 1;
   uint32_t padding : 23;

   enum ir3_wavesize_option api_wavesize, real_wavesize;

   /* Shader version to force recompilation when TU_BUILD_ID_OVERRIDE is used. */
   uint8_t version;
};

/* Information needed for tu_shader creation that is gathered during NIR
 * lowering.
 */
struct tu_shader_info {
   bool per_layer_viewport;
};

extern const struct vk_pipeline_cache_object_ops tu_shader_ops;

void
tu_destroy_softfloat(struct tu_device *device);

bool
tu_nir_lower_multiview(nir_shader *nir, uint32_t mask, struct tu_device *dev,
                       bool last_stage);

bool
tu_nir_lower_multiview_sw_vs(nir_shader *nir);

bool
tu_nir_lower_multiview_sw_fs(nir_shader *nir);

bool
tu_nir_lower_ray_queries(nir_shader *nir);

bool
tu_nir_lower_demote_samples(nir_shader *nir);

nir_shader *
tu_spirv_to_nir(struct tu_device *dev,
                void *mem_ctx,
                VkPipelineCreateFlags2KHR pipeline_flags,
                const VkPipelineShaderStageCreateInfo *stage_info,
                const struct tu_shader_key *key,
                mesa_shader_stage stage);

template <chip CHIP>
void
tu6_emit_xs(struct tu_crb &crb,
            struct tu_device *device,
            mesa_shader_stage stage,
            const struct ir3_shader_variant *xs,
            const struct tu_pvtmem_config *pvtmem,
            uint64_t binary_iova);

void
tu6_emit_xs_constants(struct tu_cs *cs,
                      mesa_shader_stage stage,
                      const struct ir3_shader_variant *xs,
                      uint64_t binary_iova);

template <chip CHIP>
void
tu6_emit_vs(struct tu_cs *cs, const struct ir3_shader_variant *vs,
            uint32_t view_mask);

template <chip CHIP>
void
tu6_emit_hs(struct tu_cs *cs, const struct ir3_shader_variant *hs);

template <chip CHIP>
void
tu6_emit_ds(struct tu_cs *cs, const struct ir3_shader_variant *hs);

template <chip CHIP>
void
tu6_emit_gs(struct tu_cs *cs, const struct ir3_shader_variant *hs);

template <chip CHIP>
void
tu6_emit_fs(struct tu_cs *cs, const struct ir3_shader_variant *fs);

template <chip CHIP>
void
tu_emit_global_cs_config(struct tu_cs *cs,
                         const struct ir3_shader_variant *v,
                         uint64_t binary_iova);

void
tu_lower_nir(struct tu_device *dev,
             nir_shader *nir,
             const struct tu_shader_key *key,
             const struct ir3_shader_key *ir3_key,
             struct tu_shader_info *info);

VkResult
tu_shader_create(struct tu_device *dev,
                 struct tu_shader **shader_out,
                 nir_shader *nir,
                 const struct tu_shader_key *key,
                 const struct tu_shader_info *shader_info,
                 const struct ir3_shader_key *ir3_key,
                 const void *key_data,
                 size_t key_size,
                 struct tu_pipeline_layout *layout,
                 bool executable_info);

void
tu_shader_key_subgroup_size(struct tu_shader_key *key,
                            bool allow_varying_subgroup_size,
                            bool require_full_subgroups,
                            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup_info,
                            struct tu_device *dev);

void
tu_shader_key_robustness(struct tu_shader_key *key,
                         const struct vk_pipeline_robustness_state *rs);

VkResult
tu_compile_shaders(struct tu_device *device,
                   VkPipelineCreateFlags2KHR pipeline_flags,
                   const VkPipelineShaderStageCreateInfo **stage_infos,
                   nir_shader **nir,
                   const struct tu_shader_key *keys,
                   struct tu_pipeline_layout *layout,
                   const unsigned char *pipeline_blake3,
                   struct tu_shader **shaders,
                   char **nir_initial_disasm,
                   void *nir_initial_disasm_mem_ctx,
                   nir_shader **nir_out,
                   VkPipelineCreationFeedback *stage_feedbacks);

VkResult
tu_init_empty_shaders(struct tu_device *device);

void
tu_destroy_empty_shaders(struct tu_device *device);

void
tu_shader_destroy(struct tu_device *dev,
                  struct tu_shader *shader);

/* PONS v122 C1: CAS (0547_cs) -> tonemap (0548_fs) fusion, see c1_howto.md */
struct tu_program_state;
int pons_c1_mode(void);
int pons_c1_variant_wanted(void);
bool pons_c1_log_on(void);
unsigned pons_c1_set_idx(struct tu_device *dev);
bool pons_c1_spirv_has(const VkPipelineShaderStageCreateInfo *si, bool cs);
bool pons_c1_nir_is_tonemap(const nir_shader *nir);
bool pons_c1_need_compile_fs(const struct tu_shader *fs);
bool pons_c1_need_compile_cs(void);
void *pons_c1_detach(struct tu_shader *s);
void pons_c1_attach(struct tu_device *dev, struct tu_shader *s, void *ext);
void pons_c1_ext_free(struct tu_device *dev, void *ext);
/* PONS v126: the fused variant is per (set, bindless descriptor index) of the
 * CAS output in the tonemap FS (DXVK's merged and GPL independent-sets
 * layouts put it in different places; found at draw time) and per variant. */
const struct tu_program_state *
pons_c1_fused_program(struct tu_device *dev, struct tu_shader *fs, int variant,
                      unsigned tex_set, unsigned tex_desc,
                      struct tu_shader *const *bound, struct tu_shader **fused_out,
                      const char **why);
/* layout the tonemap FS was compiled with: "independent" (a NULL set layout,
 * i.e. GPL independent sets) or "merged"; *nsets = its set count */
const char *pons_c1_fs_layout(const struct tu_shader *fs, unsigned *nsets);

/* PONS v127: the DXVK shader name ("fs.<32 hex>") is in the SPIR-V */
bool pons_fuse_spirv_has(const VkPipelineShaderStageCreateInfo *si, const char *name);

/* PONS v127 C2: bloom upsample (6b5fcec3 @ full res) -> bloom composite
 * (fadeed33, 0546) fusion, see c2_howto.md */
int pons_c2_mode(void);
unsigned pons_c2_rb(void);
bool pons_c2_log_on(void);
bool pons_c2_probe_on(void);
unsigned pons_c2_set_idx(struct tu_device *dev);
int pons_c2_spirv_kind(const VkPipelineShaderStageCreateInfo *si);
int pons_c2_nir_kind(const nir_shader *nir);
bool pons_c2_need_compile(const struct tu_shader *fs);
void *pons_c2_detach(struct tu_shader *s);
void pons_c2_attach(struct tu_device *dev, struct tu_shader *s, void *ext);
void pons_c2_ext_free(struct tu_device *dev, void *ext);
/* kind (0 none, 1 producer, 2 consumer), capture id, mask of the descriptor
 * sets its NIR reads (PONS v127c; bit 31: a set index >= 31), layout */
int pons_c2_fs_info(const struct tu_shader *fs, uint64_t *id, uint32_t *set_mask,
                    bool *indep);
/* PONS v127c: where the fused consumer reads each descriptor set of the
 * producer: one bindless slot per producer set, packed 4 bits per set
 * (sets 0..7); PONS_C2_NO_SLOT: no slot (the producer must not read it). */
#define PONS_C2_NO_SLOT 0xfu
static inline unsigned
pons_c2_slot(uint32_t slots, unsigned set)
{
   return set < 8 ? (slots >> (4 * set)) & 0xfu : PONS_C2_NO_SLOT;
}
/* the bindless slots of a slot map, as a mask */
static inline uint32_t
pons_c2_slot_mask(uint32_t slots)
{
   uint32_t m = 0;
   for (unsigned s = 0; s < 8; s++) {
      if (pons_c2_slot(slots, s) != PONS_C2_NO_SLOT)
         m |= 1u << pons_c2_slot(slots, s);
   }
   return m;
}
/* "0->5,1->6": producer set -> bindless slot */
static inline const char *
pons_c2_slots_str(uint32_t slots, char *buf, size_t n)
{
   size_t l = 0;
   buf[0] = 0;
   for (unsigned s = 0; s < 8 && l + 8 < n; s++) {
      if (pons_c2_slot(slots, s) != PONS_C2_NO_SLOT)
         l += (size_t) snprintf(buf + l, n - l, "%s%u->%u", l ? "," : "", s,
                                pons_c2_slot(slots, s));
   }
   return buf;
}
/* fused (probe == false) or G2 probe consumer for the producer capture
 * prod_id, with the producer RT read at (tex_set, tex_desc) and producer set
 * s read through bindless slot pons_c2_slot(slots, s) (PONS v127c) */
const struct tu_program_state *
pons_c2_fused_program(struct tu_device *dev, struct tu_shader *fs, uint64_t prod_id,
                      unsigned tex_set, unsigned tex_desc, uint32_t slots, bool probe,
                      struct tu_shader *const *bound, struct tu_shader **fused_out,
                      const char **why);

/* PONS v130 C2b: MB#2 (fs.98748a8e, capture kind 3) spliced into the C2-fused
 * bloom composite as well, see c2b.md.  TU_FUSE_MB=1 safe, 2 aggressive (MB
 * draw skipped, needs TU_FUSE_BLOOM=2), 9 G2; 0 (default) or C2 off: off. */
int pons_c2b_mode(void);
bool pons_c2b_log_on(void);
bool pons_c2b_probe_on(void);
/* C2's fused consumer (bloom producer prod_id, RT at (tex_set, tex_desc),
 * slots) + the MB producer mb_id, its RT read at (mb_set, mb_desc), its sets
 * at mb_slots; mb_probe: the MB read is kept, colour = enc(Q - T) (G2) */
const struct tu_program_state *
pons_c2b_fused_program(struct tu_device *dev, struct tu_shader *fs, uint64_t prod_id,
                       unsigned tex_set, unsigned tex_desc, uint32_t slots,
                       uint64_t mb_id, unsigned mb_set, unsigned mb_desc, uint32_t mb_slots,
                       bool mb_probe, struct tu_shader *const *bound,
                       struct tu_shader **fused_out, const char **why);

/* PONS v128 C4: 1:1 copy (fs.7757ee30) elision, see c4_howto.md */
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
bool pons_csf_consumer_sampler(const struct tu_shader *cons, unsigned tex_set, unsigned tex_desc,
                               bool *has_samp, unsigned *samp_set, unsigned *samp_desc);
struct tu_shader *
pons_csf_fused_shader(struct tu_device *dev, struct tu_shader *cons,
                      uint64_t prod_id, unsigned prod_uav_set, unsigned prod_uav_desc,
                      unsigned tex_set, unsigned tex_desc, uint32_t slots,
                      const char **why);

/* PONS v131 C5: SSR copy redirect (fs.035d5a95 -> cs.0cdb6e2c) */
int pons_c5_mode(void);
bool pons_c5_log_on(void);
bool pons_c5_is_ssr_fs(const VkPipelineShaderStageCreateInfo *si, const nir_shader *nir);
bool pons_c5_is_ssr_cs(const VkPipelineShaderStageCreateInfo *si);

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

#endif /* TU_SHADER_H */
