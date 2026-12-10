#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
/*
 * Copyright © 2019 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "tu_shader.h"

#include <initializer_list>

#include "nir/nir_xfb_info.h"
#include "spirv/nir_spirv.h"
#include "util/blob.h"
#include "util/macros.h"
#include "util/mesa-blake3.h"
#include "vk_nir.h"
#include "vk_nir_convert_ycbcr.h"
#include "vk_pipeline.h"
#include "vk_util.h"
#include "vk_shader_module.h"   /* PONS v122 C1 */

#include "ir3/ir3_compiler.h"
#include "ir3/ir3_nir.h"
#include "tu_descriptor_set.h"
#include "tu_device.h"
#include "tu_lrz.h"
#include "tu_pipeline.h"
#include "tu_rmv.h"
#include "tu_sampler.h"
#include "tu_subsampled_image.h"

static void
init_ir3_nir_options(struct ir3_shader_nir_options *options,
                     const struct tu_shader_key *key)
{
   *options = {
      .robust_modes = static_cast<nir_variable_mode>(
         (key->robust_storage_access2 ? nir_var_mem_ssbo : 0) |
         (key->robust_uniform_access2 ? nir_var_mem_ubo : 0)),
   };
}

static const struct spirv_to_nir_options tu_spirv_options = {
   /* Use 16-bit math for RelaxedPrecision ALU ops */
   .mediump_16bit_alu = true,

   .ubo_addr_format = nir_address_format_vec2_index_32bit_offset,
   .ssbo_addr_format = nir_address_format_vec2_index_32bit_offset,

   /* Accessed via stg/ldg */
   .phys_ssbo_addr_format = nir_address_format_64bit_global,

   /* Accessed via the const register file */
   .push_const_addr_format = nir_address_format_logical,

   /* Accessed via ldl/stl */
   .shared_addr_format = nir_address_format_32bit_offset,

   /* Accessed via stg/ldg (not used with Vulkan?) */
   .global_addr_format = nir_address_format_64bit_global,

   .min_ubo_alignment = 64,
   .min_ssbo_alignment = 4,
};

static nir_shader *
tu_spirv_to_nir_library(struct tu_device *dev,
                        const uint32_t *words,
                        size_t word_count)
{
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);
   spirv_to_nir_options spirv_options = tu_spirv_options;
   spirv_options.create_library = true;

   nir_shader *nir = spirv_to_nir(words, word_count, NULL, MESA_SHADER_COMPUTE, "main", &spirv_options, nir_options);

   NIR_PASS(_, nir, nir_lower_system_values);

   /* We have to lower away local constant initializers right before we
    * inline functions.  That way they get properly initialized at the top
    * of the function and not at the top of its caller.
    */
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   nir_remove_non_exported(nir);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_deref);

   /* We can't deal with constant data, get rid of it */
   nir_lower_constant_to_temp(nir);

   /* We can go ahead and lower the rest of the constant initializers.  We do
    * this here so that nir_remove_dead_variables and split_per_member_structs
    * below see the corresponding stores.
    */
   NIR_PASS(_, nir, nir_lower_variable_initializers, static_cast<nir_variable_mode>(~0));

   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   NIR_PASS(_, nir, nir_lower_var_copies);

   NIR_PASS(_, nir, nir_lower_mediump_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   /* Do some optimizations to clean up the shader now.  By optimizing the
    * functions in the library, we avoid having to re-do that work every
    * time we inline a copy of a function.  Reducing basic blocks also helps
    * with compile times.
    */
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_function_temp, NULL);
   NIR_PASS(_, nir, nir_opt_copy_prop);
   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_opt_cse);
   NIR_PASS(_, nir, nir_opt_gcm, true);

   nir_opt_peephole_select_options peephole_select_options = {};
   peephole_select_options.limit = 1;
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);
   NIR_PASS(_, nir, nir_opt_dce);

   return nir;
}

static const uint32_t float32_spv[] = {
#include "float32_spv.h"
};

#include "float64_spv.h"

static void
tu_init_softfloat32(struct tu_device *dev)
{
   if (dev->float32_shader)
      return;

   mtx_lock(&dev->softfloat_mutex);
   if (!dev->float32_shader) {
      dev->float32_shader = tu_spirv_to_nir_library(dev, float32_spv,
                                                    ARRAY_SIZE(float32_spv));
   }
   mtx_unlock(&dev->softfloat_mutex);
}

static void
tu_init_softfloat64(struct tu_device *dev)
{
   if (dev->float64_shader)
      return;

   mtx_lock(&dev->softfloat_mutex);
   if (!dev->float64_shader) {
      dev->float64_shader = tu_spirv_to_nir_library(dev, float64_spv_source,
                                                    ARRAY_SIZE(float64_spv_source));
   }
   mtx_unlock(&dev->softfloat_mutex);
}

void
tu_destroy_softfloat(struct tu_device *dev)
{
   if (dev->float32_shader)
      ralloc_free(dev->float32_shader);
   if (dev->float64_shader)
      ralloc_free(dev->float64_shader);
}

static void
tu_nir_lower_softfloat32(struct tu_device *dev, nir_shader *nir)
{
   tu_init_softfloat32(dev);

   NIR_PASS(_, nir, nir_lower_floats, dev->float32_shader);

   /* Cleanup the result before linking to minimize shader size. */
   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);
}

static void
tu_nir_lower_softfloat64(struct tu_device *dev, nir_shader *nir)
{
   tu_init_softfloat64(dev);

   NIR_PASS(_, nir, nir_lower_doubles, dev->float64_shader,
            nir_lower_fp64_full_software);

   /* Cleanup the result before linking to minimize shader size. */
   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);
}

nir_shader *
tu_spirv_to_nir(struct tu_device *dev,
                void *mem_ctx,
                VkPipelineCreateFlags2KHR pipeline_flags,
                const VkPipelineShaderStageCreateInfo *stage_info,
                const struct tu_shader_key *key,
                mesa_shader_stage stage)
{
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);

   nir_shader *nir;
   VkResult result =
      vk_pipeline_shader_stage_to_nir(&dev->vk, pipeline_flags, stage_info,
                                      &tu_spirv_options, nir_options,
                                      mem_ctx, &nir);
   if (result != VK_SUCCESS)
      return NULL;

   {
      static int fast_mad = -1;
      if (fast_mad < 0) {
         const char *fm = getenv("TU_FAST_MAD");
         fast_mad = (fm && fm[0] >= '1' && fm[0] <= '3') ? (fm[0] - '0') : 0;
      }
      bool apply_fm = (stage == MESA_SHADER_FRAGMENT && fast_mad >= 1) ||
                      (stage == MESA_SHADER_COMPUTE && fast_mad >= 3);
      if (apply_fm) {
         nir_foreach_function_impl(impl, nir) {
            nir_foreach_block(block, impl) {
               nir_foreach_instr(instr, block) {
                  if (instr->type == nir_instr_type_alu) {
                     if (fast_mad >= 2)
                        nir_instr_as_alu(instr)->fp_math_ctrl = nir_fp_fast_math;
                     else
                        nir_instr_as_alu(instr)->fp_math_ctrl &= ~nir_fp_exact;
                  }
               }
            }
         }
      }
   }
   if (stage == MESA_SHADER_FRAGMENT) {
      bool progress = false;
      NIR_PASS(progress, nir, nir_lower_terminate_to_demote);
      if (progress) {
         NIR_PASS(_, nir, nir_lower_halt_to_return);
         NIR_PASS(_, nir, nir_lower_returns);
      }
   }

   /* ir3 uses num_ubos and num_ssbos to track the number of *bindful*
    * UBOs/SSBOs, but spirv_to_nir sets them to the total number of objects
    * which is useless for us, so reset them here.
    */
   nir->info.num_ubos = 0;
   nir->info.num_ssbos = 0;

   if (dev->physical_device->compiler_options.compute_round_robin) {
      nir->info.occupancy_bounded_workgroup_fairness = true;
   }

   if (TU_DEBUG(NIR)) {
      fprintf(stderr, "translated nir:\n");
      nir_print_shader(nir, stderr);
   }

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);

   /* Older glslang missing bf6efd0316d8 ("SPV: Fix #2293: keep relaxed
    * precision on arg passed to relaxed param") will pass function args through
    * a highp temporary, so we need the nir_opt_find_array_copies() and a copy
    * prop before we lower mediump vars, or you'll be unable to optimize out
    * array copies after lowering.  We do this before splitting copies, since
    * that works against nir_opt_find_array_copies().
    * */
   NIR_PASS(_, nir, nir_opt_find_array_copies);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_dce);

   if (stage == MESA_SHADER_FRAGMENT) {
      /* We currently assume gl_PrimitiveID lives in a varying in fragment
       * shaders but spirv_to_nir gives us a sysval.
       */
      const nir_lower_sysvals_to_varyings_options sysval_options = {
         .primitive_id = true,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysval_options);
   }

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   if (nir->info.ray_queries > 0) {
      NIR_PASS(_, nir, nir_opt_ray_queries);
      NIR_PASS(_, nir, nir_opt_ray_query_ranges);
      NIR_PASS(_, nir, tu_nir_lower_ray_queries);
   }

   NIR_PASS(_, nir, nir_lower_var_copies);

   NIR_PASS(_, nir, nir_lower_mediump_vars,
            nir_var_function_temp | nir_var_shader_temp | nir_var_mem_shared);
   NIR_PASS(_, nir, nir_opt_copy_prop_vars);
   NIR_PASS(_, nir, nir_opt_combine_stores, nir_var_all);

   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_is_helper_invocation);

   if (key->lower_view_index_to_device_index)
      NIR_PASS(_, nir, nir_lower_view_index_to_device_index);

   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(dev->compiler, &optimize_options, nir);

   nir_opt_peephole_select_options peephole_select_options = {
      .limit = 0,
      .discard_ok = true,
   };
   NIR_PASS(_, nir, nir_opt_peephole_select, &peephole_select_options);

   if (nir_is_denorm_preserve(nir->info.float_controls_execution_mode, 32)) {
      tu_nir_lower_softfloat32(dev, nir);
   }

   if (nir->info.bit_sizes_float & 64) {
      tu_nir_lower_softfloat64(dev, nir);
   }

   return nir;
}

static void
lower_load_push_constant(struct tu_device *dev,
                         nir_builder *b,
                         nir_intrinsic_instr *instr,
                         struct tu_shader *shader,
                         const struct tu_pipeline_layout *layout,
                         uint32_t push_consts_offset_vec4)
{
   uint32_t base = nir_intrinsic_base(instr);
   assert(base % 4 == 0);

   if (tu6_shared_constants_enable(layout, dev->compiler)) {
      /* All stages share the same range.  We could potentially add
       * push_constant_offset to layout and apply it, but this is good for
       * now.
       */
      base += dev->compiler->shared_consts_base_offset * 4;
   } else {
      assert(base >= shader->const_state.push_consts.lo_dwords);
      base -= shader->const_state.push_consts.lo_dwords;
      base += push_consts_offset_vec4 * 4;
   }

   nir_def *load =
      nir_load_const_ir3(b, instr->num_components, instr->def.bit_size,
                         nir_ushr_imm(b, instr->src[0].ssa, 2), .base = base);

   nir_def_replace(&instr->def, load);
}

static void
lower_vulkan_resource_index(struct tu_device *dev, nir_builder *b,
                            nir_intrinsic_instr *instr,
                            struct tu_shader *shader,
                            const struct tu_pipeline_layout *layout)
{
   struct ir3_compiler *compiler = dev->compiler;
   nir_def *vulkan_idx = instr->src[0].ssa;

   unsigned set = nir_intrinsic_desc_set(instr);
   unsigned binding = nir_intrinsic_binding(instr);
   struct tu_descriptor_set_layout *set_layout = layout->set[set].layout;
   struct tu_descriptor_set_binding_layout *binding_layout =
      &set_layout->binding[binding];
   nir_def *base;

   if (binding_layout->type == VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return;

   shader->active_desc_sets |= 1u << set;

   if (vk_descriptor_type_is_dynamic(binding_layout->type)) {
      int offset = 0;
      for (unsigned i = 0; i < set; i++) {
         if (shader->dynamic_descriptor_sizes[i] >= 0) {
            offset += shader->dynamic_descriptor_sizes[i];
         } else {
            offset = -1;
            break;
         }
      }

      if (offset < 0) {
         /* With independent sets, we don't know
          * layout->set[set].dynamic_offset_start until after link time which
          * with fast linking means after the shader is compiled. We have to
          * get it from the const file instead.
          */
         base = nir_imm_int(b, binding_layout->dynamic_offset_offset / (4 * FDL6_TEX_CONST_DWORDS));
         nir_def *dynamic_offset_start;
         if (compiler->info->props.load_shader_consts_via_preamble) {
            dynamic_offset_start =
               ir3_load_driver_ubo(b, 1, &shader->const_state.dynamic_offsets_ubo, set);
         } else {
            dynamic_offset_start = nir_load_const_ir3(
               b, 1, 32, nir_imm_int(b, 0),
               .base = shader->const_state.dynamic_offset_loc + set);
         }
         base = nir_iadd(b, base, dynamic_offset_start);
      } else {
         base = nir_imm_int(b, (offset +
            binding_layout->dynamic_offset_offset) / (4 * FDL6_TEX_CONST_DWORDS));
      }
      assert(dev->physical_device->reserved_set_idx >= 0);
      set = dev->physical_device->reserved_set_idx;
   } else
      base = nir_imm_int(b, binding_layout->offset / (4 * FDL6_TEX_CONST_DWORDS));

   unsigned stride = binding_layout->size / (4 * FDL6_TEX_CONST_DWORDS);
   assert(util_is_power_of_two_nonzero(stride));
   nir_def *shift = nir_imm_int(b, util_logbase2(stride));

   nir_def *def = nir_vec3(b, nir_imm_int(b, set),
                               nir_iadd(b, base,
                                        nir_ishl(b, vulkan_idx, shift)),
                               shift);

   nir_def_replace(&instr->def, def);
}

static void
lower_vulkan_resource_reindex(nir_builder *b, nir_intrinsic_instr *instr)
{
   nir_def *old_index = instr->src[0].ssa;
   nir_def *delta = instr->src[1].ssa;
   nir_def *shift = nir_channel(b, old_index, 2);

   nir_def *new_index =
      nir_vec3(b, nir_channel(b, old_index, 0),
               nir_iadd(b, nir_channel(b, old_index, 1),
                        nir_ishl(b, delta, shift)),
               shift);

   nir_def_replace(&instr->def, new_index);
}

static void
lower_load_vulkan_descriptor(nir_builder *b, nir_intrinsic_instr *intrin)
{
   nir_def *old_index = intrin->src[0].ssa;
   /* Loading the descriptor happens as part of the load/store instruction so
    * this is a no-op. We just need to turn the shift into an offset of 0.
    */
   nir_def *new_index =
      nir_vec3(b, nir_channel(b, old_index, 0),
               nir_channel(b, old_index, 1),
               nir_imm_int(b, 0));
   nir_def_replace(&intrin->def, new_index);
}

static nir_def *
bindless_resource_ir3(nir_builder *b, unsigned base, nir_def *desc_offset,
                      bool can_speculate_descriptor)
{
   return nir_bindless_resource_ir3(b, 32, desc_offset,
                                    .desc_set = base,
                                    .access = can_speculate_descriptor ?
                                    ACCESS_CAN_SPECULATE :
                                    static_cast<gl_access_qualifier>(0));
}

static bool
lower_ssbo_ubo_intrinsic(struct tu_device *dev,
                         nir_builder *b, nir_intrinsic_instr *intrin)
{
   const nir_intrinsic_info *info = &nir_intrinsic_infos[intrin->intrinsic];

   /* The bindless base is part of the instruction, which means that part of
    * the "pointer" has to be constant. We solve this in the same way the blob
    * does, by generating a bunch of if-statements. In the usual case where
    * the descriptor set is constant we can skip that, though).
    */

   unsigned buffer_src;
   if (intrin->intrinsic == nir_intrinsic_store_ssbo) {
      /* This has the value first */
      buffer_src = 1;
   } else {
      buffer_src = 0;
   }

   /* Don't lower non-bindless UBO loads of driver params */
   if (intrin->src[buffer_src].ssa->num_components == 1)
      return false;

   nir_scalar scalar_idx = nir_scalar_resolved(intrin->src[buffer_src].ssa, 0);
   nir_def *descriptor_idx = nir_channel(b, intrin->src[buffer_src].ssa, 1);

   if (intrin->intrinsic == nir_intrinsic_load_ubo &&
       dev->physical_device->compiler_options.allow_oob_indirect_ubo_loads) {
      nir_scalar offset = nir_scalar_resolved(intrin->src[1].ssa, 0);
      if (!nir_scalar_is_const(offset)) {
         nir_intrinsic_set_range(intrin, ~0);
      }
   }

   nir_def *results[MAX_SETS] = { NULL };

   if (nir_scalar_is_const(scalar_idx)) {
      bool can_speculate_descriptor = intrin->instr.pass_flags;
      nir_def *bindless =
         bindless_resource_ir3(b, nir_scalar_as_uint(scalar_idx),
                               descriptor_idx, can_speculate_descriptor);
      nir_src_rewrite(&intrin->src[buffer_src], bindless);
      return true;
   }

   nir_def *base_idx = nir_mov_scalar(b, scalar_idx);
   for (unsigned i = 0; i < dev->physical_device->info->props.max_sets; i++) {
      /* if (base_idx == i) { ... */
      nir_if *nif = nir_push_if(b, nir_ieq_imm(b, base_idx, i));

      nir_def *bindless = bindless_resource_ir3(b, i, descriptor_idx, false);

      nir_intrinsic_instr *copy =
         nir_intrinsic_instr_create(b->shader, intrin->intrinsic);

      copy->num_components = intrin->num_components;

      for (unsigned src = 0; src < info->num_srcs; src++) {
         if (src == buffer_src)
            copy->src[src] = nir_src_for_ssa(bindless);
         else
            copy->src[src] = nir_src_for_ssa(intrin->src[src].ssa);
      }

      for (unsigned idx = 0; idx < info->num_indices; idx++) {
         copy->const_index[idx] = intrin->const_index[idx];
      }

      if (info->has_dest) {
         nir_def_init(&copy->instr, &copy->def,
                      intrin->def.num_components,
                      intrin->def.bit_size);
         results[i] = &copy->def;
      }

      nir_builder_instr_insert(b, &copy->instr);

      /* } else { ... */
      nir_push_else(b, nif);
   }

   nir_def *result =
      nir_undef(b, intrin->def.num_components, intrin->def.bit_size);
   for (int i = dev->physical_device->info->props.max_sets - 1; i >= 0; i--) {
      nir_pop_if(b, NULL);
      if (info->has_dest)
         result = nir_if_phi(b, results[i], result);
   }

   if (info->has_dest)
      nir_def_rewrite_uses(&intrin->def, result);
   nir_instr_remove(&intrin->instr);
   return true;
}

/* Returns whether the descriptor contents can be speculatively prefetched.
 *
 * This is true whenever the access is definitely within bounds of the
 * descriptor array, because the descriptor array must be backed by valid
 * memory. If it wasn't definitely in bounds, then speculating that load
 * outside of a potential bounds check conditional or executing it when the
 * shader has 0 invocations could cause a fault from accessing outside of the
 * descriptor set.
 *
 * This is necessary but not sufficient for the loaded descriptor to be used
 * speculatively, see can_speculate_resource() for that.
 */
static bool
can_speculate_descriptor_load(nir_src array_index,
                              const struct tu_descriptor_set_layout *set_layout,
                              unsigned binding)
{
   return nir_src_is_const(array_index) &&
       (!set_layout->has_variable_descriptors ||
        binding != set_layout->binding_count - 1) &&
       nir_src_as_uint(array_index) < set_layout->binding[binding].array_size;
}

static nir_def *
build_bindless(struct tu_device *dev, nir_builder *b,
               nir_deref_instr *deref, unsigned combined_descriptor_offset,
               struct tu_shader *shader,
               const struct tu_pipeline_layout *layout,
               uint32_t read_only_input_attachments,
               bool dynamic_renderpass,
               bool *descriptor_valid)
{
   nir_variable *var = nir_deref_instr_get_variable(deref);

   unsigned set = var->data.descriptor_set;
   unsigned binding = var->data.binding;
   const struct tu_descriptor_set_layout *set_layout =
      layout->set[set].layout;
   const struct tu_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   shader->active_desc_sets |= 1u << set;

   nir_def *desc_offset;
   unsigned descriptor_stride;
   unsigned offset = 0;
   /* Samplers come second in combined image/sampler descriptors, see
      * write_combined_image_sampler_descriptor().
      */
   if (bind_layout->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) {
      offset = combined_descriptor_offset;
   }
   desc_offset =
      nir_imm_int(b, (bind_layout->offset / (4 * FDL6_TEX_CONST_DWORDS)) +
                  offset);
   descriptor_stride = bind_layout->size / (4 * FDL6_TEX_CONST_DWORDS);

   bool can_speculate_descriptor = true;

   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);

      nir_def *arr_index = deref->arr.index.ssa;
      desc_offset = nir_iadd(b, desc_offset,
                             nir_imul_imm(b, arr_index, descriptor_stride));
      can_speculate_descriptor =
         can_speculate_descriptor_load(deref->arr.index, set_layout, binding);
   }

   *descriptor_valid = !bind_layout->partially_bound &&
      can_speculate_descriptor;

   return bindless_resource_ir3(b, set, desc_offset, can_speculate_descriptor);
}

/* Loads num_dwords dwords of a bindless descriptor, starting at first_dword,
 * from the descriptor set memory, using the descriptor set base addresses
 * provided in shader consts.
 */
static nir_def *
load_descriptor_dwords(nir_builder *b,
                       nir_def *desc,
                       struct tu_device *dev,
                       struct tu_shader *shader,
                       unsigned first_dword,
                       unsigned num_dwords)
{
   assert(nir_def_is_intrinsic(desc));
   nir_intrinsic_instr *bindless = nir_def_as_intrinsic(desc);
   assert(bindless->intrinsic == nir_intrinsic_bindless_resource_ir3);

   nir_def *set_base;

   if (dev->compiler->info->props.load_shader_consts_via_preamble) {
      set_base =
         ir3_load_driver_ubo(b, 2, &shader->const_state.bindless_base_addrs_ubo, nir_intrinsic_desc_set(bindless) * 2);
   } else {
      const unsigned dword_base =
         shader->const_state.bindless_base_const_offset_vec4 * 4 + nir_intrinsic_desc_set(bindless) * 2;

      set_base = nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0), .base = dword_base);
   }

   nir_def *descriptor_offset =
      nir_iadd_imm(b, nir_imul_imm(b, bindless->src[0].ssa, FDL6_TEX_CONST_DWORDS * 4), first_dword * 4);
   return nir_load_global_offset(
      b, num_dwords, 32, nir_pack_64_2x32(b, set_base), descriptor_offset,
      .access = static_cast<enum gl_access_qualifier>(ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
      .align_mul = 4, .align_offset = 0);
}

static nir_def *
build_encoded_buffer_size(nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   if (dev->compiler->info->props.has_resbase)
      return nir_resbase_ir3(b, 32, desc);

   return load_descriptor_dwords(b, desc, dev, shader, FDL6_EMULATED_BUFFER_SIZE_DWORD, 2);
}

static nir_def *
build_texel_buffer_size(
   nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader, nir_def **offset_out)
{
   nir_def *encoded_data = build_encoded_buffer_size(b, desc, dev, shader);
   nir_def *encoded_data_lo = nir_channel(b, encoded_data, 0);
   nir_def *encoded_data_hi = nir_channel(b, encoded_data, 1);

   nir_def *size_lo = nir_ishr_imm(b, encoded_data_lo, 6);
   nir_def *size_hi = nir_ishl_imm(b, encoded_data_hi, 20);
   nir_def *size = nir_iand_imm(b, nir_ior(b, size_lo, size_hi),
                                TU_D3D12_MAX_TEXEL_BUFFER_ELEMENTS);

   if (offset_out)
      *offset_out = nir_ishr_imm(b, encoded_data_hi, 10);

   return size;
}

static nir_def *
build_texel_buffer_as_image_coords(
   nir_builder *b, nir_def *offset, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   nir_def *base_offset = nullptr;
   nir_def *real_size = build_texel_buffer_size(b, desc, dev, shader, &base_offset);
   nir_def *oob = nir_uge(b, offset, real_size);

   offset = nir_iadd(b, offset, base_offset);

   nir_def *x = nir_umod_imm(b, offset, TU_TEXEL_BUFFER_MAX_WIDTH);
   nir_def *tmp = nir_udiv_imm(b, offset, TU_TEXEL_BUFFER_MAX_WIDTH);
   nir_def *y = nir_umod_imm(b, tmp, TU_TEXEL_BUFFER_MAX_HEIGHT);
   nir_def *z = nir_udiv_imm(b, tmp, TU_TEXEL_BUFFER_MAX_HEIGHT);

   /* If the read is out of bounds of the actual texel buffer's size, set Z to
    * a larger depth than the emulated descriptor could have, so that we get
    * normal out-of-bounds access behavior.
    */
   z = nir_bcsel(b, oob, nir_imm_int(b, 0xff), z);

   nir_def *coord3d = nir_vec3(b, x, y, z);
   return coord3d;
}

static void
lower_texel_buffers_to_image(
   nir_builder *b, nir_intrinsic_instr *instr, nir_def *bindless, struct tu_device *dev, struct tu_shader *shader)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_bindless_image_load:
   case nir_intrinsic_bindless_image_store:
   case nir_intrinsic_bindless_image_atomic:
   case nir_intrinsic_bindless_image_atomic_swap: {
      b->cursor = nir_before_instr(&instr->instr);

      nir_def *coord = nir_channel(b, instr->src[1].ssa, 0);
      nir_def *coord3d = build_texel_buffer_as_image_coords(b, coord, bindless, dev, shader);
      nir_src_rewrite(&instr->src[1], nir_pad_vector(b, coord3d, 4));
      nir_intrinsic_set_image_dim(instr, GLSL_SAMPLER_DIM_3D);
      break;
   }
   case nir_intrinsic_bindless_image_size: {
      nir_def_replace(&instr->def, build_texel_buffer_size(b, bindless, dev, shader, nullptr));
      break;
   }
   default:
      break;
   }
}

static void
lower_image_deref(struct tu_device *dev, nir_builder *b,
                  nir_intrinsic_instr *instr, struct tu_shader *shader,
                  const struct tu_pipeline_layout *layout)
{
   bool descriptor_valid = true;
   nir_deref_instr *deref = nir_src_as_deref(instr->src[0]);
   nir_def *bindless = build_bindless(dev, b, deref, 0, shader, layout, 0, false,
                                      &descriptor_valid);
   if ((instr->intrinsic == nir_intrinsic_image_deref_load ||
        instr->intrinsic == nir_intrinsic_image_deref_sparse_load ||
        instr->intrinsic == nir_intrinsic_image_deref_size ||
        instr->intrinsic == nir_intrinsic_image_deref_samples) &&
       descriptor_valid) {
      nir_intrinsic_set_access(instr,
                               static_cast<gl_access_qualifier>(nir_intrinsic_access(instr) |
                                                                ACCESS_CAN_SPECULATE));
   }

   nir_rewrite_image_intrinsic(instr, bindless,
                               nir_image_intrinsic_type_bindless);

   if (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
       nir_intrinsic_image_dim(instr) == GLSL_SAMPLER_DIM_BUF) {
      lower_texel_buffers_to_image(b, instr, bindless, dev, shader);
   }
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *instr,
                struct tu_device *dev,
                struct tu_shader *shader,
                const struct tu_pipeline_layout *layout,
                struct ir3_const_allocations *const_allocs)
{
   switch (instr->intrinsic) {
   case nir_intrinsic_load_push_constant:
      lower_load_push_constant(
         dev, b, instr, shader, layout,
         const_allocs->consts[IR3_CONST_ALLOC_PUSH_CONSTS].offset_vec4);
      return true;

   case nir_intrinsic_load_vulkan_descriptor:
      lower_load_vulkan_descriptor(b, instr);
      return true;

   case nir_intrinsic_vulkan_resource_index:
      lower_vulkan_resource_index(dev, b, instr, shader, layout);
      return true;
   case nir_intrinsic_vulkan_resource_reindex:
      lower_vulkan_resource_reindex(b, instr);
      return true;

   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_uav_ir3:
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      return lower_ssbo_ubo_intrinsic(dev, b, instr);

   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_sparse_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
      lower_image_deref(dev, b, instr, shader, layout);
      return true;

   case nir_intrinsic_load_frag_size_ir3:
   case nir_intrinsic_load_frag_offset_ir3:
   case nir_intrinsic_load_gmem_frag_scale_ir3:
   case nir_intrinsic_load_gmem_frag_offset_ir3: {
      if (!dev->compiler->info->props.load_shader_consts_via_preamble)
         return false;

      unsigned param;
      switch (instr->intrinsic) {
      case nir_intrinsic_load_frag_size_ir3:
         param = IR3_DP_FS(frag_size);
         break;
      case nir_intrinsic_load_frag_offset_ir3:
         param = IR3_DP_FS(frag_offset);
         break;
      case nir_intrinsic_load_gmem_frag_scale_ir3:
         param = IR3_DP_FS(gmem_frag_scale);
         break;
      case nir_intrinsic_load_gmem_frag_offset_ir3:
         param = IR3_DP_FS(gmem_frag_offset);
         break;
      default:
         UNREACHABLE("bad intrinsic");
      }

      unsigned base = param - IR3_DP_FS_DYNAMIC;

      nir_def *view = instr->src[0].ssa;
      nir_def *offset = nir_imul_imm(b, view, 2);
      nir_def *result =
         ir3_load_driver_ubo_indirect(b, 2, &shader->const_state.fdm_ubo,
                                      base, offset, nir_intrinsic_range(instr) * 2);

      nir_def_replace(&instr->def, result);
      return true;
   }
   case nir_intrinsic_load_frag_invocation_count:
   case nir_intrinsic_load_alpha_to_coverage_enable_ir3: {
      if (!dev->compiler->info->props.load_shader_consts_via_preamble)
         return false;

      unsigned offset =
         instr->intrinsic == nir_intrinsic_load_frag_invocation_count ?
         IR3_DP_FS(frag_invocation_count) :
         IR3_DP_FS(alpha_to_coverage_enable);
      nir_def *result =
         ir3_load_driver_ubo(b, 1, &shader->const_state.fdm_ubo,
                             offset - IR3_DP_FS_DYNAMIC);

      nir_def_replace(&instr->def, result);
      return true;
   }

   default:
      return false;
   }
}

static void
lower_tex_subsampled(const struct tu_sampler *sampler,
                     struct tu_device *dev,
                     struct tu_shader *shader,
                     const struct tu_pipeline_layout *layout,
                     nir_builder *b,
                     nir_tex_instr *tex)
{
   /* Only these ops are allowed with subsampled images */
   if (tex->op != nir_texop_tex &&
       tex->op != nir_texop_txl)
      return;

   b->cursor = nir_before_instr(&tex->instr);

   bool descriptor_valid = true;

   int tex_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   assert(tex_src_idx >= 0);
   nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
   nir_def *bindless = build_bindless(dev, b, deref, 2, shader, layout,
                                      0, /* read_only_input_attachments (not used) */
                                      false, /* dynamic_renderpass (not used)*/
                                      &descriptor_valid);

   nir_def *coord = nir_steal_tex_src(tex, nir_tex_src_coord);
   nir_def *coord_xy = nir_channels(b, coord, 0x3);
   nir_def *layer = NULL;
   if (coord->num_components > 2)
      layer = nir_channel(b, coord, 2);

   /* In order to avoid problems in the math for finding the bin with
    * an x or y coordinate of exactly 1.0, where we would overflow into the
    * next bin, we have to clamp to some 1.0 - epsilon. The largest possible
    * framebuffer is 2^14 pixels currently, and we cannot shift the coordinate
    * to before the pixel center, so we use 2^-15.
    */
   const float epsilon = 0x1p-15f;
   nir_def *clamped_coord_xy =
      nir_fmax(b, nir_fmin(b, coord_xy, nir_imm_float(b, 1.0f - epsilon)),
               nir_imm_float(b, 0.0));

   nir_def *clamped_coord = clamped_coord_xy;
   if (layer) {
      clamped_coord = nir_vec3(b, nir_channel(b, clamped_coord_xy, 0),
                               nir_channel(b, clamped_coord_xy, 1),
                               layer);
   }

   nir_def *transformed_coord_xy =
      tu_get_subsampled_coordinates(b, clamped_coord, bindless,
                                    descriptor_valid);

   /* Due to VUID-VkSamplerCreateInfo-flags-02577 we only have to handle
    * CLAMP_TO_EDGE and CLAMP_TO_BORDER. We implicitly do CLAMP_TO_EDGE to
    * prevent OOB accesses to the metadata anyway, so we just fixup the
    * coordinates to pass the original coordinates if OOB.
    */
   if (sampler->vk.address_mode_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
      nir_def *x = nir_channel(b, coord, 0);
      nir_def *oob = nir_fneu(b, nir_fsat(b, x), x);
      transformed_coord_xy =
         nir_vec2(b, nir_bcsel(b, oob, x,
                               nir_channel(b, transformed_coord_xy, 0)),
                  nir_channel(b, transformed_coord_xy, 1));
   }

   if (sampler->vk.address_mode_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER) {
      nir_def *y = nir_channel(b, coord, 1);
      nir_def *oob = nir_fneu(b, nir_fsat(b, y), y);
      transformed_coord_xy =
         nir_vec2(b, nir_channel(b, transformed_coord_xy, 0),
                  nir_bcsel(b, oob, y,
                               nir_channel(b, transformed_coord_xy, 1)));
   }

   nir_def *transformed_coord = transformed_coord_xy;
   if (layer) {
      transformed_coord = nir_vec3(b, nir_channel(b, transformed_coord_xy, 0),
                                   nir_channel(b, transformed_coord_xy, 1),
                                   layer);
   }

   nir_tex_instr_add_src(tex, nir_tex_src_coord, transformed_coord);
}

static void
lower_tex_ycbcr(const struct vk_ycbcr_conversion_state *ycbcr_sampler,
                nir_builder *builder,
                nir_tex_instr *tex)
{
   if (ycbcr_sampler->ycbcr_model == VK_SAMPLER_YCBCR_MODEL_CONVERSION_RGB_IDENTITY)
      return;

   /* Skip if not actually a YCbCr format.  CtsGraphics, for example, tries to create
    * YcbcrConversions for RGB formats.
    */
   if (!vk_format_get_ycbcr_info(ycbcr_sampler->format))
      return;

   builder->cursor = nir_after_instr(&tex->instr);

   uint8_t bits = vk_format_get_bpc(ycbcr_sampler->format);
   uint32_t bpcs[3] = {bits, bits, bits}; /* We only support uniform formats */
   nir_def *result = nir_convert_ycbcr_to_rgb(builder,
                                              ycbcr_sampler->ycbcr_model,
                                              ycbcr_sampler->ycbcr_range,
                                              &tex->def,
                                              bpcs);
   nir_def_rewrite_uses_after(&tex->def, result);

   builder->cursor = nir_before_instr(&tex->instr);
}

static void
lower_tex_immutable(struct tu_device *dev,
                    struct tu_shader *shader,
                    const struct tu_pipeline_layout *layout,
                    nir_builder *builder,
                    nir_tex_instr *tex)
{
   int deref_src_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   assert(deref_src_idx >= 0);
   nir_deref_instr *deref = nir_src_as_deref(tex->src[deref_src_idx].src);

   nir_variable *var = nir_deref_instr_get_variable(deref);
   const struct tu_descriptor_set_layout *set_layout =
      layout->set[var->data.descriptor_set].layout;
   const struct tu_descriptor_set_binding_layout *binding =
      &set_layout->binding[var->data.binding];

   /* For the following instructions, we don't apply any change */
   if (tex->op == nir_texop_txs ||
       tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_lod)
      return;

   unsigned array_index = 0;
   if (deref->deref_type != nir_deref_type_var) {
      assert(deref->deref_type == nir_deref_type_array);
      if (!nir_src_is_const(deref->arr.index))
         return;
      array_index = nir_src_as_uint(deref->arr.index);
      array_index = MIN2(array_index, binding->array_size - 1);
   }

   const struct vk_ycbcr_conversion_state *ycbcr_samplers =
      tu_immutable_ycbcr_samplers(set_layout, binding);
   if (ycbcr_samplers) {
      const struct vk_ycbcr_conversion_state *ycbcr_sampler = ycbcr_samplers + array_index;
      lower_tex_ycbcr(ycbcr_sampler, builder, tex);
   }

   const struct tu_sampler *samplers =
      tu_immutable_samplers(set_layout, binding);
   if (samplers) {
      const struct tu_sampler *sampler = samplers + array_index;
      if (sampler->vk.flags & VK_SAMPLER_CREATE_SUBSAMPLED_BIT_EXT)
         lower_tex_subsampled(sampler, dev, shader, layout, builder, tex);
   }
}

static void
lower_tex_texel_buffer_to_image(
   nir_builder *b, nir_tex_instr *tex, uint32_t tex_bindless_idx, struct tu_device *dev, struct tu_shader *shader)
{
   if (tex->op == nir_texop_txf) {
      int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
      if (coord_idx >= 0) {
         nir_def *coord = tex->src[coord_idx].src.ssa;
         if (coord->num_components > 1)
            coord = nir_channel(b, coord, 0);
         nir_def *coord3d =
            build_texel_buffer_as_image_coords(b, coord, tex->src[tex_bindless_idx].src.ssa, dev, shader);
         nir_src_rewrite(&tex->src[coord_idx].src, coord3d);

         tex->sampler_dim = GLSL_SAMPLER_DIM_3D;
         tex->coord_components = 3;
      }
   } else if (tex->op == nir_texop_txs) {
      nir_def_replace(&tex->def, build_texel_buffer_size(b, tex->src[tex_bindless_idx].src.ssa, dev, shader, nullptr));
   }
}

static bool
lower_tex_impl(nir_builder *b, nir_tex_instr *tex, struct tu_device *dev,
          struct tu_shader *shader, const struct tu_pipeline_layout *layout,
          uint32_t read_only_input_attachments, bool dynamic_renderpass,
          bool ref)
{
   bool descriptor_valid = true;
   int sampler_src_idx = nir_tex_instr_src_index(tex, ref ? nir_tex_src_sampler_2_deref : nir_tex_src_sampler_deref);
   if (sampler_src_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[sampler_src_idx].src);
      nir_def *bindless = build_bindless(dev, b, deref, 1, shader, layout,
                                         read_only_input_attachments,
                                         dynamic_renderpass,
                                         &descriptor_valid);
      nir_src_rewrite(&tex->src[sampler_src_idx].src, bindless);
      tex->src[sampler_src_idx].src_type = ref ? nir_tex_src_sampler_2_handle : nir_tex_src_sampler_handle;
   }

   int tex_src_idx = nir_tex_instr_src_index(tex, ref ? nir_tex_src_texture_2_deref : nir_tex_src_texture_deref);
   if (tex_src_idx >= 0) {
      nir_deref_instr *deref = nir_src_as_deref(tex->src[tex_src_idx].src);
      nir_def *bindless = build_bindless(dev, b, deref, 0, shader, layout,
                                         read_only_input_attachments,
                                         dynamic_renderpass,
                                         &descriptor_valid);
      nir_src_rewrite(&tex->src[tex_src_idx].src, bindless);
      tex->src[tex_src_idx].src_type = ref ? nir_tex_src_texture_2_handle : nir_tex_src_texture_handle;

      /* for the input attachment case: */
      if (!nir_def_is_intrinsic(bindless))
         tex->src[tex_src_idx].src_type = nir_tex_src_texture_offset;
   }

   if (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
       tex->sampler_dim == GLSL_SAMPLER_DIM_BUF) {
      lower_tex_texel_buffer_to_image(b, tex, tex_src_idx, dev, shader);
   }

   if (!descriptor_valid)
      tex->can_speculate = false;

   return true;
}

static bool
lower_input_attachment(nir_builder *b, nir_tex_instr *tex,
                       struct tu_shader *shader,
                       const struct tu_pipeline_layout *layout,
                       uint32_t read_only_input_attachments,
                       bool dynamic_renderpass)
{
   if (dynamic_renderpass &&
       ((tex->input_attachment_depth || tex->input_attachment_stencil)
           ? (read_only_input_attachments & 0x1)
           : (read_only_input_attachments & (1u << (tex->texture_index + TU_DYN_INPUT_ATT_OFFSET)))))
      return false;

   if (TU_DEBUG(DYNAMIC))
      return false;

   uint32_t idx;
   /* With dynamic renderpasses, we reserve the first two attachments for
    * input attachments without an InputAttachmentIndex, which must be for
    * depth/stencil if they are not read-only, and shift over the rest of
    * the indices.
    */
   if (tex->input_attachment_depth) {
      assert(dynamic_renderpass);
      idx = 0;
   } else if (tex->input_attachment_stencil) {
      assert(dynamic_renderpass);
      idx = 1;
   } else if (dynamic_renderpass) {
      idx = (tex->texture_index + TU_DYN_INPUT_ATT_OFFSET) * 2;
      /* D24S8 workaround: stencil of D24S8 will be sampled as uint */
      if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
         idx += 1;
   } else {
      idx = tex->texture_index * 2;
      if (nir_alu_type_get_base_type(tex->dest_type) != nir_type_float)
         idx += 1;
   }

   unsigned offset_range = 1;
   int offset_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_offset);
   int handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   nir_def *offset = NULL;
   if (offset_idx >= 0) {
      offset = tex->src[offset_idx].src.ssa;
      offset_range = tex->texture_array_size;
      if (offset_range == 0) {
         /* If the array size is unspecified, it comes from the pipeline
          * layout.
          */
         nir_deref_instr *deref =
            nir_src_as_deref(tex->src[handle_idx].src);
         nir_variable *var = nir_deref_instr_get_variable(deref);

         unsigned set = var->data.descriptor_set;
         unsigned binding = var->data.binding;
         const struct tu_descriptor_set_layout *set_layout =
            layout->set[set].layout;
         const struct tu_descriptor_set_binding_layout *bind_layout =
            &set_layout->binding[binding];
         offset_range = bind_layout->array_size;
      }
   }

   /* Record which input attachments are used for tracking feedback loops */
   if (dynamic_renderpass)
      shader->fs.dynamic_input_attachments_used |= (1u << (idx / 2));

   BITSET_SET_RANGE_INSIDE_WORD(b->shader->info.textures_used, idx, (idx + offset_range * 2) - 2);

   nir_def *handle = offset ?
      nir_iadd_imm(b, nir_imul_imm(b, offset, 2), idx) : nir_imm_int(b, idx);

   if (offset_idx >= 0)
      nir_src_rewrite(&tex->src[offset_idx].src, handle);
   else
      nir_tex_instr_add_src(tex, nir_tex_src_texture_offset, handle);

   nir_tex_instr_remove_src(tex, handle_idx);
   tex->texture_index = 0;

   return true;
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, struct tu_device *dev,
          struct tu_shader *shader, const struct tu_pipeline_layout *layout,
          uint32_t read_only_input_attachments, bool dynamic_renderpass)
{
   tex->can_speculate = true;

   if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
       tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS) {
      if (lower_input_attachment(b, tex, shader, layout,
                                 read_only_input_attachments,
                                 dynamic_renderpass))
         return true;
   }

   if (tex->op == nir_texop_block_match_sad_qcom ||
       tex->op == nir_texop_block_match_ssd_qcom ||
       tex->op == nir_texop_sample_weighted_qcom) {
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, false);
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, true);
   } else {
      lower_tex_immutable(dev, shader, layout, b, tex);
      lower_tex_impl(b, tex, dev, shader, layout, read_only_input_attachments, dynamic_renderpass, false);
   }

   return true;
}

struct lower_instr_params {
   struct tu_device *dev;
   struct tu_shader *shader;
   const struct tu_pipeline_layout *layout;
   uint32_t read_only_input_attachments;
   bool dynamic_renderpass;
   struct ir3_const_allocations *const_allocs;
};

static bool
lower_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   b->cursor = nir_before_instr(instr);
   switch (instr->type) {
   case nir_instr_type_tex:
      return lower_tex(b, nir_instr_as_tex(instr), params->dev, params->shader, params->layout,
                       params->read_only_input_attachments,
                       params->dynamic_renderpass);
   case nir_instr_type_intrinsic:
      return lower_intrinsic(b, nir_instr_as_intrinsic(instr), params->dev,
                             params->shader, params->layout,
                             params->const_allocs);
   default:
      return false;
   }
}

/* Since we always push inline uniforms into constant memory, lower loads of
 * them to load_uniform which turns into constant memory loads.
 */
static bool
lower_inline_ubo(nir_builder *b, nir_intrinsic_instr *intrin, void *cb_data)
{
   if (intrin->intrinsic != nir_intrinsic_load_ubo)
      return false;

   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   struct tu_shader *shader = params->shader;
   const struct tu_pipeline_layout *layout = params->layout;

   nir_binding binding = nir_chase_binding(intrin->src[0]);

   if (!binding.success)
      return false;

   struct tu_descriptor_set_layout *set_layout = layout->set[binding.desc_set].layout;
   struct tu_descriptor_set_binding_layout *binding_layout =
      &set_layout->binding[binding.binding];

   if (binding_layout->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
      return false;

   /* lookup the const offset of the inline UBO */
   struct tu_const_state *const_state = &shader->const_state;

   unsigned base = UINT_MAX;
   unsigned range;
   bool use_load = false;
   bool use_ldg_k =
      params->dev->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk;

   for (unsigned i = 0; i < const_state->num_inline_ubos; i++) {
      if (const_state->ubos[i].base == binding.desc_set &&
          const_state->ubos[i].offset == binding_layout->offset) {
         range = const_state->ubos[i].size_vec4 * 16;
         if (use_ldg_k) {
            base = i * 2;
         } else {
            use_load = const_state->ubos[i].push_address;
            base = const_state->ubos[i].const_offset_vec4 * 4;
         }
         break;
      }
   }

   if (base == UINT_MAX) {
      /* Assume we're loading out-of-bounds from a 0-sized inline uniform
       * filtered out below.
       */
      nir_def_rewrite_uses(&intrin->def,
                               nir_undef(b, intrin->num_components,
                                             intrin->def.bit_size));
      return true;
   }

   nir_def *offset = intrin->src[1].ssa;

   b->cursor = nir_before_instr(&intrin->instr);
   nir_def *val;

   if (use_load || use_ldg_k) {
      nir_def *base_addr;
      if (use_ldg_k) {
         base_addr = ir3_load_driver_ubo(b, 2,
                                         &params->shader->const_state.inline_uniforms_ubo,
                                         base);
      } else {
         base_addr =
            nir_load_const_ir3(b, 2, 32, nir_imm_int(b, 0), .base = base);
      }
      val = nir_load_global_offset(
         b, intrin->num_components, intrin->def.bit_size,
         nir_pack_64_2x32(b, base_addr), offset,
         .access = static_cast<enum gl_access_qualifier>(
            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER | ACCESS_CAN_SPECULATE),
         .align_mul = 16, .align_offset = 0, .range = range);
   } else {
      val =
         nir_load_const_ir3(b, intrin->num_components, intrin->def.bit_size,
                            nir_ishr_imm(b, offset, 2), .base = base);
   }

   nir_def_replace(&intrin->def, val);
   return true;
}

/* Returns whether we can speculatively access through a Vulkan descriptor.
 * Used for SSBO/UBO accesses, where vtn produces
 * vulkan_resource_index/load_vulkan_descriptor. See build_bindless() for the
 * image case.
 *
 * Instructions using descriptors are all bounds-checked, so they are valid to
 * speculate as long as the descriptor is valid. There are two cases:
 *
 * 1. If the descriptor set is fully bound (i.e. no PARTIALLY_BOUND_BIT), then
 *    all descriptors statically used must be valid. That means the descriptor
 *    and load using the descriptor is free to speculate as long as it
 *    is always in-bounds.
 * 2. If the descriptor set isn't fully bound, the descriptor contents may not
 *    be valid if no shader invocation dynamically executes the access. This
 *    is even true if the access post-dominates the exit, because early
 *    preambles can execute speculative resource access even when there would
 *    be no shader invocations dynamically executed. However it may still be
 *    valid to speculatively prefetch the descriptor, as long as the
 *    descriptor is always in-bounds, since descriptor sets must have memory
 *    backing them if they are statically used.
 */
static bool
can_speculate_resource(nir_def *def,
                       const struct tu_pipeline_layout *layout,
                       bool *can_speculate_descriptor)
{
   *can_speculate_descriptor = false;

   /* We're looking for a pattern like this:
    *
    * %desc_index = vulkan_resource_index %const (desc_set=..., binding=...)
    * %desc_with_offset = load_vulkan_descriptor %desc_index
    * %desc = vec2 %desc_with_offset.x, %desc_with_offset.y
    */
   nir_scalar comp1 = nir_scalar_resolved(def, 0);
   nir_scalar comp2 = nir_scalar_resolved(def, 1);

   if (comp1.def != comp2.def || comp1.comp != 0 || comp2.comp != 1)
      return false;

   nir_instr *instr = nir_def_instr(comp1.def);

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;

   nir_instr *resource = nir_def_instr(intr->src[0].ssa);
   if (resource->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *resource_intr = nir_instr_as_intrinsic(resource);
   if (resource_intr->intrinsic != nir_intrinsic_vulkan_resource_index)
      return false;

   unsigned set = nir_intrinsic_desc_set(resource_intr);
   unsigned binding = nir_intrinsic_binding(resource_intr);
   struct tu_descriptor_set_layout *set_layout = layout->set[set].layout;
   struct tu_descriptor_set_binding_layout *bind_layout =
      &set_layout->binding[binding];

   *can_speculate_descriptor =
      can_speculate_descriptor_load(resource_intr->src[0], set_layout,
                                    binding);

   return *can_speculate_descriptor && !bind_layout->partially_bound;
}

static bool
set_speculate_intrinsic(nir_intrinsic_instr *intrin,
                        const struct tu_pipeline_layout *layout)
{
   bool can_speculate = false, can_speculate_descriptor = false;
   switch (intrin->intrinsic) {
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_uav_ir3:
   case nir_intrinsic_ssbo_atomic:
   case nir_intrinsic_ssbo_atomic_swap:
   case nir_intrinsic_get_ssbo_size:
      can_speculate = can_speculate_resource(intrin->src[0].ssa, layout,
                                             &can_speculate_descriptor);
      break;

   case nir_intrinsic_store_ssbo:
      can_speculate = can_speculate_resource(intrin->src[1].ssa, layout,
                                             &can_speculate_descriptor);
      break;

   default:
      return false;
   }

   if ((intrin->intrinsic == nir_intrinsic_load_ubo ||
        intrin->intrinsic == nir_intrinsic_load_ssbo ||
        intrin->intrinsic == nir_intrinsic_load_uav_ir3 ||
        intrin->intrinsic == nir_intrinsic_get_ssbo_size) &&
       can_speculate) {
      nir_intrinsic_set_access(intrin,
                               static_cast<gl_access_qualifier>(nir_intrinsic_access(intrin) |
                                                                ACCESS_CAN_SPECULATE));
   }

   /* We need to communicate this to descriptor lowering, which happens in a
    * separate pass afterwards and which destroys load_vulkan_descriptor
    * intrinsics. We stuff the information in the pass_flags.
    */
   intrin->instr.pass_flags = can_speculate_descriptor;
   return true;
}

static bool
set_speculate_instr(nir_builder *b, nir_instr *instr, void *cb_data)
{
   struct lower_instr_params *params = static_cast<struct lower_instr_params *>(cb_data);
   if (instr->type == nir_instr_type_intrinsic) {
      return set_speculate_intrinsic(nir_instr_as_intrinsic(instr),
                                     params->layout);
   }

   return false;
}

/* Figure out the range of push constants that we're actually going to push to
 * the shader, and tell the backend to reserve this range when pushing UBO
 * constants.
 */

static void
gather_push_constants(nir_shader *shader, struct tu_shader *tu_shader)
{
   uint32_t min = UINT32_MAX, max = 0;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic != nir_intrinsic_load_push_constant)
               continue;

            uint32_t base = nir_intrinsic_base(intrin);
            uint32_t range = nir_intrinsic_range(intrin);
            min = MIN2(min, base);
            max = MAX2(max, base + range);
         }
      }
   }

   if (min >= max) {
      tu_shader->const_state.push_consts = (struct tu_push_constant_range) {};
      return;
   }

   /* CP_LOAD_STATE OFFSET and NUM_UNIT for SHARED_CONSTS are in units of
    * dwords while loading regular consts is in units of vec4's.
    * So we unify the unit here as dwords for tu_push_constant_range, then
    * we should consider correct unit when emitting.
    *
    * Note there's an alignment requirement of 16 dwords on OFFSET. Expand
    * the range and change units accordingly.
    */
   tu_shader->const_state.push_consts.lo_dwords += (min / 4) / 4 * 4;
   tu_shader->const_state.push_consts.dwords =
      align(max, 16) / 4 - tu_shader->const_state.push_consts.lo_dwords;
}

static bool
shader_uses_push_consts(nir_shader *shader)
{
   nir_foreach_function_impl (impl, shader) {
      nir_foreach_block (block, impl) {
         nir_foreach_instr_safe (instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;

            nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
            if (intrin->intrinsic == nir_intrinsic_load_push_constant)
               return true;
         }
      }
   }
   return false;
}

static bool
tu_lower_io(nir_shader *shader, struct tu_device *dev,
            struct tu_shader *tu_shader,
            const struct ir3_shader_key *ir3_key,
            const struct tu_pipeline_layout *layout,
            uint32_t read_only_input_attachments,
            bool dynamic_renderpass,
            struct ir3_const_allocations *const_allocs)
{
   /* Allocate driver params as early as possible as a workaround for the
    * following case:
    * - CP_DRAW_INDIRECT_MULTI_1_DST_OFF apparently tries to upload consts
    *   even when there are 0 instances.
    * - With zero instances, the draw state for VS constlen is not applied.
    * - constlen therefor uses stale value and if
    *   CP_DRAW_INDIRECT_MULTI_1_DST_OFF is higher than 0x3f - GPU hangs.
    *
    * To not rely on undefined behaviour, we will always allocate enough space
    * to upload driver params.
    */
   if (shader->info.stage == MESA_SHADER_VERTEX) {
      uint32_t num_driver_params =
         ir3_nir_scan_driver_consts(dev->compiler, shader, ir3_key);
      ir3_alloc_driver_params(const_allocs, &num_driver_params, dev->compiler,
                              shader->info.stage);
   }

   struct tu_const_state *const_state = &tu_shader->const_state;
   const_state->push_consts = (struct tu_push_constant_range) {
      .lo_dwords = 0,
      .dwords = layout->push_constant_size / 4,
      .type = tu_push_consts_type(layout, dev->compiler),
   };

   if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE) {
      gather_push_constants(shader, tu_shader);
   } else if (const_state->push_consts.type ==
            IR3_PUSH_CONSTS_SHARED_PREAMBLE) {
      /* Disable pushing constants for this stage if none were loaded in the
       * shader.  If all stages don't load their declared push constants, as
       * is often the case under zink, then we could additionally skip
       * emitting SP_SHARED_CONSTANT_GFX entirely.
       */
      if (!shader_uses_push_consts(shader))
         const_state->push_consts = (struct tu_push_constant_range) {};
   }

   if (const_state->push_consts.type != IR3_PUSH_CONSTS_SHARED) {
      uint32_t offset_align_vec4 = 1;
      if (const_state->push_consts.type == IR3_PUSH_CONSTS_PER_STAGE)
         offset_align_vec4 = dev->compiler->const_upload_unit;

      unsigned push_consts_vec4 =
         align(DIV_ROUND_UP(const_state->push_consts.dwords, 4),
               dev->compiler->const_upload_unit);

      ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_PUSH_CONSTS,
                      push_consts_vec4, offset_align_vec4);
   }

   bool unknown_dynamic_size = false;
   bool unknown_dynamic_offset = false;
   for (unsigned i = 0; i < layout->num_sets; i++) {
      if (tu_shader->dynamic_descriptor_sizes[i] == -1) {
         unknown_dynamic_size = true;
      } else if (unknown_dynamic_size &&
                 tu_shader->dynamic_descriptor_sizes[i] > 0) {
         /* If there is an unknown size followed by a known size, then we may
          * need to dynamically determine the offset when linking.
          */
         unknown_dynamic_offset = true;
      }
   }

   if (unknown_dynamic_offset) {
      const_state->dynamic_offset_loc =
         const_allocs->max_const_offset_vec4 * 4;
      assert(dev->physical_device->reserved_set_idx >= 0);
      ir3_const_alloc(
         const_allocs, IR3_CONST_ALLOC_DYN_DESCRIPTOR_OFFSET,
         DIV_ROUND_UP(dev->physical_device->reserved_set_idx, 4), 1);
   } else {
      const_state->dynamic_offset_loc = UINT32_MAX;
   }

   /* Reserve space for inline uniforms, so we can always load them from
    * constants and not setup a UBO descriptor for them.
    */
   size_t ldgk_consts = 0;
   bool use_ldg_k =
      dev->physical_device->info->props.load_inline_uniforms_via_preamble_ldgk;
   for (unsigned set = 0; set < layout->num_sets; set++) {
      const struct tu_descriptor_set_layout *desc_layout =
         layout->set[set].layout;

      if (!desc_layout || !desc_layout->has_inline_uniforms)
         continue;

      for (unsigned b = 0; b < desc_layout->binding_count; b++) {
         const struct tu_descriptor_set_binding_layout *binding =
            &desc_layout->binding[b];

         if (binding->type != VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK)
            continue;
         if (!(binding->shader_stages &
               mesa_to_vk_shader_stage(shader->info.stage)))
            continue;

         if (binding->size == 0)
            continue;

         /* If we don't know the size at compile time due to a variable
          * descriptor count, then with descriptor buffers we cannot know
          * how much space the real inline uniform has. In this case we fall
          * back to pushing the address and using ldg, which is slower than
          * setting up a descriptor but setting up our own descriptor with
          * descriptor_buffer is also painful and has to be done on the GPU
          * and doesn't avoid the UBO getting pushed anyway and faulting if a
          * out-of-bounds access is hidden behind an if and not dynamically
          * executed. Given the small max size, there shouldn't be much reason
          * to use variable size anyway.
          */
         bool push_address = !use_ldg_k && desc_layout->has_variable_descriptors &&
            b == desc_layout->binding_count - 1;

         if (push_address) {
            perf_debug(dev,
                       "falling back to ldg for variable-sized inline "
                       "uniform block");
         }

         assert(const_state->num_inline_ubos < ARRAY_SIZE(const_state->ubos));
         unsigned size_vec4 = push_address ? 1 : DIV_ROUND_UP(binding->size, 16);
         const_state->ubos[const_state->num_inline_ubos++] =
            (struct tu_inline_ubo) {
               .base = set,
               .offset = binding->offset,
               .push_address = push_address,
               .const_offset_vec4 =
                  const_allocs->max_const_offset_vec4 + ldgk_consts,
               .size_vec4 = size_vec4,
            };

         if (!use_ldg_k) {
            ldgk_consts += align(size_vec4, dev->compiler->const_upload_unit);
         }
      }
   }

   ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_INLINE_UNIFORM_ADDRS, ldgk_consts, 1);

   if (dev->physical_device->compiler_options.enable_ssbo_emulation ||
       (dev->physical_device->compiler_options.enable_texel_buffer_emulation &&
        !dev->compiler->info->props.has_resbase)) {
      const_state->num_bindless_base_addresses = layout->num_sets;

      if (dev->physical_device->reserved_set_idx >= 0) {
         const_state->num_bindless_base_addresses =
            MAX2(layout->num_sets,
                 static_cast<unsigned>(dev->physical_device->reserved_set_idx) + 1);
      }

      if (!dev->compiler->info->props.load_shader_consts_via_preamble) {
         ir3_const_alloc(const_allocs, IR3_CONST_ALLOC_BINDLESS_BASE_ADDRS,
                         DIV_ROUND_UP(const_state->num_bindless_base_addresses * 2, 4), 1);
         const_state->bindless_base_const_offset_vec4 =
            const_allocs->consts[IR3_CONST_ALLOC_BINDLESS_BASE_ADDRS].offset_vec4;
      }
   }

   struct lower_instr_params params = {
      .dev = dev,
      .shader = tu_shader,
      .layout = layout,
      .read_only_input_attachments = read_only_input_attachments,
      .dynamic_renderpass = dynamic_renderpass,
      .const_allocs = const_allocs,
   };

   bool progress = false;
   if (const_state->num_inline_ubos) {
      progress |= nir_shader_intrinsics_pass(shader, lower_inline_ubo,
                                               nir_metadata_none,
                                               &params);
   }

   progress |= nir_shader_instructions_pass(shader,
                                            set_speculate_instr,
                                            nir_metadata_none,
                                            &params);

   progress |= nir_shader_instructions_pass(shader,
                                            lower_instr,
                                            nir_metadata_none,
                                            &params);

   /* Remove now-unused variables so that when we gather the shader info later
    * they won't be counted.
    */

   if (progress)
      nir_opt_dce(shader);

   progress |=
      nir_remove_dead_variables(shader,
                                nir_var_uniform | nir_var_mem_ubo | nir_var_mem_ssbo,
                                NULL);

   return progress;
}

struct lower_fdm_options {
   unsigned num_views;
   bool adjust_fragcoord;
   bool use_layer;
   bool adjust_gmem_fragcoord;
   bool gmem_depth_stencil;
   uint32_t gmem_input_attachment;
};

static bool
lower_fdm_filter(const nir_instr *instr, const void *data)
{
   const struct lower_fdm_options *options =
      static_cast<const struct lower_fdm_options *>(data);

   if (instr->type != nir_instr_type_intrinsic)
      return false;

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   return intrin->intrinsic == nir_intrinsic_load_frag_size ||
      intrin->intrinsic == nir_intrinsic_load_input_attachment_coord ||
      intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
      intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord ||
      (intrin->intrinsic == nir_intrinsic_load_frag_coord &&
       options->adjust_fragcoord);
}

static nir_def *
lower_fdm_instr(struct nir_builder *b, nir_instr *instr, void *data)
{
   const struct lower_fdm_options *options =
      static_cast<const struct lower_fdm_options *>(data);

   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);

   gl_varying_slot slot = options->use_layer ?
      VARYING_SLOT_LAYER : VARYING_SLOT_VIEW_INDEX;
   nir_variable *layer_var =
      nir_find_variable_with_location(b->shader, nir_var_shader_in,
                                      slot);

   if (layer_var == NULL) {
      layer_var = nir_variable_create(b->shader, nir_var_shader_in,
                                      glsl_int_type(), NULL);
      layer_var->data.location = slot;
      layer_var->data.interpolation = INTERP_MODE_FLAT;
      layer_var->data.driver_location = b->shader->num_inputs++;
   }

   nir_def *layer = nir_load_var(b, layer_var);

   nir_def *view = layer;
   if (options->num_views == 1) {
      /* If FDM is not per-layer, force frag_size/frag_offset to use layer 0.
       */
      view = nir_imm_int(b, 0);
   }

   nir_def *frag_size =
      nir_load_frag_size_ir3(b, view, .range = options->num_views);

   if (intrin->intrinsic == nir_intrinsic_load_frag_coord ||
       intrin->intrinsic == nir_intrinsic_load_input_attachment_coord ||
       intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
       intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord) {
      nir_def *frag_offset =
         nir_load_frag_offset_ir3(b, view, .range = options->num_views);
      nir_def *unscaled_coord = nir_load_frag_coord_unscaled_ir3(b);
      nir_def *unscaled_xy = nir_trim_vector(b, unscaled_coord, 2);
      nir_def *xy = unscaled_xy;
      if (options->adjust_fragcoord)
         xy = nir_fmul(b, nir_fsub(b, unscaled_xy, frag_offset), nir_i2f32(b, frag_size));

      if (intrin->intrinsic == nir_intrinsic_load_frag_coord) {
         return nir_vec4(b,
                         nir_channel(b, xy, 0),
                         nir_channel(b, xy, 1),
                         nir_channel(b, unscaled_coord, 2),
                         nir_channel(b, unscaled_coord, 3));
      } else {
         if (options->adjust_fragcoord) {
            /* Calculate fragment coordinates in rendering space. This is the
             * space used to access attachments in GMEM.
             */
            nir_def *gmem_xy = unscaled_xy;
            if (options->adjust_gmem_fragcoord) {
               nir_def *gmem_frag_offset =
                  nir_load_gmem_frag_offset_ir3(b, view, .range = options->num_views);
               nir_def *gmem_frag_scale =
                  nir_load_gmem_frag_scale_ir3(b, view, .range = options->num_views);
               gmem_xy = nir_fadd(b, nir_fmul(b, unscaled_xy, gmem_frag_scale),
                                  gmem_frag_offset);
            }

            /* Select between gmem_xy (the xy coordinates in rendering space) and
             * xy (the xy coordinates in framebuffer space) depending on whether
             * the input attachment is in GMEM or not.
             */
            if (intrin->intrinsic == nir_intrinsic_load_depth_input_attachment_coord ||
                intrin->intrinsic == nir_intrinsic_load_stencil_input_attachment_coord) {
               if (options->gmem_depth_stencil)
                  xy = gmem_xy;
            } else {
               unsigned base = nir_intrinsic_base(intrin);
               nir_def *offset = intrin->src[0].ssa;
               nir_def *is_gmem =
                  nir_i2b(b, nir_iand(b, nir_ishr(b, nir_imm_int(b, options->gmem_input_attachment >> base), offset),
                                      nir_imm_int(b, 1)));
               xy = nir_bcsel(b, is_gmem, gmem_xy, xy);
            }
         }

         xy = nir_f2i32(b, xy);
         return nir_vec3(b, nir_channel(b, xy, 0), nir_channel(b, xy, 1),
                         layer);
      }
   }

   assert(intrin->intrinsic == nir_intrinsic_load_frag_size);
   return frag_size;
}

static bool
tu_nir_lower_fdm(nir_shader *shader, const struct lower_fdm_options *options)
{
   return nir_shader_lower_instructions(shader, lower_fdm_filter,
                                        lower_fdm_instr,
                                        const_cast<struct lower_fdm_options *>(options));
}

static bool
lower_ssbo_descriptor_instr(nir_builder *b, nir_intrinsic_instr *intrin,
                            void *cb_data)
{
   struct tu_device *dev = static_cast<struct tu_device *>(cb_data);

   /* Descriptor index has to be adjusted in the following cases:
    *  - isam loads, when the 16-bit descriptor cannot also be used for 32-bit
    *    loads -- next-index descriptor will be able to do that;
    *  - 8-bit SSBO loads and stores -- next-index descriptor is dedicated to
    *    storage accesses of that size.
    */
   if ((dev->physical_device->info->props.storage_16bit &&
        !dev->physical_device->info->props.has_isam_v &&
        intrin->intrinsic == nir_intrinsic_load_ssbo &&
        (nir_intrinsic_access(intrin) & ACCESS_CAN_REORDER) &&
        intrin->def.bit_size > 16) ||
       (dev->physical_device->info->props.storage_8bit &&
        ((intrin->intrinsic == nir_intrinsic_load_ssbo && intrin->def.bit_size == 8) ||
         (intrin->intrinsic == nir_intrinsic_store_ssbo && intrin->src[0].ssa->bit_size == 8)))) {
      unsigned buffer_src;
      if (intrin->intrinsic == nir_intrinsic_store_ssbo) {
         /* This has the value first */
         buffer_src = 1;
      } else {
         buffer_src = 0;
      }

      b->cursor = nir_before_instr(&intrin->instr);
      nir_def *buffer = intrin->src[buffer_src].ssa;
      assert(nir_def_is_intrinsic(buffer));
      nir_intrinsic_instr *bindless =
         nir_def_as_intrinsic(buffer);
      assert(bindless->intrinsic == nir_intrinsic_bindless_resource_ir3);
      nir_def *descriptor_idx = bindless->src[0].ssa;
      descriptor_idx = nir_iadd_imm(b, descriptor_idx, 1);
      nir_def *new_buffer =
         nir_bindless_resource_ir3(b, 32, descriptor_idx,
                                   .desc_set = nir_intrinsic_desc_set(bindless),
                                   .access = nir_intrinsic_access(bindless));
      nir_src_rewrite(&intrin->src[buffer_src], new_buffer);

      return true;
   }

   return false;
}

static bool
tu_nir_lower_ssbo_descriptor(nir_shader *shader,
                             struct tu_device *dev)
{
   return nir_shader_intrinsics_pass(shader, lower_ssbo_descriptor_instr,
                                     nir_metadata_control_flow,
                                     dev);
}

static nir_def *
build_ssbo_size(nir_builder *b, nir_def *desc, struct tu_device *dev, struct tu_shader *shader)
{
   nir_def *encoded_data = build_encoded_buffer_size(b, desc, dev, shader);
   nir_def *encoded_data_lo = nir_channel(b, encoded_data, 0);
   nir_def *encoded_data_hi = nir_channel(b, encoded_data, 1);

   nir_def *size_lo = nir_ishr_imm(b, encoded_data_lo, 6);
   nir_def *size_hi = nir_ishl_imm(b, encoded_data_hi, 20);

   return nir_ior(b, size_lo, size_hi);
}

struct lower_ssbo_address_size_state {
   struct tu_device *dev;
   struct tu_shader *shader;
};

static bool
lower_ssbo_address_size(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_ssbo_address:
   case nir_intrinsic_get_ssbo_size:
      break;
   default:
      return false;
   }

   auto state = static_cast<const lower_ssbo_address_size_state *>(data);
   b->cursor = nir_before_instr(&intr->instr);

   if (intr->intrinsic == nir_intrinsic_load_ssbo_address) {
      nir_def *base = nir_pack_64_2x32(b, load_descriptor_dwords(b, nir_get_io_index_src(intr)->ssa, state->dev,
                                                                 state->shader, FDL6_EMULATED_SSBO_ADDR_DWORD, 2));
      nir_def *offset = intr->src[1].ssa;

      nir_foreach_use_safe (use, &intr->def) {
         nir_instr *use_instr = nir_src_use_instr(use);
         b->cursor = nir_before_instr(use_instr);

         nir_intrinsic_instr *use_intr = nir_instr_as_intrinsic(use_instr);

         switch (use_intr->intrinsic) {
         case nir_intrinsic_global_atomic:
         case nir_intrinsic_global_atomic_swap: {
            nir_def *addr = nir_iadd(b, base, nir_u2u64(b, offset));
            nir_src_rewrite(nir_get_io_offset_src(use_intr), addr);
            break;
         }
         case nir_intrinsic_load_global: {
            nir_def *load = nir_load_global_offset(
               b, use_intr->def.num_components, use_intr->def.bit_size, base,
               offset, .access = nir_intrinsic_access(use_intr));
            nir_def_replace(&use_intr->def, load);
            break;
         }
         case nir_intrinsic_store_global: {
            nir_store_global_offset(b, nir_get_io_data_src(use_intr)->ssa, base, offset,
                                    .access = nir_intrinsic_access(use_intr));
            nir_instr_remove(use_instr);
            break;
         }
         default:
            UNREACHABLE("unexpected use of @load_ssbo_address");
         }
      }
   } else {
      nir_def *ssbo_size = build_ssbo_size(b, nir_get_io_index_src(intr)->ssa, state->dev, state->shader);
      nir_def_replace(&intr->def, ssbo_size);
   }

   return true;
}

static bool
tu_nir_lower_ssbo_address_size(
   nir_shader *shader, const struct lower_ssbo_address_size_state *state)
{
   return nir_shader_intrinsics_pass(shader, lower_ssbo_address_size,
                                     nir_metadata_control_flow,
                                     const_cast<struct lower_ssbo_address_size_state *>(state));
}

struct lower_fdm_state {
   nir_variable *layer_var;
   nir_variable *viewport_var;
};

static bool
lower_layered_fdm_instr(nir_builder *b, nir_intrinsic_instr *intrin,
                        void *cb)
{
   struct lower_fdm_state *state = static_cast<struct lower_fdm_state *>(cb);
   if (intrin->intrinsic != nir_intrinsic_store_deref)
      return false;

   nir_deref_instr *deref = nir_src_as_deref(intrin->src[0]);
   if (!nir_deref_mode_is(deref, nir_var_shader_out))
       return false;

   nir_variable *var = nir_deref_instr_get_variable(deref);
   if (var != state->layer_var)
      return false;

   /* Ok, we've finally got a store to gl_Layer. Mirror a store to
    * gl_ViewportIndex.
    */
   if (!state->viewport_var) {
      state->viewport_var =
         nir_create_variable_with_location(b->shader,
                                           nir_var_shader_out,
                                           VARYING_SLOT_VIEWPORT,
                                           glsl_int_type());
      state->viewport_var->data.interpolation = INTERP_MODE_FLAT;
   }

   b->cursor = nir_after_instr(&intrin->instr);
   nir_store_var(b, state->viewport_var, intrin->src[1].ssa, 0x1);
   return true;
}

static bool
tu_nir_lower_layered_fdm(nir_shader *shader,
                         bool *per_layer_viewport)
{
   nir_function_impl *entrypoint = nir_shader_get_entrypoint(shader);

   /* If viewport is alreay written, there's nothing to do and we will fall
    * back.
    */
   if (shader->info.outputs_written & VARYING_BIT_VIEWPORT) {
      *per_layer_viewport = false;
      return nir_no_progress(entrypoint);
   }

   *per_layer_viewport = true;

   struct lower_fdm_state state = {};

   state.layer_var =
      nir_find_variable_with_location(shader, nir_var_shader_out,
                                      VARYING_SLOT_LAYER);

   /* If layer is never written, it will get the default value of 0 and we can
    * also leave the viewport with the default value of 0.
    */
   if (!state.layer_var)
      return nir_no_progress(entrypoint);

   state.viewport_var =
      nir_find_variable_with_location(shader, nir_var_shader_out,
                                      VARYING_SLOT_VIEWPORT);


   return nir_shader_intrinsics_pass(shader, lower_layered_fdm_instr,
                                     nir_metadata_control_flow, &state);
}

static bool
lower_view_to_zero_filter(const nir_instr *instr, const void *cb)
{
   return instr->type == nir_instr_type_intrinsic;
}

static nir_def *
lower_view_to_zero(nir_builder *b, nir_instr *instr, void *cb)
{
   nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
   if (intrin->intrinsic != nir_intrinsic_load_view_index)
      return NULL;

   return nir_imm_int(b, 0);
}

static bool
tu_nir_lower_view_to_zero(nir_shader *shader)
{
   return nir_shader_lower_instructions(shader, lower_view_to_zero_filter,
                                        lower_view_to_zero, NULL);
}

static bool
lower_alpha_to_coverage(nir_shader *shader)
{
   nir_builder b = nir_builder_create(nir_shader_get_entrypoint(shader));
   b.cursor = nir_before_cf_list(&nir_shader_get_entrypoint(shader)->body);
   nir_def *a2c_enabled =
      nir_ine_imm(&b, nir_load_alpha_to_coverage_enable_ir3(&b), 0);

   NIR_PASS(_, shader, nir_lower_alpha_to_coverage, false, a2c_enabled);
   NIR_PASS(_, shader, tu_nir_lower_demote_samples);

   return true;
}

static void
shared_type_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   unsigned comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length;
   *align = comp_size;
}

static uint32_t
tu_xs_get_immediates_packet_size_dwords(const struct ir3_shader_variant *xs)
{
   const struct ir3_const_state *const_state = ir3_const_state(xs);
   uint32_t base = const_state->allocs.max_const_offset_vec4;
   const struct ir3_imm_const_state *imm_state = &xs->imm_state;
   int32_t size = xs->compiler->info->props.load_shader_consts_via_preamble ?
      0 : DIV_ROUND_UP(imm_state->count, 4);

   /* truncate size to avoid writing constants that shader
    * does not use:
    */
   size = MIN2(size + base, xs->constlen) - base;

   return MAX2(size, 0) * 4;
}

/* We allocate fixed-length substreams for shader state, however some
 * parts of the state may have unbound length. Their additional space
 * requirements should be calculated here.
 */
static uint32_t
tu_xs_get_additional_cs_size_dwords(const struct ir3_shader_variant *xs)
{
   const struct ir3_const_state *const_state = ir3_const_state(xs);

   uint32_t size = tu_xs_get_immediates_packet_size_dwords(xs);

   /* Variable number of UBO upload ranges. */
   size += 4 * const_state->ubo_state.num_enabled;

   /* Variable number of dwords for the primitive map */
   size += xs->input_size;

   size += xs->constant_data_size / 4;

   return size;
}

template <chip CHIP>
void
tu6_emit_xs(struct tu_crb &crb,
            struct tu_device *device,
            mesa_shader_stage stage, /* xs->type, but xs may be NULL */
            const struct ir3_shader_variant *xs,
            const struct tu_pvtmem_config *pvtmem,
            uint64_t binary_iova)
{
   if (!xs) {
      /* shader stage disabled */
      if (CHIP >= A8XX) {
         switch (stage) {
         case MESA_SHADER_VERTEX:
            crb.add(A6XX_SP_VS_BASE());
            break;
         case MESA_SHADER_TESS_CTRL:
            crb.add(A6XX_SP_HS_BASE());
            break;
         case MESA_SHADER_TESS_EVAL:
            crb.add(A6XX_SP_DS_BASE());
            break;
         case MESA_SHADER_GEOMETRY:
            crb.add(A6XX_SP_GS_BASE());
            break;
         case MESA_SHADER_FRAGMENT:
            crb.add(A6XX_SP_PS_BASE());
            break;
         case MESA_SHADER_COMPUTE:
            crb.add(A6XX_SP_CS_BASE());
            break;
         }
      }
      return;
   }

   /* emit program binary & private memory layout
    * binary_iova should be aligned to 1 instrlen unit (128 bytes)
    */

   assert((binary_iova & 0x7f) == 0);
   assert((pvtmem->iova & 0x1f) == 0);

   enum a6xx_threadsize thrsz =
      xs->info.double_threadsize ? THREAD128 : THREAD64;
   switch (stage) {
   case MESA_SHADER_VERTEX:
      crb.add(A6XX_SP_VS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .mergedregs = xs->mergedregs,
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_VS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_VS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_VS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_VS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_VS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_VS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_VS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_VS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_TESS_CTRL:
      crb.add(A6XX_SP_HS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_HS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_HS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_HS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_HS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_HS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_HS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_HS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_HS_VGS_CNTL(A7XX, 0));

      break;

   case MESA_SHADER_TESS_EVAL:
      crb.add(A6XX_SP_DS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_DS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_DS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_DS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_DS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_DS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_DS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_DS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_DS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_GEOMETRY:
      crb.add(A6XX_SP_GS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .earlypreamble = xs->early_preamble, ));
      crb.add(A6XX_SP_GS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_GS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_GS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_GS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_GS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_GS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_GS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_GS_VGS_CNTL(A7XX, 0));
      break;

   case MESA_SHADER_FRAGMENT:
      crb.add(A6XX_SP_PS_CNTL_0(
            .halfregfootprint = xs->info.max_half_reg + 1,
            .fullregfootprint = xs->info.max_reg + 1,
            .branchstack = ir3_shader_branchstack_hw(xs), .threadsize = thrsz,
            .varying = xs->total_in != 0, .lodpixmask = xs->need_full_quad,
            /* inoutregoverlap had no effect on perf in anholt's testing:
             * https://gitlab.freedesktop.org/anholt/mesa/-/commits/tu-inout-reg
             */
            .inoutregoverlap = true, .pixlodenable = xs->need_pixlod,
            .earlypreamble = xs->early_preamble,
            .mergedregs = xs->mergedregs, ));
      if (CHIP >= A8XX) {
         crb.add(RB_PS_CNTL(CHIP,
            .pixlodenable = xs->need_pixlod,
            .lodpixmask = xs->need_full_quad,
         ));
      }
      crb.add(A6XX_SP_PS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_PS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_PS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_PS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_PS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_PS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_PS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_PS_VGS_CNTL(A7XX, 0));

      break;

   case MESA_SHADER_COMPUTE:
      thrsz = device->physical_device->info->props.supports_double_threadsize
                 ? thrsz
                 : THREAD128;
      crb.add(A6XX_SP_CS_CNTL_0(.halfregfootprint = xs->info.max_half_reg + 1,
                                .fullregfootprint = xs->info.max_reg + 1,
                                .branchstack = ir3_shader_branchstack_hw(xs),
                                .threadsize = thrsz,
                                .computerrmodeen = xs->cs.round_robin_mode || (xs->shared_size > 0 && getenv("TU_CS_RR") && getenv("TU_CS_RR")[0] == '1'),
                                .earlypreamble = xs->early_preamble,
                                .mergedregs = xs->mergedregs, ));
      crb.add(A6XX_SP_CS_INSTR_SIZE(xs->instrlen));
      crb.add(A6XX_SP_CS_PROGRAM_COUNTER_OFFSET(0));
      crb.add(A6XX_SP_CS_BASE(.qword = binary_iova));
      crb.add(
         A6XX_SP_CS_PVT_MEM_PARAM(.memsizeperitem = pvtmem->per_fiber_size));
      crb.add(A6XX_SP_CS_PVT_MEM_BASE(.qword = pvtmem->iova));
      crb.add(
         A6XX_SP_CS_PVT_MEM_SIZE(.totalpvtmemsize = pvtmem->per_sp_size,
                                 .perwavememlayout = xs->pvtmem_per_wave));
      crb.add(A6XX_SP_CS_PVT_MEM_STACK_OFFSET(.offset = pvtmem->per_sp_size));
      if (CHIP >= A7XX)
         crb.add(SP_CS_VGS_CNTL(A7XX, 0));
      break;

   default:
      UNREACHABLE("bad shader stage");
   }
}
TU_GENX(tu6_emit_xs);

void
tu6_emit_xs_constants(
   struct tu_cs *cs,
   mesa_shader_stage stage, /* xs->type, but xs may be NULL */
   const struct ir3_shader_variant *xs,
   uint64_t binary_iova)
{
   if (!xs)
      return;

   if (cs->device->physical_device->info->chip == A6XX) {
      uint32_t shader_preload_size =
         MIN2(xs->instrlen, cs->device->physical_device->info->props.instr_cache_size);

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(0) |
                     CP_LOAD_STATE6_0_STATE_TYPE(ST6_SHADER) |
                     CP_LOAD_STATE6_0_STATE_SRC(SS6_INDIRECT) |
                     CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                     CP_LOAD_STATE6_0_NUM_UNIT(shader_preload_size));
      tu_cs_emit_qw(cs, binary_iova);
   }

   /* emit immediates */

   const struct ir3_const_state *const_state = ir3_const_state(xs);
   uint32_t base = const_state->allocs.max_const_offset_vec4;
   const struct ir3_imm_const_state *imm_state = &xs->imm_state;
   unsigned immediate_size = tu_xs_get_immediates_packet_size_dwords(xs);

   if (immediate_size > 0) {
      assert(!cs->device->physical_device->info->props.load_shader_consts_via_preamble);
      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3 + immediate_size);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(immediate_size / 4));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));

      tu_cs_emit_array(cs, imm_state->values, immediate_size);
   }

   if (const_state->consts_ubo.idx != -1) {
      uint64_t iova = binary_iova + xs->info.constant_data_offset;
      uint32_t offset = const_state->consts_ubo.idx;

      /* Upload UBO state for the constant data. */
      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 5);
      tu_cs_emit(cs,
                 CP_LOAD_STATE6_0_DST_OFF(offset) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO)|
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      int size_vec4s = DIV_ROUND_UP(xs->constant_data_size, 16);
      tu_cs_emit_qw(cs,
                    iova |
                    static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32);
   }

   /* emit statically-known FS driver param */
   if (stage == MESA_SHADER_FRAGMENT && const_state->driver_params_ubo.size > 0) {
      uint32_t data[4] = {xs->info.subgroup_size, 0, 0, 0};
      uint32_t size = ARRAY_SIZE(data);

      /* A7XX TODO: Emit data via sub_cs instead of NOP */
      uint64_t iova = tu_cs_emit_data_nop(cs, data, size, 4);
      uint32_t base = const_state->driver_params_ubo.idx;

      tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 5);
      tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                 CP_LOAD_STATE6_0_STATE_TYPE(ST6_UBO) |
                 CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                 CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                 CP_LOAD_STATE6_0_NUM_UNIT(1));
      tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
      tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));
      int size_vec4s = DIV_ROUND_UP(size, 4);
      tu_cs_emit_qw(cs, iova | (static_cast<uint64_t>(A6XX_UBO_1_SIZE(size_vec4s)) << 32));
   } else if (stage == MESA_SHADER_FRAGMENT && const_state->num_driver_params > 0) {
      uint32_t base =
         const_state->allocs.consts[IR3_CONST_ALLOC_DRIVER_PARAMS].offset_vec4;
      int32_t size = DIV_ROUND_UP(MAX2(const_state->num_driver_params, 4), 4);
      size = MAX2(MIN2(size + base, xs->constlen) - base, 0);

      if (size > 0) {
         tu_cs_emit_pkt7(cs, tu6_stage2opcode(stage), 3 + 4);
         tu_cs_emit(cs, CP_LOAD_STATE6_0_DST_OFF(base) |
                    CP_LOAD_STATE6_0_STATE_TYPE(ST6_CONSTANTS) |
                    CP_LOAD_STATE6_0_STATE_SRC(SS6_DIRECT) |
                    CP_LOAD_STATE6_0_STATE_BLOCK(tu6_stage2shadersb(stage)) |
                    CP_LOAD_STATE6_0_NUM_UNIT(size));
         tu_cs_emit(cs, CP_LOAD_STATE6_1_EXT_SRC_ADDR(0));
         tu_cs_emit(cs, CP_LOAD_STATE6_2_EXT_SRC_ADDR_HI(0));

         tu_cs_emit(cs, xs->info.subgroup_size);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
         tu_cs_emit(cs, 0);
      }
   }
}

template <chip CHIP>
static void
tu6_emit_cs_config(struct tu_cs *cs,
                   const struct ir3_shader_variant *v,
                   const struct tu_pvtmem_config *pvtmem,
                   uint64_t binary_iova)
{
   bool shared_consts_enable =
      ir3_const_state(v)->push_consts_type == IR3_PUSH_CONSTS_SHARED;

   unsigned crb1_nregs = (cs->mode == TU_CS_MODE_GROW) ? 28 : 0;
   unsigned crb2_nregs = (cs->mode == TU_CS_MODE_GROW) ? 10 : 0;

   with_crb (cs, crb1_nregs) {
      /* A6XX: SP_UPDATE_CNTL must happen before HLSQ_SHARED_CONSTS(), see tu6_emit_program_config */
      crb.add(SP_UPDATE_CNTL(CHIP, .cs_state = true, .cs_uav = true,
                             .cs_shared_const = CHIP == A6XX));

      tu6_emit_shared_consts_enable<CHIP>(crb, shared_consts_enable);
      tu6_emit_xs_config<CHIP>(crb, { .cs = v });
      tu6_emit_xs<CHIP>(crb, cs->device, MESA_SHADER_COMPUTE, v, pvtmem, binary_iova);
   }
   tu6_emit_xs_constants(cs, MESA_SHADER_COMPUTE, v, binary_iova);

   tu_crb crb = cs->crb(crb2_nregs);

   uint32_t shared_size = MAX2((static_cast<int>(v->shared_size) - 1) / 1024, 1);
   enum a6xx_const_ram_mode mode =
      v->constlen > 256 ? CONSTLEN_512 :
      (v->constlen > 192 ? CONSTLEN_256 :
      (v->constlen > 128 ? CONSTLEN_192 : CONSTLEN_128));
   crb.add(
      A6XX_SP_CS_CNTL_1(.shared_size = shared_size, .constantrammode = mode));

   if (CHIP == A6XX && cs->device->physical_device->info->props.has_lpac) {
      crb.add(HLSQ_CS_CTRL_REG1(CHIP, .shared_size = shared_size,
                                .constantrammode = mode));
   }

   uint32_t local_invocation_id =
      ir3_find_sysval_regid(v, SYSTEM_VALUE_LOCAL_INVOCATION_ID);
   uint32_t work_group_id =
      ir3_find_sysval_regid(v, SYSTEM_VALUE_WORKGROUP_ID);

   /*
    * Devices that do not support double threadsize take the threadsize from
    * A6XX_SP_PS_WAVE_CNTL_THREADSIZE instead of A6XX_SP_CS_WGE_CNTL_THREADSIZE
    * which is always set to THREAD128.
    */
   enum a6xx_threadsize thrsz = v->info.double_threadsize ? THREAD128 : THREAD64;
   enum a6xx_threadsize thrsz_cs = cs->device->physical_device->info->props
      .supports_double_threadsize ? thrsz : THREAD128;
   if (CHIP == A6XX) {
      crb.add(SP_CS_CONST_CONFIG_0(CHIP, .wgidconstid = work_group_id,
                                        .wgsizeconstid = regid(63, 0),
                                        .wgoffsetconstid = regid(63, 0),
                                        .localidregid = local_invocation_id));
      crb.add(SP_CS_WGE_CNTL(CHIP, .linearlocalidregid = regid(63, 0),
                                  .threadsize = thrsz_cs));

      if (!cs->device->physical_device->info->props.supports_double_threadsize) {
         crb.add(SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz));
      }

      if (cs->device->physical_device->info->props.has_lpac) {
         crb.add(A6XX_SP_CS_WIE_CNTL_0(.wgidconstid = work_group_id,
                                        .wgsizeconstid = regid(63, 0),
                                        .wgoffsetconstid = regid(63, 0),
                                        .localidregid = local_invocation_id));
         crb.add(SP_CS_WIE_CNTL_1(CHIP, .linearlocalidregid = regid(63, 0),
                                  .threadsize = thrsz));
      }
   } else {
      crb.add(SP_PS_WAVE_CNTL(CHIP, .threadsize = THREAD64));

      crb.add(A6XX_SP_CS_WIE_CNTL_0(.wgidconstid = work_group_id,
                                    .wgsizeconstid = regid(63, 0),
                                    .wgoffsetconstid = regid(63, 0),
                                    .localidregid = local_invocation_id));

      crb.add(SP_CS_WIE_CNTL_1(
         CHIP, .linearlocalidregid = regid(63, 0), .threadsize = thrsz_cs,
         .workitemrastorder = v->cs.force_linear_dispatch
                                 ? WORKITEMRASTORDER_LINEAR
                                 : WORKITEMRASTORDER_TILED));

      crb.add(SP_CS_HYSTERESIS(CHIP, 0)); // Sometimes is 0x08000000
   }
}

template <chip CHIP>
void
tu_emit_global_cs_config(struct tu_cs *cs,
                         const struct ir3_shader_variant *v,
                         uint64_t binary_iova)
{
   struct tu_pvtmem_config pvtmem = {};
   tu6_emit_cs_config<CHIP>(cs, v, &pvtmem, binary_iova);
}
TU_GENX(tu_emit_global_cs_config);

#define TU6_EMIT_VFD_DEST_MAX_DWORDS (MAX_VERTEX_ATTRIBS + 2)

template <chip CHIP>
static void
tu6_emit_vfd_dest(struct tu_cs *cs,
                  const struct ir3_shader_variant *vs)
{
   int32_t input_for_attr[MAX_VERTEX_ATTRIBS];

   for (unsigned i = 0; i < MAX_VERTEX_ATTRIBS; i++)
      input_for_attr[i] = -1;

   for (unsigned i = 0; i < vs->inputs_count; i++) {
      if (vs->inputs[i].sysval || vs->inputs[i].regid == regid(63, 0))
         continue;

      assert(vs->inputs[i].slot >= VERT_ATTRIB_GENERIC0);
      unsigned loc = vs->inputs[i].slot - VERT_ATTRIB_GENERIC0;
      input_for_attr[loc] = i;
   }

   tu_cs_emit_regs(cs,
                   A6XX_VFD_CNTL_0(
                     .fetch_cnt = vs->attr_in, /* decode_cnt for binning pass ? */
                     .decode_cnt = vs->attr_in));

   if (CHIP >= A8XX) {
      const uint32_t vertexid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
      const uint32_t instanceid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);
      const uint32_t viewid_regid =
            ir3_find_sysval_regid(vs, SYSTEM_VALUE_VIEW_INDEX);

      unsigned sideband_count =
         (vertexid_regid != INVALID_REG) +
         (instanceid_regid != INVALID_REG) +
         (viewid_regid != INVALID_REG);

      tu_cs_emit_regs(cs, PC_VS_INPUT_CNTL(CHIP,
         .instr_cnt = vs->attr_in,
         .sideband_cnt = sideband_count,
      ));
   }

   if (vs->attr_in)
      tu_cs_emit_pkt4(cs, REG_A6XX_VFD_DEST_CNTL_INSTR(0), vs->attr_in);

   for (unsigned i = 0; i < vs->attr_in; i++) {
      if (input_for_attr[i] >= 0) {
            unsigned input_idx = input_for_attr[i];
            tu_cs_emit(cs, A6XX_VFD_DEST_CNTL_INSTR(0,
                             .writemask = vs->inputs[input_idx].compmask,
                             .regid = vs->inputs[input_idx].regid).value);
      } else {
            tu_cs_emit(cs, A6XX_VFD_DEST_CNTL_INSTR(0,
                             .writemask = 0,
                             .regid = regid(63, 0)).value);
      }
   }
}

static enum a6xx_tex_prefetch_cmd
tu6_tex_opc_to_prefetch_cmd(opc_t tex_opc)
{
   switch (tex_opc) {
   case OPC_SAM:
      return TEX_PREFETCH_SAM;
   default:
      UNREACHABLE("Unknown tex opc for prefeth cmd");
   }
}

template <chip CHIP>
static void
tu6_emit_fs_inputs(struct tu_cs *cs, const struct ir3_shader_variant *fs)
{
   uint32_t face_regid, coord_regid, zwcoord_regid, samp_id_regid;
   uint32_t ij_regid[IJ_COUNT];
   uint32_t smask_in_regid, shading_rate_regid;

   bool sample_shading = fs->sample_shading;
   bool enable_varyings = fs->total_in > 0;

   samp_id_regid   = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_ID);
   smask_in_regid  = ir3_find_sysval_regid(fs, SYSTEM_VALUE_SAMPLE_MASK_IN);
   face_regid      = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRONT_FACE);
   coord_regid     = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_COORD);
   zwcoord_regid   = VALIDREG(coord_regid) ? coord_regid + 2 : regid(63, 0);
   shading_rate_regid = ir3_find_sysval_regid(fs, SYSTEM_VALUE_FRAG_SHADING_RATE);
   for (unsigned i = 0; i < ARRAY_SIZE(ij_regid); i++)
      ij_regid[i] = ir3_find_sysval_regid(fs, SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL + i);

   if (fs->num_sampler_prefetch > 0) {
      /* FS prefetch reads coordinates from r0.x */
      assert(!VALIDREG(ij_regid[fs->prefetch_bary_type]) ||
             ij_regid[fs->prefetch_bary_type] == regid(0, 0));
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL, 1 + fs->num_sampler_prefetch);
   tu_cs_emit(cs, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_COUNT(fs->num_sampler_prefetch) |
                     COND(CHIP >= A7XX, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_CONSTSLOTID(0x1ff)) |
                     COND(CHIP >= A7XX, A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_CONSTSLOTID4COORD(0x1ff)) |
                     COND(!VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
                          A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_IJ_WRITE_DISABLE) |
                     COND(fs->prefetch_end_of_quad,
                          A6XX_SP_PS_INITIAL_TEX_LOAD_CNTL_ENDOFQUAD));
   for (int i = 0; i < fs->num_sampler_prefetch; i++) {
      const struct ir3_sampler_prefetch *prefetch = &fs->sampler_prefetch[i];
      tu_cs_emit(
         cs, SP_PS_INITIAL_TEX_LOAD_CMD(
                CHIP, i, .src = prefetch->src, .samp_id = prefetch->samp_id,
                .tex_id = prefetch->tex_id, .dst = prefetch->dst,
                .wrmask = prefetch->wrmask, .half = prefetch->half_precision,
                .bindless = prefetch->bindless,
                .cmd = tu6_tex_opc_to_prefetch_cmd(prefetch->tex_opc), ).value);
   }

   if (fs->num_sampler_prefetch > 0) {
      tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_INITIAL_TEX_INDEX_CMD(0), fs->num_sampler_prefetch);
      for (int i = 0; i < fs->num_sampler_prefetch; i++) {
         const struct ir3_sampler_prefetch *prefetch = &fs->sampler_prefetch[i];
         tu_cs_emit(cs,
                    A6XX_SP_PS_INITIAL_TEX_INDEX_CMD_SAMP_ID(prefetch->samp_bindless_id) |
                    A6XX_SP_PS_INITIAL_TEX_INDEX_CMD_TEX_ID(prefetch->tex_bindless_id));
      }
   }

   tu_cs_emit_regs(cs,
      SP_LB_PARAM_LIMIT(CHIP,
         .primallocthreshold =
            cs->device->physical_device->info->props.prim_alloc_threshold),
      SP_REG_PROG_ID_0(CHIP, .faceregid = face_regid,
                         .sampleid = samp_id_regid,
                         .samplemask = smask_in_regid,
                         .centerrhw = ij_regid[IJ_PERSP_CENTER_RHW]),
      SP_REG_PROG_ID_1(CHIP, .ij_persp_pixel = ij_regid[IJ_PERSP_PIXEL],
                         .ij_linear_pixel = ij_regid[IJ_LINEAR_PIXEL],
                         .ij_persp_centroid = ij_regid[IJ_PERSP_CENTROID],
                         .ij_linear_centroid = ij_regid[IJ_LINEAR_CENTROID]),
      SP_REG_PROG_ID_2(CHIP, .ij_persp_sample = ij_regid[IJ_PERSP_SAMPLE],
                         .ij_linear_sample = ij_regid[IJ_LINEAR_SAMPLE],
                         .xycoordregid = coord_regid,
                         .zwcoordregid = zwcoord_regid),
      SP_REG_PROG_ID_3(CHIP, .linelengthregid = 0xfc,
                         .foveationqualityregid = shading_rate_regid), );

   if (CHIP >= A8XX) {
      tu_cs_emit_regs(cs, RB_LB_PARAM_LIMIT(CHIP,
         cs->device->physical_device->info->props.prim_alloc_threshold));
   }

   if (CHIP >= A7XX) {
      uint32_t sysval_regs = 0;
      for (unsigned i = 0; i < ARRAY_SIZE(ij_regid); i++) {
         if (VALIDREG(ij_regid[i])) {
            if (i == IJ_PERSP_CENTER_RHW)
               sysval_regs += 1;
            else
               sysval_regs += 2;
         }
      }

      for (uint32_t sysval : { face_regid, samp_id_regid, smask_in_regid,
                               shading_rate_regid }) {
         if (VALIDREG(sysval))
            sysval_regs += 1;
      }

      for (uint32_t sysval : { coord_regid, zwcoord_regid }) {
         if (VALIDREG(sysval))
            sysval_regs += 2;
      }

      tu_cs_emit_regs(cs, SP_PS_CNTL_1(CHIP,
         .sysval_regs_count = sysval_regs,
         .defer_wave_alloc_dis = true,
         .evict_buf_mode = 1,
      ));
   }

   enum a6xx_threadsize thrsz = fs->info.double_threadsize ? THREAD128 : THREAD64;
   tu_cs_emit_regs(cs, SP_PS_WAVE_CNTL(CHIP, .threadsize = thrsz, .varyings = enable_varyings));

   bool need_size = !cs->device->physical_device->info->props.has_implicit_fragface_fragcoord_ij_linear &&
                    (fs->frag_face || fs->fragcoord_compmask != 0);
   bool need_size_persamp = false;
   if (VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW])) {
      if (sample_shading)
         need_size_persamp = true;
      else
         need_size = true;
   }

   tu_cs_emit_regs(cs,
      GRAS_CL_INTERP_CNTL(CHIP,
         .ij_persp_pixel        = VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
         .ij_persp_centroid     = VALIDREG(ij_regid[IJ_PERSP_CENTROID]),
         .ij_persp_sample       = VALIDREG(ij_regid[IJ_PERSP_SAMPLE]),
         .ij_linear_pixel       = VALIDREG(ij_regid[IJ_LINEAR_PIXEL]) || need_size,
         .ij_linear_centroid    = VALIDREG(ij_regid[IJ_LINEAR_CENTROID]),
         .ij_linear_sample      = VALIDREG(ij_regid[IJ_LINEAR_SAMPLE]) || need_size_persamp,
         .coord_mask            = fs->fragcoord_compmask,
         .faceness              = fs->frag_face,
         .centerrhw             = VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW]),
      )
   );

   tu_cs_emit_regs(cs,
      A6XX_RB_INTERP_CNTL(
         .ij_persp_pixel        = VALIDREG(ij_regid[IJ_PERSP_PIXEL]),
         .ij_persp_centroid     = VALIDREG(ij_regid[IJ_PERSP_CENTROID]),
         .ij_persp_sample       = VALIDREG(ij_regid[IJ_PERSP_SAMPLE]),
         .ij_linear_pixel       = VALIDREG(ij_regid[IJ_LINEAR_PIXEL]) || need_size,
         .ij_linear_centroid    = VALIDREG(ij_regid[IJ_LINEAR_CENTROID]),
         .ij_linear_sample      = VALIDREG(ij_regid[IJ_LINEAR_SAMPLE]) || need_size_persamp,
         .coord_mask            = fs->fragcoord_compmask,
         .interp_en             = enable_varyings,
      ),
      A6XX_RB_PS_INPUT_CNTL(
         .samplemask            = VALIDREG(smask_in_regid),
         .postdepthcoverage     = fs->post_depth_coverage,
         .faceness              = fs->frag_face,
         .sampleid              = VALIDREG(samp_id_regid),
         .fragcoordsamplemode   = sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER,
         .centerrhw             = VALIDREG(ij_regid[IJ_PERSP_CENTER_RHW]),
         .foveation             = VALIDREG(shading_rate_regid),
      ),
   );

   tu_cs_emit_regs(cs,
      A6XX_RB_PS_SAMPLEFREQ_CNTL(sample_shading)
   );

   tu_cs_emit_regs(cs,
      GRAS_LRZ_PS_INPUT_CNTL(CHIP,
         .sampleid              = VALIDREG(samp_id_regid),
         .fragcoordsamplemode   = sample_shading ? FRAGCOORD_SAMPLE : FRAGCOORD_CENTER,
      )
   );

   tu_cs_emit_regs(cs,
      A6XX_GRAS_LRZ_PS_SAMPLEFREQ_CNTL(sample_shading)
   );

   uint32_t varmask[4] = { 0 };

   for (int i = ir3_next_varying(fs, -1); i < fs->inputs_count;
        i = ir3_next_varying(fs, i)) {
      if (fs->inputs[i].inloc >= fs->total_in)
         continue;

      unsigned loc = fs->inputs[i].inloc;
      for (int j = 0; j < util_last_bit(fs->inputs[i].compmask); j++) {
         uint8_t comploc = loc + j;
         varmask[comploc / 32] |= 1 << (comploc % 32);
      }
   }

   tu_cs_emit_regs(
      cs, VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 0, .dword = ~varmask[0]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 1, .dword = ~varmask[1]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 2, .dword = ~varmask[2]),
      VPC_VARYING_LM_TRANSFER_CNTL_DISABLE(CHIP, 3, .dword = ~varmask[3]));

   unsigned primid_loc = ir3_find_input_loc(fs, VARYING_SLOT_PRIMITIVE_ID);
   unsigned viewid_loc = ir3_find_input_loc(fs, VARYING_SLOT_VIEW_INDEX);

   unsigned num_nonpos_var = fs->total_in;
   if (FD_QUIRK(cs->device->physical_device->info, QCTDD08049535_numnonposvar_alignment) &&
       (DIV_ROUND_UP(num_nonpos_var, 4) & 1))
      num_nonpos_var += 4;

   tu_cs_emit_regs(
      cs,
      VPC_PS_CNTL(CHIP, .numnonposvar = num_nonpos_var, .primidloc = primid_loc,
                  .varying = fs && fs->total_in, .viewidloc = viewid_loc));
}

template <chip CHIP>
static void
tu6_emit_fs_outputs(struct tu_cs *cs,
                    const struct ir3_shader_variant *fs)
{
   uint32_t smask_regid, posz_regid, stencilref_regid;

   posz_regid      = ir3_find_output_regid(fs, FRAG_RESULT_DEPTH);
   smask_regid     = ir3_find_output_regid(fs, FRAG_RESULT_SAMPLE_MASK);
   stencilref_regid = ir3_find_output_regid(fs, FRAG_RESULT_STENCIL);

   int output_reg_count = 0;
   uint32_t fragdata_regid[8];
   uint32_t fragdata_aliased_components = 0;

   assert(!fs->color0_mrt);
   for (uint32_t i = 0; i < ARRAY_SIZE(fragdata_regid); i++) {
      int output_idx =
         ir3_find_output(fs, static_cast<gl_varying_slot>(FRAG_RESULT_DATA0 + i));

      if (output_idx < 0) {
         fragdata_regid[i] = INVALID_REG;
         continue;
      }

      const struct ir3_shader_output *fragdata = &fs->outputs[output_idx];
      fragdata_regid[i] = ir3_get_output_regid(fragdata);

      if (VALIDREG(fragdata_regid[i]) || fragdata->aliased_components) {
         /* An invalid reg is only allowed if all components are aliased. */
         assert(VALIDREG(fragdata_regid[i] ||
                         fragdata->aliased_components == 0xf));

         output_reg_count = i + 1;
         fragdata_aliased_components |= fragdata->aliased_components
                                        << (i * 4);
      }
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_OUTPUT_CNTL, 1);
   tu_cs_emit(cs, A6XX_SP_PS_OUTPUT_CNTL_DEPTH_REGID(posz_regid) |
                  A6XX_SP_PS_OUTPUT_CNTL_SAMPMASK_REGID(smask_regid) |
                  A6XX_SP_PS_OUTPUT_CNTL_STENCILREF_REGID(stencilref_regid) |
                  COND(fs->dual_src_blend, A6XX_SP_PS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE));

   /* There is no point in having component enabled which is not written
    * by the shader. Per VK spec it is an UB, however a few apps depend on
    * attachment not being changed if FS doesn't have corresponding output.
    */
   uint32_t fs_render_components = 0;

   if (output_reg_count > 0)
      tu_cs_emit_pkt4(cs, REG_A6XX_SP_PS_OUTPUT_REG(0), output_reg_count);
   for (uint32_t i = 0; i < output_reg_count; i++) {
      tu_cs_emit(cs, A6XX_SP_PS_OUTPUT_REG_REGID(fragdata_regid[i]) |
                     (COND(fragdata_regid[i] & HALF_REG_ID,
                           A6XX_SP_PS_OUTPUT_REG_HALF_PRECISION)));

      if (VALIDREG(fragdata_regid[i]) ||
                   (fragdata_aliased_components & (0xf << (i * 4)))) {
         fs_render_components |= 0xf << (i * 4);
      }
   }

   tu_cs_emit_regs(cs,
                   A6XX_SP_PS_OUTPUT_MASK(.dword = fs_render_components));

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(
         cs,
         SP_PS_OUTPUT_CONST_CNTL(CHIP,
               .enabled = fragdata_aliased_components != 0),
         SP_PS_OUTPUT_CONST_MASK(CHIP, .dword = fragdata_aliased_components));
   } else {
      assert(fragdata_aliased_components == 0);
   }

   tu_cs_emit_pkt4(cs, REG_A6XX_RB_PS_OUTPUT_CNTL, 1);
   tu_cs_emit(cs, COND(fs->writes_pos, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_Z) |
                  COND(fs->writes_smask, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_SAMPMASK) |
                  COND(fs->writes_stencilref, A6XX_RB_PS_OUTPUT_CNTL_FRAG_WRITES_STENCILREF) |
                  COND(fs->dual_src_blend, A6XX_RB_PS_OUTPUT_CNTL_DUAL_COLOR_IN_ENABLE));

   tu_cs_emit_regs(cs,
                   A6XX_RB_PS_OUTPUT_MASK(.dword = fs_render_components));
}

template <chip CHIP>
void
tu6_emit_vs(struct tu_cs *cs,
            const struct ir3_shader_variant *vs,
            uint32_t view_mask)
{
   bool multi_pos_output = vs->multi_pos_output;

   uint32_t multiview_views = util_logbase2(view_mask) + 1;
   struct fd_reg_pair multiview_cntl = PC_STEREO_RENDERING_CNTL(CHIP,
      .enable = view_mask,
      .disablemultipos = !multi_pos_output,
      .views = multiview_views,
   );

   /* Copy what the blob does here. This will emit an extra 0x3f
    * CP_EVENT_WRITE when multiview is disabled. I'm not exactly sure what
    * this is working around yet.
    */
   if (cs->device->physical_device->info->props.has_cp_reg_write) {
      tu_cs_emit_pkt7(cs, CP_REG_WRITE, 3);
      tu_cs_emit(cs, CP_REG_WRITE_0_TRACKER(UNK_EVENT_WRITE));
      tu_cs_emit(cs, multiview_cntl.reg);
   } else {
      tu_cs_emit_pkt4(cs, multiview_cntl.reg, 1);
   }
   tu_cs_emit(cs, multiview_cntl.value);

   tu_cs_emit_regs(cs, A6XX_VFD_STEREO_RENDERING_CNTL(
      .enable = view_mask,
      .disablemultipos = !multi_pos_output,
      .views = multiview_views,
   ));

   if (view_mask &&
       cs->device->physical_device->info->props.supports_multiview_mask) {
      tu_cs_emit_regs(cs, PC_STEREO_RENDERING_VIEWMASK(CHIP, view_mask));
   }

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(cs, VPC_STEREO_RENDERING_CNTL(CHIP,
         .enable = view_mask,
         .disablemultipos = !multi_pos_output,
         .views = multiview_views,
      ));

      tu_cs_emit_regs(cs, VPC_STEREO_RENDERING_VIEWMASK(CHIP, view_mask));
   }

   tu6_emit_vfd_dest<CHIP>(cs, vs);

   const uint32_t vertexid_regid =
         ir3_find_sysval_regid(vs, SYSTEM_VALUE_VERTEX_ID);
   const uint32_t instanceid_regid =
         ir3_find_sysval_regid(vs, SYSTEM_VALUE_INSTANCE_ID);

   /* Note: we currently don't support multiview with tess or GS. If we did,
    * and the HW actually works, then we'd have to somehow share this across
    * stages. Note that the blob doesn't support this either.
    */
   const uint32_t viewid_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_VIEW_INDEX);

   const uint32_t vs_primitiveid_regid =
      ir3_find_sysval_regid(vs, SYSTEM_VALUE_PRIMITIVE_ID);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_1, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_1_REGID4VTX(vertexid_regid) |
                  A6XX_VFD_CNTL_1_REGID4INST(instanceid_regid) |
                  A6XX_VFD_CNTL_1_REGID4PRIMID(vs_primitiveid_regid) |
                  A6XX_VFD_CNTL_1_REGID4VIEWID(viewid_regid));
}
TU_GENX(tu6_emit_vs);

template <chip CHIP>
void
tu6_emit_hs(struct tu_cs *cs,
            const struct ir3_shader_variant *hs)
{
   const uint32_t hs_rel_patch_regid =
         ir3_find_sysval_regid(hs, SYSTEM_VALUE_REL_PATCH_ID_IR3);
   const uint32_t hs_invocation_regid =
         ir3_find_sysval_regid(hs, SYSTEM_VALUE_TCS_HEADER_IR3);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_2, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_2_REGID_HSRELPATCHID(hs_rel_patch_regid) |
                  A6XX_VFD_CNTL_2_REGID_INVOCATIONID(hs_invocation_regid));
}
TU_GENX(tu6_emit_hs);

template <chip CHIP>
void
tu6_emit_ds(struct tu_cs *cs,
            const struct ir3_shader_variant *ds)
{
   const uint32_t ds_rel_patch_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_REL_PATCH_ID_IR3);
   const uint32_t tess_coord_x_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_TESS_COORD);
   const uint32_t tess_coord_y_regid = VALIDREG(tess_coord_x_regid) ?
         tess_coord_x_regid + 1 :
         regid(63, 0);
   const uint32_t ds_primitiveid_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_PRIMITIVE_ID);
   const uint32_t viewid_regid =
         ir3_find_sysval_regid(ds, SYSTEM_VALUE_VIEW_INDEX);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_3, 2);
   tu_cs_emit(cs, A6XX_VFD_CNTL_3_REGID_DSRELPATCHID(ds_rel_patch_regid) |
                  A6XX_VFD_CNTL_3_REGID_TESSX(tess_coord_x_regid) |
                  A6XX_VFD_CNTL_3_REGID_TESSY(tess_coord_y_regid) |
                  A6XX_VFD_CNTL_3_REGID_DSPRIMID(ds_primitiveid_regid));
   tu_cs_emit(cs, A6XX_VFD_CNTL_4_REGID_DSVIEWID(viewid_regid)); /* VFD_CNTL_4 */
}
TU_GENX(tu6_emit_ds);

static enum a6xx_tess_output
primitive_to_tess(enum mesa_prim primitive) {
   switch (primitive) {
   case MESA_PRIM_POINTS:
      return TESS_POINTS;
   case MESA_PRIM_LINE_STRIP:
      return TESS_LINES;
   case MESA_PRIM_TRIANGLE_STRIP:
      return TESS_CW_TRIS;
   default:
      UNREACHABLE("");
   }
}

template <chip CHIP>
void
tu6_emit_gs(struct tu_cs *cs,
            const struct ir3_shader_variant *gs)
{
   const uint32_t gsheader_regid =
         ir3_find_sysval_regid(gs, SYSTEM_VALUE_GS_HEADER_IR3);
   const uint32_t viewid_regid =
         ir3_find_sysval_regid(gs, SYSTEM_VALUE_VIEW_INDEX);

   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_5, 1);
   tu_cs_emit(cs, A6XX_VFD_CNTL_5_REGID_GSHEADER(gsheader_regid) |
                  A6XX_VFD_CNTL_5_REGID_GSVIEWID(viewid_regid));

   if (gs) {
      uint32_t vertices_out, invocations;

      vertices_out = gs->gs.vertices_out - 1;
      enum a6xx_tess_output output = primitive_to_tess(static_cast<enum mesa_prim>(gs->gs.output_primitive));
      invocations = gs->gs.invocations - 1;

      uint32_t primitive_cntl =
         PC_GS_PARAM_0(CHIP, .gs_vertices_out = vertices_out,
                                  .gs_invocations = invocations,
                                  .gs_output = output,).value;

      tu_cs_emit_regs(cs, PC_GS_PARAM_0(CHIP, .dword = primitive_cntl));

      if (CHIP >= A7XX) {
         tu_cs_emit_regs(cs, VPC_GS_PARAM_0(CHIP, .dword = primitive_cntl));
      } else {
         tu_cs_emit_regs(cs, VPC_GS_PARAM(CHIP, .dword = 0xff));
      }
   }
}
TU_GENX(tu6_emit_gs);

template <chip CHIP>
void
tu6_emit_fs(struct tu_cs *cs,
            const struct ir3_shader_variant *fs)
{
   tu_cs_emit_pkt4(cs, REG_A6XX_VFD_CNTL_6, 1);
   tu_cs_emit(cs, COND(fs && fs->reads_primid, A6XX_VFD_CNTL_6_PRIMID4PSEN));

   tu_cs_emit_regs(cs, PC_PS_CNTL(CHIP, .primitiveiden = fs && fs->reads_primid));

   if (CHIP >= A7XX) {
      tu_cs_emit_regs(cs, GRAS_MODE_CNTL(CHIP, 0x2));
   }

   if (fs) {
      tu6_emit_fs_inputs<CHIP>(cs, fs);
      tu6_emit_fs_outputs<CHIP>(cs, fs);
   } else {
      /* TODO: check if these can be skipped if fs is disabled */
      struct ir3_shader_variant dummy_variant = {};
      tu6_emit_fs_inputs<CHIP>(cs, &dummy_variant);
      tu6_emit_fs_outputs<CHIP>(cs, &dummy_variant);
   }
}
TU_GENX(tu6_emit_fs);

template <chip CHIP>
static void
tu6_emit_variant(struct tu_cs *cs,
                 mesa_shader_stage stage,
                 const struct ir3_shader_variant *xs,
                 struct tu_pvtmem_config *pvtmem_config,
                 uint32_t view_mask,
                 uint64_t binary_iova)
{
   if (stage == MESA_SHADER_COMPUTE) {
      tu6_emit_cs_config<CHIP>(cs, xs, pvtmem_config, binary_iova);
      return;
   }

   with_crb(cs) {
      tu6_emit_xs<CHIP>(crb, cs->device, stage, xs, pvtmem_config, binary_iova);
   }

   switch (stage) {
   case MESA_SHADER_VERTEX:
      tu6_emit_vs<CHIP>(cs, xs, view_mask);
      break;
   case MESA_SHADER_TESS_CTRL:
      tu6_emit_hs<CHIP>(cs, xs);
      break;
   case MESA_SHADER_TESS_EVAL:
      tu6_emit_ds<CHIP>(cs, xs);
      break;
   case MESA_SHADER_GEOMETRY:
      tu6_emit_gs<CHIP>(cs, xs);
      break;
   case MESA_SHADER_FRAGMENT:
      tu6_emit_fs<CHIP>(cs, xs);
      break;
   default:
      UNREACHABLE("unknown shader stage");
   }

   tu6_emit_xs_constants(cs, stage, xs, binary_iova);
}

static VkResult
tu_setup_pvtmem(struct tu_device *dev,
                struct tu_shader *shader,
                struct tu_pvtmem_config *config,
                uint32_t pvtmem_bytes,
                bool per_wave)
{
   if (!pvtmem_bytes) {
      memset(config, 0, sizeof(*config));
      return VK_SUCCESS;
   }

   /* There is a substantial memory footprint from private memory BOs being
    * allocated on a per-pipeline basis and it isn't required as the same
    * BO can be utilized by multiple pipelines as long as they have the
    * private memory layout (sizes and per-wave/per-fiber) to avoid being
    * overwritten by other active pipelines using the same BO with differing
    * private memory layouts resulting memory corruption.
    *
    * To avoid this, we create private memory BOs on a per-device level with
    * an associated private memory layout then dynamically grow them when
    * needed and reuse them across pipelines. Growth is done in terms of
    * powers of two so that we can avoid frequent reallocation of the
    * private memory BOs.
    */

   struct tu_pvtmem_bo *pvtmem_bo =
      per_wave ? &dev->wave_pvtmem_bo : &dev->fiber_pvtmem_bo;
   mtx_lock(&pvtmem_bo->mtx);

   if (pvtmem_bo->per_fiber_size < pvtmem_bytes) {
      if (pvtmem_bo->bo)
         tu_bo_finish(dev, pvtmem_bo->bo);

      pvtmem_bo->per_fiber_size =
         util_next_power_of_two(align(pvtmem_bytes, 512));
      pvtmem_bo->per_sp_size =
         align(pvtmem_bo->per_fiber_size *
                  dev->physical_device->info->fibers_per_sp,
               1 << 12);
      if (per_wave && FD_QUIRK(dev->physical_device->info, QCTDD10982019_double_pvtmem_size))
         pvtmem_bo->per_sp_size *= 2;
      uint32_t total_size =
         dev->physical_device->info->num_sp_cores * pvtmem_bo->per_sp_size;

      VkResult result = tu_bo_init_new(dev, NULL, &pvtmem_bo->bo, total_size,
                                       TU_BO_ALLOC_INTERNAL_RESOURCE, "pvtmem");
      if (result != VK_SUCCESS) {
         mtx_unlock(&pvtmem_bo->mtx);
         return result;
      }
   }

   config->per_wave = per_wave;
   config->per_fiber_size = pvtmem_bo->per_fiber_size;
   config->per_sp_size = pvtmem_bo->per_sp_size;

   shader->pvtmem_bo = tu_bo_get_ref(pvtmem_bo->bo);
   config->iova = shader->pvtmem_bo->iova;

   mtx_unlock(&pvtmem_bo->mtx);

   return VK_SUCCESS;
}

static uint64_t
tu_upload_variant(struct tu_cs *cs,
                  const struct ir3_shader_variant *variant)
{
   struct tu_cs_memory memory;

   if (!variant)
      return 0;

   /* this expects to get enough alignment because shaders are allocated first
    * and total size is always aligned correctly
    * note: an assert in tu6_emit_xs_config validates the alignment
    */
   if (tu_cs_alloc(cs, variant->info.size / 4, 1, &memory) != VK_SUCCESS)
      return 0;

   memcpy(memory.map, variant->bin, variant->info.size);
   return memory.iova;
}

static VkResult
tu_upload_shader(struct tu_device *dev,
                 struct tu_shader *shader)
{
   const struct ir3_shader_variant *v = shader->variant;
   const struct ir3_shader_variant *binning = v ? v->binning : NULL;
   const struct ir3_shader_variant *safe_const = shader->safe_const_variant;
   const struct ir3_shader_variant *safe_const_binning =
      safe_const && v->type == MESA_SHADER_VERTEX ? safe_const->binning : NULL;

   if (v->type == MESA_SHADER_VERTEX && v->stream_output.num_outputs != 0) {
      binning = v;
      safe_const_binning = safe_const;
   }

   uint32_t size = 0;
   if (v->type == MESA_SHADER_VERTEX)
      size += TU6_EMIT_VFD_DEST_MAX_DWORDS;

   const unsigned xs_size = 128;
   const unsigned vpc_size = 64 + (v->stream_output.num_outputs != 0 ? 256 : 0);

   for (auto& variant : {v, binning, safe_const, safe_const_binning}) {
      if (variant) {
         size += xs_size + tu_xs_get_additional_cs_size_dwords(variant);
         size += variant->info.size / 4;
      }
   }

   /* We emit an empty VPC including streamout state in the binning draw state */
   if (binning || v->type == MESA_SHADER_GEOMETRY) {
      size += vpc_size;
      if (safe_const)
         size += vpc_size;
   }

   mtx_lock(&dev->pipeline_mutex);
   VkResult result = tu_suballoc_bo_alloc(&shader->bo, &dev->pipeline_suballoc,
                                          size * 4, 128);
   mtx_unlock(&dev->pipeline_mutex);

   if (result != VK_SUCCESS)
      return result;

   uint32_t pvtmem_size = v->pvtmem_size;
   bool per_wave = v->pvtmem_per_wave;

   /* Shader stages that don't expose private memory are not expected to benefit
    * as much from per-wave layout.
    */
   if ((v->type == MESA_SHADER_COMPUTE) && !per_wave)
      perf_debug(dev, "falling back to per-fiber pvtmem layout");

   if (v->binning) {
      pvtmem_size = MAX2(pvtmem_size, shader->variant->binning->pvtmem_size);
      if (!shader->variant->binning->pvtmem_per_wave)
         per_wave = false;
   }

   if (shader->safe_const_variant) {
      pvtmem_size = MAX2(pvtmem_size, shader->safe_const_variant->pvtmem_size);
      if (!shader->safe_const_variant->pvtmem_per_wave)
         per_wave = false;

      if (shader->safe_const_variant->binning) {
         pvtmem_size = MAX2(pvtmem_size, shader->safe_const_variant->binning->pvtmem_size);
         if (!shader->safe_const_variant->binning->pvtmem_per_wave)
            per_wave = false;
      }
   }

   struct tu_pvtmem_config pvtmem_config;

   result = tu_setup_pvtmem(dev, shader, &pvtmem_config, pvtmem_size, per_wave);
   if (result != VK_SUCCESS) {
      mtx_lock(&dev->pipeline_mutex);
      tu_suballoc_bo_free(&dev->pipeline_suballoc, &shader->bo);
      mtx_unlock(&dev->pipeline_mutex);
      return result;
   }

   TU_RMV(cmd_buffer_suballoc_bo_create, dev, &shader->bo);
   tu_cs_init_suballoc(&shader->cs, dev, &shader->bo);

   uint64_t iova = tu_upload_variant(&shader->cs, v);
   uint64_t binning_iova = tu_upload_variant(&shader->cs, binning);
   uint64_t safe_const_iova = tu_upload_variant(&shader->cs, safe_const);
   uint64_t safe_const_binning_iova = tu_upload_variant(&shader->cs, safe_const_binning);

   struct tu_cs sub_cs;
   tu_cs_begin_sub_stream(&shader->cs, xs_size +
                          tu_xs_get_additional_cs_size_dwords(v), &sub_cs);
   /* For SW multiview (no HW multiview), pass view_mask=0 to avoid enabling
    * the HW stereo rendering registers (PC/VFD_STEREO_RENDERING_CNTL).
    */
   uint32_t hw_view_mask =
      dev->physical_device->info->props.has_hw_multiview
         ? shader->view_mask : 0;

   TU_CALLX(dev, tu6_emit_variant)(
      &sub_cs, shader->variant->type, shader->variant, &pvtmem_config,
      hw_view_mask, iova);
   shader->state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

   if (safe_const) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size +
                             tu_xs_get_additional_cs_size_dwords(safe_const), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, safe_const, &pvtmem_config, hw_view_mask,
         safe_const_iova);
      shader->safe_const_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   if (binning) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size + vpc_size +
                             tu_xs_get_additional_cs_size_dwords(binning), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, binning, &pvtmem_config, hw_view_mask,
         binning_iova);
      /* emit an empty VPC */
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, binning, NULL, NULL, NULL, NULL);
      shader->binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   if (safe_const_binning) {
      tu_cs_begin_sub_stream(&shader->cs, xs_size + vpc_size +
         tu_xs_get_additional_cs_size_dwords(safe_const_binning), &sub_cs);
      TU_CALLX(dev, tu6_emit_variant)(
         &sub_cs, v->type, safe_const_binning, &pvtmem_config, hw_view_mask,
         safe_const_binning_iova);
      /* emit an empty VPC */
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, safe_const_binning, NULL, NULL, NULL, NULL);
      shader->safe_const_binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);
   }

   /* We don't support binning variants for GS, so the same draw state is used
    * when binning and when drawing, but the VPC draw state is not executed
    * when binning so we still need to generate an appropriate VPC config for
    * binning.
    */
   if (v->type == MESA_SHADER_GEOMETRY) {
      tu_cs_begin_sub_stream(&shader->cs, vpc_size, &sub_cs);
      TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, NULL, NULL, NULL, v, NULL);
      shader->binning_state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

      if (safe_const) {
         tu_cs_begin_sub_stream(&shader->cs, vpc_size, &sub_cs);
         TU_CALLX(dev, tu6_emit_vpc)(&sub_cs, NULL, NULL, NULL, safe_const, NULL);
         shader->safe_const_binning_state =
            tu_cs_end_draw_state(&shader->cs, &sub_cs);
      }
   }

   return VK_SUCCESS;
}

static bool
tu_shader_serialize(struct vk_pipeline_cache_object *object,
                    struct blob *blob);

static struct vk_pipeline_cache_object *
tu_shader_deserialize(struct vk_pipeline_cache *cache,
                      const void *key_data,
                      size_t key_size,
                      struct blob_reader *blob);

static void
tu_shader_pipeline_cache_object_destroy(struct vk_device *vk_device,
                                        struct vk_pipeline_cache_object *object)
{
   struct tu_device *device = container_of(vk_device, struct tu_device, vk);
   struct tu_shader *shader =
      container_of(object, struct tu_shader, base);

   vk_pipeline_cache_object_finish(&shader->base);
   tu_shader_destroy(device, shader);
}

const struct vk_pipeline_cache_object_ops tu_shader_ops = {
   .serialize = tu_shader_serialize,
   .deserialize = tu_shader_deserialize,
   .destroy = tu_shader_pipeline_cache_object_destroy,
};

static struct tu_shader *
tu_shader_init(struct tu_device *dev, const void *key_data, size_t key_size)
{
   VK_MULTIALLOC(ma);
   VK_MULTIALLOC_DECL(&ma, struct tu_shader, shader, 1);
   VK_MULTIALLOC_DECL_SIZE(&ma, char, obj_key_data, key_size);

   if (!vk_multialloc_zalloc(&ma, &dev->vk.alloc,
                             VK_SYSTEM_ALLOCATION_SCOPE_DEVICE))
      return NULL;

   if (key_size > 0)
      memcpy(obj_key_data, key_data, key_size);

   vk_pipeline_cache_object_init(&dev->vk, &shader->base,
                                 &tu_shader_ops, obj_key_data, key_size);

   shader->const_state.fdm_ubo.idx = -1;
   shader->const_state.dynamic_offsets_ubo.idx = -1;
   shader->const_state.dynamic_offset_loc = UINT32_MAX;
   shader->const_state.inline_uniforms_ubo.idx = -1;
   shader->const_state.bindless_base_addrs_ubo.idx = -1;

   for (unsigned i = 0; i < MAX_SETS; i++)
      shader->dynamic_descriptor_sizes[i] = -1;

   return shader;
}

template <typename IO>
static void
tu_shader_cache_process_blob(IO &io, struct tu_shader *shader)
{
   io.bytes(&shader->const_state, sizeof(shader->const_state));
   io.bytes(shader->dynamic_descriptor_sizes, sizeof(shader->dynamic_descriptor_sizes));
   io.u32(shader->view_mask);
   io.u8(shader->active_desc_sets);
   io.boolean(shader->per_layer_viewport);

   io.variant(shader->variant);

   uint8_t has_safe_const;
   if constexpr (IO::is_write())
      has_safe_const = shader->safe_const_variant ? 1 : 0;
   io.u8(has_safe_const);
   if (has_safe_const)
      io.variant(shader->safe_const_variant);

   switch (shader->variant->type) {
   case MESA_SHADER_TESS_EVAL:
      io.bytes(&shader->tes, sizeof(shader->tes));
      break;
   case MESA_SHADER_FRAGMENT:
      io.bytes(&shader->fs, sizeof(shader->fs));
      break;
   default:
      break;
   }
}

static bool
tu_shader_serialize(struct vk_pipeline_cache_object *object, struct blob *blob)
{
   struct tu_shader *shader = container_of(object, struct tu_shader, base);

   ir3_blob_write writer { blob };
   tu_shader_cache_process_blob(writer, shader);

   return true;
}

static struct vk_pipeline_cache_object *
tu_shader_deserialize(struct vk_pipeline_cache *cache,
                      const void *key_data,
                      size_t key_size,
                      struct blob_reader *blob)
{
   struct tu_device *dev =
      container_of(cache->base.device, struct tu_device, vk);
   struct tu_shader *shader =
      tu_shader_init(dev, key_data, key_size);

   if (!shader)
      return NULL;

   ir3_blob_read reader { blob, dev->compiler };
   tu_shader_cache_process_blob(reader, shader);

   VkResult result = tu_upload_shader(dev, shader);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return NULL;
   }

   return &shader->base;
}

void
tu_lower_nir(struct tu_device *dev,
             nir_shader *nir,
             const struct tu_shader_key *key,
             const struct ir3_shader_key *ir3_key,
             struct tu_shader_info *info)
{
   const nir_opt_access_options access_options = {
      .is_vulkan = true,
   };
   NIR_PASS(_, nir, nir_opt_access, &access_options);

   bool has_hw_multiview =
      dev->physical_device->info->props.has_hw_multiview;

   if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      const nir_input_attachment_options att_options = {
         .use_ia_coord_intrin = true,
      };
      NIR_PASS(_, nir, nir_lower_input_attachments, &att_options);

      const nir_lower_sysvals_to_varyings_options sysval_options = {
         .point_coord = true,
         .layer_id = true,
         /* The view index varying relies on the fixed-function view-id
          * injection at VPC_PS_CNTL::VIEWIDLOC, which only works on devices
          * with HW multiview.  On devices without it, don't convert
          * load_view_index to a varying here: with a nonzero view mask
          * tu_nir_lower_multiview_sw_fs replaces it with a gl_Layer read,
          * and with a zero view mask tu_nir_lower_view_to_zero folds it to
          * the spec-mandated constant zero (reading the unwritten varying
          * would return garbage, at least on a702).
          */
         .view_index = has_hw_multiview,
      };
      NIR_PASS(_, nir, nir_lower_sysvals_to_varyings, &sysval_options);
   }

   const struct lower_fdm_options fdm_options = {
      .num_views = MAX2(key->multiview_mask ?
                        util_last_bit(key->multiview_mask) :
                        key->max_fdm_layers, 1),
      .adjust_fragcoord = key->fragment_density_map,
      .use_layer = !key->multiview_mask || !has_hw_multiview,
      .adjust_gmem_fragcoord = key->fragment_density_map && key->custom_resolve,
      .gmem_depth_stencil =
         key->dynamic_renderpass && !(key->read_only_input_attachments & 1),
      .gmem_input_attachment =
         key->dynamic_renderpass ?
         ~(key->read_only_input_attachments >> 1) :
         key->unscaled_input_fragcoord,
   };
   NIR_PASS(_, nir, tu_nir_lower_fdm, &fdm_options);

   if (nir->info.stage != MESA_SHADER_FRAGMENT &&
       nir->info.stage != MESA_SHADER_COMPUTE &&
       !key->multiview_mask &&
       key->fdm_per_layer) {
      NIR_PASS(_, nir, tu_nir_lower_layered_fdm, &info->per_layer_viewport);
   }

   /* Note that nir_opt_barrier_modes here breaks tests such as
    * dEQP-VK.memory_model.message_passing.ext.u32.coherent.fence_atomic.atomicwrite.device.payload_local.image.guard_local.buffer.vert
    */

   NIR_PASS(_, nir, nir_opt_acquire_release_barriers, SCOPE_QUEUE_FAMILY);

   /* This needs to happen before multiview lowering which rewrites store
    * instructions of the position variable, so that we can just rewrite one
    * store at the end instead of having to rewrite every store specified by
    * the user.
    */
   ir3_nir_lower_io_vars_to_temporaries(nir);

   bool is_last_stage =
    (nir->info.stage == MESA_SHADER_VERTEX && !ir3_key->has_gs && !ir3_key->tessellation);

   if (nir->info.stage == MESA_SHADER_VERTEX && key->multiview_mask) {
      if (has_hw_multiview) {
         tu_nir_lower_multiview(nir, key->multiview_mask, dev, is_last_stage);
      } else if (is_last_stage) {
         /* SW multiview: the view index is passed as a driver param and
          * each draw is duplicated per-view on the CPU side.  Add a
          * gl_Layer output so the rasterizer targets the right layer.
          */
         tu_nir_lower_multiview_sw_vs(nir);
      }
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key->multiview_mask &&
       !has_hw_multiview) {
      /* SW multiview FS: read the view index from gl_Layer instead of
       * from the HW-provided view index sysval.
       */
      tu_nir_lower_multiview_sw_fs(nir);
   }

   if (nir->info.stage == MESA_SHADER_GEOMETRY)
      nir->info.view_mask = key->multiview_mask;

   if (!key->multiview_mask)
      tu_nir_lower_view_to_zero(nir);

   if (nir->info.stage == MESA_SHADER_FRAGMENT && key->force_sample_interp) {
      nir->info.fs.uses_sample_shading = true;
      nir_foreach_shader_in_variable(var, nir) {
         if (!var->data.centroid)
            var->data.sample = true;
      }
   }

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_vec2_index_32bit_offset);

   NIR_PASS(_, nir, nir_convert_address_format, nir_var_mem_global,
            nir_address_format_64bit_global,
            nir_address_format_64bit_global_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global_32bit_offset);

   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types,
               nir_var_mem_shared, shared_type_info);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);

      static int s_no_zero_shared = -1;
      if (s_no_zero_shared < 0) {
         const char *zv = getenv("TU_CS_NO_ZERO_SHARED");
         s_no_zero_shared = (zv && zv[0] == '1') ? 1 : 0;
      }
      if (!s_no_zero_shared && nir->info.zero_initialize_shared_memory && nir->info.shared_size > 0) {
         const unsigned chunk_size = 16; /* max single store size */
         /* Shared memory is allocated in 1024b chunks in HW, but the zero-init
          * extension only requires us to initialize the memory that the shader
          * is allocated at the API level, and it's up to the user to ensure
          * that accesses are limited to those bounds.
          */
         const unsigned shared_size = align(nir->info.shared_size, chunk_size);
         NIR_PASS(_, nir, nir_zero_initialize_shared_memory, shared_size,
                  chunk_size);
      }

      const struct nir_lower_compute_system_values_options compute_sysval_options = {
         .has_base_workgroup_id = true,
      };
      NIR_PASS(_, nir, nir_lower_compute_system_values,
               &compute_sysval_options);
   }

   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);

  /* Gather information for transform feedback. This should be called after:
    * - nir_split_per_member_structs.
    * - nir_remove_dead_variables with varyings, so that we could align
    *   stream outputs correctly.
    * - nir_assign_io_var_locations - to have valid driver_location
    */
   if (nir->info.stage == MESA_SHADER_VERTEX ||
         nir->info.stage == MESA_SHADER_TESS_EVAL ||
         nir->info.stage == MESA_SHADER_GEOMETRY)
      nir_shader_gather_xfb_info(nir);

   {
      /* Lower push constant and UBO access sizes before lowering IO, because
       * tu_lower_io() turns push constants and inline uniform blocks into
       * const file loads, which can only load whole 32-bit components.
       */
      nir_lower_mem_access_bit_sizes_options options = {
         .callback = ir3_mem_access_size_align,
         .modes = nir_var_mem_push_const | nir_var_mem_ubo,
      };

      NIR_PASS(_, nir, nir_lower_mem_access_bit_sizes, &options);
   }

   ir3_nir_lower_io(nir);

   if (key->emulate_alpha_to_coverage)
      lower_alpha_to_coverage(nir);
}

#include <sys/stat.h>
#include <strings.h>

/* PONS v121 G0: TU_DUMP_MISSING=1 [+ TU_DUMP_NAMES=hash,hash,...].
 * Dump FS/CS whose DXVK name matches a token regardless of the SSA threshold of
 * the TU_DUMP_NIR_DIR dumper below.  Parsed once (thread-safe static init). */
struct pons_g0_names {
   int on;
   unsigned n;
   char tok[64][48];
};

static const struct pons_g0_names &
pons_g0_get(void)
{
   static const struct pons_g0_names s = [] {
      struct pons_g0_names r;
      memset(&r, 0, sizeof(r));
      const char *m = getenv("TU_DUMP_MISSING");
      r.on = (m && m[0] == '1') ? 1 : 0;
      if (!r.on)
         return r;
      const char *l = getenv("TU_DUMP_NAMES");
      if (!l || !l[0])
         l = "e5f27646,449fa9c4,7757ee30,00890be5,94c65c38,b96dbac3,"
             "6189c1f8,a81abd6e,f9a2d63e,9ee611cd,6b5fcec3,4a83507e";
      unsigned j = 0;
      for (const char *p = l;; p++) {
         char c = *p;
         bool sep = (c == ',' || c == ';' || c == ' ' || c == ':' || c == '\0');
         if (!sep && j < sizeof(r.tok[0]) - 1 && r.n < 64) {
            r.tok[r.n][j++] = (c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c;
         } else if (sep && j > 0) {
            r.tok[r.n][j] = '\0';
            r.n++;
            j = 0;
         }
         if (c == '\0' || r.n >= 64)
            break;
      }
      fprintf(stderr, "[TU_DUMP_MISSING] %u name token(s)%s\n", r.n,
              getenv("TU_DUMP_NAMES") ? "" : " (default Post-FX list)");
      return r;
   }();
   return s;
}

static bool
pons_g0_match(const char *name)
{
   const struct pons_g0_names &g = pons_g0_get();
   if (!g.on || !name || !name[0])
      return false;
   const char *dot = strchr(name, '.');
   const char *hex = (dot && dot - name <= 3) ? dot + 1 : name;
   for (unsigned i = 0; i < g.n; i++) {
      const char *t = g.tok[i];
      size_t tl = strlen(t);
      if (strchr(t, '.') ? !strncasecmp(name, t, tl) : !strncasecmp(hex, t, tl))
         return true;
   }
   return false;
}

static const char *
pons_g0_default_dir(void)
{
   static const char *d = [] {
      const char *p = "/data/user/0/io.github.pons/cache/amphora-tmp/nir-dump";
      mkdir("/data/user/0/io.github.pons/cache/amphora-tmp", 0777);
      mkdir(p, 0777);
      return p;
   }();
   return d;
}

/* ==== PONS v122 C1: CAS (0547_cs) -> tonemap (0548_fs) fusion, shader side ====
 * TU_FUSE_CAS=1 safe (fused FS + RGBA16F store), =2 aggressive (no store),
 * =9 G2 check.  Default off: every hook is behind pons_c1_mode() (cached int).
 *
 * Both NIRs are captured right before ir3_finalize_nir (after tu_lower_io and
 * all Turnip/Pons NIR passes: the same point as the G0/.pnir dumps).  The
 * fused FS is the tonemap NIR with its single texel read of the CAS output
 * (PONS v126: at (set, bindless descriptor) found at draw time by the
 * descriptor's base address, since DXVK's merged and GPL independent-sets
 * layouts place it differently; v122 assumed set 1, idx 2) replaced by a
 * clone of the CAS per-pixel slice (value of the first imageStore, pixel
 * (x,y) of the 4 a thread writes) with x,y := f2u32(gl_FragCoord.xy).  The
 * slice keeps the CS op sequence, its 16-bit neighbour arithmetic (so the
 * x-1/y-1 = 0xffff -> -1 border taps are the same OOB txf), the per-instr
 * float-control flags, and reads the CAS input/UBO through bindless set S
 * (pons_c1_set_idx(), bound at draw time to the CAS dispatch's set iova).
 * Compiled through the normal back half of tu_shader_create(). */
#include <mutex>
#include <vector>

static const char PONS_C1_FS[] = "fs.721d287b44e7a761135d568a3467b484";
static const char PONS_C1_CS[] = "cs.596b08bfffe9d98fb5eee1d87e858a49";

static int
pons_c1_env_int(const char *n, int def)
{
   const char *v = getenv(n);
   return (v && v[0]) ? atoi(v) : def;
}

int
pons_c1_mode(void)
{
   static int s = -1;
   if (__builtin_expect(s < 0, 0)) {
      int m = pons_c1_env_int("TU_FUSE_CAS", 0);
      if (m != 1 && m != 2 && m != 9)
         m = 0;
      if (m)
         fprintf(stderr, "[TU_FUSE_CAS] mode=%d (%s)\n", m,
                 m == 1 ? "safe: fused FS + RGBA16F store" :
                 m == 2 ? "aggressive: fused FS, RGBA16F never written" :
                          "G2: original frame + orig/fused scratch compare");
      s = m;
   }
   return s;
}

/* 1 = safe variant (stores u0), 2 = aggressive variant */
int
pons_c1_variant_wanted(void)
{
   int m = pons_c1_mode();
   if (m != 9)
      return m;
   static int g = -1;
   if (g < 0)
      g = pons_c1_env_int("TU_FUSE_CAS_G2_VARIANT", 2) == 1 ? 1 : 2;
   return g;
}

bool
pons_c1_log_on(void)
{
   static int s = -1;
   if (s < 0)
      s = pons_c1_env_int("TU_FUSE_CAS_LOG", 0) ? 1 : 0;
   return s == 1;
}

unsigned
pons_c1_set_idx(struct tu_device *dev)
{
   static int ov = -2;
   if (ov == -2)
      ov = pons_c1_env_int("TU_FUSE_CAS_SET", -1);
   unsigned usable = dev->physical_device->usable_sets;
   if (ov >= 0 && (unsigned) ov < usable)
      return (unsigned) ov;
   return usable - 1;
}

/* DXVK puts its shader name ("fs.<32hex>") into the SPIR-V OpSource file
 * string; nir->info.name comes from there.  Cache objects do not keep the
 * name, so pipeline creation looks at the SPIR-V itself. */
bool
pons_fuse_spirv_has(const VkPipelineShaderStageCreateInfo *si, const char *name)
{
   if (!si)
      return false;
   const void *code = NULL;
   size_t sz = 0;
   VK_FROM_HANDLE(vk_shader_module, mod, si->module);
   if (mod) {
      code = mod->data;
      sz = mod->size;
   } else {
      const VkShaderModuleCreateInfo *mi =
         vk_find_struct_const(si->pNext, SHADER_MODULE_CREATE_INFO);
      if (mi) {
         code = mi->pCode;
         sz = mi->codeSize;
      }
   }
   return code && sz && memmem(code, sz, name, strlen(name) + 1) != NULL;
}

bool
pons_c1_spirv_has(const VkPipelineShaderStageCreateInfo *si, bool cs)
{
   return pons_fuse_spirv_has(si, cs ? PONS_C1_CS : PONS_C1_FS);
}

/* link-time-optimised pipelines get the FS from a library's retained NIR */
bool
pons_c1_nir_is_tonemap(const nir_shader *nir)
{
   return nir && nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.name &&
          !strcmp(nir->info.name, PONS_C1_FS);
}

/* PONS v127: program states of pipelines whose FS was swapped for a fused
 * variant, keyed by (fused FS, the other bound stages); shared by C1 and C2.
 * Callers hold the lock that protects the cache. */
struct pons_fuse_prog_entry {
   struct tu_shader *stages[MESA_SHADER_STAGES]; /* refs held, except FS */
   struct tu_program_state prog;
};

struct pons_fuse_prog_cache {
   bool cs_init;
   struct tu_cs cs;
   unsigned n;
   struct pons_fuse_prog_entry e[8];
};

static const struct tu_program_state *
pons_fuse_prog_lookup(struct tu_device *dev, struct pons_fuse_prog_cache *c,
                      struct tu_shader *fused, struct tu_shader *const *bound,
                      const char **why)
{
   for (unsigned i = 0; i < c->n; i++) {
      struct pons_fuse_prog_entry *e = &c->e[i];
      bool same = e->stages[MESA_SHADER_FRAGMENT] == fused;
      for (unsigned s = 0; same && s < MESA_SHADER_STAGES; s++) {
         if (s != MESA_SHADER_FRAGMENT && e->stages[s] != bound[s])
            same = false;
      }
      if (same)
         return &e->prog;
   }
   if (c->n >= ARRAY_SIZE(c->e)) {
      *why = "fused program cache full";
      return NULL;
   }
   if (!c->cs_init) {
      tu_cs_init(&c->cs, dev, TU_CS_MODE_SUB_STREAM, 4096, "pons_c1_prog");
      c->cs_init = true;
   }
   struct pons_fuse_prog_entry *e = &c->e[c->n];
   memset(e, 0, sizeof(*e));
   struct tu_shader *sh[MESA_SHADER_STAGES];
   for (unsigned s = 0; s < MESA_SHADER_STAGES; s++)
      sh[s] = bound[s];
   sh[MESA_SHADER_FRAGMENT] = fused;
   TU_CALLX(dev, pons_c1_emit_program_state)(&c->cs, &e->prog, sh);
   if (c->cs.status != VK_SUCCESS) {
      *why = "program state emission failed";
      return NULL;
   }
   for (unsigned s = 0; s < MESA_SHADER_STAGES; s++) {
      if (s != MESA_SHADER_FRAGMENT && sh[s]) {
         vk_pipeline_cache_object_ref(&sh[s]->base);
         e->stages[s] = sh[s];
      }
   }
   e->stages[MESA_SHADER_FRAGMENT] = fused;
   c->n++;
   return &e->prog;
}

static void
pons_fuse_prog_cache_finish(struct tu_device *dev, struct pons_fuse_prog_cache *c)
{
   for (unsigned i = 0; i < c->n; i++) {
      for (unsigned s = 0; s < MESA_SHADER_STAGES; s++) {
         if (s != MESA_SHADER_FRAGMENT && c->e[i].stages[s])
            vk_pipeline_cache_object_unref(&dev->vk, &c->e[i].stages[s]->base);
      }
   }
   if (c->cs_init)
      tu_cs_finish(&c->cs);
}

/* PONS v126: one fused FS per (set, bindless descriptor) of the CAS output
 * and per variant (1 safe, 2 aggressive); a failure is remembered per key. */
struct pons_c1_fused_entry {
   uint8_t set;
   uint8_t variant;
   uint16_t desc;
   struct tu_shader *sh;                  /* ref held; NULL = failed, see why */
   char why[120];
};

struct pons_c1_fs_ext {
   struct tu_device *dev;
   nir_shader *nir;                       /* post-lowering tonemap NIR */
   struct tu_shader_key key;
   struct ir3_shader_key ir3_key;
   struct ir3_shader_nir_options nir_options;
   struct ir3_const_allocations const_allocs;
   /* tu_shader fields filled before the back half of tu_shader_create() */
   struct tu_const_state const_state;
   int dynamic_descriptor_sizes[MAX_SETS];
   uint8_t active_desc_sets;
   bool per_layer_viewport;
   char fs_snap[sizeof(((struct tu_shader *) 0)->fs)];
   /* layout the FS was compiled with: set count, mask of NULL set layouts */
   uint8_t lay_nsets, lay_holes;
   unsigned nfused;
   struct pons_c1_fused_entry fused[8];
   struct pons_fuse_prog_cache progs;   /* PONS v127: shared with C2 */
};

static struct {
   std::mutex mtx;
   nir_shader *cas;                       /* post-lowering CAS NIR */
   std::vector<struct pons_c1_fs_ext *> exts;
} s_c1;

bool
pons_c1_need_compile_fs(const struct tu_shader *fs)
{
   return fs && !__atomic_load_n(&fs->pons_c1, __ATOMIC_ACQUIRE);
}

bool
pons_c1_need_compile_cs(void)
{
   std::lock_guard<std::mutex> g(s_c1.mtx);
   return s_c1.cas == NULL;
}

struct pons_c1_walk {
   std::vector<nir_instr *> work;
   nir_def *sx, *sy;
};

static bool
pons_c1_push_src(nir_src *src, void *data)
{
   struct pons_c1_walk *w = (struct pons_c1_walk *) data;
   if (src->ssa != w->sx && src->ssa != w->sy)
      w->work.push_back(nir_def_instr(src->ssa));
   return true;
}

/* Backward slice of root, stopping at the pixel coordinate defs. */
static bool
pons_c1_slice(nir_instr *root, nir_def *sx, nir_def *sy, struct set *slice,
              char *why, size_t wl)
{
   struct pons_c1_walk w;
   w.sx = sx;
   w.sy = sy;
   w.work.push_back(root);
   while (!w.work.empty()) {
      nir_instr *in = w.work.back();
      w.work.pop_back();
      if (_mesa_set_search(slice, in))
         continue;
      switch (in->type) {
      case nir_instr_type_alu:
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         break;
      case nir_instr_type_tex:
         if (nir_instr_as_tex(in)->op != nir_texop_txf) {
            snprintf(why, wl, "CAS slice has tex op %d", (int) nir_instr_as_tex(in)->op);
            return false;
         }
         break;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_op op = nir_instr_as_intrinsic(in)->intrinsic;
         if (op != nir_intrinsic_bindless_resource_ir3 &&
             op != nir_intrinsic_load_ubo &&
             op != nir_intrinsic_bindless_image_store) {
            snprintf(why, wl, "CAS slice depends on %s", nir_intrinsic_infos[op].name);
            return false;
         }
         break;
      }
      default:
         snprintf(why, wl, "CAS slice has instr type %d", (int) in->type);
         return false;
      }
      _mesa_set_add(slice, in);
      nir_foreach_src(in, pons_c1_push_src, &w);
   }
   return true;
}

/* PONS v126: tex ops that only read the descriptor, never texels */
static bool
pons_c1_tex_reads_texels(const nir_tex_instr *t)
{
   switch (t->op) {
   case nir_texop_txs:
   case nir_texop_lod:
   case nir_texop_query_levels:
   case nir_texop_texture_samples:
   case nir_texop_lod_bias:
      return false;
   default:
      return true;
   }
}

static bool
pons_c1_splice(nir_shader *fs, const nir_shader *cas, int variant,
               unsigned set_idx, unsigned tex_set, unsigned tex_desc,
               bool fc_or, char *why, size_t wl)
{
   nir_function_impl *ci = nir_shader_get_entrypoint((nir_shader *) cas);
   nir_function_impl *fi = nir_shader_get_entrypoint(fs);
   if (!ci || !fi) {
      snprintf(why, wl, "no entrypoint");
      return false;
   }
   nir_block *cb = nir_start_block(ci);
   if (cb != nir_impl_last_block(ci)) {
      snprintf(why, wl, "CAS NIR has control flow");
      return false;
   }

   nir_intrinsic_instr *st = NULL;
   nir_foreach_instr(in, cb) {
      if (in->type == nir_instr_type_intrinsic &&
          nir_instr_as_intrinsic(in)->intrinsic == nir_intrinsic_bindless_image_store) {
         st = nir_instr_as_intrinsic(in);
         break;
      }
   }
   if (!st || st->src[1].ssa->num_components < 2 ||
       st->src[3].ssa->num_components != 4 || st->src[3].ssa->bit_size != 32) {
      snprintf(why, wl, "CAS imageStore not found / unexpected shape");
      return false;
   }
   nir_scalar cx = nir_scalar_chase_movs(nir_get_scalar(st->src[1].ssa, 0));
   nir_scalar cy = nir_scalar_chase_movs(nir_get_scalar(st->src[1].ssa, 1));
   if (cx.def->num_components != 1 || cy.def->num_components != 1 ||
       cx.def->bit_size != 32 || cy.def->bit_size != 32 || cx.def == cy.def) {
      snprintf(why, wl, "CAS store coordinate is not two scalar u32 defs");
      return false;
   }

   /* PONS v126: the tonemap's only texel read from (tex_set, tex_desc), the
    * descriptor that holds the CAS RGBA16F output in this layout (found at
    * draw time by its base address).  Every texel read must use a bindless
    * handle, with a constant index inside tex_set, so that no other read can
    * reach that descriptor; the FS must not use bindless set S itself. */
   nir_tex_instr *txl = NULL;
   unsigned ntxl = 0;
   nir_foreach_block(blk, fi) {
      nir_foreach_instr(in, blk) {
         if (in->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *r = nir_instr_as_intrinsic(in);
            if (r->intrinsic == nir_intrinsic_bindless_resource_ir3 &&
                nir_intrinsic_desc_set(r) == set_idx) {
               snprintf(why, wl, "tonemap already uses bindless set S=%u", set_idx);
               return false;
            }
            continue;
         }
         if (in->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t = nir_instr_as_tex(in);
         if (!pons_c1_tex_reads_texels(t))
            continue;
         int hi = nir_tex_instr_src_index(t, nir_tex_src_texture_handle);
         nir_instr *hin = hi >= 0 ? nir_def_instr(t->src[hi].src.ssa) : NULL;
         nir_intrinsic_instr *r = (hin && hin->type == nir_instr_type_intrinsic) ?
                                  nir_instr_as_intrinsic(hin) : NULL;
         if (!r || r->intrinsic != nir_intrinsic_bindless_resource_ir3) {
            snprintf(why, wl, "tonemap: texel read (op %d) without a bindless handle",
                     (int) t->op);
            return false;
         }
         if (nir_intrinsic_desc_set(r) != tex_set)
            continue;
         if (!nir_src_is_const(r->src[0])) {
            snprintf(why, wl, "tonemap: dynamic descriptor index into set %u", tex_set);
            return false;
         }
         if (nir_src_as_uint(r->src[0]) != tex_desc)
            continue;
         txl = t;
         ntxl++;
      }
   }
   if (ntxl != 1) {
      snprintf(why, wl, "tonemap: %u texel reads of (set %u, desc %u), expected 1",
               ntxl, tex_set, tex_desc);
      return false;
   }
   if ((txl->op != nir_texop_txl && txl->op != nir_texop_tex) || txl->is_shadow ||
       nir_alu_type_get_base_type(txl->dest_type) != nir_type_float ||
       nir_tex_instr_src_index(txl, nir_tex_src_offset) >= 0 ||
       txl->def.num_components > 4 ||
       (txl->def.bit_size != 32 && txl->def.bit_size != 16)) {
      snprintf(why, wl, "tonemap: read of (set %u, desc %u) is op %d shadow=%d "
               "offset=%d %ux%u bit, not a plain float txl/tex", tex_set, tex_desc,
               (int) txl->op, txl->is_shadow ? 1 : 0,
               nir_tex_instr_src_index(txl, nir_tex_src_offset) >= 0 ? 1 : 0,
               (unsigned) txl->def.num_components, (unsigned) txl->def.bit_size);
      return false;
   }

   struct set *slice = _mesa_pointer_set_create(NULL);
   nir_instr *root = variant == 1 ? &st->instr : nir_def_instr(st->src[3].ssa);
   if (!pons_c1_slice(root, cx.def, cy.def, slice, why, wl)) {
      _mesa_set_destroy(slice, NULL);
      return false;
   }

   nir_builder b = nir_builder_at(nir_before_instr(&txl->instr));
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *px = nir_f2u32(&b, nir_channel(&b, fc, 0));
   nir_def *py = nir_f2u32(&b, nir_channel(&b, fc, 1));

   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   _mesa_hash_table_insert(remap, cx.def, px);
   _mesa_hash_table_insert(remap, cy.def, py);

   /* f2f16 in the CS follows its RTE_FP16 execution mode; keep that rounding
    * per instruction instead of changing the whole FS's float controls. */
   const uint32_t rte16 = FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP16;
   bool to_rtne = !fc_or &&
                  (cas->info.float_controls_execution_mode & rte16) &&
                  !(fs->info.float_controls_execution_mode & rte16);
   unsigned ncl = 0;
   nir_foreach_instr(in, cb) {
      if (!_mesa_set_search(slice, in))
         continue;
      nir_instr *ni = nir_instr_clone_deep(fs, in, remap);
      if (ni->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(ni);
         if (ii->intrinsic == nir_intrinsic_bindless_resource_ir3)
            nir_intrinsic_set_desc_set(ii, set_idx);
      } else if (ni->type == nir_instr_type_alu && to_rtne) {
         nir_alu_instr *a = nir_instr_as_alu(ni);
         if (a->op == nir_op_f2f16)
            a->op = nir_op_f2f16_rtne;
      }
      nir_builder_instr_insert(&b, ni);
      ncl++;
   }

   struct hash_entry *he = _mesa_hash_table_search(remap, st->src[3].ssa);
   if (!he) {
      snprintf(why, wl, "CAS value not cloned");
      _mesa_hash_table_destroy(remap, NULL);
      _mesa_set_destroy(slice, NULL);
      return false;
   }
   nir_def *val = (nir_def *) he->data;
   /* RGBA16F texel = (r,g,b,0) exactly as stored by the CS */
   nir_def *rep = nir_channels(&b, val, nir_component_mask(txl->def.num_components));
   if (txl->def.bit_size == 16)
      rep = nir_f2f16(&b, rep);
   const bool was_txl = txl->op == nir_texop_txl;
   nir_def_rewrite_uses(&txl->def, rep);
   nir_instr_remove(&txl->instr);

   if (variant == 1)
      fs->info.writes_memory = true;
   if (fc_or) {
      fs->info.float_controls_execution_mode |=
         cas->info.float_controls_execution_mode &
         (FLOAT_CONTROLS_DENORM_PRESERVE_FP16 | FLOAT_CONTROLS_DENORM_FLUSH_TO_ZERO_FP16 |
          FLOAT_CONTROLS_ROUNDING_MODE_RTE_FP16 | FLOAT_CONTROLS_ROUNDING_MODE_RTZ_FP16);
   }
   nir_progress(true, fi, nir_metadata_none);
   NIR_PASS(_, fs, nir_opt_dce);

   _mesa_hash_table_destroy(remap, NULL);
   _mesa_set_destroy(slice, NULL);
   snprintf(why, wl, "ok: %s(set %u, desc %u) <- %u CAS instrs, set=%u, "
            "f2f16->rtne=%d, fc_or=%d", was_txl ? "txl" : "tex", tex_set, tex_desc,
            ncl, set_idx, to_rtne ? 1 : 0, fc_or ? 1 : 0);
   return true;
}

/* PONS v127 C2: optional hook run right after ir3_shader_from_nir (C2 splices
 * at "stage B" there); returning false fails the compile. */
typedef bool (*pons_tail_hook_fn)(struct ir3_shader *ir3, void *data);

static VkResult
pons_tu_shader_create_tail(struct tu_device *dev,
                           struct tu_shader *shader,
                           nir_shader *nir,
                           const struct tu_shader_key *key,
                           const struct ir3_shader_key *ir3_key,
                           struct ir3_shader_nir_options &nir_options,
                           struct ir3_const_allocations &const_allocs,
                           bool executable_info,
                           pons_tail_hook_fn pons_hook = NULL,
                           void *pons_hook_data = NULL);

/* s_c1.mtx held.  PONS v126: returns the fused FS for (tex_set, tex_desc,
 * variant), building it on first use; on failure NULL and *why_out (a
 * failure is remembered per key, so other keys are still tried). */
static struct tu_shader *
pons_c1_build_locked(struct pons_c1_fs_ext *ext, int variant, unsigned tex_set,
                     unsigned tex_desc, const char **why_out)
{
   *why_out = NULL;
   if (variant < 1 || variant > 2 || tex_set >= MAX_SETS || tex_desc > 0xffff) {
      *why_out = "bad fused variant key";
      return NULL;
   }
   for (unsigned i = 0; i < ext->nfused; i++) {
      struct pons_c1_fused_entry *f = &ext->fused[i];
      if (f->set == tex_set && f->desc == tex_desc && f->variant == variant) {
         if (!f->sh)
            *why_out = f->why;
         return f->sh;
      }
   }
   if (!s_c1.cas) {
      *why_out = "CAS CS not compiled in this process yet";
      return NULL;
   }
   if (ext->nfused >= ARRAY_SIZE(ext->fused)) {
      *why_out = "fused variant cache full";
      return NULL;
   }
   struct pons_c1_fused_entry *e = &ext->fused[ext->nfused++];
   memset(e, 0, sizeof(*e));
   e->set = (uint8_t) tex_set;
   e->desc = (uint16_t) tex_desc;
   e->variant = (uint8_t) variant;
   *why_out = e->why;           /* until built */
   struct tu_device *dev = ext->dev;
   unsigned set_idx = pons_c1_set_idx(dev);
   bool fc_or = pons_c1_env_int("TU_FUSE_CAS_FC", 0) == 1;
   nir_shader *n = nir_shader_clone(NULL, ext->nir);
   char why[120] = "";
   if (!pons_c1_splice(n, s_c1.cas, variant, set_idx, tex_set, tex_desc, fc_or,
                       why, sizeof(why))) {
      ralloc_free(n);
      snprintf(e->why, sizeof(e->why), "splice: %s", why);
      fprintf(stderr, "[TU_FUSE_CAS] fused FS variant %d (set %u, desc %u) NOT built: %s\n",
              variant, tex_set, tex_desc, e->why);
      return NULL;
   }
   static const char obj_key[] = "pons-v122-c1-fused-fs";
   struct tu_shader *sh = tu_shader_init(dev, obj_key, sizeof(obj_key));
   if (!sh) {
      ralloc_free(n);
      snprintf(e->why, sizeof(e->why), "out of memory");
      return NULL;
   }
   sh->const_state = ext->const_state;
   memcpy(sh->dynamic_descriptor_sizes, ext->dynamic_descriptor_sizes,
          sizeof(sh->dynamic_descriptor_sizes));
   sh->active_desc_sets = ext->active_desc_sets | (uint8_t) (1u << set_idx);
   sh->per_layer_viewport = ext->per_layer_viewport;
   memcpy(&sh->fs, ext->fs_snap, sizeof(sh->fs));
   struct ir3_shader_nir_options no = ext->nir_options;
   struct ir3_const_allocations ca = ext->const_allocs;
   int64_t t0 = os_time_get_nano();
   /* n is consumed (ir3_shader_destroy frees it) */
   VkResult r = pons_tu_shader_create_tail(dev, sh, n, &ext->key, &ext->ir3_key,
                                           no, ca, false);
   if (r != VK_SUCCESS) {
      snprintf(e->why, sizeof(e->why), "ir3 compile/upload failed (%d)", (int) r);
      fprintf(stderr, "[TU_FUSE_CAS] fused FS variant %d (set %u, desc %u) NOT built: %s\n",
              variant, tex_set, tex_desc, e->why);
      return NULL;
   }
   const struct ir3_info *in = &sh->variant->info;
   fprintf(stderr, "[TU_FUSE_CAS] fused FS variant %d (layout %s nsets=%u) built in "
           "%.1f ms (%s): instrs=%u nops=%u constlen=%u max_reg=%d max_hreg=%d "
           "waves=%d safe_const=%d\n",
           variant, ext->lay_holes ? "independent" : "merged", (unsigned) ext->lay_nsets,
           (os_time_get_nano() - t0) / 1e6, why, in->instrs_count,
           in->nops_count, in->constlen, (int) in->max_reg, (int) in->max_half_reg,
           (int) in->max_waves, sh->safe_const_variant ? 1 : 0);
   e->sh = sh;
   *why_out = NULL;
   return sh;
}

static void
pons_c1_capture(struct tu_device *dev, struct tu_shader *shader, nir_shader *nir,
                const struct tu_shader_key *key, const struct ir3_shader_key *ir3_key,
                const struct ir3_shader_nir_options *nir_options,
                const struct ir3_const_allocations *const_allocs,
                const struct tu_pipeline_layout *layout)
{
   const char *nm = nir->info.name;
   if (!nm)
      return;
   if (nir->info.stage == MESA_SHADER_COMPUTE && !strcmp(nm, PONS_C1_CS)) {
      shader->pons_c1_kind = 1;
      std::lock_guard<std::mutex> g(s_c1.mtx);
      if (s_c1.cas)
         return;
      s_c1.cas = nir_shader_clone(NULL, nir);
      /* PONS v126: fused variants are built at the first armed tonemap draw,
       * once the CAS output's (set, desc) in that FS is known */
      fprintf(stderr, "[TU_FUSE_CAS] captured CAS CS NIR (float_controls=0x%x), "
              "%u tonemap FS captured\n",
              (unsigned) nir->info.float_controls_execution_mode,
              (unsigned) s_c1.exts.size());
      return;
   }
   if (nir->info.stage != MESA_SHADER_FRAGMENT || strcmp(nm, PONS_C1_FS))
      return;
   if (__atomic_load_n(&shader->pons_c1, __ATOMIC_ACQUIRE))
      return;
   struct pons_c1_fs_ext *ext =
      (struct pons_c1_fs_ext *) calloc(1, sizeof(struct pons_c1_fs_ext));
   if (!ext)
      return;
   ext->dev = dev;
   ext->nir = nir_shader_clone(NULL, nir);
   ext->key = *key;
   ext->ir3_key = *ir3_key;
   ext->nir_options = *nir_options;
   ext->const_allocs = *const_allocs;
   ext->const_state = shader->const_state;
   memcpy(ext->dynamic_descriptor_sizes, shader->dynamic_descriptor_sizes,
          sizeof(ext->dynamic_descriptor_sizes));
   ext->active_desc_sets = shader->active_desc_sets;
   ext->per_layer_viewport = shader->per_layer_viewport;
   memcpy(ext->fs_snap, &shader->fs, sizeof(ext->fs_snap));
   /* PONS v126: DXVK compiles this FS with its merged layout and, for GPL
    * fast-linking, with an independent-sets one (NULL set layouts in it) */
   ext->lay_nsets = (uint8_t) layout->num_sets;
   for (unsigned i = 0; i < layout->num_sets; i++) {
      if (!layout->set[i].layout)
         ext->lay_holes |= (uint8_t) (1u << i);
   }
   {
      std::lock_guard<std::mutex> g(s_c1.mtx);
      s_c1.exts.push_back(ext);
   }
   __atomic_store_n(&shader->pons_c1, (void *) ext, __ATOMIC_RELEASE);
   const unsigned S = pons_c1_set_idx(dev);
   fprintf(stderr, "[TU_FUSE_CAS] captured tonemap FS NIR (float_controls=0x%x, "
           "layout %s nsets=%u holes=0x%x%s): fused variant built at the first "
           "armed draw\n",
           (unsigned) nir->info.float_controls_execution_mode,
           ext->lay_holes ? "independent" : "merged", (unsigned) ext->lay_nsets,
           (unsigned) ext->lay_holes,
           layout->num_sets > S ? ", WARNING: layout includes set S" : "");
}

void
pons_c1_ext_free(struct tu_device *dev, void *p)
{
   struct pons_c1_fs_ext *ext = (struct pons_c1_fs_ext *) p;
   if (!ext)
      return;
   {
      std::lock_guard<std::mutex> g(s_c1.mtx);
      for (size_t i = 0; i < s_c1.exts.size(); i++) {
         if (s_c1.exts[i] == ext) {
            s_c1.exts.erase(s_c1.exts.begin() + i);
            break;
         }
      }
   }
   pons_fuse_prog_cache_finish(dev, &ext->progs);
   for (unsigned i = 0; i < ext->nfused; i++) {
      if (ext->fused[i].sh)
         vk_pipeline_cache_object_unref(&dev->vk, &ext->fused[i].sh->base);
   }
   ralloc_free(ext->nir);
   free(ext);
}

void *
pons_c1_detach(struct tu_shader *s)
{
   if (!s)
      return NULL;
   return __atomic_exchange_n(&s->pons_c1, (void *) NULL, __ATOMIC_ACQ_REL);
}

void
pons_c1_attach(struct tu_device *dev, struct tu_shader *s, void *ext)
{
   if (!ext)
      return;
   void *expected = NULL;
   if (!s || !__atomic_compare_exchange_n(&s->pons_c1, &expected, ext, false,
                                          __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
      pons_c1_ext_free(dev, ext);
}

const char *
pons_c1_fs_layout(const struct tu_shader *fs, unsigned *nsets)
{
   const struct pons_c1_fs_ext *ext = fs ?
      (const struct pons_c1_fs_ext *) __atomic_load_n(&fs->pons_c1, __ATOMIC_ACQUIRE) :
      NULL;
   *nsets = ext ? ext->lay_nsets : 0;
   if (!ext)
      return "?";
   return ext->lay_holes ? "independent" : "merged";
}

const struct tu_program_state *
pons_c1_fused_program(struct tu_device *dev, struct tu_shader *fs, int variant,
                      unsigned tex_set, unsigned tex_desc,
                      struct tu_shader *const *bound, struct tu_shader **fused_out,
                      const char **why)
{
   struct pons_c1_fs_ext *ext =
      (struct pons_c1_fs_ext *) __atomic_load_n(&fs->pons_c1, __ATOMIC_ACQUIRE);
   *fused_out = NULL;
   if (!ext || variant < 1 || variant > 2) {
      *why = "tonemap FS has no C1 data";
      return NULL;
   }
   std::lock_guard<std::mutex> g(s_c1.mtx);
   const char *bwhy = NULL;
   struct tu_shader *fused =
      pons_c1_build_locked(ext, variant, tex_set, tex_desc, &bwhy);
   if (!fused) {
      *why = (bwhy && bwhy[0]) ? bwhy : "fused FS variant not built";
      return NULL;
   }
   /* PONS v126: one fused FS per (set, desc, variant); PONS v127: the
    * program-state cache is the one shared with C2 */
   const struct tu_program_state *p =
      pons_fuse_prog_lookup(dev, &ext->progs, fused, bound, why);
   if (p)
      *fused_out = fused;
   return p;
}
/* ==== end PONS v122 C1 (shader side) ==================================== */

/* ==== PONS v127 C2 core (pure NIR; shared verbatim with c2_offline) ====== */
/* Unsigned 11-bit (mant_bits 6: R, G) or 10-bit (mant_bits 5: B) float of the
 * fp32 bits u, as the RB writes a B10G11R11_UFLOAT render target: exponent 5
 * bits, bias 15, no sign.  GL_EXT_packed_float / Vulkan / Mesa f32_to_uf11
 * rules, integer ops only (no float op the compiler could fuse or narrow):
 *   NaN -> NaN (mantissa 1), -Inf and every negative value -> +0,
 *   +Inf -> +Inf, finite values above the maximum -> the maximum (65024 /
 *   64512), otherwise round to nearest even with denormals kept.
 * rb bit0: round toward zero instead; bit1: results with exponent field 0
 * (denormals) flush to +0; bit2: finite overflow -> +Inf instead of the max.
 * Returns the 32-bit pattern (e << M | m). */
static nir_def *
pons_c2_pack_uf(nir_builder *b, nir_def *u, unsigned mant_bits, unsigned rb)
{
   const unsigned M = mant_bits;
   const unsigned s = 23 - M;                     /* fp32 mantissa bits dropped */
   const uint32_t maxp = (30u << M) | ((1u << M) - 1u);
   nir_def *e32 = nir_iand_imm(b, nir_ushr_imm(b, u, 23), 0xff);
   nir_def *m23 = nir_iand_imm(b, u, 0x7fffff);
   nir_def *neg = nir_ine(b, nir_iand_imm(b, u, 0x80000000u), nir_imm_int(b, 0));
   nir_def *exp_ff = nir_ieq(b, e32, nir_imm_int(b, 0xff));
   nir_def *is_nan = nir_iand(b, exp_ff, nir_ine(b, m23, nir_imm_int(b, 0)));

   /* normal results (input >= 2^-14, fp32 exponent >= 113): round the
    * 31-bit magnitude at bit s; the carry walks into the exponent. */
   nir_def *a = nir_iand_imm(b, u, 0x7fffffff);
   nir_def *ar;
   if (rb & 1) {
      ar = nir_ushr_imm(b, a, s);
   } else {
      nir_def *odd = nir_iand_imm(b, nir_ushr_imm(b, a, s), 1);
      ar = nir_ushr_imm(b, nir_iadd(b, nir_iadd_imm(b, a, (1u << (s - 1)) - 1u), odd), s);
   }
   nir_def *pn = nir_iadd_imm(b, ar, (uint64_t) (uint32_t) -(int32_t) (112u << M));
   nir_def *ovf = nir_ult(b, nir_imm_int(b, maxp), pn);
   pn = nir_bcsel(b, ovf, nir_imm_int(b, (rb & 4) ? (31u << M) : maxp), pn);

   /* denormal results (input < 2^-14): m = round(x * 2^(14+M)) =
    * round(sig >> (136 - M - e32)); a shift of 25 or more always gives 0
    * (sig < 2^24), so the shift is clamped to 25.  m == 2^M is the smallest
    * normal (1 << M), which is the right pattern as is. */
   nir_def *sig = nir_ior_imm(b, m23, 0x800000);
   nir_def *sh = nir_umin(b, nir_isub(b, nir_imm_int(b, 136 - M), e32), nir_imm_int(b, 25));
   nir_def *md = nir_ushr(b, sig, sh);
   if (!(rb & 1)) {
      nir_def *one = nir_imm_int(b, 1);
      nir_def *rem = nir_iand(b, sig, nir_iadd_imm(b, nir_ishl(b, one, sh), (uint64_t) (uint32_t) -1));
      nir_def *half = nir_ishl(b, one, nir_iadd_imm(b, sh, (uint64_t) (uint32_t) -1));
      nir_def *up = nir_ior(b, nir_ult(b, half, rem),
                            nir_iand(b, nir_ieq(b, rem, half),
                                     nir_ine(b, nir_iand_imm(b, md, 1), nir_imm_int(b, 0))));
      md = nir_iadd(b, md, nir_b2i32(b, up));
   }
   nir_def *p = nir_bcsel(b, nir_ult(b, e32, nir_imm_int(b, 113)), md, pn);
   if (rb & 2)
      p = nir_bcsel(b, nir_ult(b, p, nir_imm_int(b, 1u << M)), nir_imm_int(b, 0), p);
   p = nir_bcsel(b, neg, nir_imm_int(b, 0), p);
   nir_def *special = nir_bcsel(b, is_nan, nir_imm_int(b, (31u << M) | 1u),
                                nir_bcsel(b, neg, nir_imm_int(b, 0),
                                          nir_imm_int(b, 31u << M)));
   return nir_bcsel(b, exp_ff, special, p);
}

/* Same quantisation for a value that is an f16 (bits h, 16-bit def): f16
 * and uf11/uf10 share the exponent encoding (5 bits, bias 15, same denormal
 * scale), so rounding the 10-bit mantissa to M bits on the 15-bit magnitude
 * is exact across the denormal/normal boundary and into the exponent.
 * Returns the f16 bits of the quantised value (what a sampler returns for
 * that texel); identical to pons_c2_pack_uf(f2f32(h)) << (10 - M). */
static nir_def *
pons_c2_quant_f16(nir_builder *b, nir_def *h, unsigned mant_bits, unsigned rb)
{
   const unsigned M = mant_bits;
   const unsigned s = 10 - M;
   const uint32_t keep = (0xffffu << s) & 0xffffu;
   const uint32_t maxq = (((30u << M) | ((1u << M) - 1u)) << s);
   const uint32_t nanq = (((31u << M) | 1u) << s);
   nir_def *z = nir_imm_intN_t(b, 0, 16);
   nir_def *mag = nir_iand_imm(b, h, 0x7fff);
   nir_def *q;
   if (rb & 1) {
      q = nir_iand_imm(b, mag, keep);
   } else {
      nir_def *odd = nir_iand_imm(b, nir_ushr_imm(b, mag, s), 1);
      q = nir_iand_imm(b, nir_iadd(b, nir_iadd_imm(b, mag, (1u << (s - 1)) - 1u), odd), keep);
   }
   q = nir_bcsel(b, nir_ult(b, nir_imm_intN_t(b, maxq, 16), q),
                 nir_imm_intN_t(b, (rb & 4) ? 0x7c00u : maxq, 16), q);
   if (rb & 2)
      q = nir_bcsel(b, nir_ult(b, q, nir_imm_intN_t(b, 0x0400, 16)), z, q);
   nir_def *neg = nir_ine(b, nir_iand_imm(b, h, 0x8000), z);
   q = nir_bcsel(b, neg, z, q);
   nir_def *ef = nir_ieq(b, nir_iand_imm(b, h, 0x7c00), nir_imm_intN_t(b, 0x7c00, 16));
   nir_def *sp = nir_bcsel(b, nir_ine(b, nir_iand_imm(b, h, 0x03ff), z),
                           nir_imm_intN_t(b, nanq, 16),
                           nir_bcsel(b, neg, z, nir_imm_intN_t(b, 0x7c00, 16)));
   return nir_bcsel(b, ef, sp, q);
}

/* f16 bits of channel c of v quantised to uf11 (c < 2) / uf10 (c == 2):
 * the 16-bit path when the channel is an f2f32 of a 16-bit value (the
 * Pons-narrowed producer), the general fp32 path otherwise. */
static nir_def *
pons_c2_quant16(nir_builder *b, nir_def *v, unsigned c, unsigned rb, bool *fast)
{
   const unsigned M = c < 2 ? 6 : 5;
   nir_scalar sc = nir_scalar_chase_movs(nir_get_scalar(v, c));
   if (nir_scalar_is_alu(sc) && nir_scalar_alu_op(sc) == nir_op_f2f32) {
      nir_scalar hs = nir_scalar_chase_alu_src(sc, 0);
      if (hs.def->bit_size == 16) {
         *fast = true;
         return pons_c2_quant_f16(b, nir_channel(b, hs.def, hs.comp), M, rb);
      }
   }
   *fast = false;
   nir_def *p = pons_c2_pack_uf(b, nir_channel(b, v, c), M, rb);
   return nir_u2u16(b, nir_ishl_imm(b, p, 10 - M));
}

/* PONS v127d: G2 probe code of one channel, a 32-bit int <= 63 (exact in
 * B10G11R11): 0 when Q == T, 1..15 Q above T by that many ulps, 16 + n
 * below (n saturating at 15), | 32 when the other rounding direction misses
 * T too.  q16 / q16alt: f16 bits of the value quantised with rb / rb ^ 1;
 * t16: f16 bits of the texel; M: mantissa bits (6: R, G; 5: B). */
static nir_def *
pons_c2_probe_enc(nir_builder *b, nir_def *q16, nir_def *q16alt, nir_def *t16, unsigned M)
{
   nir_def *tp = nir_ushr_imm(b, nir_u2u32(b, t16), 10 - M);
   nir_def *qp = nir_ushr_imm(b, nir_u2u32(b, q16), 10 - M);
   nir_def *ap = nir_ushr_imm(b, nir_u2u32(b, q16alt), 10 - M);
   nir_def *d = nir_isub(b, qp, tp);
   nir_def *pos = nir_umin(b, d, nir_imm_int(b, 15));
   nir_def *negd = nir_iadd_imm(b, nir_umin(b, nir_ineg(b, d), nir_imm_int(b, 15)), 16);
   nir_def *e = nir_bcsel(b, nir_ieq(b, d, nir_imm_int(b, 0)), nir_imm_int(b, 0),
                          nir_bcsel(b, nir_ilt(b, d, nir_imm_int(b, 0)), negd, pos));
   return nir_ior(b, e, nir_bcsel(b, nir_ieq(b, ap, tp), nir_imm_int(b, 0),
                                  nir_imm_int(b, 32)));
}

struct pons_c2_walk {
   std::vector<nir_instr *> work;
};

/* PONS v127c: the slot-map nibbles of the sets not in used (all ones) */
static inline uint32_t
pons_c2_unused_slots(uint32_t used)
{
   uint32_t m = 0;
   for (unsigned s = 0; s < 8; s++) {
      if (!(used & (1u << s)))
         m |= 0xfu << (4 * s);
   }
   return m;
}

static bool
pons_c2_push_src(nir_src *src, void *data)
{
   ((struct pons_c2_walk *) data)->work.push_back(nir_def_instr(src->ssa));
   return true;
}

static bool
pons_c2_is_bary(nir_intrinsic_op op)
{
   return op == nir_intrinsic_load_barycentric_pixel ||
          op == nir_intrinsic_load_barycentric_centroid ||
          op == nir_intrinsic_load_barycentric_sample;
}

/* the consumer intrinsic that loads exactly what producer intrinsic `pi`
 * loads (same varying slot/component/size/type and same barycentrics) */
static nir_intrinsic_instr *
pons_c2_find_input(nir_function_impl *ci, nir_intrinsic_instr *pi)
{
   nir_foreach_block(blk, ci) {
      nir_foreach_instr(in, blk) {
         if (in->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *c = nir_instr_as_intrinsic(in);
         if (c->intrinsic != pi->intrinsic ||
             c->def.num_components != pi->def.num_components ||
             c->def.bit_size != pi->def.bit_size)
            continue;
         if (pons_c2_is_bary(pi->intrinsic)) {
            if (nir_intrinsic_interp_mode(c) == nir_intrinsic_interp_mode(pi))
               return c;
            continue;
         }
         /* load_interpolated_input */
         nir_io_semantics cs = nir_intrinsic_io_semantics(c);
         nir_io_semantics ps = nir_intrinsic_io_semantics(pi);
         if (cs.location != ps.location || cs.num_slots != ps.num_slots ||
             cs.high_16bits != ps.high_16bits ||
             nir_intrinsic_component(c) != nir_intrinsic_component(pi) ||
             nir_intrinsic_dest_type(c) != nir_intrinsic_dest_type(pi) ||
             !nir_src_is_const(c->src[1]) || !nir_src_is_const(pi->src[1]) ||
             nir_src_as_uint(c->src[1]) != nir_src_as_uint(pi->src[1]))
            continue;
         nir_instr *cb = nir_def_instr(c->src[0].ssa);
         nir_instr *pb = nir_def_instr(pi->src[0].ssa);
         if (cb->type != nir_instr_type_intrinsic || pb->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *cbi = nir_instr_as_intrinsic(cb);
         nir_intrinsic_instr *pbi = nir_instr_as_intrinsic(pb);
         if (cbi->intrinsic != pbi->intrinsic || !pons_c2_is_bary(pbi->intrinsic) ||
             nir_intrinsic_interp_mode(cbi) != nir_intrinsic_interp_mode(pbi))
            continue;
         return c;
      }
   }
   return NULL;
}

static bool
pons_c2_tex_reads_texels(const nir_tex_instr *t)
{
   switch (t->op) {
   case nir_texop_txs:
   case nir_texop_lod:
   case nir_texop_query_levels:
   case nir_texop_texture_samples:
   case nir_texop_lod_bias:
      return false;
   default:
      return true;
   }
}

/* Stage-B splice.  cons / prod: the consumer / producer FS NIR, each after
 * its own ir3_finalize_nir + ir3_nir_post_finalize (so every fp16 / taint
 * decision is the one its own compile made).  The producer's single colour
 * output (fp32 DATA0, single block, no kill) is backward-sliced; the slice
 * may read only bindless resources, UBOs through them, and varyings that the
 * consumer loads identically (mapped to the consumer's own loads, never
 * cloned).  PONS v127c: the resources may come from any number of producer
 * descriptor sets; set s is remapped to bindless slot pons_c2_slot(slots, s)
 * (DXVK's merged layout splits views/samplers and UBOs into sets 0 and 1),
 * a set without a slot refuses the splice, and so does a consumer that
 * already uses one of the slots.
 *  probe == false: the consumer's only texel read of (tex_set, tex_desc) --
 *    the producer's render target -- is replaced by the slice's rgb
 *    quantised to B10G11R11 (pons_c2_pack_uf), alpha 1.0: the exact texel a
 *    sampler returns at its centre.
 *  probe == true (G2 diagnostic): the read is kept; the consumer's colour
 *    output becomes, per channel, enc(Q - T) where Q/T are the 11/10-bit
 *    patterns of the emulated value and of the texel (0 equal, 1..15 Q
 *    above by that many ulps, 16 + n below, n saturating at 15), plus 32
 *    when the other rounding direction (rb ^ 1) does not give T either
 *    (PONS v127d); at most 63, exact in B10G11R11. */
static bool
pons_c2_splice(nir_shader *cons, const nir_shader *prod, uint32_t slots,
               unsigned tex_set, unsigned tex_desc, unsigned rb, bool probe,
               char *why, size_t wl)
{
   const uint32_t slot_mask = pons_c2_slot_mask(slots);   /* PONS v127c */
   nir_function_impl *pi = nir_shader_get_entrypoint((nir_shader *) prod);
   nir_function_impl *ci = nir_shader_get_entrypoint(cons);
   if (!pi || !ci) {
      snprintf(why, wl, "no entrypoint");
      return false;
   }
   nir_block *pb = nir_start_block(pi);
   if (pb != nir_impl_last_block(pi)) {
      snprintf(why, wl, "producer NIR has control flow");
      return false;
   }

   /* producer: one fp32 DATA0 store covering rgb, no kill, no side effects */
   nir_intrinsic_instr *st = NULL;
   nir_foreach_instr(in, pb) {
      if (in->type != nir_instr_type_intrinsic)
         continue;
      nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
      if (ii->intrinsic == nir_intrinsic_store_output) {
         nir_io_semantics sem = nir_intrinsic_io_semantics(ii);
         if (st || sem.location != FRAG_RESULT_DATA0 ||
             nir_intrinsic_component(ii) != 0 ||
             (nir_intrinsic_write_mask(ii) & 7) != 7 ||
             nir_intrinsic_src_type(ii) != nir_type_float32 ||
             !nir_src_is_const(ii->src[1]) || nir_src_as_uint(ii->src[1]) != 0) {
            snprintf(why, wl, "producer output is not one fp32 DATA0 rgb store");
            return false;
         }
         st = ii;
      } else if (!(nir_intrinsic_infos[ii->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE)) {
         snprintf(why, wl, "producer has side effects / kill (%s)",
                  nir_intrinsic_infos[ii->intrinsic].name);
         return false;
      }
   }
   if (!st || st->src[0].ssa->bit_size != 32 || st->src[0].ssa->num_components < 3) {
      snprintf(why, wl, "producer colour store not found / not fp32 vec3+");
      return false;
   }
   nir_def *val = st->src[0].ssa;

   /* consumer: the texel read of the producer's RT and its colour store;
    * every texel read must use a bindless handle with a constant index in
    * tex_set, and the consumer must not use bindless set S itself */
   nir_tex_instr *txl = NULL;
   nir_intrinsic_instr *cst = NULL;
   unsigned ntxl = 0;
   nir_foreach_block(blk, ci) {
      nir_foreach_instr(in, blk) {
         if (in->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *r = nir_instr_as_intrinsic(in);
            if (r->intrinsic == nir_intrinsic_bindless_resource_ir3 &&
                (nir_intrinsic_desc_set(r) >= 32 ||
                 (slot_mask & (1u << nir_intrinsic_desc_set(r))))) {
               snprintf(why, wl, "consumer already uses bindless set %u (a producer slot)",
                        nir_intrinsic_desc_set(r));
               return false;
            }
            if (r->intrinsic == nir_intrinsic_store_output &&
                nir_intrinsic_io_semantics(r).location == FRAG_RESULT_DATA0) {
               if (cst) {
                  snprintf(why, wl, "consumer has two DATA0 stores");
                  return false;
               }
               cst = r;
            }
            continue;
         }
         if (in->type != nir_instr_type_tex)
            continue;
         nir_tex_instr *t = nir_instr_as_tex(in);
         if (!pons_c2_tex_reads_texels(t))
            continue;
         int hi = nir_tex_instr_src_index(t, nir_tex_src_texture_handle);
         nir_instr *hin = hi >= 0 ? nir_def_instr(t->src[hi].src.ssa) : NULL;
         nir_intrinsic_instr *r = (hin && hin->type == nir_instr_type_intrinsic) ?
                                  nir_instr_as_intrinsic(hin) : NULL;
         if (!r || r->intrinsic != nir_intrinsic_bindless_resource_ir3) {
            snprintf(why, wl, "consumer: texel read (op %d) without a bindless handle",
                     (int) t->op);
            return false;
         }
         if (nir_intrinsic_desc_set(r) != tex_set)
            continue;
         if (!nir_src_is_const(r->src[0])) {
            snprintf(why, wl, "consumer: dynamic descriptor index into set %u", tex_set);
            return false;
         }
         if (nir_src_as_uint(r->src[0]) != tex_desc)
            continue;
         txl = t;
         ntxl++;
      }
   }
   if (ntxl != 1) {
      snprintf(why, wl, "consumer: %u texel reads of (set %u, desc %u), expected 1",
               ntxl, tex_set, tex_desc);
      return false;
   }
   if ((txl->op != nir_texop_txl && txl->op != nir_texop_tex) || txl->is_shadow ||
       nir_alu_type_get_base_type(txl->dest_type) != nir_type_float ||
       nir_tex_instr_src_index(txl, nir_tex_src_offset) >= 0 ||
       txl->def.num_components > 4 ||
       (txl->def.bit_size != 32 && txl->def.bit_size != 16)) {
      snprintf(why, wl, "consumer: read of (set %u, desc %u) is op %d %ux%u bit, "
               "not a plain float txl/tex", tex_set, tex_desc, (int) txl->op,
               (unsigned) txl->def.num_components, (unsigned) txl->def.bit_size);
      return false;
   }
   if (probe && (!cst || cst->instr.block != txl->instr.block ||
                 nir_intrinsic_src_type(cst) != nir_type_float32 ||
                 cst->src[0].ssa->num_components != 4 || cst->src[0].ssa->bit_size != 32)) {
      snprintf(why, wl, "probe: consumer colour store not found next to the read");
      return false;
   }

   /* backward slice of the producer's colour value */
   struct set *slice = _mesa_pointer_set_create(NULL);
   struct hash_table *remap = _mesa_pointer_hash_table_create(NULL);
   uint32_t prod_used = 0;   /* PONS v127c: producer sets the slice reads */
   const char *bad = NULL;
   struct pons_c2_walk w;
   w.work.push_back(nir_def_instr(val));
   while (!w.work.empty() && !bad) {
      nir_instr *in = w.work.back();
      w.work.pop_back();
      if (_mesa_set_search(slice, in))
         continue;
      _mesa_set_add(slice, in);
      switch (in->type) {
      case nir_instr_type_alu:
      case nir_instr_type_load_const:
      case nir_instr_type_undef:
         nir_foreach_src(in, pons_c2_push_src, &w);
         break;
      case nir_instr_type_tex: {
         nir_tex_instr *t = nir_instr_as_tex(in);
         if (nir_tex_instr_src_index(t, nir_tex_src_texture_handle) < 0 ||
             nir_tex_instr_src_index(t, nir_tex_src_texture_deref) >= 0 ||
             nir_tex_instr_src_index(t, nir_tex_src_sampler_deref) >= 0 ||
             nir_tex_instr_src_index(t, nir_tex_src_texture_offset) >= 0 ||
             nir_tex_instr_src_index(t, nir_tex_src_sampler_offset) >= 0) {
            bad = "producer slice has a non-bindless texture access";
            break;
         }
         nir_foreach_src(in, pons_c2_push_src, &w);
         break;
      }
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
         switch (ii->intrinsic) {
         case nir_intrinsic_bindless_resource_ir3: {
            /* PONS v127c: any number of sets, each one needs a slot */
            const unsigned ds = nir_intrinsic_desc_set(ii);
            if (pons_c2_slot(slots, ds) == PONS_C2_NO_SLOT) {
               snprintf(why, wl, "producer slice reads descriptor set %u, which has no "
                        "bindless slot", ds);
               bad = why;
               break;
            }
            prod_used |= 1u << ds;
            nir_foreach_src(in, pons_c2_push_src, &w);
            break;
         }
         case nir_intrinsic_load_ubo: {
            /* PONS v127c: only UBOs behind a bindless handle (remapped with
             * it); a driver UBO index would mean the consumer's own */
            nir_instr *hi = nir_def_instr(ii->src[0].ssa);
            if (hi->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(hi)->intrinsic != nir_intrinsic_bindless_resource_ir3) {
               bad = "producer slice has a UBO load without a bindless handle";
               break;
            }
            nir_foreach_src(in, pons_c2_push_src, &w);
            break;
         }
         case nir_intrinsic_load_frag_coord:
            nir_foreach_src(in, pons_c2_push_src, &w);
            break;
         case nir_intrinsic_load_interpolated_input:
         case nir_intrinsic_load_barycentric_pixel:
         case nir_intrinsic_load_barycentric_centroid:
         case nir_intrinsic_load_barycentric_sample: {
            /* mapped to the consumer's identical load, sources not needed */
            nir_intrinsic_instr *c = pons_c2_find_input(ci, ii);
            if (!c) {
               bad = "consumer does not load a varying the producer reads";
               break;
            }
            _mesa_hash_table_insert(remap, &ii->def, &c->def);
            break;
         }
         default:
            snprintf(why, wl, "producer slice depends on %s",
                     nir_intrinsic_infos[ii->intrinsic].name);
            bad = why;
            break;
         }
         break;
      }
      default:
         bad = "producer slice has an unsupported instruction type";
         break;
      }
   }
   if (!bad && !prod_used)
      bad = "producer slice reads no descriptor";
   if (bad) {
      if (bad != why)
         snprintf(why, wl, "%s", bad);
      _mesa_hash_table_destroy(remap, NULL);
      _mesa_set_destroy(slice, NULL);
      return false;
   }

   /* clone in producer order, right before the read (or the colour store) */
   nir_builder b = nir_builder_at(nir_before_instr(probe ? &cst->instr : &txl->instr));
   unsigned ncl = 0;
   nir_foreach_instr(in, pb) {
      if (!_mesa_set_search(slice, in))
         continue;
      if (in->type == nir_instr_type_intrinsic &&
          _mesa_hash_table_search(remap, &nir_instr_as_intrinsic(in)->def))
         continue;   /* mapped varying / barycentrics */
      nir_instr *ni = nir_instr_clone_deep(cons, in, remap);
      if (ni->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(ni);
         if (ii->intrinsic == nir_intrinsic_bindless_resource_ir3)   /* PONS v127c */
            nir_intrinsic_set_desc_set(ii, pons_c2_slot(slots, nir_intrinsic_desc_set(ii)));
      }
      nir_builder_instr_insert(&b, ni);
      ncl++;
   }
   struct hash_entry *he = _mesa_hash_table_search(remap, val);
   if (!he) {
      snprintf(why, wl, "producer value not cloned");
      _mesa_hash_table_destroy(remap, NULL);
      _mesa_set_destroy(slice, NULL);
      return false;
   }
   nir_def *v = (nir_def *) he->data;
   const bool was_txl = txl->op == nir_texop_txl;
   const unsigned rbits = txl->def.bit_size;

   nir_def *q16[4];
   unsigned nfast = 0;
   for (unsigned c = 0; c < 3; c++) {
      bool fast = false;
      q16[c] = pons_c2_quant16(&b, v, c, rb, &fast);
      nfast += fast ? 1 : 0;
   }
   q16[3] = nir_imm_intN_t(&b, 0x3c00, 16);   /* alpha 1.0 */

   if (!probe) {
      nir_def *comp[4];
      for (unsigned c = 0; c < txl->def.num_components; c++)
         comp[c] = txl->def.bit_size == 16 ? q16[c] : nir_f2f32(&b, q16[c]);
      nir_def *rep = nir_vec(&b, comp, txl->def.num_components);
      nir_def_rewrite_uses(&txl->def, rep);
      nir_instr_remove(&txl->instr);
   } else {
      nir_def *enc[4];
      for (unsigned c = 0; c < 3; c++) {
         const unsigned M = c < 2 ? 6 : 5;
         /* PONS v127d: the other rounding direction too (rb ^ 1) */
         bool afast = false;
         nir_def *q16alt = pons_c2_quant16(&b, v, c, rb ^ 1u, &afast);
         nir_def *t = c < txl->def.num_components ? nir_channel(&b, &txl->def, c)
                                                  : nir_imm_intN_t(&b, 0, txl->def.bit_size);
         nir_def *t16 = txl->def.bit_size == 16 ? t : nir_f2f16_rtne(&b, t);
         enc[c] = nir_u2f32(&b, pons_c2_probe_enc(&b, q16[c], q16alt, t16, M));
      }
      enc[3] = nir_imm_float(&b, 1.0f);
      nir_src_rewrite(&cst->src[0], nir_vec(&b, enc, 4));
   }

   nir_progress(true, ci, nir_metadata_none);
   NIR_PASS(_, cons, nir_opt_dce);
   _mesa_hash_table_destroy(remap, NULL);
   _mesa_set_destroy(slice, NULL);
   char sm[96];
   snprintf(why, wl, "ok: %s(set %u, desc %u) <- %u producer instrs (producer set->slot %s), "
            "%u-bit read, %u/3 f16 quantisers, rb=%u%s", was_txl ? "txl" : "tex",
            tex_set, tex_desc, ncl,
            pons_c2_slots_str(slots | pons_c2_unused_slots(prod_used), sm, sizeof(sm)),
            rbits, nfast, rb, probe ? ", probe + alt rb^1" : "");
   return true;
}
/* ==== end PONS v127 C2 core ============================================== */

/* ==== PONS v130 C2b core (pure NIR; shared verbatim with c2b_offline) ====
 * Stage-B splice of a producer WITH control flow -- MB#2 (fs.98748a8e:
 * "if |v_tile|^2 > 0.25 { blur taps along the velocity } else { centre
 * texel }", phis, then DATA0) -- into the consumer: the producer's whole body
 * is cloned right before the consumer's only texel read of (tex_set,
 * tex_desc), and that read is replaced by the producer's DATA0 rgb quantised
 * to B10G11R11 (pons_c2_quant16, rb) with alpha 1.0: C2's replacement, for
 * a value that is a phi.
 *  - The producer may also write FRAG_RESULT_SAMPLE_MASK: Turnip's
 *    alpha-to-coverage emulation (tu_emulate_alpha_to_coverage, GPL FS
 *    libraries), all ones when the draw runs with alpha to coverage off,
 *    which the command side checks (pons_fuse_check_plain_rgb).  That store
 *    is dropped and the producer copy DCE'd before anything is checked.
 *  - What is left may read only: bindless textures / samplers / UBOs of sets
 *    with a slot (remapped), the frag coord, and varyings + barycentrics the
 *    consumer loads identically (mapped to the consumer's own loads, never
 *    cloned).  No other intrinsic with side effects, no return / halt; the
 *    DATA0 store must be in the producer's last top-level block.
 *  - probe: the read is kept and the consumer's colour becomes enc(Q - T)
 *    per channel (pons_c2_probe_enc, both rounding directions), as C2's. */
static bool
pons_c2b_splice(nir_shader *cons, const nir_shader *prod, uint32_t slots,
                unsigned tex_set, unsigned tex_desc, unsigned rb, bool probe,
                char *why, size_t wl)
{
   const uint32_t slot_mask = pons_c2_slot_mask(slots);
   nir_function_impl *ci = nir_shader_get_entrypoint(cons);
   if (!ci || !nir_shader_get_entrypoint((nir_shader *) prod)) {
      snprintf(why, wl, "no entrypoint");
      return false;
   }
   nir_shader *pc = nir_shader_clone(NULL, prod);
   nir_function_impl *pi = nir_shader_get_entrypoint(pc);
   const char *bad = NULL;
   nir_intrinsic_instr *st = NULL;
   unsigned nsm = 0, nblk = 0;
   nir_foreach_block(blk, pi) {
      nblk++;
      nir_foreach_instr_safe(in, blk) {
         if (in->type == nir_instr_type_jump) {
            const nir_jump_type jt = nir_instr_as_jump(in)->type;
            if (jt != nir_jump_break && jt != nir_jump_continue)
               bad = "producer has a return / halt";
            continue;
         }
         if (in->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
         if (ii->intrinsic == nir_intrinsic_store_output) {
            nir_io_semantics sem = nir_intrinsic_io_semantics(ii);
            if (sem.location == FRAG_RESULT_SAMPLE_MASK) {
               nir_instr_remove(in);   /* A2C emulation, all ones (a2c off) */
               nsm++;
               continue;
            }
            if (st || sem.location != FRAG_RESULT_DATA0 || blk != nir_impl_last_block(pi) ||
                nir_intrinsic_component(ii) != 0 || (nir_intrinsic_write_mask(ii) & 7) != 7 ||
                nir_intrinsic_src_type(ii) != nir_type_float32 ||
                !nir_src_is_const(ii->src[1]) || nir_src_as_uint(ii->src[1]) != 0)
               bad = "producer outputs are not one top-level fp32 DATA0 rgb store "
                     "(+ the sample mask)";
            st = ii;
         } else if (!(nir_intrinsic_infos[ii->intrinsic].flags & NIR_INTRINSIC_CAN_ELIMINATE)) {
            bad = "producer has side effects / kill";
         }
      }
   }
   if (!bad && (!st || st->src[0].ssa->bit_size != 32 || st->src[0].ssa->num_components < 3))
      bad = "producer colour store not found / not fp32 vec3+";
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
                  bad = "producer has a non-bindless texture access";
               continue;
            }
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
            switch (ii->intrinsic) {
            case nir_intrinsic_bindless_resource_ir3:
               if (pons_c2_slot(slots, nir_intrinsic_desc_set(ii)) == PONS_C2_NO_SLOT) {
                  snprintf(why, wl, "MB producer reads descriptor set %u, which has no "
                           "bindless slot", nir_intrinsic_desc_set(ii));
                  bad = why;
               }
               break;
            case nir_intrinsic_load_ubo: {
               nir_instr *hi = nir_def_instr(ii->src[0].ssa);
               if (hi->type != nir_instr_type_intrinsic ||
                   nir_instr_as_intrinsic(hi)->intrinsic != nir_intrinsic_bindless_resource_ir3)
                  bad = "MB producer has a UBO load without a bindless handle";
               break;
            }
            case nir_intrinsic_store_output:
            case nir_intrinsic_load_frag_coord:
            case nir_intrinsic_load_interpolated_input:
            case nir_intrinsic_load_barycentric_pixel:
            case nir_intrinsic_load_barycentric_centroid:
            case nir_intrinsic_load_barycentric_sample:
               break;
            default:
               snprintf(why, wl, "MB producer depends on %s",
                        nir_intrinsic_infos[ii->intrinsic].name);
               bad = why;
               break;
            }
         }
      }
   }

   /* consumer: the texel read of the MB RT and its colour store (C2's rules) */
   nir_tex_instr *txl = NULL;
   nir_intrinsic_instr *cst = NULL;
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
                  snprintf(why, wl, "consumer already uses bindless set %u (an MB slot)",
                           nir_intrinsic_desc_set(r));
                  bad = why;
               } else if (r->intrinsic == nir_intrinsic_store_output &&
                          nir_intrinsic_io_semantics(r).location == FRAG_RESULT_DATA0) {
                  if (cst)
                     bad = "consumer has two DATA0 stores";
                  cst = r;
               }
               continue;
            }
            if (in->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *t = nir_instr_as_tex(in);
            if (!pons_c2_tex_reads_texels(t))
               continue;
            int hi = nir_tex_instr_src_index(t, nir_tex_src_texture_handle);
            nir_instr *hin = hi >= 0 ? nir_def_instr(t->src[hi].src.ssa) : NULL;
            nir_intrinsic_instr *r = (hin && hin->type == nir_instr_type_intrinsic) ?
                                     nir_instr_as_intrinsic(hin) : NULL;
            if (!r || r->intrinsic != nir_intrinsic_bindless_resource_ir3) {
               bad = "consumer: texel read without a bindless handle";
               continue;
            }
            if (nir_intrinsic_desc_set(r) != tex_set)
               continue;
            if (!nir_src_is_const(r->src[0])) {
               bad = "consumer: dynamic descriptor index into the MB RT set";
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
      snprintf(why, wl, "consumer: %u texel reads of (set %u, desc %u), expected 1",
               ntxl, tex_set, tex_desc);
      bad = why;
   }
   if (!bad && ((txl->op != nir_texop_txl && txl->op != nir_texop_tex) || txl->is_shadow ||
                nir_alu_type_get_base_type(txl->dest_type) != nir_type_float ||
                nir_tex_instr_src_index(txl, nir_tex_src_offset) >= 0 ||
                txl->def.num_components > 4 ||
                (txl->def.bit_size != 32 && txl->def.bit_size != 16)))
      bad = "consumer: read of the MB RT is not a plain float txl/tex";
   /* probe: T is used at the colour store, so the read's block must
    * dominate the store's: both top-level blocks of the consumer, in order
    * (fadeed33 reads the MB RT before its glow "if", stores after it) */
   if (!bad && probe)
      nir_index_blocks(ci);
   if (!bad && probe && (!cst ||
                         cst->instr.block->cf_node.parent != &ci->cf_node ||
                         txl->instr.block->cf_node.parent != &ci->cf_node ||
                         cst->instr.block->index < txl->instr.block->index ||
                         nir_intrinsic_src_type(cst) != nir_type_float32 ||
                         cst->src[0].ssa->num_components != 4 ||
                         cst->src[0].ssa->bit_size != 32))
      bad = "probe: consumer colour store not found after the read at the top level";

   /* clone the producer body into the consumer; varyings -> the consumer's */
   nir_function_impl *copy = NULL;
   nir_intrinsic_instr *cst2 = NULL;
   std::vector<std::pair<nir_intrinsic_instr *, nir_intrinsic_instr *>> vmap;
   unsigned ncl = 0;
   if (!bad) {
      copy = nir_function_impl_clone(cons, pi);
      nir_foreach_block(blk, copy) {
         nir_foreach_instr(in, blk) {
            ncl++;
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *ii = nir_instr_as_intrinsic(in);
            if (ii->intrinsic == nir_intrinsic_store_output) {
               cst2 = ii;
            } else if (ii->intrinsic == nir_intrinsic_bindless_resource_ir3) {
               nir_intrinsic_set_desc_set(ii, pons_c2_slot(slots, nir_intrinsic_desc_set(ii)));
            } else if (ii->intrinsic == nir_intrinsic_load_interpolated_input ||
                       pons_c2_is_bary(ii->intrinsic)) {
               nir_intrinsic_instr *c = pons_c2_find_input(ci, ii);
               if (!c)
                  bad = "consumer does not load a varying the MB producer reads";
               else
                  vmap.push_back(std::make_pair(ii, c));
            }
         }
      }
      if (!bad && !cst2)
         bad = "MB producer colour store not cloned";
   }
   if (bad) {
      if (bad != why)
         snprintf(why, wl, "%s", bad);
      ralloc_free(pc);
      return false;
   }
   for (auto &m : vmap)
      nir_def_rewrite_uses(&m.first->def, &m.second->def);
   for (auto &m : vmap)
      nir_instr_remove(&m.first->instr);
   nir_def *v = cst2->src[0].ssa;
   nir_instr_remove(&cst2->instr);
   nir_cf_list body;
   nir_cf_list_extract(&body, &copy->body);
   nir_cf_reinsert(&body, nir_before_instr(&txl->instr));

   nir_builder b = nir_builder_at(nir_before_instr(&txl->instr));
   const bool was_txl = txl->op == nir_texop_txl;
   const unsigned rbits = txl->def.bit_size;
   nir_def *q16[4];
   unsigned nfast = 0;
   for (unsigned c = 0; c < 3; c++) {
      bool fast = false;
      q16[c] = pons_c2_quant16(&b, v, c, rb, &fast);
      nfast += fast ? 1 : 0;
   }
   q16[3] = nir_imm_intN_t(&b, 0x3c00, 16);   /* alpha 1.0 */
   if (!probe) {
      nir_def *comp[4];
      for (unsigned c = 0; c < txl->def.num_components; c++)
         comp[c] = txl->def.bit_size == 16 ? q16[c] : nir_f2f32(&b, q16[c]);
      nir_def *rep = nir_vec(&b, comp, txl->def.num_components);
      nir_def_rewrite_uses(&txl->def, rep);
      nir_instr_remove(&txl->instr);
   } else {
      b.cursor = nir_before_instr(&cst->instr);
      nir_def *enc[4];
      for (unsigned c = 0; c < 3; c++) {
         const unsigned M = c < 2 ? 6 : 5;
         bool afast = false;
         nir_def *q16alt = pons_c2_quant16(&b, v, c, rb ^ 1u, &afast);
         nir_def *t = c < txl->def.num_components ? nir_channel(&b, &txl->def, c)
                                                  : nir_imm_intN_t(&b, 0, txl->def.bit_size);
         nir_def *t16 = txl->def.bit_size == 16 ? t : nir_f2f16_rtne(&b, t);
         enc[c] = nir_u2f32(&b, pons_c2_probe_enc(&b, q16[c], q16alt, t16, M));
      }
      enc[3] = nir_imm_float(&b, 1.0f);
      nir_src_rewrite(&cst->src[0], nir_vec(&b, enc, 4));
   }
   nir_progress(true, ci, nir_metadata_none);
   NIR_PASS(_, cons, nir_opt_dce);
   cons->info.uses_resource_info_query |= pc->info.uses_resource_info_query;
   cons->info.bit_sizes_float |= pc->info.bit_sizes_float;
   cons->info.bit_sizes_int |= pc->info.bit_sizes_int;
   char sm[96];
   snprintf(why, wl, "ok: MB %s(set %u, desc %u) <- %u producer instrs in %u blocks "
            "(control flow, %u sample-mask store dropped), MB set->slot %s, %u-bit read, "
            "%u/3 f16 quantisers, rb=%u%s", was_txl ? "txl" : "tex", tex_set, tex_desc,
            ncl, nblk, nsm, pons_c2_slots_str(slots, sm, sizeof(sm)), rbits, nfast, rb,
            probe ? ", probe + alt rb^1" : "");
   ralloc_free(pc);
   return true;
}
/* ==== end PONS v130 C2b core ============================================= */

/* ==== PONS v127 C2: bloom upsample (6b5fcec3 @ full res) -> bloom composite
 * (fadeed33, 0546) fusion, shader side.  See c2_howto.md.
 * TU_FUSE_BLOOM=1 safe (producer draw kept, consumer fused), =2 aggressive
 * (producer draw skipped: its RT is read by nothing else, G1), =9 G2 check.
 * Default off: every hook is behind pons_c2_mode() (cached int).
 *
 * Both FS NIRs are captured at the C1 capture point.  The fused consumer is
 * built at "stage B": producer and consumer each go through ir3_finalize_nir
 * + ir3_nir_post_finalize on their own -- so every Pons fp16 narrowing /
 * taint decision is exactly the one its own compile makes -- then the
 * producer's colour slice replaces the consumer's read of the producer's RT,
 * quantised to B10G11R11 the way the RB does (pons_c2_splice), and only
 * ir3_nir_lower_variant + the backend run on the result. */
static const char PONS_C2_PROD_FS[] = "fs.6b5fcec32ca2b17cbaf5bb2834dc3272";
static const char PONS_C2_CONS_FS[] = "fs.fadeed33774474714d504c9a7460b688";
/* PONS v130 C2b: the motion-blur FS (MB#1 and MB#2 run it; MB#2's output is
 * read 1:1 by fadeed33 only, G1) */
static const char PONS_C2B_MB_FS[] = "fs.98748a8e9dd01e1c0a7ff6b62557ab8b";

int
pons_c2b_mode(void)
{
   static int s = -1;
   if (__builtin_expect(s < 0, 0)) {
      int m = pons_c1_env_int("TU_FUSE_MB", 0);
      if (m != 1 && m != 2 && m != 9)
         m = 0;
      if (m && !pons_c2_mode()) {
         fprintf(stderr, "[TU_FUSE_MB] mode=%d ignored: C2b rides on C2, set TU_FUSE_BLOOM=1|2|9 "
                 "(PONS v130)\n", m);
         m = 0;
      } else if (m == 2 && pons_c2_mode() != 2) {
         fprintf(stderr, "[TU_FUSE_MB] mode=2 needs TU_FUSE_BLOOM=2 (the MB skip shares C2h's "
                 "skip slot): running as mode 1\n");
         m = 1;
      }
      if (m)
         fprintf(stderr, "[TU_FUSE_MB] mode=%d (%s), TU_FUSE_BLOOM=%d, rb=%u (PONS v130)\n", m,
                 m == 1 ? "safe: MB#2 kept, composite fused with bloom + MB#2" :
                 m == 2 ? "aggressive: MB#2 draw skipped, composite fused" :
                          "G2: original frame + orig / bloom+MB fused / MB probe scratch compare",
                 pons_c2_mode(), pons_c2_rb());
      s = m;
   }
   return s;
}

bool
pons_c2b_log_on(void)
{
   static int s = -1;
   if (s < 0)
      s = pons_c1_env_int("TU_FUSE_MB_LOG", 0) ? 1 : 0;
   return s == 1;
}

bool
pons_c2b_probe_on(void)
{
   static int s = -1;
   if (s < 0)
      s = (pons_c2b_mode() == 9 && pons_c1_env_int("TU_FUSE_MB_G2_PROBE", 1)) ? 1 : 0;
   return s == 1;
}

int
pons_c2_mode(void)
{
   static int s = -1;
   if (__builtin_expect(s < 0, 0)) {
      int m = pons_c1_env_int("TU_FUSE_BLOOM", 0);
      if (m != 1 && m != 2 && m != 9)
         m = 0;
      if (m)
         fprintf(stderr, "[TU_FUSE_BLOOM] mode=%d (%s), rb=%u (B10G11R11 RB emulation: %s%s%s; "
                 "PONS v127d)\n", m,
                 m == 1 ? "safe: producer kept, consumer fused" :
                 m == 2 ? "aggressive: producer draw skipped, consumer fused" :
                          "G2: original frame + orig/fused/probe scratch compare",
                 pons_c2_rb(),
                 (pons_c2_rb() & 1) ? "round toward zero" : "round to nearest even",
                 (pons_c2_rb() & 2) ? ", denormals flushed" : ", denormals kept",
                 (pons_c2_rb() & 4) ? ", overflow -> Inf" : "");
      s = m;
   }
   return s;
}

/* B10G11R11 rounding knobs, see pons_c2_pack_uf.  PONS v127d: default 1 =
 * round toward zero, denormals kept, for every layout.  The v127c G2 probe
 * on battle frames (merged layout, rb=0) was +1 ulp in up to 17 % of all
 * pixels and never -1: the RNE emulation sat above an RB that truncates the
 * exact f16 the producer hands it (cov.f16f32 of its mad.f16 chain).  The
 * GPL "EXACT" samples were all-black frames.  TU_FUSE_BLOOM_RB=0 restores
 * v127c's round to nearest even. */
unsigned
pons_c2_rb(void)
{
   static int s = -1;
   if (s < 0)
      s = pons_c1_env_int("TU_FUSE_BLOOM_RB", 1) & 7;
   return (unsigned) s;
}

bool
pons_c2_log_on(void)
{
   static int s = -1;
   if (s < 0)
      s = pons_c1_env_int("TU_FUSE_BLOOM_LOG", 0) ? 1 : 0;
   return s == 1;
}

bool
pons_c2_probe_on(void)
{
   static int s = -1;
   if (s < 0)
      s = (pons_c2_mode() == 9 && pons_c1_env_int("TU_FUSE_BLOOM_G2_PROBE", 1)) ? 1 : 0;
   return s == 1;
}

unsigned
pons_c2_set_idx(struct tu_device *dev)
{
   static int ov = -2;
   if (ov == -2)
      ov = pons_c1_env_int("TU_FUSE_BLOOM_SET", -1);
   unsigned usable = dev->physical_device->usable_sets;
   if (ov >= 0 && (unsigned) ov < usable)
      return (unsigned) ov;
   return usable - 1;
}

/* 1 = producer, 2 = consumer, from the DXVK name in the SPIR-V */
int
pons_c2_spirv_kind(const VkPipelineShaderStageCreateInfo *si)
{
   if (pons_fuse_spirv_has(si, PONS_C2_PROD_FS))
      return 1;
   if (pons_fuse_spirv_has(si, PONS_C2_CONS_FS))
      return 2;
   if (pons_c2b_mode() && pons_fuse_spirv_has(si, PONS_C2B_MB_FS))
      return 3;   /* PONS v130 C2b */
   return 0;
}

int
pons_c2_nir_kind(const nir_shader *nir)
{
   if (!nir || nir->info.stage != MESA_SHADER_FRAGMENT || !nir->info.name)
      return 0;
   if (!strcmp(nir->info.name, PONS_C2_PROD_FS))
      return 1;
   if (!strcmp(nir->info.name, PONS_C2_CONS_FS))
      return 2;
   if (pons_c2b_mode() && !strcmp(nir->info.name, PONS_C2B_MB_FS))
      return 3;   /* PONS v130 C2b */
   return 0;
}

/* ==== PONS v128 C4: 1:1 copy elision (TU_FUSE_COPY), shader side ==========
 * TU_FUSE_COPY=1 safe (readers sample the copy source, copy kept), =2
 * aggressive (copy draw skipped when every reader was redirected), =9 G2.
 * Default off.  The copy FS (fs.7757ee30: one linear txl of its source at the
 * clamped pixel-centre UV, output = the texel) is only tagged on its
 * tu_shader at pipeline creation, from the DXVK name in the SPIR-V (or in the
 * retained NIR of a link-time-optimised pipeline): nothing is compiled
 * differently, the command side does the rest (tu_cmd_buffer.cc). */
static const char PONS_C4_COPY_FS[] = "fs.7757ee309e24c52d84ffeb26a5bd0d04";

int
pons_c4_mode(void)
{
   static int s = -1;
   if (__builtin_expect(s < 0, 0)) {
      int m = pons_c1_env_int("TU_FUSE_COPY", 0);
      if (m != 1 && m != 2 && m != 9)
         m = 0;
      if (m)
         fprintf(stderr, "[TU_FUSE_COPY] mode=%d (%s)\n", m,
                 m == 1 ? "safe: readers sample the copy source, copy kept" :
                 m == 2 ? "aggressive: readers sample the copy source, copy draw skipped" :
                          "G2: original frame + copy/reader scratch compare");
      s = m;
   }
   return s;
}

bool
pons_c4_log_on(void)
{
   static int s = -1;
   if (s < 0)
      s = pons_c1_env_int("TU_FUSE_COPY_LOG", 0) ? 1 : 0;
   return s == 1;
}

bool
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
         fprintf(stderr, "[TU_FUSE_SSR_COPY] mode=%d (%s) (PONS v131)\n", m,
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
/* ==== end PONS v131 C5 (shader side) ====================================== */

struct pons_c2_fused_entry {
   uint64_t prod_id;
   uint32_t slots;                        /* PONS v127c: producer set -> slot */
   uint8_t set, probe;
   uint16_t desc;
   /* PONS v130 C2b: + MB#2 (mb_id 0: none) */
   uint64_t mb_id;
   uint32_t mb_slots;
   uint8_t mb_set, mb_probe;
   uint16_t mb_desc;
   struct tu_shader *sh;                  /* ref held; NULL = failed, see why */
   char why[320];
};

struct pons_c2_fs_ext {
   struct tu_device *dev;
   uint8_t kind;                          /* 1 producer, 2 consumer */
   uint32_t set_mask;                     /* PONS v127c: descriptor sets the NIR reads */
   uint64_t id;
   nir_shader *nir;                       /* post-lowering NIR (stage A) */
   nir_shader *nir_b;                     /* producer: after post_finalize */
   char nir_b_why[120];
   struct tu_shader_key key;
   struct ir3_shader_key ir3_key;
   struct ir3_shader_nir_options nir_options;
   struct ir3_const_allocations const_allocs;
   struct tu_const_state const_state;
   int dynamic_descriptor_sizes[MAX_SETS];
   uint8_t active_desc_sets;
   bool per_layer_viewport;
   char fs_snap[sizeof(((struct tu_shader *) 0)->fs)];
   uint8_t lay_nsets, lay_holes;
   unsigned nfused;
   struct pons_c2_fused_entry fused[16];   /* PONS v130 C2b: was 8 */
   struct pons_fuse_prog_cache progs;
};

static struct {
   std::mutex mtx;
   uint64_t next_id;
   std::vector<struct pons_c2_fs_ext *> exts;
} s_c2;

bool
pons_c2_need_compile(const struct tu_shader *fs)
{
   return fs && !__atomic_load_n(&fs->pons_c2, __ATOMIC_ACQUIRE);
}

/* PONS v127c: mask of the descriptor sets the bindless resources of the NIR
 * use (bit 31: a set index >= 31); DXVK's merged layout gives the bloom FS
 * two (views + samplers in set 0, UBOs in set 1), GPL independent sets one */
static uint32_t
pons_c2_set_mask(const nir_shader *nir)
{
   uint32_t m = 0;
   nir_foreach_function_impl(impl, nir) {
      nir_foreach_block(blk, impl) {
         nir_foreach_instr(in, blk) {
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *r = nir_instr_as_intrinsic(in);
            if (r->intrinsic != nir_intrinsic_bindless_resource_ir3)
               continue;
            const unsigned s = nir_intrinsic_desc_set(r);
            m |= s < 31 ? 1u << s : 1u << 31;
         }
      }
   }
   return m;
}

static void
pons_c2_capture(struct tu_device *dev, struct tu_shader *shader, nir_shader *nir,
                const struct tu_shader_key *key, const struct ir3_shader_key *ir3_key,
                const struct ir3_shader_nir_options *nir_options,
                const struct ir3_const_allocations *const_allocs,
                const struct tu_pipeline_layout *layout)
{
   const int kind = pons_c2_nir_kind(nir);
   if (!kind || __atomic_load_n(&shader->pons_c2, __ATOMIC_ACQUIRE))
      return;
   struct pons_c2_fs_ext *ext =
      (struct pons_c2_fs_ext *) calloc(1, sizeof(struct pons_c2_fs_ext));
   if (!ext)
      return;
   ext->dev = dev;
   ext->kind = (uint8_t) kind;
   ext->nir = nir_shader_clone(NULL, nir);
   ext->set_mask = pons_c2_set_mask(nir);
   ext->key = *key;
   ext->ir3_key = *ir3_key;
   ext->nir_options = *nir_options;
   ext->const_allocs = *const_allocs;
   ext->const_state = shader->const_state;
   memcpy(ext->dynamic_descriptor_sizes, shader->dynamic_descriptor_sizes,
          sizeof(ext->dynamic_descriptor_sizes));
   ext->active_desc_sets = shader->active_desc_sets;
   ext->per_layer_viewport = shader->per_layer_viewport;
   memcpy(ext->fs_snap, &shader->fs, sizeof(ext->fs_snap));
   ext->lay_nsets = (uint8_t) layout->num_sets;
   for (unsigned i = 0; i < layout->num_sets; i++) {
      if (!layout->set[i].layout)
         ext->lay_holes |= (uint8_t) (1u << i);
   }
   {
      std::lock_guard<std::mutex> g(s_c2.mtx);
      ext->id = ++s_c2.next_id;
      s_c2.exts.push_back(ext);
   }
   __atomic_store_n(&shader->pons_c2, (void *) ext, __ATOMIC_RELEASE);
   fprintf(stderr, "[TU_FUSE_BLOOM] captured %s FS NIR #%llu (float_controls=0x%x, layout %s "
           "nsets=%u holes=0x%x%s, reads sets 0x%x)\n",
           kind == 1 ? "producer" : kind == 3 ? "MB producer (C2b)" : "consumer",
           (unsigned long long) ext->id, (unsigned) nir->info.float_controls_execution_mode,
           ext->lay_holes ? "independent" : "merged", (unsigned) ext->lay_nsets,
           (unsigned) ext->lay_holes,
           layout->num_sets > pons_c2_set_idx(dev) ? ", WARNING: layout includes set S" : "",
           (unsigned) ext->set_mask);
}

void
pons_c2_ext_free(struct tu_device *dev, void *p)
{
   struct pons_c2_fs_ext *ext = (struct pons_c2_fs_ext *) p;
   if (!ext)
      return;
   {
      std::lock_guard<std::mutex> g(s_c2.mtx);
      for (size_t i = 0; i < s_c2.exts.size(); i++) {
         if (s_c2.exts[i] == ext) {
            s_c2.exts.erase(s_c2.exts.begin() + i);
            break;
         }
      }
   }
   pons_fuse_prog_cache_finish(dev, &ext->progs);
   for (unsigned i = 0; i < ext->nfused; i++) {
      if (ext->fused[i].sh)
         vk_pipeline_cache_object_unref(&dev->vk, &ext->fused[i].sh->base);
   }
   ralloc_free(ext->nir_b);
   ralloc_free(ext->nir);
   free(ext);
}

void *
pons_c2_detach(struct tu_shader *s)
{
   if (!s)
      return NULL;
   return __atomic_exchange_n(&s->pons_c2, (void *) NULL, __ATOMIC_ACQ_REL);
}

void
pons_c2_attach(struct tu_device *dev, struct tu_shader *s, void *ext)
{
   if (!ext)
      return;
   void *expected = NULL;
   if (!s || !__atomic_compare_exchange_n(&s->pons_c2, &expected, ext, false,
                                          __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
      pons_c2_ext_free(dev, ext);
}

/* draw-time facts about a C2 FS: kind (0 none), id, sets read, layout */
int
pons_c2_fs_info(const struct tu_shader *fs, uint64_t *id, uint32_t *set_mask,
                bool *indep)
{
   const struct pons_c2_fs_ext *ext = fs ?
      (const struct pons_c2_fs_ext *) __atomic_load_n(&fs->pons_c2, __ATOMIC_ACQUIRE) :
      NULL;
   if (!ext)
      return 0;
   *id = ext->id;
   *set_mask = ext->set_mask;
   *indep = ext->lay_holes != 0;
   return ext->kind;
}

static struct ir3_shader_options
pons_c2_ir3_options(const struct pons_c2_fs_ext *e, struct ir3_shader_nir_options &no)
{
   const struct ir3_shader_options options = {
      .api_wavesize = e->key.api_wavesize,
      .real_wavesize = e->key.real_wavesize,
      .push_consts_type = e->const_state.push_consts.type,
      .push_consts_base = e->const_state.push_consts.lo_dwords,
      .push_consts_dwords = e->const_state.push_consts.dwords,
      .const_allocs = e->const_allocs,
      .nir_options = no,
   };
   return options;
}

/* s_c2.mtx held.  The producer NIR as its own compile has it right before
 * the variant is compiled: ir3_finalize_nir (+ the SSBO descriptor lowering
 * the tail runs) and ir3_nir_post_finalize, same compiler, same options. */
static const nir_shader *
pons_c2_stage_b_locked(struct pons_c2_fs_ext *e, const char **why)
{
   if (e->nir_b)
      return e->nir_b;
   if (e->nir_b_why[0]) {
      *why = e->nir_b_why;
      return NULL;
   }
   struct tu_device *dev = e->dev;
   if (dev->physical_device->compiler_options.enable_ssbo_emulation) {
      snprintf(e->nir_b_why, sizeof(e->nir_b_why), "SSBO emulation is on");
      *why = e->nir_b_why;
      return NULL;
   }
   nir_shader *n = nir_shader_clone(NULL, e->nir);
   struct ir3_shader_nir_options no = e->nir_options;
   ir3_finalize_nir(dev->compiler, &no, n);
   NIR_PASS(_, n, tu_nir_lower_ssbo_descriptor, dev);
   const struct ir3_shader_options options = pons_c2_ir3_options(e, no);
   struct ir3_shader *sh = ir3_shader_from_nir(dev->compiler, n, &options);
   ir3_nir_post_finalize(sh);
   e->nir_b = nir_shader_clone(NULL, sh->nir);
   ir3_shader_destroy(sh);   /* frees n */
   return e->nir_b;
}

struct pons_c2_hook_ctx {
   const nir_shader *prod_b;
   uint32_t slots;                        /* PONS v127c: producer set -> slot */
   unsigned tex_set, tex_desc, rb;
   bool probe;
   /* PONS v130 C2b: MB#2 stage B (NULL: C2 only) */
   const nir_shader *mb_b;
   uint32_t mb_slots;
   unsigned mb_set, mb_desc;
   bool mb_probe;
   char why[400];
};

/* pons_tu_shader_create_tail hook: consumer post_finalize on its own, then
 * the stage-B splice; create_variant then skips post_finalize. */
static bool
pons_c2_tail_hook(struct ir3_shader *ir3, void *data)
{
   struct pons_c2_hook_ctx *c = (struct pons_c2_hook_ctx *) data;
   ir3_nir_post_finalize(ir3);
   ir3->nir_finalized = true;
   if (!pons_c2_splice(ir3->nir, c->prod_b, c->slots, c->tex_set, c->tex_desc,
                       c->rb, c->probe, c->why, sizeof(c->why)))
      return false;
   if (!c->mb_b)
      return true;
   /* PONS v130 C2b: then MB#2 into the C2-spliced consumer */
   size_t l = strlen(c->why);
   if (l + 8 < sizeof(c->why)) {
      memcpy(c->why + l, " | C2b ", 8);
      l += 7;
   } else {
      l = 0;
   }
   return pons_c2b_splice(ir3->nir, c->mb_b, c->mb_slots, c->mb_set, c->mb_desc, c->rb,
                          c->mb_probe, c->why + l, sizeof(c->why) - l);
}

/* s_c2.mtx held.  Fused (or G2 probe) consumer for (producer, set, desc,
 * producer set -> bindless slot map). */
static struct tu_shader *
pons_c2_build_locked(struct pons_c2_fs_ext *ext, uint64_t prod_id, unsigned tex_set,
                     unsigned tex_desc, uint32_t slots, bool probe,
                     uint64_t mb_id, unsigned mb_set, unsigned mb_desc, uint32_t mb_slots,
                     bool mb_probe, const char **why_out)
{
   /* PONS v130 C2b: mb_id != 0: + MB#2 */
   const char *lbl = mb_id ? (mb_probe ? "MB probe" : "fused+MB") : probe ? "probe" : "fused";
   *why_out = NULL;
   /* PONS v127c: an injective map of at least one set onto slots < MAX_SETS */
   const uint32_t smask = pons_c2_slot_mask(slots);
   unsigned nmapped = 0;
   for (unsigned s = 0; s < 8; s++)
      nmapped += pons_c2_slot(slots, s) != PONS_C2_NO_SLOT ? 1 : 0;
   if (tex_set >= MAX_SETS || tex_desc > 0xffff || !smask || (smask >> MAX_SETS) ||
       util_bitcount(smask) != nmapped) {
      *why_out = "bad fused variant key";
      return NULL;
   }
   if (mb_id) {   /* PONS v130 C2b: MB slots injective, disjoint from the bloom ones */
      const uint32_t mmask = pons_c2_slot_mask(mb_slots);
      unsigned nm = 0;
      for (unsigned s = 0; s < 8; s++)
         nm += pons_c2_slot(mb_slots, s) != PONS_C2_NO_SLOT ? 1 : 0;
      if (mb_set >= MAX_SETS || mb_desc > 0xffff || !mmask || (mmask >> MAX_SETS) ||
          util_bitcount(mmask) != nm || (mmask & smask) || (probe && mb_probe)) {
         *why_out = "bad fused+MB variant key";
         return NULL;
      }
   } else {
      mb_slots = 0;
      mb_set = mb_desc = 0;
      mb_probe = false;
   }
   for (unsigned i = 0; i < ext->nfused; i++) {
      struct pons_c2_fused_entry *f = &ext->fused[i];
      if (f->prod_id == prod_id && f->set == tex_set && f->desc == tex_desc &&
          f->slots == slots && f->probe == (probe ? 1 : 0) &&
          f->mb_id == mb_id && f->mb_slots == mb_slots && f->mb_set == mb_set &&
          f->mb_desc == mb_desc && f->mb_probe == (mb_probe ? 1 : 0)) {   /* PONS v130 C2b */
         if (!f->sh)
            *why_out = f->why;
         return f->sh;
      }
   }
   struct pons_c2_fs_ext *prod = NULL;
   for (struct pons_c2_fs_ext *e : s_c2.exts) {
      if (e->id == prod_id && e->kind == 1)
         prod = e;
   }
   if (!prod) {
      *why_out = "producer capture is gone";
      return NULL;
   }
   if (ext->nfused >= ARRAY_SIZE(ext->fused)) {
      *why_out = "fused variant cache full";
      return NULL;
   }
   struct pons_c2_fused_entry *e = &ext->fused[ext->nfused++];
   memset(e, 0, sizeof(*e));
   e->prod_id = prod_id;
   e->slots = slots;
   e->set = (uint8_t) tex_set;
   e->desc = (uint16_t) tex_desc;
   e->probe = probe ? 1 : 0;
   e->mb_id = mb_id;   /* PONS v130 C2b */
   e->mb_slots = mb_slots;
   e->mb_set = (uint8_t) mb_set;
   e->mb_desc = (uint16_t) mb_desc;
   e->mb_probe = mb_probe ? 1 : 0;
   const char *bwhy = NULL;
   const nir_shader *pb = pons_c2_stage_b_locked(prod, &bwhy);
   if (!pb) {
      snprintf(e->why, sizeof(e->why), "producer stage B: %s", bwhy ? bwhy : "?");
      *why_out = e->why;
      return NULL;
   }
   const nir_shader *mbb = NULL;   /* PONS v130 C2b */
   if (mb_id) {
      struct pons_c2_fs_ext *mb = NULL;
      for (struct pons_c2_fs_ext *x : s_c2.exts) {
         if (x->id == mb_id && x->kind == 3)
            mb = x;
      }
      if (!mb) {
         snprintf(e->why, sizeof(e->why), "MB producer capture is gone");
         *why_out = e->why;
         return NULL;
      }
      mbb = pons_c2_stage_b_locked(mb, &bwhy);
      if (!mbb) {
         snprintf(e->why, sizeof(e->why), "MB producer stage B: %s", bwhy ? bwhy : "?");
         *why_out = e->why;
         return NULL;
      }
   }
   struct tu_device *dev = ext->dev;
   struct pons_c2_hook_ctx hc = {};
   hc.prod_b = pb;
   hc.slots = slots;
   hc.tex_set = tex_set;
   hc.tex_desc = tex_desc;
   hc.rb = pons_c2_rb();
   hc.probe = probe;
   hc.mb_b = mbb;   /* PONS v130 C2b */
   hc.mb_slots = mb_slots;
   hc.mb_set = mb_set;
   hc.mb_desc = mb_desc;
   hc.mb_probe = mb_probe;
   static const char obj_key[] = "pons-v127-c2-fused-fs";
   struct tu_shader *sh = tu_shader_init(dev, obj_key, sizeof(obj_key));
   if (!sh) {
      snprintf(e->why, sizeof(e->why), "out of memory");
      *why_out = e->why;
      return NULL;
   }
   sh->const_state = ext->const_state;
   memcpy(sh->dynamic_descriptor_sizes, ext->dynamic_descriptor_sizes,
          sizeof(sh->dynamic_descriptor_sizes));
   sh->active_desc_sets = ext->active_desc_sets | (uint8_t) pons_c2_slot_mask(slots) |
                          (uint8_t) (mb_id ? pons_c2_slot_mask(mb_slots) : 0);   /* v130 C2b */
   sh->per_layer_viewport = ext->per_layer_viewport;
   memcpy(&sh->fs, ext->fs_snap, sizeof(sh->fs));
   struct ir3_shader_nir_options no = ext->nir_options;
   struct ir3_const_allocations ca = ext->const_allocs;
   nir_shader *n = nir_shader_clone(NULL, ext->nir);
   char sm[96];
   pons_c2_slots_str(slots, sm, sizeof(sm));
   int64_t t0 = os_time_get_nano();
   /* n is consumed; on failure sh is freed by the tail */
   VkResult r = pons_tu_shader_create_tail(dev, sh, n, &ext->key, &ext->ir3_key,
                                           no, ca, false, pons_c2_tail_hook, &hc);
   if (r != VK_SUCCESS) {
      snprintf(e->why, sizeof(e->why), "%s", hc.why[0] ? hc.why : "ir3 compile/upload failed");
      fprintf(stderr, "[TU_FUSE_BLOOM] %s consumer #%llu (prod #%llu, set %u, desc %u, "
              "slots %s) NOT built: %s\n", lbl,
              (unsigned long long) ext->id, (unsigned long long) prod_id, tex_set, tex_desc,
              sm, e->why);
      *why_out = e->why;
      return NULL;
   }
   const struct ir3_info *in = &sh->variant->info;
   fprintf(stderr, "[TU_FUSE_BLOOM] %s consumer #%llu (prod #%llu, layout %s nsets=%u) built "
           "in %.1f ms (%s): instrs=%u pre=%u nops=%u constlen=%u max_reg=%d max_hreg=%d "
           "waves=%d stp=%u safe_const=%d\n", lbl,
           (unsigned long long) ext->id, (unsigned long long) prod_id,
           ext->lay_holes ? "independent" : "merged", (unsigned) ext->lay_nsets,
           (os_time_get_nano() - t0) / 1e6, hc.why, in->instrs_count,
           in->preamble_instrs_count, in->nops_count, in->constlen, (int) in->max_reg,
           (int) in->max_half_reg, (int) in->max_waves, in->stp_count,
           sh->safe_const_variant ? 1 : 0);
   e->sh = sh;
   return sh;
}

const struct tu_program_state *
pons_c2_fused_program(struct tu_device *dev, struct tu_shader *fs, uint64_t prod_id,
                      unsigned tex_set, unsigned tex_desc, uint32_t slots, bool probe,
                      struct tu_shader *const *bound, struct tu_shader **fused_out,
                      const char **why)
{
   struct pons_c2_fs_ext *ext =
      (struct pons_c2_fs_ext *) __atomic_load_n(&fs->pons_c2, __ATOMIC_ACQUIRE);
   *fused_out = NULL;
   if (!ext || ext->kind != 2) {
      *why = "consumer FS has no C2 data";
      return NULL;
   }
   std::lock_guard<std::mutex> g(s_c2.mtx);
   const char *bwhy = NULL;
   struct tu_shader *fused = pons_c2_build_locked(ext, prod_id, tex_set, tex_desc, slots,
                                                  probe, 0, 0, 0, 0, false, &bwhy);
   if (!fused) {
      *why = (bwhy && bwhy[0]) ? bwhy : "fused FS variant not built";
      return NULL;
   }
   const struct tu_program_state *p =
      pons_fuse_prog_lookup(dev, &ext->progs, fused, bound, why);
   if (p)
      *fused_out = fused;
   return p;
}
/* PONS v130 C2b: C2's fused consumer + MB#2 (same capture, cache, program
 * lookup; the variant key carries the MB producer, its RT read and slots) */
const struct tu_program_state *
pons_c2b_fused_program(struct tu_device *dev, struct tu_shader *fs, uint64_t prod_id,
                       unsigned tex_set, unsigned tex_desc, uint32_t slots,
                       uint64_t mb_id, unsigned mb_set, unsigned mb_desc, uint32_t mb_slots,
                       bool mb_probe, struct tu_shader *const *bound,
                       struct tu_shader **fused_out, const char **why)
{
   struct pons_c2_fs_ext *ext =
      (struct pons_c2_fs_ext *) __atomic_load_n(&fs->pons_c2, __ATOMIC_ACQUIRE);
   *fused_out = NULL;
   if (!ext || ext->kind != 2) {
      *why = "consumer FS has no C2 data";
      return NULL;
   }
   if (!mb_id) {
      *why = "no MB producer";
      return NULL;
   }
   std::lock_guard<std::mutex> g(s_c2.mtx);
   const char *bwhy = NULL;
   struct tu_shader *fused = pons_c2_build_locked(ext, prod_id, tex_set, tex_desc, slots, false,
                                                  mb_id, mb_set, mb_desc, mb_slots, mb_probe,
                                                  &bwhy);
   if (!fused) {
      *why = (bwhy && bwhy[0]) ? bwhy : "fused+MB FS variant not built";
      return NULL;
   }
   const struct tu_program_state *p =
      pons_fuse_prog_lookup(dev, &ext->progs, fused, bound, why);
   if (p)
      *fused_out = fused;
   return p;
}
/* ==== end PONS v127 C2 (shader side) ===================================== */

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

static unsigned
pons_csf_ssr_rtz(void)
{
   static int s = -1;
   if (s < 0)
      s = pons_c1_env_int("TU_FUSE_SSR_RTZ", 0) ? 1 : 0;
   return (unsigned) s;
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
   nir_shader *nir_b;   /* PONS v134: stage-B NIR (post ir3_nir_post_finalize) */
   char nir_b_why[96];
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

/* ==== PONS v134 CSF core (Stage-B pure NIR; shared verbatim with v134_offline) ==== */
static bool
pons_csf_splice(nir_shader *cons, const nir_shader *prod, uint32_t slots,
                unsigned prod_uav_set, unsigned prod_uav_desc,
                unsigned tex_set, unsigned tex_desc,
                unsigned quant, unsigned unorm_round, unsigned fp16_rtz,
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
            if ((ii->src[3].ssa->bit_size != 32 && ii->src[3].ssa->bit_size != 16) ||
                ii->src[3].ssa->num_components != 4) {
               bad = "producer UAV store is not fp16/fp32 vec4";
               break;
            }
            nir_builder sb = nir_builder_at(nir_before_instr(in));
            nir_def *val = ii->src[3].ssa;
            if (val->bit_size == 16) {
               nir_def *c[4];
               for (unsigned k = 0; k < 4; k++)
                  c[k] = nir_f2f32(&sb, nir_channel(&sb, val, k));
               val = nir_vec(&sb, c, 4);
            }
            nir_store_var(&sb, out_var, val, 0xf);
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
      nir_def *comp[4];
      for (unsigned c = 0; c < txl->def.num_components; c++) {
         nir_def *vc = nir_channel(&b, v, c);
         nir_def *q16 = fp16_rtz ? nir_f2f16_rtz(&b, vc) : nir_f2f16_rtne(&b, vc);
         comp[c] = txl->def.bit_size == 16 ? q16 : nir_f2f32(&b, q16);
      }
      rep = nir_vec(&b, comp, txl->def.num_components);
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
   snprintf(why, wl, "ok: CS stage-B splice %u instrs/%u blks (%u stores -> SSA), prod set->slot %s, quant=%u rtz=%u",
            ncl, nblk, nstores, pons_c2_slots_str(slots, sm, sizeof(sm)), quant, fp16_rtz);
   ralloc_free(pc);
   return true;
}
/* ==== end PONS v134 CSF core ============================================ */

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
   ralloc_free(ext->nir_b);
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

static struct ir3_shader_options
pons_csf_ir3_options(const struct pons_csf_ext *e, struct ir3_shader_nir_options no)
{
   const struct ir3_shader_options options = {
      .api_wavesize = e->key.api_wavesize,
      .real_wavesize = e->key.real_wavesize,
      .push_consts_type = e->const_state.push_consts.type,
      .push_consts_base = e->const_state.push_consts.lo_dwords,
      .push_consts_dwords = e->const_state.push_consts.dwords,
      .const_allocs = e->const_allocs,
      .nir_options = no,
   };
   return options;
}

/* s_csf.mtx held.  PONS v134: Stage-B producer NIR (post ir3_finalize_nir +
 * tu_nir_lower_ssbo_descriptor + ir3_nir_post_finalize on the producer ALONE),
 * matching pons_c2_stage_b_locked so all per-shader CS optimizer passes run
 * identically on standalone and fused compiles. */
static const nir_shader *
pons_csf_stage_b_locked(struct pons_csf_ext *e, const char **why)
{
   if (e->nir_b)
      return e->nir_b;
   if (e->nir_b_why[0]) {
      *why = e->nir_b_why;
      return NULL;
   }
   struct tu_device *dev = e->dev;
   if (dev->physical_device->compiler_options.enable_ssbo_emulation) {
      snprintf(e->nir_b_why, sizeof(e->nir_b_why), "SSBO emulation is on");
      *why = e->nir_b_why;
      return NULL;
   }
   nir_shader *n = nir_shader_clone(NULL, e->nir);
   struct ir3_shader_nir_options no = e->nir_options;
   ir3_finalize_nir(dev->compiler, &no, n);
   NIR_PASS(_, n, tu_nir_lower_ssbo_descriptor, dev);
   const struct ir3_shader_options options = pons_csf_ir3_options(e, no);
   struct ir3_shader *sh = ir3_shader_from_nir(dev->compiler, n, &options);
   ir3_nir_post_finalize(sh);
   e->nir_b = nir_shader_clone(NULL, sh->nir);
   ir3_shader_destroy(sh);   /* frees n */
   return e->nir_b;
}

struct pons_csf_hook_ctx {
   const nir_shader *prod_b;
   uint32_t slots;
   unsigned prod_uav_set, prod_uav_desc;
   unsigned tex_set, tex_desc;
   unsigned quant;
   unsigned unorm_round;
   unsigned fp16_rtz;
   char why[220];
};

/* PONS v134: pons_tu_shader_create_tail hook: run ir3_nir_post_finalize on the
 * consumer ALONE, mark nir_finalized = true, then splice Stage-B producer NIR. */
static bool
pons_csf_tail_hook(struct ir3_shader *ir3, void *data)
{
   struct pons_csf_hook_ctx *c = (struct pons_csf_hook_ctx *) data;
   ir3_nir_post_finalize(ir3);
   ir3->nir_finalized = true;
   return pons_csf_splice(ir3->nir, c->prod_b, c->slots,
                          c->prod_uav_set, c->prod_uav_desc,
                          c->tex_set, c->tex_desc,
                          c->quant, c->unorm_round, c->fp16_rtz,
                          c->why, sizeof(c->why));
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

   const char *bwhy = NULL;
   const nir_shader *pb = pons_csf_stage_b_locked(pext, &bwhy);
   if (!pb) {
      snprintf(e->why, sizeof(e->why), "producer stage B: %s", bwhy ? bwhy : "?");
      fprintf(stderr, "[%s] fused CS NOT built: %s\n",
              k_pons_csf_pairs[cext->pair].name, e->why);
      return NULL;
   }

   struct pons_csf_hook_ctx hc = {};
   hc.prod_b = pb;
   hc.slots = slots;
   hc.prod_uav_set = prod_uav_set;
   hc.prod_uav_desc = prod_uav_desc;
   hc.tex_set = tex_set;
   hc.tex_desc = tex_desc;
   hc.quant = k_pons_csf_pairs[cext->pair].quant;
   hc.unorm_round = (unsigned) pons_c1_env_int("TU_FUSE_SSAO_ROUND", 0);
   hc.fp16_rtz = pons_csf_ssr_rtz();

   static const char obj_key[] = "pons-v134-csf-fused-cs";
   struct tu_shader *sh = tu_shader_init(dev, obj_key, sizeof(obj_key));
   if (!sh) {
      snprintf(e->why, sizeof(e->why), "out of memory");
      return NULL;
   }
   sh->const_state = cext->const_state;
   memcpy(sh->dynamic_descriptor_sizes, cext->dynamic_descriptor_sizes,
          sizeof(sh->dynamic_descriptor_sizes));
   sh->active_desc_sets = cext->active_desc_sets | (uint8_t) pons_c2_slot_mask(slots);

   struct ir3_shader_nir_options no = cext->nir_options;
   struct ir3_const_allocations ca = cext->const_allocs;
   nir_shader *n = nir_shader_clone(NULL, cext->nir);
   int64_t t0 = os_time_get_nano();
   /* n is consumed; on failure sh is freed by the tail */
   VkResult r = pons_tu_shader_create_tail(dev, sh, n, &cext->key, &cext->ir3_key,
                                           no, ca, false, pons_csf_tail_hook, &hc);
   if (r != VK_SUCCESS) {
      snprintf(e->why, sizeof(e->why), "%s", hc.why[0] ? hc.why : "ir3 compile/upload failed");
      fprintf(stderr, "[%s] fused CS NOT built: %s\n",
              k_pons_csf_pairs[cext->pair].name, e->why);
      return NULL;
   }
   const struct ir3_info *in = &sh->variant->info;
   fprintf(stderr, "[%s] fused CS built in %.1f ms (%s): waves=%d max_reg=%d "
           "max_hreg=%d instrs=%u pre=%u nops=%u constlen=%u stp=%u ldp=%u\n",
           k_pons_csf_pairs[cext->pair].name, (os_time_get_nano() - t0) / 1e6, hc.why,
           (int) in->max_waves, (int) in->max_reg, (int) in->max_half_reg,
           in->instrs_count, in->preamble_instrs_count, in->nops_count,
           in->constlen, in->stp_count, in->ldp_count);
   e->sh = sh;
   *why_out = NULL;
   return sh;
}
/* ==== end PONS v131 CS (shader side) ====================================== */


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

/* PONS v122 C1: the back half of tu_shader_create() (ir3_finalize_nir ..
 * tu_upload_shader), moved verbatim into its own function so that the fused
 * tonemap FS can be compiled from a captured post-lowering NIR.  On failure the
 * shader is freed exactly like before. */
static VkResult
pons_tu_shader_create_tail(struct tu_device *dev,
                           struct tu_shader *shader,
                           nir_shader *nir,
                           const struct tu_shader_key *key,
                           const struct ir3_shader_key *ir3_key,
                           struct ir3_shader_nir_options &nir_options,
                           struct ir3_const_allocations &const_allocs,
                           bool executable_info,
                           pons_tail_hook_fn pons_hook,
                           void *pons_hook_data)
{
   ir3_finalize_nir(dev->compiler, &nir_options, nir);

   /* This has to happen after finalizing, so that we know the final bitsize
    * after vectorizing.
    */
   NIR_PASS(_, nir, tu_nir_lower_ssbo_descriptor, dev);

   if (dev->physical_device->compiler_options.enable_ssbo_emulation) {
      nir_lower_ssbo_options options = {
         .native_offset = true,
         .min_ssbo_size = dev->compiler->info->props.max_storage_buffer_range_bytes,
         .bounds_check = true,
      };

      NIR_PASS(_, nir, nir_lower_ssbo, &options);

      struct lower_ssbo_address_size_state lower_ssbo_state = {
         .dev = dev,
         .shader = shader,
      };
      NIR_PASS(_, nir, tu_nir_lower_ssbo_address_size, &lower_ssbo_state);
   }

   const struct ir3_shader_options options = {
      .api_wavesize = key->api_wavesize,
      .real_wavesize = key->real_wavesize,
      .push_consts_type = shader->const_state.push_consts.type,
      .push_consts_base = shader->const_state.push_consts.lo_dwords,
      .push_consts_dwords = shader->const_state.push_consts.dwords,
      .const_allocs = const_allocs,
      .nir_options = nir_options,
   };

   struct ir3_shader *ir3_shader =
      ir3_shader_from_nir(dev->compiler, nir, &options);

   if (pons_hook && !pons_hook(ir3_shader, pons_hook_data)) {   /* PONS v127 C2 */
      ir3_shader_destroy(ir3_shader);
      vk_free(&dev->vk.alloc, shader);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   bool pons_want_disasm = executable_info;
   const char *pons_dump_cs = getenv("TU_DUMP_CS_SHA1");
   const char *pons_dump_any = getenv("TU_DUMP_ANY_SHA1");
   if (pons_dump_cs && pons_dump_cs[0] && nir->info.stage == MESA_SHADER_COMPUTE)
      pons_want_disasm = true;
   auto pons_csv_match = [](const char *csv, const char *blake3, const char *name) -> bool {
      if (!csv || !csv[0])
         return false;
      if (strcmp(csv, "all") == 0)
         return true;
      const char *p = csv;
      while (*p) {
         const char *comma = strchr(p, ',');
         size_t len = comma ? (size_t)(comma - p) : strlen(p);
         if (len > 0 && len < 128) {
            char tok[128];
            memcpy(tok, p, len);
            tok[len] = '\0';
            if ((blake3 && strncmp(blake3, tok, len) == 0) ||
                (name && strstr(name, tok) != NULL))
               return true;
         }
         if (!comma)
            break;
         p = comma + 1;
      }
      return false;
   };
   if (pons_csv_match(pons_dump_any, NULL, nir->info.name))
      pons_want_disasm = true;

   shader->variant =
      ir3_shader_create_variant(ir3_shader, ir3_key, pons_want_disasm);
   bool pons_match_cs = (pons_dump_cs && pons_dump_cs[0] && shader->variant &&
       shader->variant->type == MESA_SHADER_COMPUTE &&
       pons_csv_match(pons_dump_cs, shader->variant->blake3_str, nir->info.name));
   bool pons_match_any = (shader->variant &&
       pons_csv_match(pons_dump_any, shader->variant->blake3_str, nir->info.name));
   if (pons_match_cs || pons_match_any) {
      const struct ir3_shader_variant *dv = shader->variant;
      const struct ir3_info *din = &dv->info;
      FILE *df = fopen("/data/user/0/io.github.pons/cache/amphora-tmp/cs_dump.txt", "a");
      if (df) {
         fprintf(df, "================ CS blake3=%s ================\n", dv->blake3_str);
         fprintf(df, "local_size=%ux%ux%u shared_size=%u pvtmem=%u constlen=%u max_reg=%d max_hreg=%d waves=%d dbl_ts=%d early_pre=%d\n",
                 dv->local_size[0], dv->local_size[1], dv->local_size[2],
                 dv->shared_size, dv->pvtmem_size, din->constlen,
                 (int)din->max_reg, (int)din->max_half_reg, (int)din->max_waves,
                 din->double_threadsize ? 1 : 0, din->early_preamble ? 1 : 0);
         fprintf(df, "instrs=%u pre=%u nops=%u mov=%u stp=%u ldp=%u ss=%u sy=%u sstall=%u systall=%u\n",
                 din->instrs_count, din->preamble_instrs_count, din->nops_count,
                 din->mov_count, din->stp_count, din->ldp_count,
                 din->ss, din->sy, din->sstall, din->systall);
         if (dv->disasm_info.nir)
            fprintf(df, "--- NIR ---\n%s\n", dv->disasm_info.nir);
         if (dv->disasm_info.disasm)
            fprintf(df, "--- IR3 DISASM ---\n%s\n", dv->disasm_info.disasm);
         fclose(df);
      }
   }
   {
      static int s_audit = -1;
      static FILE *s_af = NULL;
      if (s_audit < 0) {
         const char *v = getenv("TU_IR3_AUDIT");
         s_audit = (v && v[0] == '1') ? 1 : 0;
         if (s_audit) {
            const char *ap = getenv("TU_IR3_AUDIT_PATH");
            s_af = fopen(ap ? ap : "/data/user/0/io.github.pons/cache/amphora-tmp/ir3_audit.tsv", "w");
            if (s_af) {
               fprintf(s_af, "stage\tinstrs\tpreamble\tnops\tmov\tstp\tldp\tmax_reg\tmax_hreg\tconstlen\twaves\tss\tsy\tsstall\tsystall\tpvtmem\tearly_pre\tprefetch\tsafe_const\traw_fp\traw_sp\tname\tblake3\n");
               fflush(s_af);
            }
         }
      }
      if (s_audit && s_af && shader->variant) {
         const struct ir3_shader_variant *v = shader->variant;
         const struct ir3_info *in = &v->info;
         fprintf(s_af, "%d\t%u\t%u\t%u\t%u\t%u\t%u\t%d\t%d\t%u\t%d\t%u\t%u\t%u\t%u\t%u\t%d\t%u\t%d\t%u\t%u\t%s\t%.12s\n",
                 (int)v->type, in->instrs_count, in->preamble_instrs_count,
                 in->nops_count, in->mov_count, in->stp_count, in->ldp_count,
                 (int)in->max_reg, (int)in->max_half_reg, in->constlen,
                 (int)in->max_waves, in->ss, in->sy, in->sstall, in->systall,
                 v->pvtmem_size, in->early_preamble ? 1 : 0,
                 v->num_sampler_prefetch, ir3_exceeds_safe_constlen(v) ? 1 : 0,
                 (unsigned)v->raw_full_pressure, (unsigned)v->raw_shared_pressure,
                 nir->info.name ? nir->info.name : "?", v->blake3_str);
      }
   }

   if (ir3_exceeds_safe_constlen(shader->variant)) {
      struct ir3_shader_key safe_constlen_key = *ir3_key;
      safe_constlen_key.safe_constlen = true;
      shader->safe_const_variant =
         ir3_shader_create_variant(ir3_shader, &safe_constlen_key,
                                   executable_info);
   }

   ir3_shader_destroy(ir3_shader);

   shader->view_mask = key->multiview_mask;

   switch (shader->variant->type) {
   case MESA_SHADER_TESS_EVAL: {
      const struct ir3_shader_variant *tes = shader->variant;
      if (tes->tess.point_mode) {
         shader->tes.tess_output_lower_left =
            shader->tes.tess_output_upper_left = TESS_POINTS;
      } else if (tes->tess.primitive_mode == TESS_PRIMITIVE_ISOLINES) {
         shader->tes.tess_output_lower_left =
            shader->tes.tess_output_upper_left = TESS_LINES;
      } else if (tes->tess.ccw) {
         /* Tessellation orientation in HW is specified with a lower-left
          * origin, we need to swap them if the origin is upper-left.
          */
         shader->tes.tess_output_lower_left = TESS_CCW_TRIS;
         shader->tes.tess_output_upper_left = TESS_CW_TRIS;
      } else {
         shader->tes.tess_output_lower_left = TESS_CW_TRIS;
         shader->tes.tess_output_upper_left = TESS_CCW_TRIS;
      }

      switch (tes->tess.spacing) {
      case TESS_SPACING_EQUAL:
         shader->tes.tess_spacing = TESS_EQUAL;
         break;
      case TESS_SPACING_FRACTIONAL_ODD:
         shader->tes.tess_spacing = TESS_FRACTIONAL_ODD;
         break;
      case TESS_SPACING_FRACTIONAL_EVEN:
         shader->tes.tess_spacing = TESS_FRACTIONAL_EVEN;
         break;
      case TESS_SPACING_UNSPECIFIED:
      default:
         UNREACHABLE("invalid tess spacing");
      }

      break;
   }
   case MESA_SHADER_FRAGMENT: {
      const struct ir3_shader_variant *fs = shader->variant;
      shader->fs.sample_shading = fs->sample_shading;
      shader->fs.has_fdm = key->fragment_density_map;
      if (fs->has_kill || fs->writes_smask)
         shader->fs.lrz.status |= TU_LRZ_FORCE_DISABLE_WRITE;
      if (fs->no_earlyz)
         shader->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;
      /* FDM isn't compatible with LRZ, because the LRZ image uses the original
       * resolution and we would need to use the low resolution.
       *
       * TODO: Use a patchpoint to only disable LRZ for scaled bins. On a7xx
       * we use GRAS_SC_BIN_CNTL::FORCE_LRZ_DIS instead.
       */
      if (key->fragment_density_map && dev->physical_device->info->chip < 7)
         shader->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;
      if (!fs->fs.early_fragment_tests &&
          (fs->no_earlyz || fs->writes_stencilref)) {
         shader->fs.lrz.force_late_z = true;
      }
      break;
   }
   default:
      break;
   }

   VkResult result = tu_upload_shader(dev, shader);
   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return result;
   }

   return VK_SUCCESS;
}

VkResult
tu_shader_create(struct tu_device *dev,
                 struct tu_shader **shader_out,
                 nir_shader *nir,
                 const struct tu_shader_key *key,
                 const struct tu_shader_info *info,
                 const struct ir3_shader_key *ir3_key,
                 const void *key_data,
                 size_t key_size,
                 struct tu_pipeline_layout *layout,
                 bool executable_info)
{
   struct tu_shader *shader = tu_shader_init(dev, key_data, key_size);

   if (!shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   shader->per_layer_viewport = info->per_layer_viewport;

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->fdm_per_layer) {
      shader->fs.max_fdm_layers = key->max_fdm_layers;
   }

   if (nir->info.stage == MESA_SHADER_FRAGMENT &&
       key->read_only_input_attachments)
      shader->fs.read_only_input_attachments = true;

   for (unsigned i = 0; i < layout->num_sets; i++) {
      if (layout->set[i].layout) {
         shader->dynamic_descriptor_sizes[i] =
            layout->set[i].layout->dynamic_offset_size;
      } else {
         shader->dynamic_descriptor_sizes[i] = -1;
      }
   }

   struct ir3_const_allocations const_allocs = {};
   NIR_PASS(_, nir, tu_lower_io, dev, shader, ir3_key, layout,
            key->read_only_input_attachments, key->dynamic_renderpass,
            &const_allocs);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   struct ir3_shader_nir_options nir_options;
   init_ir3_nir_options(&nir_options, key);

   {
      const char *dump_dir = getenv("TU_DUMP_NIR_DIR");
      /* PONS v121 G0: TU_DUMP_MISSING name match ignores the size threshold. */
      const bool pons_g0_hit =
         (nir->info.stage == MESA_SHADER_FRAGMENT ||
          nir->info.stage == MESA_SHADER_COMPUTE) &&
         pons_g0_match(nir->info.name);
      if (pons_g0_hit && !(dump_dir && dump_dir[0]))
         dump_dir = pons_g0_default_dir();
      if (dump_dir && dump_dir[0]) {
         nir_function_impl *ep = nir_shader_get_entrypoint(nir);
         unsigned ssa_n = ep ? ep->ssa_alloc : 0;
         bool want = pons_g0_hit ||
                     (nir->info.stage == MESA_SHADER_FRAGMENT && ssa_n >= 600) ||
                     (nir->info.stage == MESA_SHADER_COMPUTE && ssa_n >= 100) ||
                     (nir->info.stage == MESA_SHADER_VERTEX && ssa_n >= 80);
         if (want) {
            static uint32_t s_nir_seq = 0;
            uint32_t seq = __sync_fetch_and_add(&s_nir_seq, 1);
            struct ir3_shader_options dump_opts = {
               .api_wavesize = key->api_wavesize,
               .real_wavesize = key->real_wavesize,
               .push_consts_type = shader->const_state.push_consts.type,
               .push_consts_base = shader->const_state.push_consts.lo_dwords,
               .push_consts_dwords = shader->const_state.push_consts.dwords,
               .const_allocs = const_allocs,
               .nir_options = nir_options,
            };
            struct blob b;
            blob_init(&b);
            nir_serialize(&b, nir, false);
            char path[512];
            const char *sname = nir->info.name ? nir->info.name : "unnamed";
            char safe[64];
            unsigned j = 0;
            for (unsigned i = 0; sname[i] && j < 40; i++) {
               char c = sname[i];
               safe[j++] = ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-') ? c : '_';
            }
            safe[j] = '\0';
            snprintf(path, sizeof(path), "%s/%04u_%s.pnir", dump_dir, seq, safe);
            if (pons_g0_hit)
               fprintf(stderr, "[TU_DUMP_MISSING] %s ssa=%u -> %s\n", sname, ssa_n, path);
            FILE *f = fopen(path, "wb");
            if (f) {
               uint32_t magic = 0x504E4952u; /* PNIR */
               uint32_t nir_sz = (uint32_t)b.size;
               fwrite(&magic, 4, 1, f);
               fwrite(&dump_opts, sizeof(dump_opts), 1, f);
               fwrite(ir3_key, sizeof(*ir3_key), 1, f);
               fwrite(&nir_sz, 4, 1, f);
               fwrite(b.data, 1, b.size, f);
               fclose(f);
            }
            blob_finish(&b);
         }
      }
   }

   /* PONS v122 C1: keep the post-lowering NIR of the CAS CS / tonemap FS. */
   if (__builtin_expect(pons_c1_mode() != 0, 0))
      pons_c1_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs,
                      layout);
   /* PONS v127 C2: same for the bloom upsample / bloom composite FS. */
   if (__builtin_expect(pons_c2_mode() != 0, 0))
      pons_c2_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs,
                      layout);
   /* PONS v131 CS: keep pre-finalize NIR of SSR / SSAO CS pairs. */
   if (__builtin_expect(pons_csf_any_mode() != 0, 0))
      pons_csf_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs);
   /* PONS v133 SSR-Blur: capture 0675_cs / 0676_cs post-lowering NIR. */
   if (__builtin_expect(pons_sb_mode() != 0, 0))
      pons_sb_capture(dev, shader, nir, key, ir3_key, &nir_options, &const_allocs,
                      layout);

   VkResult result = pons_tu_shader_create_tail(dev, shader, nir, key, ir3_key,
                                                nir_options, const_allocs,
                                                executable_info);
   if (result != VK_SUCCESS)
      return result;

   *shader_out = shader;
   return VK_SUCCESS;
}

static void
link_opts(nir_shader *shader, void *data)
{
   struct ir3_compiler *compiler = static_cast<struct ir3_compiler *>(data);

   struct ir3_optimize_options optimize_options = {};
   ir3_optimize_loop(compiler, &optimize_options, shader);
}

static void
tu_link_shaders(struct tu_device *dev,
                nir_shader **shaders,
                unsigned shaders_count)
{
   nir_shader *link_shaders[MESA_SHADER_STAGES] = {};
   assert(shaders_count <= ARRAY_SIZE(link_shaders));

   unsigned link_shaders_count = 0;

   for (unsigned i = 0; i < shaders_count; i++) {
      if (shaders[i]) {
         link_shaders[link_shaders_count++] = shaders[i];
      }
   }

   nir_opt_varyings_bulk(link_shaders, link_shaders_count, true, UINT32_MAX,
                         UINT32_MAX, link_opts, dev->compiler, NULL);

   /* We have to make sure nir_recompute_io_bases is called at least once so
    * that num_inputs/num_outputs is correctly set for all shaders.
    * nir_opt_varyings_bulk will do this for us when linking multiple shaders
    * but not when there is only a single shader. Call it manually in that
    * case.
    */
   if (link_shaders_count == 1) {
      NIR_PASS(_, link_shaders[0], nir_recompute_io_bases,
               nir_var_shader_in | nir_var_shader_out);
   }
}

static uint32_t
tu6_get_tessmode(const struct nir_shader *shader)
{
   enum tess_primitive_mode primitive_mode = shader->info.tess._primitive_mode;
   switch (primitive_mode) {
   case TESS_PRIMITIVE_ISOLINES:
      return IR3_TESS_ISOLINES;
   case TESS_PRIMITIVE_TRIANGLES:
      return IR3_TESS_TRIANGLES;
   case TESS_PRIMITIVE_QUADS:
      return IR3_TESS_QUADS;
   case TESS_PRIMITIVE_UNSPECIFIED:
      return IR3_TESS_NONE;
   default:
      UNREACHABLE("bad tessmode");
   }
}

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
                   VkPipelineCreationFeedback *stage_feedbacks)
{
   struct ir3_shader_key ir3_key = {};
   struct tu_shader_info info[MESA_SHADER_STAGES] = {};
   VkResult result = VK_SUCCESS;
   void *mem_ctx = ralloc_context(NULL);

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      const VkPipelineShaderStageCreateInfo *stage_info = stage_infos[stage];
      if (!stage_info)
         continue;

      int64_t stage_start = os_time_get_nano();

      nir[stage] = tu_spirv_to_nir(device, mem_ctx, pipeline_flags,
                                   stage_info, &keys[stage], stage);
      if (!nir[stage]) {
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto fail;
      }

      stage_feedbacks[stage].flags = VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT;
      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   if (nir[MESA_SHADER_GEOMETRY])
      ir3_key.has_gs = true;

   /* On devices without HW multiview support, multiview is emulated by
    * duplicating draws on the CPU and passing the view index as a VS driver
    * param.  Flag the ir3 key so the compiler makes load_view_index read that
    * driver param instead of the HW SYSTEM_VALUE_VIEW_INDEX sysval.
    */
   if (!device->physical_device->info->props.has_hw_multiview) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage < MESA_SHADER_STAGES;
           stage = static_cast<mesa_shader_stage>(stage + 1)) {
         if (keys[stage].multiview_mask) {
            ir3_key.sw_multiview = true;
            break;
         }
      }
   }

   if (nir_initial_disasm) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage < MESA_SHADER_STAGES;
           stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      nir_initial_disasm[stage] =
         nir_shader_as_str(nir[stage], nir_initial_disasm_mem_ctx);
      }
   }

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      int64_t stage_start = os_time_get_nano();

      tu_lower_nir(device, nir[stage], &keys[stage], &ir3_key, &info[stage]);

      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   {
   /* Pons Patch M5: For monolithic depth-only pipelines (e.g. shadow cascades / Z-prepass)
    * where no FS is provided, tu_pipeline later binds device->empty_fs which reads 0 varyings.
    * Link against a temporary empty FS NIR shader so nir_opt_varyings_bulk + ir3_optimize_loop
    * eliminates dead normal/tangent/UV/color varyings and feeding ALU (e.g. skinning normals),
    * while preserving Position/ClipDist/Layer/Viewport and any XFB outputs. */
   nir_shader *pons_dummy_fs = NULL;
   static int s_strip_depth_vs = -1;
   if (s_strip_depth_vs < 0) {
      const char *e = getenv("TU_STRIP_DEPTH_ONLY_VS");
      s_strip_depth_vs = (e && e[0] == '1') ? 1 : 0;
   }
   uint64_t pre_out_mask = 0;
   nir_shader *pre_last_geom = NULL;
   if (s_strip_depth_vs && !nir[MESA_SHADER_FRAGMENT] &&
       !(pipeline_flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) &&
       !(pipeline_flags & VK_PIPELINE_CREATE_2_RETAIN_LINK_TIME_OPTIMIZATION_INFO_BIT_EXT)) {
      if (nir[MESA_SHADER_GEOMETRY]) pre_last_geom = nir[MESA_SHADER_GEOMETRY];
      else if (nir[MESA_SHADER_TESS_EVAL]) pre_last_geom = nir[MESA_SHADER_TESS_EVAL];
      else if (nir[MESA_SHADER_VERTEX]) pre_last_geom = nir[MESA_SHADER_VERTEX];
      if (pre_last_geom && !pre_last_geom->xfb_info) {
         pre_out_mask = pre_last_geom->info.outputs_written;
         nir_builder fs_b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, ir3_get_compiler_options(device->compiler), "pons_empty_link_fs");
         pons_dummy_fs = fs_b.shader;
         nir[MESA_SHADER_FRAGMENT] = pons_dummy_fs;
      }
   }
   tu_link_shaders(device, nir, MESA_SHADER_STAGES);
   if (pons_dummy_fs) {
      nir[MESA_SHADER_FRAGMENT] = NULL;
      ralloc_free(pons_dummy_fs);
      uint64_t post_out_mask = pre_last_geom->info.outputs_written;
      if (pre_out_mask != post_out_mask) {
         static uint32_t stripped_pipes = 0;
         uint32_t cnt = __sync_add_and_fetch(&stripped_pipes, 1);
         if (cnt <= 16 || (cnt % 32) == 0) {
            fprintf(stderr, "[TU_STRIP_DEPTH_VS #%u] stage=%d outputs 0x%llx -> 0x%llx (freed %d slots)\n",
                    cnt, (int)pre_last_geom->info.stage,
                    (unsigned long long)pre_out_mask, (unsigned long long)post_out_mask,
                    __builtin_popcountll(pre_out_mask) - __builtin_popcountll(post_out_mask));
            fflush(stderr);
         }
      }
   }
   }

   if (nir_out) {
      for (mesa_shader_stage stage = MESA_SHADER_VERTEX;
           stage < MESA_SHADER_STAGES; stage = static_cast<mesa_shader_stage>(stage + 1)) {
         if (!nir[stage])
            continue;

         nir_out[stage] = nir_shader_clone(NULL, nir[stage]);
      }
   }

   /* With pipelines, tessellation modes can be set on either shader, for
    * compatibility with HLSL and GLSL, and the driver is supposed to merge
    * them. Shader objects requires modes to be set on at least the TES except
    * for OutputVertices which has to be set at least on the TCS. Make sure
    * all modes are set on the TES when compiling together multiple shaders,
    * and then from this point on we will use the modes in the TES (and output
    * vertices on the TCS).
    */
   if (nir[MESA_SHADER_TESS_EVAL]) {
      nir_shader *tcs = nir[MESA_SHADER_TESS_CTRL];
      nir_shader *tes = nir[MESA_SHADER_TESS_EVAL];

      if (tes->info.tess._primitive_mode == TESS_PRIMITIVE_UNSPECIFIED)
         tes->info.tess._primitive_mode = tcs->info.tess._primitive_mode;

      tes->info.tess.point_mode |= tcs->info.tess.point_mode;
      tes->info.tess.ccw |= tcs->info.tess.ccw;

      if (tes->info.tess.spacing == TESS_SPACING_UNSPECIFIED) {
         tes->info.tess.spacing = tcs->info.tess.spacing;
      }

      if (tcs->info.tess.tcs_vertices_out == 0)
         tcs->info.tess.tcs_vertices_out = tes->info.tess.tcs_vertices_out;

      ir3_key.tessellation = tu6_get_tessmode(tes);
   }

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage])
         continue;

      if (stage > MESA_SHADER_TESS_CTRL) {
         if (stage == MESA_SHADER_FRAGMENT) {
            ir3_key.tcs_store_primid = ir3_key.tcs_store_primid ||
               (nir[stage]->info.inputs_read & VARYING_BIT_PRIMITIVE_ID);
         } else {
            ir3_key.tcs_store_primid = ir3_key.tcs_store_primid ||
               BITSET_TEST(nir[stage]->info.system_values_read, SYSTEM_VALUE_PRIMITIVE_ID);
         }
      }
   }

   /* In the the tess-but-not-FS case we don't know whether the FS will read
    * PrimID so we need to unconditionally store it.
    */
   if (nir[MESA_SHADER_TESS_CTRL] && !nir[MESA_SHADER_FRAGMENT])
      ir3_key.tcs_store_primid = true;

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (!nir[stage] || shaders[stage])
         continue;

      int64_t stage_start = os_time_get_nano();

      unsigned char shader_blake3[BLAKE3_KEY_LEN + 1];
      memcpy(shader_blake3, pipeline_blake3, BLAKE3_KEY_LEN);
      shader_blake3[BLAKE3_KEY_LEN] = static_cast<unsigned char>(stage);

      result = tu_shader_create(device,
                                &shaders[stage], nir[stage], &keys[stage],
                                &info[stage],
                                &ir3_key, shader_blake3, sizeof(shader_blake3),
                                layout, !!nir_initial_disasm);
      if (result != VK_SUCCESS) {
         goto fail;
      }

      stage_feedbacks[stage].duration += os_time_get_nano() - stage_start;
   }

   ralloc_free(mem_ctx);

   return VK_SUCCESS;

fail:
   ralloc_free(mem_ctx);

   for (mesa_shader_stage stage = MESA_SHADER_VERTEX; stage < MESA_SHADER_STAGES;
        stage = static_cast<mesa_shader_stage>(stage + 1)) {
      if (shaders[stage]) {
         tu_shader_destroy(device, shaders[stage]);
      }
      if (nir_out && nir_out[stage]) {
         ralloc_free(nir_out[stage]);
      }
   }

   return result;
}

void
tu_shader_key_subgroup_size(struct tu_shader_key *key,
                            bool allow_varying_subgroup_size,
                            bool require_full_subgroups,
                            const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo *subgroup_info,
                            struct tu_device *dev)
{
   enum ir3_wavesize_option api_wavesize, real_wavesize;
   if (!dev->physical_device->expose_double_threadsize) {
      api_wavesize = IR3_SINGLE_ONLY;
      real_wavesize = IR3_SINGLE_ONLY;
   } else {
      if (allow_varying_subgroup_size) {
         api_wavesize = real_wavesize = IR3_SINGLE_OR_DOUBLE;
      } else {
         if (subgroup_info) {
            if (subgroup_info->requiredSubgroupSize == dev->compiler->info->threadsize_base) {
               api_wavesize = IR3_SINGLE_ONLY;
            } else {
               assert(subgroup_info->requiredSubgroupSize == dev->compiler->info->threadsize_base * 2);
               api_wavesize = IR3_DOUBLE_ONLY;
            }
         } else {
            /* Match the exposed subgroupSize. */
            api_wavesize = IR3_DOUBLE_ONLY;
         }

         if (require_full_subgroups)
            real_wavesize = api_wavesize;
         else if (api_wavesize == IR3_SINGLE_ONLY)
            real_wavesize = IR3_SINGLE_ONLY;
         else
            real_wavesize = IR3_SINGLE_OR_DOUBLE;
      }
   }

   key->api_wavesize = api_wavesize;
   key->real_wavesize = real_wavesize;
}

void
tu_shader_key_robustness(struct tu_shader_key *key,
                         const struct vk_pipeline_robustness_state *rs)
{
   key->robust_storage_access2 =
      (rs->storage_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
   key->robust_uniform_access2 =
      (rs->uniform_buffers == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT);
}

static VkResult
tu_empty_shader_create(struct tu_device *dev,
                       struct tu_shader **shader_out,
                       mesa_shader_stage stage)
{
   struct tu_shader *shader = tu_shader_init(dev, NULL, 0);

   if (!shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   mtx_lock(&dev->pipeline_mutex);
   VkResult result = tu_suballoc_bo_alloc(&shader->bo, &dev->pipeline_suballoc,
                                          32 * 4, 128);
   mtx_unlock(&dev->pipeline_mutex);

   if (result != VK_SUCCESS) {
      vk_free(&dev->vk.alloc, shader);
      return result;
   }

   TU_RMV(cmd_buffer_suballoc_bo_create, dev, &shader->bo);
   tu_cs_init_suballoc(&shader->cs, dev, &shader->bo);

   struct tu_pvtmem_config pvtmem_config = { };

   struct tu_cs sub_cs;
   tu_cs_begin_sub_stream(&shader->cs, 32, &sub_cs);
   TU_CALLX(dev, tu6_emit_variant)(&sub_cs, stage, NULL, &pvtmem_config, 0, 0);
   shader->state = tu_cs_end_draw_state(&shader->cs, &sub_cs);

   *shader_out = shader;
   return VK_SUCCESS;
}

static VkResult
tu_empty_fs_create(struct tu_device *dev, struct tu_shader **shader,
                   bool fragment_density_map)
{
   struct ir3_shader_key key = {};
   const struct ir3_shader_options options = {};
   const nir_shader_compiler_options *nir_options =
      ir3_get_compiler_options(dev->compiler);
   nir_builder fs_b;

   fs_b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, nir_options,
                                         "noop_fs");

   *shader = tu_shader_init(dev, NULL, 0);
   if (!*shader)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   (*shader)->fs.has_fdm = fragment_density_map;
   if (fragment_density_map && dev->physical_device->info->chip < 7)
      (*shader)->fs.lrz.status = TU_LRZ_FORCE_DISABLE_LRZ;

   struct ir3_shader *ir3_shader =
      ir3_shader_from_nir(dev->compiler, fs_b.shader, &options);
   (*shader)->variant = ir3_shader_create_variant(ir3_shader, &key, false);
   ir3_shader_destroy(ir3_shader);

   return tu_upload_shader(dev, *shader);
}

VkResult
tu_init_empty_shaders(struct tu_device *dev)
{
   VkResult result;

   result = tu_empty_shader_create(dev, &dev->empty_tcs, MESA_SHADER_TESS_CTRL);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_shader_create(dev, &dev->empty_tes, MESA_SHADER_TESS_EVAL);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_shader_create(dev, &dev->empty_gs, MESA_SHADER_GEOMETRY);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_fs_create(dev, &dev->empty_fs, false);
   if (result != VK_SUCCESS)
      goto out;

   result = tu_empty_fs_create(dev, &dev->empty_fs_fdm, true);
   if (result != VK_SUCCESS)
      goto out;

   return VK_SUCCESS;

out:
   if (dev->empty_tcs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tcs->base);
   if (dev->empty_tes)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tes->base);
   if (dev->empty_gs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_gs->base);
   if (dev->empty_fs)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs->base);
   if (dev->empty_fs_fdm)
      vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs_fdm->base);
   return result;
}

void
tu_destroy_empty_shaders(struct tu_device *dev)
{
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tcs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_tes->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_gs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs->base);
   vk_pipeline_cache_object_unref(&dev->vk, &dev->empty_fs_fdm->base);
}

void
tu_shader_destroy(struct tu_device *dev,
                  struct tu_shader *shader)
{
   if (shader->pons_c1)   /* PONS v122 C1 */
      pons_c1_ext_free(dev, shader->pons_c1);
   if (shader->pons_c2)   /* PONS v127 C2 */
      pons_c2_ext_free(dev, shader->pons_c2);
   if (shader->pons_csf)  /* PONS v131 CS */
      pons_csf_ext_free(dev, shader->pons_csf);
   if (shader->pons_sb)   /* PONS v133 SSR-Blur */
      pons_sb_ext_free(dev, shader->pons_sb);
   tu_cs_finish(&shader->cs);
   TU_RMV(resource_destroy, dev, &shader->bo);

   mtx_lock(&dev->pipeline_mutex);
   tu_suballoc_bo_free(&dev->pipeline_suballoc, &shader->bo);
   mtx_unlock(&dev->pipeline_mutex);

   if (shader->pvtmem_bo)
      tu_bo_finish(dev, shader->pvtmem_bo);

   if (shader->variant)
      ralloc_free(const_cast<struct ir3_shader_variant *>(shader->variant));
   if (shader->safe_const_variant)
      ralloc_free(const_cast<struct ir3_shader_variant *>(shader->safe_const_variant));

   vk_free(&dev->vk.alloc, shader);
}
