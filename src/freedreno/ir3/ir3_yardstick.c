/* PONS Wave 28: Standalone Adreno 830 (0x44050001) offline ir3 compiler yardstick */
#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/blob.h"
#include "util/ralloc.h"

#include "ir3.h"
#include "ir3_compiler.h"
#include "ir3_nir.h"
#include "ir3_shader.h"

static int
cmp_str(const void *a, const void *b)
{
   return strcmp(*(const char *const *)a, *(const char *const *)b);
}

int
main(int argc, char **argv)
{
   const char *dir_path = NULL;
   const char *filter = NULL;
   int disasm = 0;
   int dump_nir = 0;

   for (int i = 1; i < argc; i++) {
      if (strcmp(argv[i], "--disasm") == 0) {
         disasm = 1;
      } else if (strcmp(argv[i], "--nir") == 0) {
         dump_nir = 1;
      } else if (strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
         filter = argv[++i];
      } else {
         dir_path = argv[i];
      }
   }
   if (!dir_path) {
      fprintf(stderr, "Usage: %s [--filter <substr>] [--disasm] <nir_dir>\n", argv[0]);
      return 1;
   }

   glsl_type_singleton_init_or_ref();
   setvbuf(stdout, NULL, _IOLBF, 0);
   struct fd_dev_id dev_id = { .gpu_id = 0, .chip_id = 0x44050001u };
   const struct fd_dev_info *dev_info = fd_dev_info_raw(&dev_id);
   if (!dev_info) {
      fprintf(stderr, "Failed to get fd_dev_info for Adreno 830\n");
      return 1;
   }
   struct ir3_compiler_options c_opts = {
      .push_ubo_with_preamble = true,
      .disable_cache = true,
      .bindless_fb_read_descriptor = -1,
      .bindless_fb_read_slot = -1,
      .storage_16bit = dev_info->props.storage_16bit,
      .storage_8bit = dev_info->props.storage_8bit,
      .shared_push_consts = true,
      .lower_draw_id = true,
   };
   struct ir3_compiler *compiler = ir3_compiler_create(NULL, &dev_id, dev_info, &c_opts);
   if (!compiler) {
      fprintf(stderr, "ir3_compiler_create failed\n");
      return 1;
   }

   DIR *d = opendir(dir_path);
   if (!d) {
      perror("opendir");
      return 1;
   }
   char **files = NULL;
   size_t nfiles = 0, cap = 0;
   struct dirent *ent;
   while ((ent = readdir(d)) != NULL) {
      size_t len = strlen(ent->d_name);
      if (len < 6 || strcmp(ent->d_name + len - 5, ".pnir") != 0)
         continue;
      if (filter && !strstr(ent->d_name, filter))
         continue;
      if (nfiles == cap) {
         cap = cap ? cap * 2 : 128;
         files = realloc(files, cap * sizeof(*files));
      }
      files[nfiles++] = strdup(ent->d_name);
   }
   closedir(d);
   qsort(files, nfiles, sizeof(*files), cmp_str);

   struct timespec t0, t1;
   clock_gettime(CLOCK_MONOTONIC, &t0);

   unsigned cnt_fs = 0, cnt_cs = 0, cnt_6w = 0, cnt_12w = 0, cnt_spill = 0;
   uint64_t sum_ins = 0, sum_nop = 0, sum_sy = 0, sum_systall = 0, sum_sstall = 0;

   printf("file\tstage\tname\twaves\treg\tinstrs\tpre\tnops\tsy\tsystall\tsstall\tstp\tldp\traw_fp\n");

   for (size_t i = 0; i < nfiles; i++) {
      char path[512];
      snprintf(path, sizeof(path), "%s/%s", dir_path, files[i]);
      FILE *f = fopen(path, "rb");
      if (!f) continue;

      uint32_t magic = 0, nir_sz = 0;
      struct ir3_shader_options opts;
      struct ir3_shader_key key;
      if (fread(&magic, 4, 1, f) != 1 || magic != 0x504E4952u ||
          fread(&opts, sizeof(opts), 1, f) != 1 ||
          fread(&key, sizeof(key), 1, f) != 1 ||
          fread(&nir_sz, 4, 1, f) != 1) {
         fclose(f);
         continue;
      }
      uint8_t *buf = malloc(nir_sz);
      if (fread(buf, 1, nir_sz, f) != nir_sz) {
         free(buf);
         fclose(f);
         continue;
      }
      fclose(f);

      void *mem_ctx = ralloc_context(NULL);
      struct blob_reader br;
      blob_reader_init(&br, buf, nir_sz);
      nir_shader *nir = nir_deserialize(mem_ctx, &compiler->nir_options, &br);
      free(buf);
      if (!nir) {
         ralloc_free(mem_ctx);
         continue;
      }
      const char *sname = nir->info.name ? nir->info.name : "?";
      char sname_copy[64];
      snprintf(sname_copy, sizeof(sname_copy), "%.40s", sname);

      ir3_finalize_nir(compiler, &opts.nir_options, nir);
      if (dump_nir) nir_print_shader(nir, stdout);
      struct ir3_shader *sh = ir3_shader_from_nir(compiler, nir, &opts);
      struct ir3_shader_variant *v = ir3_shader_create_variant(sh, &key, disasm != 0);
      if (v) {
         const struct ir3_info *in = &v->info;
         printf("%s\t%d\t%s\t%d\t%d\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\t%u\n",
                files[i], (int)v->type, sname_copy,
                (int)in->max_waves, (int)in->max_reg,
                in->instrs_count, in->preamble_instrs_count, in->nops_count,
                in->sy, in->systall, in->sstall, in->stp_count, in->ldp_count,
                (unsigned)v->raw_full_pressure);
         if (v->type == MESA_SHADER_FRAGMENT) {
            cnt_fs++;
            if (in->max_waves <= 6) cnt_6w++;
            if (in->max_waves >= 12) cnt_12w++;
         } else if (v->type == MESA_SHADER_COMPUTE) {
            cnt_cs++;
         }
         if (in->stp_count || in->ldp_count) cnt_spill++;
         sum_ins += in->instrs_count;
         sum_nop += in->nops_count;
         sum_sy += in->sy;
         sum_systall += in->systall;
         sum_sstall += in->sstall;
         if (disasm && v->disasm_info.disasm) {
            printf("--- DISASM %s ---\n%s\n", sname_copy, v->disasm_info.disasm);
         }
      }
      ir3_shader_destroy(sh);
      ralloc_free(mem_ctx);
      free(files[i]);
   }
   free(files);

   clock_gettime(CLOCK_MONOTONIC, &t1);
   double ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
   fprintf(stderr,
           "YARDSTICK: shaders=%zu (FS=%u CS=%u) <=6w=%u >=12w=%u spills=%u "
           "ins=%llu nop=%llu sy=%llu systall=%llu sstall=%llu time=%.1fms\n",
           nfiles, cnt_fs, cnt_cs, cnt_6w, cnt_12w, cnt_spill,
           (unsigned long long)sum_ins, (unsigned long long)sum_nop,
           (unsigned long long)sum_sy, (unsigned long long)sum_systall,
           (unsigned long long)sum_sstall, ms);

   ir3_compiler_destroy(compiler);
   return 0;
}
