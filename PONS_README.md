# tedin7/mesa-turnip-a8xx — Mesa 27 Turnip + ir3 Adreno 830 (a8xx) Research Fork

> **Not official — see [Mesa upstream (freedesktop.org)](https://gitlab.freedesktop.org/mesa/mesa).**
> This repository publishes our AI-assisted, silicon-verified Turnip + ir3 optimizations for Qualcomm Adreno 830 (Snapdragon 8 Elite / OnePlus Pad 3, Android 16, no root), running native 3392×2400 Mount & Blade II: Bannerlord (1,130 agents, PC Very High).
>
> **Why no upstream MR on freedesktop.org?** We respect Mesa's contribution policy restricting AI-generated merge requests. Everything here is env-gated (default OFF), verified against a 1,262-shader corpus (`0` errors, `0` spills) and per-pass hardware bit-exact GPU gates on sampled frames, and published cleanly on our own fork so any human maintainer can inspect or cherry-pick the general fixes.

> **Correction (2026-12-10): black grass, now fixed.** A full-frame check late in the battle showed some grass rendering black with colour speckles on this fork (up to ~4% near-black pixels vs ~0.4% on stock). The per-pass checks above did not cover it. An on-device bisect traced it to `ir3_nir_opt_cs_identities` (`TU_CS_OPT` bits 0/1/2/4), which was validated on compute shaders only but also ran on fragment shaders. `pons-patches/v137_cs_identities_compute_only.patch` restricts it to compute: grass is clean again, at the same speed (14.1 avg GPU FPS at 3392×2400, interleaved A/B). Measured 25 s battles, stock Turnip → this fork: **1920×1080 22.7 → 33.3** and **2560×1440 14.1 → 23.8** avg GPU FPS.

## Headline Verified Results (OnePlus Pad 3 · Adreno 830)
- **Native 3392×2400 · 1,130 agents (v135 + DXVK v18 WR):** **14.18 / 14.12 avg GPU FPS · 548 / 548 frames in 45s** (+40.9% frames vs v87 baseline 389 fr; **> 566 MB/frame DRAM traffic eliminated**; each fusion bit-exact in per-pass checks on sampled frames).
- **1280×904 (v82 WR):** **60.94 avg GPU FPS · 2,235 frames in 45s** (+27.8% vs stock Turnip). *Qualcomm's closed driver is not a valid comparison: in our Wine + DXVK stack it renders the terrain black, so its FPS are not comparable.*

## 1. General Upstream-Relevant Turnip / ir3 / Android 16 Fixes (Default OFF)
1. **Android 16 SnapAlloc AHB UBWC Detection (`TU_AHB_UBWC_FIX=1`, `src/util/u_gralloc/u_gralloc_fallback.c`):**
   - On Android 16 SM8750/SnapAlloc (OPD2415) under `-Dandroid-stub=true`, `PRIV_FLAGS_UBWC_ALIGNED` (`0x08000000`) lives in `native_handle->data[numFds + 1]` (`0x0a000000`), while `int[2]` is width (`0xd40 = 3392`). Checking `int[1] & 0x08000000` guarded by `lseek(fd, 0, SEEK_END) > stride * H` (`32,718,848 > 32,563,200`) unlocks hardware UBWC (`DRM_FORMAT_MOD_QCOM_COMPRESSED`) on imported swapchain AHBs.
2. **KGSL Signaled `sync_fd` Poll Fastpath (`TU_KGSL_POLL_SYNCFD=1`, `src/freedreno/vulkan/tu_knl_kgsl.cc`):**
   - Non-blocking `poll(&pfd, 1, 0)` in `vk_kgsl_sync_import_sync_file()` and `kgsl_syncobj_merge()` promotes already-signaled sync_file FDs to `KGSL_SYNCOBJ_STATE_SIGNALED`, avoiding `IOCTL_KGSL_TIMESTAMP_EVENT` + `sync_merge` + `KGSL_CMD_SYNCPOINT_TYPE_FENCE` stalls on already-retired WSI acquire fences.
3. **UBWC Same-Bpp Reinterpret Copy (`TU_COPY_REINTERP=1`, `src/freedreno/vulkan/tu_clear_blit.cc`):**
   - Direct UBWC r2d copy on a8xx (`R32_SFLOAT -> D32_SFLOAT`) instead of 2-pass linear staging blit.
4. **General ir3 Compiler Passes (`TU_V134_TILE`, `TU_V134_LIGHT`, `TU_OPT_HIST`):**
   - Subgroup compaction (`movmsk.w64` + `cbits` + `getone`) for shared atomics, CFG dataflow elimination of redundant `barrier(shared)`, exact fixed-WG unsigned range dead-branch folding, zero-skip global SSBO `atomicAdd`, and zero-spill selective occupancy rescue (**+102 shaders >=12w, 249 wave gains, 0 spills across 1,025 FS/CS**).
5. **KGSL LPAC Async Compute Reference (`TU_LPAC=2 TU_LPAC_V2=1 TU_LPAC_CLOTH=1`):**
   - Fixes 4 KGSL LPAC `-EDEADLK` / UAF bugs (empty-GFX `CP_NOP` IB preserving `wait_lpac`, forwarded `vk_submit->waits`, `CCHE_INVALIDATE` + `SP_CS_BINDLESS_INVALIDATE`, `route_copy=0`) and verifies 238/238 zero-fault Cloth+Skinning hardware async offloads on Adreno 830 (kept OFF by default: thermal/SP sharing yields ~0 net wall-clock gain once Post-FX is shrunk).

## 2. Pass Fusions (Per-Pass Hardware Bit-Exact Checks on Sampled Frames, Default OFF)
| Env Flag | Fusion / Mechanism | DRAM Cut / Frame | Hardware G2 Proof |
|---|---|---:|---|
| `TU_FUSE_CAS=2` | C1: CAS `0547_cs` -> Tonemap `0548_fs` | 130.3 MB | **88/88 EXACT** (0/8.14M px) |
| `TU_FUSE_BLOOM=2` | C2: Bloom `6b5f@3392` -> `fadeed33` (A830 RTZ B10G11R11) | 65.1 MB | **29/29 EXACT** (0/8.14M px) |
| `TU_FUSE_COPY=2` | C4: Lazy-alias `e5f27646` -> `7757ee30` (v129c stale `set_iova` fix) | 65.1 MB | **23/23 EXACT** (0 KEPT) |
| `TU_FUSE_SSR=2 TU_FUSE_SSR_RTZ=1` | Stage-B CS->CS `0673_cs` -> `0674_cs` (A830 `stib` RTZ) | 130.3 MB | **15/15 PASS** (0/8.14M px on u0 & u1) |
| `TU_FUSE_SSR_COPY=2` | Zero-shader SYSMEM MRT0 redirect `035d5a95` -> `0cdb6e2c` mip 0 | 132.0 MB | **15/15 EXACT** (0/8.25M px) |
| `TU_FUSE_SSR_BLUR=2` | 32×16 2D LDS pyramid H+V blur `0675+0676` × 5 mips | 43.8 MB | **70/70 PASS** (0 diff all 5 mips) |
| `TU_OPT_HIST=1` | Zero-skip global SSBO `atomicAdd` in `0536_cs` | -85% L2 atomics | Exact `uint32` |

## Related Repos
- **Pons App & Benchmark Harness:** https://github.com/tedin7/pons
- **DXVK 3.2 Fork:** https://github.com/tedin7/dxvk (branch `pons-v18-cs-queries`)
- **Box64 ARM64 Fork:** https://github.com/tedin7/box64 (branch `pons-perf`)
