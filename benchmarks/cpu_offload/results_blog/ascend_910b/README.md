<!-- SPDX-License-Identifier: Apache-2.0 -->
# Ascend 910B benchmark artifacts

This directory holds the manifests and archived raw records behind the Ascend
910B rows in the blog and in
[`npu_bench/BLOG_TABLES_NPU.md`](../../npu_bench/BLOG_TABLES_NPU.md). The
commands and per-row values are in that table; every wrapper is in
[`npu_bench/`](../../npu_bench/).

## Environment

- Host: 16 NPU dies (8 boards x 2 dies), 64 GB HBM per die, 320 CPUs, 8 NUMA
  nodes. The published rows use the rear eight dies
  (`ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15`, both dies of NPU 4-7) for
  multi-device runs and die 15 for single-device runs.
- Software: CANN 9.1.0, driver 26.1.1, firmware 9.0.0.9.220, torch 2.10.0+cpu,
  torch_npu 2.10.0.post7+git51c843b, transformers 5.19.0.
- DeepSpeed: `0.19.9+68faa67c` (`68faa67c`) plus the Ascend native pin backend
  (`aclrtMallocHost` + `ACL_HOST_REG_MAPPED`; its implementation is in a
  separate follow-up DeepSpeed PR). `DS_PIN_MEMORY_BACKEND=native`,
  `DS_PIN_MEMORY_REGISTER_DEVICE=1`, `ulimit -l unlimited`,
  `kernel.numa_balancing=1`.

The pinned, unbound, pageable, and copy rows use the same native pin interface
for all Ascend 910B results. The 910B hardware and topology evidence is in the
blog's `EXPERIMENTS_HANDOFF.md` (hardware identification and methodology).

## Running the published rows

Run from `benchmarks/cpu_offload` after activating the Ascend environment. The
manifests in this directory are the `RESULTS_DIR` defaults read by
`npu_bench/_blog_env_npu.sh`; override `MODEL_DIR` or `ASCEND_*` as needed.
See [`npu_bench/BLOG_TABLES_NPU.md`](../../npu_bench/BLOG_TABLES_NPU.md) for
the full table of exact commands per arm; the main entry points are:

```bash
# Saved-activation offload, single device (Qwen3-4B 12K / Qwen3.5-4B 12K)
FAMILY=qwen3   PIN=1 npu_bench/saved_activation_offload_npu.sh
FAMILY=qwen3.5 PIN=1 npu_bench/saved_activation_offload_npu.sh

# Saved-activation offload, 8 NPU dies (Qwen3-4B 8K / Qwen3.5-4B 8K)
FAMILY=qwen3   MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh
FAMILY=qwen3.5 MULTI=1 ARM=pin npu_bench/saved_activation_offload_npu.sh

# Model-tensor, activation checkpoint, optimizer offload, and copy wrappers
FAMILY=qwen3 npu_bench/model_tensor_offload_npu.sh
FAMILY=qwen3 PIN=1 npu_bench/activation_offload_npu.sh
FAMILY=qwen3 ARM=all npu_bench/optimizer_offload_npu.sh
BUFFER_MODE=random SEED=0 MODE=4k SCOPE=single npu_bench/h2d_d2h_npu.sh
BUFFER_MODE=random SEED=0 MODE=4k SCOPE=all    npu_bench/h2d_d2h_npu.sh
```

`copy_wall_npu.py` defaults to `BUFFER_MODE=random` (`h.normal_()`, CPU seed
`SEED=0`), `ARMS=pageable,native-pin`, `ITERS_PAGEABLE=800`,
`ITERS_PINNED=4000`, and `WARMUP=20`. It writes the allocated host buffers,
verifies both H2D and D2H, records event and wall timing, and emits one
`COPYRESULT=` JSON object per process. The wrapper runs three fresh processes
by default (`REPEATS=3`). Rates use `nbytes * iters / seconds / 1e9` (GB/s).
The published 4 KiB rows and the 2 MiB sensitivity checks use random buffers.
`BUFFER_MODE=constant` (`h.fill_(1.0)`) remains available for diagnostics; the
earlier 2026-12-11 constant-buffer controlled 2 MiB record is retained below
with `buffer_mode: constant`.

### Saved-activation launcher check

The 2026-12-15 reruns compare the DeepSpeed launcher with a per-rank `numactl`
reference at the published 8-die saved shape (Qwen3-4B / Qwen3.5-4B, batch 1,
seq 8192, 10 steps, 5 warmups, `--zero2-gpu --act-mem-opt --offload-tensors -1
--credits 1 --prefetch 2 --mode offload --credit-timeout-s 180`). Every cell is
three interleaved runs on dies 8-15.

- `saved_activation_launcher_check_2026-12-15/official_omp1/`: the official
  setting, OMP=1, 24 runs (2 models x 2 launchers x 2 pin states x 3 reps).
  The DeepSpeed launcher arm runs
  `OMP_NUM_THREADS=1 python3 -m deepspeed.launcher.runner --include=localhost:8,9,10,11,12,13,14,15 --bind_cores_to_rank --no_local_rank npu_bench/omp1_launcher_wrap.py saved_activation_offload/bench_npu.py ... --pin <0|1> --manifest-out <manifest>`;
  the reference arm runs `OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 rank_numa_bench_npu.py ...`.
  `run_rerun.sh` in that directory is the archived local runner (adjust its
  absolute paths/model directory); `summary.tsv` is the original run summary,
  and `losses.tsv` collects the per-run `loss_step0`, `loss_first_step`, and
  gradient norms from every `ARMRESULT` line.
- `saved_activation_launcher_check_2026-12-15/omp40_pageable/`: the separate
  OMP=40 diagnostic pageable matrix (12 runs, both models, launcher vs per-rank
  `numactl`, three reps).
- `thread_probe_2026-12-14/`:
  the CPU-only runtime thread record. With
  `npu_bench/omp1_launcher_wrap.py`, every rank reports
  `OMP_NUM_THREADS=1 torch_num_threads=1 cpus=40N-40N+39 mems=0-7`; without the
  wrapper it reports `OMP_NUM_THREADS=40 torch_num_threads=40` with the same
  CPU/memory masks (`omp1_summary.txt`, `default_summary.txt`, and the raw
  launcher logs).

Every saved-activation raw log has `[affinity]` lines, a JSON `ARMRESULT` line
with `pin_backend`, `pin_registered`, `is_pinned_verified`, `manifest_sha256`,
`loss_step0`, `loss_first_step`, `grad_norm_step0`, and
`grad_norm_first_step`. All 36 runs exited 0 and all recorded losses and
gradient norms are finite. The saved-activation bench reports those loss and
gradient fields rather than a `numerics_valid` boolean; the activation
checkpoint bench emits `numerics_valid` and `loss` (an example raw log is in
`activation_numerics_example/`).

## Archived records

- `Qwen34B_8192_manifest.json`, `Qwen354B_8192_manifest_cal.json`,
  `Qwen34B_12288_manifest.json`, `Qwen354B_12288_manifest_cal.json`: the four
  frozen manifests used by the published saved-activation rows.
- `saved_activation_launcher_check_2026-12-15/`: 24 + 12 raw logs,
  `summary.tsv`, `losses.tsv`, and the two local runner scripts described
  above.
- `thread_probe_2026-12-14/`: raw thread-probe logs and summaries.
- `oom_logs/`: raw `NPU out of memory` logs from the capacity-wall smoke tests
  (activation Qwen3-4B at dense 65536 and Qwen3.5-4B at dense 32768; these are
  capacity checks, not the published packed 76K/64K rows).
- `copy/`: JSON and raw-log records for the controlled 4 KiB and 2 MiB copy
  checks. `single_4k_random_seed0_2026-12-15.json`,
  `eight_4k_random_seed0_2026-12-15.json`,
  `single_2m_random_seed0_2026-12-15.json`, and
  `eight_2m_random_seed0_2026-12-15.json` are the current records (random
  buffers, `SEED=0`, 3 fresh-process reps, 800/4000 iterations, event+wall
  timing, verified H2D/D2H, structured `COPYRESULT` values); their raw logs are
  in `controlled_2026-12-15/`. The published 2 MiB row uses the two current
  `*_2m_random_seed0_2026-12-15.json` records. The earlier constant-buffer
  single-rep 2 MiB record is historical and retained at
  `copy/historical/single_2m_h2d_2026-12-11.json` (`buffer_mode: constant`).
- `activation_numerics_example/`: one archived activation-checkpoint raw log
  showing the `loss` and `numerics_valid` fields for the same benchmark family.
