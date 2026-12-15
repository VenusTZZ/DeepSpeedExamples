#!/bin/bash
set +e
D=/home/tangzizhao/workspace/blog-pin-memory/data/exp_2026-12-15_single_copy_random
mkdir -p "$D"
export PATH=/home/wxs/miniconda/envs/tzzcann/bin:$PATH
export LD_LIBRARY_PATH=/home/wxs/miniconda/envs/tzzcann/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/tmp/ds-oldtree-a8c1930c:/usr/local/Ascend/cann-9.1.0/python/site-packages:/usr/local/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=15
export DS_NPU_COMPAT=1 DS_PIN_MEMORY_BACKEND=native
export BUFFER_MODE=random SEED=0 MODE=4k SCOPE=single
export ASCEND_DS=/home/wxs/miniconda/envs/tzzcann/bin/deepspeed
export ASCEND_PY=/home/wxs/miniconda/envs/tzzcann/bin/python3
BENCH=/home/tangzizhao/workspace/DeepspeedExample/benchmarks/cpu_offload
cd "$BENCH" || exit 1
{
echo "experiment start $(date '+%F %T')"
echo "loadavg $(cat /proc/loadavg)"
echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled)"
echo "defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag)"
echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing)"
echo "ulimit_l: $(ulimit -l)"
python3 - <<'PY2'
import deepspeed, torch
print("deepspeed:", deepspeed.__version__, getattr(deepspeed, "__git_hash__", None), deepspeed.__file__)
print("torch:", torch.__version__)
PY2
} > "$D/summary.txt"
for rep in 1 2 3; do
  log="$D/single_4k_random_seed0_r${rep}.log"
  echo "start $(date '+%F %T') rep $rep" >> "$D/summary.txt"
  echo "cmd: BUFFER_MODE=random SEED=0 MODE=4k SCOPE=single npu_bench/h2d_d2h_npu.sh" >> "$D/summary.txt"
  # Wait for rear dies 4-7 to be free (device 15 is on NPU 7).
  for wait in $(seq 1 60); do
    if ! npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | grep -qE '^\| [4-7] '; then break; fi
    echo "rear busy waiting $(date '+%F %T')" >> "$D/summary.txt"
    sleep 10
  done
  timeout 300 npu_bench/h2d_d2h_npu.sh > "$log" 2>&1
  rc=$?
  echo "rep $rep rc=$rc $(date '+%F %T')" >> "$D/summary.txt"
  grep -E '^(BUFFER|MODE|h2d |d2h )' "$log" >> "$D/summary.txt" 2>/dev/null || true
  grep -E 'BUFFER|MODE 4k|h2d |d2h ' "$log" | head -100
done
echo "experiment done $(date '+%F %T')" >> "$D/summary.txt"
