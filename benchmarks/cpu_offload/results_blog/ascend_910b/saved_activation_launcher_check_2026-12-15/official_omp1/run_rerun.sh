#!/bin/bash
# Re-run the official-setting (OMP=1) 8-die saved-activation launcher check:
# per-rank numactl vs DeepSpeed launcher, pageable vs pinned, Qwen3-4B and
# Qwen3.5-4B, three interleaved reps on the rear 8 NPU dies (Phy-ID 8-15).
# Uses the documented environment DeepSpeed 0.19.9+68faa67c (the tree used
# for the published 2026-12-08 rows) with the Ascend NPU pin backend.
set +e
D=/home/tangzizhao/workspace/blog-pin-memory/data/exp_2026-12-15_saved_official_rerun
BENCH=/home/tangzizhao/workspace/DeepspeedExample/benchmarks/cpu_offload
export PATH=/home/wxs/miniconda/envs/tzzcann/bin:$PATH
export LD_LIBRARY_PATH=/home/wxs/miniconda/envs/tzzcann/lib:/usr/local/Ascend/ascend-toolkit/latest/lib64:/usr/local/Ascend/ascend-toolkit/latest/runtime/lib64:${LD_LIBRARY_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
export DS_NPU_COMPAT=1 DS_PIN_MEMORY_BACKEND=native
export PYTHONPATH=/tmp/ds-oldtree-a8c1930c:/usr/local/Ascend/cann-9.1.0/python/site-packages:/usr/local/Ascend/cann-9.1.0/opp/built-in/op_impl/ai_core/tbe:${PYTHONPATH:-}
ulimit -l unlimited 2>/dev/null || true
B=/home/tangzizhao/workspace/blog-pin-memory/model
cd "$BENCH" || exit 1
MF3=/home/tangzizhao/workspace/blog-pin-memory/data/exp_2026-12-14_saved_interleave/manifest_q3_4b_8192.json
MF35=/home/tangzizhao/workspace/blog-pin-memory/data/exp_2026-12-14_saved_interleave/manifest_q35_4b_8192.json
WRAP="$D/rank_numa_bench_npu.py"
OMP1="$BENCH/npu_bench/omp1_launcher_wrap.py"
SUMMARY="$D/summary.tsv"

cat > "$WRAP" <<'PY'
#!/usr/bin/env python3
import os, sys
node = int(os.environ.get("LOCAL_RANK", "0")) % 8
bench = "/home/tangzizhao/workspace/DeepspeedExample/benchmarks/cpu_offload/saved_activation_offload/bench_npu.py"
args = sys.argv[1:]
if args and os.path.basename(args[0]) in ("bench.py", "bench_npu.py"):
    args = args[1:]
os.execvp("numactl", ["numactl", "--cpunodebind=%d" % node, "--preferred=%d" % node, sys.executable, bench] + args)
PY
chmod +x "$WRAP"

rear_busy() { npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | grep -E '^\| [4-7] '; }
wait_free() {
  while [ -n "$(rear_busy)" ]; do
    echo "rear dies busy, waiting: $(date '+%F %T')" >> "$SUMMARY"
    sleep 30
  done
}
has_result() { grep -q 'ARMRESULT=' "$1"; }

run_one() {
  local tag=$1 model=$2 manifest=$3 launch=$4 pin=$5 rep=$6
  local log="$D/${tag}_${launch}_pin${pin}_r${rep}.log"
  if has_result "$log"; then echo "skip $log" >> "$SUMMARY"; return 0; fi
  wait_free
  local port=$((59000 + RANDOM % 800))
  echo "start $(date '+%F %T') $tag $launch pin$pin r$rep" >> "$SUMMARY"
  echo "loadavg $(cat /proc/loadavg)" >> "$SUMMARY"
  npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | grep -E '^\| [0-7] ' >> "$SUMMARY"
  if [ "$launch" = ds_launcher ]; then
    OMP_NUM_THREADS=1 timeout 1200 python3 -m deepspeed.launcher.runner \
      --include=localhost:8,9,10,11,12,13,14,15 --master_port="$port" \
      --bind_cores_to_rank --no_local_rank \
      "$OMP1" saved_activation_offload/bench_npu.py --model "$model" --batch 1 --seq 8192 \
      --steps 10 --warmup 5 --zero2-gpu --act-mem-opt --offload-tensors -1 --credits 1 \
      --prefetch 2 --mode offload --pin "$pin" --credit-timeout-s 180 \
      --manifest-out "$manifest" > "$log" 2>&1
  else
    OMP_NUM_THREADS=1 timeout 1200 torchrun --standalone --nproc_per_node=8 --master_port "$port" \
      "$WRAP" saved_activation_offload/bench_npu.py --model "$model" --batch 1 --seq 8192 \
      --steps 10 --warmup 5 --zero2-gpu --act-mem-opt --offload-tensors -1 --credits 1 \
      --prefetch 2 --mode offload --pin "$pin" --credit-timeout-s 180 \
      --manifest-out "$manifest" > "$log" 2>&1
  fi
  local rc=$?
  if has_result "$log"; then
    python3 - "$log" "$SUMMARY" "$tag" "$launch" "$pin" "$rep" "$rc" <<'PY'
import json, re, sys
log, summary, tag, launch, pin, rep, rc = sys.argv[1:8]
s = open(log, errors='ignore').read()
m = re.findall(r'ARMRESULT=(\{.*?\})\s*$', s, re.M)
if not m:
    print(f"end {tag} {launch} pin{pin} r{rep} rc={rc} NO_RESULT", file=open(summary, 'a'))
    sys.exit(0)
d = json.loads(m[-1])
fields = ['step_median_s','step_p10_s','step_p90_s','h2d_effective_gbps','d2h_effective_gbps',
          'credit_wait_fwd_ms','credit_wait_bwd_ms','host_enqueue_latency_ms',
          'pin_backend','pin_registered','hbm_peak_allocated_gb','hbm_peak_reserved_gb',
          'offloaded_bytes','world_size','seq','steps','credits_n','prefetch_m','manifest_sha256']
vals = [str(d.get(k)) for k in fields]
print("\t".join([tag, launch, pin, rep, str(rc)] + vals), file=open(summary, 'a'))
PY
  else
    echo "end $tag $launch pin$pin r$rep rc=$rc NO_RESULT" >> "$SUMMARY"
  fi
  echo "end $(date '+%F %T') $tag $launch pin$pin r$rep" >> "$SUMMARY"
}

echo "experiment start $(date '+%F %T')" > "$SUMMARY"
echo "loadavg $(cat /proc/loadavg)" >> "$SUMMARY"
echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled)" >> "$SUMMARY"
echo "defrag: $(cat /sys/kernel/mm/transparent_hugepage/defrag)" >> "$SUMMARY"
echo "numa_balancing: $(cat /proc/sys/kernel/numa_balancing)" >> "$SUMMARY"
echo "ulimit_l: $(ulimit -l)" >> "$SUMMARY"
python3 - <<'PY' >> "$SUMMARY" 2>&1
import deepspeed, torch
print("deepspeed:", deepspeed.__version__, getattr(deepspeed, "__git_hash__", None), deepspeed.__file__)
print("torch:", torch.__version__)
PY
echo -e "tag\tlaunch\tpin\trep\trc\tstep_s\tp10_s\tp90_s\th2d_gbps\td2h_gbps\tfwd_wait_ms\tbwd_wait_ms\tenqueue_ms\tpin_backend\tpin_registered\thbm_alloc_gb\thbm_res_gb\toffloaded_bytes\tworld_size\tseq\tsteps\tcredits\tprefetch\tmanifest_sha256" >> "$SUMMARY"
python3 - "$D" "$SUMMARY" <<'PY'
import glob, json, os, re, sys
D, summary = sys.argv[1:3]
fields = ['step_median_s','step_p10_s','step_p90_s','h2d_effective_gbps','d2h_effective_gbps',
          'credit_wait_fwd_ms','credit_wait_bwd_ms','host_enqueue_latency_ms',
          'pin_backend','pin_registered','hbm_peak_allocated_gb','hbm_peak_reserved_gb',
          'offloaded_bytes','world_size','seq','steps','credits_n','prefetch_m','manifest_sha256']
rows = []
for log in sorted(glob.glob(os.path.join(D, '*_r[123].log'))):
    m = re.match(r'^(q3_4b|q35_4b)_(numactl|ds_launcher)_pin([01])_r([123])\.log$', os.path.basename(log))
    if not m:
        continue
    s = open(log, errors='ignore').read()
    rs = re.findall(r'ARMRESULT=(\{.*?\})\s*$', s, re.M)
    if not rs:
        continue
    tag, launch, pin, rep = m.groups()
    d = json.loads(rs[-1])
    rows.append("\t".join([tag, launch, pin, rep, '0'] + [str(d.get(k)) for k in fields]))
if rows:
    with open(summary, 'a') as fh:
        fh.write("\n".join(rows) + "\n")
PY

for rep in 1 2 3; do
  run_one q3_4b "$B/Qwen3-4B" "$MF3" numactl 0 "$rep"
  run_one q3_4b "$B/Qwen3-4B" "$MF3" numactl 1 "$rep"
  run_one q3_4b "$B/Qwen3-4B" "$MF3" ds_launcher 0 "$rep"
  run_one q3_4b "$B/Qwen3-4B" "$MF3" ds_launcher 1 "$rep"
  run_one q35_4b "$B/Qwen3.5-4B" "$MF35" numactl 0 "$rep"
  run_one q35_4b "$B/Qwen3.5-4B" "$MF35" numactl 1 "$rep"
  run_one q35_4b "$B/Qwen3.5-4B" "$MF35" ds_launcher 0 "$rep"
  run_one q35_4b "$B/Qwen3.5-4B" "$MF35" ds_launcher 1 "$rep"
done
echo "experiment done $(date '+%F %T')" >> "$SUMMARY"
