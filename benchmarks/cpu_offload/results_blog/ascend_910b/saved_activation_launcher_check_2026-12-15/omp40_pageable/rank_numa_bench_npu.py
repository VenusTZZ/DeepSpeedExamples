#!/usr/bin/env python3
import os, sys
node = int(os.environ.get("LOCAL_RANK", "0")) % 8
bench = "/home/tangzizhao/workspace/DeepspeedExample/benchmarks/cpu_offload/saved_activation_offload/bench_npu.py"
args = sys.argv[1:]
if args and os.path.basename(args[0]) in ("bench.py", "bench_npu.py"):
    args = args[1:]
os.execvp("numactl", ["numactl", "--cpunodebind=%d" % node, "--preferred=%d" % node, sys.executable, bench] + args)
