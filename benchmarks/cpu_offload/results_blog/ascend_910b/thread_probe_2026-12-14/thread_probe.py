import os, sys
import torch

def status_field(name):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(name + ":"):
                return line.split(":", 1)[1].strip()
    return None

print(
    f"[p5-probe] local_rank={os.environ.get('LOCAL_RANK')} "
    f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} "
    f"torch_num_threads={torch.get_num_threads()} "
    f"torch_interop={torch.get_num_interop_threads()} "
    f"cpus={status_field('Cpus_allowed_list')} "
    f"mems={status_field('Mems_allowed_list')}",
    flush=True,
)
