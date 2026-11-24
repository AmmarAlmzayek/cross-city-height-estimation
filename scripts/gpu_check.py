"""Quick GPU check: what hardware is there, and does PyTorch use it.

Run on the GPU machine:
  python3 gpu_check.py

Needs only PyTorch. Prints system info, GPU specs, and three small
benchmarks: matrix multiply speed (fp32, fp16/bf16), memory bandwidth,
and a tiny training loop to confirm backprop works on the GPU.
Read-only apart from GPU memory it frees on exit.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time


def section(title: str) -> None:
    print(f"\n== {title} ==")


def run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"(could not run {cmd[0]}: {e})"


def system_info() -> None:
    section("System")
    print(f"host: {platform.node()}  os: {platform.platform()}")
    print(f"python: {platform.python_version()}  cpu cores: {os.cpu_count()}")
    if os.path.exists("/proc/meminfo"):
        mem_kb = int(open("/proc/meminfo").readline().split()[1])
        print(f"RAM: {mem_kb / 1024**2:.1f} GiB")
    total, _, free = shutil.disk_usage(os.path.expanduser("~"))
    print(f"disk (home): {free / 1024**3:.0f} GiB free of {total / 1024**3:.0f} GiB")
    if shutil.which("nvidia-smi"):
        section("nvidia-smi")
        print(run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total,memory.used,"
                   "utilization.gpu,temperature.gpu,power.limit", "--format=csv"]))
        print(run(["nvidia-smi"]).splitlines()[2] if run(["nvidia-smi"]) else "")
    else:
        print("nvidia-smi not found")


def torch_info():
    section("PyTorch")
    try:
        import torch
    except ImportError:
        print("PyTorch is not installed. Install with: pip install torch")
        return None
    print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}, cuDNN "
          f"{torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'n/a'}")
    if not torch.cuda.is_available():
        print("CUDA is NOT available to PyTorch: training would run on CPU.")
        return None
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, {p.total_memory / 1024**3:.1f} GiB, "
              f"compute capability {p.major}.{p.minor}, {p.multi_processor_count} SMs")
    print(f"bf16 supported: {torch.cuda.is_bf16_supported()}")
    return torch


def bench_matmul(torch, dtype, label: str | None = None, n: int = 8192, reps: int = 20) -> None:
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / reps
    name = label or str(dtype).split(".")[-1]
    print(f"matmul {n}x{n} {name:>8}: {2 * n**3 / dt / 1e12:6.1f} TFLOPS")
    del a, b


def bench_bandwidth(torch, gib: float = 2.0, reps: int = 20) -> None:
    x = torch.empty(int(gib * 1024**3 / 4), device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    y.copy_(x)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        y.copy_(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t) / reps
    print(f"memory copy: {2 * gib / dt:6.0f} GiB/s")  # read + write
    del x, y


def tiny_training(torch) -> None:
    """A small conv net on random 512x512 images, like our height tiles."""
    nn = torch.nn
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
        nn.Conv2d(64, 1, 1),
    ).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(8, 3, 512, 512, device="cuda")
    y = torch.randn(8, 1, 512, 512, device="cuda")
    losses = []
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(20):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t
    print(f"20 training steps, batch 8 x 512 x 512: {dt:.2f} s "
          f"(loss {losses[0]:.3f} -> {losses[-1]:.3f}), "
          f"peak memory {torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB")


def main() -> None:
    system_info()
    torch = torch_info()
    if torch is None:
        return
    section("Benchmarks on GPU 0")
    torch.backends.cuda.matmul.allow_tf32 = False
    bench_matmul(torch, torch.float32, "fp32")
    torch.backends.cuda.matmul.allow_tf32 = True
    bench_matmul(torch, torch.float32, "tf32")  # TF32 tensor cores, if the GPU has them
    bench_matmul(torch, torch.float16)
    if torch.cuda.is_bf16_supported():
        bench_matmul(torch, torch.bfloat16)
    bench_bandwidth(torch)
    tiny_training(torch)
    torch.cuda.empty_cache()
    print("\nGPU check finished OK.")


if __name__ == "__main__":
    main()
