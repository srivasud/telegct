"""Demo workload for the hardware demo (roadmap P1-OPS-06): leaks GPU memory on purpose.

    GPULENS_STORE=http://<collector>:8686 python -m gpulens.run examples/leaky_train.py --minutes 30

Runs on ROCm or CUDA PyTorch. Every step keeps a reference to an activation
tensor in `cache_activations`, so allocator memory grows linearly - GPU Lens
should flag it as a leak and the snapshot diff should point at this function.
"""

import argparse
import time

import torch

_cache = []


def cache_activations(x: torch.Tensor) -> None:
    _cache.append(x.detach().clone())  # <- the leak


def train_step(model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
    out = model(batch)
    cache_activations(out)
    return out.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--mb-per-step", type=float, default=64)
    args = ap.parse_args()
    dev = "cuda"  # ROCm PyTorch also uses the "cuda" device name
    width = 4096
    rows = int(args.mb_per_step * 1024 * 1024 / (width * 4))
    model = torch.nn.Sequential(
        torch.nn.Linear(width, width), torch.nn.GELU(), torch.nn.Linear(width, width)
    ).to(dev)
    end = time.time() + args.minutes * 60
    step = 0
    while time.time() < end:
        loss = train_step(model, torch.randn(rows, width, device=dev))
        loss.backward()
        step += 1
        if step % 20 == 0:
            print(
                f"step {step}: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB"
            )
        time.sleep(1)


if __name__ == "__main__":
    main()
