"""Reserve CUDA memory in-process, then run LLMEdit's main entry point.

The temporary allocation is returned to PyTorch's caching allocator without
calling empty_cache(). Subsequent model allocations in the same process reuse
that reservation, while nvidia-smi already reports the memory as occupied.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
import runpy
import sys

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reserve-gib", type=float, default=43.0)
    parser.add_argument("entrypoint")
    parser.add_argument("entrypoint_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; refusing to start reserved run")

    reserve_bytes = int(args.reserve_gib * 1024**3)
    reservation = torch.empty(reserve_bytes, dtype=torch.uint8, device="cuda:0")
    torch.cuda.synchronize()
    print(
        f"[GPU RESERVATION] allocated {args.reserve_gib:.1f} GiB on cuda:0",
        flush=True,
    )
    del reservation
    gc.collect()
    print(
        "[GPU RESERVATION] tensor released to the in-process PyTorch cache; "
        f"reserved={torch.cuda.memory_reserved() / 1024**3:.2f} GiB",
        flush=True,
    )

    entrypoint = Path(args.entrypoint).resolve()
    project_dir = str(entrypoint.parent)
    if project_dir not in sys.path:
        sys.path.insert(0, project_dir)

    entrypoint_args = args.entrypoint_args
    if entrypoint_args and entrypoint_args[0] == "--":
        entrypoint_args = entrypoint_args[1:]
    sys.argv = [str(entrypoint), *entrypoint_args]
    runpy.run_path(str(entrypoint), run_name="__main__")


if __name__ == "__main__":
    main()
