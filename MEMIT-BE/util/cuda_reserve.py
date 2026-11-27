"""Optional PyTorch CUDA allocator reservation for long editing runs."""

import torch


def reserve_cuda_cache(cfg, device: torch.device) -> None:
    """Warm the CUDA caching allocator up to the configured total target."""
    target_gib = float(cfg.algs.get("cuda_reserve_gib", 0) or 0)
    if device.type != "cuda" or target_gib <= 0:
        return

    gib = 1024 ** 3
    target = int(target_gib * gib)
    safety = int(float(cfg.algs.get("cuda_reserve_safety_gib", 2.0)) * gib)
    current = torch.cuda.memory_reserved(device)
    free, total = torch.cuda.mem_get_info(device)
    to_allocate = min(max(0, target - current), max(0, free - safety))

    blocks = []
    try:
        if bool(cfg.algs.get("cuda_reserve_single_block", False)):
            if to_allocate >= 64 * 1024 ** 2:
                blocks.append(torch.empty(to_allocate, dtype=torch.uint8, device=device))
        else:
            remaining = to_allocate
            while remaining >= 64 * 1024 ** 2:
                block_size = min(gib, remaining)
                blocks.append(torch.empty(block_size, dtype=torch.uint8, device=device))
                remaining -= block_size
    except torch.OutOfMemoryError:
        print("[CUDA reserve] concurrent allocation limited reservation")
    finally:
        del blocks

    reserved = torch.cuda.memory_reserved(device)
    free_after, _ = torch.cuda.mem_get_info(device)
    print(
        "[CUDA reserve] "
        f"target={target_gib:.2f} GiB, reserved={reserved / gib:.2f} GiB, "
        f"device_free={free_after / gib:.2f}/{total / gib:.2f} GiB"
    )
