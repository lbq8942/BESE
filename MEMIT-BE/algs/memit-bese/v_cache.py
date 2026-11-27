"""Durable, prefix-reusable cache for MEMIT's optimized value vectors."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .compute_z import compute_z


def _stable_hash(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _identity(cfg, requests, context_templates, hidden_size):
    value_config = {
        "format": 1,
        "model": cfg.llms.name,
        "dataset": cfg.data,
        "layer": int(cfg.llms.layers[-1]),
        "hidden_size": int(hidden_size),
        "fact_token": cfg.llms.fact_token,
        "clamp_norm_factor": float(cfg.llms.clamp_norm_factor),
        "v_num_grad_steps": int(cfg.llms.v_num_grad_steps),
        "v_lr": float(cfg.llms.v_lr),
        "v_loss_layer": int(cfg.llms.v_loss_layer),
        "v_weight_decay": float(cfg.llms.v_weight_decay),
        "kl_factor": float(cfg.llms.kl_factor),
        "context_templates": context_templates,
    }
    digest = _stable_hash(value_config)[:16]
    model_tag = cfg.llms.name.replace("/", "-")
    directory = Path(cfg.cache_dir) / "memit_v" / model_tag / str(cfg.data) / digest
    request_hashes = [
        _stable_hash({key: request.get(key) for key in ("id", "subject", "prompt", "target_new")})
        for request in requests
    ]
    return directory, value_config, request_hashes


def load_cached_zs(model, requests, cfg, context_templates):
    """Load a complete request batch from an existing compatible cache.

    This function is deliberately read-only: it neither creates cache files nor
    calls ``compute_z``.  Rows are selected by stable request hash, so a batch
    may be any subset of the request set that originally populated the cache.
    Return ``None`` unless every requested row is safely available.
    """
    if not bool(cfg.get("memit_v_cache", True)):
        return None

    hidden_size = getattr(model.config, "n_embd", None) or model.config.hidden_size
    directory, _, request_hashes = _identity(
        cfg, requests, context_templates, hidden_size
    )
    metadata_path = directory / "metadata.json"
    values_path = directory / "values.f32"
    if not metadata_path.exists() or not values_path.exists():
        print(f"MEMIT v cache miss: {directory} (cache files not found)")
        return None

    try:
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
        cached_hashes = metadata.get("request_hashes", [])
        cached_shape = metadata.get("shape", [])
        completed = int(metadata.get("completed", 0))
        if (
            len(cached_shape) != 2
            or int(cached_shape[1]) != int(hidden_size)
            or int(cached_shape[0]) < completed
            or completed > len(cached_hashes)
        ):
            print(f"MEMIT v cache miss: {directory} (invalid metadata)")
            return None
        hash_to_index = {
            request_hash: index
            for index, request_hash in enumerate(cached_hashes[:completed])
        }
        indices = [hash_to_index.get(request_hash) for request_hash in request_hashes]
        missing = sum(index is None for index in indices)
        if missing:
            print(
                f"MEMIT v cache miss: {directory} "
                f"({len(requests) - missing}/{len(requests)} rows found)"
            )
            return None
        source_rows = int(cached_shape[0])
        expected_bytes = source_rows * int(hidden_size) * np.dtype(np.float32).itemsize
        if values_path.stat().st_size < expected_bytes:
            print(f"MEMIT v cache miss: {directory} (truncated values file)")
            return None
        cached_values = np.memmap(
            values_path, dtype=np.float32, mode="r",
            shape=(source_rows, int(hidden_size)),
        )
        gathered = np.asarray(cached_values[indices]).copy()
        del cached_values
        print(
            f"MEMIT v cache hit: {directory} "
            f"({len(requests)}/{len(requests)} rows loaded; compute_z skipped)"
        )
        return torch.from_numpy(gathered).T.contiguous().to(
            next(model.parameters()).device
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as error:
        print(f"MEMIT v cache miss: {directory} ({error})")
        return None


def load_or_compute_zs(model, tok, requests, cfg, z_layer, context_templates):
    """Return [hidden, edits] CPU float32 values, checkpointing new rows."""
    hidden_size = getattr(model.config, "n_embd", None) or model.config.hidden_size
    if not bool(cfg.get("memit_v_cache", True)):
        values = [
            compute_z(model, tok, request, cfg, z_layer, context_templates).detach().float().cpu()
            for request in requests
        ]
        return torch.stack(values, dim=1)

    directory, value_config, request_hashes = _identity(
        cfg, requests, context_templates, hidden_size
    )
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "metadata.json"
    values_path = directory / "values.f32"
    metadata = {}
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)

    # A filtered edit set is not necessarily a prefix of the source dataset.
    # Reuse arbitrary cached rows by stable request hash when every request is present.
    cached_hashes = metadata.get("request_hashes", [])
    cached_shape = metadata.get("shape", [])
    completed = int(metadata.get("completed", 0))
    if (
        values_path.exists()
        and len(cached_shape) == 2
        and int(cached_shape[1]) == int(hidden_size)
        and completed >= len(cached_hashes)
    ):
        hash_to_index = {
            request_hash: index for index, request_hash in enumerate(cached_hashes)
        }
        cached_indices = [hash_to_index.get(request_hash) for request_hash in request_hashes]
        if all(index is not None for index in cached_indices):
            source_rows = int(cached_shape[0])
            expected_bytes = (
                source_rows * int(hidden_size) * np.dtype(np.float32).itemsize
            )
            if values_path.stat().st_size >= expected_bytes:
                cached_values = np.memmap(
                    values_path,
                    dtype=np.float32,
                    mode="r",
                    shape=(source_rows, int(hidden_size)),
                )
                gathered = np.asarray(cached_values[cached_indices]).copy()
                del cached_values
                print(
                    f"MEMIT v cache: {directory} "
                    f"(hash-reusing {len(requests)}/{len(requests)})"
                )
                return torch.from_numpy(gathered).T.contiguous().to(
                    next(model.parameters()).device
                )

    reusable = min(completed, len(requests), len(cached_hashes))
    for index in range(reusable):
        if cached_hashes[index] != request_hashes[index]:
            reusable = index
            break
    row_bytes = int(hidden_size) * np.dtype(np.float32).itemsize
    if not values_path.exists() or values_path.stat().st_size < reusable * row_bytes:
        reusable = 0

    target_bytes = len(requests) * row_bytes
    values_path.touch(exist_ok=True)
    if values_path.stat().st_size < target_bytes:
        with values_path.open("r+b") as handle:
            handle.truncate(target_bytes)
    values = np.memmap(
        values_path, dtype=np.float32, mode="r+", shape=(len(requests), hidden_size)
    )
    print(f"MEMIT v cache: {directory} (reusing {reusable}/{len(requests)})")

    flush_every = max(1, int(cfg.get("memit_v_cache_flush_every", 25)))
    for index in range(reusable, len(requests)):
        cur_z = compute_z(model, tok, requests[index], cfg, z_layer, context_templates)
        values[index] = cur_z.detach().float().cpu().numpy()
        if (index + 1) % flush_every == 0 or index + 1 == len(requests):
            values.flush()
            current_metadata = {
                "config": value_config,
                "completed": index + 1,
                "request_hashes": request_hashes[: index + 1],
                "dtype": "float32",
                "shape": [len(requests), int(hidden_size)],
            }
            temporary_path = metadata_path.with_suffix(".json.tmp")
            with temporary_path.open("w", encoding="utf-8") as handle:
                json.dump(current_metadata, handle, ensure_ascii=False, indent=2)
            os.replace(temporary_path, metadata_path)
            print(f"MEMIT v cache checkpoint: {index + 1}/{len(requests)}")

    result = torch.from_numpy(np.asarray(values).copy()).T.contiguous().to(next(model.parameters()).device)
    del values
    return result
