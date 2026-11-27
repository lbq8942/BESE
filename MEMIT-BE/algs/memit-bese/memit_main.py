"""Online batch-major MEMIT with cumulative, potentially stale statistics."""

import os
import time
from copy import deepcopy
from typing import Dict, List

import torch
from omegaconf import DictConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

from evals.evaluation import eval_every
from locate_edit_utils.layer_stats import get_cov
from util import nethook
from util.generate import generate_fast
from util.utility import ensure_file_directory

from .compute_ks import compute_ks
from .compute_z import get_module_input_output_at_words
from .v_cache import load_or_compute_zs


CONTEXT_TEMPLATES_CACHE = None
covs = []


def chunks(arr, n):
    for i in range(0, len(arr), n):
        yield i, arr[i : i + n]


def load_cov(cfg, model, tok, device):
    """Load exactly one base-model covariance per edited layer."""
    covs.clear()
    kp_device = device if bool(cfg.get("kp_gpu", True)) else torch.device("cpu")
    for layer in cfg.llms.layers:
        covs.append(get_cov(
            cfg, model, tok, layer, cfg.llms.mom2_dataset,
            cfg.llms.mom2_n_samples, cfg.llms.mom2_dtype,
            force_recompute=False,
        ).detach().to(kp_device))


def apply_memit_bese_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List[Dict],
    cfg: DictConfig,
):
    """Apply online, batch-major MEMIT updates.

    Each batch starts from W0 to compute its fixed final-layer z. Layers are
    then processed in order with standard MEMIT residual redistribution. Old
    downstream statistics remain accumulated even after upstream weights move.
    Every prefix weight is reconstructed from W0 and its cumulative solve.
    """
    if not requests:
        return model

    device = next(model.parameters()).device
    requests_for_eval = deepcopy(requests)
    requests = deepcopy(requests)
    for request in requests:
        request["target_new"] = " " + request["target_new"]

    layers = list(cfg.llms.layers)
    layer_count = len(layers)
    if layer_count == 0:
        return model

    for layer in layers:
        path = (cfg.cache_dir + "/stats/" + cfg.llms.name.replace("/", "-")
                + "/layer-" + str(layer) + ".npz")
        ensure_file_directory(path)
        if not os.path.exists(path):
            get_cov(
                cfg, model, tok, layer, cfg.llms.mom2_dataset,
                cfg.llms.mom2_n_samples, cfg.llms.mom2_dtype,
                force_recompute=False,
            )
    load_cov(cfg, model, tok, device)
    kp_device = device if bool(cfg.get("kp_gpu", True)) else torch.device("cpu")
    print(f"MEMIT-BESE persistent A/B/C device: {kp_device}")

    weights = {
        f"{cfg.llms.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{cfg.llms.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in layers
    }
    base_weights = {name: weight.detach().clone() for name, weight in weights.items()}

    context_templates = get_context_templates(model, tok)
    z_layer = layers[-1]

    gram_sums = [torch.zeros_like(cov, dtype=torch.float32) for cov in covs]
    rhs_sums = []  # K R^T, i.e. B^T in the usual MEMIT notation.
    for layer, cov in zip(layers, covs):
        name = f"{cfg.llms.rewrite_module_tmp.format(layer)}.weight"
        key_dim = cov.shape[0]
        weight = base_weights[name]
        if weight.shape[1] == key_dim:
            value_dim = weight.shape[0]
        elif weight.shape[0] == key_dim:
            value_dim = weight.shape[1]
        else:
            raise ValueError(f"Cannot align covariance and weight {name}")
        rhs_sums.append(torch.zeros(
            key_dim, value_dim, dtype=torch.float32, device=kp_device
        ))

    start_time = time.time()
    processed = 0
    z_on_current_model = bool(cfg.algs.get("z_on_current_model", False))
    guard_collapse = bool(cfg.algs.get("stop_on_weight_collapse", True))
    for offset, request_batch in chunks(requests, int(cfg.bs)):
        # Optional online-v variant: optimize this batch's z against the model
        # produced by the previous prefix.  This must happen before restoring
        # edited weights to W0, and callers should disable the z cache.
        batch_zs = None
        if z_on_current_model:
            batch_zs = load_or_compute_zs(
                model, tok, request_batch, cfg, z_layer, context_templates
            ).to(device)

        # Start every sequential step from the same base model.  Keeping this
        # explicit also makes the model produced after the previous step
        # available to eval_every before the next step starts.
        with torch.no_grad():
            for name, weight in weights.items():
                weight.copy_(base_weights[name])

        if batch_zs is None:
            # Baseline mode: z is optimized on W0 and may use the durable cache.
            batch_zs = load_or_compute_zs(
                model, tok, request_batch, cfg, z_layer, context_templates
            ).to(device)

        accepted_grams = []
        accepted_rhs = []
        for layer_index, layer in enumerate(layers):
            layer_ks = compute_ks(
                model, tok, request_batch, cfg, layer, context_templates
            ).T.float()

            # Earlier layers have already been rebuilt, so cur_zs includes
            # their current cumulative effect, just as in standard MEMIT.
            cur_zs = get_module_input_output_at_words(
                model, tok, z_layer,
                context_templates=[request["prompt"] for request in request_batch],
                words=[request["subject"] for request in request_batch],
                module_template=cfg.llms.layer_module_tmp,
                fact_token_strategy=cfg.llms.fact_token,
            )[1].T.float()
            targets = batch_zs.float() - cur_zs
            repeat_factor = layer_ks.size(1) // targets.size(1)
            if repeat_factor * targets.size(1) != layer_ks.size(1):
                raise ValueError("MEMIT key/value multiplicities do not align")
            residual = (
                targets.repeat_interleave(repeat_factor, dim=1)
                / (layer_count - layer_index)
            )
            batch_gram = (layer_ks @ layer_ks.T).detach().to(kp_device)
            batch_rhs = (layer_ks @ residual.T).detach().to(kp_device)
            gram_sums[layer_index].add_(batch_gram)
            rhs_sums[layer_index].add_(batch_rhs)

            coef = float(cfg.llms.mom2_update_weight[layer_index])
            normal_matrix = (
                gram_sums[layer_index].to(device)
                + coef * covs[layer_index].float().to(device)
            )
            update = torch.linalg.solve(
                normal_matrix, rhs_sums[layer_index].to(device)
            )
            name = f"{cfg.llms.rewrite_module_tmp.format(layer)}.weight"
            update = upd_matrix_match_shape(update, weights[name].shape)
            update_norm = update.norm().item()
            if guard_collapse and update_norm > 100:
                gram_sums[layer_index].sub_(batch_gram)
                rhs_sums[layer_index].sub_(batch_rhs)
                for accepted_index, (gram, rhs) in enumerate(
                    zip(accepted_grams, accepted_rhs)
                ):
                    gram_sums[accepted_index].sub_(gram)
                    rhs_sums[accepted_index].sub_(rhs)
                with torch.no_grad():
                    for restore_name, weight in weights.items():
                        weight.copy_(base_weights[restore_name])
                raise RuntimeError(
                    f"MEMIT-BESE rejected batch at layer {layer}: cumulative "
                    f"update norm {update_norm:.4f} exceeds 100"
                )

            if guard_collapse:
                accepted_grams.append(batch_gram)
                accepted_rhs.append(batch_rhs)
            with torch.no_grad():
                weights[name].copy_(
                    base_weights[name] + update.to(weights[name].dtype)
                )

        processed += len(request_batch)
        print(f"MEMIT-BESE prefix rebuilt: {processed}/{len(requests)} edits")
        if processed % int(cfg.eval_every) == 0 or processed == len(requests):
            metrics = eval_every(cfg, model, tok, requests_for_eval[:processed], processed)
            if sum(1 for value in metrics.values()
                   if isinstance(value, (int, float)) and value < 0.01) >= 3:
                break

    print(f"MEMIT-BESE finished in {time.time() - start_time:.2f} seconds")
    return model


# main.py expects apply_<algorithm-name>_to_model; retain conventional alias too.
apply_memit_to_model = apply_memit_bese_to_model


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    if matrix.shape == shape:
        return matrix
    if matrix.T.shape == shape:
        return matrix.T
    raise ValueError("MEMIT update matrix does not match edited weight shape")


def get_context_templates(model, tok):
    global CONTEXT_TEMPLATES_CACHE
    if CONTEXT_TEMPLATES_CACHE is None:
        CONTEXT_TEMPLATES_CACHE = [["{}"]] + [
            [
                text.replace("{", " ").replace("}", " ") + ". {}"
                for text in generate_fast(
                    model, tok, ["The", "Therefore", "Because", "I", "You"],
                    n_gen_per_prompt=n_gen // 5, max_out_len=length,
                )
            ]
            for length, n_gen in [(10, 5)]
        ]
        print(f"Cached context templates {CONTEXT_TEMPLATES_CACHE}")
    return CONTEXT_TEMPLATES_CACHE
