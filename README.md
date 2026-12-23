# MEMIT-BE

**2026/09/25 Paper accepted to NeurIPS 2026.** 🎉

This repository provides the official implementation and code for the paper **"Rethinking Sequential Locate-Then-Edit: Optimality and Stability"**. This paper can also be found in this repository.


MEMIT-BE explores **batch-equivalent sequential knowledge editing**: instead of
loading a very large edit set into one batch, requests arrive in small
batches and are processed sequentially.

**For one edited layer, or when all layers are independent and their keys/residuals
are fixed, this batch equivalence is exact. For multi-layer editing algorithms
with dependencies between layers, our method introduces some deviation from
exact batch equivalence. However, as shown in Section 5 of our paper, this
deviation does not affect the effectiveness of our method.**

This repository uses MEMIT as a concrete implementation of our idea, see `algs/`: `memit-bese`.

## MEMIT background

For the first $t$ edits, let

$$
K_t=[k_1,k_2,\ldots,k_t], \qquad
R_t=[r_1,r_2,\ldots,r_t],
$$

where $k_i$ is the key and $r_i$ is the desired residual for edit $i$. All
$t$ residuals are optimized on the same original model $W_0$. Given the
second moment/covariance $C_0$ of pretrained knowledge and regularization weight $\lambda$,
the MEMIT batch solution jointly optimizes all $t$ edits as

$$
\begin{aligned}
\Delta W_t
  &= R_tK_t^{\mathsf T}
     \left(\lambda C_0+K_tK_t^{\mathsf T}\right)^{-1}, \\
W_t &= W_0+\Delta W_t.
\end{aligned}
$$

Thus, $W_t$ denotes the model obtained by solving the first $t$ edits
simultaneously, rather than applying them one at a time.


## MEMIT-BE update

For each edited layer $\ell$, define $A_\ell^{(0)}= \lambda_\ell C_{0,\ell}$, and
$B_\ell^{(0)}=0$. When batch $t$ arrives, MEMIT-BE updates them incrementally:

$$
\begin{aligned}
A_\ell^{(t)}
  &= A_\ell^{(t-1)}+K_{\ell,t}K_{\ell,t}^{\mathsf T}, \\
B_\ell^{(t)}
  &= B_\ell^{(t-1)}+R_{\ell,t}K_{\ell,t}^{\mathsf T}, \\
\Delta W_\ell^{(t)}
  &= B_\ell^{(t)}\left(A_\ell^{(t)}\right)^{-1}, \\
W_\ell^{(t)}
  &= W_{0,\ell}+\Delta W_\ell^{(t)}.
\end{aligned}
$$

Here, $K_{\ell,t}$ and $R_{\ell,t}$ contain only the keys and residuals from
the newly arrived batch. For fully sequential editing ($\mathrm{bs}=1$), they
reduce to $k_{\ell,t}$ and $r_{\ell,t}$. Each update is reconstructed from the
original weight $W_0$, rather than added to the previously edited weight.

The target residual (value) $r_{t}$ ($v_{t}$) for the last edited layer can be computed either on $W_0$ or on the current edited
model $W_{t-1}$. Using $W_0$ aims for batch-sequential equivalence, although
dependencies between edited layers can still introduce some deviation from the batch solution. Using $W_{t-1}$ lets the target residual (value) adapt to the latest model and cross-layer dependencies, but likewise
deviates from the batch solution. **Both modes provide strong editing
performance and stability; we recommend computing $r_{t}$ ($v_{t}$) on $W_{t-1}$.**

## Results
**Qwen3-8B, 10,000 edits, batch size = 1 (sequential editing), compared with batch MEMIT.**

| Method               | Success Rate ↑    | Generality ↑   | Locality ↑   |
| -------------------- | -------- | -------- | -------- |
| **CounterFact**      |          |          |          |
| MEMIT (Batch)        | 92.1     | **50.1** | 8.5      |
| MEMIT-BE ($v_{t}$ by $W_0$)   | 89.7     | 48.2     | **9.0**  |
| MEMIT-BE ($v_{t}$ by $W_{t-1}$ ) | **93.8** | 48.1     | 8.3      |
| **ZSRE**             |          |          |          |
| MEMIT (Batch)        | 91.3     | 85.9     | 36.9     |
| MEMIT-BE ($v_{t}$ by $W_0$)   | 88.8     | 83.7     | 37.4     |
| MEMIT-BE ($v_{t}$ by $W_{t-1}$) | **98.3** | **89.9** | **37.8** |

## Repository layout

```text
MEMIT-BE/
├── algs/
│   └── memit-bese/
│       ├── memit_main.py   # online cumulative A/B update
│       ├── compute_z.py     # MEMIT target-value optimization
│       ├── compute_ks.py    # layer key extraction
│       └── v_cache.py       # optional fixed-W0 z cache
├── configs/
│   ├── algs/memit-bese.yaml
│   ├── llms/qwen3-8b.yaml
│   └── config.yaml
├── data/                    # adapters and included ZSRE/CounterFact datasets
├── evals/                   # CounterFact, ZSRE, locality and GLUE evaluation
├── locate_edit_utils/       # representation and covariance statistics
├── util/                    # tracing, generation and runtime helpers
├── load.py
└── main.py
```


## Running

The repository includes 10,000-record subsets of the normalized ZSRE and
CounterFact datasets at `data/raw/zsre_mend_eval_10000.json` and
`data/raw/multi_counterfact_10000.json`. Each subset contains the first 10,000
records from the corresponding full dataset, so the examples can be run without
downloading a separate editing dataset.

```bash
python main.py \
  algs=memit-bese llms=qwen3-8b \
  data=zsre_mend_eval_10000 \
  num_edits=10000 bs=1 eval_every=1000 \
  gpu=0 model_dtype=bfloat16 \
  algs.z_on_current_model=true \
  memit_v_cache=false kp_gpu=true \
  algs.stop_on_weight_collapse=false \
  save_name=current-z-bs1-10k
```

## Core hyperparameters

| Parameter | Meaning |
|---|---|
| `algs` | Editing algorithm configuration to use, such as `memit-bese`. |
| `llms` | Language-model configuration to use, such as `qwen3-8b`. |
| `data` | Editing dataset to load. |
| `num_edits` | Total number of requests to process. |
| `bs` | Arrival batch size. `bs=1` is fully sequential; `bs=num_edits` is one joint batch. |
| `eval_every` | Number of edits between evaluations. |
| `model_dtype` | Numerical precision used to load and run the model. |
| `save_name` | Name used for the experiment's output directory and results. |
| `algs.z_on_current_model` | Compute each new `z` on the previously edited prefix model before restoring `W0`. |



<img width="9933" height="14043" alt="379096d3bf3b5558baa2829a3a6db324" src="https://github.com/user-attachments/assets/0df6fe25-3875-4420-ad52-08ca02cd1220" />

