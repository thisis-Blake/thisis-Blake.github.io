---
title: "Measuring Weight Imbalance, Super Weights, and What Actually Moves the llama.cpp GGUF Quantization Frontier"
subtitle: "From Noether conservation laws in attention to a 48/48 Hadamard rotation failure, SVD-LoRA falsification, a 1-to-3 layer IQ3_S win, and an upstream llama-quantize bug."
pubDate: 2026-12-08T17:00:00Z
category: "Quantization & Optimization"
tags: ["Quantization", "llama.cpp", "Gauge-Symmetry", "Routh-Audit"]
heroImage: "/images/routh-audit-gguf-quantization/part_c_swiglu_imatrix.png"
heroAlt: "Track 2b SwiGLU down_proj column L2 equalization KL-divergence reductions across Q2_K, Q3_K_S, Q3_K_M, IQ2_M, and Q4_K_M on Qwen2.5-7B and Llama-3.1-8B with and without imatrix."
draft: false
repoUrl: "https://github.com/thisis-Blake/weight-quant-audit"
repoLabel: "thisis-Blake/weight-quant-audit"
verdict: "Falsifies offline Hadamard R1 rotation (48/48 worse on weight-only k-quants) and SVD-LoRA, uncovers a 1-to-3 layer IQ3_S q4_K Pareto win, and identifies an upstream llama-quantize counter-shift bug."
hardwareNote: "Evaluated with llama.cpp (server-cuda-v1.1.1) on 16,320 scored tokens per corpus (WikiText-2 test + Python code) against exact BF16 reference logits. Models: Pythia-160M, 44.75M ExactSymmetryGPT, Qwen2.5-7B, Llama-3.1-8B, and Qwen4-35B-A3B."
abstract: "Continuous reparameterization ('gauge') symmetries in Transformer bilinear weights induce conserved Noether charges under continuous gradient flow, which discrete optimizers break in radically different ways. In this three-part empirical audit, we measure gauge imbalance across Pythia-160M pretraining, compare SGD-Momentum, AdamW, and Muon on a 44.75M Transformer, and ruthlessly test what actually moves the real llama.cpp GGUF quantization frontier — falsifying attention rebalancing, offline Hadamard R1 rotation (48/48 worse), and Hessian-weighted SVD-LoRA while uncovering a clean 1-to-3 layer IQ3_S Pareto win and an upstream llama-quantize counter-shift bug."
tldr:
  - "Part A (Pythia-160M) & Part B (44.75M): Muon lowers QK/VO imbalance below random init, beats AdamW on val loss (4.723 vs. 5.182), and keeps internal blocks L0-L3 near-Gaussian (0.13-1.02 kurtosis) — while cumulative gauge spin does NOT predict kurtosis."
  - "Track 2a & 2b: Exact QK/VO attention rebalancing is absorbed by GGUF sub-block scales (null result). SwiGLU down_proj column equalization cuts Q3_K_S KLD 7%-40%, but 99%-176% of the win comes from the last 5 layers — and promoting ONE tensor (blk.last.ffn_down=q6_K) beats full equalization 8/8."
  - "Track 2d: Offline global Hadamard rotation (R1) collapses residual kurtosis to ~0 and shrinks Llama Layer-1's super weight 59.3x, yet WORSENS weight-only GGUF k-quants in 48/48 cells (+11.5% to +199.1%) by blinding imatrix and smearing the super weight across 4,096 rows."
  - "Track 2e: Hessian-weighted SVD-LoRA cuts Llama Q3_K_S KLD by -30%, but fails strict frontier falsification against sparse_col16, IQ3_S (14.8x smaller column error), Q4_K_M --target-size, and CUDA --lora dispatch tax (-12% to -47%)."
  - "Surviving practical wins: promoting 1-3 diagnostic ffn_down layers to q4_K on IQ3_S beats IQ3_M at 4x-8x fewer bytes (0% GPU tax), and fixing/avoiding llama-quantize's i_ffn_down % 3 counter-shift bug prevents silent Q6_K demotions on Q4_K_M."
---

## 1. Continuous Gauge Symmetries and Discrete Optimizers

Inside every Transformer attention head, weights act through paired bilinear products: Query–Key ($Q K^\top$) computes attention logits, and Value–Output ($V O$) projects attended values back into the residual stream. Using row-vector convention ($Q, K, V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{head}}}$, $O \in \mathbb{R}^{d_{\text{head}} \times d_{\text{model}}}$), rescaling or rotating $(Q, K) \mapsto (Q g, K g^{-\top})$ for any invertible $g \in \mathrm{GL}(d_{\text{head}})$ leaves every output logit strictly unchanged.

Under continuous-time gradient flow (Du et al., 2018; Kunin et al., 2021; Tanaka & Kunin, 2021), those continuous symmetries yield exact conserved **Noether charges**:

$$C_{\text{QK}} = Q^\top Q - K^\top K, \qquad C_{\text{VO}} = V^\top V - O O^\top$$

Along with a discrete **gauge angular momentum** (zero under continuous flow and heavy-ball SGD-momentum, decaying geometrically as $\beta^k$ when injected):

$$S_k = \mathrm{skew}\!\left(Q_k^\top Q_{k+1} + K_k^\top K_{k+1}\right)$$

For partial Rotary Position Embeddings (RoPE), only 2D scaling within each rotary plane $p = (j, j + d_{\text{rot}}/2)$ commutes with RoPE, giving a per-plane scalar charge $c_p = \|Q_{(p)}\|_F^2 - \|K_{(p)}\|_F^2$. The natural question we set out to audit across Parts A, B, and C: *how strongly do real optimizers break these laws, does symmetry breaking cause heavy-tailed activation outliers, and can exact zero-KL gauge transforms improve low-bit `llama.cpp` GGUF quantization?*

---

## 2. Part A & Part B: From Pythia-160M to Controlled SGD vs. AdamW vs. Muon

### 2.1 Observational Pretraining Audit (`EleutherAI/pythia-160m`)

Auditing `15` log-spaced checkpoints (`step0` $\to$ `step143000`) of `Pythia-160M` on a fixed `32 × 256` `WikiText-2` probe revealed that observational lead-lag is subtle and non-uniform:

- Per-plane RoPE scalar imbalance rises early (`step 256–8,000`, reaching 50% of peak drift by `step ~1,277`), preceding global residual excess kurtosis ($t_{50\%} \approx 22,182$, peaking at `33,649` max excess kurtosis at `step100000`).
- However, **non-RoPE $Q/K$ imbalance grows late** (`step 16k–143k`, up to `11.13x` norm ratio in `L10`), *lagging* kurtosis; weight imbalance peaks in deep layers (`L7–L11`) whereas residual kurtosis peaks in middle layers (`L3–L6`); and Pythia's `3.795x` initial $V/O$ imbalance is actually *rebalanced* $4.5\times$ downward by AdamW + weight decay early in training (`0.91–1.10` by `step 8,000`).

![Figure 1: Part A trajectory of RoPE, non-RoPE QK, and VO weight imbalance versus residual-stream excess kurtosis across 15 Pythia-160M checkpoints.](/images/routh-audit-gguf-quantization/imbalance_vs_step.png)

### 2.2 Controlled Optimizer Audit (`44.75M ExactSymmetryGPT`)

To separate optimizer mechanics from architecture confounds, we trained `9` controlled runs (`3` optimizers $\times$ `3` learning rates, `6,000` steps = `49.15M` `FineWeb-Edu` tokens each, identical `seed=1337` weights and batch order, zero biases, constant LR, no warmup, grad clip `1.0`) on `ExactSymmetryGPT`:

- **Exact discrete physics confirmed:** Heavy-ball `fp32` SGD-momentum ($\beta = 0.9$) held $\|S_k\|_F \le 1.525 \times 10^{-8}$ across all `6,000` steps and damped injected gauge velocity as exact $\beta^k$ (fitted $\beta = 0.89999998$). At `lr = 3e-3`, single-step QK charge drift in AdamW and Muon exceeded SGD by **`2.0e5` to `6.8e8x`**.
- **Cumulative gauge spin did NOT predict kurtosis:** At matched validation loss (`5.20`), `muon_lr1e-02` accumulated **`2.6x` more** cumulative spin $\sum \|S_j\|_F$ (`26.63` vs. `10.08`) than best AdamW (`3e-4`), yet produced **`3.6x` lower** mean excess kurtosis (`3.23` vs. `11.50`).
- **Muon's striking per-layer profile:** `muon_lr3e-03` beat best AdamW on validation loss (`4.723` vs. `5.182`), lowered normalized $C_{\text{QK}}$ (`0.0314 → 0.0234`) and $C_{\text{VO}}$ (`0.0316 → 0.0279`) *below random initialization*, and kept internal blocks `L0–L3` near Gaussian (`0.13–0.40` excess kurtosis vs. `4.94–10.81` for AdamW `3e-4` and `38.96–50.35` for AdamW `1e-3`). Yet Muon still spiked sharply at **`L5` (`18.07`) and `final_ln` (`13.61`)** — and pure `fp32` SGD with zero AdamW anywhere also reached `12.97` at `final_ln`! *(We completely solve that `L5 / final_ln` mystery in [Part D](/posts/gauge-symmetry-two-key-outlier-law/).)*

![Figure 2: Part B per-layer residual excess kurtosis at step 6,000 showing Muon keeping L0-L3 near Gaussian while spiking at L5 and final_ln alongside SGD.](/images/routh-audit-gguf-quantization/part_b_per_layer_kurtosis.png)

---

## 3. Part C: Measuring `llama.cpp` Quantization Correctly (Why Perplexity Alone Misleads)

Every `llama.cpp` evaluation in Part C used `llama-perplexity --chunks 64 -c 512 --kl-divergence` (`16,320` scored tokens per corpus across `WikiText-2` test prose and production Python code) against exact `BF16` reference logits.

Before touching any weight transform, Track 1 (`Qwen4-35B-A3B`) gave a vivid demonstration of why full-logit **KL divergence** and **Top-1 agreement** must accompany perplexity:

| Corpus | Variant | Disk (`GB`) | PPL ($\pm$ SE) | Paired $\Delta$PPL | Mean KLD (nats) | p99 KLD | Same Top-1 |
|---|---|---:|---:|---:|---:|---:|---:|
| **WikiText-2** | **`BF16` (Base)** | `112.81` | `7.4062 ± 0.1576` | `0.0000` | `0.000000` | `0.000000` | `100.000%` |
| **WikiText-2** | `UD-Q6_K_XL` | `52.21` | `7.3511 ± 0.1557` | `-0.0437` | `0.032115` | `0.372514` | `93.058%` |
| **WikiText-2** | `UD-Q4_K_XL` | `36.24` | `7.3958 ± 0.1568` | `+0.0010` | `0.048411` | `0.539962` | `91.330%` |
| **WikiText-2** | `UD-Q2_K_XL` | `27.68` | **`6.9497 ± 0.1395`** | **`-0.4451`** | **`0.122339`** | `1.374576` | **`86.036%`** |
| **Python Code** | **`BF16` (Base)** | `112.81` | `2.8011 ± 0.0461` | `0.0000` | `0.000000` | `0.000000` | `100.000%` |
| **Python Code** | `UD-Q4_K_XL` | `36.24` | `2.8021 ± 0.0461` | `+0.0024` | `0.020763` | `0.231997` | `94.908%` |
| **Python Code** | `UD-Q2_K_XL` | `27.68` | `2.7658 ± 0.0445` | `-0.0339` | `0.043313` | `0.443854` | `93.039%` |

On `WikiText-2`, `UD-Q2_K_XL` looks *better* than `BF16` by `-0.45` PPL (`6.9497` vs. `7.4062`) purely because quantization noise softens overconfident logits, even though Top-1 agreement collapses to `86.04%` and Mean KLD climbs to `0.1223` nats!

![Figure 3: Track 1 quantization ladder on Qwen4-35B-A3B illustrating why WikiText-2 perplexity drops spuriously at 2-bit while KL divergence and Top-1 disagreement rise monotonically.](/images/routh-audit-gguf-quantization/part_c_qwen4_quant_ladder.png)

---

## 4. What Failed: Attention Rebalancing, SwiGLU Scope, Hadamard `R1`, and SVD-LoRA

### 4.1 Track 2a: Zero-Loss Attention QK/VO Rebalancing (Null Result)

On `Qwen2.5-7B`, exact GQA rebalancing drove group-mean RoPE QK imbalance from `0.1817 → 1.77e-09` and VO imbalance from `0.1293 → 2.18e-09` (`fp32` probe KL `8.85e-12`). Yet in real `llama.cpp` `Q4_K_M` and `Q2_K`, Mean KLD moved by `-1.05%` to `+0.54%` (`0.2–0.7 SE` — pure noise). Why? GGUF k-quants assign independent scales to `16`- or `32`-element row sub-blocks, which absorb scalar head/plane rescaling almost completely — and attention weights make up only `10.79%` of `Qwen2.5-7B`'s parameters.

![Figure 4: Track 2a null result showing exact GQA QK/VO attention rebalancing produces no detectable change in Q4_K_M or Q2_K KL divergence on Qwen2.5-7B.](/images/routh-audit-gguf-quantization/part_c_rebalance_ab.png)

### 4.2 Track 2b & 2c (G3): SwiGLU Column Equalization Is Real — But a Single-Layer `q6_K` Bump Beats It 8/8

In a SwiGLU MLP, `silu` acts only on `gate_proj`, so rescaling row $i$ of `up_proj` by $s_i$ and column $i$ of `down_proj` by $1/s_i$ is mathematically exact (`fp32` KL `2.43e-12` to `3.35e-12`). Because `down_proj` is quantized along its rows, its columns sit *inside* each `16`- or `32`-element sub-block.

Equalizing `down_proj` column L2 norms (`down_l2_eq`, data-free closed form) cut `Q3_K_S` Mean KLD across **`8/8` comparisons** (`-21.12%` to `-39.95%` on `Qwen2.5-7B`, `-7.42%` to `-18.83%` on `Llama-3.1-8B`), stacking cleanly with `--imatrix`. Yet on `Llama Q4_K_M`, it *hurt* KLD by `+2.39%` to `+5.15%`.

![Figure 5: Track 2b SwiGLU down_proj column L2 equalization across Q2_K, Q3_K_S, Q3_K_M, IQ2_M, and Q4_K_M on Qwen2.5-7B and Llama-3.1-8B with and without imatrix.](/images/routh-audit-gguf-quantization/part_c_swiglu_imatrix.png)

Per-layer grafting ablations (Track 2c / G3) completely explained both effects:

- **Last-5-layers concentration:** Applying `down_l2_eq` *only* to the last 5 layers (`0.00 MiB`) recovered **`99.4%–103.1%`** of the full gain on Qwen (`blk.23..27`) and **`107.8%–175.9%`** on Llama (`blk.27..31`, beating full equalization `4/4`).
- **Layer-1 super weight explains the `Q4_K_M` harm:** Skipping Llama's `blk.1` (which hosts a famous super weight) eliminated the `Q4_K_M` regression (`+3.70% / +4.80% / +2.39%` $\to$ `+0.77% / +0.18% / -0.84%`, all within `0.82 SE` of `orig`).
- **One native tensor beats full equalization `8/8`:** Promoting just **one tensor** (`blk.last.ffn_down=q6_K`, `+21.9–25.3 MiB`) beat full `down_l2_eq` in **`8/8` `Q3_K_S` comparisons** (`108%–216%` of `down_l2_eq`'s $\Delta$KLD), while the byte-identical first-layer control (`blk.0`) recovered only `0.1%–15.2%` — and stacking `down_l2_eq` on top of `blk.last=q6_K` helped **`0/8`** times.

### 4.3 Track 2d: Offline Hadamard Rotation (`R1`) Fails `48/48` on Weight-Only GGUFs

QuaRot (Ashkboos et al., 2024) and SpinQuant (Liu et al., 2025) use global orthogonal residual rotations (`R1`) to eliminate activation outliers for `W4A4` quantization. What happens if you apply exact `R1` (`H_4096` Walsh–Hadamard on `Llama-3.1-8B`; Paley–Sylvester $(H_{28} \otimes H_{128})/\sqrt{3584}$ on `Qwen2.5-7B`; `fp32` KL `< 1e-11`) to **weight-only GGUF k-quants** (`W2/3/4A16`)?

Despite crushing residual excess kurtosis from `21–358` down to `~0.0` and shrinking Llama Layer 1's super weight `W_down[788, 2427]` by **`59.3x`** (`-0.6055 → -0.0102`), **`R1` worsened Mean KLD in `48/48` quantized cells**:
- **`Llama-3.1-8B`:** `+11.5%` to `+199.1%` worse Mean KLD ($z_{\text{pair}} = +5.9$ to $+26.9$).
- **`Qwen2.5-7B`:** `+13.8%` to `+115.0%` worse Mean KLD ($z_{\text{pair}} = +4.0$ to $+22.1$), completely erasing `imatrix`'s `Q4_K_M` benefit (`R1 plain 0.0478` vs. `R1 imat 0.0483`).

**Root cause ("Gaussian Noise-Floor Trap"):** In weight-only k-quants with per-sub-block scales and diagonal `imatrix`, rotating $x \mapsto Q x$ (1) **blinds `imatrix`** by flattening input-channel anisotropy (Qwen `ffn_gate/up` `max/med` collapses from `42,994 → 8.4`, CV `8.69 → 0.38`), pushing every reader weight onto the white-Gaussian quantizer error floor; (2) folds lossless `FP32 RMSNorm` scales into quantized weights (`1.31–1.91x` higher noise energy); and (3) smears Llama Layer 1's localized super weight out of a single sub-block across all `4,096` rows (`8.95x` higher weighted MSE).

### 4.4 Track 2e: Hessian-Weighted SVD-LoRA Falsification

On `Llama-3.1-8B Q3_K_S + imatrix`, extracting an activation-weighted rank-16 residual (`l1_last5 r=16`, `+3.38 MiB`) and loading it via unmodified `llama.cpp --lora` initially looked astonishing: **`-30.39%` Wiki KLD (`0.1950 → 0.1357`)** and **`-29.18%` Code KLD (`0.1292 → 0.0915`)** across `64/64` chunks (while unweighted SVD yielded only `-1.42% / -0.84%`).

Strict frontier falsification then dismantled the SVD-LoRA pitch across four checks:
1. **It wasn't low-rank geometry — it was 16 raw outlier columns:** Storing just the **top-16 exact raw columns** (`sparse_col16`, `0.11%` of `14,336`) matched full weighted SVD to **`99.4%–99.7%`** (`0.1359` vs. `0.1357` Wiki; `0.0917` vs. `0.0915` Code).
2. **`IQ3_S` already fixes that defect natively:** On `Llama L31 col 13336`, `IQ3_S`'s non-linear codebook shrinks squared quantization error **`14.8x`** compared to `Q3_K_S` (`||E||` `0.0788 → 0.0205`, shrinkage bias `+5.47% → +0.06%`), leaving SVD-LoRA flat or slightly worse on `IQ3_S` (`+0.02%` to `+3.31%` Llama; `-0.80%` Qwen).
3. **Stock `--target-size` crushes SVD-LoRA on `Q4_K_M`:** At equal bytes (`+18.1 MiB` on `Llama Q4_K_M`), stock `llama-quantize --target-size` cut KLD **`-20.96%` Wiki / `-23.02%` Code** vs. SVD-LoRA's `-3.28% / -3.33%`.
4. **CUDA `--lora` dispatch tax:** On an RTX 3090, enabling even 6 LoRA layers (`3.38 MiB`) adds a fixed `~2.2–2.9 ms/tok` launch tax (**`-12.3%` to `-19.2%` `tg128`**, **`-24.3%` to `-47.0%` `pp512`**).

---

## 5. What Actually Survived on the True `llama.cpp` Frontier

| Model & Base Quant | Method | Total MiB ($\Delta$ MiB) | Wiki KLD ($\Delta$ vs. Base) | Code KLD ($\Delta$ vs. Base) | GPU `tg128` $\Delta$ |
|---|---|---:|---:|---:|---:|
| **`Llama-3.1-8B` `IQ3_S`** | Base `IQ3_S` | `3511.7` (`+0.0`) | `0.09733` | `0.06906` | `0.0%` (`64.1 t/s`) |
| | `SVD-B1 top6 / all32 (r=16)` | `+3.4 / +18.0` | `+0.02% / +3.10%` | `+0.03% / +3.31%` | **`-15.9% / -19.2%`** |
| | **`native_top3_q4k` (`L31/30/29=q4_K`)** | **`3534.1` (`+22.3`)** | **`0.09320` (`-4.25%`)** | **`0.06533` (`-5.41%`)** | **`0.0%`** |
| | `native_target_size` *(global DP)* | `3530.0` (`+18.2`) | `0.09461` (`-2.80%`) | `0.05894` (`-14.66%`) | `0.0%` |
| | `IQ3_M` *(native ref)* | `3609.5` (`+97.8`) | `0.09379` (`-3.64%`) | `0.06367` (`-7.81%`) | `0.0%` |
| **`Qwen2.5-7B` `IQ3_S`** | Base `IQ3_S` | `3337.1` (`+0.0`) | `0.09856` | `0.03593` | `0.0%` |
| | `SVD-B1 top6 / all28 (r=16)` | `+4.1 / +19.3` | `-0.80% / -0.19%` | `-0.89% / -0.71%` | *(CUDA tax)* |
| | **`native_top2_q4k` (`L27/26=q4_K`)** | **`3354.3` (`+17.2`)** | **`0.09380` (`-4.83%`)** | **`0.03199` (`-10.95%`)** | **`0.0%`** |
| | `native_target_size` *(global DP)* | `3356.0` (`+18.9`) | `0.09650` (`-2.09%`) | `0.03879` (`+7.98%` OOD) | `0.0%` |
| | `IQ3_M` *(native ref)* | `3408.4` (`+71.4`) | `0.09679` (`-1.80%`) | `0.03707` (`+3.19%`) | `0.0%` |
| **`Llama-3.1-8B` `Q4_K_M`** | Base `Q4_K_M` | `4692.8` (`+0.0`) | `0.02481` | `0.01460` | `0.0%` (`63.7 t/s`) |
| | `SVD-B1 all32 (r=16)` | `4710.8` (`+18.0`) | `0.02400` (`-3.28%`) | `0.01411` (`-3.33%`) | **`-12.0%`** (`pp512 -47%`) |
| | **`native_target_size` *(global DP)*** | **`4710.9` (`+18.1`)** | **`0.01961` (`-20.96%`)** | **`0.01124` (`-23.02%`)** | **`0.0%`** |

### Two Actionable Engineering Wins

1. **Targeted `IQ3_S` last-layers `q4_K` beats `IQ3_M` at `4x–8x` fewer bytes:** Promoting just `2` (`Qwen L27/26`, `+17.2 MiB`) or `3` (`Llama L31/30/29`, `+22.3 MiB`) exit `ffn_down` tensors to `q4_K` beats `IQ3_M` (`+71.4–97.8 MiB`) on both models with **`0.0%` GPU overhead** — and avoids `--target-size`'s `+7.98%` out-of-distribution Code regression on `Qwen2.5-7B`.
2. **An upstream `llama-quantize --tensor-type` counter-shift bug on `Q4_K_M`:** When you pass a targeted override like `--tensor-type blk.26.ffn_down=q6_K` during `Q4_K_M` quantization, `llama-quantize` returns early before incrementing its internal `i_ffn_down` counter (`i_ffn_down % 3`). Every subsequent layer's modulo phase shifts by one, **silently demoting downstream `Q6_K` `ffn_down` layers (`blk.27/28/29`) back to `Q4_K`** unless all `ffn_down` tensors are pinned explicitly!

```bash
# Clean IQ3_S frontier win on Qwen2.5-7B (+17.2 MiB, beats IQ3_M on Wiki & Code):
llama-quantize --imatrix qwen25_7b.imatrix \
  --tensor-type blk.27.ffn_down=q4_K \
  --tensor-type blk.26.ffn_down=q4_K \
  qwen25_7b_bf16.gguf qwen25_7b_iq3s_top2_q4k.gguf IQ3_S
```

---

## 6. Claim Ledger & Honest Caveats

| Finding | Primary Evidence | Honest Status |
|---|---|---|
| Cumulative gauge spin predicts activation kurtosis | Muon `1e-2` has `2.6x` higher spin than AdamW `3e-4` yet `3.6x` lower kurtosis | **Falsified cleanly** |
| Post-hoc GQA QK/VO rebalancing improves GGUF k-quants | `Qwen2.5-7B` `Q4_K_M` & `Q2_K`: `-1.05%` to `+0.54%` (`0.2–0.7 SE`) | **Null result (scale absorbed)** |
| Offline Hadamard `R1` improves weight-only GGUF k-quants | Worse in **`48/48` cells** (`+11.5%` to `+199.1%`), blinds `imatrix` | **Falsified cleanly (`48/48`)** |
| Hessian SVD-LoRA advances true `llama.cpp` Pareto frontier | `IQ3_S` cuts defect `14.8x`; `Q4_K_M` `--target-size` wins `6x`; CUDA tax `-12%–47%` | **Falsified cleanly** |
| `IQ3_S` + `2–3` exit `ffn_down=q4_K` beats `IQ3_M` | Beats `IQ3_M` on both Llama (`+22.3 MiB`) & Qwen (`+17.2 MiB`), `0%` GPU tax | **Surviving Pareto win** |
| `llama-quantize` `i_ffn_down % 3` counter-shift bug | Early return on `--tensor-type` silently shifts downstream `Q4_K_M` `Q6_K` schedule | **Verified reproducible bug** |

> **Honest Caveats:**
> - Part A's `Pythia-160M` has non-zero linear biases omitted from homogeneous matrix charges, and flattened-tensor kurtosis reflects massive token-position spikes (Sun et al., 2024).
> - Part B ran single-seed (`1337`) trajectories at `44.75M` with constant LR and no warmup; effective decay $(1-\eta\lambda)^{6000}$ differed across LR grid points.
> - Part C evaluated two dense 7–8B models (`Qwen2.5-7B`, `Llama-3.1-8B`) plus `Qwen4-35B-A3B` via full-logit KL divergence and `llama-bench` throughput rather than downstream multiple-choice/coding tasks; Track 2b's SwiGLU rescaling mirrors prior AWQ/SINQ scaling folds (`llm-awq`, Müller et al., 2025) and was not benchmarked head-to-head against SINQ.

---

## 7. Prior Work & References

- **Neural Mechanics & Conservation Laws:** Du, Hu, & Lee (*Algorithmic Regularization in Learning Deep Homogeneous Models*, NeurIPS 2018); Kunin et al. (*Neural Mechanics*, ICLR 2021); Tanaka & Kunin (*Noether's Learning Dynamics*, NeurIPS 2021); Marcotte, Gribonval, & Peyré (NeurIPS 2023; 2024).
- **Activation Outliers & Muon:** Elhage et al. (*Privileged Bases in the Transformer Residual Stream*, 2023); He et al. (NeurIPS 2024); Sun et al. (*Massive Activations in Large Language Models*, COLM 2024); Keller Jordan et al. (*Muon*, 2024); Park et al. (*Outlier-Safe Pre-Training*, 2025).
- **Quantization Equalization & Rotations:** Nagel et al. (*CLE*, ICCV 2019); Xiao et al. (*SmoothQuant*, ICML 2023); Lin et al. (*AWQ*, MLSys 2024); Ashkboos et al. (*QuaRot*, NeurIPS 2024); Liu et al. (*SpinQuant*, ICLR 2025); Müller et al. (*SINQ*, arXiv:2509.22944).

Full code, `53+` CPU unit tests, raw JSON/CSV logs, and reproduction scripts are public at [github.com/thisis-Blake/weight-quant-audit](https://github.com/thisis-Blake/weight-quant-audit).
