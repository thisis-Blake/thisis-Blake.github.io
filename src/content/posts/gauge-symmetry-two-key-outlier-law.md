---
title: "Why Do Transformers Grow Massive Outliers? Falsifying Horizontal AdamW and the Two-Key O(d) Symmetry-Breaking Law"
subtitle: "Exact 3-way tangent-space gauge projection, a 14-arm proof of the Zipfian + axis-pinning Two-Key Law, and an honest negative kill test on Qwen2.5-7B q4_0 KV-cache quantization."
pubDate: 2026-12-12T05:00:00Z
category: "Optimization & Theory"
tags: ["Gauge-Symmetry", "Optimizers", "Muon", "Routh-Audit"]
heroImage: "/images/gauge-symmetry-two-key-outlier-law/part_d_exp2_symmetry_cascade.png"
heroAlt: "Experiment 2 14-arm ablation ladder proving the Two-Key O(d) symmetry-breaking cascade across Muon and fp32 SGD, collapsing L5 and final_ln kurtosis by 121x-275x."
draft: false
repoUrl: "https://github.com/thisis-Blake/weight-quant-audit"
repoLabel: "thisis-Blake/weight-quant-audit"
verdict: "Falsifies Horizontal AdamW across 18 runs, proves the Two-Key O(d) symmetry-breaking law where untying lm_head under Muon cuts exit kurtosis 121x–258x, and kills GQA KV-cache equalization across 58 Qwen2.5-7B runs."
hardwareNote: "Trained and evaluated on consumer 24 GB RTX 3090 / RTX 4090 GPUs (18 Exp 1 runs, 15 Exp 2 runs including the parameter-matched untied_adamw_head control + 14-scheme quantization loop; 58 llama.cpp KV-cache evaluations on Qwen2.5-7B; 63/63 passing CPU/fp64 unit tests)."
abstract: "Part B of our weight-imbalance audit left two sharp mysteries open: does AdamW's vertical gauge drift actually cause heavy-tailed residual outliers, and why did near-Gaussian Muon (and even exact-Noether fp32 SGD) still spike in kurtosis at the final block and final_ln? Here we resolve both causally — falsifying 'Horizontal AdamW' across 18 runs, proving an exact Two-Key O(d) symmetry-breaking law where untying lm_head under Muon collapses final-layer kurtosis 121x-258x while improving validation loss by -0.139 nats, and running a clean negative kill test on Qwen2.5-7B q4_0 KV-cache equalization."
tldr:
  - "Exp 1 (Causal Falsification): Exact 3-way orthogonal projection of AdamW updates into Horizontal + Compact O(d) + Non-Compact vertical components slashes weight imbalance 72%-100%, yet leaves AdamW's residual kurtosis completely unchanged (10.56-11.38 vs. 11.09 baseline). Bilinear fiber drift is a symptom of diagonal preconditioning, not the cause of outliers."
  - "Exp 2 (Two-Key Law): Haar-random O(512) rotation proves the L5/final_ln spike is 100% coordinate-basis-aligned (18.12 -> 0.20; 19.25 -> 0.09). Outliers require TWO keys: (1) Zipfian token frequency imbalance creating a rank-1 boundary direction (cos = 0.86 with unigram frequency), plus (2) a coordinate-basis symmetry breaker pinning it to standard axes."
  - "Actionable Exp 2 breakthrough & parameter-matched control: Simply untying lm_head and optimizing it with Muon collapses L5 kurtosis 99x-121x and final_ln 249x-258x while improving val loss by -0.164 nats vs. the parameter-matched untied_adamw_head control (which actually WORSENS both val loss 4.719->4.740 and exit kurtosis 18.5->20.8). Deleting the exit spike cuts Part C's last-layer L5.fc2 weight-only cliff in half (-41% to -52%)."
  - "Exp 3 (Honest Negative Kill Test): Exact zero-KL GQA equalization of Qwen2.5-7B K/V channels fails across all 58 llama.cpp evaluations (q4_0 KV, q8_0 KV, and clean f16K/q4V), exposing a 171-415 constant key bias and unifying Part C & Part D under one AWQ-direction sensitivity law."
---

## 1. Two Open Mysteries From Part B

In our [first weight-imbalance audit](/posts/routh-audit-gguf-quantization/), we saw two puzzling phenomena on our controlled `44.75M ExactSymmetryGPT` runs:

1. **Correlation without causal proof:** AdamW simultaneously grew bilinear attention imbalance $C_{\text{QK}}$ by `2x–5x` *and* grew heavy-tailed residual excess kurtosis (`13–43`), whereas Muon lowered $C_{\text{QK}}$ below random initialization (`0.0314 → 0.0234`) and kept internal blocks `L0–L3` near Gaussian (`0.13–0.40`). Was AdamW's redundant vertical gauge drift *causing* the activation outliers?
2. **The `L5 / final_ln` singularity:** Even when Muon kept `L0–L3` flat as a pancake, kurtosis exploded at the exit boundary (`L5 = 18.07`, `final_ln = 13.61`). Stranger still, pure `fp32` SGD — which obeys Noether conservation to $10^{-8}$ and contains zero AdamW anywhere — *also* spiked to `12.97` at `final_ln`!

Part D ran three targeted experiments to settle both mechanisms causally and test whether exact zero-KL gauge orbits could rescue 4-bit `llama.cpp` KV caches.

---

## 2. Experiment 1: Exact 3-Way Tangent Decomposition & Falsifying "Horizontal AdamW"

### 2.1 Exact Geometry Off the Balanced Slice

For any bilinear fiber $(A, B) \in \mathbb{R}^{d_m \times d_h} \times \mathbb{R}^{d_m \times d_h}$ with invariant map $M = A B^\top$ — covering both Attention $(Q, K)$ and $(V, O^\top)$ — the gauge group $g \in \mathrm{GL}(d_h)$ acts as $(A g, B g^{-\top})$, inducing the vertical tangent space $V = \{(A X, -B X^\top)\}$.

Off the balanced slice ($C = A^\top A - B^\top B \neq 0$), the skew-symmetric compact directions $(A\Omega, B\Omega)$ and naive symmetric directions $(A S, -B S)$ are *not* orthogonal: their inner product is $\mathrm{tr}(\Omega^\top C S)$. Defining the canonical mutually orthogonal 3-way Euclidean split $\Delta = \Delta_H + \Delta_{\text{compact}} + \Delta_{\text{noncompact}}$ via the true orthogonal subgroup $O(d_h)$ fixes this for **all** $(A, B)$:

1. **Horizontal / Vertical split ($\Delta_H \perp V$):** Solve the symmetric positive-definite Sylvester equation
   $$(A^\top A) X + X (B^\top B) = A^\top \Delta A - \Delta B^\top B, \qquad \Delta_V = (A X,\; -B X^\top), \qquad \Delta_H = \Delta - \Delta_V.$$
   Raw loss gradients satisfy $A^\top \nabla_A L - (\nabla_B L)^\top B \equiv 0$, so they lie **100% in $H$**.
2. **Compact-Vertical $O(d_h)$ spin ($\Delta_{\text{compact}} \in V_{O(d_h)}$):** Solve the skew-symmetric Lyapunov equation whose right-hand side is literally the Part B gauge angular momentum $S_k$:
   $$(A^\top A + B^\top B)\,\Omega + \Omega\,(A^\top A + B^\top B) = 2\,\mathrm{skew}(A^\top \Delta A + B^\top \Delta B) = 2 S_k, \qquad \Delta_{\text{compact}} = (A\Omega,\; B\Omega).$$
3. **Non-Compact-Vertical imbalance drive ($\Delta_{\text{noncompact}} = \Delta_V - \Delta_{\text{compact}}$):** Carries 100% of the imbalance potential gradient $\nabla(\frac{1}{4}\|C\|_F^2) = (A C, -B C)$, enabling signed measurement of inward vs. outward imbalance drive via $\cos(\Delta_{\text{nc}}, \nabla \Phi)$.
4. **SwiGLU $\mathbb{R}_+^{d_{\text{ff}}}$ scaling fiber:** Channel-wise $\alpha_j = (u_j \cdot \Delta u_j - d_j \cdot \Delta d_j)/(\|u_j\|^2 + \|d_j\|^2)$ gives exact non-compact scaling drift on $(W_{\text{up}}, W_{\text{down}})$.

All orthogonality, first-order functional invariance, and geodesic balanced-slice retraction identities were verified to `< 1e-12` in `fp64` across 6 unit tests.

![Figure 1: Experiment 1 observational 3-way tangent decomposition comparing fp32 SGD, AdamW, and Muon across 6,000 training steps.](/images/gauge-symmetry-two-key-outlier-law/part_d_exp1_observational.png)

Observational tracking immediately refined our intuition: both AdamW and Muon place **`96.6%–97.7%`** of squared step energy inside the horizontal subspace and split the remaining `~2.5%–3.4%` nearly evenly across compact and non-compact vertical motion. Muon does *not* pull raw non-compact motion inward ($\cos(\Delta_{\text{nc}}, \nabla \Phi) = +0.030$ vs. AdamW's `+0.064`); instead, Newton–Schulz orthogonalization grows $\|Q\|_F^2$ and $\|K\|_F^2$ isotropically ($\rho \approx 1.000$), diluting $C_{\text{QK}}^{\text{norm}}$ below init (`0.0314 → 0.0225–0.0233`), whereas AdamW coherently pushes outward along $+\nabla\Phi$, driving $C_{\text{QK}}^{\text{norm}}$ up to `0.1504`.

### 2.2 The Causal Kill Test: 18 Runs of "Horizontal AdamW"

Now for the decisive causal question: *if we strip out 100% of AdamW's vertical gauge motion at every step — or retract exactly to the balanced slice $C_{\text{QK}} = C_{\text{VO}} = c_{\text{MLP}} = 0$ every 10 steps — do AdamW's activation outliers disappear?*

We built a parameter-matched SwiGLU twin (`44.77M` params, `d_ff = 1368`) alongside GELU (`44.75M`) and ran four progressively stricter surgical arms at both `lr = 3e-4` and `lr = 1e-3` for `6,000` steps each:

| Run (`44.77M` SwiGLU, 6,000 steps, `seed=1337`) | Val Loss | Mean QK `H/c/nc` | Final $C_{\text{QK}}^{\text{norm}}$ | Final $C_{\text{VO}}^{\text{norm}}$ | Final $C_{\text{MLP}}^{\text{norm}}$ | Final Mean / Max Kurtosis |
|---|---:|---|---:|---:|---:|---:|
| *Muon `3e-3` (Reference)* | *`4.707`* | `0.966/0.016/0.017` | `0.0234` | `0.0259` | `0.0118` | **`3.51 / 17.80`** |
| **AdamW `3e-4` Baseline** | `5.149` | `0.975/0.012/0.013` | `0.0636` | `0.0312` | `0.0016` | `11.09 / 18.19` |
| Arm A (`horiz_attn`, no attn nc) | `5.143` | `0.988/0.012/0.000` | **`0.0174`** (`-73%`) | **`0.0145`** (`-54%`) | `0.0016` | **`11.08 / 18.94`** |
| Arm B (`horiz_attn_mlp`) | `5.141` | `0.988/0.012/0.000` | `0.0175` (`-72%`) | `0.0146` (`-53%`) | **`0.0006`** (`-63%`) | **`11.12 / 18.77`** |
| Arm C (`full_horiz`, 0% vertical) | `5.142` | **`1.000/0.000/0.000`** | `0.0175` (`-72%`) | `0.0146` (`-53%`) | `0.0006` (`-63%`) | **`11.38 / 19.79`** |
| Arm D (`retract10`, exact $C=0$) | `5.142` | `0.936/0.012/0.052` | **`0.0000`** (`-100%`) | **`0.0000`** (`-100%`) | **`0.0000`** (`-100%`) | **`10.56 / 16.82`** |
| **AdamW `1e-3` Baseline** | `5.283` | `0.977/0.010/0.013` | `0.1003` | `0.0672` | `0.0032` | `47.28 / 75.15` |
| Arm C (`full_horiz`, `1e-3`) | `5.257` | **`1.000/0.000/0.000`** | `0.0102` (`-90%`) | `0.0057` (`-92%`) | `0.0001` (`-97%`) | **`44.99 / 52.58`** |
| Arm D (`retract10`, `1e-3`) | `5.281` | `0.933/0.011/0.056` | **`0.0000`** (`-100%`) | **`0.0000`** (`-100%`) | `0.0001` (`-97%`) | **`54.52 / 77.50`** |

![Figure 2: Experiment 1 causal falsification showing Horizontal AdamW slashes weight imbalance 72%-100% while leaving AdamW's residual excess kurtosis virtually identical to baseline.](/images/gauge-symmetry-two-key-outlier-law/part_d_exp1_horizontal_adamw.png)

**Clean causal falsification:** Eliminating **100.0%** of vertical gauge drift (or clamping $C_{\text{QK}} = C_{\text{VO}} = c_{\text{MLP}} = 0$ every 10 steps) barely nudges AdamW's residual kurtosis (`10.56–11.38` vs. `11.09` at `3e-4`; `41.24–54.52` vs. `47.28` at `1e-3`). High-LR Horizontal AdamW does yield a modest stability bonus (`-0.036` to `-0.068` nats better val loss on SwiGLU/GELU), but **bilinear fiber gauge drift is a co-occurring symptom of AdamW's diagonal preconditioning, not the causal driver of residual activation outliers.** The `3x–13x` kurtosis gap between AdamW and Muon lives inside the *horizontal* $O(d_{\text{model}})$ coordinate-basis update itself.

---

## 3. Experiment 2: The Two-Key O(d) Symmetry-Breaking Law

That conclusion points straight at the `L5 / final_ln` mystery. Why did `muon_lr3e-03` stay near Gaussian through `L0–L3` (`0.13–0.40`) yet spike to `18.12` at `L5` and `12.88` at `final_ln`, while pure `fp32` SGD spiked to `12.97` (`LayerNorm`) and `19.25` (`RMSNorm`) at `final_ln`?

We ran a **14-arm ablation ladder** (`6,000` steps each, `seed=1337`) crossing:
- Norm type (`LayerNorm` vs. strictly $O(d)$-equivariant `RMSNorm`),
- Norm gain learnability (learnable $\gamma$ vs. frozen $\gamma = 1$),
- Output head tying & optimizer (tied `wte`/`lm_head` on aux AdamW vs. **untied `lm_head` trained by Muon/SGD**),
- Token frequency distribution: Zipfian `FineWeb-Edu` vs. a **Structured Uniform-Frequency Token Stream** (`50M` tokens, `512` clusters cycling $c_{t+1} = (c_t + 1) \bmod 512$ with uniform within-cluster draws, max/min token freq `1.30x`, Bayes-optimal entropy `4.587` nats matching FineWeb-Edu's `~4.7` val loss so genuine sequence learning occurs with zero Zipfian skew).

Crucially, at every layer we measured both coordinate kurtosis and **Haar-random $O(512)$-rotated kurtosis** $\mathrm{kurt}(X_l R)$, plus the top-1 singular value energy share `top1E` and its cosine alignment `cosFreq` with the empirical unigram frequency direction $\hat{u}_{\text{freq}} \propto \sum_w (p(w) - 1/V) W_{\text{lm\_head}}[w, :]$.

![Figure 3: Experiment 2 14-arm ablation ladder proving the Two-Key O(d) symmetry-breaking cascade across Muon and fp32 SGD.](/images/gauge-symmetry-two-key-outlier-law/part_d_exp2_symmetry_cascade.png)

### 3.1 Complete 14-Arm Ladder (Step 6,000)

| Arm (`6,000` steps) | Val Loss | `embed` | `L0–L3` | `L4` | `L5` (`rot`) | `final_ln` (`rot`) | `fln` `top1E` | `fln` `cosFreq` | `fln` `v1max` | `ln_f` $\gamma$ ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`muon_ln_baseline`** (LN $\gamma,\beta$, tied, Zipf) | `4.723` | `3.82` | `0.26` | `1.31` | **`17.69`** (`0.22`) | **`13.05`** (`-0.03`) | `0.12` | `0.14` | `0.35` | `1.37x` |
| `muon_ln_frozen` (LN $\gamma=1$, tied, Zipf) | `4.757` | `2.75` | `0.26` | `0.60` | `11.30` (`0.19`) | `6.40` (`-0.03`) | `0.10` | `0.27` | `0.28` | `1.00x` |
| **`muon_rms_learnable`** (RMS $\gamma$, tied, Zipf) | `4.717` | `3.66` | `0.26` | `1.36` | **`18.12`** (`0.20`) | **`12.88`** (`-0.03`) | `0.12` | `0.14` | `0.32` | `1.38x` |
| `muon_rms_frozen` (RMS $\gamma=1$, tied, Zipf) | `4.755` | `2.72` | `0.23` | `0.58` | `12.09` (`0.18`) | `6.70` (`-0.03`) | `0.10` | `0.27` | `0.27` | `1.00x` |
| **`muon_rms_learnable_untied_muonhead`** (**untied Muon head**) | **`4.578`** | **`0.06`** | **`0.15`** | **`0.08`** | **`0.15`** (`0.24`) | **`0.05`** (`-0.01`) | **`0.37`** | **`0.42`** | **`0.16`** | `1.21x` |
| **`muon_rms_frozen_untied_muonhead`** ($\gamma=1$, **untied Muon head**) | **`4.584`** | **`0.07`** | **`0.14`** | **`0.10`** | **`0.21`** (`0.25`) | **`-0.04`** (`-0.01`) | **`0.35`** | **`0.45`** | **`0.15`** | `1.00x` |
| `muon_rms_learnable_uniform` (tied, **Uniform tok**) | `4.765` | `0.28` | `0.86` | `1.54` | **`1.79`** (`0.04`) | **`1.73`** (`-0.02`) | **`0.02`** | `0.02` | `0.13` | `1.12x` |
| `muon_rms_frozen_untied_muonhead_uniform` (full $O(d)$, Uniform) | `4.694` | `0.07` | `0.36` | `0.08` | **`0.03`** (`0.03`) | **`-0.02`** (`-0.01`) | **`0.03`** | `0.04` | `0.14` | `1.00x` |
| **`sgd_ln_baseline`** (`fp32`, LN $\gamma,\beta$, tied, Zipf) | `6.290` | `0.48` | `0.36` | `1.28` | `2.31` (`0.13`) | **`12.97`** (`0.08`) | `0.44` | `0.75` | `0.40` | `2.41x` |
| **`sgd_ln_frozen`** (`fp32`, LN $\gamma=1$, tied, Zipf) | `6.370` | `0.69` | `0.20` | `0.19` | **`0.15`** (`0.12`) | **`0.06`** (`0.03`) | **`0.40`** | **`0.86`** | **`0.13`** | `1.00x` |
| **`sgd_rms_learnable`** (`fp32`, RMS $\gamma$, tied, Zipf) | `6.296` | `0.51` | `0.41` | `1.55` | `2.88` (`0.13`) | **`19.25`** (`0.09`) | `0.45` | `0.72` | `0.46` | `2.59x` |
| **`sgd_rms_frozen`** (`fp32`, RMS $\gamma=1$, tied, Zipf) | `6.372` | `0.69` | `0.21` | `0.20` | **`0.16`** (`0.13`) | **`0.07`** (`0.04`) | **`0.40`** | **`0.86`** | **`0.13`** | `1.00x` |
| `sgd_rms_frozen_untied` (`fp32`, RMS $\gamma=1$, untied, Zipf) | `6.399` | `0.16` | `0.23` | `0.16` | **`0.07`** (`0.11`) | **`-0.04`** (`-0.00`) | `0.41` | `0.83` | `0.14` | `1.00x` |

*(Disclosure: the 14th arm, `sgd_rms_frozen_untied_uniform`, stayed at the random-guess ceiling `10.825` because plain SGD lacked adaptive scaling to learn 512 cluster embeddings in 6,000 steps; both Muon uniform arms learned cleanly to `4.694` and `4.765`, right next to FineWeb-Edu and the `4.587` Bayes optimum.)*

### 3.2 Reading Off the Two-Key Law

Every row of that table clicks together like clockwork:

1. **100% Coordinate-Basis Symmetry Breaking:** Rotating the residual stream by a single Haar-random orthogonal matrix $R \in O(512)$ collapses kurtosis to zero in every spiking arm (`18.12 → 0.20`, `13.05 → -0.03`, `19.25 → 0.09`). And `nopos0` matches full kurtosis within `0.05` — this is not a position-0 attention sink.
2. **Key 1 — Data Pressure (Zipfian Rank-1 Vector):** Natural language's Zipfian token frequencies force a huge rank-1 singular direction at the output boundary (`top1E = 0.35–0.45`, aligned up to **`cos = 0.86`** with the unigram frequency direction). Removing Zipfian skew at matched validation loss (`muon_rms_learnable_uniform`, `4.765`) collapses `top1E` to `0.02` and cuts kurtosis **`7.4x–10.1x`** even with learnable $\gamma$ and aux-AdamW `lm_head` still on.
3. **Key 2 — Symmetry-Breaking Axis Pinning:** A rank-1 vector alone produces **zero** coordinate kurtosis if it stays rotationally delocalized (`v1max ≈ 0.13–0.15`, right at $1/\sqrt{512}$). Coordinate outliers appear only when a non-$O(d)$-equivariant element pins that rank-1 vector onto standard axes (`v1max → 0.32–0.46`):
   - In **exact `fp32` SGD**, `lm_head` is *already* $O(d)$-equivariant, so learnable norm gain $\gamma$ (`gamRatio = 2.41x–2.59x`) is the **sole** boundary symmetry breaker! Freezing $\gamma = 1$ collapses `final_ln` kurtosis **`216x–275x`** (`12.97 → 0.06`, `19.25 → 0.07`) while the Zipfian rank-1 direction stays completely intact (`top1E = 0.40`, `cosFreq = 0.86`), merely delocalized!
   - In **`MuonWithAuxAdamW`**, **auxiliary AdamW on the tied `wte`/`lm_head`** is the primary symmetry breaker, with learnable $\gamma$ amplifying it `~2x`. **Simply untying `lm_head` and optimizing it with Muon (`muon_rms_learnable_untied_muonhead`) — even with learnable `RMSNorm` $\gamma$ still active — collapses `embed` `61x` (`3.66 → 0.06`), `L5` `121x` (`18.12 → 0.15`), and `final_ln` `258x` (`12.88 → 0.05`) while improving validation loss by `-0.139 nats` (`4.717 → 4.578`)!**

### 3.3 Closing the Loop: Parameter-Matched `untied_adamw_head` Control & Quantization Verdict

Two sharp follow-up questions immediately arise from Section 3.2:
1. **Did `untied_muon_head` improve validation loss (`-0.139 nats`) merely because untying adds `25.73M` output parameters, or because Muon is optimizing `lm_head`?**
2. **Does deleting the `L5 / final_ln` exit spike actually fix Part C's last-layer `ffn_down` (`L5.fc2`) quantization cliff — or does it trade weight-only KLD for activation-quant KLD?**

We closed both directly by running the exact parameter-matched control **`untied_adamw_head`** (`70,475,264` params, `tie_weights=False`, AdamW on `lm_head`, identical `seed=1337` and `6,000` steps) alongside matched checkpoints of `tied_adamw` (`44.74M`) and `untied_muon_head` (`70.48M`), then evaluating a 14-scheme PyTorch fake-quantization matrix plus per-layer `fc2` sensitivity across all `16,384` validation probe tokens:

| Arm (`RMSNorm` learnable, `6,000` steps) | Params | Val Loss (PPL) | `L5` / `final_ln` Kurt | `lm_head` `erank` | `L5.fc2` `W3A16` KLD (`L5/L0–4`) | Body `W4A16` KLD (`PPL`) | `+head` `W8A8_tok` KLD | `+head` `W4A4_tok` KLD (`PPL`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tied_adamw` | `44.74M` | `4.7186` (`112.0`) | `18.51 / 13.33` | `1.8` | `0.00776` (`4.00x`) | `0.01572` (`114.2`) | `0.00154` | `0.73976` (`261.1`) |
| **`untied_adamw_head` (control)** | **`70.48M`** | `4.7399` (`114.4`) | **`20.76 / 14.96`** | **`1.7`** | `0.00604` (`3.60x`) | `0.01189` (`116.5`) | `0.00133` | `0.59083` (`222.7`) |
| **`untied_muon_head`** | **`70.48M`** | **`4.5758` (`97.1`)** | **`0.21 / 0.06`** | **`502.5`** | **`0.00290` (`1.85x`)** | **`0.01139` (`98.0`)** | **`0.00103`** | **`0.58344` (`179.1`)** |

![Figure 3b: Parameter-matched untied_adamw_head control and 14-scheme quantization loop proving Muon on lm_head drives 100% of both the loss win and exit-kurtosis collapse while cutting the L5.fc2 cliff in half.](/images/gauge-symmetry-two-key-outlier-law/part_d_exp2_control_quant.png)

Three crisp takeaways emerge:
1. **"Untying adds params" is 100% falsified:** Untying `lm_head` under AdamW (`70.48M`) actually *worsens* validation loss (`4.7186 → 4.7399`) and *increases* exit kurtosis (`L5: 18.51 → 20.76`, `final_ln: 13.33 → 14.96`) because AdamW still collapses `lm_head` effective rank to **`1.7`**. Putting **Muon on the untied `lm_head`** at identical parameter count expands `lm_head` effective rank **`296x`** (`1.7 → 502.5 / 512`), collapses `L5` `99x` and `final_ln` `249x`, and improves validation loss **`-0.1641 nats`** (`4.7399 → 4.5758`).
2. **Part C's last-layer `L5.fc2` weight-only cliff is cut in half:** Deleting the `L5 / final_ln` exit spike cuts single-layer `L5.fc2` weight-only KLD **`-48.0%`** (`W2A16`: `4.31x → 2.19x`), **`-51.9%`** (`W3A16`: `3.60x → 1.85x`), and **`-41.1%`** (`W4A16`: `3.08x → 1.62x`), lowers `L5.fc2`'s share of full-body weight-only KLD from `9.3%–12.7%` down to `5.3%–5.8%`, and improves full-body `W3A16` (`-11.6%`, `z = -9.43`) and `W4A16` (`-4.2%`, `z = -4.05`).
3. **A mini-echo of the Muon Quantization Flip appears when `lm_head` itself is quantized:** Because Muon expands `lm_head` `erank` `296x`, quantizing `lm_head` in `W4A16_incl_head` adds slightly more self-KLD (`+13.4%`, `z = +11.29`, while still dominating on quantized PPL `98.7` vs. `117.5`) — whereas on activation quantization (`W8A8_tok_incl_head`), `untied_muon_head` wins by **`-22.3%` (`z = -20.25`)** and cuts the incremental `lm_head` `W16A4_tok` penalty **`3.4x`** (`+0.049` vs. `+0.167` nats). Across all `14/14` tested body and `+head` schemes, `untied_muon_head` finishes with the lowest absolute quantized perplexity.

---

## 4. Experiment 3: Honest Negative Kill Test on `Qwen2.5-7B` `q4_0` KV-Cache Quantization

Part C showed that `llama.cpp` absorbs QK/VO attention rebalancing on *weights* because row sub-blocks carry independent scales. What about the **quantized KV cache** (`-ctk q4_0 -ctv q4_0`), where a single runtime `q4_0` block shares one scale across `32` distinct RoPE planes of cached keys $k$ or `32` channels of cached values $v$?

Calibrating `Qwen2.5-7B` on disjoint `imatrix_calib.txt` (`8,192` tokens, exact `fp32`) looked super promising at first: within-32-element `q4_0` blocks, Key RMS varied by **`12.64x` on average (up to `83.99x` in peak layers)** and Value RMS varied by **`2.37x` (up to `3.67x`)**. We constructed 6 exact GQA zero-KL gauge-equalized models — including an exact power-of-two exponent-only variant (`kv_act_rms_pow2`) that achieved literal **`0.00e+00`** FP32 mantissa error and `5.5e-5` nats KLD in `llama.cpp` BF16+FP16KV.

Then we ran `58` real `llama.cpp` KV-cache evaluations (`16,320` scored tokens each on `WikiText-2` and `Python Code`) — and **every single equalization variant failed the kill test**:

| Regime & Corpus (`Qwen2.5-7B`) | Variant | PPL | Mean KLD | Top-1 (%) | $\Delta$ Mean KLD vs. `orig` (95% Boot CI) | Paired $z$ |
|---|---|---:|---:|---:|---:|---:|
| **BF16 + `q4_0` KV (Wiki)** | **`orig` (stock)** | `878.82` | **`5.00793`** | **`12.02%`** | — | — |
| BF16 + `q4_0` KV (Wiki) | `kv_act_max_eq` | `3124.94` | `6.28895` | `3.96%` | `+25.58%` `[+22.0, +29.3]` | `+15.02` |
| BF16 + `q4_0` KV (Wiki) | `kv_act_rms_pow2` | `7528.50` | `7.18211` | `2.40%` | `+43.41%` `[+39.0, +47.9]` | `+20.91` |
| **BF16 + `q8_0` KV (Wiki)** | **`orig` (stock)** | `6.63` | **`0.000634`** | `98.97%` | — | — |
| BF16 + `q8_0` KV (Wiki) | `kv_act_max_eq` | `6.63` | `0.000890` | `99.01%` | `+40.38%` `[-10.5, +119.0]` | `+1.29` |
| BF16 + `q8_0` KV (Wiki) | `kv_act_rms_pow2` | `6.64` | `0.002402` | `98.30%` | `+278.86%` `[+146.5, +496.1]` | `+3.41` |
| BF16 + `q8_0` KV (Wiki) | `kv_act_rms_eq` | `6.64` | `0.003342` | `98.26%` | `+427.13%` `[+222.1, +736.6]` | `+3.57` |
| **BF16 + `f16`K / `q4_0`V (Wiki)** | `orig` $\to$ `v_only_act_rms_eq` | `6.64 / 6.64` | `0.003064 → 0.003418` | `97.69% → 97.38%` | **`+11.55%`** `[+4.8, +18.3]` | **`+3.12`** |
| **BF16 + `f16`K / `q4_0`V (Code)** | `orig` $\to$ `v_only_act_rms_eq` | `4.26 / 4.26` | `0.001222 → 0.001488` | `98.23% → 98.20%` | **`+21.77%`** `[+14.2, +31.0]` | **`+5.51`** |

![Figure 4: Experiment 3 negative kill test on Qwen2.5-7B KV-cache quantization across q4_0, q8_0, and clean V-only q4_0 regimes.](/images/gauge-symmetry-two-key-outlier-law/part_d_exp3_kv_cache_quant.png)

### Root-Cause Physics & Grand Unification With Part C

Direct FP32 activation inspection explained both failures cleanly:

1. **Why even stock `Qwen2.5-7B` collapses on `-ctk q4_0` (`PPL = 878.8` GPU / `742.2` CPU):** `Qwen2.5-7B` carries colossal additive key biases (`k_proj.bias` up to `171.0` in L0 and **`415.3` in L27** — `99.2%` of total key amplitude!). Symmetric 4-bit quantization (`scale = 419/7 = 59.9`) rounds every token into the same bin (`7`), erasing the `±1.4–3.7` token-dependent key signal. Multiplicative $(\alpha Q, \alpha^{-1} K)$ scaling leaves the additive bias-to-signal ratio untouched and cannot fix it.
2. **Why shrinking `K` or `V` channels hurts even clean `q8_0` KV (`+20%` to `+546%`) and clean `q4_0` V-cache (`+8.8%` to `+22.5%`):** For a quantized tensor $\tilde{k} = \alpha^{-1} k$ paired with unquantized $\tilde{q} = \alpha q$, squared attention-logit error scales as:
   $$\mathbb{E}\big[(\Delta \ell)^2\big] \propto \left(\max_{j \in B} \frac{|k_j|}{\alpha_j}\right)^2 \sum_{p \in B} \alpha_p^2 \|q_p\|^2$$
   Shrinking large-RMS channels ($\alpha_p > 1$) in the *quantized* tensor while multiplying the unquantized partner moves in the **anti-AWQ direction** (starving high-sensitivity channels of quantization bins while magnifying rare token spikes in low-RMS channels — directly confirmed in PyTorch where `q8_0` logit error jumped `4.0x` in L5 and `3.1x` in L14, matching `llama.cpp`'s `3.8x` KLD jump).

This unifies Part C and Part D under one rule: exact zero-KL gauge transforms help quantization **only** when they shift dynamic range in the AWQ direction (giving *more* quantized resolution to high-sensitivity channels). Part C's `down_l2_eq` worked because `ffn_down` column norms were naturally anti-correlated (Spearman $-0.79$) with activation energy; equalizing `K/V` norms down pushes the exact opposite way.

---

## 5. Claim Ledger & Honest Caveats

| Finding | Primary Evidence | Honest Status |
|---|---|---|
| Bilinear fiber gauge drift causes AdamW residual outliers | 18 Horizontal AdamW runs (`72%–100%` less imbalance, kurtosis unchanged `10.56–11.38` vs. `11.09`) | **Falsified cleanly** |
| `L5 / final_ln` kurtosis spike is `100%` coordinate-basis-aligned | Haar $O(512)$ rotation collapses kurtosis `18.12→0.20`, `13.05→-0.03`, `19.25→0.09` | **Exact geometric proof** |
| Two-Key $O(d)$ Symmetry-Breaking Law (Zipfian + Axis Pinning) | 14-arm ablation ladder across Muon + `fp32` SGD + Uniform stream (`7.4–275x` collapse) | **Mechanistically proved (`45M`)** |
| Untying `lm_head` under Muon fixes boundary kurtosis, helps loss & halves `L5.fc2` cliff | vs. param-matched `untied_adamw_head`: `L5` `99x`↓, `final_ln` `249x`↓, val **`-0.164 nats`**, `L5.fc2` `W3A16` **`-52%`**, `+head W8A8` **`-22.3%`** | **Causally proved (`70.5M` matched)** |
| GQA K/V channel equalization improves `Qwen2.5-7B` KV-cache quant | Worse in `58/58` tests across `q4_0`, `q8_0`, and clean `f16K/q4V` (`+8.8%` to `+546%`) | **Falsified cleanly (anti-AWQ)** |

> **Honest Caveats:**
> - Experiments 1 and 2 ran at `44.74M–70.48M` parameters (`seed=1337`, `6,000` steps, constant LR, no warmup). The parameter-matched `untied_adamw_head` control (`70.48M`) definitively rules out extra output parameters as the cause of either the `-0.164 nats` val-loss win or the `99x–249x` exit-kurtosis collapse — both require Muon on `lm_head` (which also raises `lm_head` `erank` from `1.7` to `502.5` and trades `+13.4%` `+head W4A16` self-KLD for `-22.3%` `+head W8A8_tok` and `-52%` `L5.fc2` cliff KLD).
> - Experiment 3 tested `Qwen2.5-7B` specifically (which has unusually large `q/k/v` biases); bias-free models like `Llama-3.1-8B` will not suffer the `k_proj.bias = 415` `q4_0` collapse, though the anti-AWQ scaling law still applies to naive RMS shrinking.

---

## 6. Prior Work & Attribution

- **Outlier-Safe Pre-Training (OSP):** Park et al. (*Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models*, 2025) demonstrated at `1.4B / 1T`-token scale that Muon combined with single-scale norms (`SSNorm`) and decoupled embedding projections suppresses outliers for `W4A4` quantization. Experiment 2 provides a controlled 15-arm causal dissection separating the Zipfian data key from learnable $\gamma$ and auxiliary-AdamW `lm_head` pinning — and shows via the parameter-matched `untied_adamw_head` control that untying `lm_head` onto Muon alone achieves `99x–249x` exit-kurtosis collapse, `-0.164 nats` better loss, and a `~2x` reduction in the last-layer `L5.fc2` quantization cliff even with learnable `RMSNorm` $\gamma$ retained.
- **Privileged Bases & Neural Mechanics:** Elhage et al. (2023), He et al. (NeurIPS 2024), Sun et al. (COLM 2024), Kunin et al. (ICLR 2021), and Tanaka & Kunin (NeurIPS 2021).

All `63` unit tests, `gauge_projection.py`, experiment scripts, raw CSV/JSON results, and figures live at [github.com/thisis-Blake/weight-quant-audit](https://github.com/thisis-Blake/weight-quant-audit).
