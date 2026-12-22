---
title: "SwiGLU Gauge Symmetry & Zero-Byte Quantization Rescue (model-surgery v0.2.0)"
subtitle: "Why rescaling up_proj and down_proj across SwiGLU's continuous bilinear symmetry cuts aggressive Q2_K, Q3_K_S, and Q4_0 KL divergence by 8.3%-12.0% at zero extra bytes and 0% latency tax — and stacks with a LoRA rescue adapter to -65.9% KLD on Q2_K in stock llama.cpp."
pubDate: 2026-12-17T17:00:00Z
category: "Quantization & Optimization"
tags: ["Quantization", "llama.cpp", "Gauge-Symmetry", "SwiGLU", "LoRA", "MoE", "model-surgery"]
heroImage: "/images/swiglu-gauge-symmetry-zero-byte-quantization-rescue/fig1_llamacpp_ppl_and_stacking.png"
heroAlt: "Live stock llama-perplexity results on Qwen2.5-1.5B-Instruct across Q4_K_M, Q4_0, Q3_K_S, and Q2_K showing zero-byte down_l2_eq rebalancing, activation-weighted SVD rescue-gguf LoRA adapters, and stacked KLD recovery reaching -65.9% on Q2_K and -52.8% on Q3_K_S."
featured: false
draft: false
verdict: "Exploiting SwiGLU's exact continuous scaling symmetry via streaming FP64 rebalancing (model-surgery rebalance-hf v0.2.0) collapses down_proj 32-column L2 scatter from 3.684x to 1.004x and cuts live stock llama.cpp KL divergence by -11.97% (Q4_0), -9.62% (Q2_K, -2.87 PPL), and -8.34% (Q3_K_S) at 0 extra bytes and 0.0% tok/s penalty — and stacks with division-free activation-weighted SVD --lora rescue to erase 76.9% of the Q2_K PPL gap (-65.9% KLD) at 204.6 tok/s live decode on an 8 GB RTX 3070. The adapter narrows the gap to the next stock quant but does not beat it: plain Q3_K_S, 10 MiB larger, still scores better and decodes faster."
hardwareNote: "All live quantization, llama-perplexity (--kl-divergence), llama-bench, and llama-completion (--perf) measurements ran on unmodified stock llama.cpp (build 12977, commit 1579b0254, official full-cuda-v1.1.1 image) on a single 8 GB NVIDIA RTX 3070 (7.64 GiB planner VRAM budget out of 8,192 MiB physical VRAM) with strictly disjoint calibration vs. judge corpora (verify_disjoint = True, 0 shared sequences or 8-token/10-word/64-char shingles)."
abstract: "Continuous reparameterization symmetries in Transformer weights are not merely mathematical curiosities — when a gauge transformation aligns with a quantizer's block geometry, it improves low-bit accuracy for literally zero extra bytes and zero inference overhead. While our earlier audit showed that attention QK/VO rebalancing is absorbed by GGUF per-block scales, SwiGLU MLPs carry a different symmetry: SiLU acts only on gate_proj, leaving (up_proj, down_proj) strictly bilinear across every intermediate hidden channel. Rescaling row j of up_proj by s_j and column j of down_proj by 1/s_j leaves FP64 outputs invariant (< 1e-10), yet changes how down_proj columns compete inside GGUF's 16- and 32-element row quantization blocks. In model-surgery v0.2.0, streaming Safetensors rebalancing (rebalance-hf) equalizes down_proj column L2 norms in FP64 (collapsing Qwen2.5-1.5B-Instruct 32-column block scatter from 3.684x to 1.004x) with zero calibration data and zero architecture changes. Validated live on unmodified stock llama.cpp (build 12977) on an 8 GB RTX 3070 across strictly disjoint held-out corpora, rebalance-hf alone cuts Q4_0 KLD by -11.97%, Q2_K KLD by -9.62% (-2.87 PPL), and Q3_K_S KLD by -8.34% (-0.39 PPL) at 0 extra bytes and 0.0% decode latency tax — echoing our separate PyTorch W3A16 ablation (-15.70% KLD, z = -18.91). Stacking rebalance-hf with division-free activation-weighted SVD --lora adapters (rescue-gguf) erases 76.9% of Q2_K's PPL gap (30.82 -> 16.46, -65.9% KLD, 204.6 tok/s live llama-completion decode) and 55.8% of Q3_K_S's gap (-52.8% KLD), although plain Q3_K_S, only 10 MiB larger than the rescued Q2_K, still beats it on both quality and speed. Live profiling also exposes that stock llama.cpp --lora decode overhead is kernel-launch bound (tensor count) rather than rank bound. We also summarize v0.2.0's hardware-calibrated pack-plan (0.06%-0.66% VRAM error on 7/9 non-OOM calibrated plans, running a 35B MoE live at 44.2 tok/s on 8 GiB VRAM) and 12-layer zero-byte MoE router recalibration scaling."
tldr:
  - "Exact SwiGLU gauge symmetry (down_l2_eq): because SiLU acts only on gate_proj, scaling (W_up[j,:], b_up[j]) by s_j and W_down[:,j] by 1/s_j preserves the MLP exactly (< 1e-10 FP64; live FP16 llama-perplexity KLD = 0.00029) while collapsing Qwen2.5-1.5B down_proj 32-column block scatter from 3.684x to 1.004x."
  - "Zero-byte, zero-latency stock llama.cpp rescue (rebalance-hf): with 0 extra bytes, 0 calibration tokens, and 0.0% tok/s penalty, down_l2_eq cuts live Q4_0 KLD -11.97% (-0.18 PPL), Q2_K KLD -9.62% (-2.87 PPL), Q3_K_S KLD -8.34% (-0.39 PPL), and Q4_K_M KLD -2.57% (inside its error bars) — echoing a separate PyTorch W3A16 ablation at -15.70% KLD (z = -18.91)."
  - "Stacking with rescue-gguf --lora & kernel-launch discovery: stacking down_l2_eq + activation-weighted SVD r=32 cuts Q2_K PPL 30.82 -> 16.46 (76.9% gap erased, -65.9% KLD, 715.43 MiB total) at 204.6 tok/s live decode (-31.1% vs Q2_K base), and cuts Q3_K_S KLD -52.8%. Plain Q3_K_S (725.69 MiB) still beats the rescued Q2_K: PPL 16.17, KLD 0.301, 241.5 tok/s. Scaling rank 4x (r=8 -> 32) adds only +0.5 to +1.8 percentage points of decode overhead (0.6%-2.6% extra per-token latency) because stock llama.cpp --lora is kernel-launch bound, not rank bound."
  - "Verified model-surgery v0.2.0 toolkit highlights: calibrated pack-plan hits 0.06%-0.66% VRAM error on 7/9 non-OOM plans (running Qwen4-35B-A3B live at 44.2 tok/s on 8 GiB VRAM and unlocking +33.0% decode on Qwen3.5-9B-Q8_0), while scaling MoE depth 3x (4/28 -> 12/28 layers) boosts zero-byte router recalibration 3.5x-4.8x on Q4_0 KLD (+5.26% KLD, -0.31 to -0.35 PPL)."
---

## 1. Why SwiGLU's Scaling Symmetry Moves Real GGUF Quantizers (When Attention Rebalancing Didn't)

In our earlier audit [Measuring Weight Imbalance, Super Weights, and What Actually Moves the llama.cpp GGUF Quantization Frontier](/posts/routh-audit-gguf-quantization/), we saw a striking contrast between two mathematically exact zero-KL gauge symmetries:

- **Attention $QK/VO$ rebalancing** equalized Query–Key and Value–Output norm ratios down to `~10⁻⁹` — yet produced a pure null result (`-1.05%` to `+0.54%` KLD noise) in real `llama.cpp` GGUFs.
- **SwiGLU `down_l2_eq` rebalancing**, by contrast, cut low-bit `Q2_K` and `Q3_K_S` quantization error at **zero extra bytes and zero inference overhead**. (Spending `22–25 MiB` to promote just the last layer's `ffn_down` tensor to `Q6_K` did better still on `Q3_K_S`; this post is about what you can get for free.)

The difference comes down to **how GGUF quantizers slice matrices into blocks**.

Inside a modern SwiGLU MLP (`Qwen2.5`, `Qwen3`, `Llama-3`, `Mistral`, and routed SwiGLU MoE experts), the hidden state $x \in \mathbb{R}^{d_{\text{model}}}$ passes through three linear projections:

$$\mathrm{MLP}(x) = W_{\text{down}}\!\left(\mathrm{SiLU}(W_{\text{gate}} x + b_{\text{gate}}) \odot (W_{\text{up}} x + b_{\text{up}})\right) + b_{\text{down}}$$

where $W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{model}}}$ and $W_{\text{down}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$. Look carefully at where the nonlinearity sits: $\mathrm{SiLU}(\cdot)$ acts **only** on the `gate_proj` branch. The elementwise product $\odot$ with the `up_proj` branch is strictly **linear** in every intermediate coordinate $j \in \{1, \dots, d_{\text{ff}}\}$.

That creates an exact, continuous $( \mathbb{R}_{>0} )^{d_{\text{ff}}}$ gauge symmetry. For *any* vector of positive per-channel scales $s \in \mathbb{R}_{>0}^{d_{\text{ff}}}$, transforming

$$W_{\text{up}} \;\mapsto\; \operatorname{diag}(s)\, W_{\text{up}}, \qquad b_{\text{up}} \;\mapsto\; s \odot b_{\text{up}}, \qquad W_{\text{down}} \;\mapsto\; W_{\text{down}}\, \operatorname{diag}(s)^{-1}$$

while leaving $W_{\text{gate}}$, $b_{\text{gate}}$, and $b_{\text{down}}$ untouched cancels identically inside the Hadamard product:

$$\left(W_{\text{down}} \operatorname{diag}(s)^{-1}\right)\!\Big(\mathrm{SiLU}(W_{\text{gate}} x + b_{\text{gate}}) \odot \operatorname{diag}(s)(W_{\text{up}} x + b_{\text{up}})\Big) \;=\; \mathrm{MLP}(x).$$

Mathematically, the full-precision function does not change at all (`< 10⁻¹⁰` relative difference in FP64). **Yet a block quantizer sees a completely different matrix:**

1. **Why `W_down` suffers from column scatter:** `llama.cpp` quantizes every 2D linear weight matrix along its **contiguous input dimension** (`ne[0]` in GGML's column-major shape convention, which matches PyTorch's row-major `[out_features, in_features]` storage): standalone `32`-element blocks in `Q4_0`, and `256`-element super-blocks subdivided into `16`-element (`Q2_K`, `Q3_K`) or `32`-element (`Q4_K`) sub-blocks. In `ffn_down.weight` (`[d_model, d_ff]`, `ne[0] = d_ff`), adjacent entries inside a contiguous block span **different intermediate channels $j$**. When one channel has a `3.7×` larger column $\ell_2$ norm than its neighbors in the same block, it hijacks the shared block scale and forces the remaining channels into coarse rounding buckets — devastating at 2-bit (`4` levels) and 3-bit (`8` levels).
2. **Why `W_up` absorbs the inverse scaling almost for free:** In `ffn_up.weight` (`[d_ff, d_model]`, `ne[0] = d_model`), every quantization block lies entirely inside a *single* output row $j$. Rescaling row $j$ of `W_up` by $s_j$ multiplies *every* element inside every block of row $j$ by the exact same scalar $s_j$. A row-wise block quantizer absorbs $s_j$ directly into row $j$'s block scales, introducing **nearly zero extra intra-block distortion** (exact for continuous scales, and empirically tiny despite FP16 rounding and `Q2_K`/`Q3_K`'s quantized two-level super-block scales — verified at live FP16 `Mean KLD = 0.00029` in Section 3).

### Closed-Form, Data-Free `down_l2_eq` in `model-surgery rebalance-hf` (v0.2.0)

In `model-surgery` v0.2.0, `rebalance-hf` computes the exact closed-form scale vector per SwiGLU layer in FP64 — requiring **zero calibration tokens, zero GPU, and zero extra parameters**:

$$s_j = \operatorname{clip}\!\left(\frac{\|W_{\text{down}, :, j}\|_2}{\exp\!\left(\frac{1}{d_{\text{ff}}} \sum_{k=1}^{d_{\text{ff}}} \ln \|W_{\text{down}, :, k}\|_2\right)},\; 0.05,\; 20.0\right)$$

Using the geometric mean preserves the global scale determinant ($\prod_j s_j = 1$) prior to clamping, while clamping symmetrically to $[0.05, 20.0]$ bounds both upward scaling of `W_up` ($\le 20\times$) and inverse scaling of `W_down` ($\le 20\times$), preventing near-dead or outlier channels from overflowing or underflowing BF16/FP16 on either side.

Under the hood, `rebalance_hf_checkpoint` runs a clean two-pass streaming pipeline over single- or multi-shard HuggingFace Safetensors directories:

1. **Header-only pass:** Discovers all `(gate_proj.weight, up_proj.weight, down_proj.weight)` triplets (plus optional `up_proj.bias`) across shards without loading payloads.
2. **Shard-by-shard FP64 rescaling:** Streams one shard at a time so peak RAM stays bounded to a single shard, casts back to native storage dtype with finite-value guards, copies `gate_proj`, all non-MLP tensors, shard metadata, tokenizer, and config files bit-for-bit, optionally verifies forward invariance (`--verify-invariance`), and writes a structured `rebalance_receipt.json`.

On `Qwen2.5-1.5B-Instruct` (`28` SwiGLU layers), zero channels hit the `[0.05, 20.0]` clamp; exact FP64 equalization set every column $\ell_2$ norm to its layer geometric mean, leaving only uniform `~0.4%` BF16-cast rounding jitter across all 28 layers — collapsing 32-column block $\ell_2$ scatter from a **`3.684×` layer max (`2.572×` layer mean) down to `1.004×` (both max and mean)**!

---

## 2. PyTorch Real-GPU Verification: `down_l2_eq` Across Bit-Widths & Exit-Head Protection

Before building real GGUFs, we evaluated `down_l2_eq` alongside our real-GPU quantization flip matrix and exit-head (`output.weight`) protection sweep on an isolated **8 GB NVIDIA RTX 3070** (`EleutherAI/pythia-410m`, `EleutherAI/pythia-1b`, and `Qwen/Qwen2.5-1.5B-Instruct`). Every run enforced a strict calibration/judge split via `CalibrationDataset` / `JudgeDataset` (`verify_disjoint = True`: `0` shared sequences, `0` shared 8-token, 10-word, or 64-char shingles; `64` held-out judge sequences $\times$ `256` tokens = `16,384` tokens, yielding `64 × 255 = 16,320` scored next-token positions with `2,000`-resample paired sequence-level percentile bootstrap 95% CIs).

![Figure 1: Real-GPU benchmark on RTX 3070 — quantization flip matrix across Pythia-410m/1b and Qwen2.5-1.5B (Panel A), exit-head Q8_0 vs Q6_K/Q4/Q3 protection (Panel B), and zero-byte SwiGLU down_l2_eq KLD changes across W3A16, W4A4_g32, W4A16, and W4A4_tok on Qwen2.5-1.5B (Panel C).](/images/swiglu-gauge-symmetry-zero-byte-quantization-rescue/fig2_real_quant_flip_and_head_protection.png)

### 2.1 Zero-Byte `down_l2_eq` in PyTorch (`Qwen2.5-1.5B-Instruct`, All `28` Layers)

In native BF16, rebalancing across all 28 layers preserved forward invariance within 7-bit BF16 mantissa rounding (`KLD = 0.00108`, `ΔPPL = +0.00446`). Quantizing immediately revealed where the gauge symmetry pays off — and where it honestly does not:

| Quantization Scheme | Unrebalanced PPL / KLD | After `down_l2_eq` PPL / KLD | Paired $\Delta$KLD `[95% CI]` (% Change)\* | Paired $z$ | $\Delta$PPL `[95% CI]` | Verdict |
| :--- | :---: | :---: | :--- | ---: | :--- | :---: |
| **`W3A16` (weight-only 3-bit)** | `21.195 / 0.41876` | **`20.054 / 0.35301`** | **`-0.06575 [-0.07237, -0.05935]` (`-15.70%`)** | **`-18.91`** | **`-1.141 [-1.567, -0.821]`** | **MAJOR WIN** |
| **`W4A4_g32` (act group-32)** | `19.267 / 0.31340` | **`19.321 / 0.30136`** | **`-0.01205 [-0.02095, -0.00217]` (`-3.84%`)** | **`-2.53`** | `+0.054 [-0.214, +0.318]` | **KLD-only (PPL-neutral)** |
| **`W4A16` (weight-only 4-bit)** | `16.035 / 0.09720` | **`16.035 / 0.09395`** | **`-0.00326 [-0.00568, -0.00088]` (`-3.35%`)** | **`-2.64`** | `-0.0003 [-0.095, +0.094]` | **KLD-only (PPL-neutral)** |
| `W4A4_tok` (per-token act) | `25,149 / 7.75631` | `27,534 / 7.80989` | `+0.05357 [-0.10161, +0.22845]` (`+0.69%`) | `+0.64` | `+2,384.8` | **Null / Collapsed** |

*\*Paired $\Delta$KLD and paired $z = \bar{\Delta} / \mathrm{SE}(\Delta)$ are computed on full-precision per-sequence differences (`0.301358 - 0.313404 = -0.012046` on `W4A4_g32`); CIs are 2,000-resample percentile bootstraps.*

The physical pattern is textbook: the more aggressive the weight quantization (`W3A16` vs. `W4A16`), the larger the zero-byte gain (`-15.70%` KLD and `-1.14` PPL at `W3A16`, whereas `W4A16` and `W4A4_g32` show statistically significant KLD reductions that are PPL-neutral within their 95% CIs). Meanwhile, ungrouped per-token activation quantization (`W4A4_tok`) is already catastrophically broken by axis-aligned residual-stream outliers (`PPL > 25k`), so weight rebalancing cannot fix it until group-32 activation scaling (`W4A4_g32`) removes the activation collapse first.

### 2.2 Companion Finding: Exit-Head (`output.weight`) Protection & the `15×` `SSNorm` Threshold

Panel B of Figure 1 documents a clean companion rule verified across `Pythia-1b` (`50,304` vocab, `22.46×` `SSNorm` head spike) and `Qwen2.5-1.5B-Instruct` (`151,936` vocab, `12.20×` peak/RMS, cleanly untied during sweeps so `embed_tokens` is never corrupted):

- Pinning `output.weight` to **`Q8_0`** is virtually indistinguishable from `FP16`/`BF16` (**$\Delta$KLD $\le 1.0 \times 10^{-4}$** on `W4A16`, $\le 4.4 \times 10^{-4}$ on `W3A16`, $\Delta$PPL $\le +0.004$).
- Dropping the head to `Q6_K` (256-element super-blocks) raises head distortion `7.8×` on `Pythia-1b` (`+0.00047` KLD, $z = +10.2$) and `22×` on `Qwen2.5-1.5B` (`+0.00219` KLD, $z = +19.7$); dropping to `Q3_g32` blows up `Qwen2.5-1.5B` by **`+0.178` KLD / `+4.10` PPL**.
- **Crucial live `llama-quantize` check (Section 3):** Because stock `llama-quantize` *already* stores tied `token_embd.weight` (`151,936 × 1,536 = 233.4M` weights) in `Q6_K` (`6.5625` bpw $\approx 182.6$ MiB), adding `--output-tensor-type q8_0` (`8.5` bpw $\approx 236.5$ MiB, a **`+53.9 MiB`** net bump: `725.69 -> 779.59 MiB` on `Q3_K_S`, `644.97 -> 698.88 MiB` on `Q2_K`) on sub-threshold `Qwen2.5-1.5B` (`12.2× < 15×`) gave only `-0.0010` KLD on `Q3_K_S` and null on `Q2_K`. Above the threshold the bump does pay off in live `llama.cpp`: on `1T-Muon` (a `1.4B` model trained with Muon on one trillion tokens), whose head has a `19.1×` within-row peak/RMS, pinning the output and embedding tables to `q8_0` [cut `Q4_K_M` + imatrix KLD by `49%` on WikiText-2 and `39%` on Python code](/posts/muon-quantization-flip/). So turn on `--output-tensor-type q8_0` when `model-surgery audit` flags **`peak/RMS >= 15×`** (as in `Pythia-1b 22.5×`, `Qwen3.5-9B 23.0×`, and `Qwen4-35B-A3B 21.6×`) or whenever a quant recipe drops the exit head below `Q6_K`.

---

## 3. Live Stock `llama.cpp` Validation: `rebalance-hf` Alone & Stacked With `rescue-gguf`

Simulated fake quantization is only a hypothesis until it runs inside **unmodified upstream `llama.cpp` C++/CUDA binaries** (build `12977`, commit `1579b0254`). We converted both standard and `down_l2_eq`-rebalanced `Qwen2.5-1.5B-Instruct` checkpoints via stock `convert_hf_to_gguf.py --outtype f16` (`2,950.35 MiB`), quantized them with stock `llama-quantize` across `Q4_K_M`, `Q4_0`, `Q3_K_S`, and `Q2_K`, and scored **all `45` model/adapter runs** with stock `llama-perplexity --kl-divergence` on strictly disjoint `judge.txt` (`16,430` total tokens in `32` windows of `512`; `llama-perplexity` scores only the second half of each window, so `32 × 255 = 8,160` scored tokens — distinct from Section 2's PyTorch `64 × 256` sequence corpus; KLD-matched FP16 reference `PPL = 12.1472`, standalone `12.1627 ± 0.4200`).

Two verification checks anchored the pipeline before a single PPL number was recorded:

1. **Bit-exact pure-NumPy `Q2_K` and `Q3_K` decoding:** `model-surgery`'s pure-NumPy decoders (`gguf_io.py`, covering all 11 major formats `F32/F16/BF16/Q8_0/Q4_0/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ4_NL`) matched upstream `gguf-py` to **`max_abs_err = 0.000e+00`** on real `llama-quantize` tensors.
2. **Exact HF $\leftrightarrow$ GGUF tensor layout alignment:** Across all `196/196` linear projections of `Qwen2.5-1.5B-Instruct` (`28` layers $\times$ `attn_q/k/v/output` + `ffn_gate/up/down`), our layout mapper verified **`min_cosine_sim = 1.000000`** (`max_abs_diff = 2.98 × 10⁻⁸`), with a hard `cos_min >= 0.70` assertion preventing silent RoPE-permutation or transpose bugs across model families.

![Figure 2: Live stock llama-perplexity PPL and KL-divergence recovery on Qwen2.5-1.5B-Instruct across Q4_K_M, Q4_0, Q3_K_S, and Q2_K — showing standalone zero-byte down_l2_eq rebalancing, rescue-gguf --lora adapters, and stacked gains reaching -65.9% KLD on Q2_K and -52.8% on Q3_K_S.](/images/swiglu-gauge-symmetry-zero-byte-quantization-rescue/fig1_llamacpp_ppl_and_stacking.png)

### 3.1 Live Stock `llama-perplexity --kl-divergence` Results (`Qwen2.5-1.5B-Instruct`, RTX 3070)

| Quant (`MiB`) | Configuration | Extra Size | Held-Out PPL | $\Delta$PPL vs. FP16 | PPL Gap Rec % | Mean KLD | **KLD Rec %** | Top-1 Agree |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **FP16** (`2,950.35`) | `std_f16` (KLD ref) | `0 B` | `12.1472`\* | `+0.000` | — | `0.00000` | — | `100.00%` |
| | `down_l2_eq` (FP16 invariance) | `0 B` | `12.1576` | `+0.010` | — | **`0.00029`** | — | `98.80%` |
| **`Q4_K_M`** (`940.37`) | Baseline stock `llama-quantize` | `0 B` | `12.6917` | `+0.544` | `0.0%` | `0.04804` | `0.0%` | `88.50%` |
| | **`rebalance-hf` (`down_l2_eq`)** | **`0 B`** | **`12.6426`** | `+0.495` | **`+9.0%`** | **`0.04680`** | **`+2.57%`** | `88.58%` |
| | `rescue-gguf` `all_linear r=16` | `35.24 MiB` | `12.4423` | `+0.295` | `+45.8%` | `0.02987` | `+37.82%` | `90.56%` |
| | **Stacked `l2eq + all r=16`** | `35.24 MiB` | **`12.4353`** | `+0.288` | **`+47.1%`** | **`0.02981`** | **`+37.95%`** | **`90.60%`** |
| **`Q4_0`** (`891.64`) | Baseline stock `llama-quantize` | `0 B` | `13.3115` | `+1.164` | `0.0%` | `0.09643` | `0.0%` | `83.89%` |
| | **`rebalance-hf` (`down_l2_eq`)** | **`0 B`** | **`13.1307`** | `+0.983` | **`+15.5%`** | **`0.08489`** | **`+11.97%`** | **`84.84%`** |
| | `rescue-gguf` `all_linear r=16` | `35.24 MiB` | `12.7976` | `+0.650` | `+44.1%` | `0.05640` | `+41.51%` | `88.05%` |
| | **Stacked `l2eq + all r=16`** | `35.24 MiB` | **`12.7121`** | `+0.565` | **`+51.5%`** | **`0.05216`** | **`+45.91%`** | **`88.46%`** |
| **`Q3_K_S`** (`725.69`) | Baseline stock `llama-quantize` | `0 B` | `16.1732` | `+4.026` | `0.0%` | `0.30079` | `0.0%` | `73.76%` |
| | **`rebalance-hf` (`down_l2_eq`)** | **`0 B`** | **`15.7867`** | `+3.639` | **`+9.6%`** | **`0.27571`** | **`+8.34%`** | **`74.93%`** |
| | `rescue-gguf` `hotspots r=16 / 32` | `10.51 / 21.01 MiB` | `15.28 / 15.12` | `+3.14 → +2.97` | `+22.1% → +26.2%` | `0.2500 → 0.2403` | `+16.9% → +20.1%` | `76.12% → 76.65%` |
| | `rescue-gguf` `all_linear r=8 / 16 / 32` | `17.64 / 35.24 / 70.46 MiB` | `14.36 / 14.11 / 13.91` | `+2.21 → +1.76` | `+45.1% → +56.2%` | `0.1780 → 0.1464` | `+40.8% → +51.3%` | `79.35% → 81.72%` |
| | **Stacked `l2eq + all r=8 / 16 / 32`** | `17.64 / 35.24 / 70.46 MiB` | **`14.30 / 14.12 / 13.93`** | `+2.15 → +1.78` | **`+46.6% → +55.8%`** | **`0.1715 → 0.1419`** | **`+43.0% → +52.8%`** | **`79.61% → 81.46%`** |
| **`Q2_K`** (`644.97`) | Baseline stock `llama-quantize` | `0 B` | `30.8162` | `+18.669` | `0.0%` | `0.99101` | `0.0%` | `55.83%` |
| | **`rebalance-hf` (`down_l2_eq`)** | **`0 B`** | **`27.9509`** | `+15.804` | **`+15.3%`** | **`0.89564`** | **`+9.62%`** | **`58.03%`** |
| | `rescue-gguf` `hotspots r=8 / 16 / 32` | `5.26 / 10.51 / 21.01 MiB` | `27.26 / 26.96 / 26.90` | `+15.11 → +14.76` | `+19.1% → +21.0%` | `0.8720 → 0.8610` | `+12.0% → +13.1%` | `57.94% → 58.52%` |
| | `rescue-gguf` `all_linear r=8 / 16 / 32` | `17.64 / 35.24 / 70.46 MiB` | `17.94 / 17.19 / 16.50` | `+5.80 → +4.35` | `+69.0% → +76.7%` | `0.4262 → 0.3480` | `+57.0% → +64.9%` | `70.75% → 72.19%` |
| | **Stacked `l2eq + all r=8 / 16 / 32`** | `17.64 / 35.24 / 70.46 MiB` | **`17.94 / 17.21 / 16.46`** | **`+5.79 → +4.31`** | **`+69.0% → +76.9%`** | **`0.4201 → 0.3377`** | **`+57.6% → +65.9%`** | **`70.62% → 72.41%`** |

*\*Standalone `std_f16` PPL is `12.1627 ± 0.4200`; all paired $\Delta$PPL, KLD, and KLD recovery percentages are computed from unrounded 6-decimal `llama-perplexity --kl-divergence` outputs (e.g., `Q4_K_M`: `0.048036 -> 0.046801 = -2.57%`) against the KLD-matched FP16 reference `12.1472`.*

Four sharp empirical findings stand out:

1. **Truly free lunch from `rebalance-hf` (`0 B`, `0%` latency tax):** Before touching any LoRA adapter, zero-byte `down_l2_eq` cuts live `Q4_0` KLD **`-11.97%`**, `Q2_K` KLD **`-9.62%` (`-2.87` PPL, Top-1 `+2.20 pp`)**, and `Q3_K_S` KLD **`-8.34%` (`-0.39` PPL)** — with live FP16 invariance confirmed to `Mean KLD = 0.00029 ± 0.000004`. The small `Q4_K_M` change (`0.0480 ± 0.0010 -> 0.0468 ± 0.0011`) is inside its error bars. The `0%` latency tax follows from the file itself: same tensor types, same size, same kernels. We did not time the rebalanced files separately.
2. **Stacked `Q2_K` approaches `Q3_K_S` but does not beat it:** Stacking `rebalance-hf` + division-free activation-weighted SVD `rescue-gguf` (`all_linear r=32`, `644.97 + 70.46 = 715.43 MiB` total — **still `10.26 MiB` smaller than unrescued `Q3_K_S` at `725.69 MiB`!**) drops `Q2_K` PPL from **`30.82` all the way to `16.46`** (`76.9%` of the PPL gap erased), cuts Mean KLD **`-65.9%` (`0.9910 -> 0.3377`)**, and jumps Top-1 agreement **`+16.58 pp` (`55.83% -> 72.41%`)**. Similarly, stacked `Q4_0` + `r=16` (`891.64 + 35.24 = 926.88 MiB`) reaches `PPL 12.71` / `KLD 0.0522` — nearly matching `Q4_K_M` (`12.69` / `0.0480` at `940.37 MiB`). In both cases the plain quant one step up is only `10–14 MiB` larger, scores slightly better, and pays no `--lora` tax (`Q3_K_S`: `16.17` PPL, `0.3008` KLD, `241.5` vs. `204.6 tok/s`).
3. **Honest sub-additivity (and the noise floor):** Stacking `down_l2_eq` underneath `all_linear` SVD rescue lowers Mean KLD in all `8` pairs we ran (`Q4_0 r=16`: `-7.5%` additional; `Q3_K_S r=32`: `-3.1%`; `Q2_K r=32`: `-3.0%`; `Q4_K_M r=16`: `-0.2%`), but each step is small next to its error bars (`Q3_K_S r=32`: `0.1464 ± 0.0038 -> 0.1419 ± 0.0033`). The gains are sub-additive because activation-weighted SVD already repairs much of the same `ffn_down` outlier subspace — and on `Q3_K_S` at `r=16/32`, stacked PPL is no better than unstacked `all_linear` (`14.12 / 13.93` vs. `14.11 / 13.91`).
4. **Why `hotspots_v_and_down` behaves differently on uniform `Q4_0` vs. mixed-precision K-quants:** On uniform `Q4_0`, targeting only the `56/196` `attn_v` + `ffn_down` tensors captures nearly half of `all_linear`'s gain (`21.8%` vs. `47.0%` KLD at `30%` of the adapter size). On mixed-precision `Q4_K_M` and `Q2_K`, `hotspots_v_and_down` captures much less (`7.1%` and `13.1%`) **because `llama-quantize` already promotes `attn_v` and `ffn_down` to higher precision**, shifting residual error onto `ffn_gate`, `ffn_up`, and `attn_q/k`.

### 3.2 Live RTX 3070 Decode Speed Discovery: Kernel-Launch Bound, Not Rank Bound

A LoRA quality gain only matters if its live tokens/second trade-off makes sense. Benchmarking all `21` `(quant × target × rank)` configurations live on RTX 3070 inside a single consistent harness (`llama-completion --perf`, `pp512` & `tg128`, `3` reps, `std <= 0.61 tok/s`; for separate baseline context, `llama-bench` measured `FP16 = 120.03 tok/s`, `Q4_0 = 298.97 tok/s`, `Q3_K_S = 246.37 tok/s`, and `Q2_K = 302.50 tok/s`) uncovered a decisive systems property:

![Figure 3: Live RTX 3070 decode throughput vs. held-out KL-divergence Pareto frontier across Q4_0, Q3_K_S, and Q2_K — showing zero-tax down_l2_eq, and showing that stock llama.cpp --lora decode overhead is dominated by tensor count (kernel launches) rather than adapter rank (r=8 to r=32 adds only +0.5 to +1.8 percentage points of decode overhead).](/images/swiglu-gauge-symmetry-zero-byte-quantization-rescue/fig3_lora_speed_vs_ppl_pareto.png)

| Quant | Adapter Subset (`#T`) | Rank `r` | Adapter (`MiB`) | Live `tg128` (`tok/s`) | **`tg` Overhead** | Mean KLD (`Rec %`) |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| **`Q4_0`** | `base` / `down_l2_eq` (`0`) | `0` | `0.0` | **`292.6`** | **`0.0%`** | `0.0964 / 0.0849 (+12.0%)` |
| | `hotspots_v_and_down` (`56`) | `8 / 16 / 32` | `5.26 / 10.51 / 21.01` | `262.4 / 260.7 / 259.2` | `10.3% / 10.9% / 11.4%` | `0.0798 → 0.0754 (+21.8%)` |
| | `all_linear` (`196`) | `8 / 16 / 32` | `17.64 / 35.24 / 70.46` | `191.3 / 189.1 / 188.1` | `34.6% / 35.4% / 35.7%` | `0.0622 → 0.0511 (+47.0%)` |
| **`Q3_K_S`** | `base` / `down_l2_eq` (`0`) | `0` | `0.0` | **`241.5`** | **`0.0%`** | `0.3008 / 0.2757 (+8.3%)` |
| | `hotspots_v_and_down` (`56`) | `8 / 16 / 32` | `5.26 / 10.51 / 21.01` | `219.9 / 218.7 / 218.6` | `8.9% / 9.4% / 9.5%` | `0.2572 → 0.2403 (+20.1%)` |
| | **`all_linear` (`196`)** | **`8 / 16 / 32`** | `17.64 / 35.24 / 70.46` | **`195.5 / 192.2 / 191.4`** | **`19.1% / 20.4% / 20.7%`** | **`0.1780 → 0.1464 (+51.3%)`** |
| **`Q2_K`** | `base` / `down_l2_eq` (`0`) | `0` | `0.0` | **`296.9`** | **`0.0%`** | `0.9910 / 0.8956 (+9.6%)` |
| | `hotspots_v_and_down` (`56`) | `8 / 16 / 32` | `5.26 / 10.51 / 21.01` | `265.6 / 264.6 / 263.1` | `10.5% / 10.9% / 11.4%` | `0.8720 → 0.8610 (+13.1%)` |
| | **`all_linear` (`196`)** | **`8 / 16 / 32`** | `17.64 / 35.24 / 70.46` | **`209.9 / 205.8 / 204.6`** | **`29.3% / 30.7% / 31.1%`** | **`0.4262 → 0.3480 (+64.9%)`** |

**Practical engineering rule:** In stock `llama.cpp`, attaching a `--lora` adapter pays a fixed **per-tensor CUDA kernel-launch tax**, not a rank-proportional FLOP tax! Within `llama-completion --perf`, scaling rank **`4×` (`r = 8 -> 32`)** adds only **`+0.5` to `+1.8` percentage points** of decode overhead (`0.6%` to `2.6%` higher per-token latency: `209.9 -> 204.6 tok/s` on `Q2_K`, `-31.1%` vs. `296.9 tok/s` unrescued `Q2_K` — still comfortably faster than `llama-bench`'s `120.0 tok/s` FP16 throughput!) while capturing `+8` to `+11.5` extra percentage points of KLD recovery with `all_linear` (`+1` to `+6` with `hotspots_v_and_down`). So the decision tree is crisp:

- Want **zero latency tax and zero extra bytes**? Run `model-surgery rebalance-hf` before quantizing (`-8.3%` to `-12.0%` KLD for free).
- Already paying the `--lora` kernel-launch tax? Jump straight to **`r = 32`** instead of `r = 8` (and use `hotspots_v_and_down` only when targeting uniform `Q4_0` under strict latency budgets).

---

## 4. Beyond SwiGLU: Verified `model-surgery` v0.2.0 Toolkit Highlights

`rebalance-hf` and `rescue-gguf` ship inside `model-surgery` v0.2.0 (`9` unified CLI subcommands, `mypy --strict` zero errors, `ruff` clean, zero C++ extensions) alongside two other live-validated local-LLM primitives:

### 4.1 Hardware-Calibrated `pack-plan`: Running a 35B MoE Live at `44.2 tok/s` on 8 GiB VRAM

Validating our static GGUF VRAM/RAM tier planner against real `nvidia-smi` peak memory (`120 ms` polling, `ctx = 4096`) and stock `llama-bench` on an 8 GB RTX 3070 (`8,192 MiB` physical VRAM; `7.64 GiB` conservative planner budget leaving ~`369 MiB` headroom for CUDA context) caught five real `llama.cpp` runtime behaviors: untied `token_embd.weight` stays in `CPU_Mapped` RAM whenever `output.weight` exists (`796–1,031 MiB` freed on `Qwen3.5-9B`); unused `nextn` MTP draft layers (`blk.40`, `566 MiB`) are skipped at load time; hybrid Gated-DeltaNet SSM models allocate exact `RS` recurrent-state (`50.25–63.09 MiB`) and indexer KV (`20 MiB`) buffers; `per_layer_token_embd.weight` (`10.73 GiB` on `Qwen4-35B-A3B`) streams lazily from host RAM; and upstream `llama.cpp` (build `12977`) requires a single comma-separated `--override-tensor` flag rather than repeated `-ot` arguments.

Across all **9 non-OOM calibrated plans** (plus the `10/40` intentional OOM cliff probe below), **7/9** land within **`0.06%–0.66%`** of live `nvidia-smi` peak VRAM, while the remaining **2/9** (partial-GPU offload `-ngl 25/28` on `Qwen3.5-9B-Q8_0`) err conservatively high by `+3.00%` to `+3.35%` because partial CPU split shifts compute scratch off `CUDA0` (which is why `-ngl 28` still fits on the physical `8,192 MiB` card at `7,825 MiB = 7.642 GiB` even though the conservative planner predicted `7.871 GiB`, whereas `Qwen4-35B-A3B 10/40` hit a genuine CUDA OOM at `7,841 MiB = 7.657 GiB`):

![Figure 4: Hardware calibration of model-surgery pack-plan on an 8 GB RTX 3070 (7.64 GiB usable VRAM) — calibrated predictions land within 0.06%-0.66% of live nvidia-smi peak VRAM across 7/9 non-OOM production GGUFs, nail the exact 10/40 OOM cliff on Qwen4-35B-A3B, and run the 35B MoE live at 44.2 tok/s decode.](/images/swiglu-gauge-symmetry-zero-byte-quantization-rescue/fig4_pack_plan_vram_accuracy_and_3070_throughput.png)

| Production GGUF (`ctx = 4096`, 8 GiB RTX 3070) | Calibrated Pred | Measured `nvidia-smi` | Error | Live `llama-bench` Prefill / Decode |
| :--- | ---: | ---: | ---: | :--- |
| `Qwen3-4B-Instruct-2507-Q4_K_M` (`36/36` GPU) | `3.383 GiB` | `3.396 GiB` | `-0.38%` | `5,823.8 pp` / **`129.0 tok/s`** |
| `Qwen3.5-4B-Q6_K` (`32/32`, `24` SSM) | `4.166 GiB` | `4.151 GiB` | `+0.36%` | `4,937.6 pp` / **`95.9 tok/s`** |
| `Qwen3.5-4B-Q8_0` (`32/32`, `24` SSM) | `5.057 GiB` | `5.042 GiB` | `+0.30%` | `5,439.9 pp` / **`80.7 tok/s`** |
| **`Qwen3.5-9B-Q6_K` (`32/32` full GPU!)** | **`7.052 GiB`** | **`7.048 GiB`** | **`+0.06%`** (`4 MiB`) | `3,084.9 pp` / **`57.3 tok/s`** |
| `Qwen3.5-9B-Q8_0` (`-ngl 25`, partial GPU) | `7.215 GiB` | `6.981 GiB` | `+3.35%` | `1,673.3 pp` / `18.5 tok/s` |
| `Qwen3.5-9B-Q8_0` (`-ngl 28`, unlocked!) | `7.871 GiB` | `7.642 GiB` | `+3.00%` | `2,070.8 pp` (`+23.8%`) / **`24.6 tok/s` (`+33.0%`)** |
| `Qwen4-35B-A3B` (`UD-Q4_K_XL`, `0/40` hot) | `3.148 GiB` | `3.169 GiB` | `-0.66%` | `178.0 pp` / `40.2 tok/s` |
| `Qwen4-35B-A3B` (`UD-Q4_K_XL`, `5/40` hot) | `5.413 GiB` | `5.429 GiB` | `-0.29%` | `208.7 pp` / `42.6 tok/s` |
| **`Qwen4-35B-A3B` (`UD-Q4_K_XL`, `9/40` hot!)** | **`7.226 GiB`** | **`7.241 GiB`** | **`-0.21%`** | **`245.7 pp` (`+38.0%`) / `44.2 tok/s` (`+9.8%` vs `0/40`)** |
| `Qwen4-35B-A3B` (`UD-Q4_K_XL`, `10/40` hot) | `7.679 > 7.64 GiB` | `OOM @ 7.657 GiB` | **Exact cliff** | *Correctly predicted OOM* |

### 4.2 Zero-Byte MoE Router Recalibration Depth Scaling

In our first `upcycle-moe` baseline, upcycling dense SwiGLU layers of `Qwen2.5-1.5B-Instruct` with `3` rank-16 domain cartridges (`python`, `json_api`, `math_algo`) plus the frozen `prose` base achieved literal `0.00e+00` base parity, `0.0` Frobenius / SHA-256 base drift, and `94.5%` held-out 4-domain routing accuracy (with top-2 routing, overall BF16 PPL dropped by `-0.338`; the 95% CIs for `prose`, `json_api`, and `math_algo` stay below zero, while the `python` change, `-0.015 [-0.052, +0.021]`, is within noise). Tripling MoE depth from `4/28` (`14.3%`) to `12/28` layers (`42.9%`) after fixing a `3.8 GiB` `torch.cat` forward copy scaled **zero-byte quantized router recalibration** (`recalibrate-router`, `0` extra bytes, `100%` SHA-256 bit-exact non-router weights) smoothly:

- On `Q4_0`, held-out Judge KLD recovery jumped **`3.5×–4.8×`**: `+1.10%` (`-0.041` PPL) $\to$ **`+5.26%` (`-0.306` PPL**, `z = -10.12`) for `full`, and `+1.09%` (`-0.020` PPL) $\to$ **`+3.81%` (`-0.352` PPL**, `z = -13.08`) for `lora_folded`.
- On `W3A16`, held-out PPL recovery scaled **`4.9×–6.0×`**: `-0.082` $\to$ **`-0.492` PPL** (`6.0×`, `z = -10.32`) for `full`, and `-0.068` $\to$ **`-0.330` PPL** (`4.9×`, `z = -3.98`) for `lora_folded`.

---

## 5. Copy-Paste Workflow & Honest Scope Boundaries

Rebalancing a SwiGLU HuggingFace checkpoint before GGUF conversion — and optionally stacking a stock `llama.cpp --lora` rescue adapter — takes two commands in `model-surgery` v0.2.0. That toolkit is not public yet, so read these as a preview of its interface:

```bash
# 1. Zero-byte, data-free SwiGLU gauge rebalancing (streaming Safetensors, FP64 scales)
model-surgery rebalance-hf \
  --model /path/to/Qwen2.5-1.5B-Instruct \
  --out /path/to/Qwen2.5-1.5B-Instruct-rebalanced \
  --verify-invariance

# 2. Convert & quantize with stock llama.cpp, then optionally fit a drop-in --lora rescue adapter
model-surgery rescue-gguf \
  --base-hf /path/to/Qwen2.5-1.5B-Instruct \
  --quant-gguf qwen2.5-1.5b-l2eq-q2_k.gguf \
  --apply-down-l2-eq \
  --cal-file cal.txt --judge-file judge.txt \
  --out-lora qwen2.5-1.5b-l2eq-q2_k-rescue-r32.gguf \
  --rank 32 --targets all_linear
```

You can run the zero-byte step today. The same `down_l2_eq` transform is in our public [`weight-quant-audit`](https://github.com/thisis-Blake/weight-quant-audit) repository, where we tested it on `Qwen2.5-7B` and `Llama-3.1-8B`:

```bash
uv run python rebalance_swiglu_ab.py \
  --model-dir ./models/Qwen2.5-7B \
  --output-dir ./models/Qwen2.5-7B-down_l2_eq \
  --swiglu-mode down_l2_eq \
  --report-json ./qwen25_7b_down_l2_eq_report.json
```

### Honest Scope Boundaries (Where `down_l2_eq` Does *Not* Help)

Good tooling states its failure modes upfront:

1. **Non-SwiGLU architectures:** `rebalance-hf` specifically exploits SwiGLU's bilinear `(up_proj, down_proj)` pair; standard two-matrix GeLU MLPs (`Pythia` / GPT-NeoX) have no exact scaling gauge across the nonlinearity (`rebalance-hf` rejects them cleanly instead of approximating).
2. **Super-weight `Q4_K_M` edge cases:** As we documented in our earlier `Llama-3.1-8B` per-layer grafting audit, equalizing a layer hosting an extreme isolated super weight (like Llama `blk.1`) can slightly *hurt* higher-precision `Q4_K_M` (`+2.4%` to `+4.8%` KLD) unless that layer is skipped or promoted — whereas on aggressive `Q2_K`, `Q3_K_S`, and `Q4_0` the block-scale relief dominates cleanly.
3. **Ungrouped `W4A4_tok` activation collapse:** Weight-only gauge rebalancing cannot fix per-token 4-bit activation quantization when residual-stream activation outliers are left ungrouped (`+0.69%` null on already-collapsed `W4A4_tok`).
4. **Native-depth MoE validation:** Our `12/28`-layer (`42.9%`) zero-byte router recalibration check proves clean depth scaling on upcycled `Qwen2.5-1.5B`, while live GGUF router patching on full-depth natively pretrained MoEs (e.g. `OLMoE-1B-7B` or 30B+ MoEs) remains ongoing future work beyond v0.2.0.
5. **A few extra megabytes beat both tricks:** If you can afford a slightly larger file, take the next stock quant (Section 3.1) or promote the last layer's `ffn_down` to `Q6_K`. In our [earlier audit](/posts/routh-audit-gguf-quantization/) at `7–8B`, that single `+21.9–25.3 MiB` promotion beat full `down_l2_eq` in `8/8` `Q3_K_S` comparisons, and stacking `down_l2_eq` on top helped `0/8` times. We did not repeat that test on this `1.5B` model.
