---
title: "The Muon Quantization Flip: Why Outlier-Free Models Win in Datacenters — and Lose in llama.cpp"
subtitle: "Auditing real 1.4B (1T-token) and 16B (5.7T-token) Adam vs. Muon models in unmodified llama.cpp reveals a clean 180-degree split between local weight-only GGUFs and server activation quantization."
pubDate: 2026-12-12T08:00:00Z
category: "Quantization & Optimizers"
tags: ["Muon", "Quantization", "llama.cpp", "GGUF"]
heroImage: "/images/muon-quantization-flip/part_e_muon_quant_sign_flip.png"
heroAlt: "Diverging bar chart showing the 180-degree Adam vs. Muon quantization sign flip on real 1.4B models and why Muon blinds llama.cpp imatrix."
repoUrl: "https://github.com/thisis-Blake/muon-quantization-flip"
repoLabel: "thisis-Blake/muon-quantization-flip"
featured: true
featuredOrder: 1
draft: false
verdict: "Muon crushes Adam on datacenter W4A4 (PPL 14.1 vs. 2,531 at 16B; 74.6 vs. 90,647 at 1.4B) yet flips 180° in llama.cpp +imatrix GGUFs (1.7x–4.6x worse) because smooth activations blind --imatrix up to 14x."
hardwareNote: "Evaluated on a single consumer RTX 4090 using unmodified llama.cpp (full-cuda-v1.1.1, 16,320 scored tokens/corpus, 10,000-resample paired bootstrap CIs) across all five public dmis-lab/OSP-1.4B checkpoints (100B & 1T tokens + table/unfolding controls) and real 5.7T-token 16B production MoEs (Moonlight-16B-A3B vs. DeepSeek-V2-Lite), backed by controlled 45M dense and 185M MoE runs."
abstract: "A widespread assumption in open-weight LLM training is that eliminating activation spikes with Muon makes models universally easier to quantize. Auditing real public models across 350x scale — 45M dense, 185M MoE, all five dmis-lab/OSP-1.4B checkpoints (100B & 1T tokens plus head/embedding table and output_norm unfolding controls), and a real 16B / 5.7T-token production MoE pair (Moonlight-16B-A3B vs. DeepSeek-V2-Lite) — reveals an exact 180-degree split. When you quantize both weights and live activations (datacenter W4A4 / W8A8), Muon wins by a landslide: keeping 1T 1.4B W4A4 coherent (PPL 74.6 vs. Adam's dead 90,647) and 5.7T 16B Moonlight W4A4 crisp (PPL 14.1 vs. DeepSeek-V2-Lite's dead 2,531). When you quantize only the weights in llama.cpp GGUFs with --imatrix (what home GPU users actually run), the winner flips completely: Adam beats 1T Muon by 3.4x-4.6x even with lossless BF16 head/embeddings (2.7x-6.9x default), and 5.7T AdamW DeepSeek-V2-Lite beats standard hybrid-Muon Moonlight-16B-A3B by 1.7x-3.7x across every +imatrix quant — because smooth Muon activations flatten channel variance 107x-808x and blind --imatrix up to 14x."
tldr:
  - "Datacenter quantization (W4A4 / W8A8) loves Muon: on 1T 1.4B W4A4, Adam explodes to PPL 90,647 while Muon holds at 74.6 (1,214x better PPL); on 5.7T 16B production MoEs, DeepSeek-V2-Lite collapses to PPL 2,531 (Wiki) / 11,555 (Code) while Moonlight-16B-A3B stays coherent at 14.1 / 6.0 (179x-1,926x better PPL) and wins W8A8 by 2.0x-3.6x."
  - "Local llama.cpp GGUFs (+imatrix) flip 180 degrees: 1T-Adam beats 1T-Muon by 3.4x-4.6x even with lossless BF16 head/embeddings (2.7x-6.9x default), and 5.7T AdamW DeepSeek-V2-Lite beats standard hybrid-Muon Moonlight-16B-A3B by 1.7x-3.7x across Q4_K_M, IQ3_S, Q3_K_S, and Q2_K."
  - "Head/embedding & unfolding controls (1T-OSP): unfolding output_norm 16x changes KLD by literal 0.000% (q6_K is scale-invariant), while pinning output.weight to q8_0/bf16 cuts 1T-Muon Q4_K_M KLD in half — proving ~half of default +586% is lm_head q6_K and the remaining 3.4x-4.6x is pure transformer body."
  - "Why even standard hybrid Muon loses in llama.cpp: Moonlight-16B-A3B (no SSNorm, no EmbProj) flattens actual .imatrix.gguf attn_q channel anisotropy 808x (5,623 -> 7.0) and routed_gate/up 24.5x, blinding Q4_K_M --imatrix 11x-14x (-51.5%/-54.2% on DeepSeek vs. -3.7%/-5.0% on Moonlight) and flipping Q2_K & IQ3_S from Moonlight (plain) to DeepSeek (+imatrix)."
  - "Practical takeaway: match the training recipe to deployment hardware — AdamW quantizes dramatically cleaner in llama.cpp +imatrix GGUFs, while production hybrid Muon (like Moonlight) is a massive architectural win for datacenter W8A8/W4A4."
---

## 1. The Assumption Everyone Makes — and Why It's Only Half True

Right now, a lot of model builders are switching from AdamW to **Muon** (and "outlier-free" training recipes) with a clean pitch: *kill those giant activation spikes, and the model will quantize cleanly.*

That pitch turns out to be **only half true** — because there are two completely different ways people quantize LLMs:

1. **Datacenter / server serving (`W8A8`, `W4A4`, FP8, NVFP4):** You shrink *both* the saved weights and the live numbers flowing through the network ("activations") on every token. Here, huge activation spikes wreck low-bit math.
2. **Home GPUs (`llama.cpp` GGUF + `--imatrix`):** You shrink *only the saved weights* down to 2–4 bits to fit in VRAM, while keeping live activations in full 16-bit precision.

We tested that assumption across **350× model scale** — controlled **45M dense** and **185M MoE** runs from our [Routh-Audit](/posts/routh-audit-gguf-quantization/) and [MoE × Quantization Bridge](/posts/zero-byte-moe-router-recalibration-and-muon-quant/) work, all five public **1.4B `dmis-lab/OSP-1.4B-*`** checkpoints (`100B` and `1T` tokens, plus explicit head/embedding table & `output_norm` unfolding controls), and a real **16B / 5.7T-token production MoE pair** (`moonshotai/Moonlight-16B-A3B` vs. `deepseek-ai/DeepSeek-V2-Lite`) — and watched the winner **flip 180 degrees** every single time you cross from one world to the other.

![Figure 1: The 180-degree quantization sign flip on real 1.4B models (left) and how Muon blinds llama.cpp --imatrix (right).](/images/muon-quantization-flip/part_e_muon_quant_sign_flip.png)

---

## 2. Real 1-Trillion-Token Models (`OSP-1.4B`) in Unmodified `llama.cpp`

Both 1T models (`1T-Adam` and `1T-Muon-SSNorm-EmbProj`) share the exact same 24-layer Llama architecture (`219` tensors, identical tokenizer) and nearly identical full-precision quality (`BF16` WikiText-2 perplexity `10.13` vs. `10.45`). And the outlier-free recipe genuinely worked: activation kurtosis dropped from `1,745` down to `0.01` — practically a textbook bell curve.

Then we quantized both models in unmodified `llama.cpp` (`v1.1.1`) and measured quantization error (`Mean KLD` against each model's own lossless `BF16` logits, `16,320` scored tokens each on WikiText-2 and Python Code):

| Quantization Setting (WikiText-2) | `1T-Adam` Error (`PPL`) | `1T-Muon` Error (`PPL`) | Winner |
| :--- | :---: | :---: | :--- |
| Full Precision (`BF16`) | `0.000` (`10.13`) | `0.000` (`10.45`) | Roughly tied |
| **`llama.cpp` `Q4_K_M` + imatrix** *(default tables)* | **`0.0132`** (`10.27`) | `0.0903` (`11.46`) | **Adam wins `6.9×`** |
| **`llama.cpp` `Q4_K_M` + imatrix** *(lossless `BF16` head/embd)* | **`0.0118`** (`10.26`) | `0.0439` (`10.94`) | **Adam wins `3.7×`** *(pure body!)* |
| **`llama.cpp` `IQ3_S` + imatrix** *(lossless `BF16` head/embd)* | **`0.0623`** (`10.84`) | `0.2148` (`12.72`) | **Adam wins `3.4×`** *(4.0× default)* |
| **`llama.cpp` `Q2_K` + imatrix** *(lossless `BF16` head/embd)* | **`0.2290`** (`12.92`) | `0.9091` (`26.10`) | **Adam wins `4.0×`** *(4.4× default)* |
| **8-bit Weights + 8-bit Activations (`W8A8_tok`)** | `0.0245` (`10.37`) | **`0.0166`** (`10.59`) | **Muon wins `1.5×`** |
| **4-bit Weights + 4-bit Activations (`W4A4_tok`)** | `9.067` (`90,647` — dead) | **`1.975`** (`74.64`) | **Muon wins `4.6×` (`1,214×` PPL)** |
| **16-bit Weights + 4-bit Activations (`W16A4_tok`)** | `8.585` (`56,795` — dead) | **`1.627`** (`52.80`) | **Muon wins `5.3×` (`1,076×` PPL)** |

Python Code showed the exact same 180° reversal: **Adam won `3.4×–4.6×`** even with lossless `BF16` head/embeddings (`2.2×–5.9×` default), while **Muon won `5.7×`** on `W4A4_tok` (`PPL 32.1` vs. `212,841`) and **`1.5×`** on `W8A8_tok`.

---

## 3. Closing the Sharpest Critique: `1T` Head/Embedding Isolation & `output_norm` Unfolding

A sharp skeptic should immediately ask: *on `1T-Muon-SSNorm-EmbProj`, pre-folded `SSNorm` (`output_norm = 0.05`) pushed huge scale onto `lm_head` (`max = 93.5` vs. Adam's `3.22`) and `embed_tokens` (`rms = 3.29`), while PyTorch `W4A16` kept head/embeds in BF16 and only showed `+12%`. Was the `+586%` `llama.cpp` `Q4_K_M` blowup just a norm-folding artifact?*

We tested that directly with three controlled ablations plus single-table splits:
- **Control A (`q8_0` tables):** `--output-tensor-type q8_0 --token-embedding-type q8_0` on both `1T` models.
- **Control B (`bf16` tables):** `--output-tensor-type bf16 --token-embedding-type bf16` (exact lossless match to PyTorch `W4A16`).
- **Control C (Unfolded `output_norm` on `1T-Muon`):** Multiply `output_norm.weight *= 16.0` (`0.050 → 0.801`) and divide `output.weight /= 16.0` (`rms 4.90 → 0.306`, matching `1T-Adam`'s `0.308`, exact power-of-two IEEE exponent shift with **`0.000000` BF16 KLD** and `1e-7` relative PPL equivalence!), compute a fresh `.imatrix.gguf`, and quantize with default tables.

![Figure 2: Disentangling the 1T-Muon-OSP Q4_K_M gap via output_norm unfolding and table-precision controls (left) and pure-body BF16-table blinding across Q2_K, IQ3_S, and Q4_K_M (right).](/images/muon-quantization-flip/part_e_1t_head_unfold_controls.png)

| `1T` `Q4_K_M + imatrix` Arm (Wiki / Code) | `1T-Adam` KLD | `1T-Muon` KLD | `Muon` vs. `Adam` (`z`) | `--imatrix` Cut (`Adam` vs. `Muon`) |
| :--- | :---: | :---: | :---: | :---: |
| **Default tables** (`output=q6_K`, `embd=q4_K`) | `0.0132` / `0.0118` | `0.0903` / `0.0694` | `+586%` / `+491%` (`z=+22/+17`) | `-60%` vs. `-9%` / `-2%` (`7×–38×`↓) |
| **Control C: Unfold `output_norm` `16×`** | `0.0132` / `0.0118` | **`0.0903` / `0.0694`** | **`0.000%` change!** | Identical |
| Diag: `token_embd=bf16` alone | — | `0.0896` / `0.0688` | `-0.8%` vs. default *(negligible)* | `-8.4%` / `-0.9%` |
| Diag: `output=bf16` alone | — | **`0.0446` / `0.0411`** | **`-50.7%` / `-40.8%` vs. default** | `-20.3%` / `-8.3%` |
| **Control A: `q8_0` tables** | `0.0120` / `0.0106` | `0.0458` / `0.0420` | **`+282%` / `+296%`** (`z=+43/+26`) | `-62%` vs. `-20%` / `-9%` (`3.1×–6.7×`↓) |
| **Control B: `bf16` tables** *(pure body)* | `0.0118` / `0.0106` | **`0.0439` / `0.0404`** | **`+271%` / `+283%`** (`z=+41/+25`) | `-62%` vs. `-20%` / `-8%` (`3.1×–7.7×`↓) |

That split is crystal clear:
1. **Unfolding `output_norm` does literally nothing (`0.000%` change):** because `q6_K` is scale-invariant under global power-of-two rescaling, the raw `93.5` max magnitude was *not* the culprit. Rather, `1T-Muon`'s `output.weight` has nearly `2×` heavier within-row peak-to-RMS ratio (`19.1×` vs. Adam's `10.4×`), hurting `q6_K`'s 256-element super-blocks (`output=bf16` alone accounts for `98.5%` of the table gap; `q8_0`'s 32-element blocks fix it cleanly).
2. **Half was `lm_head q6_K`, and half (`3.4×–4.6×`) is 100% pure transformer body:** even with lossless `BF16` tables (`Control B`), `1T-Muon` loses to `1T-Adam` by **`+271%` (`Q4_K_M`), `+245%` (`IQ3_S`), and `+297%` (`Q2_K`)** on Wiki (`z = +34..+59`) and **`+236%..+363%`** on Code, with `--imatrix` remaining **`2.0×–11.6×` blinder** inside the transformer blocks!

---

## 4. Real-World `5.7T`-Token Production Confirmation: `Moonlight-16B-A3B` vs. `DeepSeek-V2-Lite`

Even better than `1T-OSP` controls: what happens on **real frontier-style `16B` production MoEs trained for `5.7 trillion` tokens** with Kimi's standard **hybrid Muon** recipe (Muon on hidden 2D matrices, standard AdamW on embeddings & `lm_head`, standard learnable RMSNorm — **zero `SSNorm`, zero `EmbProj`**)?

We audited **`moonshotai/Moonlight-16B-A3B`** (`5.7T` Hybrid Muon) alongside its exact architectural twin **`deepseek-ai/DeepSeek-V2-Lite`** (`5.7T` AdamW) — identical 27-layer `16B-A3B` MLA-MoE architecture (`d_model=2048`, `kv_lora_rank=512`, 1 dense + 26 MoE layers, 64 routed top-6 + 2 shared experts, `d_moe=1408`, untied head, normal `lm_head rms = 0.032`). *(Framing hygiene: both models share architecture and 5.7T token budget, but differ in pretraining corpora, tokenizer vocab, and router nonlinearity — so this is a real-world production confirmation complementing our strictly controlled `OSP-1.4B-100B` ablation.)*

![Figure 3: Production 5.7T-token confirmation on Moonlight-16B-A3B (Muon) vs. DeepSeek-V2-Lite (AdamW) showing the 180-degree quantization flip (left) and up to 14x llama.cpp imatrix blinding (right).](/images/muon-quantization-flip/part_f_moonlight_vs_deepseek_v2_lite.png)

| Quantization Setting (WikiText-2 / Python Code) | `DeepSeek-V2-Lite` (`5.7T` AdamW) | `Moonlight-16B-A3B` (`5.7T` Hybrid Muon) | Winner (`Moonlight` vs. `DeepSeek`) |
| :--- | :---: | :---: | :--- |
| Actual `.imatrix.gguf` `attn_q` `E[x²]` `max/med` | `5,623.0` (`CV=22.7`) | **`6.96`** (`CV=0.40`) | **Muon `808×` flatter** (`post_ln2` kurt `22.9 → 0.02`) |
| `llama.cpp` `Q2_K` *(plain → `+imatrix`, Wiki)* | `1.428 →` **`0.1989`** (`-86%`, `PPL 8.01`) | **`0.991`** `→ 0.7299` (`-26%`, `PPL 15.22`) | **Plain: Moonlight → `+imat`: FLIP to DeepSeek `3.7×`!** |
| `llama.cpp` `IQ3_S` *(plain → `+imatrix`, Wiki)* | `0.422 →` **`0.0644`** (`-85%`, `PPL 6.98`) | **`0.261`** `→ 0.1608` (`-38%`, `PPL 8.62`) | **Plain: Moonlight → `+imat`: FLIP to DeepSeek `2.5×`!** |
| `llama.cpp` `Q3_K_S` **`+ imatrix`** (Wiki / Code) | **`0.0844`** / **`0.0752`** (`-29%/-24%`) | `0.2019` / `0.1279` (`-15%/-11%`) | **DeepSeek wins `2.4×` Wiki / `1.7×` Code** |
| `llama.cpp` `Q4_K_M` **`+ imatrix`** (Wiki / Code) | **`0.0167`** / **`0.0122`** (`-51%/-54%`) | `0.0479` / `0.0262` (**`-3.7%/-5.0%`**) | **DeepSeek wins `2.9×` / `2.2×` (`11×–14×` blinder!)** |
| PyTorch **`W4A16_g32`** (Wiki / Code, 8,160 tok) | **`0.0401`** / **`0.0270`** | `0.0770` / `0.0306` | **DeepSeek wins `1.9×` Wiki / `1.1×` Code** |
| PyTorch **`W8A8_tok`** (Wiki / Code) | `0.0136` / `0.0106` | **`0.0068`** / **`0.0029`** | **180° FLIP → Moonlight wins `2.0×` / `3.6×`!** |
| PyTorch **`W16A4_tok`** (Wiki / Code) | `5.360` (`PPL 1,287`) / `7.701` (`6,260`) | **`0.669`** (**`12.7`**) / **`0.444`** (**`5.35`**) | **180° FLIP → Moonlight wins `8.0×` / `17.3×`!** |
| PyTorch **`W4A4_tok`** (Wiki / Code) | `6.029` (`PPL 2,531`) / `8.339` (`11,555`) | **`0.768`** (**`14.1`**) / **`0.547`** (**`6.00`**) | **180° FLIP → Moonlight wins `7.9×` / `15.3×`!** |
| PyTorch `W4A4_g32` *(group-32 activation control)* | **`0.1154`** (`PPL 6.45`) / `0.0805` | `0.1726` (`8.07`) / `0.0787` | **Control flips Wiki right back to DeepSeek (`1.5×`)** |

**Even standard production hybrid Muon — with zero `SSNorm` and zero `EmbProj` — exhibits the entire phenomenon at `16B / 5.7T` scale:**
- Inside `Moonlight-16B-A3B`'s `.imatrix.gguf` file, `attn_q` / `attn_kv_a` input-channel `E[x²]` `max/med` drops **`808×`** (`5,623 → 7.0`), `routed_gate`/`routed_up` across all `1,664` experts drops **`24.5×`** (`182 → 7.4`), and `post_ln2` kurtosis drops **`1,146×`** (`22.9 → 0.024`). *(Bonus echo of our [Two-Key Outlier Law](/posts/gauge-symmetry-two-key-outlier-law/): right before Moonlight's AdamW `lm_head`, `final_norm` kurtosis still jumps from `0.024` inside to `43.2`!)*
- That flatness **blinds `llama.cpp` `Q4_K_M` `--imatrix` by `11×–14×`** (`-51.5%/-54.2%` on DeepSeek down to `-3.7%/-5.0%` on Moonlight) and triggers the exact **`plain → +imatrix` sign reversal** on both `Q2_K` and `IQ3_S`!
- Meanwhile, on datacenter per-token activation quantization, **Moonlight crushes DeepSeek-V2-Lite** by `2.0×–3.6×` on `W8A8_tok` and keeps `W4A4_tok` cleanly usable (`PPL 14.1` Wiki / `6.0` Code) while AdamW `DeepSeek-V2-Lite` implodes (`PPL 2,531` / `11,555`).

---

## 5. Strictly Controlled `100B` Trio & Universality Across `350×` Model Scale

Rounding out the evidence ladder, the strictly **isolated `100B`-token trio** (`100B-Adam`, `100B-Muon`, `100B-Muon-Only` — identical data, identical tokenizer, standard RMSNorm, identical `0.35` weight scale) reproduces the exact same `--imatrix` reversal and `W8A8` flip:

| Setting (WikiText-2, `100B` Isolated Trio) | `100B-Adam` | `100B-Muon` (std) | `100B-Muon-Only` | What Changed? |
| :--- | :---: | :---: | :---: | :--- |
| Full Precision (`BF16` PPL) | `11.89` | `11.93` | `12.26` | Matched baseline |
| `llama.cpp` `Q2_K` **(no imatrix)** | `0.3536` | **`0.2689`** | `0.4641` | Without imatrix, std Muon starts ahead |
| `llama.cpp` `Q2_K` **`+ imatrix`** | **`0.2008`** (`-43%`) | `0.2426` (`-10%`) | `0.3630` (`-22%`) | **Turning on imatrix flips the winner to Adam** |
| `llama.cpp` `IQ3_S` **`+ imatrix`** | **`0.0422`** (`-99%`) | `0.0520` (`-46%`) | `0.1076` (`-53%`) | Adam beats std Muon `1.2×` & Muon-Only **`2.5×`** |
| `llama.cpp` `Q4_K_M` **`+ imatrix`** | **`0.0093`** (`-44%`) | `0.0138` (`-23%`) | `0.0222` (`-35%`) | Adam beats std Muon `1.5×` & Muon-Only **`2.4×`** |
| **`W8A8_tok`** (8-bit W + 8-bit A) | `0.0174` | **`0.0049`** | `0.0177` | **Std Muon crushes Adam `3.5×`!** |

![Figure 4: The same sign flip holds across 45M dense, 185M MoE, and 1.4B models (left), alongside concrete WikiText-2 perplexity for the 1T-token GGUFs (right).](/images/muon-quantization-flip/part_e_muon_quant_scales_and_ppl.png)

---

## 6. Practical Rule of Thumb

There is no single "best optimizer for quantization" — match the training and quantization recipe to the target hardware:

- **Targeting local / consumer GPUs (`llama.cpp` GGUF + `--imatrix`):** AdamW quantizes dramatically cleaner than both outlier-free `SSNorm` Muon (`3.4×–6.9×`) and production hybrid Muon (`1.7×–3.7×` on `Moonlight-16B-A3B`) because `--imatrix` relies on spiky activation channels (`2×–14×` blinder on Muon). If you do quantize an `SSNorm` Muon checkpoint to GGUF, explicitly pin `--output-tensor-type q8_0` or `bf16` — it cuts `Q4_K_M` KLD in half, whereas unfolding `output_norm` has zero effect.
- **Targeting datacenter `FP8` / `INT8` / `NVFP4` (`W8A8_tok` / `W4A4_tok`):** Production hybrid Muon (like `Moonlight-16B-A3B`) and outlier-free Muon are massive architectural wins, preventing catastrophic `W4A4` activation collapse (`PPL 14.1` vs. `2,531` at `16B`; `74.6` vs. `90,647` at `1.4B`) and cutting `W8A8` error `2.0×–3.6×` without needing runtime Hadamard rotations or SmoothQuant.

---

## Code & Raw Data

- **Standalone repo (charts, audit scripts, all raw JSONs & full statistical tables):** [thisis-Blake/muon-quantization-flip](https://github.com/thisis-Blake/muon-quantization-flip)
- **Full 6-part research compilation (Parts A–F, including `48/48` Hadamard `R1` failure, `IQ3_S` Pareto findings, and Part D's Two-Key $O(d)$ outlier law):** [thisis-Blake/weight-quant-audit](https://github.com/thisis-Blake/weight-quant-audit)
- **Evaluated public checkpoints:** Park et al. (2025, `dmis-lab/OSP-1.4B-*`), Liu et al. (2025, `moonshotai/Moonlight-16B-A3B`), DeepSeek-AI (2024, `deepseek-ai/DeepSeek-V2-Lite`).
