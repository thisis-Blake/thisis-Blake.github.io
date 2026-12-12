---
title: "The Muon Quantization Flip: Why Outlier-Free Models Win in Datacenters — and Lose in llama.cpp"
subtitle: "Testing real 1.4B, 1-trillion-token Adam vs. Muon models in unmodified llama.cpp reveals a clean 180-degree split between local weight-only GGUFs and server activation quantization."
pubDate: 2026-12-12T08:00:00Z
category: "Quantization & Optimizers"
tags: ["Muon", "Quantization", "llama.cpp", "GGUF"]
heroImage: "/images/muon-quantization-flip/part_e_muon_quant_sign_flip.png"
heroAlt: "Diverging bar chart showing the 180-degree Adam vs. Muon quantization sign flip on real 1.4B models and why Muon blinds llama.cpp imatrix."
repoUrl: "https://github.com/thisis-Blake/muon-quantization-flip"
repoLabel: "thisis-Blake/muon-quantization-flip"
hardwareNote: "Evaluated on a single consumer RTX 4090 using unmodified llama.cpp (full-cuda-v1.1.1, 16,320 scored tokens/corpus, 10,000-resample paired bootstrap CIs) across all five public dmis-lab/OSP-1.4B checkpoints (100B & 1T tokens), backed up by controlled 45M dense and 185M MoE runs."
abstract: "A widespread assumption in open-weight LLM training is that eliminating activation spikes with Muon makes models universally easier to quantize. Auditing real public 1.4B models trained up to 1 trillion tokens (dmis-lab/OSP-1.4B) alongside controlled 45M dense and 185M MoE pairs reveals an exact 180-degree split. When you quantize both weights and live activations (datacenter W4A4 / W8A8), outlier-free Muon wins by a landslide — keeping 1T-token W4A4 coherent (PPL 74.6) while Adam collapses into gibberish (PPL 90,647). When you quantize only the weights in llama.cpp GGUFs with --imatrix (what home GPU users actually run), the winner reverses completely: Adam beats 1T outlier-free Muon by 2.7x-6.9x across Q4_K_M, IQ3_S, Q3_K_S, and Q2_K — and even beats strictly isolated 100B Muon once --imatrix is enabled — because smooth Muon activations erase the spiky channel signal that --imatrix relies on."
tldr:
  - "Datacenter quantization (W4A4 / W8A8) loves outlier-free Muon: on 1T-token 1.4B models at W4A4, Adam explodes to perplexity 90,647 (gibberish) while Muon holds together at 74.6 (4.6x lower error, 1,214x better perplexity)."
  - "Local llama.cpp GGUFs (+imatrix) flip 180 degrees: across Q4_K_M, IQ3_S, Q3_K_S, and Q2_K, 1T-Adam beats 1T-Muon by 2.7x-6.9x (Q2_K perplexity 13.3 vs. 32.7)."
  - "Why it happens: Muon makes weight matrices flatter (harder to round) AND flattens activation channels 107x-763x, blinding llama.cpp's --imatrix (cutting its Q4_K_M benefit from -60% on Adam down to -9% on 1T Muon, and from -43% to -10% on strictly isolated 100B Q2_K)."
  - "Not a fluke: the exact same flip reproduces across 30x model scale — 45M dense (matched loss), 185M MoE, isolated 100B 1.4B, and 1T 1.4B."
  - "Practical takeaway: standard hybrid Muon (Muon inside, Adam on embeddings/head) looks like the sweet spot; going all-in on outlier-free Muon + norm/embedding folding is great for server FP8/FP4, but actively hurts local GGUFs."
---

## 1. The Assumption Everyone Makes — and Why It's Only Half True

Right now, a lot of model builders are switching from AdamW to **Muon** (and "outlier-free" training recipes) with a clean pitch: *kill those giant activation spikes, and the model will quantize cleanly.*

That pitch turns out to be **only half true** — because there are two completely different ways people quantize LLMs:

1. **Datacenter / server serving (`W8A8`, `W4A4`, FP8, NVFP4):** You shrink *both* the saved weights and the live numbers flowing through the network ("activations") on every token. Here, huge activation spikes wreck low-bit math.
2. **Home GPUs (`llama.cpp` GGUF + `--imatrix`):** You shrink *only the saved weights* down to 2–4 bits to fit in VRAM, while keeping live activations in full 16-bit precision.

We tested real public **1.4-billion-parameter models trained up to 1 trillion tokens** from Park et al. (`dmis-lab/OSP-1.4B-*`) in unmodified `llama.cpp` — alongside controlled **45M dense** and **185M MoE** runs from our [Routh-Audit](/posts/routh-audit-gguf-quantization/) and [MoE × Quantization Bridge](/posts/zero-byte-moe-router-recalibration-and-muon-quant/) work — and watched the winner **flip 180 degrees** the instant you cross from one world to the other.

![Figure 1: The 180-degree quantization sign flip on real 1.4B models (left) and how Muon blinds llama.cpp --imatrix (right).](/images/muon-quantization-flip/part_e_muon_quant_sign_flip.png)

---

## 2. Real 1-Trillion-Token Models in Unmodified `llama.cpp`

Both 1T models (`1T-Adam` and `1T-Muon-SSNorm-EmbProj`) share the exact same 24-layer Llama architecture (`219` tensors, identical tokenizer) and nearly identical full-precision quality (`BF16` WikiText-2 perplexity `10.13` vs. `10.45`). And the outlier-free recipe genuinely worked: activation spikes dropped from `1,745` down to `0.01` — practically a textbook bell curve.

Then we quantized both models in unmodified `llama.cpp` (`v1.1.1`) and measured quantization error (`Mean KLD` against each model's own lossless `BF16` logits, `16,320` scored tokens each on WikiText-2 and Python Code):

| Quantization Setting (WikiText-2) | `1T-Adam` Error (`PPL`) | `1T-Muon` Error (`PPL`) | Winner |
| :--- | :---: | :---: | :--- |
| Full Precision (`BF16`) | `0.000` (`10.13`) | `0.000` (`10.45`) | Roughly tied |
| **`llama.cpp` `Q4_K_M` + imatrix** | **`0.0132`** (`10.27`) | `0.0903` (`11.46`) | **Adam wins `6.9×`** |
| **`llama.cpp` `IQ3_S` + imatrix** | **`0.0660`** (`10.88`) | `0.2672` (`13.43`) | **Adam wins `4.0×`** |
| **`llama.cpp` `Q3_K_S` + imatrix** | **`0.1286`** (`11.46`) | `0.3497` (`15.01`) | **Adam wins `2.7×`** |
| **`llama.cpp` `Q2_K` + imatrix** | **`0.2548`** (`13.25`) | `1.1292` (`32.68`) | **Adam wins `4.4×`** |
| **8-bit Weights + 8-bit Activations (`W8A8`)** | `0.0245` (`10.37`) | **`0.0166`** (`10.59`) | **Muon wins `1.5×`** |
| **4-bit Weights + 4-bit Activations (`W4A4`)** | `9.067` (`90,647` — dead) | **`1.975`** (`74.64`) | **Muon wins `4.6×` (`1,214×` PPL)** |
| **16-bit Weights + 4-bit Activations (`W16A4`)** | `8.585` (`56,795` — dead) | **`1.627`** (`52.80`) | **Muon wins `5.3×` (`1,076×` PPL)** |

Python Code showed the exact same 180° reversal: **Adam won `2.2×–5.9×`** across all four `llama.cpp` `+imatrix` quants, while **Muon won `5.7×`** on `W4A4` (`PPL 32.1` vs. `212,841`) and **`1.5×`** on `W8A8`.

---

## 3. Why Does This Happen? (Three Simple Mechanisms)

1. **Muon spreads information thinner across weights.** Adam naturally packs important features into a smaller set of strong weight directions. Muon's orthogonalized updates spread information evenly across many more directions (pushing weight effective rank up `+12–13%` at 100B and up to `+55%` on our 45M control). When every weight carries a small slice of the signal, rounding weights to 2–4 bits creates noise everywhere at once.
2. **Muon blinds `llama.cpp`'s `--imatrix`.** Importance-matrix (`--imatrix`) quantization works by watching which activation channels fire hardest and spending extra rounding precision on those specific weights. On `1T-Adam`, activations are spiky, so `--imatrix` cuts `Q4_K_M` error by **`-60%`** and rescues `IQ3_S` by **`-97%`**. On outlier-free `1T-Muon`, every channel looks equally flat (`107×–763×` flatter input channel variance in actual `.imatrix.gguf` files!), so `--imatrix` has almost nothing to lock onto — dropping to **`-9%`** on `Q4_K_M` Wiki and **`+3%` (zero help)** on `Q2_K` Code.
3. **Norm/embedding folding compounds it at 1T.** To keep activations smooth end-to-end, `1T-Muon-SSNorm-EmbProj` folds tiny norm scales into the output and embedding tables (`lm_head` max value jumps to `93.5` vs. Adam's `3.22`). That makes `llama.cpp`'s block quantizers struggle even harder on those tables unless you keep `token_embd` and `output` in `Q8_0` or `BF16`.

---

## 4. Checking the Controls: Not Just a `1T` Quirk, and Not a Toy-Model Fluke

To prove this wasn't just caused by `SSNorm`/`EmbProj` norm-folding at `1T`, we audited the strictly **isolated `100B`-token trio** (`100B-Adam`, `100B-Muon`, and `100B-Muon-Only`) — identical architecture, standard RMSNorm, identical weight scale (`0.35`):

| Setting (WikiText-2, `100B` Isolated Trio) | `100B-Adam` | `100B-Muon` (std) | `100B-Muon-Only` | What Changed? |
| :--- | :---: | :---: | :---: | :--- |
| Full Precision (`BF16` PPL) | `11.89` | `11.93` | `12.26` | Matched baseline |
| `llama.cpp` `Q2_K` **(no imatrix)** | `0.3536` | **`0.2689`** | `0.4641` | Without imatrix, std Muon starts ahead |
| `llama.cpp` `Q2_K` **`+ imatrix`** | **`0.2008`** (`-43%`) | `0.2426` (`-10%`) | `0.3630` (`-22%`) | **Turning on imatrix flips the winner to Adam** |
| `llama.cpp` `IQ3_S` **`+ imatrix`** | **`0.0422`** (`-99%`) | `0.0520` (`-46%`) | `0.1076` (`-53%`) | Adam beats std Muon `1.2×` & Muon-Only **`2.5×`** |
| `llama.cpp` `Q4_K_M` **`+ imatrix`** | **`0.0093`** (`-44%`) | `0.0138` (`-23%`) | `0.0222` (`-35%`) | Adam beats std Muon `1.5×` & Muon-Only **`2.4×`** |
| **`W8A8`** (8-bit W + 8-bit A) | `0.0174` | **`0.0049`** | `0.0177` | **Std Muon crushes Adam `3.5×`!** |

Look at that crisp **sweet spot** hiding inside the `100B` table: **standard hybrid `100B-Muon`** (Muon on hidden layers, Adam on embeddings and output head) got **`3.5×` better `W8A8`** than Adam, avoided Adam's raw uncalibrated `IQ3_S` crash, *beat* Adam on `Q3_K_S`, and only gave up `21%–49%` on `+imatrix` `Q2_K`/`Q4_K_M`. It is pushing all the way to **`Muon-Only`** or full **`1T-Muon-SSNorm-EmbProj`** that wrecks local GGUFs.

And when you stack all four model scales side by side — our **45M dense** matched-loss control, our **185M MoE** control, the **100B isolated 1.4B** pair, and the **1T outlier-free 1.4B** pair — the exact same flip appears at every single scale:

![Figure 2: The same sign flip holds across 30x model scale (left), alongside concrete WikiText-2 perplexity for the 1T-token GGUFs (right).](/images/muon-quantization-flip/part_e_muon_quant_scales_and_ppl.png)

---

## 5. Practical Rule of Thumb

There is no single "best optimizer for quantization" — match the training recipe to the target hardware:

- **Building models for local / consumer GPUs (`llama.cpp` GGUF + `--imatrix`):** AdamW — or standard hybrid Muon keeping Adam on embeddings and the output head — quantizes much cleaner than full outlier-free `Muon + SSNorm + EmbProj`. If you do quantize an `SSNorm`/`EmbProj` checkpoint to GGUF, explicitly pin `token_embd` and `output` to `Q8_0` or `BF16`.
- **Building models for datacenter `FP8` / `INT8` / `NVFP4` (`W8A8` / `W4A4`):** Outlier-free Muon is a massive architectural win, preventing catastrophic activation collapse without needing runtime Hadamard rotations or SmoothQuant.

---

## Code & Raw Data

- **Standalone repo (charts, self-contained audit script, all raw JSONs & full statistical tables):** [thisis-Blake/muon-quantization-flip](https://github.com/thisis-Blake/muon-quantization-flip)
- **Full 5-part research compilation (including the `48/48` Hadamard `R1` failure and `IQ3_S` Pareto findings):** [thisis-Blake/weight-quant-audit](https://github.com/thisis-Blake/weight-quant-audit)
- **Evaluated public checkpoints:** Park et al. (2025), *Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models* (`dmis-lab/OSP-1.4B-*`).
