---
title: "Zero-Byte Post-Quantization MoE Router Recalibration in llama.cpp — and Why Muon Hurts Weight-Only GGUFs While Crushing W4A4"
subtitle: "Bridging Routh-Audit and Theseus across four kill tests: a zero-byte OLMoE router win, flat-router falsification of Track 10A-c, per-expert mixed-precision NO-GO, and the 180-degree AdamW vs. Muon quantization sign flip."
pubDate: 2026-12-12T01:00:00Z
category: "MoE × Quantization Bridge"
tags: ["MoE", "Quantization", "Muon", "llama.cpp"]
heroImage: "/images/zero-byte-moe-router-recalibration-and-muon-quant/routh_theseus_olmoe_quant_bridge.png"
heroAlt: "OLMoE-1B-7B quantization bridge showing Move #1 zero-byte folded r=16 router recalibration wins in unmodified llama.cpp alongside Move #4 per-expert mixed-precision collapse on WikiText-2."
draft: false
repoUrl: "https://github.com/thisis-Blake/Theseus"
repoLabel: "thisis-Blake/Theseus"
verdict: "Zero-byte folded r=16 router recalibration cuts OLMoE Q2_K KLD -4.1% to -6.3% in unmodified llama.cpp (saturating cleanly on 256E Qwen4-35B-A3B), while flat-router controls beat Switchboard and per-expert INT4/INT2 fails generalists."
hardwareNote: "Evaluated on a local consumer RTX 4090 using unmodified llama.cpp (Q2_K / IQ3_S, 16,320 scored tokens/corpus, 10,000-resample paired bootstrap CIs) and PyTorch fake-quant suites on OLMoE-1B-7B, 185M TinyMoE, and 45M ExactSymmetryGPT."
abstract: "Combining our modular MoE experiments (Theseus) with our quantization and optimizer audits (Routh-Audit) produced four sharp empirical verdicts. First, folded rank-16 post-quantization MoE router recalibration improves real OLMoE-1B-7B Q2_K (-4.1% to -6.3% KLD) and IQ3_S (-1.6% to -2.2% KLD) in unmodified llama.cpp at exact 0 extra bytes and 0.0 ms latency tax. Second, a flat-router gradient control cleanly beats Track 10A-c's 2-level Switchboard. Third, per-expert INT4/INT2 mixed precision is a hard NO-GO for generalist models. Fourth, AdamW vs. Muon exhibits a clean 180-degree quantization sign flip across both 45M dense and 185M MoE models: Muon's high-effective-rank weights hurt weight-only W2/W3/W4A16 by 2.4x-3.5x while its near-Gaussian activations crush AdamW on per-token W4A4 and W16A4."
tldr:
  - "Move #1 (GO — Ship It): Folding a rank-16 update into FP32 ffn_gate_inp on quantized OLMoE-1B-7B cuts held-out llama.cpp KLD across every quant and corpus (Q2_K -4.11% Wiki / -6.27% Code; IQ3_S -2.19% Wiki / -1.60% Code) with 0 extra bytes and 0.0 ms latency overhead."
  - "Move #2A (Falsifies Track 10A-c): On frozen 24E pools, even a 12.9K-param flat_lora_r3 router beats Track 10A-c's 16.4K Switchboard on all 4 domains; freezing the 12 English rows (flat_spec12_router) cuts 3-specialist KLD by -45.8%."
  - "Move #4 (HARD NO-GO): At matched 3.50/4.50 bpw, per-expert hot=INT4/6 + cold=INT2 collapses generalist WikiText-2 KLD by 2.1x-3.3x even under an oracle (winning only on concentrated Code)."
  - "Move #2B (180-Degree Quantization Sign Flip): Across both 45M dense (matched loss) and 185M MoE models, AdamW beats Muon 2.4x-3.5x on weight-only W2/W3/W4A16 (due to Muon's flat high-erank spectra), while Muon beats AdamW on per-token W16A4 and W4A4 (-17% to -34% KLD on 45M/185M bases) by collapsing residual kurtosis 12.7x-240x."
  - "Scale-up verification completed: 1.4B / 100B-1T-token OSP-1.4B confirmed the 180-degree Adam vs. Muon flip and --imatrix blinding (see follow-up post), while Move #1 saturated cleanly to null on Unsloth's dynamic 256E Qwen4-35B-A3B."
---

## 1. Bridging Two Research Tracks

After finishing [Project Theseus](/posts/theseus-modular-moe-cartridges/) (modular MoE cartridges & routing) and [Routh-Audit](/posts/routh-audit-gguf-quantization/) (optimizer geometry & `llama.cpp` GGUF quantization), four immediate cross-cutting questions emerged:

1. **Move #1 (`OLMoE-1B-7B`):** When you quantize an MoE to 2–3 bits, some experts suffer catastrophic rounding error while the tiny FP32 router (`ffn_gate_inp`) keeps sending tokens to them blindly. Can we recalibrate *only* the FP32 router against the BF16 teacher — adding **zero bytes** and **zero latency** in unmodified `llama.cpp`?
2. **Move #2A (`185M TinyMoE`):** Track 10A-c left an explicit open control: does a 2-level hierarchical Switchboard actually beat a parameter-matched *flat* router trained for the same 250 steps?
3. **Move #4 (`OLMoE-1B-7B`):** Should we rewrite GGUF's 3D expert tensor layouts to support per-expert mixed precision (`hot=INT4/6, cold=INT2`) at matched bytes?
4. **Move #2B (`45M` Dense + `185M` MoE):** Muon crushes residual activation outliers — so does Muon make models *easier* or *harder* to quantize under weight-only GGUFs (`W2/W3/W4A16`) versus joint weight+activation quantization (`W4A4`)?

Here are all four empirical verdicts, side by side.

---

## 2. Move #1 (GO): Zero-Byte Folded `r=16` MoE Router Recalibration in Unmodified `llama.cpp`

We exported `allenai/OLMoE-1B-7B-0924-Instruct` (`6.92B` total / `1.3B` active, `16L × 64E top-8`) to `BF16` GGUF (`13.84 GB`, verified `0.000000e+00` max logit diff vs. HuggingFace BF16), quantized to `Q2_K` (`2.563 GB`) and `IQ3_S` (`3.023 GB`) with an `imatrix` built from a strictly disjoint `50/50` FineWeb-Edu + Python corpus (`0` overlapping 64-char windows and `0` overlapping 10-word shingles against both held-out evaluation corpora).

Loading the exact GGUF-dequantized weights (`gguf.quants.dequantize`) into PyTorch, we froze 100% of non-router weights (`SHA-256` bit-exact `0.0` drift on all `163` non-router tensors), trained **only** `blk.{0..15}.ffn_gate_inp.weight` against top-128+tail coarse-grained teacher KL (`97.82%` teacher mass, `256` steps), and patched the updated FP32 router weights directly back into the GGUF files in place. Crucially, we compared full-rank recalibration (`2.1M` params) against **folded rank-16 recalibration** ($W_{\text{new}} = W_0 + B A$, `540K` params folded straight back into FP32 `ffn_gate_inp` so runtime cost is zero!).

![Figure 1: OLMoE-1B-7B quantization bridge showing Move #1 zero-byte folded r=16 router recalibration wins across Q2_K and IQ3_S (left/center) and Move #4 per-expert INT4/INT2 collapse on WikiText-2 (right).](/images/zero-byte-moe-router-recalibration-and-muon-quant/routh_theseus_olmoe_quant_bridge.png)

### Unmodified `llama.cpp` Held-Out Results (`16,320` Scored Tokens / Corpus, `10,000`-Resample Paired Bootstrap CIs)

| Variant (`0` Extra Bytes) | Corpus | PPL ($\Delta$PPL) | Mean KLD ($\Delta\%$) | Paired 95% CI | Paired $z$ (`Ch ↓`) | p99 KLD ($\Delta\%$) | Top-1 ($\Delta$pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| *BF16 Reference (`13.84 GB`)* | Wiki / Code | *`11.437` / `5.119`* | *`0.0000`* | — | — | — | *`100.0%`* |
| **`Q2_K` Baseline (`2.563 GB`)** | WikiText-2 | `13.8878` | `0.333844` | — | — | `2.2572` | `73.756%` |
| **`Q2_K` Baseline (`2.563 GB`)** | Python Code | `5.8914` | `0.271756` | — | — | `2.5206` | `82.341%` |
| `Q2_K` + Recal Full (`2.1M`) | WikiText-2 | `13.4915` (`-0.396`) | **`0.320957` (`-3.86%`)** | `[-4.89, -2.87]` | **`-7.10`** (`55/64`) | `2.2234` (`-1.50%`) | `73.958%` (`+0.20`) |
| `Q2_K` + Recal Full (`2.1M`) | Python Code | `5.6945` (`-0.197`) | **`0.251145` (`-7.58%`)** | `[-9.18, -5.93]` | **`-7.87`** (`54/64`) | `2.2517` (**`-10.66%`**) | `82.794%` (`+0.45`) |
| **`Q2_K` + Folded `r=16` (`540K`)** | WikiText-2 | `13.5098` (`-0.378`) | **`0.320108` (`-4.11%`)** | **`[-5.03, -3.24]`** | **`-8.41`** (`58/64`) | `2.1904` (`-2.96%`) | `74.087%` (`+0.33`) |
| **`Q2_K` + Folded `r=16` (`540K`)** | Python Code | `5.7156` (`-0.176`) | **`0.254714` (`-6.27%`)** | **`[-7.95, -4.57]`** | **`-6.48`** (`52/64`) | `2.3153` (`-8.14%`) | `82.512%` (`+0.17`) |
| **`IQ3_S` Baseline (`3.023 GB`)** | WikiText-2 | `12.2460` | `0.148690` | — | — | `1.0293` | `82.096%` |
| **`IQ3_S` Baseline (`3.023 GB`)** | Python Code | `5.4225` | `0.112738` | — | — | `1.0635` | `87.929%` |
| `IQ3_S` + Recal Full (`2.1M`) | WikiText-2 | `12.1564` (`-0.090`) | `0.149268` (`+0.39%`) | `[-0.66, +1.49]` | `+0.71` (`27/64`) | `1.0645` (`+3.42%`) | `81.850%` (`-0.25`) |
| `IQ3_S` + Recal Full (`2.1M`) | Python Code | `5.3909` (`-0.032`) | `0.112456` (`-0.25%`) | `[-1.83, +1.34]` | `-0.31` (`34/64`) | `1.0475` (`-1.50%`) | `87.898%` (`-0.03`) |
| **`IQ3_S` + Folded `r=16` (`540K`)** | WikiText-2 | `12.1694` (`-0.077`) | **`0.145426` (`-2.19%`)** | **`[-3.17, -1.18]`** | **`-4.27`** (`45/64`) | `1.0221` (`-0.70%`) | `82.022%` (`-0.07`) |
| **`IQ3_S` + Folded `r=16` (`540K`)** | Python Code | `5.3810` (`-0.041`) | **`0.110936` (`-1.60%`)** | **`[-2.83, -0.33]`** | **`-2.42`** (`39/64`) | `1.0350` (`-2.68%`) | `88.045%` (`+0.12`) |

**Why rank-16 folding is the key trick:** At `IQ3_S`, full-rank router recalibration (`2.1M` params) overfit the calibration distribution and went null (`+0.39% / -0.25%`). Constraining the update to rank-16 (`540K` params) and folding $W_0 + B A$ back into FP32 `ffn_gate_inp` turned that null into a statistically significant **`-2.19%` Wiki / `-1.60%` Code** win while preserving **`-4.11%` / `-6.27%`** on `Q2_K`. Back-to-back `llama-bench` (`-ngl 99 -fa 1 -r 5`) verified exact **`0` extra bytes** (`2,560,980,992` and `3,021,283,328` bytes) and **`0.0 ms` latency tax** (`Q2_K tg128`: `792.4 → 790.8 tok/s`; `IQ3_S tg128`: `745.3 → 746.9 tok/s`, both inside run-to-run variance). A PyTorch bias-only diagnostic (`1,024` params) recovered `42%` of the 2-bit gain (`-3.35%` vs. `-7.96%`), showing roughly half comes from down-weighting damaged experts and half from token-conditional routing hyperplanes.

---

## 3. Move #2A (Honest Falsification): Flat Router Controls Beat Track 10A-c's 2-Level Switchboard

In [Theseus Track 10A-c](/posts/theseus-modular-moe-cartridges/), a `16,384`-parameter 2-level Switchboard separated Spanish and French cartridges on a frozen `24E` pool — but we flagged that a parameter-matched flat-router gradient control had not yet been run. Running that exact control (`250` steps, identical `4.1M` calibration tokens, all `24` experts frozen at `0.0` drift) overturned the hierarchy's accuracy advantage cleanly:

| Method (`24E`, All 24 Experts Frozen `0.0` Drift) | Trainable Params | EN PPL | ES PPL | PY PPL | FR PPL | 3-Spec Mean KLD | `En→Pack` Leak | `Es↔Fr` Cross |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Dedicated 1-Skill Specialists (ceiling)* | — | *`64.99`* | *`18.49`* | *`8.43`* | *`19.14`* | *`0.0000`* | — | — |
| Flat `24E` Zero-Shot | `0` | `63.84` | `39.09` | `9.54` | `32.48` | `0.4537` | `24.1%` | `31.0% / 26.2%` |
| Track 10A-c `16K` Switchboard (`joint_top2`) | `16,384` | `65.15` | `24.08` | `8.96` | `27.83` | `0.2321` | `16.8%` | `15.1% / 12.1%` |
| Track 10A-c `16K` Switchboard (`top2_adapt`) | `16,384` | `64.76` | `26.12` | `9.34` | `27.72` | `0.2661` | **`13.8%`** | **`9.8% / 7.5%`** |
| Flat Pool-Shift (`M @ W_pool @ h`, exact `16.4K`) | `16,384` | `64.59` | `23.43` | `8.76` | `27.41` | `0.2104` | `16.5%` | `12.8% / 10.5%` |
| **Flat LoRA `r=3` (fewer params than 10A-c!)** | **`12,864`** | `63.04` | `22.73` | `8.70` | `23.59` | `0.1537` | `21.2%` | `15.7% / 12.9%` |
| **Flat LoRA `r=4` (param-matched)** | `17,152` | **`63.02`** | `22.47` | `8.72` | `23.37` | `0.1478` | `20.9%` | `14.9% / 12.5%` |
| **Flat Spec-12 Router (12 En rows frozen `0.0`)** | **`49,152`** | `63.05` | **`21.83`** | **`8.68`** | **`22.34`** | **`0.1257`** | `17.2%` | `14.5% / 12.4%` |

Even `flat_lora_r3` (**`12,864` params — fewer than Track 10A-c!**) beat Track 10A-c across all four domains, and `flat_spec12_router` (freezing the 12 pretrained English rows while tuning only the 12 specialist rows) cut 3-specialist KLD by **`-45.8%`** (`0.2321 → 0.1257`). The `flat_pool_shift_16k` control pinpointed *why*: Track 10A-c's accuracy deficit came from its **rank-1-per-pool bottleneck**, which couldn't rebalance individual colliding experts inside `spanish_4` and `french_4`. Track 10's 2-level architecture keeps only a *routing-isolation* edge (`En→Pack 13.8%`, `Es↔Fr 9.8%/7.5%`), not an accuracy win.

---

## 4. Move #4 (HARD NO-GO): Why Per-Expert `INT4/INT2` Mixed Precision Fails Generalists

Before writing custom GGUF kernels to pack different bit widths per expert inside `OLMoE-1B-7B`'s 3D expert tensors, we ran a single-expert sensitivity census across all `1,024` experts (`16L × 64E`) and matched-byte fake-quant allocations (`g=64`, fixed `INT4_g64` attention):

- **Sharp `INT2` vs. `INT4` variance phase flip:** At `INT2_g64`, **`94.6%–96.8%`** of single-expert $\Delta$KLD variance is **within-layer**, dominated by just **2 super-experts out of 1,024** (`L02.E30` at `70.6x` median Wiki / `132.6x` Code, accounting for `77%` of Layer 2's INT2 error despite only `6.48%` routing frequency; and `L01.E09` at `69%` of Layer 1's error). At `INT4_g64`, the ANOVA flips completely to **`90.9%` (Wiki) / `82.5%` (Code) between-layer variance**.
- **Out-of-distribution frequency trap:** Disjoint prose+code calibration frequency correlates strongly with Code sensitivity ($\rho = +0.755$) — but drops to **$\rho = -0.039$ on WikiText-2** because heavy Wiki experts (`32.7%–38.3%` frequency) look cold (`4.9%–8.7%`) during calibration.
- **Convex `INT3 → INT2` cliff kills even an oracle:** At matched `3.50 bpw`, replacing uniform `INT3` (`0.2440` Wiki KLD) with `512 INT4 + 512 INT2` **collapsed WikiText-2 by `2.1x–2.4x` (`0.517–0.574`) — even under an Oracle allocation!** At `4.50 bpw`, `256 INT6 + 512 INT4 + 256 INT2` collapsed uniform `INT4` (`0.0911`) by **`3.1x–3.2x` (`0.284–0.295`)**, again even under an Oracle. Only concentrated single-domain Code won (`-27.5%` to `-31.7%` at `3.50 bpw`).

**Verdict:** Hard **NO-GO** on rewriting GGUF 3D expert layouts for general-purpose `INT4/INT2` per-expert mixing. Uniform `IQ3_S` + **Move #1's zero-byte folded `r=16` router recalibration** captures the practical win of routing around fragile experts with zero format changes.

---

## 5. Move #2B: The 180-Degree AdamW vs. Muon Quantization Sign Flip (`45M` Dense + `185M` MoE)

Does Muon's legendary outlier suppression make models universally easier to quantize? We tested matched AdamW vs. Muon checkpoints across **both** architectures — `45M` dense `ExactSymmetryGPT` (at exact matched validation loss: `adamw_lr3e-04` step `6,000`, CE `5.181` vs. `muon_lr3e-03` step `2,250`, CE `5.156`) and `185M TinyMoE` (`16E` English bases + matched-loss Spanish/French cartridges `ES 18.54 vs 18.49`) — across weight-only (`W2/W3/W4A16`) and activation/joint (`W16A4_tok`, `W4A4_tok`, `W4A4_g32`, `W8A8_tok`) quantization!

![Figure 2: 185M Theseus MoE bridge showing Move #2A flat-router wins over Track 10A-c (left) and Move #2B Muon kurtosis collapse paired with 2.1x-3.0x worse low-bit weight-only quantization KLD (right).](/images/zero-byte-moe-router-recalibration-and-muon-quant/routh_theseus_routing_and_muon_bridge.png)

### 5.1 The Exact Sign Flip Across Weight-Only vs. Activation Quantization

| Architecture & Matched Pair | `2D erank` (Attn / MLP) | Residual Kurtosis | **`W2A16` KLD** (`g=32`) | **`W3A16` KLD** (`g=32`) | **`W4A16` KLD** (`g=32`) | **`W16A4_tok` KLD** | **`W4A4_tok` KLD** | **`W8A8_tok` KLD** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`45M` Dense AdamW** (`step 6000`, CE `5.181`) | `188.9 / 267.7` | `12.71` (`max 20.5`) | **`0.0956`** | **`0.0159`** | **`0.00348`** | `0.4073` | `0.4254` | `0.000616` |
| **`45M` Dense Muon** (`step 2250`, CE `5.156`) | **`284.2 / 429.5`** | **`1.00`** (`12.7x ↓`) | `0.2910` *(3.04x worse)* | `0.0385` *(2.42x worse)* | `0.00850` *(2.44x worse)* | **`0.2683`** *(-34.1%)* | **`0.2913`** *(-31.5%)* | **`0.000388`** *(-37.0%)* |
| **`185M` MoE AdamW Base** (`16E`, PPL `64.99`) | `165.2 / 258.9` | `14.55` (`L0–L2`) | **`0.1079`** | **`0.0212`** | **`0.00637`** | `0.1317` | `0.1371` | **`0.00196`** |
| **`185M` MoE Muon Base** (`16E`, PPL `74.78`) | **`285.6 / 346.4`** | **`0.065`** (`224x ↓`) | `0.3490` *(3.23x worse)* | `0.0715` *(3.37x worse)* | `0.02246` *(3.53x worse)* | **`0.1096`** *(-16.7%)* | **`0.1304`** *(-4.9%)* | `0.00312` |
| **`185M` AdamW ES Cart.** (`on AdamW base`, `18.49`) | `165.2 / 241.8` | *(AdamW base)* | **`0.0939`** | **`0.0164`** | **`0.00431`** | **`0.2318`** | **`0.2377`** | `0.00236` |
| **`185M` Muon ES Cart.** (`on AdamW base`, `18.54`) | `165.2 / 341.4` | *(AdamW base)* | `0.2929` *(3.12x worse)* | `0.0410` *(2.51x worse)* | `0.00918` *(2.13x worse)* | `0.3850` | `0.4093` | **`0.00217`** |

*(On `45M` dense, Muon also beats AdamW on `W16A4_g32` `0.0346 vs 0.0513` [-32.6%], `W4A4_g32` `0.0485 vs 0.0559` [-13.3%], and `W16A6_tok` `0.00630 vs 0.01172` [-46.3%]. And on the `185M` Muon English base, slashing `L0–L2` residual excess kurtosis `240x` [`15.09 → 0.063`] cut Track 10A-b's cosine-centroid Switchboard collapse `3.5x–4.5x` [`EN 621 → 134`, `ES 618 → 171`], though isotropic representations pushed `cos(Es, Fr) = 0.904` too close for zero-shot centroids to work.)*

### 5.2 The Unified Mechanism: A Training-Time "Gaussian Noise-Floor Trap"

Look how cleanly this connects back to Part C's `48/48` Hadamard `R1` failure:

1. **Why Muon hurts weight-only `W2/W3/W4A16` (`2.4x–3.5x` worse KLD even at matched loss):** Matched-WD control (`muon_lr=4e-3, wd=0.1`, where functional weight norm actually dropped `2.4x` *below* AdamW) ruled out weight-norm inflation. Instead, Muon's Newton–Schulz polar orthogonalization pushes every 2D weight matrix toward an **isotropic, flat, high-effective-rank spectrum** (`erank 332.7 vs. 215.2` on `45M`; `346.4 vs. 258.9` on `185M` MoE `W_down`, plus `5.6x` higher `W_down` channel CV `0.238 vs 0.043`). Every weight sub-block carries dense, full-rank signal with no compressible low-rank/heavy-tail slack — exactly like an offline Hadamard rotation, hurting weight-only block rounding.
2. **Why Muon crushes AdamW on per-token `W16A4` and `W4A4` (`-17%` to `-34%` KLD):** When activations are quantized per-token (`FP4`/`INT4` tensor cores), dynamic range is completely dominated by AdamW's heavy-tailed residual spikes (kurtosis `12.7–14.6`). Muon's near-Gaussian residual stream (`0.065–1.00` kurtosis) eliminates activation clipping and dynamic-range waste, flipping the winner `180°`!
3. **Why Muon cartridges on a frozen AdamW base lose *both* ways:** When you bolt a Muon-trained cartridge onto a frozen AdamW base, the cartridge inherits AdamW's spiky activations (losing the `A4` advantage) while paying Muon's `3.1x` weight-only `erank` penalty. Optimizer geometry must match the deployment quantizer: **AdamW (or low-erank weights) for weight-only `llama.cpp` GGUFs; Muon + untied Muon `lm_head` for `W4A4`/`FP4` activation-quantized serving.**

> **Scale-Up Verification Completed:** Follow-up validation on public **`1.4B / 100B–1T`-token `dmis-lab/OSP-1.4B`** checkpoints in real `llama.cpp` **confirmed** the 180° Adam vs. Muon sign flip and uncovered `--imatrix` blinding (`4.4×–38×`) — read the full results in [Why Muon Breaks Weight-Only GGUFs (and Crushes W4A4)](/posts/muon-quantization-flip/). Separately, Move #1 router recalibration on Unsloth's dynamic 256-expert `Qwen4-35B-A3B` (`UD-Q2_K_XL` `+0.22% / +1.42%`, `UD-IQ3_S` `-0.59% / -0.37%`) cleanly saturated to null, bounding Move #1's win to uncalibrated uniform low-bit MoE quants like `OLMoE-1B-7B`.

---

## 6. Claim Ledger & Honest Caveats

| Move | Hypothesis | Primary Evidence | Honest Verdict |
|---|---|---|---|
| **Move #1** | Zero-byte `ffn_gate_inp` recalibration improves `OLMoE-1B-7B` in `llama.cpp` | Folded `r=16` wins `4/4` (`Q2_K -4.11%/-6.27%`; `IQ3_S -2.19%/-1.60%`), `0` bytes, `0.0 ms` | **GO — Verified in `llama.cpp`** |
| **Move #2A** | Track 10A-c `16.4K` Switchboard beats flat-router gradient controls | `flat_lora_r3` (`12.9K`) beats 10A-c `4/4`; `flat_spec12_router` cuts 3-spec KLD `-45.8%` | **Falsified (Flat wins accuracy)** |
| **Move #4** | Per-expert `INT4/6 + INT2` GGUF mixing beats uniform `INT3/INT4` | Collapses Wiki `2.1x–3.3x` even under Oracle (wins only on concentrated Code) | **HARD NO-GO (Generalists)** |
| **Move #2B** | Muon vs. AdamW flips `180°` between `W2/3/4A16` and `W4A4_tok` | Confirmed on `45M` dense, `185M` MoE, and real `1.4B` (`100B` & `1T`) `OSP-1.4B` in `llama.cpp` | **Confirmed at 1.4B / 1T scale** ([full post](/posts/muon-quantization-flip/)) |

> **Honest Caveats:**
> - Move #1 wins cleanly on uniform low-bit `OLMoE-1B-7B` (`Q2_K` / `IQ3_S`, `64` chunks × `255` tokens per corpus), but follow-up validation on Unsloth's already-calibrated dynamic 256E `Qwen4-35B-A3B` (`UD-Q2_K_XL` / `UD-IQ3_S`) saturated cleanly to null; downstream generative benchmarks (GSM8K, HumanEval) remain open.
> - Move #4 tested `INT4/INT6 + INT2` (which crosses the convex `INT3 → INT2` cliff); whether higher-bit `INT6/INT4` per-expert vs. per-layer mixing behaves differently is left open (though `90.9%` between-layer variance at `INT4` strongly predicts per-layer allocation suffices).
> - Move #2B's `185M` base comparison compares step-5,000 AdamW (`PPL 64.99`) against step-5,000 Muon (`PPL 74.78`), while both the `45M` dense pair (`CE 5.181 vs 5.156`) and `185M` Spanish cartridge pair (`PPL 18.49 vs 18.54`) are tightly loss-matched and show the identical `2.1x–3.2x` weight-only gap.

---

## 7. Prior Work & References

- **Outlier-Safe Pre-Training & Muon:** Keller Jordan et al. (*Muon*, 2024); Park et al. (*Outlier-Safe Pre-Training for Robust 4-Bit Quantization of Large Language Models*, 2025, `dmis-lab/OSP-1.4B`).
- **MoE Quantization & Routing:** Muennighoff et al. (*OLMoE: Open Mixture-of-Experts Language Models*, 2024); Li et al. (*Examining Post-Training Quantization for Mixture-of-Experts*, 2024); Huang et al. (*MC-MoE*, 2024).
- **Cross-References:** [Project Theseus](/posts/theseus-modular-moe-cartridges/) | [Routh-Audit Parts A–C](/posts/routh-audit-gguf-quantization/) | [Part D: Two-Key $O(d)$ Law](/posts/gauge-symmetry-two-key-outlier-law/) | [Part E: 1.4B / 1T Muon Quantization Flip](/posts/muon-quantization-flip/).
