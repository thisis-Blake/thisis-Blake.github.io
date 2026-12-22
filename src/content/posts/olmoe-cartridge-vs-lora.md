---
title: "Frozen-Core MoE Skill Cartridges vs. LoRA on OLMoE-1B-7B in Unmodified llama.cpp"
subtitle: "Testing whether +2 appended experts/layer (+87 MB at IQ3_S) beat standard LoRA on real SQL & Spanish tasks, compose cleanly, and eliminate llama.cpp's runtime --lora dispatch tax."
pubDate: 2026-12-12T12:00:00Z
category: "Mechanistic Interpretability & MoE"
tags: ["MoE", "llama.cpp", "Quantization", "Theseus", "Reproducibility"]
heroImage: "/images/olmoe-cartridge-vs-lora/olmoe_killtest_llamacpp_speed_and_kld.png"
heroAlt: "Unmodified llama.cpp decode/prefill throughput and IQ3_S English WikiText-2 KLD comparing frozen-core MoE skill cartridges against 1x and 2x runtime --lora and merged LoRA."
repoUrl: "https://github.com/thisis-Blake/Theseus"
repoLabel: "thisis-Blake/Theseus"
featured: true
featuredOrder: 2
draft: false
verdict: "Appending +2 frozen-core experts/layer (+87 MB at IQ3_S, 0.0 base drift) on OLMoE-1B-7B clears all 3 pre-registered kill-test bars: beating 2x --lora on SQL/Spanish composition with 4.1x–4.6x less English KLD and 1.40x faster decode."
hardwareNote: "Hardware: consumer GPU rig (RTX 3090 for PyTorch BF16 training, RTX 4090 for unmodified llama.cpp v1.1.1 GGUF quantization, 16,320-token KLD, downstream greedy evals, and llama-bench)."
abstract: "Earlier Project Theseus cartridge wins lived on a 185M toy MoE trained from scratch. This pre-registered kill test moves to a real pretrained 6.92B MoE (allenai/OLMoE-1B-7B-0924-Instruct, 16L x 64E top-8) executing natively in unmodified llama.cpp. Appending +2 frozen-core experts per layer (+87 MB at IQ3_S, exact 0.0 drift on all 6.92B base parameters) clears all three PASS bars: beating r=16 LoRA on real Text-to-SQL and EN->ES translation, strictly dominating both 2x runtime --lora and merged LoRA-AB on 2-skill composition (4.1x-4.6x less English KLD drift; 32% vs 18% GSM8K vs merged LoRA), and running 1.40x faster decode / 1.55x faster prefill than 2x --lora with 0.0% marginal latency per added skill."
tldr:
  - "Pre-registered Verdict: PASS on all three bars (single-skill quality, 2-skill composition & English preservation, and <3% unmodified llama.cpp speed tax)."
  - "Negative-mean router discovery: 14/16 OLMoE layers have negative top-8 router cutoffs (-0.12 to -0.57), so zero-init rows hijack English at step 0; centroid or warm-clone init fixes this completely."
  - "Single-skill IQ3_S (live llama.cpp): +2E Cartridge-A hits 77.5% SQL NormEM (vs r=16 LoRA 72.5%, r=64+gate 75.5%) with 3.95x less incremental English KLD and 34% vs 24-25% GSM8K; Cartridge-B hits 59.23 chrF / 31.94 BLEU (vs LoRA 58.39 / 30.56)."
  - "2-skill Composed 68E (+174 MB, 57.8s flat-router cal, 0.0 drift on all 68 experts): beats 2x --lora and Merged LoRA-AB simultaneously (75.0% vs 69.5%/71.0% SQL; 59.26 vs 58.67/59.22 ES chrF; 4.13x-4.58x less English KLD; 32% vs 27%/18% GSM8K; 98.90% of English slots stay in the 64E base)."
  - "Unmodified llama.cpp speed (RTX 4090): llama-bench tg128 drops only -1.58% (733.8 -> 722.2 t/s); in llama-completion --perf, Composed 68E runs 1.40x faster decode (656.7 vs 467.9 t/s) and 1.55x faster prefill (5,920 vs 3,831 t/s) than 2x --lora."
  - "Honest trade-offs where LoRA wins: 10.4x smaller on disk (8.4 MB vs 87 MB), 3.3x faster to train (4.3m vs 14-15m), and supports dynamic runtime hot-swapping in unmodified llama.cpp today."
---

## 1. The Real-Scale Kill Test

Every cartridge result in [Project Theseus](/posts/theseus-modular-moe-cartridges/) so far came from a custom `185M` toy MoE trained from scratch on English, adding languages it had never seen. One honest question remained before calling frozen-core MoE skill cartridges practically useful:

> **Do frozen-core appended experts (`E → E + K`, same `top-k`) actually beat standard LoRA on a *real* pretrained MoE (`allenai/OLMoE-1B-7B-0924-Instruct`, `6.92B` total / `1.3B` active, `16L × 64E`, `top-8`) on real downstream tasks it already partially knows — and run natively inside unmodified `llama.cpp` without `--lora`'s dispatch penalty?**

We pre-registered three hard PASS bars before training a single step:
1. Match or beat practical `r=16` LoRA on two distinct real downstream skills (**Text-to-SQL** on `b-mc2/sql-create-context` and **EN→ES translation** on `Helsinki-NLP/opus-100`).
2. Beat both dual runtime `--lora` and merged additive LoRA on **2-skill composition** and **English preservation** (`16,320`-token WikiText-2 KLD + `GSM8K-100`).
3. Export bit-exactly into unmodified `llama.cpp` (`v1.1.1`) and run with **`<3%` `llama-bench` speed tax** versus `--lora`'s CUDA dispatch penalty.

---

## 2. Mechanistic Trap Caught in Pilot: OLMoE's Negative-Mean Router Geometry

Inspecting pretrained `OLMoE-1B-7B` router logits across all 16 layers on WikiText-2 immediately exposed why naive zero-initialized expert appending fails on pretrained MoEs:

| Layer | `mean(z)` | `std(z)` | `mean(z_(8))` (Top-8 Cutoff) | `mean(z_(1))` |
| --- | ---: | ---: | ---: | ---: |
| `L00` | `-0.673` | `0.757` | `+0.031` | `+1.481` |
| `L05` | `-0.902` | `0.675` | `-0.195` | `+0.913` |
| `L10` | `-1.500` | `1.152` | `-0.273` | `+0.922` |
| `L15` | `-2.066` | `1.328` | **`-0.574`** | `+0.888` |

Because the top-8 routing cutoff is **negative (`-0.12` to `-0.57`) in 14 of 16 layers**, initializing a new router row near zero (`E[z_new] = 0.0`) immediately places the untrained expert **above the top-8 cutoff on nearly every English token** (`max|Δlog p| = 7.31` nats at step 0).

Centering random router init on the layer's base router centroid ($\bar{w}_L = \frac{1}{64}\sum_j w_{L,j}$) or **warm-cloning domain-top base experts (`+2E`, `0.1×` `W_down`, `0.95×` router scale)** eliminates step-0 English hijacking completely. In a 60-step SQL pilot, every cartridge arm beat `LoRA r=16` (`68.0%` EM, `0.0789` Wiki KLD); `+2E warm_clone_d01` hit **`78.0%` EM** at `0.0283` KLD while costing half the size (`+87 MB` `IQ3_S`) of `+4E`, so we locked `+2E warm_clone_d01` for all full runs.

---

## 3. Single-Skill & 2-Skill Composition (Bit-Exact `0.0` Base Drift)

All single-skill arms trained for exactly `240` AdamW steps (`983,040` tokens, `0%` English replay) with automated SHA-256 verification asserting **literal `0.0` Frobenius drift on all `179` frozen base tensors (`6,919,161,856` params)**.

![Single-Skill and 2-Skill Composition Pareto on OLMoE-1B-7B](/images/olmoe-cartridge-vs-lora/olmoe_killtest_pareto_and_single_skill.png)

### Live Unmodified `llama.cpp` `IQ3_S` Results (`RTX 4090`)

Every expanded `66E`/`68E` GGUF was verified bit-exact on all 64 base experts and validated against PyTorch BF16 (`Top-1 = 98.4%–99.6%`, `KL(pt||llama) = 0.0039–0.0055`), then quantized to `IQ3_S` with a strictly disjoint mixed `imatrix` and evaluated via live `llama-server` greedy decoding (`200` SQL, `200` EN→ES, `100` GSM8K) and `16,320`-token `llama-perplexity --kl-divergence`:

![Routing Isolation and Live llama.cpp IQ3_S Downstream Accuracy](/images/olmoe-cartridge-vs-lora/olmoe_killtest_routing_and_iq3s_downstream.png)

| Unmodified `llama.cpp` `IQ3_S` Arm (`RTX 4090`) | Size (`Δ`) | Wiki KLD (`Δ` vs Base) | Live SQL NormEM (`F1`) | Live ES chrF (`BLEU`) | Live GSM8K |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Base `IQ3_S` (`64E`, floor)** | `3.023 GB` | `0.1487` (`+0.0000`) | `12.5%` (`48.7%`) | `56.19` (`26.58`) | `40.0%` |
| **`Cart-A 66E` (`+2E` SQL)** | `+87 MB` | **`0.1637` (`+0.0150`)** | **`77.5%`** (`96.6%`) | `56.75` (`27.61`) | **`34.0%`** |
| `Base + 1× --lora A (r=16)` | `+8.4 MB` | `0.2079` (`+0.0592`) | `72.5%` (`95.7%`) | `57.58` (`28.57`) | `25.0%` |
| `Merged LoRA-A (r=64+gate)` | `3.023 GB`* | `0.2435` (`+0.0948`) | `75.5%` (`97.0%`) | `56.84` (`27.37`) | `24.0%` |
| **`Cart-B 66E` (`+2E` Spanish)** | `+87 MB` | **`0.1874` (`+0.0387`)** | `18.0%` (`68.5%`) | **`59.23`** (**`31.94`**) | `31.0%` |
| `Base + 1× --lora B (r=16)` | `+8.4 MB` | `0.1897` (`+0.0410`) | `21.5%` (`70.5%`) | `58.39` (`30.56`) | **`38.0%`** |
| **`Cart-AB 68E` (`57.8s` cal, `q=12`)** | **`+174 MB`** | **`0.1808` (`+0.0321`)** | **`75.0%`** (`96.3%`) | **`59.26`** (**`31.89`**) | **`32.0%`** |
| `Base + 2× --lora A,B (r=16)` | `+16.8 MB` | `0.2814` (`+0.1327`) | `69.5%` (`95.4%`) | `58.67` (`31.07`) | `27.0%` |
| `Merged LoRA-AB (W+ΔA+ΔB)` | `3.023 GB`* | `0.2957` (`+0.1470`) | `71.0%` (`95.7%`) | `59.22` (`31.25`) | **`18.0%`** |

- **Why `57.8s` quiet router calibration matters:** Snapping `Cart-A + Cart-B` zero-shot keeps strong dual-skill quality (`77.5%` SQL, `58.67` ES chrF) but leaks `7.76%` of English slots into cartridges (`GSM8K 28%`). Tuning **only the 4 appended router rows** (`131K` params, `0.0` drift on all 68 experts and all 64 base router rows) for **`57.8s`** (`12` steps) with an explicit cartridge-quiet penalty (`q=12`) on `10%` disjoint English replay keeps **`98.90%`** of English WikiText-2 slots strictly inside the frozen `64E` core (`cart_A` leak `0.17%`, `20.9×` SQL selectivity; `cart_B` leak `0.93%`, `5.3×` ES selectivity), cuts incremental `IQ3_S` English KLD **`4.13×`** vs. `2× --lora` (`z = -22.96`) and **`4.58×`** vs. `Merged LoRA-AB` (`z = -20.81`), and avoids Merged LoRA-AB's `-22pp` GSM8K collapse (`32%` vs `18%`).
- **Exact unlearning when unplugged:** Unplugging cartridges restores literal **`0.000000` Mean KLD** (`100.0%` Top-1 agreement).

---

## 4. Real Unmodified `llama.cpp` Speed (`RTX 4090`, 5 Reps)

*(Audit note: in `llama.cpp v1.1.1`, `llama-batched-bench` accepts `--lora` on the CLI but silently ignores it. We therefore report both standard `llama-bench` for native GGUFs and `llama-completion --perf`, which genuinely executes runtime `1×` and `2× --lora`.)*

![Unmodified llama.cpp Speed and IQ3_S English KLD](/images/olmoe-cartridge-vs-lora/olmoe_killtest_llamacpp_speed_and_kld.png)

| Arm (`IQ3_S`, `RTX 4090`, 5 Reps) | File Size | `llama-bench` `tg128` (`Δ%`) | `completion` `pp512` (`Δ%`) | `completion` `tg128` (`Δ%`) |
| :--- | ---: | ---: | ---: | ---: |
| **Base `IQ3_S` (`64E`)** | `3.023 GB` | **`733.8 ± 4.8`** (`0.0%`) | `5,887 ± 272` (`0.0%`) | **`705.2 ± 15.6`** (`0.0%`) |
| **`Cartridge-A` (`66E`, `+2E`)** | `+87 MB` | **`719.4 ± 7.8`** (**`-1.96%`**) | `5,881 ± 214` (`-0.1%`) | **`657.2 ± 11.7`** (`-6.8%`) |
| **`Composed Cart-AB` (`68E`, `+4E`)** | `+174 MB` | **`722.2 ± 2.5`** (**`-1.58%`**) | **`5,920 ± 187`** (`+0.5%`) | **`656.7 ± 15.2`** (`-6.9%`) |
| `Base + 1× --lora` (`r=16`) | `+8.4 MB` | *(n/a)* | `3,869 ± 172` (`-34.3%`) | `567.7 ± 12.0` (`-19.5%`) |
| `Base + 2× --lora` (`r=16`) | `+16.8 MB` | *(n/a)* | `3,831 ± 116` (`-34.9%`) | `467.9 ± 12.8` (`-33.6%`) |

Because cartridges keep `top-8` active experts constant while growing the inactive pool (`64 → 66 → 68`), adding a second skill costs **`0.0%` marginal latency** (`657.2 → 656.7 t/s`), delivering **`1.40×` faster decode and `1.55×` faster prefill than `2× --lora`**.

---

## 5. Honest Trade-Off Matrix (Where LoRA Still Wins)

| Dimension | Frozen-Core MoE Cartridge (`+2E`, `IQ3_S`) | Runtime `--lora` (`r=16`) | Merged Additive LoRA (`IQ3_S`) |
| :--- | :--- | :--- | :--- |
| **Single-Skill Quality (`IQ3_S`)** | **Winner** (`77.5%` SQL, `59.23` ES) | Good (`72.5%` / `58.39`) | Good (`75.5%` `r=64`) |
| **2-Skill Composition (`IQ3_S`)** | **Winner** (`75.0%` SQL, `59.26` ES, `32%` GSM8K) | Interference (`69.5%`, `27%` GSM8K) | GSM8K collapse (`18%`), `71%` SQL |
| **English KLD Preservation** | **Winner** (`Δ+0.015` / `Δ+0.032`) | `4.0×–4.1×` worse | `4.6×` worse |
| **Inference Speed (`RTX 4090`)** | **Winner** (`-1.58%` `llama-bench`, `0%` / skill) | Slow (`-19.5% / -33.6%` tg, `-35%` pp) | Fast (`0%`), no modularity |
| **Disk Size per Skill** | `+87 MB` (`+2.9%` of base) | **Winner (`8.4 MB`, `10.4×` smaller)** | `3.02 GB` full copy per combo |
| **Training Time & VRAM** | `14–15m`, `18.2 GB` VRAM | **Winner (`4.3m`, `14.9 GB`)** | `4.3m`, `14.9 GB` |
| **Dynamic Hot-Swap Today** | Offline GGUF pack (~2m) | **Winner (native `--lora`)** | No |

> **Architectural Bonus Note:** On `OLMoE-1B-7B` (`norm_topk_prob = False`), unselected cartridge rows still enter the 68-way softmax denominator, creating a tiny `~0.04–0.06` BF16 English KLD floor even when `98.9%` of active slots stay in the frozen 64E core. On MoEs with `norm_topk_prob = True` (such as Mixtral and Qwen MoEs), unselected cartridges contribute **exact `0.0`** to the denominator.

Full scripts, `8/8` verification tests, and raw artifacts are tracked under [thisis-Blake/Theseus](https://github.com/thisis-Blake/Theseus).
