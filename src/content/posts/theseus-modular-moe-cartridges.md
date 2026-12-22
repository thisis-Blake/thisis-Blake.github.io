---
title: "Dissecting Attention Heads & MoE Experts on a Home Rig: 3 Ideas I Killed, and Plug-and-Play Skill Cartridges"
subtitle: "From developmental lock-in and failed surgical pruning to modular frozen-core MoE + attention cartridges with verified causal dissection."
pubDate: 2026-12-11T16:00:00Z
category: "Mechanistic Interpretability & MoE"
tags: ["MoE", "Interpretability", "Theseus"]
heroImage: "/images/theseus-modular-moe-cartridges/track8_fig1_pareto_and_routing_heatmaps.png"
heroAlt: "Track 8 Pareto frontier comparing frozen-core MoE skill cartridges against parameter-matched LoRA and full continual learning, alongside multi-skill routing heatmaps."
draft: false
repoUrl: "https://github.com/thisis-Blake/Theseus"
repoLabel: "thisis-Blake/Theseus"
verdict: "Three intuitive ideas died cleanly (whole-head abliteration, standalone MoE pruning vs. INT4, packing already-known skills), while frozen-core MoE + router-gated attention cartridges beat param-matched LoRA on unseen Spanish (-12.6% PPL) and Python."
hardwareNote: "Hardware: local consumer GPU rig (1x RTX 4090 + 1x RTX 3090). Models: 45M TinyGPT (8L/8H), 185M TinyMoE (8L/16E top-2), GPT-2 small (124M), Qwen2.5-1.5B-Instruct, and OLMoE-1B-7B-0924-Instruct."
abstract: "If you map which attention heads and MoE experts are essential, backup groups, or unused, can you turn that map into modular, plug-and-play models on consumer hardware? Across ten experimental tracks with pre-registered kill tests, three intuitive ideas died cleanly (whole-head surgical abliteration, standalone MoE expert pruning vs. INT4, and post-training expert packing on already-known skills), while five mechanistic findings survived and connected into a frozen-core skill cartridge blueprint."
tldr:
  - "3 ideas killed cleanly: whole-head refusal pruning loses 38x on KLD to 1D Rank-1; standalone MoE pruning loses to INT4 on OLMoE-1B-7B; post-training expert packing loses to LoRA on skills the model already knows."
  - "Developmental lock-in happens before skills exist (<2.5% of training) and is not a learning-rate warmup artifact; splitting MoE experts early (steps 500 & 1,500) yields 13x-19x more divergence than late splitting."
  - "Strict frozen-core expert packing (0.0 Frobenius drift) beats param-matched r=88 LoRA on unseen Spanish (-12.6% PPL) and Python (-3.5% PPL) and snaps together zero-shot where additive LoRA merges collapse."
  - "Adding +2 router-gated parallel attention heads proves a crisp 2x2 causal split (experts own domain PPL; heads own Induction copying) and avoids the +49% Python stacking collision caused by always-on heads."
  - "Sibling Romance domains (Spanish + French) collide zero-shot (26%-31% cross-talk), which a 25-42s frozen-expert Switchboard separates — though a follow-up flat-router gradient control (covered in a separate post) beats the hierarchical Switchboard on perplexity."
---

## 1. Motivation: From Component Maps to Modular Models

Every sparse Transformer hides a rough internal ecology. If you systematically ablate individual attention heads or Mixture-of-Experts (MoE) slots across tasks, components separate into three buckets: **essential** units whose removal immediately breaks a capability, **backup groups** that fail only when ablated together, and **unused** slots that absorb traffic without contributing measurable loss reduction.

Project Theseus started with a practical engineering question: *once you have that map, can you exploit it to edit, compress, or modularly expand language models on consumer GPUs?* Rather than cherry-picking positive demos, every track in the project carried pre-registered kill tests, independent bug audits (which caught both a pre-softmax masking bug in `OLMoE` and an over-hot full-SFT learning rate), and exact bit-for-bit drift checks.

The honest outcome is split cleanly down the middle: three intuitively appealing ideas died on contact with strong baselines, while five mechanistic findings survived and fit together into a single modular "skill cartridge" architecture.

---

## 2. Three Ideas That Died Cleanly

Killing bad hypotheses early is the cheapest way to make progress on a two-GPU rig. All three of these looked promising on paper and failed decisive controls:

1. **Whole-Head "Surgical Abliteration" (`Qwen2.5-1.5B-Instruct`, Track 2):** The idea was to remove refusal cleanly by ablating refusal-linked attention heads instead of projecting out a residual direction. Direct component attribution killed it: refusal lives roughly **$9\times$ more strongly in `L10–L23` MLPs than in attention** (`rank1_mlp_only` drops refusal to `6.7%` vs. `rank1_attn_only` at `98.1%`). Standard 1D Rank-1 orthogonalization swept `8/8` points of the held-out Pareto front (`0.0%` refusal, `0.0181` KLD, `70.0%` GSM8K), crushing the best 32-head pruning configuration (`4.8%` refusal, `0.685` KLD — **$38\times$ worse** — and `4.0%` GSM8K).
2. **Standalone MoE Expert Pruning vs. Quantization (`OLMoE-1B-7B-0924-Instruct`, Track 3):** Even after fixing a pre-softmax masking bug that inflated pruning loss by `43%–80%`, standalone structural pruning lost to uniform quantization at smaller VRAM footprints. Full `INT4` (`4.19 GB`, `32.0%` GSM8K) and full `INT8` (`7.3 GB`, `36.0%` GSM8K) both beat `BF16` 50%-pruned (`7.40 GB`, `24.5%` GSM8K; $p = 0.040$). The only surviving niche was `INT4 + 25%` cold-expert muting (`3.29 GB`, `0.0%` GSM8K drop) as a narrow VRAM-cliff trim.
3. **Post-Training Expert Packing on Already-Known Skills (`OLMoE-1B-7B`, Track 3B):** Cloning hot experts into cold slots and fine-tuning them slightly trailed parameter-matched LoRA on Code (`37.77%` vs. `38.48%` over `421` items, $p = 0.784$) and lost outright on Math (`300` GSM8K items: `34.00%` for `packed16_sft` vs. `37.67%` LoRA, `38.33%` intact, and `40.67%` muted-only). When a base model *already* contains the target skill distributed across its pretrained experts, repacking into a subset of slots fights the existing representation instead of helping.

---

## 3. Developmental Lock-In & Early MoE Splitting (Tracks 1 & 7)

If post-training structural edits struggle on mature models, when do circuits actually form and harden?

### 3.1 Circuits Lock In Before the Skill Exists (`45M TinyGPT`)

Tracking induction-head slots across `45M TinyGPT` (`8L / 8H`) pretraining revealed a sharp developmental critical period:

- **Pre-emergence slot commitment:** Induction-head slots lock in by **step `250` (`<2.5%` of training)** with Jaccard stability $J = 0.67\text{–}0.88$, even though measured induction accuracy is still **`0.0%` through step `1,000`** and linear interpolation barriers remain positive (`+0.78` to `+3.03` nats).
- **Not a learning-rate warmup artifact:** A $2\times 2$ separation (`seed=301`) extending LR warmup $4\times$ (`500 → 2,000` steps) did **not** reopen Layer 0's critical window (`warmup=2,000` preserves `L0H1` at $r = +0.863$). Only an early data-distribution shock during steps `0–250` flipped `L0H1 → L0H3` ($r = -0.234$), while multi-layer induction circuits broke orthogonal Procrustes alignment under any `0–250` perturbation.

### 3.2 Early Expert Splitting (`185M TinyMoE`, 2 Seeds)

Translating that critical-period finding to sparse MoEs (`185M TinyMoE`, `8L / 16E top-2`, 2 seeds) paid off immediately:

- Splitting experts $4 \to 8 \to 16$ **inside** the early plastic window (steps `500` and `1,500`) yielded **$13\times\text{–}19\times$ greater daughter weight divergence** ($\text{cos\_dist} = 0.86 / 0.63$) than splitting late (steps `5,000` and `6,500`, $\text{cos\_dist} = 0.066 / 0.033$).
- Early-split models matched cold-start `16E` within `<0.5%` validation perplexity (`34.06` vs. `33.92`), edged cold-start on Code (`5.84` vs. `5.87`) and `WikiText-2` (`200.8` vs. `206.7`), and built **25% free cold-expert eviction headroom** ($1.019\times$ PPL hit on 25% cold muting vs. $1.245\times$ for cold-start `16E`).

---

## 4. Frozen-Core Skill Cartridges on Unseen Skills (Track 8)

Track 3B failed on `OLMoE` partly because `OLMoE` already knew Python and grade-school math. Track 8 tested the opposite regime: start from a `100%` English `185M TinyMoE` base (`step_5000`, `seed=501`, `82M` Phase-1 tokens, Spanish PPL `533.67`, Python PPL `115.52`, French PPL `454.93`), evict the `4` coldest English experts per layer (`+0.0158` nats), freeze **100% of the English core bit-for-bit** (`0.0` exact Frobenius drift on `wte`, `attn`, `ln`, `12` core experts, and `12` core router rows), and train `4` blank-slate (`W_down = 0`, orthogonal `W_gate_up`) experts (`37.77M` trainable params) on a `50/50` English + Target stream.

![Figure 1: Track 8 single-skill Pareto frontier (frozen-core MoE cartridges vs. matched-compute and parameter-matched LoRA) and multi-skill routing heatmaps.](/images/theseus-modular-moe-cartridges/track8_fig1_pareto_and_routing_heatmaps.png)

### 4.1 Single-Skill Comparison Against Parameter-Matched LoRA

| Method (Track) | Trainable Params | Core Drift | Spanish PPL (`BPB`) | Python PPL (`BPB`) | Python Induction | Wall Time |
|---|---:|---|---:|---:|---:|---:|
| *Base `step_5000` (100% English)* | — | — | *`533.67` (`3.051`)* | *`115.52` (`2.972`)* | *`25.98%`* | — |
| `static_16` (Full continual) | `185.20M` | Unfrozen | `11.23` (`1.175`) | `5.54` (`1.071`) | `37.24%` | `908–953s` |
| `co_adaptive_neurogenesis` (`0.2x` core) | `185.20M` | Unfrozen | `12.82` (`1.239`) | `6.16` (`1.138`) | `35.74%` | `945–986s` |
| `lora_matched` (`r=32` attn + `r=8` 16E) | `4.52M` | `wte=0`, `core!=0` | `28.20` (`1.622`) | `9.73` (`1.424`) | **`44.14%`** | `1146s` |
| `lora_param_matched` (`r=88` 16E FFN) | `37.55M` | `wte=0`, `core!=0` | `21.16` (`1.483`) | `8.74` (`1.356`) | `34.64%` | `1033–1036s` |
| **`frozen_core_packing` (`4` MoE experts, T8)** | `37.77M` | **`0.0` exact** | **`18.49` (`1.417`)** | **`8.43` (`1.334`)** | `31.90%` | **`803–847s`** |
| **`unified_coupled` (`4E + 2` gated heads, T9)** | `39.86M` | **`0.0` exact** | **`18.28` (`1.412`)** | **`8.26` (`1.321`)** | `34.44%` | `941–946s` |
| **`unified_unrouted` (`4E + 2` always-on heads, T9)** | `39.86M` | **`0.0` exact** | **`18.07` (`1.406`)** | `8.33` (`1.326`) | **`37.89%`** | `882–884s` |

Three sharp results emerge from this table:

1. **Dedicated full-rank slots beat parameter-matched FFN LoRA:** With identical LR schedules and almost identical parameter counts (`37.77M` vs. `37.55M`), `frozen_core_packing` beat `r=88` FFN LoRA by **`-12.6%` on Spanish** (`18.49` vs. `21.16`) and **`-3.5%` on Python** (`8.43` vs. `8.74`), while training **`18%–22%` faster** (`803–847s` vs. `1033–1036s`) and training a French cartridge to `19.14` PPL in `797s`.
2. **Core freezing is causally necessary for transplanting:** Unfreezing the core even gently at `0.2x` LR (`co_adaptive_neurogenesis`) leaked `77%–91%` of the skill into the core (traffic-normalized causal density dropped from `5.13` to `2.97` nats/mass on Spanish and `4.74` to `1.06` nats/mass on Python) and completely broke cross-twin transplanting even after layerwise orthogonal Procrustes alignment (`410–438` PPL).
3. **Zero-training composition works where additive LoRA merges collapse:** Snapping independently trained Spanish and Python cartridges onto the frozen English core (`20E = 12 En + 4 Es + 4 Py`, constant `top-2` active MoE FLOPs) achieved **zero-shot `EN 62.29 / ES 18.85 / PY 9.09`** (and **`EN 61.48 / WT-2 248.4 / ES 19.26 / PY 8.73`** with just 3 unlabeled global router bias scalars). Naive additive LoRA averaging collapsed at both ranks (`82–177` Spanish, `23–32` Python), and all four random-cartridge controls degraded `WikiText-2` (`273.2–314.7` vs. base `265.9`), confirming genuine skill composition.

![Figure 2: Track 8 zero-training multi-skill composition (Hybrid MoE vs. additive LoRA merges and random-cartridge controls) and 4-skill scaling exposing the Spanish-French collision.](/images/theseus-modular-moe-cartridges/track8_fig2_multiskill_composition_and_scaling.png)

---

## 5. The Algorithmic-Copying Wall & Router-Gated Attention Cartridges (Track 9)

Track 8 also uncovered an important failure mode of FFN-only cartridges. On synthetic `[BOS + A + A]` token-copying (**Induction**), `lora_matched` (`4.52M` total, with `r=32` attention LoRA) scored **`44.14%`**, beating full-parameter `static_16` (`37.24%`) and crushing FFN-only `frozen_core_packing` (`31.90%`). Scaling LoRA $8.3\times$ larger on FFNs while freezing attention (`lora_param_matched`) *dropped* Python Induction from `44.14%` down to `34.64%`. Unseen vocabulary/syntax lives primarily in MoE FFNs, while algorithmic copying lives in attention heads.

Track 9 tested a **Unified Skill Cartridge**: `[4 Packed MoE Experts + 2 Zero-Shock Parallel Attention Heads]` (`+2.10M` params, initialized with $W_O = 0$ for exact zero birth shock). Crucially, we compared always-on cartridge heads (`unified_unrouted`, $g_c = 1$) against **router-gated heads** (`unified_coupled`) that reuse the MoE router's own domain probability with zero extra routing parameters:

$$x_{\text{core}} = x + \text{Attn}_{\text{core}}(\text{LN}_1(x)), \qquad p_{\text{moe}}(x_t) = \text{softmax}\big(W_{\text{gate}} \text{LN}_2(x_{\text{core}, t}) + b_{\text{gate}}\big)$$

$$g_c(x_t) = \sum_{e \in \mathcal{S}_c} p_{\text{moe}}(e \mid x_t), \qquad x_{\text{mid}, t} = x_{\text{core}, t} + \sum_{c} g_c(x_t)\, \text{Attn}_c(\text{LN}_1(x))_t$$

![Figure 3: Track 9 unified cartridges single-skill performance and the 2x2 causal dissection separating expert domain PPL from attention-head Induction copying.](/images/theseus-modular-moe-cartridges/track9_fig1_unified_cartridges_and_dissection.png)

### 5.1 A Textbook 2x2 Causal Double Dissociation

Independently muting either the `4` packed experts (while keeping `g_cart` intact so the `2` heads still fire) or the `2` cartridge attention heads on the trained `unified_coupled` Python specialist produced an unusually clean separation:

| Ablation Condition (`unified_coupled` Python) | English PPL | Python PPL (`BPB`) | Induction Acc | Mechanistic Verdict |
|---|---:|---:|---:|---|
| **(a) Intact (`4E + 2H`)** | `61.10` | **`8.26` (`1.321`)** | **`34.44%`** | Full unified cartridge |
| **(b) Mute ONLY 4 Experts (`2H` on)** | `64.13` | **`120.27` (`2.997`)** | **`33.53%`** | **100% of Python PPL lost; 90.4% of Induction gain survives** |
| **(c) Mute ONLY 2 Heads (`4E` on)** | `66.22` | `20.23` (`1.882`) | **`27.15%`** | **77.2% of Induction gain lost; experts keep 83% log-PPL** |
| **(d) Mute BOTH (`Base 12E`)** | `66.00` | `120.14` (`2.996`) | `25.00%` | Exact revert to 12-core evicted base |

### 5.2 Why Head Gating Is Mandatory for Stacking

As single-skill specialists, `unified_unrouted` slightly beat `unified_coupled` on Induction (`37.89%` vs. `34.44%`) because OOD random-token `[BOS+A+A]` sequences only opened the Python domain gate to `g_py = 0.277`. **The moment we stacked Spanish + Python zero-shot (`20E + 12H`), the ranking inverted dramatically:**

- **`unified_unrouted` (`g = 1.0` always on)** suffered severe cross-skill attention interference: Python PPL degraded from **`8.33 → 12.41` (`+49%` hit)**, English worsened to `63.73`, and Spanish slipped to `20.00`.
- **`unified_coupled` (router-gated heads)** avoided the collision completely — hitting **`EN 61.49`, `WT-2 251.4`, `ES 18.78`, `PY 9.04`, `IND 31.12%`** zero-shot, beating Track 8's FFN-only zero-shot `20E` hybrid (`62.29 / 255.1 / 18.85 / 9.09 / 30.53%`) on every single domain. In `16E + 12H`, the Spanish head gate automatically dropped $2.56\times$ on Python (`0.502 → 0.196`) while the Python gate dropped $2.87\times$ on Spanish (`0.454 → 0.158`).

![Figure 4: Track 9 zero-training hybrid composition showing the +49% Python collision under unrouted heads versus clean isolation under router-coupled head gates.](/images/theseus-modular-moe-cartridges/track9_fig2_hybrid_composition_and_head_gates.png)

---

## 6. Sibling-Skill Collision & 2-Level Hierarchical Routing (Track 10)

Orthogonal domains (`English + Spanish + Python`) snapped together almost for free. Adding **French** (`19.14` PPL alone) next to Spanish (`18.49`) exposed the fundamental boundary of zero-shot modular routing: because Spanish and French were each trained binary ("Target vs. English") without ever seeing each other, a flat `24E` router cross-routed **`31.0%` of Spanish into French** and **`26.2%` of French into Spanish**, degrading both (`ES 39.09`, `FR 32.48`). Four global scalar biases could only trade Spanish against French (`ES 28.00 / FR 40.65`), and zero-grad cosine-centroid routers failed catastrophically (`562–1005` PPL) because early-layer punctuation/cognate states misrouted core English tokens.

Track 10 tested a **2-Level Cartridge Switchboard**: every cartridge $c$ owns a private local 4-way router $q^{(c)}(e \mid h)$ while a top-level Switchboard $P_{\text{sw}}(c \mid h)$ dispatches among cartridges:

$$P_{\text{hier}}(c, e \mid h) = P_{\text{sw}}(c \mid h) \cdot q^{(c)}(e \mid h), \qquad \sum_{c=0}^{M-1}\sum_{e \in \mathcal{E}_c} P_{\text{hier}}(c, e \mid h) = 1$$

| Multi-Skill Model (All `top-2` Active MoE FLOPs) | Extra Calibration | EN PPL | WT-2 PPL | ES PPL | PY PPL | FR PPL |
|---|---|---:|---:|---:|---:|---:|
| *Base `step_5000` (`16E`, 100% English)* | — | *`64.99`* | *`265.9`* | *`533.67`* | *`115.52`* | *`454.93`* |
| T8 Flat `24E` Zero-Shot (`En+Es+Py+Fr`) | `0` | `63.84` | `263.7` | `39.09` | `9.54` | `32.48` |
| T8 Flat `24E` + 4-Scalar Bias | `4` scalars (`0` grad) | `62.24` | `254.3` | `28.00` | `9.04` | `40.65` |
| T10A(b) Cosine-Centroid Switchboard (`base+top1`) | `2 KB/cart` (`0` grad) | `562.3` | `1575` | `886.6` | `286.7` | `701.6` |
| **T10A(c) `24E` 2-Level Switchboard (`sw_fit_joint`)** | `16.4K` (`250` st, `42s`) | `65.15` | `264.3` | **`24.08`** | **`8.96`** | **`27.83`** |
| T10A(c) `24E` Switchboard (`top2_cart_adaptive`) | `16.4K` (`250` st, `42s`) | `64.76` | `251.4` | `26.12` | `9.34` | `27.72` |
| **T10B Native `20E` Hierarchical (`En+Es+Fr`)** | `8.2K` (`150` st, `25s`) | `63.58` | `258.6` | **`22.39`** | — | **`22.67`** |

Training native hierarchical cartridges from birth cut zero-shot English leakage nearly in half (`15.2% → 8.4%`), and a **`25s` `8,208`-parameter Switchboard polish** (with all 20 experts and all 20 private local routers frozen at `0.0` drift) snapped `Spanish / French` from **`37.91 / 31.33 → 22.39 / 22.67`**.

![Figure 5: Track 10 comparison of flat zero-shot routing, cosine-centroid failure, 16K Switchboard calibration on 24E, and 8.2K native hierarchical cartridges on 20E.](/images/theseus-modular-moe-cartridges/track10_hierarchical_routing_comparison.png)

> **Important Follow-Up Update:** Track 10 explicitly flagged a missing baseline control: *what happens if you spend the exact same 250 gradient steps calibrating the flat `24E` router instead of a 2-level Switchboard?* We ran that control immediately afterward (Move #2A in [the MoE × Quantization Bridge post](/posts/zero-byte-moe-router-recalibration-and-muon-quant/)), and **the flat router won cleanly** (`flat_lora_r3` at `12.9K` params beat Track 10A-c's `16.4K` Switchboard across all four domains, and freezing the 12 English rows in `flat_spec12_router` cut 3-specialist KLD by `-45.8%`). Track 10's 2-level hierarchy remains valuable for zero-shot isolation (`8.4%` English leak), not for superior post-calibration accuracy.

---

## 7. Claim Ledger & Honest Caveats

| Finding | Primary Evidence / Effect Size | Replicates (`n`) | Honest Status |
|---|---|---:|---|
| Whole-head abliteration loses to Rank-1 (`Qwen2.5-1.5B`) | `0.685` vs. `0.0181` KLD (`38x`), `4%` vs. `70%` GSM8K | 4 CV folds | **Falsified cleanly** |
| Standalone MoE pruning loses to INT4 (`OLMoE-1B-7B`) | INT4 `32.0%` vs. BF16-50% `24.5%` GSM8K ($p=0.040$) | 200 GSM8K / 164 HE | **Falsified cleanly** |
| Post-training expert packing vs. LoRA on known skills (`OLMoE`) | Code `37.77%` vs. `38.48%`; Math `34.0%` vs. `37.7%` | 421 Code / 300 Math | **Falsified cleanly** |
| `<2.5%` circuit lock-in independent of LR warmup (`45M`) | `w=2000` keeps `L0H1` ($r=+0.863$); `0–250` flips ($r=-0.234$) | $n=3$ + $2\times 2$ | **Replicated / Solid** |
| Early MoE splitting gives `13x–19x` divergence & 25% headroom | `cos_dist 0.86/0.63` vs. `0.066/0.033`; `1.019x` vs. `1.245x` mute | $n=2$ seeds | **Replicated / Solid** |
| Core freezing is required for MoE cartridge transplanting (`185M`) | `co_adapt` swap fails (`410–438`); `1.73x–4.47x` causal density | $n=1$ (`seed=501`) | **Strong causal mechanism** |
| Unrouted parallel heads collide on stacking (`+49%` PY PPL) | `12.41` unrouted vs. `9.04` router-gated (`20E+12H`) | $n=1$ (`seed=501`) | **Large effect (`185M`)** |
| Track 9 `2x2` expert-PPL vs. head-Induction causal split | MuteExp `8.26→120.3`, Ind `34.4→33.5%`; MuteHds Ind `→27.2%` | $n=1$ (`seed=501`) | **Strong causal mechanism** |
| `frozen_core_packing` vs. `r=88` LoRA (`185M`) | Spanish `-12.6%` (`18.49` vs. `21.16`); Python `-3.5%` (`8.43` vs. `8.74`) | $n=1$ (`seed=501`) | **Single-seed (no `r=88` LR sweep)** |
| Track 10A-c `16K` Switchboard vs. flat-router gradient fit | **Superceded by Move #2A:** flat `r=3` (`12.9K`) beats 10A-c `4/4` | $n=1$ (`seed=501`) | **Falsified on accuracy; isolation holds** |

> **Honest Caveats:**
> 1. **Scale & undertraining (`185M`, `82M` Phase-1 tokens):** Tracks 8–10 run on a single seed (`seed=501`) of an undertrained `185M` MoE (`WT-2 = 265.9`, `seq_len = 256`) with `50%` English replay. On a converged trillion-token MoE, `16%–24%` English routing leakage into domain experts could cause English regression rather than a free capacity bonus.
> 2. **Track 9 attention compute & KV-cache cost:** Router-gated parallel attention executes every cartridge's `Q/K/V/O` on 100% of tokens and multiplies outputs by $g_c$, so attention FLOPs and KV-cache grow linearly as `8 + 2M` (`+50%` attention FLOPs in `20E + 12H`). A SwitchHead-style V/O-only cartridge sharing frozen Q/K would eliminate the extra KV-cache growth.
> 3. **Evaluation scope:** Tracks 8–10 evaluate PPL/BPB and synthetic `[BOS+A+A]` Induction (`1,536` predicted tokens), not downstream BLEU/chrF or Pass@1, and compared against naive additive LoRA averaging rather than token-routed LoRA libraries.

---

## 8. Prior Work & Attribution

Project Theseus was built from scratch on a home rig, and several of its modular MoE mechanisms converge with active 2022–2025 literature that deserves direct credit:

- **Frozen-core modular MoE experts (Track 8):** Closely aligned with **FlexOlmo** (Shi et al., AI2, Jul 2025 — independently trained domain experts composed on a frozen anchor MoE up to 37B), **Branch-Train-MiX / BTX** (Sukhbaatar et al., COLM 2024), **DEMix** (Gururangan et al., NAACL 2022), and **Lifelong-MoE** (Chen et al., ICML 2023).
- **Routed attention heads (Track 9):** Related to **SwitchHead** (Csordás et al., NeurIPS 2024, which solves KV-cache scaling by routing V/O projections while sharing Q/K), **MoA** (Zhang et al., 2022), and **MoH** (Jin et al., 2024).
- **Multi-skill adapter routing (Tracks 8 & 10):** Modern multi-skill LoRA composition relies on token-routed adapter libraries such as **MoLE** (Wu et al., ICLR 2024), **PHATGOOSE** (Muqeeth et al., 2024), and **Arrow** (Ostapenko et al., 2024) rather than static additive LoRA merging.

All code, `131` passing unit tests, full Track 1–10 reports, and high-resolution figures are public at [github.com/thisis-Blake/Theseus](https://github.com/thisis-Blake/Theseus).
