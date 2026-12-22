---
title: "Mapping the Baldwin Effect: When Lifetime Learning Helps Evolution vs. Hides the Genes"
subtitle: "Five pre-registered evolutionary tabular Q-learning studies pinpointing the exact phase boundary between Baldwinian rescue, genetic hiding, mutation gap width, and the death-penalty trap."
pubDate: 2026-11-26T17:30:00Z
category: "Evolutionary RL"
tags: ["Evolutionary-RL", "Baldwin-Effect", "Reinforcement-Learning", "Reproducibility"]
heroImage: "/images/mapping-the-baldwin-effect/map.png"
heroAlt: "The Baldwin Map across table sizes and lifetime attempts showing where lifetime learning rescues stalled evolution versus where pure evolution already succeeds."
repoUrl: "https://github.com/thisis-Blake/baldwin-effect"
repoLabel: "thisis-Blake/baldwin-effect"
featured: true
featuredOrder: 3
draft: false
verdict: "Five pre-registered studies (1,000+ seeds) map the sharp phase boundary between Baldwinian rescue (40/40 vs. 0–2/40 seeds) and genetic hiding (-0.097 to -0.71 born-correct share), verified with 0/833 ordering violations."
hardwareNote: "Hardware: multi-core workstation CPU ensembles (20-seed and 40-seed batches up to 100 generations, >1,000 seeds total)."
abstract: "Textbook accounts of the Baldwin effect argue that lifetime learning smooths fitness landscapes and accelerates genetic assimilation. Across five sequential, pre-registered studies in evolutionary tabular Q-learning, we map where that actually happens — and where it fails. In single-episode instant-death mazes, learning gives zero assimilation speedup. Mapping table size against lifetime attempts reveals a sharp phase boundary: learning rescues stalled evolution (40/40 vs 0–2/40 seeds) when attempts meet table complexity, yet excess attempts or forgiving death rules cause genetic hiding (-0.097 to -0.71 born-correct share). Mutation-scale and learning-rate sweeps confirm the underlying mechanism: single-death preference flipping fails when prior gaps exceed the Q-update step or fall below the -1 death penalty floor."
tldr:
  - "Study 1 (Core 20-seed): With 1 episode/life under instant death, Baldwinian learners (D) show zero inborn assimilation speedup over non-learners (B) (Wilcoxon p = 0.23–0.91), and effort costs almost never hit parents (3–28 of 7,600 slots)."
  - "Studies 2 & 3 (40-seed Baldwin Map): Where innate evolution stalls (2/40 seeds at colours 9, 0/40 at colours 15), Baldwinian learning rises in 40/40 seeds across all 15 cells with attempts >= states — while excess attempts or non-fatal penalties hide poor genes (-0.097 to -0.71 born-correct share)."
  - "Pre-registered analytical target-share forecast (g) held with 0/833 ordering violations, while uncovering a 50–55% generation-1 shortfall whenever one death cannot flip a newborn's prior gap."
  - "Study 4 (Hardness batch, 640 seeds): Shrinking mutation sigma 10x (0.005) restores 96–102% of forecast finishers and lifts hard cells to 38/40 risen seeds; widening sigma 10x (0.5) collapses finishers to <=1.1% via wide gaps (gen 1) and values trapped below the -1 death floor (gen 2+)."
  - "Study 5 (Learning-rate sweep): Setting alpha = 1.0 matches small mutation (93–101% forecast, 38/40 and 36/40 risen seeds), while alpha = 0.01 collapses finishers below 1%, cleanly separating gap width from the -1 floor."
---

## 1. The Question: Speedup, Rescue, or Genetic Hiding?

The **Baldwin effect** describes a classic two-stage interaction between lifetime learning and Darwinian evolution: first, plastic learners discover good behaviors during life and survive where purely innate agents fail; second, over generations, selection replaces costly or slow lifetime learning with faster innate priors (**genetic assimilation**).

But lifetime learning also has a darker flip side: **genetic hiding** (the sheltering effect). If an agent can reliably patch over a mediocre innate prior during its lifetime, selection pressure on the underlying genes weakens — potentially *slowing* assimilation rather than helping it.

Across **five pre-registered study batches** comparing purely innate evolution (`B`, no learning), fresh-prior learners (`C`), Baldwinian learners with inherited Q-table priors (`D` and effort-cost `Dcost`), and Lamarckian inheritance (`L`), we mapped exactly when lifetime learning does nothing, when it rescues stalled evolution, and when it hides the genes.

---

## 2. Study 1: Why Naive Instant-Death Setups Show Zero Speedup

In the baseline 20-seed maze sweep (`0` to `9` turn colours, `2` to `10` table states, `1` learning episode per life, instant death on any wrong move), the headline result is a clean negative:

| Turn Colours | States | `B` (gens to 95% $F_g$) | `D` (gens to 95% $F_g$) | Paired `D − B` (95% CI) | Wilcoxon $p$ |
| --- | ---: | ---: | ---: | --- | ---: |
| `0` (1,000 cells) | `2` | `7.4` | `8.05` | `+0.65 (−0.70, +2.00)` | `0.39` |
| `1` | `2` | `9.6` | `9.05` | `−0.55 (−2.10, +0.85)` | `0.58` |
| `3` | `4` | `12.6` | `12.7` | `+0.10 (−1.15, +1.45)` | `0.88` |
| `5` | `6` | `13.8` | `13.1` | `−0.75 (−1.95, +0.45)` | `0.23` |
| `9` | `10` | `15.2` | `14.8` | `−0.40 (−2.40, +1.25)` | `0.91` |

Two structural bugs in standard toy setups explain the null:

1. **Fatal updates die with the agent:** With a single episode per life and instant death, a wrong move earns `−1`, triggers one terminal Q-update, and ends the agent's life immediately. Only Lamarckian `L` copies that update into offspring; Baldwinian `D` never gets a second attempt to profit from it.
2. **Effort costs miss the parents:** Adding explicit learning effort penalties ($\kappa \in \{0.03, 0.1, 0.3\}$) left the phenotypic plateau unchanged (`157–159`) because only unlucky early-dying agents paid them (`mean return 13.5` vs selection cutoff `169–271`). Across all 20 seeds after generation 0, only **`3–28` payers out of `7,600` parent slots** ever reproduced.

---

## 3. Studies 2 & 3: The Baldwin Map — Rescue vs. Genetic Hiding

Once agents get **multiple lifetime attempts** (keeping their learned Q-table across attempts on a shared maze) and selection evaluates **finishing-only fitness** (number of attempts reaching the exit), a crisp 2D phase diagram emerges across `colours ∈ {0, 1, 3, 5, 9, 15}` (`2×2` to `16×3` tables) and `attempts ∈ {1, 2, 4, 8, 16}` (`40` seeds, `100` generations):

![The Baldwin Map across attempts and table size](/images/mapping-the-baldwin-effect/map.png)

- **Baldwinian Rescue:** Down the `B` (innate-only) column, seeds that ever rise collapse from `40/40` (`colours 0–3`) to `27/40` (`colours 5`), `2/40` (`colours 9`), and **`0/40`** (`colours 15`). Meanwhile, Baldwinian `D` rises in **`40/40` seeds in all 15 cells where `attempts >= states`**, and already outperforms `B` at `colours 9, 2 attempts` (`6` vs `2` seeds, `D − B = +0.086`, 95% CI `[+0.021, +0.172]`).
- **Exact Control Sanity Check:** At `1` attempt per life, `D` equals `B` in every row (`D − B ∈ [−0.003, +0.005]`).
- **Genetic Hiding:** Once a population can solve the maze, giving learners *extra* attempts or switching from instant death to a forgiving non-fatal `penalty` rule measurably **lowers the innate born-correct share**:
  - `D` at `16` attempts minus `D` at `1` attempt: **`−0.097`** (`[−0.116, −0.080]`) under instant death and **`−0.263`** under the penalty rule.
  - Non-fatal `penalty` minus `instant` death: **`−0.52`, `−0.71`, and `−0.69`** at `1`, `4`, and `16` attempts.

![Genetic hiding under extra attempts and non-fatal death rules](/images/mapping-the-baldwin-effect/hiding.png)

### The Analytical Target-Share Forecast — And Where It Cracked

Before the 40-seed map finished, we recorded an analytical prediction **(g)** for the fraction of newborns expected to finish within $k$ attempts under single-death preference flipping. Every ordering check held (**`0 / 833`** violations; all 36 high-band run sets hit `40/40` risen seeds while the low band topped out at `2/40`).

Yet generation-1 inspection caught a revealing discrepancy: `D` with $\ge 2$ attempts delivered only **`55%`** of the forecast finishers at `colours 9, 8 attempts` (`352` vs `639`) and **`50%`** at `colours 15, 16 attempts` (`839` vs `1,671`). Why? Because newborn prior gaps (`~0.05`) vs. a single terminal Q-update (`~0.09` toward `−1`) meant **one death did not always flip a wrong action below the right one**.

---

## 4. Study 4: The Hardness Batch (`0.1×` and `10×` Mutation Scale)

To test that mechanism causally, Study 4 varied newborn prior mutation size $\sigma \in \{0.005, 0.05, 0.5\}$ across `640` seeds on the 8 boundary cells (`colours 9` and `15`, `attempts 2–16`). All six parts of pre-registered predictions **(h)** and **(i)** held:

| Condition (`colours, attempts`) | Seeds Risen (`σ = 0.005 / 0.05 / 0.5`) | Gen-1 Finishers (`0.005 / 0.05 / 0.5`) | Analytical Forecast |
| --- | :---: | :---: | ---: |
| `9, 4` | **`38`** / `28` / `4` | `16` / `11` / `0` | `17.8` |
| `9, 8` | **`40`** / `40` / `14` | **`613`** / `352` / `7` | `639` |
| `9, 16` | **`40`** / `40` / `40` | **`3,762`** / `3,258` / `35` | `3,743` |
| `15, 8` | **`38`** / `16` / `0` | `16` / `14` / `0` | `15` |
| `15, 16` | **`40`** / `40` / **`3`** | **`1,706`** / `839` / **`1`** | `1,671` |

![Mutation-size hardness target-share verification](/images/mapping-the-baldwin-effect/hardness_target_share.png)

- **At `σ = 0.005` (narrow prior gaps):** Generation-1 finishers snap directly onto **`96%–102%`** of the analytical forecast (`613`, `3,762`, `1,706`), rescuing `colours 9, 4 attempts` (`28 → 38/40`) and `colours 15, 8 attempts` (`16 → 38/40`) — with **zero weakening** of late innate assimilation (`0.865` vs `0.874` at `10×3`; `0.793` vs `0.792` at `16×3`).
- **At `σ = 0.5` (wide gaps + the `−1` death-penalty trap):** Generation-1 finishers collapse to **`0.06%–1.1%`** of forecast. Recovering the exact colour-to-turn map across all `960` seeds predicts **`99.8%`** of generation-1 scores and separates two failure modes:
  - **Generation 1** is dominated by **wide prior gaps** (`65%–82%` of excess failures).
  - **Generations 2–99** accumulate values **trapped below the `−1` terminal penalty** (`20%` of values `< −1` by gens 2–10; `38%` by gens 11–99). Once $Q(\text{correct}) < -1$, dying on a wrong action pulls $Q(\text{wrong})$ *toward* `−1`, so it can **never** drop below $Q(\text{correct})$ under any learning rate $\alpha < 1$.

---

## 5. Study 5: Learning-Rate Sweep Separates Gap Width from the `−1` Floor

A higher learning rate $\alpha$ crosses wider prior gaps in one death, but cannot rescue a value trapped below `−1`. Study 5 tested $\alpha = 1.0$ and $\alpha = 0.01$ across the same 8 boundary cells; both pre-registered predictions **(k)** and **(l)** passed every check:

![Learning-rate sweep target-share verification](/images/mapping-the-baldwin-effect/lr_target_share.png)

- **`α = 1.0`:** Recovers **`93%–101%`** of the analytical generation-1 forecast (`595`, `3,758`, `1,683`), lifting `colours 9, 4 attempts` to **`38/40`** and `colours 15, 8 attempts` to **`36/40`** — landing within `2` risen seeds of `σ = 0.005` across all 8 cells.
- **`α = 0.01`:** Collapses generation-1 finishers under **`1%`** (`5`, `27`, `1`), dropping `colours 9, 8 attempts` to `10/40` and `colours 15, 16 attempts` to `2/40` — within `4` risen seeds of `σ = 0.5` across all 8 cells.

---

## 6. Claim Ledger

| Finding | Status | Key Evidence |
| --- | --- | --- |
| Single-episode instant-death mazes show Baldwin assimilation speedup | **Falsified** | `Wilcoxon p = 0.23–0.91` across `colours 0–9`; effort costs hit only `3–28 / 7,600` parents. |
| Multi-attempt learning rescues stalled evolution when `attempts >= states` | **Confirmed (40 seeds)** | `40/40` risen seeds in all 15 cells where `attempts >= states`, vs `2/40` and `0/40` for `B`. |
| Excess attempts or non-fatal `penalty` death cause genetic hiding | **Confirmed (40 seeds)** | Born-correct share drops `−0.097` (`16` vs `1` attempt), `−0.263` under penalty, `−0.52` to `−0.71` penalty vs instant. |
| Prior gap width vs Q-step size governs generation-1 rescue | **Confirmed (causally)** | Both `σ = 0.005` (`96–102%`) and `α = 1.0` (`93–101%`) snap onto the exact analytical forecast; `σ = 0.5` and `α = 0.01` collapse `<1.1%`. |
| Values below the `−1` terminal penalty trap late learners | **Confirmed** | Exact map recovery predicts `99.8%` of gen-1 scores; `38%` of values fall below `−1` by gens 11–99 at `σ = 0.5`. |

All five study reports, 35 publication figures, and declarative YAML configurations are public at [thisis-Blake/baldwin-effect](https://github.com/thisis-Blake/baldwin-effect).
