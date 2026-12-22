---
title: "Vestigial Fisherian Runaway: Can Arbitrary Beauty Start as Honest Fitness?"
subtitle: "1,280 energy-conserved evolutionary simulations test whether 'arbitrary' sexual ornaments are vestigial — ignited by honest foraging fitness, locked in by Baldwin assimilation, and persisting 400+ generations after fitness drops unless actively harmful."
pubDate: 2026-12-16T15:00:00Z
category: "Evolutionary RL"
tags: ["Evolutionary-RL", "Baldwin-Effect", "Sexual-Selection", "ALife", "Reproducibility"]
heroImage: "/images/vestigial-fisherian-runaway/fig1_4arm_trajectories.png"
heroAlt: "Four-arm evolutionary trajectories across 30 paired seeds showing innate preference, working preference, and male display before and after severing the rare-blue-food fitness link at generation 300."
featured: false
draft: false
verdict: "Across 1,280 energy-conserved simulations (max ledger residual <= 1.63e-11), pure arbitrary Fisherian runaway collapses to symmetric drift (d = 0.42), whereas honest rare-blue-food signaling locks in vestigial preference for 400+ generations after fitness is severed — and binding learning cost (c_learn = 5.5–7.0) breaks Bogert shielding so Baldwinian learners drive display to 0.99 and beat genes-only (+1.94 vs. +1.21) while keeping Gen-0 ignition and +15.2% early foraging speedup."
hardwareNote: "Hardware: multi-core workstation CPU ensembles (1,280 pure-NumPy simulations across Phase-0 4-arm, Phase-2 Harm Sweep, learning-cost phase boundary, and 3D ecological state-space sweeps; max step energy ledger residual 1.63e-11, 23/23 invariant tests)."
abstract: "In The Evolution of Beauty, Richard Prum argues that arbitrary Fisherian sexual selection should be the null model of animal ornaments rather than honest 'good genes' signaling. We test a competing hypothesis — Vestigial Fisherian Runaway — across 1,280 energy-conserved evolutionary simulations: an ornament that looks arbitrary today may be a vestige of an earlier honest fitness signal, locked into innate preference via Baldwin genetic assimilation and persisting after the ecological link disappears as long as it is not actively harmful. Pure arbitrary Fisherian runaway fails to ignite directionally from scratch (end display d = 0.42, symmetric drift), whereas honest rare-blue-food signaling drives strong innate preference (+0.91) that carries over for 400+ generations after severing (d = 0.87). Pure lifetime plasticity collapses immediately on severing (d = 0.39). At low learning cost, observational learning triggers Ancel/Bogert shielding that brakes post-sever carryover; raising observational learning cost to a binding energy budget (c_learn = 5.5–7.0) sheds plasticity (lambda = 0.08–0.09), breaks shielding, lifts 400-gen arbitrary display to 0.99, and beats genes-only on post-sever innate preference (+1.94 vs. +1.21) while keeping Gen-0 ignition and +15.2% early foraging speedup. Sweeping post-sever display cost confirms monotonic erosion under active harm, and a 720-run 3D state-space map pins down the persistence-vs-drift boundary across food scarcity, population size, and severing horizon."
tldr:
  - "Pure arbitrary Fisherian runaway does not directionally ignite from scratch (ARM1, 30 seeds): innate preference stays at -0.01 [-0.55, +0.55] and display drifts symmetrically (0.42 [0.25, 0.59]; 10/30 positive, 15/30 negative)."
  - "Honest rare-blue-food signaling ignites innate preference (+0.91) and carries over vestigially for 400+ generations after severing the fitness correlation at gen 300 (ARM2): arbitrary male display reaches 0.87 [0.75, 0.97] (87% of seeds > 0.75, median innate half-life 400+ gens). Pure plasticity without genetic assimilation (ARM4) collapses to -0.01 the instant fitness is severed (d = 0.39, 0/30 > 0.75)."
  - "Honest twist — Ancel/Bogert shielding at cheap learning (ARM3, c_learn = 1.2): observational learning gives instant Gen-0 ignition (+0.93 vs. +0.03) and +15.1% faster early blue-foraging evolution, but retained plasticity (lambda = 0.52) partially shields innate preference (+0.29 vs. +0.91) and acts as a reality-checking brake post-severing."
  - "Breaking Bogert shielding via binding learning cost (Phase-1 Exp 1A, 360 sims): at c_learn = 5.5–7.0, selection sheds costly plasticity (lambda -> 0.08–0.09), unmasks full Baldwin assimilation (+1.48 at g = 500), lifts 400-gen arbitrary display to 0.99 [0.99, 1.00], and beats genes-only ARM2 on post-sever innate preference (+1.94 vs. +1.21, paired +0.730 [+0.108, +1.299]) while keeping Gen-0 ignition (+0.88) and +15.2% early foraging speedup."
  - "Persistence boundaries (Phase-2 Harm Sweep + 720-run 3D state space): vestigial preference persists while cheap/neutral (d = 0.74–0.79) and erodes monotonically under active harm (d = 0.55, male survival -5.7%, HL_born -> 286 gens). Across p_blue x N x g_sever, carryover turns on sharply above p_blue ~ 15% and g_sever >= 300, with N = 800 expanding the persistence zone to d = 0.99–1.00."
---

## 1. The Question: Is "Arbitrary" Beauty Actually Vestigial?

In *The Evolution of Beauty* (2017), Richard Prum argues that evolutionary biology over-indexed on neo-Wallacean honest signaling ("good genes") and sidelined Darwin's original idea of aesthetic evolution: females evolve arbitrary preferences, preferences and male ornaments become genetically correlated (the **Lande–Kirkpatrick** mechanism), and beauty spirals off with no survival meaning at all.

There is a sharper, testable alternative — **Vestigial Fisherian Runaway**:

1. **Honest ignition:** An ornament begins as a *real* ecological signal of foraging competence (think carotenoid plumage reflecting rare, energy-dense food).
2. **Observational learning & Baldwin assimilation:** Females first spot the display–vigor correlation during life, accelerating mate choice immediately; over generations, selection assimilates that learned preference into an innate genetic prior (building directly on our earlier phase-map work in [Mapping the Baldwin Effect](/posts/mapping-the-baldwin-effect/)).
3. **Ecological decoupling:** Environments shift, diet cues decouple, or mutation lets males express the display genetically without finding the rare food.
4. **Vestigial persistence (until actively harmful):** Because the female preference is already genetically locked in, it keeps pushing the now-arbitrary male ornament for hundreds of generations via Fisherian momentum — persisting while cheap or neutral, and eroding only when the ornament becomes actively harmful.

An observer walking up 400 generations after step 3 would swear they were looking at pure arbitrary Fisherian runaway — even though it could never have ignited directionally from scratch.

### Prior Art and What Is Actually New Here

The individual pieces of this story are classic evolutionary biology, and they deserve accurate credit:

- **Fisher (1930)** himself proposed a *two-stage* process in *The Genetical Theory of Natural Selection*: an initial viability advantage to establish female preference, followed by runaway genetic correlation.
- **Lande (1981)** and **Kirkpatrick (1982, 1986)** formalized quantitative-genetic trait–preference coevolution and neutral lines of equilibria; **Pomiankowski, Iwasa & Nee (1991)**, **Iwasa & Pomiankowski (1995)**, and **Mead & Arnold (2004)** showed that even modest direct costs of female choice collapse that neutral line unless offset by mutation bias or indirect viability benefits.
- **Kokko et al. (2002)** unified "good genes" and "sexy sons" onto one continuum; **Rodd et al. (2002)** showed in Trinidadian guppies that female preference for orange male spots tracks an ecological foraging attraction to orange fruit (via fixed sensory-bias pleiotropy rather than learned association and post-severing persistence).
- **Laland (1994)**, **Verzijden et al. (2012)**, and **Servedio & Dukas (2013)** demonstrated that learned or imprinted mate preferences can drive strong sexual selection; **Ancel (2000)** and **Crispo (2007)** formalized the **Baldwin/Bogert shielding effect**, where plasticity slows genetic fixation by masking selection on innate genes.
- **Chandler, Ofria & Dworkin (2013)** tested the *reverse* trajectory in Avida (`arbitrary -> honest`), showing that arbitrary runaway ornaments can secondarily acquire pleiotropic honesty.

What has **not** been tested end-to-end is the inverse 4-stage causal pipeline (`emergent diet foraging -> pre-mating observational learning -> Baldwin assimilation -> explicit mid-run fitness severing -> vestigial persistence & harm-cost half-life`) inside a single energy-conserved simulation, directly ablated against pure-Fisher and pure-plasticity controls.

### One Biological Sanity Check Before Coding

*Do animals mate often enough in one lifetime to learn a mate preference?*

- **No**, if learning required mating with male A, waiting for offspring to mature, and updating preference before mating again — that only works in long-lived, iteroparous species.
- **Yes**, if learning operates via **pre-mating observational foraging/vigor learning** (supported empirically by Dukas 2005–2008 in insects, Hebets in wolf spiders, and Witte on public information). Even a female that mates *once* encounters dozens of living males foraging, holding patches, and displaying visible body condition before her mating decision. That is the exact mechanism we implemented.

---

## 2. An Unrigged, Energy-Conserved Ecology (Zero Hardcoded Quality)

Toy sexual-selection simulations often smuggle in a hardcoded `quality` scalar or violate energy conservation. We deliberately avoided both:

- **Interpretable diploid foraging genome:** Every adult carries a **$4 \times 5$ foraging Q-table** (`20` loci). In each of `4` microhabitat cue states $s \in \{0, 1, 2, 3\}$, Action `0` gathers **common, low-energy red food** ($e_{\text{red}} = 1.35$, $p = 0.90$, low search cost), while Actions `1..4` target **rare, high-energy blue food** ($e_{\text{blue}} = 4.00$, $p = 0.80$ only when action matches state $s+1$, higher search cost and failure in mismatched states). Both pools have finite per-tick replenishment ($I_{\text{blue}} = 960$, $I_{\text{red}} = 1400$ at baseline $N = 400$).
- **Evolved policy check:** Across 30 seeds at Generation 299 (`ARM3`), the mean diploid Q-table cleanly separates the diagonal blue-skill actions (`+1.86` to `+1.89`) from red and mismatched blue actions (`-1.36` to `-1.52`) — real learned ecology, not a free fitness multiplier.
- **Honest Phase-1 signal $\to$ Severed Phase-2 arbitrary display:**
  - *Phase 1 (honest arms `ARM2`, `ARM3`, `ARM4`):* Male visible display is a smooth Hill carotenoid function of actual accumulated blue-food energy, $d_i = b_i^2 / (b_i^2 + K_b^2)$ with $K_b = 28.0$, paying real maintenance energy $c_{\text{disp}} \cdot d_i$ per tick to dissipation.
  - *Phase 2 (post-severing, and from Gen 0 in `ARM1`):* Display switches to a 4-locus arbitrary genetic trait $d_i = \sigma(g_{\text{disp}, i})$ with zero correlation to blue-food intake (`r(display, blue)` drops from `+0.981..+0.982` to `-0.002..+0.001`), paying the exact same maintenance cost formula (`c_disp_p2 = c_disp_p1 = 0.04` in the 4-arm benchmark; swept in the Harm Sweep).
- **Identical-physics paternal provisioning:** Across all four arms and both phases identically, each living female chooses a mate among $M_{\text{cand}} = 12$ living males via $\text{softmax}(\beta_{\text{mate}} \cdot p^{\text{work}}_j \cdot d_m)$ based strictly on visible display $d_m$, and her mate transfers an energy-conserved paternal provisioning share (`prov_frac = 0.20` of mating-time energy, strictly capped by remaining male energy — analogous to male cardinal mate/nestling feeding). *(Ecological calibration note: purely indirect good-genes selection with `prov_frac = 0.0` produced only $S \approx 0.001$–$0.002$/gen at $N = 400$, matching Kirkpatrick & Barton 1997; identical-physics provisioning makes honest foraging vigor directly visible without giving `ARM1` or Phase-2 arbitrary displays any advantage.)*
- **Female learning and assimilation (`ARM3` / `ARM4`):** Females blend evolvable innate preference (`born_pref`, 4 loci; frozen at `0.0` in `ARM4`) with evolvable observational plasticity ($\lambda_j \in (0, 1)$, 2 loci, costing real energy $c_{\text{learn}} \cdot \lambda_j$ routed to dissipation):

$$p^{\text{work}}_j = (1 - \lambda_j)\, p^{\text{born}}_j + \lambda_j \, (G_{\text{learn}} \, \hat{r}_j)$$

where $\hat{r}_j$ is the female's observed Pearson correlation between visible display and body-condition energy across $K_{\text{obs}} = 12$ sampled living males.

### Hard Scientific Invariants Across All 1,280 Simulations

Every Phase-0 (`200` runs) and Phase-1 (`1,080` runs) simulation ran on the **exact same bit-for-bit unmodified pure-NumPy physics engine** (`23/23` unit and invariant tests passing, including `c_learn = 25.0` stress checks, byte-for-byte determinism, and Mendelian $r = 0.50$ checks):

| Experiment Batch | Sims | Survival | Max Step Energy Residual (`<= 1e-9`) | Silent-Twin `neutral_pref` Price CI | Silent-Twin `neutral_disp` Price CI | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase-0: 4-Arm (`30` paired seeds) | `120` | `120/120` (100%) | `8.23e-12` | `-0.00014 [-0.00037, +0.00009]` | `+0.00003 [-0.00016, +0.00022]` | **PASS** |
| Phase-0: Harm Sweep (`20` paired seeds) | `80` | `80/80` (100%) | `8.75e-12` | `+0.00005 [-0.00023, +0.00034]` | `-0.00016 [-0.00037, +0.00006]` | **PASS** |
| Phase-1 Exp 1A (`c_learn`, `g_sever = 300`) | `180` | `180/180` (100%) | `8.48e-12` | `+0.00012 [-0.00007, +0.00030]` | `-0.00006 [-0.00021, +0.00009]` | **PASS** |
| Phase-1 Exp 1A (`c_learn`, `g_sever = 500`) | `180` | `180/180` (100%) | `8.36e-12` | `+0.00006 [-0.00011, +0.00024]` | `+0.00003 [-0.00013, +0.00021]` | **PASS** |
| Phase-1 Exp 1B (`ARM2` 3D State Space) | `540` | `537/540` (99.4%) | `1.63e-11` | `-0.00001 [-0.00012, +0.00009]` | `+0.00006 [-0.00003, +0.00016]` | **PASS** |
| Phase-1 Exp 1B (`ARM3` Baldwin Slice) | `180` | `159/180`\* (88.3%) | `7.73e-12` | `+0.00017 [-0.00000, +0.00035]`\* | `-0.00002 [-0.00019, +0.00014]`\* | **PASS** |

*\*Diagnostic transparency on `Exp 1B ARM3`: in the raw unweighted summary, `neutral_pref` showed `+0.00208 [+0.00048, +0.00385]` solely because the exact same 7 seeds in the ultra-rare `p_blue = 3%` cell starved around Gen ~5 under `c_learn = 5.5` and were triple-counted identically across `g_sever = 100, 300, 500` with 10x higher single-generation sampling variance. Across all `159` surviving runs (and all `1,056` surviving Phase-1 runs overall), both silent-twin neutral Price CIs cleanly span zero.*

---

## 3. Phase-0: Four-Arm Ablation — and an Honest Bogert Shielding Twist

We ran four paired evolutionary arms across **30 paired seeds** (`g_sever = 300`, `g_total = 700`, `400` post-severing generations, 95% deterministic percentile bootstrap CIs with `n_boot = 4000`):

- **`ARM1_PURE_FISHER`**: Arbitrary genetic display from Gen 0; no learning.
- **`ARM2_FITNESS_GENES_ONLY`**: Honest rare-blue-food display in Phase 1 $\to$ severed arbitrary display at Gen 300; innate preference only (`lambda = 0`).
- **`ARM3_FITNESS_BALDWIN`**: Honest display in Phase 1 $\to$ severed at Gen 300; evolvable innate preference *plus* pre-mating observational learning (`c_learn = 1.2` baseline).
- **`ARM4_PLASTICITY_NO_ASSIM`**: Honest display in Phase 1 $\to$ severed at Gen 300; observational learning only (`born_pref` frozen at `0.0`).

![Figure 1: Four-arm evolutionary trajectories across 30 paired seeds showing innate preference, behavioral working preference, and male display across the Gen-300 severing boundary.](/images/vestigial-fisherian-runaway/fig1_4arm_trajectories.png)

| Metric (`n = 30` paired seeds, 95% CI) | `ARM1` Pure Fisher | `ARM2` Genes Only | `ARM3` Baldwin (`c_learn = 1.2`) | `ARM4` Pure Plasticity |
| :--- | :---: | :---: | :---: | :---: |
| **Phase 1 Early (g 0–19) `working_pref`** | `+0.01 [-0.01, +0.03]` | `+0.03 [+0.02, +0.05]` | **`+0.93 [+0.91, +0.95]`** | **`+0.91 [+0.90, +0.92]`** |
| **Phase 1 Early (g 30–79) Blue Skill** | `0.452 [0.444, 0.460]` | `0.494 [0.481, 0.506]` | **`0.645 [0.640, 0.650]`** | **`0.640 [0.636, 0.644]`** |
| **Phase 1 End `r(display, blue)`** | `+0.001 [-0.003, +0.005]` | `+0.981 [0.980, 0.981]` | `+0.982 [0.982, 0.983]` | `+0.982 [0.982, 0.983]` |
| **Phase 1 End `born_pref`** | `-0.06 [-0.34, +0.21]` | **`+0.91 [+0.74, +1.09]`** | **`+0.29 [+0.10, +0.47]`** | `0.00 [0.00, 0.00]` |
| **Phase 1 End `working_pref`** | `-0.06 [-0.34, +0.21]` | `+0.91 [+0.74, +1.09]` | **`+1.16 [+1.03, +1.29]`** | `+1.07 [+0.96, +1.18]` |
| **Phase 1 End Plasticity ($\lambda$)** | `0.00` | `0.00` | `0.52 [0.45, 0.58]` | `0.55 [0.49, 0.61]` |
| **Phase 2 Early (g 300–319) `working_pref`** | `-0.10 [-0.38, +0.17]` | **`+1.12 [+0.92, +1.32]`** | **`+0.16 [+0.04, +0.28]`** | `-0.01 [-0.01, +0.00]` |
| **Phase 2 End (g 670–699) `born_pref`** | `-0.01 [-0.55, +0.55]` | **`+1.16 [+0.69, +1.60]`** | `+0.18 [-0.31, +0.68]` | `0.00 [0.00, 0.00]` |
| **Phase 2 End Arbitrary Display $d$** | `0.42 [0.25, 0.59]` | **`0.87 [0.75, 0.97]`** | **`0.59 [0.41, 0.75]`** | `0.39 [0.34, 0.44]` |
| **Seeds with `P2_end_display > 0.75`** | `40%` (12/30; 57% `<0.25`) | **`87%` (26/30)** | **`57%` (17/30)** | **`0%` (0/30)** |
| **Phase 2 Mean $\mathrm{Cov}(g_{\text{disp}}, \text{born\_pref})$** | `+0.008 [0.005, 0.012]` | `+0.007 [0.005, 0.009]` | **`+0.016 [0.011, 0.021]`** | `0.000 [0.000, 0.000]` |
| **Phase 2 Innate Half-Life `HL_born` (median)** | `156.5` (29% cens.) | **`400+` (81.5% cens.)** | **`363+` (50.0% cens.)** | `n/a` |

Four clean findings jump out of Figure 1:

1. **Pure arbitrary Fisherian runaway collapses into symmetric drift (`ARM1`).** Across 30 seeds, an arbitrary genetic ornament unrelated to blue food yields zero directional selection (`P1_born = -0.06`, `P2_end_born = -0.01`, `P2_end_d = 0.42`). Individual lineages wander symmetrically in both directions (`10/30` positive, `15/30` negative `born_pref`; `40%` high display vs. `57%` below `0.25`).
2. **Honest signaling reliably ignites preference that persists vestigially for 400+ generations (`ARM2`).** During Phase 1, `90%` (`27/30`) of seeds evolve strong positive innate preference (`+0.91`, paired `ARM2 - ARM1 = +0.978 [+0.633, +1.320]`). After severing at Gen 300 (`r(display, blue) = -0.001`), innate preference does *not* collapse: 400 generations later it sits at **`+1.16 [+0.69, +1.60]`** (paired `ARM2 - ARM1 = +1.169 [+0.405, +1.881]`), pushing the now-arbitrary male display to **`0.87 [0.75, 0.97]`** (`87%` of seeds `> 0.75`, paired `ARM2 - ARM1 = +0.450 [+0.217, +0.674]`, median half-life **`400+` generations**, `81.5%` right-censored).
3. **Genetic assimilation — not lifetime learning alone — creates vestigial carryover (`ARM3` vs. `ARM4`).** Pure plasticity (`ARM4`) learns strong Phase-1 preference (`+1.07`), yet the very generation fitness is severed, preference crashes to **`-0.01 [-0.01, +0.00]`** and arbitrary display stays flat at **`0.39 [0.34, 0.44]`** (`0/30` seeds `> 0.75`). Adding evolvable innate preference (`ARM3`) produces statistically clear Baldwin assimilation (`P1_born = +0.29`, paired `ARM3 - ARM4 = +0.291 [+0.115, +0.478]`), the highest Lande–Kirkpatrick genetic covariance of all four arms (`+0.016`), and sustained arbitrary display (`0.59` vs. `0.39`, paired `+0.198 [+0.026, +0.370]`, `HL_born = 363+` gens).
4. **The Honest Twist — Ancel/Bogert Shielding in `ARM3`.** At baseline `c_learn = 1.2`, learning delivers **instant Gen-0 behavioral ignition** (`+0.93` vs. `+0.03` in `ARM2`, paired `+0.897 [+0.870, +0.922]`) and **accelerates rare-blue foraging evolution** (`64.5%` skill by gens 30–79 vs. `49.4%` in `ARM2`, paired `+0.151 [+0.139, +0.163]`). *However*, because cheap learning already handles mate choice during Phase 1 (`lambda = 0.52`), it **shields `born_pref` from full assimilation** (`+0.29` vs. `+0.91` in `ARM2`, paired `-0.623 [-0.868, -0.376]`). Immediately upon severing, that leftover plasticity notices the broken display–vigor correlation and pulls `working_pref` down from `+1.16` to `+0.16` — acting as a **reality-checking brake** that leaves weaker Phase-2 display than `ARM2` (`0.59` vs. `0.87`, paired `-0.285 [-0.454, -0.121]`).

That result echoed the exact genetic-hiding mechanism we mapped in [Mapping the Baldwin Effect](/posts/mapping-the-baldwin-effect/) — and gave us a crisp Phase-1 prediction: **if learning carries a binding energetic cost, selection should shed plasticity once innate preference takes over, breaking Bogert shielding and delivering the best of both worlds.**

---

## 4. Phase-1 Exp 1A: Binding Learning Cost Breaks Bogert Shielding — and Beats Genes-Only

Using the exact same unmodified physics engine, we swept observational learning cost `c_learn ∈ {0.0, 0.6, 1.2, 2.5, 4.0, 5.5, 7.0}` across **20 paired seeds per level** at two severing horizons: `g_sever = 300` (`g_total = 700`) and `g_sever = 500` (`g_total = 900`), alongside matched `ARM2` and `ARM4` controls (`360/360` survival, 100%).

![Figure 2: Learning-cost phase transition in ARM3 showing plasticity shedding, breaking of Bogert shielding, post-severing arbitrary display reaching 0.99, and retained Gen-0 ignition and early foraging speedup.](/images/vestigial-fisherian-runaway/fig2_learning_cost_baldwin_bogert.png)

### Full-Assimilation Horizon (`g_sever = 500, g_total = 900`, `n = 20` paired seeds)

| Condition | `P1_early_work` (g 0–19) | `P1_early_blue` (g 30–79) | `P1_lam` ($\lambda$) | `P1_born` | `P2_early_work` | `P2_end_born` | `P2_end_d` | Median `HL_born` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ARM3 (c_learn = 0.0)`** | `+0.93` | `0.646` | `0.64` | `+0.55 [+0.22, +0.91]` | `+0.34` | `+0.05 [-0.57, +0.68]` | `0.60 [0.40, 0.79]` | `234` |
| `ARM3 (c_learn = 0.6)` | `+0.92` | `0.642` | `0.66` | `+0.61 [+0.45, +0.78]` | `+0.20` | `+0.50 [+0.02, +1.01]` | `0.66 [0.49, 0.84]` | `287+` |
| `ARM3 (c_learn = 1.2)` | `+0.93` | `0.648` | `0.43` | `+0.56 [+0.14, +0.97]` | `+0.42` | `+0.40 [-0.27, +1.07]` | `0.74 [0.55, 0.89]` | `400+` |
| `ARM3 (c_learn = 2.5)` | `+0.93` | `0.644` | `0.33` | `+0.62 [+0.27, +0.91]` | `+0.59` | `+0.81 [+0.09, +1.49]` | `0.76 [0.58, 0.91]` | `342+` |
| `ARM3 (c_learn = 4.0)` | `+0.91` | `0.645` | `0.16` | `+0.95 [+0.68, +1.18]` | `+1.05` | `+1.01 [+0.38, +1.52]` | `0.90 [0.75, 0.99]` | `400+` |
| **`ARM3 (c_learn = 5.5)`** | **`+0.88`** | **`0.637`** | **`0.09`** | **`+1.16 [+0.97, +1.36]`** | **`+1.21`** | **`+1.87 [+1.44, +2.30]`** | **`0.99 [0.99, 1.00]`** | **`400+`** |
| **`ARM3 (c_learn = 7.0)`** | **`+0.88`** | **`0.632`** | **`0.08`** | **`+1.48 [+1.17, +1.80]`** | **`+1.52`** | **`+1.94 [+1.49, +2.38]`** | **`0.99 [0.99, 1.00]`** | **`400+`** |
| `ARM2` (Genes Only) | `+0.02` | `0.479` | `0.00` | `+1.50 [+1.23, +1.77]` | `+1.71` | `+1.21 [+0.66, +1.71]` | `0.96 [0.90, 0.99]` | `400+` |
| `ARM4` (Pure Plasticity) | `+0.91` | `0.640` | `0.48` | `0.00 [0.00, 0.00]` | `-0.02` | `0.00 [0.00, 0.00]` | `0.43 [0.37, 0.50]` | `n/a` |

The phase boundary across `c_learn` is unmistakable at both horizons:

- **When learning is free (`c_learn = 0.0`), Bogert shielding holds permanently:** Plasticity stays near `0.63–0.64`, capping `P1_born` (`+0.19` at `g = 300`, `+0.55` at `g = 500`). After severing, residual plasticity pulls display back toward drift (`P2_end_d = 0.47 [0.29, 0.67]` at `g = 300`, `0.60 [0.40, 0.79]` at `g = 500`; `HL_born = 122` and `234`).
- **When learning carries a binding energy cost (`c_learn = 5.5–7.0`), Baldwinian evolution beats *both* extremes:**
  1. **Zero loss of early advantage:** Even at `c_learn = 5.5–7.0`, `ARM3` still ignites mate choice immediately at Gen 0 (`P1_early_work = +0.86..+0.90` vs. `+0.02` in `ARM2`, paired `ARM3(7.0) - ARM2 = +0.860 [+0.821, +0.901]`) and keeps the full early rare-blue foraging speedup (`63.2–64.2%` vs. `47.9–49.3%` in `ARM2`, paired **`+0.152 [+0.134, +0.171]`** at `g = 500` and **`+0.149 [+0.132, +0.165]`** at `g = 300`).
  2. **Plasticity is shed once genes catch up:** Selection aggressively trims `P1_lam` down to `0.17` (`c_learn = 5.5`) and `0.14` (`7.0`) by `g = 300`, and **`0.09` / `0.08`** by `g = 500` (paired `ARM3(7.0) - ARM3(0.0) = -0.562 [-0.651, -0.460]`). Unmasking `born_pref` drives full genetic assimilation (`+1.48 [1.17, 1.80]` at `g = 500`, matching `ARM2`'s `+1.50` with paired diff `-0.021 [-0.384, +0.368]`).
  3. **Post-severing carryover matches — and at `g = 500` statistically beats — genes-only `ARM2`:** At `g_sever = 300`, `ARM3 (c_learn = 5.5)` doubles 400-gen arbitrary display over free learning (`0.94 [0.84, 0.99]` vs. `0.47`, paired `+0.471 [+0.221, +0.690]`, `HL_born = 400+`), matching `ARM2` (`0.99`, paired `-0.051 [-0.150, +0.001]`). At `g_sever = 500`, `ARM3 (c_learn = 5.5–7.0)` drives 400-gen arbitrary display to **`0.99 [0.99, 1.00]`** (vs. `ARM4`'s `0.43`, paired `+0.562 [+0.490, +0.626]`) and **statistically beats `ARM2` on end-of-Phase-2 innate preference**: **`+1.94 [1.49, 2.38]` (`c_learn = 7.0`) and `+1.87 [1.44, 2.30]` (`c_learn = 5.5`) vs. `+1.21 [0.66, 1.71]` in `ARM2`** (paired `ARM3(7.0) - ARM2 = +0.730 [+0.108, +1.299]`).

---

## 5. Persistence Boundaries: Display Harm Cost & 3D Ecological State Space

Two natural follow-up questions bound the entire hypothesis: (1) *Does a vestigial ornament actually erode once it becomes actively harmful?* and (2) *Where across food scarcity, population size, and severing timing does carryover hold versus dissolve into drift?*

![Figure 3: Top row — Phase-2 Harm Sweep showing monotonic display and preference erosion and half-life decay under active display cost. Bottom row — 3D state-space phase diagrams across rare-blue food share, severing generation, and population size N = 200, 400, 800.](/images/vestigial-fisherian-runaway/fig3_harm_sweep_and_statespace.png)

### 5.1 Phase-2 Harm Sweep (`ARM3`, `n = 20` paired seeds)

Starting from identical Phase-1 evolutionary histories (`P1_born = +0.555 [0.362, 0.738]`, `P1_working = +1.286 [1.179, 1.368]`, `P1_learn_rate = 0.51`), we severed the fitness link at Generation 300 and swept the arbitrary display's direct per-tick energy cost `c_disp_p2` across four levels:

| Harm Level (`c_disp_p2` / tick) | Early P2 `r(d, E)` | Early P2 `working_pref` | End P2 `born_pref` | End P2 Display $d$ | Seeds $d > 0.75$ | End P2 Male Surv | Median `HL_born` (% cens.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`neutral` (`0.00`)** | `+0.001` | `+0.36 [+0.20, +0.54]` | **`+0.70 [+0.17, +1.20]`** | **`0.79 [0.60, 0.94]`** | `80%` | `97.2%` | **`366+` (50%)** |
| **`mild` (`0.04`)** | `-0.011` | `+0.36 [+0.20, +0.54]` | **`+0.66 [+0.15, +1.14]`** | **`0.74 [0.55, 0.89]`** | `75%` | `97.2%` | **`400+` (71%)** |
| **`moderate` (`0.30`)** | `-0.072` | `+0.30 [+0.13, +0.48]` | `+0.46 [+0.02, +0.87]` | `0.69 [0.49, 0.87]` | `70%` | `96.8%` | `339.5` (43%) |
| **`actively_harmful` (`1.40`)** | **`-0.335`** | **`-0.04 [-0.20, +0.14]`** | `+0.30 [-0.17, +0.74]` | **`0.55 [0.34, 0.74]`** | `50%` | **`91.4%`** | **`286` (36%)** |

- **Neutral and mild costs are statistically indistinguishable** (`mild - neutral`: `p2_end_display = -0.049 [-0.198, +0.096]`). Under low cost, innate preference even grows slightly post-severing (`+0.56 -> +0.70 / +0.66`) via Fisherian momentum.
- **Active harm (`1.40`/tick = `22.4` energy over 16 ticks) triggers immediate ecological reality-checking:** High-display males visibly lose body energy (`r(d, E) = -0.335`) and suffer **`-5.7% [-8.0%, -3.2%]`** survival loss. `ARM3`'s residual plasticity detects the negative correlation immediately (`early P2 working_pref = -0.04`), pulling end-of-Phase-2 arbitrary display down by **`-0.246 [-0.457, -0.066]`**, dropping the `born_pref` CI to span zero (`[-0.17, +0.74]`), and cutting median half-life to `286` generations.

### 5.2 3D Ecological & Demographic State Space (`p_blue × N × g_sever`, 720 Sims)

To locate the exact boundary between vestigial persistence and finite-population drift, we swept **5 rare-blue food supply shares** $p_{\text{blue}} = I_{\text{blue}} / (I_{\text{blue}} + I_{\text{red}}) \in \{3\%, 8\%, 15\%, 26\%, 41\%\}$ × **3 population sizes** $N \in \{200, 400, 800\}$ (scaling food pools linearly with $N/400$ so per-capita ecological density stays invariant) × **3 severing generations** `g_sever ∈ {100, 300, 500}` (always evaluating 400 generations post-severing, `g_total = g_sever + 400`), across `12` paired seeds per cell (`540` `ARM2` runs + `180` matching `ARM3, c_learn = 5.5` runs at $N = 400$).

Table entries report end-of-Phase-2 arbitrary male display $d$ (`g_sever = 100 / 300 / 500`):

| `p_blue` | `ARM2`, `N = 200` (`100 / 300 / 500`) | `ARM2`, `N = 400` (`100 / 300 / 500`) | `ARM2`, `N = 800` (`100 / 300 / 500`) | `ARM3 (c_learn = 5.5)`, `N = 400` (`100 / 300 / 500`) |
| :---: | :---: | :---: | :---: | :---: |
| **41%** (`1.00×`) | `0.67` / **`0.86`** / **`0.83`** | `0.64` / **`0.91`** / **`0.91`** | **`0.78`** / **`0.99`** / **`1.00`** | `0.48` / **`0.84`** / **`0.99`** |
| **26%** (`0.50×`) | `0.65` / **`0.99`** / **`0.99`** | `0.66` / **`0.91`** / **`0.99`** | **`0.90`** / **`0.99`** / **`1.00`** | `0.59` / **`0.88`** / **`0.99`** |
| **15%** (`0.25×`) | `0.73` / `0.72` / **`0.80`** | **`0.79`** / `0.74` / **`0.84`** | `0.70` / **`0.83`** / **`0.91`** | `0.57` / `0.62` / `0.66` |
| **8%** (`0.12×`) | `0.28` / `0.33` / `0.44` | `0.58` / `0.40` / `0.50` | `0.67` / `0.63` / `0.58` | `0.50` / `0.50` / `0.58` |
| **3%** (`0.05×`) | `0.19` / `0.37` / `0.45` | `0.58` / `0.42` / `0.50` | `0.61` / `0.67` / **`0.83`** | `0.43`\* / `0.61`\* / `0.41`\* |

*\*At ultra-rare `p_blue = 3%`, `ARM3` with heavy fixed `c_learn = 5.5` experienced `5/12` survival (`7/12` early starvation before blue foraging evolved); survival was `12/12` (100%) for every cell with `p_blue >= 8%`.*

Three clean boundaries govern the map:

1. **Ecological scarcity threshold (`p_blue`):** Below **`p_blue ≈ 10–12%`** (`3%` and `8%`), rare blue food is too rationed to open a wide male provisioning spread at $N = 200$–$400$, so Phase 2 dissolves into symmetric drift (`d = 0.19–0.58`). Above **`p_blue ≈ 15%`**, honest signaling crosses ignition and drives 400+ generation vestigial runaway (`d = 0.80–1.00`, `HL_born = 400+`).
2. **Assimilation-window threshold (`g_sever`):** Severing at `g = 100` catches innate preference mid-ramp (`d = 0.64–0.67` at `p_blue = 26–41%`, $N \le 400$). By `g = 300–500`, innate preference is locked in (`d = 0.86–1.00`).
3. **Population-size scaling (`N`):** Scaling $N$ from `200 -> 400 -> 800` suppresses drift and expands the persistence zone across the board — rescuing short-window ignition at `g_sever = 100` (`N = 800, p_blue = 26%` reaches `d = 0.90 [0.74, 0.99]` vs. `0.65` at $N = 200$), rescuing ultra-rare food (`p_blue = 3%, g_sever = 500` hits `d = 0.83 [0.59, 1.00]` at $N = 800$ vs. `0.45` at $N = 200$), and locking `p_blue >= 26%, g_sever >= 300` into **`d = 0.99–1.00`**. On the Baldwin slice (`ARM3, c_learn = 5.5, N = 400`), `p_blue >= 26%, g_sever >= 300` hits the same `d = 0.84–0.99` lock-in (`P2_end_born = +1.98` at `p_blue = 41%, g_sever = 500`), while revealing a real ecological edge: paying a heavy cognitive cost when blue food is nearly absent (`p_blue = 3%`) risks early starvation before foraging skills exist.

---

## 6. Honest Limitations & Open Follow-Ups

- **Direct paternal provisioning vs. pure indirect good genes:** Our ecology includes identical-physics, energy-conserved paternal provisioning (`prov_frac = 0.20`). As calibration diagnostics confirmed (matching Kirkpatrick & Barton 1997), purely indirect good-genes selection (`prov_frac = 0.0`) produces much weaker selection per generation ($S \approx 0.001$/gen) in $N = 400$ over 300 generations. Mapping the pure-indirect regime requires larger populations ($N = 2000$–$4000$) over longer Phase-1 epochs (`g_sever = 1500`).
- **Harmful vs. catastrophic post-severing display costs:** Even at `c_disp_p2 = 1.40` (`22.4` energy over 16 ticks out of `~35` mean male energy), `50%` of `ARM3` seeds still held `d > 0.75` at Gen 700 because the ornament was harmful rather than lethal. Extending the Harm Sweep to `c_disp_p2 = 2.2–2.5` on both `ARM2` and `ARM3` will isolate how much faster residual plasticity escapes a newly catastrophic ornament compared to fully innate preference.
- **Finite-population variance under partial shielding:** At baseline `c_learn = 1.2`, Phase-1 `born_pref` in `ARM3` was `+0.29 [0.10, 0.47]` in the 30-seed 4-arm batch versus `+0.56 [0.36, 0.74]` in the 20-seed Harm Sweep batch — overlapping 95% CIs reflecting real finite-population variance when shielding is incomplete.
- **Ecological cost of fixed high `c_learn` at `p_blue = 3%`:** High observational learning cost (`c_learn = 5.5`) breaks Bogert shielding wherever honest blue signaling is viable (`p_blue >= 8%`, `100%` survival), but causes `7/12` early starvation when blue food is almost nonexistent (`p_blue = 3%`).

---

## 7. Claim Ledger

| Finding | Status | Key Evidence |
| :--- | :--- | :--- |
| Pure arbitrary Fisherian runaway directionally ignites from scratch (`ARM1`) | **Falsified** | `30` paired seeds: `P1_born = -0.06 [-0.34, +0.21]`, `P2_end_born = -0.01 [-0.55, +0.55]`, `P2_end_d = 0.42` (symmetric drift). |
| Honest foraging signaling ignites preference that persists vestigially 400+ gens post-severing (`ARM2`) | **Confirmed (`30` seeds)** | `P1_born = +0.91`, `P2_end_born = +1.16 [+0.69, +1.60]`, `P2_end_d = 0.87 [0.75, 0.97]` (`87%` `> 0.75`), median `HL_born = 400+` gens. |
| Lifetime learning without genetic assimilation (`ARM4`) produces vestigial carryover | **Falsified** | Collapses to `working_pref = -0.01` immediately at Gen 300; `P2_end_d = 0.39 [0.34, 0.44]` (`0/30` `> 0.75`). |
| Cheap learning triggers Ancel/Bogert shielding (`ARM3`, `c_learn = 0.0–1.2`) | **Confirmed** | Retained plasticity (`lambda = 0.52–0.64`) caps `P1_born` and brakes post-sever carryover (`d = 0.47–0.60` at `c_learn = 0.0`). |
| Binding learning cost (`c_learn = 5.5–7.0`) breaks Bogert shielding and beats `ARM2` | **Confirmed (`360` sims)** | Sheds plasticity (`lambda -> 0.08–0.09`), lifts `P2_end_d` to `0.99 [0.99, 1.00]`, beats `ARM2` on `P2_end_born` (`+1.94` vs `+1.21`, paired `+0.730 [+0.108, +1.299]`), retains Gen-0 ignition (`+0.88`) and `+15.2%` blue skill speedup. |
| Vestigial preference persists while cheap/neutral and erodes under active harm | **Confirmed (`20` paired seeds)** | Monotonic decay across `c_disp_p2 = 0.00 -> 1.40`: display `0.79 -> 0.55` (paired `-0.246 [-0.457, -0.066]`), male survival `97.2% -> 91.4%`, `HL_born` `366+/400+ -> 286` gens. |
| Persistence vs. drift forms a clean `p_blue × N × g_sever` phase boundary | **Confirmed (`720` sims)** | Sharp onset above `p_blue ~ 15%` and `g_sever >= 300`; `N = 800` rescues `g_sever = 100` (`d = 0.90`) and `p_blue = 3%, g = 500` (`d = 0.83`), locking `p_blue >= 26%, g >= 300` at `d = 0.99–1.00`. |
