---
title: "DOW Revisited: Word Count, Tokenization, and Adaptive Adversaries in Language-Model DGA Detection"
subtitle: "A self-replication and adversarial audit of Directional Ordering of Words (DOW) across Pythia 70M–2.8B, gradient-boosted and deep baselines, and LLM-generated domains."
pubDate: 2026-11-26T18:30:00Z
category: "Adversarial ML & Security"
tags: ["DGA", "Security", "Adversarial-ML", "Reproducibility"]
heroImage: "/images/dow-revisited-dga-detection/fig_wordcount.png"
heroAlt: "Word count versus DOW score showing that apparent separation between legitimate and DGA domains is driven by length and word count rather than word order."
draft: false
repoUrl: "https://github.com/thisis-Blake/dow-revisited"
repoLabel: "thisis-Blake/dow-revisited"
verdict: "Self-replication shows unsigned DOW collapses to 0.47–0.48 matched AUC once word count and tokenization are fixed, isolates a +0.0028 GBDT signed-order signal, and shows small LLMs evade unseen detectors (<=2.7% recall at 1% FPR)."
hardwareNote: "Hardware: consumer workstation CPU + single 24 GB GPU. Models: Pythia-70M through Pythia-2.8B and Qwen2.5-1.5B-Instruct across UMUDGA and UTL_DGA22."
abstract: "Directional Ordering of Words (DOW) scores a domain name by the absolute difference between a language model's mean token loss on the domain's words forwards and backwards. Re-examining my own published DOW method with a deterministic open pipeline reveals that the original separation is explained by domain length, word count, and tokenization artifacts rather than word order. A corrected signed order score isolates a real but small word-order effect that adds +0.0028 AUC to a gradient-boosted classifier, fails to grow with model size, and is cleanly evaded by adaptive and LLM-based domain generators."
tldr:
  - "Rebuilt as described, DOW does not reproduce the original dictionary-DGA separation (AUC 0.43–0.46); the original analysis code does (0.51–0.52) only where it departs from the paper's description."
  - "At matched word count, DOW drops to 0.46–0.51 AUC (0.47–0.48 after tokenization fixes), while label length alone reaches 0.84–0.95 AUC."
  - "Tokenization asymmetry and an unscored first token occur in 32–42% of domains; fixing both cuts mean DOW roughly in half (1.71 -> 0.76)."
  - "A corrected signed order log-odds detects a genuine small signal (56.5%–58.1% forward preference on legitimate multi-word names vs. 49.8%–49.9% on DGA), adding +0.0028 AUC to GBDT and +0.0011–0.0013 to char-LSTM/CNN."
  - "Adaptive generators whose word order the LM prefers evade both scores; a small instruction-tuned LM (Qwen2.5-1.5B) evades every unseen detector (<=2.7% recall at 1% FPR), and even detectors trained on its output catch only 17.7% on unseen topics."
---

## 1. Why Audit Your Own Published Method

Dictionary-based Domain Generation Algorithms (DGAs) like Suppobox, Matsnu, and Gozi concatenate real English words to hide command-and-control rendezvous domains inside normal DNS traffic, defeating character-entropy and n-gram rules that easily catch random-string DGAs.

The **Directional Ordering of Words (DOW)** method proposed a clean intuition: legitimate multi-word domains (*bluebird*, *homeoffice*) are chosen deliberately, so a pretrained autoregressive language model should assign lower loss to their words in forward order than in reverse; random dictionary concatenations should look equally awkward either way. Defining DOW as the absolute difference between forward and reversed mean token loss yielded statistically significant separations ($p < 0.001$) in the original study.

**DOW Revisited** is a full self-replication and stress-test of that claim. Every formula lives in a hand-tested `dow/science.py`, every table and figure in the paper is generated directly from raw CSV results, and four follow-up axes are audited end-to-end: exact reproduction, confound & tokenization dissection, model scaling (`Pythia-70M` to `2.8B`), and adaptive adversaries.

---

## 2. Reproduction & The Confound Behind DOW

Rebuilding DOW strictly as described in the original paper **does not reproduce** the reported separation on dictionary conditions (`AUC 0.43–0.46`), whereas reimplementing the original analysis code reproduces the gap (`AUC 0.51–0.52`) precisely where the code deviated from the paper's written specification.

More importantly, across **every** implementation variant tested, DOW's apparent separation collapses as soon as you control for length and word count:

| Feature / Condition | ROC AUC | Takeaway |
| --- | --- | --- |
| Label length alone | `0.84–0.95` | Strongest single classical baseline |
| Character entropy alone | `0.77–0.91` | Far stronger than any word-order signal |
| Word count alone | `0.64–0.89` | Directly confounds multi-word scoring |
| Unmatched DOW (`no-dict` / `dict`) | `0.30–0.64` | Entirely driven by zero-score single-word rates (`11–55%` legit vs `0–8%` DGA) |
| **Matched word-count DOW (general dict)** | **`0.46–0.51`** | **At or below chance once word count is held fixed** |
| **Matched DOW after tokenization fix** | **`0.47–0.48`** | **Cleanly falsifies unsigned DOW as a word-order detector** |

![Word count versus DOW score](/images/dow-revisited-dga-detection/fig_wordcount.png)

### The Tokenization Trap

Under standard BPE tokenization, reversing a space-separated word sequence changes subword boundaries in **`32–42%`** of domains, and standard autoregressive loss never scores the very first token of a string. Correcting both artifacts cuts mean DOW roughly in half (`1.71 → 0.76` on legitimate domains; `0.82 → 0.65` on DGA) and leaves matched-word-count unsigned DOW flat at `0.47–0.48`.

---

## 3. Isolating the Real Signal: Signed Order Log-Odds & Model Scaling

Replacing the absolute difference with a **signed order log-odds** (plus BOS conditioning so every token is scored) strips out the magnitude confound and reveals a genuine — but modest — directional preference:

- Across full multi-word splits, the language model prefers the original forward word order on **`56.5%–58.1%`** of legitimate domains versus **`49.8%–49.9%`** of dictionary-DGA domains (`matched AUC 0.540–0.549`).
- **Scaling Pythia from `70M` to `2.8B` parameters does not rescue the feature globally:** overall signed-order AUC stays flat at `0.50–0.54` (and dips to `0.50` at `Pythia-160M`). On the clean subset of multi-word names composed strictly of content words, scaling helps (`matched AUC 0.662` at `70M` → `0.694` at `2.8B`), and ranking the real word order against all $k!$ permutations (`0.662–0.694`) adds nothing over simply comparing forward vs. reverse (`0.664–0.702`).

![Pythia 70M to 2.8B scaling of signed order and DOW](/images/dow-revisited-dga-detection/fig_model_size.png)

### Marginal Value Inside Real Classifiers

When added to practical detectors at a strict `1%` false-positive operating point:

- **Gradient-boosted classifier (UMUDGA random splits):** Classical features alone reach `0.920` AUC; adding LM perplexity reaches `0.934` (`31.7%` detection at 1% FPR); adding signed order edges it to `0.937` (**`+0.0028` AUC**, `33.6%` detection). Unsigned DOW adds **`−0.0001`**.
- **Leave-one-family-out (UMUDGA):** Signed order adds `+0.004` to `+0.013` AUC on unseen UMUDGA dictionary families, but **hurts** (`−0.005` AUC) on an outside-dataset dictionary family whose template produces even stronger forward order (`65.2%`) than legitimate names (`59.3%`).
- **Deep character baselines:** Character-level LSTM (`0.969` AUC) and CNN (`0.965` AUC) beat GBDT cleanly (`48–51%` recall at 1% FPR), and signed order adds only `+0.0011` to `+0.0013` AUC.

---

## 4. Adaptive Adversaries & LLM-Generated Domains

Because the signed order feature rewards natural English word ordering, any adversary that generates grammatical phrases flips the sign against the defender:

![Adaptive adversary evasion across detectors](/images/dow-revisited-dga-detection/fig_evasion.png)

- **Natural-order template & bigram generators** achieve **`63%–79%`** forward-order preference (beating legitimate domains' `56.3%`), pushing signed-order matched AUC below chance (`0.32–0.49`) and dropping unseen GBDT recall to `0.6%–13.5%` at 1% FPR.
- **Small instruction-tuned LM (`Qwen2.5-1.5B-Instruct` writing brandable names):** Evades **every** detector not trained on its output — `1.1%` recall for GBDT and `1.7%–2.7%` for char-LSTM/CNN at 1% FPR — while maintaining a low repeat rate (`2.7%`) and an effective search space of $\sim 10^{4.8}$ domains.
- **Even training directly on the LLM's own output** only partially closes the gap: a character n-gram detector catches **`34.6%`** (`32.0–36.0%`) on random splits at 1% FPR, dropping to **`17.7%`** (`14.9–20.2%`) when the adversary switches to unseen topics (with neural nets at `11.7–12.4%` and feature classifiers at `4.6%`).

---

## 5. Claim Ledger

| Claim | Status | Key Evidence |
| --- | --- | --- |
| Original DOW detects word order in dictionary DGAs | **Falsified** | Matched word-count AUC is `0.46–0.51` (`0.47–0.48` after tokenization fix); label length alone hits `0.84–0.95`. |
| Signed order log-odds detects a real word-order signal | **Supported (small effect)** | `56.5–58.1%` legit vs `49.8–49.9%` DGA; `+0.0028` AUC on GBDT, `+0.0011–0.0013` on char-LSTM/CNN. |
| Larger LMs (`70M → 2.8B`) make order features strong globally | **Falsified globally** | Flat `0.50–0.54` across all domains; improves only on clean content-word subsets (`0.662 → 0.694`). |
| Unseen detectors catch small-LLM brandable DGAs | **Falsified** | `<=2.7%` recall at 1% FPR across GBDT, LSTM, and CNN; `17.7%` best-case even when trained on own output (unseen topics). |

All code, YAML configurations, generated tables, and LaTeX source for the paper are public at [thisis-Blake/dow-revisited](https://github.com/thisis-Blake/dow-revisited).
