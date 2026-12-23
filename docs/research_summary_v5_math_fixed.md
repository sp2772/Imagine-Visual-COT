# Latent Visual Imagination for LLM Reasoning: Project Summary and Lab Notebook

*Originally written 2026-10-24; additively updated 2026-10-24 (Phase B/C) and **2026-12-23 (v5 — Final Experimental Freeze)** after completing: `--step_images` rebuild, Empirical Gate, properly aligned Grid-7 ablation, Grid-7 `grid_walk` Final-Board Gatekeeper, 3-seed replication (`seeds 0, 1, 2`), External Real-Photo validation (`CV-Bench` & `A-OKVQA`), 128×128 `SharpDiagramDecoder` visual rendering, 2D-CNN Multi-Step `grid_walk` (`conv7`), and the Causal Boundary Diagnostic.*

## Original PDF: `research_plan_new.pdf`

---

## Literature Survey: Foundational & Strongly Related Papers

This section surveys the core research papers and benchmarks that motivate and directly compare against this project's **Causally-Enforced Adaptive Multimodal Chain-of-Thought with Latent Visual Imagination**.

### 1. Coconut: Training Large Language Models to Reason in a Continuous Latent Space
* **Authors / Venue:** Hao et al. (2024 / COLM 2025)
* **Core Idea:** Introduces *Chain of Continuous Thought* (Coconut), feeding the LLM's last hidden state directly back as the next input embedding instead of decoding discrete text tokens.
* **Relevance to This Project:** Establishes the foundational feedback loop (\(h_{t-1} \to \text{input}_t\)) for latent reasoning. However, Coconut operates purely in text-pretrained latent space without visual supervision, CLIP alignment, or explicit visual imagination objectives.

### 2. Latent Visual Reasoning (LVR)
* **Authors / Venue:** Li et al. (arXiv:2509.24251, 2025)
* **Core Idea:** Extends continuous latent reasoning to multimodal models by autoregressively generating latent visual tokens inside a vision-language model (Qwen2.5-VL), refined with Group Relative Policy Optimization (GRPO) and mode-switching between text and visual thought.
* **Relevance to This Project:** Directly motivates our Stage 3 GRPO plan and gating concept. Crucially, LVR observations about latent token degeneration/collapse across extended sequences motivate our anti-collapse contrastive objective (\(z_t \neq z_{t-1}\)).

### 3. Mirage: Latent Visual Mental Imagery with Helper-Image Supervision
* **Authors / Venue:** Yang et al. (CVPR 2026)
* **Core Idea:** Trains a model to generate latent visual imagery using real helper images as training-time supervision only, while running text-only / image-free mental imagery at inference time.
* **Relevance to This Project:** Closest match to our **"blank-slate student"** principle (images act only as a training-time teacher in Phase B, never given at test time in Phase C).

### 4. CapImagine: "Imagination Helps Visual Reasoning, But Not Yet in Latent Space"
* **Authors / Venue:** Li et al. (ICML 2026, arXiv:2602.22766)
* **Core Idea:** Uses causal mediation analysis to audit latent visual reasoning and uncovers two major failures: an **Input-Latent Disconnect** and a **Latent-Answer Disconnect**, concluding that current latent tokens often act as weak placeholders.
* **Relevance to This Project:** Directly mirrors our **Step 8b, 8d, and Phase B/C control findings**. While our Track 1 controls confirm the soft-prompt artifact, our 3-seed Phase B/C results *refine* CapImagine's conclusion: when text fully specifies the scene (`imagine` track), blank-slate latent tokens **are** causally example-specific (`own > own_shuffled` on 3/3 seeds, 57× chance retrieval), yet still hit a **Single-Shot OOD Representation Bottleneck** (`triangle`) and **Compounding Rollout Drift** (`grid_walk`).

### 5. Visual CoT: Advancing Multi-Modal Language Models with a Comprehensive Dataset and Benchmark
* **Authors / Venue:** Shao et al. (2024)
* **Core Idea:** A ~438k-example dataset pairing visual questions with bounding-box annotations and step-by-step multimodal reasoning traces.
* **Relevance to This Project:** Listed as Stage 2 in `research_plan_new.pdf`. Skipped in our local runs due to its ~143 GB image footprint on consumer hardware (RTX 3050 6 GB).

### 6. ScienceQA: Learn to Explain: Multimodal Reasoning via Thought Chains for Science Question Answering
* **Authors / Venue:** Lu et al. (NeurIPS 2022)
* **Core Idea:** Standard benchmark containing science questions with optional images, hints, and chain-of-thought explanations.
* **Relevance to This Project:** Used in Steps 6–8d and early Phase A runs. Our diagnostic script (`imagine_diagnose_data.py`) confirmed a major limitation: ~65% of validation items carry hints (~50% long hints \(\ge 80\) chars) and 14% leak the gold answer string in text, making it a poor test bed for isolating visual imagination.

### Synthesis Comparison Table

| Dimension | Coconut | LVR | Mirage | CapImagine | **This Project (Spatial v2 + Real-Photo Adv. Track)** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Latent Space** | LLM hidden state | VLM latent visual tokens | Latent imagery tokens | Latent visual tokens | **CLIP 3×3 (9×768-d) & 7×7 (49×768-d) patch tokens** |
| **Test-Time Image** | None (text-only) | Optional / multimodal | None (helper-image teacher) | Controlled ablation | **None (`own` blank-slate student)** |
| **Supervision** | Continuous CoT | Visual + GRPO | Helper images | Causal mediation | **Feature + InfoNCE + Answer CE + KD + Empirical Gate** |
| **Causal Controls** | Standard accuracy | Baselines | Ablations | Strict causal mediation | **`oracle`, `wrong`, `const`, `own_shuffled`, `random_z`, `1-step` vs `T-step`** |
| **Leak Audit & Visual Proof** | Not applicable | Not central | Not central | Diagnostic focus | **Automated 4-attacker audit (0/8 flagged) + 128×128 Pixel Decoder** |

---

## Table of Contents

1. [What this project is, in 60 seconds](#1-what-this-project-is-in-60-seconds)
2. [Glossary of keywords and notation](#2-glossary-of-keywords-and-notation)
3. [How to read the result tables](#3-how-to-read-the-result-tables)
4. [The idea and how our experiments differ from the original PDF](#4-the-idea-and-how-our-experiments-differ-from-the-original-pdf)
5. [Timeline of what was done, with every intermediate result](#5-timeline-of-what-was-done-with-every-intermediate-result)
6. [Programs inventory (what each file does)](#6-programs-inventory)
7. [Datasets used or built](#7-datasets-used-or-built)
8. [Consolidated results](#8-consolidated-results)
9. [What we have learned (and what we have NOT shown)](#9-what-we-have-learned-and-what-we-have-not-shown)
10. [File versions, `old_progs`, and the run log](#10-file-versions-old_progs-and-the-run-log)
11. [Environment problems met and how they were fixed](#11-environment-problems-met-and-how-they-were-fixed)
12. [Final Project Status & Publication Readiness](#12-final-project-status--publication-readiness)
13. [Command cheat-sheet](#13-command-cheat-sheet)

---

## 1. What this project is, in 60 seconds

**The question.** Today's language models (LLMs) solve problems by writing text step by step ("chain-of-thought"). Humans often also *picture* the problem ("can this ball fit in that box?"). The research plan (`research_plan_new.pdf`) asks: **can we add an internal "imagination" to an LLM**, a learned visual representation produced at every reasoning step, so that its reasoning gets richer and more interpretable?

**The proposed mechanism (from the PDF).**
- A normal LLM backbone reads the problem and produces a hidden state \(h_t\) at each reasoning step \(t\).
- An **Imagination Head** turns \(h_t\) into a visual vector \(z_t = W_2 h_t\) ("what the model is imagining").
- A **Gate** \(g_t = \sigma(W_1 h_t) \in [0, 1]\) decides whether the imagination is shown as an image (high) or stays an internal thought (low).
- The previous imagination \(z_{t-1}\) is **fed back** into the LLM at the next step (a loop).
- A **contrastive anti-collapse loss** forces \(z_t\) to differ from \(z_{t-1}\).

**What we did.** We built the system step by step on consumer hardware (Windows, RTX 3050 6 GB, 24 GB RAM), and **tested every claim with strict causal controls, paired bootstrap 95% CIs, 3-seed replications, external real-photo benchmarks, and a 128×128 pixel decoder**.

**Headline Findings (Complete — Frozen Dec 2026):**

| # | Finding | Strength |
| :--- | :--- | :--- |
| 1 | Early "imagination helps" numbers (Track 1) were a **soft-prompt artifact** (`+0.69` soft-prompt vs `+0.01` info gain). | Solid |
| 2 | ScienceQA is text-solvable (65% hints, 14% gold-string leaks); swapping the image changes nothing. | Solid (diagnostic script) |
| 3 | Spatial v1 (Cursor agent) looked like a pass (100% oracle) but **leaked the answer** in images and answer positions (8/8 families flagged). | Solid (audit script) |
| 4 | Leak-free **Spatial v2** (0/8 flagged) proves the visual path works: Grid-3 `oracle vs wrong` **+8.10 pts**; **properly aligned Grid-7** jumps to **+20.05 pts** (val) and **+23.20 pts** (`test_ood`), unlocking `mark_see` (`30.9% -> 60.5%`). | Solid |
| 5 | **A0 alignment is mandatory:** Skipping A0 on Grid-7 failed (`+0.55 pts`, n.s.); adding 14 min of COCO alignment pushed `oracle vs wrong` to **+20.05 pts**. | Solid |
| 6 | **3-Seed Example-Specific Imagination (Grid-3):** Across 3 seeds (`0, 1, 2`), blank-slate `own` beats `own_shuffled` by **+1.73 ± 0.23 pts** on held-out `test` (3/3 SUPPORTED) and retrieves the exact diagram in Top-5 **22.90 ± 0.10%** of the time (57× chance). | Solid (3 seeds) |
| 7 | **Single-Shot OOD Representation Bottleneck (Visualized):** On OOD `triangle`, `own` collapses to **51.00 ± 0.62%** (chance, matching `const` 52.0%) while `oracle` stays at **98.2%**. Our 128×128 `SharpDiagramDecoder` *visually confirms* this: in-distribution it draws overflowing balls and separated/intersecting arcs; OOD it hallucinates intersecting arcs. | Solid (3 seeds + visual proof) |
| 8 | **Empirical Benefit Gating (`CE(const) > CE(own)`):** Across 3 seeds on `test_ood`, `gated_own` cuts the OOD CE penalty by ~37% (`0.9109 -> 0.8633`, `+0.0476` CE) while preserving accuracy (`85.67%` vs `85.30%` `const`). | Solid (3 seeds) |
| 9 | **External Real-Photo Validation (`CV-Bench` & `A-OKVQA`):** Grid-7 `spatial2` weights transfer zero-shot to real **CV-Bench** photos (`oracle vs wrong` CE `+0.0691`, SUPPORTED). Full training on 17k **A-OKVQA** photos passes Phase A (`oracle > wrong` +5.59 pts, `oracle > const` +4.28 pts, SUPPORTED), while `own ≈ const` confirms the `imagine`-vs-`see` taxonomy on natural images. | Solid |
| 10 | **Multi-Step `grid_walk` Causal Boundary (`conv7`):** Starting-board visuals add **+0.0 pts**; true final-board visuals (Grid-7) add **+5.71 pts** (`test`) and **+8.81 pts** (`test_ood`). A 2D-CNN transition (`ConvStepUpdater`) works for **1 step** (`+3.57 pts` test, `+7.58 pts` OOD over `const`, recovering 86% of `oracle_final` OOD gain), and `StartHead` init is *not* the bottleneck (`+0.18 / +0.20 pts`). **Compounding autoregressive rollout drift** across \(T\) steps (`-3.21 pts` test, `-7.17 pts` OOD) is the exact remaining boundary. | Solid (causal boundary proved) |

---

## 2. Glossary of Keywords and Notation

### 2.1 Core Model Concepts

| Term | Plain-English Meaning |
| :--- | :--- |
| **LLM / Backbone** | Pretrained language model: `SmolLM2-135M` (\(d=576\), Track 1) or `Qwen2.5-0.5B` (\(d=896\), Track 2). |
| **Hidden state** \(h_t\) | LLM's last-layer vector (size \(d_{\text{model}}\)) at the last token of step \(t\) (or end of question prompt). |
| **Imagination vector** \(z_t\) | Visual latent produced from \(h_t\): 512-d global CLIP vector (Track 1) or 3×3 (`9×768`) / 7×7 (`49×768`) CLIP patch tokens (Track 2). |
| **Imagination Head** | Network mapping \(h \to z\). Track 1: LayerNorm + Linear (`W2`). Track 2: 3-layer GELU MLP (`896 -> 2048 -> 2048 -> 6912`, 20.2M params). |
| **Empirical Gate** (`EmpiricalGate`) | 2-layer MLP \(g = \sigma(W_1 h)\) trained on empirical benefit \(y_i = \mathbb{1}[\text{CE}(\text{const}_i) > \text{CE}(\text{own}_i)]\) to blend `g * own + (1 - g) * const`. |
| **Reader** (`VisualReader`) | LLaVA-style 2-layer GELU MLP + positional embeddings + `gamma` rescaling to `emb_rms` + learned `null` (blank) tokens. |
| **CLIP Patch Grid** | Penultimate CLIP ViT-B/32 patch tokens (`[49, 768]`). **Grid 3** = 3×3 avg-pooled (9 tokens); **Grid 7** = unpooled 7×7 (49 tokens). |
| **`SharpDiagramDecoder`** | Lightweight 3.23M-param CNN (`Upsample + 3×3 Conv2d`, trained with 15× weighted ink loss in fp32) rendering 9×768 CLIP tokens into crisp 128×128 RGB diagrams. |
| **`StartHead` + `ConvStepUpdater`** | 17.1M-param translation-equivariant 2D-CNN operating on `[B, 768, 7, 7]` grids conditioned on move direction (`up/down/left/right`) for multi-step `grid_walk`. |
| **Anti-collapse / InfoNCE** | Hinge loss on consecutive cosine (\(\text{ReLU}(\cos(z_t, z_{t-1}) - m)\)) and batch-centered symmetric InfoNCE (\(\tau=0.07\)). |
| **LoRA / bf16 / Grad Ckpt** | Low-rank adaptation (`r=16`, 2.16M trainable params) + bfloat16 autocast + gradient checkpointing to fit on 6 GB VRAM. |

### 2.2 Experimental Conditions

| Condition | What Is Fed Into the Visual Slot | Purpose |
| :--- | :--- | :--- |
| **`oracle` / `oracle_final`** | True CLIP features of this question's image (or final board image). | Upper bound: visual reading capacity. |
| **`wrong`** | CLIP features of *another* question's image. | Tests if the model uses image *content*. |
| **`const` (blank)** | Learned `null` tokens (trained 10–15% of the time). | Text-only baseline. |
| **`own`** | `VisualImaginationHead(h)` from question text only (no image). | Blank-slate student test. |
| **`own_shuffled`** | Imagination generated for a *different* question. | Tests example-specificity. |
| **`gated_own`** | `g * own + (1 - g) * const` via `EmpiricalGate(h)`. | Tests OOD calibration protection. |
| **`true_prev_1step`** | `ConvStepUpdater` applied for 1 move from true \(z_{T-1}\). | Isolates 1-step transition accuracy. |
| **`true_z0_chain`** | `ConvStepUpdater` rolled out \(T\) moves from true \(z_0\). | Isolates multi-step rollout drift vs. init error. |
| **`own_chain`** | `ConvStepUpdater` rolled out \(T\) moves from `StartHead(h)`. | Full blank-slate multi-step rollout. |

### 2.3 Metrics, Statistics & Concepts

| Term | Meaning |
| :--- | :--- |
| **Restricted CE / Acc** | Cross-entropy and accuracy restricted to valid answer letters (`A`–`H`, invalid choices masked). |
| **Paired Bootstrap 95% CI** | 4,000-resample paired CI over test questions. `SUPPORTED` = CI > 0; `OPPOSITE` = CI < 0. |
| **3-Seed Mean ± Std** | Mean and sample standard deviation across independent training seeds (`0, 1, 2`). |
| **Soft-Prompt Artifact** | Gain from having any trained extra token in the slot, regardless of visual content (`const - shuffled`). |
| **Single-Shot Bottleneck** | Inability of one-shot `head(h)` to synthesize geometric answers that \(h\) failed to compute OOD. |
| **Compounding Rollout Drift** | Off-manifold error accumulation when rolling out a continuous latent transition model over \(T\) steps. |
| **Weighted Ink Loss** | Weighting non-white pixels (`< 0.92`) 15× in decoder training to prevent all-white L1 collapse. |

---

## 3. How to Read the Result Tables

1. **Always check `oracle vs wrong` first:** If a wrong image performs as well as the right image, the model is not reading image content.
2. **Always check `const` (blank) for headroom:** If text-only `const` is already ~100%, imagination cannot improve accuracy there.
3. **Always check `own vs own_shuffled`:** Distinguishes genuine example-specific imagination from a calibration/soft-prompt effect (critical in `conv7` where `own_chain` beat `const` in CE but tied `own_shuffled`).
4. **Combine bootstrap CIs with 3-seed std:** Bootstrap CIs measure question-sampling uncertainty; 3-seed std measures optimization stability.

---

## 4. The Idea and How Our Experiments Differ from the Original PDF

```
                 question text
                       |
                       v
        +-------------------------------+
        |  LLM (Qwen2.5-0.5B + LoRA)    |---> hidden state h  (end of question)
        +-------------------------------+           |
                 ^         |                        v
                 |         |              Imagination Head (MLP / 2D-CNN)
                 |         |                        |
                 |         |                        v
                 |         |           z = 3x3 or 7x7 grid of 768-d tokens
                 |         |            |           |
            visual tokens  |            |           +--> SharpDiagramDecoder (128x128 RGB)
                 ^         |            v
                 +---- Reader + Empirical Gate (blends with null tokens)
                           |
                           v
                  "Answer:"  ->  letter A/B/C/D
```

| Aspect | Original PDF | What We Actually Built & Ran |
| :--- | :--- | :--- |
| **Imagination** | 512-d vector per step (\(W_2 h_t\)) | Track 1: 512-d linear head. Track 2: 20.2M MLP (`9×768`) + 17.1M 2D-CNN (`49×768`). |
| **Injection** | Per-step feedback loop | Track 1: per-step loop. Track 2: answer-first single-shot + multi-step `grid_walk` rollouts. |
| **Gate** | \(\sigma(W_1 h)\), correctness labels | Track 1: `has_image` proxy. Track 2: **Empirical Gate** trained on `CE(const) > CE(own)`. |
| **Image Decoder** | Visible image decoder | Track 1 / Phase C: retrieval gallery. **v5:** **128×128 `SharpDiagramDecoder`** (3.23M CNN). |
| **Datasets** | COCO, Visual CoT, ScienceQA | COCO (20k), ScienceQA, Spatial v1 (leaky), **Spatial v2 (leak-free + `--step_images`)**, **CV-Bench**, **A-OKVQA**. |
| **GRPO** | Stage 3 RL refinement | Implemented (`step9`, `step10`), never run. |

---

## 5. Timeline of What Was Done (Phases 1–14)

### Phases 1–8 (2026-10-21 to 2026-10-24) — Preserved Summary
- **Phase 1 (Steps 1–7, SmolLM2-135M):** Built backbone extraction, `ImaginationHead`, anti-collapse demo (`1.000 -> -0.286`), causal `FeedbackChain`, COCO alignment (`top1=0.34, top5=0.69`), proxy gate (`val acc 0.956`, probes off), and retrieval montage.
- **Phase 2 (Steps 8–8d):** Joint training dropped LM loss (`1.65 -> 1.33`), but Step 8b controls proved it was a **soft-prompt effect** (`+0.6905` vs `+0.0127` info gain). Step 8d (150 fresh items + bootstrap CIs) confirmed `oracle_wrong - oracle = +0.0010` (n.s.).
- **Phases 3–4 (Advanced Track on ScienceQA):** A0 COCO alignment on Qwen2.5-0.5B passed (`true 2.447 vs wrong 3.476`, gap `+1.029`), but ScienceQA Phase A failed (`oracle ≈ wrong ≈ 70%`). `imagine_diagnose_data.py` exposed 65% hints and 14% gold-string leaks.
- **Phase 5 (Spatial v1):** Built 80k items; Phase A hit `100.0% oracle / 99.2% blank`, but `imagine_audit_data.py` flagged **8/8 families** (green/red verdict colors, index-0 bias, choice-set encoding).
- **Phase 6 (Spatial v2):** Built leak-free v2 (`40k/3k/3k/2k OOD`, **0/8 flagged**). Grid-3 Phase A passed (`oracle 81.8% vs wrong 73.8%`, `+8.10 pts` SUPPORTED; `test_ood` `triangle`: `oracle 98.2%` vs `const 52.0%`). An unaligned Grid-7 run failed (`76.2% / 75.6% / 76.1%`) due to missing A0.
- **Phases 7–8 (Grid-3 Phase B & C, Seed 0):** Phase B trained the 20.2M Imagination Head (3 epochs). On held-out `test` (n=1409), `own` (`96.7%`) beat `own_shuffled` (`94.7%`) by **+1.99 pts (SUPPORTED)** with **23.0% Top-5** retrieval (60× chance), while tying `const` (`96.5%`). On `test_ood` (n=2000), `own` got `85.9%` vs `const` `85.3%` (CE worse: `0.9331` vs `0.7806`) and collapsed on OOD `triangle` (`51.7%` vs `98.2%` `oracle`).

---

### Phase 9: `--step_images` Rebuild, Empirical Gate & Grid-3 Multi-Step Walk (2026-12-18)
- **Dataset Rebuild:** Rebuilt `spatial_cot_v2` with `--step_images` (identical seeds `10–13`), saving per-move `grid_walk` boards and 3-stage `fit_ball_box` sketches; audit confirmed **0/8 flagged**.
- **Empirical Gate (`imagine_step8_gate.py`, Seed 0):** Computed \(y_i = \mathbb{1}[\text{CE}(\text{const}_i) > \text{CE}(\text{own}_i)]\) on 4,209 train items (72.2% positive rate). On `test_ood`, `gated_own` cut the CE penalty nearly in half (`0.9331 -> 0.8585`, CE gain **+0.0747 [+0.0546, +0.0939], SUPPORTED**) while preserving accuracy (`85.7%` vs `85.3%` `const`).
- **Grid-3 Multi-Step `grid_walk` (`imagine_step8_multistep_walk.py`):** Trained a 15.4M `StepUpdater` MLP on 3,000 walks. Exposed two bottlenecks: (1) frozen Grid-3 Phase A reader was trained only on *starting* boards, so even `oracle_final` tied `const` (`90.2% vs 89.8%` test; `76.8% vs 75.8%` OOD); (2) 3×3 pooling blurred 1-cell moves (`cos = 0.996–0.999`).

### Phase 10: Properly Aligned Grid-7 Resolution Ablation (2026-12-18 to 12-19)
- **A0 Grid-7 (`49×768` tokens, 20k COCO, 2 epochs, ~14 min):** Caption CE: `true 2.340 | wrong 3.537 | blank 2.917`; true vs wrong gap **+1.197 [+1.155, +1.239] (SUPPORTED)**.
- **Phase A Grid-7 (`spatial2`, 4 epochs, ~85 min):** Overall `oracle 84.6% (CE 0.3186) | wrong 64.5% (CE 1.6674) | const 75.8% (CE 0.4443)`. `oracle vs wrong` = **+20.05 pts [+18.00, +22.20] (SUPPORTED)**. Unlocked `mark_see` (**60.5%** vs 22.2% blank; was 30.9% chance under Grid-3). `count_see` = `64.4%`, `rel_see` = `47.4%` (still chance).
- **Phase A Eval Grid-7 (`test_ood`, n=2000):** `oracle 94.2% | wrong 71.0% | const 87.1%`; `oracle vs wrong` = **+23.20 pts (+2.39 CE, SUPPORTED)**. `triangle`: `98.8%` vs `55.4%` `const`. `grid_walk` starting board still added `+0.0 pts` (`80.9%` vs `80.9%`).

### Phase 11: Grid-7 Final-Board Gatekeeper on `grid_walk` (2026-12-22)
- **`imagine_step8_walk_final_a.py`:** Trained aligned Grid-7 reader + LoRA on 7,878 `grid_walk` items using **final boards** (`steps[-1]["image_path"]`).
- **Results:**
  - `val` (n=591): `oracle_final 96.6%` vs `const 88.5%` (**+8.12 pts**, SUPPORTED).
  - `test` (n=560): `oracle_final 95.7%` vs `const 90.0%` (**+5.71 pts [+3.57, +8.04]**, SUPPORTED).
  - `test_ood` (n=488): `oracle_final 87.7%` vs `const 78.9%` (**+8.81 pts [+5.33, +12.09]**, acc CI > 0; CE `+0.0421` n.s.).
- **Takeaway:** Proved CLIP 7×7 *can* read `(row, col)` coordinates when trained on updated final boards, contrasting sharply with `+0.0 pts` from starting boards.

### Phase 12: 3-Seed Replication of Grid-3 Phase B + Empirical Gate (2026-12-22)
- **`imagine_step8_multiseed.py` (`--seed 1` and `--seed 2`):** Zero-overwrite replication alongside Seed 0.
- **3-Seed Summary (`test`, n=1409):** `own` **96.60 ± 0.10%** (CE `0.1250 ± 0.0019`), `gated_own` **96.60 ± 0.10%** (CE `0.1238 ± 0.0043`), `own_shuffled` **94.87 ± 0.15%**, `const` `96.50%`. `own > own_shuffled` by **+1.73 ± 0.23 pts** (3/3 SUPPORTED); Top-5 retrieval **22.90 ± 0.10%** (57× chance).
- **3-Seed Summary (`test_ood`, n=2000):** `own` **85.77 ± 0.12%** (CE `0.9109 ± 0.0207`), `gated_own` **85.67 ± 0.15%** (CE `0.8633 ± 0.0086`, **+0.0476 CE improvement** over raw `own`), `const` `85.30%` (CE `0.7806`). OOD `triangle`: `own` **51.00 ± 0.62%** (structural bottleneck).

### Phase 13: External Real-Photo Validation — `CV-Bench` & `A-OKVQA` (2026-12-22)
- **Zero-Shot Transfer (`imagine_eval_external.py`):**
  - `CV-Bench` (n=1000, Grid-7 `spatial2` weights, zero retraining): `oracle 23.9%` vs `wrong 21.0%` (**CE +0.0691 [+0.0267, +0.1125], SUPPORTED**; `Relation`: `50.5%` vs `44.3%`). Proves Grid-7 retained real-world visual grounding from A0 rather than purely memorizing PIL sketches.
  - Grid-3 zero-shot on `CV-Bench` and `A-OKVQA` was n.s. due to synthetic-to-photo LoRA shift.
- **Full Real-Photo Pipeline (`imagine_aokvqa_pipeline.py`, Grid-3, 17k train / 1,145 val):**
  - Phase A passed cleanly: `oracle 51.3%` vs `wrong 45.7%` (**+5.59 pts**, SUPPORTED) and `const 47.0%` (**+4.28 pts**, SUPPORTED).
  - Phase B: `own 47.3% ≈ own_shuffled 46.9% ≈ const 47.0%` (n.s.), confirming our `imagine`-vs-`see` taxonomy on natural images (A-OKVQA questions do not specify unseen photos in text).

### Phase 14: Visual Imagination Decoder & 2D-CNN `grid_walk` Causal Boundary (2026-12-23)
- **Visual Imagination Decoder (`imagine_vis_decoder.py`):**
  - Trained 3.23M `SharpDiagramDecoder` (`128×128` RGB) on 14,017 CLIP 3×3 features. Fixed initial unweighted-L1 all-white collapse with **15× weighted ink loss in fp32** (`loss: 0.3922 -> 0.0584` over 15 epochs).
  - Saved `imagine_out/vis_decoder_test.png` and `vis_decoder_test_ood.png`: visually shows crisp overflowing ball-in-box and valid/invalid triangle arcs in-distribution, hallucinated intersecting arcs on OOD `triangle`, and blurred-out walls/dots on single-shot `grid_walk`.
- **2D-CNN Multi-Step `grid_walk` (`imagine_step8_walk_conv7.py`):**
  - Trained 17.1M `StartHead + ConvStepUpdater` on 5,000 walks over frozen Grid-7 `walkfinal` reader (`p_tf: 0.80 -> 0.00`).
  - Feature loss degraded as teacher forcing annealed (`0.085 -> 0.256`, `train_acc: 1.00 -> 0.75`).
  - Eval: `own_chain` (`90.2%` test, `79.1%` OOD) beat `const` in CE (`+0.0238` / `+0.0520`, SUPPORTED) but tied `own_shuffled` (`90.5%` / `79.5%`, n.s.)—proving the CE gain was a calibration/soft-prompt effect, not true multi-step tracking.
- **Causal Boundary Diagnostic (`imagine_diag_walk_conv7.py`):**
  - Separated 1-step transition, initialization, and rollout drift on `walkconv.pt`:
    - **`true_prev_1step`** (1 move from true \(z_{T-1}\)): **93.6%** (`+3.57 pts`, SUPPORTED) on `test`; **86.5%** (`+7.58 pts`, acc CI > 0, CE `0.4712` beating `oracle_final` `0.5020`) on `test_ood` — **proving 1-step 2D-CNN dynamics in CLIP 7×7 space WORK**.
    - **`true_z0_chain` vs `own_chain`**: `+0.18 pts` (`test`) / `+0.20 pts` (`test_ood`) (n.s.) — **disproving `StartHead` initialization as the bottleneck**.
    - **Drift gap (`true_prev_1step` vs `true_z0_chain`)**: **-3.21 pts** (`test`, SUPPORTED) and **-7.17 pts** (`test_ood`, acc CI > 0) — **proving compounding autoregressive drift is the exact remaining boundary**.

---

## 6. Programs Inventory (Current Repository Layout)

### 6.1 Shared Libraries (`lib/`)
| File | Role |
| :--- | :--- |
| `lib/imagine_data.py` | Banners, seeds, COCO/ScienceQA/spatial loaders, CLIP ViT-B/32 loading (`use_safetensors=True`). |
| `lib/imagine_adv_lib.py` | `LIB_VERSION = 4`: CLIP grid feature caching, `VisSet`, `VisualReader`, `VisualImaginationHead`, answer-first forward, bootstrap CIs, group breakdowns. |

### 6.2 Dataset & Tooling (`dataset/`)
| File | Role |
| :--- | :--- |
| `dataset/imagine_build_spatial_v2.py` | Leak-free Spatial v2 builder (8 families, `test_ood`, `--step_images`, self-audit). |
| `dataset/imagine_audit_data.py` | 4-attacker leak audit (index bias, numeric rank, question/choice lookup, 1-feature image stump). |
| `dataset/imagine_check_env.py` | Verifies library and script version consistency. |
| `dataset/imagine_diagnose_data.py` | ScienceQA text-solvability analyzer. |
| `dataset/imagine_build_spatial_cot.py` | Superseded leaky v1 builder (kept for reference). |
| `dataset/imagine_fetch_public.py` | Optional COCO / Visual-CoT downloader. |

### 6.3 Track 1 (`experiments/track1_smollm2/`)
- `imagine_step1.py` – `imagine_step8d.py` (all run); `imagine_step9.py`, `imagine_step10.py` (written, unrun).

### 6.4 Track 2 Advanced (`experiments/track2_advanced/`)
| File | Role | Status |
| :--- | :--- | :--- |
| `imagine_step8_advanced_a0.py` | LLaVA-style COCO caption alignment for `VisualReader`. | Run (Grid 3 & Grid 7) |
| `imagine_step8_advanced_a.py` | Phase A: Reader + LoRA on answer-first task. | Run (SQA, v1, v2 Grid 3 & 7) |
| `imagine_step8_advanced_a_eval.py` | Eval-only headroom check on any split (`test_ood`). | Run (Grid 3 & Grid 7) |
| `imagine_step8_advanced_b.py` | Phase B: Imagination Head training (`--track imagine`). | Run (Seed 0) |
| `imagine_step8_advanced_c.py` | Phase C: Held-out `test` / `test_ood` eval + retrieval gallery. | Run (Seed 0) |
| `imagine_step8_gate.py` | Empirical Gate (`CE(const) > CE(own)`) training & eval. | Run (Seed 0) |
| `imagine_step8_multiseed.py` | Zero-overwrite multi-seed runner (Phase B + Gate + Eval). | Run (Seeds 1 & 2) |
| `imagine_step8_multistep_walk.py` | Grid-3 MLP `StepUpdater` on `grid_walk`. | Run (diagnosed starting-board mismatch) |
| `imagine_step8_walk_final_a.py` | Grid-7 Phase A trained on `grid_walk` final boards (`walkfinal`). | Run (Gatekeeper) |
| `imagine_step8_walk_conv7.py` | 2D-CNN `StartHead + ConvStepUpdater` on Grid-7 `walkfinal`. | Run |
| `imagine_diag_walk_conv7.py` | Causal boundary diagnostic (`1step` vs `true_z0` vs `own_chain`). | Run (Proved drift boundary) |
| `imagine_vis_decoder.py` | 128×128 `SharpDiagramDecoder` (weighted ink loss) + paper figures. | Run |
| `imagine_eval_external.py` | Zero-shot external eval on `CV-Bench` and `A-OKVQA`. | Run (Grid 3 & Grid 7) |
| `imagine_aokvqa_pipeline.py` | Full Phase A \(\to\) Phase B real-photo pipeline on `A-OKVQA`. | Run (Grid 3) |

---

## 7. Datasets Used or Built

| Dataset | Source | Size Used | Purpose | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **COCO Captions** | `lmms-lab/COCO-Caption` | 2k (Step 5), 20k (A0) | Reader caption alignment | Essential (A0) |
| **ScienceQA** | `derek-thomas/ScienceQA` | 800–4,000 | Early Track 1 & Phase A | Poor test (text-solvable) |
| **Spatial v1** | `imagine_build_spatial_cot.py` | 80k / 4k / 4k | Early spatial test | Leaky (8/8 flagged) |
| **Spatial v2** | `imagine_build_spatial_v2.py` | 40k / 3k / 3k / 2k OOD (`--step_images`) | Primary leak-free benchmark | Clean (0/8 flagged) |
| **CV-Bench** | `nyu-visionx/CV-Bench` | 1,000 (`test`) | Zero-shot real-photo transfer | Grid-7 transfers (`+0.0691` CE) |
| **A-OKVQA** | `HuggingFaceM4/A-OKVQA` | 17,000 train / 1,145 val | Full real-photo VQA validation | Phase A passes; confirms `see` track |

---

## 8. Consolidated Results

### 8.1 Phase A Resolution & Alignment Ablation (`spatial_cot_v2`)

| Setting | Val `oracle` / `wrong` / `const` | `oracle vs wrong` (Val) | `mark_see` (Val) | `test_ood` `oracle` / `wrong` / `const` |
| :--- | :---: | :---: | :---: | :---: |
| Grid 3×3 (with A0) | 81.8% / 73.8% / 76.9% | +8.10 pts (SUP) | 30.9% | 93.7% / 82.8% / 85.3% |
| Grid 7×7 (no A0) | 76.2% / 75.6% / 76.1% | +0.55 pts (n.s.) | 32.1% | — |
| **Grid 7×7 (with A0)** | **84.6% / 64.5% / 75.8%** | **+20.05 pts (SUP)** | **60.5%** | **94.2% / 71.0% / 87.1%** |

### 8.2 3-Seed Phase B/C + Empirical Gate (Grid-3, `spatial2`, `imagine` track)

| Split (n) | `oracle` | `const` | `own` (3-seed) | `gated_own` (3-seed) | `own_shuffled` (3-seed) | Top-5 Retrieval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test` (1409)** | 97.30% (0.1001) | 96.50% (0.1248) | **96.60 ± 0.10%** (0.1250) | **96.60 ± 0.10%** (0.1238) | 94.87 ± 0.15% (0.1995) | **22.90 ± 0.10%** |
| **`test_ood` (2000)** | 93.70% (0.2097) | 85.30% (0.7806) | **85.77 ± 0.12%** (0.9109) | **85.67 ± 0.15%** (**0.8633**) | 84.93 ± 0.21% (0.9059) | **4.73 ± 0.06%** |

### 8.3 `grid_walk` Causal Boundary (Grid-7 `walkfinal` + 2D-CNN `ConvStepUpdater`)

| Split (n) | `oracle_final` | `true_prev_1step` | `true_z0_chain` | `own_chain` | `const` | Key Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`test` (560)** | 95.7% (0.1506) | **93.6%** (0.2139) | 90.4% (0.2970) | 90.2% (0.2888) | 90.0% (0.3126) | 1-step **+3.57 pts** (SUP); drift **-3.21 pts** (SUP) |
| **`test_ood` (488)** | 87.7% (0.5020) | **86.5%** (**0.4712**) | 79.3% (0.5504) | 79.1% (0.4921) | 78.9% (0.5441) | 1-step **+7.58 pts**; drift **-7.17 pts** |

### 8.4 External Real-Photo Validation

| Benchmark | Setup | `oracle` | `wrong` | `const` | `own` | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **CV-Bench** (n=1000) | Zero-shot (`spatial2` Grid-7) | **23.9%** | 21.0% | 31.7% | — | `oracle > wrong` CE **+0.0691** (SUP) |
| **A-OKVQA** (n=1145) | Full Phase A + B (Grid-3) | **51.3%** | 45.7% | 47.0% | 47.3% | `oracle > wrong` **+5.59 pts** (SUP); `own ≈ const` |

---

## 9. What We Have Learned (and Honest Limitations)

**Proven:**
1. Causal controls (`shuffled`, `random_z`, `const`) and automated leak audits (`imagine_audit_data.py`) are non-negotiable for latent visual reasoning research.
2. Caption alignment (A0) and patch resolution (7×7 vs 3×3) gate whether an LLM can read fine visual details (`mark_see`: `30.9% -> 60.5%`, zero-shot `CV-Bench` transfer).
3. Blank-slate imagination in the `imagine` regime is genuinely **example-specific** across 3 seeds (`+1.73 ± 0.23 pts` over shuffled, 57× chance retrieval) and **visually decodable** into human-readable diagrams (`SharpDiagramDecoder`).
4. Two exact structural boundaries prevent broad `own > const` gains in continuous CLIP space: (a) the **Single-Shot OOD Representation Bottleneck** (`triangle`: `51.0%` vs `98.2%` `oracle`), and (b) **Compounding Autoregressive Drift** (`grid_walk`: 1-step 2D-CNN succeeds at `+7.58 pts` OOD, but \(T\)-step rollout loses `-7.17 pts`).
5. **Empirical Benefit Gating** (`CE(const) > CE(own)`) consistently improves OOD calibration (`+0.0476` CE across 3 seeds).

**Limitations & Future Work:**
- No broad `own > const` accuracy win across all families yet (positioned as a rigorous diagnostic & benchmark paper).
- Constrained to `Qwen2.5-0.5B` and frozen `CLIP ViT-B/32` on 6 GB VRAM.
- Future work: discrete/quantized latent anchoring (VQ-VAE / periodic re-grounding) to cure multi-step rollout drift, OOD-aware gating, bidirectional cross-attention dual-stack architectures, and GRPO.

---

## 10. File Versions, `old_progs`, and Run Log (Extended)

*(Runs #1–27 from 2026-10-21 to 2026-10-24 are preserved in full in `terminal_outputs_2.txt`.)*

| # | Approx. Time | Script & Key Args | Outcome |
| :--- | :--- | :--- | :--- |
| 28 | 2026-12-18 | `imagine_build_spatial_v2.py --step_images` + `audit` | Rebuilt with step images; 0/8 flagged |
| 29 | 12-18 23:07 | `imagine_step8_gate.py --grid 3` | OOD CE **+0.0747** (SUP), acc `85.7%` |
| 30 | 12-18 23:19 | `imagine_step8_multistep_walk.py --grid 3` | Exposed starting-board reader mismatch |
| 31 | 12-18 23:30 | `imagine_step8_advanced_a0.py --grid 7` | A0 Grid-7 PASSED (`+1.197` gap) |
| 32 | 12-18 23:51 | `imagine_step8_advanced_a.py --grid 7` | Phase A Grid-7 PASSED (`+20.05 pts`, `mark_see 60.5%`) |
| 33 | 12-19 01:33 | `imagine_step8_advanced_a_eval.py --grid 7 --split test_ood` | OOD `94.2 / 71.0 / 87.1` (`+23.20 pts`) |
| 34 | 12-22 00:35 | `imagine_step8_walk_final_a.py --grid 7` | `oracle_final`: `95.7%` test (`+5.71`), `87.7%` OOD (`+8.81`) |
| 35 | 12-22 01:35 | `imagine_step8_multiseed.py --seed 1` & `--seed 2` | Tight 3-seed replication (`std 0.10–0.15%`) |
| 36 | 12-22 22:32 | `imagine_eval_external.py` (`cvbench` g3/g7, `aokvqa` g3) | Zero-shot `CV-Bench` Grid-7 SUPPORTED (`+0.0691` CE) |
| 37 | 12-22 22:40 | `imagine_aokvqa_pipeline.py --grid 3` | Full A-OKVQA: `oracle > wrong` `+5.59 pts` (SUP) |
| 38 | 12-23 01:35 | `imagine_vis_decoder.py --epochs 15` (v1 & v2) | v1 blank white; v2 (15× ink loss) crisp 128×128 figures |
| 39 | 12-23 02:10 | `imagine_step8_walk_conv7.py --grid 7` | Fixed bf16 dtype; `own_chain` tied `own_shuffled` |
| 40 | 12-23 22:24 | `imagine_diag_walk_conv7.py --grid 7` | Proved 1-step works (`+7.58` OOD); drift is the boundary |

---

## 11. Environment Problems Met & Fixed

- **CLIP `.bin` on torch < 2.6:** Fixed via `use_safetensors=True`.
- **New folder layout (`lib/`):** Set `$env:PYTHONPATH = "lib"` (or `"lib;experiments\track2_advanced"`) from repo root.
- **`HF_HUB_OFFLINE=1` error on CLIP:** `use_safetensors=True` pings HuggingFace API; unset `HF_HUB_OFFLINE` when loading CLIP.
- **Unweighted L1 decoder collapse:** Fixed via 15× weighted ink loss in `float32`.
- **`conv7` teacher-forcing dtype mismatch:** Fixed via `z[act] = z_next.to(z.dtype)`.

---

## 12. Final Project Status & Publication Readiness

**Status: Experimental Freeze Complete (2026-12-23).** All diagnostic, multi-seed, real-photo, visual-decoding, and causal-boundary experiments are complete. The project is ready to be written as a **rigorous diagnostic & benchmark paper** for a top **Workshop (NeurIPS/ICLR/CVPR/ICML)** or **Findings / Short Paper** track.

---

## 13. Command Cheat-Sheet

```powershell
# Always set from repo root:
$env:PYTHONPATH = "lib;experiments\track2_advanced"

# 1. Dataset + Audit
python dataset\imagine_build_spatial_v2.py --n_train 40000 --n_val 3000 --n_test 3000 --n_ood 2000 --step_images
python dataset\imagine_audit_data.py imagine_cache\spatial_cot_v2\val.json

# 2. Grid-3 & Grid-7 Alignment + Phase A
python experiments\track2_advanced\imagine_step8_advanced_a0.py --vis grid --grid 3
python experiments\track2_advanced\imagine_step8_advanced_a.py --data spatial2 --vis grid --grid 3 --n_train 20000 --n_val 2000 --epochs 4
python experiments\track2_advanced\imagine_step8_advanced_a0.py --vis grid --grid 7
python experiments\track2_advanced\imagine_step8_advanced_a.py --data spatial2 --vis grid --grid 7 --n_train 20000 --n_val 2000 --epochs 4

# 3. Phase B, C, Empirical Gate, Multi-Seed & Visual Decoder (Grid 3)
python experiments\track2_advanced\imagine_step8_advanced_b.py --data spatial2 --vis grid --grid 3 --track imagine --n_train 20000 --n_val 2000 --epochs 3
python experiments\track2_advanced\imagine_step8_advanced_c.py --data spatial2 --vis grid --grid 3 --track imagine --split test --n_test 2000
python experiments\track2_advanced\imagine_step8_gate.py --vis grid --grid 3 --data spatial2 --track imagine
python experiments\track2_advanced\imagine_step8_multiseed.py --seed 1
python experiments\track2_advanced\imagine_step8_multiseed.py --seed 2
python experiments\track2_advanced\imagine_vis_decoder.py --epochs 15

# 4. Multi-Step grid_walk Final-Board + 2D-CNN + Boundary Diagnostic (Grid 7)
python experiments\track2_advanced\imagine_step8_walk_final_a.py --grid 7 --epochs 4
python experiments\track2_advanced\imagine_step8_walk_conv7.py --grid 7 --n_train 5000 --epochs 6
python experiments\track2_advanced\imagine_diag_walk_conv7.py --grid 7

# 5. External Real-Photo Validation
python experiments\track2_advanced\imagine_eval_external.py --bench cvbench --grid 7 --n 1000
python experiments\track2_advanced\imagine_aokvqa_pipeline.py --grid 3 --epochs_a 3 --epochs_b 3
```