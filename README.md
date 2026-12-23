# Imagine: Latent Visual Imagination for LLM Reasoning

> **Can a language model reason better by *picturing* the problem — and what actually breaks when it tries?**
>
> This project implements, visualizes, and causally audits an **Imagination Head** for LLMs (`Qwen2.5-0.5B` + `CLIP ViT-B/32` patch tokens on a single 6 GB GPU). Images are used strictly as a training-time teacher signal; at test time, the model runs as a **blank-slate student** with no image input.

---

## Headline Results (Experimental Freeze — Dec 2026)

1. **Causal Controls & Leak-Free Benchmark (`spatial_cot_v2`):** Exposed the Track-1 soft-prompt artifact (`+0.69` soft-prompt vs `+0.001` visual info) and 8/8 dataset leaks in v1; built a leak-free 40k/3k/3k/2k OOD benchmark (0/8 flagged).
2. **Alignment & Resolution Ablation (Grid 3 vs. Grid 7):** Proved COCO caption alignment (`A0`) is mandatory (`+0.55 pts` without A0 vs. **+20.05 pts** with A0 on Grid-7) and 7×7 tokens unlock fine localization (`mark_see`: `30.9% -> 60.5%`).
3. **3-Seed Example-Specific Imagination (Grid 3):** Across 3 independent seeds (`0, 1, 2`), blank-slate `own` beats `own_shuffled` by **+1.73 ± 0.23 pts** on held-out `test` (3/3 SUPPORTED) and retrieves the exact diagram in Top-5 **22.90 ± 0.10%** of the time (57× chance).
4. **Visualized Single-Shot OOD Bottleneck (`SharpDiagramDecoder`):** On OOD `triangle`, `own` drops to **51.00 ± 0.62%** (chance) while `oracle` stays at **98.2%**. Our 128×128 pixel decoder visually renders blank-slate imaginations (`imagine_out/vis_decoder_test.png` & `vis_decoder_test_ood.png`), showing crisp overflowing balls and arcs in-distribution and hallucinated intersecting arcs OOD.
5. **Empirical Benefit Gating:** Training a gate on `CE(const) > CE(own)` cuts OOD Cross-Entropy error by ~37% across 3 seeds (`0.9109 -> 0.8633`) while preserving accuracy (`85.67%` vs `85.30%` `const`).
6. **External Real-Photo Validation:** Grid-7 `spatial2` weights transfer zero-shot to real **CV-Bench** photos (`oracle > wrong` CE `+0.0691`, SUPPORTED), and full training on 17k **A-OKVQA** photos passes Phase A (`+5.59 pts`, SUPPORTED).
7. **Multi-Step `grid_walk` Causal Boundary (2D-CNN Grid 7):** Updated final-board visuals add **+5.71 pts** (`test`) and **+8.81 pts** (`test_ood`) over text-only. A 2D-CNN `ConvStepUpdater` succeeds at **1-step** updates (`+3.57 pts` test, `+7.58 pts` OOD), proving **compounding autoregressive drift** (`-7.17 pts` over $T$ steps) is the exact remaining boundary.

---

## 3-Seed Summary Table (`spatial_cot_v2`, `imagine` track, Grid 3)

| Split (n) | `oracle` | `const` (text) | `own` (3-seed) | `gated_own` (3-seed) | `own_shuffled` | Top-5 Retrieval |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test` (1,409)** | 97.30% (0.100) | 96.50% (0.125) | **96.60 ± 0.10%** (0.125) | **96.60 ± 0.10%** (0.124) | 94.87 ± 0.15% | **22.90 ± 0.10%** |
| **`test_ood` (2,000)** | 93.70% (0.210) | 85.30% (0.781) | **85.77 ± 0.12%** (0.911) | **85.67 ± 0.15%** (**0.863**) | 84.93 ± 0.21% | **4.73 ± 0.06%** |

---

## Project Structure

```
Imagine_Visual_COT/
├── dataset/                       # Spatial v2 builder, 4-attacker leak audit, env checker
├── docs/                          # RESEARCH_SUMMARY_v5.md, ARCHITECTURE_MERMAID_v2.md, observations
├── experiments/
│   ├── track1_smollm2/            # SmolLM2-135M (Steps 1–10)
│   └── track2_advanced/           # Qwen2.5-0.5B (A0, A, B, C, Gate, Multi-Seed, Decoder, Walk-Conv7, External)
├── lib/                           # Shared modules (imagine_data.py, imagine_adv_lib.py)
├── imagine_ckpt/                  # Saved checkpoints
├── imagine_out/                   # Retrieval galleries & 128×128 decoded imagination figures
├── imagine_cache/                 # (gitignored) Generated datasets & cached CLIP features
├── RUNNING.md                     # Exact PowerShell commands for every experiment
└── requirements.txt
```

---

## Quickstart

Always run from the repository root with `PYTHONPATH` set to `lib`:

```powershell
$env:PYTHONPATH = "lib;experiments\track2_advanced"
pip install -r requirements.txt
python dataset\imagine_build_spatial_v2.py --n_train 40000 --n_val 3000 --n_test 3000 --n_ood 2000 --step_images
python dataset\imagine_audit_data.py imagine_cache\spatial_cot_v2\val.json
```

See **[RUNNING.md](RUNNING.md)** for full reproduction commands and **[docs/RESEARCH_SUMMARY_v5.md](docs/RESEARCH_SUMMARY_v5.md)** for the complete lab notebook.