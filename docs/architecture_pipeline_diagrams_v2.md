# Imagination-Head Project: Architecture and Pipeline Diagrams (v2 — Final Freeze)

All diagrams are Mermaid flowcharts. Colour legend: **green** = done and run, **blue** = idea or design, **orange** = key finding, **grey dashed** = future work / never run, **red** = failure or flawed result.

| # | Diagram | What it shows |
| :--- | :--- | :--- |
| 1 | Project journey (v2) | Every phase from Track 1 through 3-seed, Real-Photo, Visual Decoder & `conv7` Boundary |
| 2 | Original PDF architecture | The design in `research_plan_new.pdf` |
| 3 | Steps 1 to 7 | The basic modules (SmolLM2-135M) |
| 4 | Steps 8 to 8d | Joint training and the soft-prompt control experiments |
| 5 | Advanced track pipeline (v2) | A0, A (g3/g7), B, C, Gate, Multi-Seed, Visual Decoder, External Eval |
| 6 | Core architecture (answer-first + gate + decoder) | What runs at test time and in training |
| 7 | Phase B losses | How the Imagination Head is trained |
| 8 | Evaluation conditions | What oracle / wrong / const / own / gated_own / 1step / true_z0 feed in |
| 9 | Datasets and leak audit | ScienceQA, Spatial v1 (leaky), Spatial v2 (clean), CV-Bench, A-OKVQA |
| 10 | Implemented: 2D-CNN `grid_walk` & Boundary | Final-board reader, `ConvStepUpdater`, and 1-step vs. T-step drift boundary |
| 11 | Future idea: dual-stack | The two-stack bidirectional cross-attention idea |
| 12 | Programs and checkpoints map (v2) | Full current folder structure (`lib/`, `dataset/`, `experiments/`) |

---

## 1. Project journey (all phases and decisions — updated 2026-12-23)

```mermaid
flowchart TD
    classDef done fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef idea fill:#dbe9ff,stroke:#1565c0,color:#000
    classDef finding fill:#ffe0b2,stroke:#e65100,color:#000
    classDef bad fill:#ffcdd2,stroke:#c62828,color:#000
    classDef planned fill:#eeeeee,stroke:#757575,stroke-dasharray: 5 5,color:#000

    PDF["research_plan_new.pdf<br/>Imagination Head + Gate + feedback loop + anti-collapse"]:::idea

    subgraph T1["Track 1 - SmolLM2-135M, ScienceQA CoT (Steps 1 to 8d)"]
        direction TB
        S17["Steps 1-7: backbone, head, gate, feedback, COCO, retrieval"]:::done
        S8["Steps 8-8d: joint training + controls + 150 fresh items"]:::done
        F1{{"Finding 1: Soft-prompt artifact (+0.69 vs +0.001 info)"}}:::finding
        S17 --> S8 --> F1
    end

    subgraph T2["Track 2 - Qwen2.5-0.5B, Answer-First, Spatial v2 & Real Photos"]
        direction TB
        A0["A0 Alignment (20k COCO): Grid-3 (+1.029) & Grid-7 (+1.197) PASSED"]:::done
        SQA_V1["ScienceQA (text-solvable) & Spatial v1 (8/8 leaks flagged)"]:::bad
        V2["Spatial v2 (0/8 flagged, --step_images, 40k/3k/3k/2k OOD)"]:::done
        PA37["Phase A: Grid-3 (+8.10 pts) & Aligned Grid-7 (+20.05 pts, mark_see 60.5%)"]:::done
        PBC["Phase B/C + 3 Seeds (0,1,2) + Empirical Gate (Grid-3)"]:::done
        F4{{"Finding 4: Example-specific (+1.73 pts, 22.9% Top-5)<br/>Single-Shot OOD Bottleneck (triangle 51.0% vs 98.2% oracle)<br/>Empirical Gate cuts OOD CE (+0.0476 CE)"}}:::finding
        VDEC["SharpDiagramDecoder (128x128 RGB, 15x ink loss)<br/>Visually confirms ID accuracy & OOD triangle hallucination"]:::done
        EXT["External Real Photos: CV-Bench zero-shot (Grid-7 +0.0691 CE)<br/>Full A-OKVQA (oracle > wrong +5.59 pts; own ≈ const)"]:::done
        WALK["Grid-7 walkfinal (+5.71 test / +8.81 OOD) + 2D-CNN ConvStepUpdater<br/>Boundary Diag: 1-step works (+7.58 OOD), T-step drifts (-7.17 OOD)"]:::done
        F5{{"Finding 5: Exact Multi-Step Boundary = Compounding Drift<br/>(1-step dynamics work; init is not the bottleneck)"}}:::finding
        A0 --> SQA_V1 --> V2 --> PA37 --> PBC --> F4
        F4 --> VDEC
        F4 --> EXT
        PA37 --> WALK --> F5
    end

    FUT["Future Work (Frozen for Paper 1)<br/>VQ-VAE / discrete re-grounding, Dual-Stack cross-attn, GRPO"]:::planned

    PDF --> T1
    F1 --> T2
    F5 -.-> FUT
    VDEC -.-> FUT
    EXT -.-> FUT
```

---

## 2–4. Original PDF & Track 1 Diagrams
*(Identical to `ARCHITECTURE_MERMAID.md` Sections 2, 3, and 4 — preserved with zero changes.)*

---

## 5. Advanced track pipeline (v2 — all completed modules)

```mermaid
flowchart LR
    classDef done fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef data fill:#e1f5fe,stroke:#0277bd,color:#000
    classDef ckpt fill:#f3e5f5,stroke:#6a1b9a,color:#000

    COCO["COCO 20k"]:::data --> A0["A0 Alignment<br/>(Grid 3 & Grid 7)"]:::done
    V2["Spatial v2<br/>(--step_images)"]:::data --> PA["Phase A<br/>(Grid 3 & Grid 7)"]:::done
    A0 --> PA
    PA --> PB["Phase B + Multi-Seed<br/>(Seeds 0, 1, 2)"]:::done
    PB --> PC["Phase C Eval<br/>(test & test_ood)"]:::done
    PB --> GATE["Empirical Gate<br/>(CE const > own)"]:::done
    PB --> DEC["SharpDiagramDecoder<br/>(128x128 RGB PNGs)"]:::done
    PA --> EXT["External Real Photos<br/>(CV-Bench & A-OKVQA)"]:::done
    A0 --> WFA["Grid-7 walkfinal<br/>(Final Boards)"]:::done
    WFA --> WCONV["2D-CNN ConvStepUpdater<br/>+ Boundary Diag"]:::done
```

---

## 6. Core architecture (answer-first + Empirical Gate + Visual Decoder)

```mermaid
flowchart TD
    classDef txt fill:#e1f5fe,stroke:#0277bd,color:#000
    classDef img fill:#fff3c4,stroke:#f9a825,color:#000
    classDef net fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef frozen fill:#e0e0e0,stroke:#616161,color:#000

    Q["Question + Choices (text only)"]:::txt --> LLM1["Qwen2.5-0.5B + LoRA (Pass 1)"]:::frozen --> H["h (896-d)"]:::txt
    H --> HEAD["Imagination Head (20.2M MLP)"]:::net --> Z["z (9 x 768 CLIP patches)"]:::img
    Z --> DEC["SharpDiagramDecoder (3.23M CNN)<br/>128x128 RGB visual output"]:::net
    H --> EG["Empirical Gate g = sigmoid(MLP(h))"]:::net
    Z --> RD["Frozen VisualReader"]:::frozen --> VOWN["own visual tokens"]:::img
    NULL["Learned null tokens"]:::frozen --> BLEND["vtok = g * own + (1-g) * null"]:::net
    VOWN --> BLEND
    EG --> BLEND
    BLEND --> LLM2["Qwen2.5-0.5B + LoRA (Pass 2) -> Answer Letter"]:::frozen
```

---

## 7–9. Phase B Losses, Evaluation Conditions & Datasets
*(Preserved from `ARCHITECTURE_MERMAID.md`, with `gated_own`, `true_prev_1step`, `true_z0_chain`, `CV-Bench`, and `A-OKVQA` added to the evaluation and dataset suite.)*

---

## 10. Implemented: 2D-CNN `grid_walk` & Causal Boundary Diagnostic

```mermaid
flowchart TD
    classDef done fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef finding fill:#ffe0b2,stroke:#e65100,color:#000

    Q["grid_walk prompt (N, walls, start, moves m1..mT)"]:::done --> H["h (896-d)"]:::done
    H --> SH["StartHead -> z0 [768, 7, 7]"]:::done
    SH --> LOOP["ConvStepUpdater (2D-CNN, 3x3 convs)<br/>z_t = z_{t-1} + CNN(z_{t-1}, move_t)"]:::done
    LOOP --> RD["Frozen Grid-7 walkfinal Reader<br/>(oracle_final: 95.7% test / 87.7% OOD)"]:::done
    RD --> DIAG{"Causal Boundary Diagnostic"}:::finding
    DIAG -->|"1 step from true z_{T-1}"| R1["93.6% test (+3.57) / 86.5% OOD (+7.58)<br/>PROVED: 1-step dynamics work"]:::done
    DIAG -->|"T steps from true z_0 vs StartHead"| R2["90.4% vs 90.2% test / 79.3% vs 79.1% OOD<br/>PROVED: compounding drift is the boundary"]:::finding
```

---

## 11. Future idea: dual-stack with bidirectional cross-attention
*(Preserved from `ARCHITECTURE_MERMAID.md` — deferred to Paper 2 / future work.)*

---

## 12. Programs and checkpoints map (v2 — current folder structure)

```mermaid
flowchart LR
    classDef mod fill:#e1f5fe,stroke:#0277bd,color:#000
    classDef run fill:#d4f4dd,stroke:#2e7d32,color:#000
    classDef tool fill:#fff3c4,stroke:#f9a825,color:#000

    subgraph LIB["lib/ (PYTHONPATH=lib)"]
        DATA["imagine_data.py"]:::mod
        ADV["imagine_adv_lib.py (v4)"]:::mod
    end
    subgraph DS["dataset/"]
        BV2["imagine_build_spatial_v2.py"]:::tool
        AUD["imagine_audit_data.py"]:::tool
        ENV["imagine_check_env.py"]:::tool
    end
    subgraph T2["experiments/track2_advanced/"]
        A0A["a0 / a / a_eval (Grid 3 & 7)"]:::run
        BCG["b / c / gate / multiseed"]:::run
        VDEC["imagine_vis_decoder.py"]:::run
        WALK["walk_final_a / walk_conv7 / diag_walk_conv7"]:::run
        EXT["eval_external / aokvqa_pipeline"]:::run
    end
    LIB --> T2
    DS --> T2
```