# Running the Project

> [!IMPORTANT]
> **Always run every script from the project root directory** (`Imagine_Visual_COT/`) and set `PYTHONPATH` so imports from `lib/` and `experiments/track2_advanced/` resolve cleanly.

```powershell
cd path\to\Imagine_Visual_COT
$env:PYTHONPATH = "lib;experiments\track2_advanced"
```

---

## Environment Setup

```powershell
pip install -r requirements.txt
python dataset\imagine_check_env.py
```

**Hardware:** Windows 11, NVIDIA RTX 3050 6 GB VRAM, 24 GB RAM, Python 3.9, PyTorch 2.5.1+cu121.  
*(If you hit CUDA OOM on 6 GB VRAM, add `--micro_bs 4 --accum 4`.)*

---

## Step 0 — Build & Audit `spatial_cot_v2` (with Step Images)

```powershell
python dataset\imagine_build_spatial_v2.py --n_train 40000 --n_val 3000 --n_test 3000 --n_ood 2000 --step_images
python dataset\imagine_audit_data.py imagine_cache\spatial_cot_v2\val.json
```

---

## Track 2 — Main Pipeline (Grid 3×3: A0 → A → B → C → Gate → Multi-Seed → Decoder)

```powershell
# 1. Align Reader on 20k COCO captions (~8 min)
python experiments\track2_advanced\imagine_step8_advanced_a0.py --vis grid --grid 3

# 2. Phase A: Reader + LoRA (~72 min)
python experiments\track2_advanced\imagine_step8_advanced_a.py --data spatial2 --vis grid --grid 3 --n_train 20000 --n_val 2000 --epochs 4

# 3. Phase B: Imagination Head (~52 min)
python experiments\track2_advanced\imagine_step8_advanced_b.py --data spatial2 --vis grid --grid 3 --track imagine --n_train 20000 --n_val 2000 --epochs 3

# 4. Phase C: Held-out test & test_ood + Retrieval Galleries
python experiments\track2_advanced\imagine_step8_advanced_c.py --data spatial2 --vis grid --grid 3 --track imagine --split test --n_test 2000
python experiments\track2_advanced\imagine_step8_advanced_c.py --data spatial2 --vis grid --grid 3 --track imagine --split test_ood --n_test 2000

# 5. Empirical Gate (~5 min)
python experiments\track2_advanced\imagine_step8_gate.py --vis grid --grid 3 --data spatial2 --track imagine

# 6. Zero-Overwrite 3-Seed Replication (Seeds 1 & 2, ~55 min each)
python experiments\track2_advanced\imagine_step8_multiseed.py --seed 1
python experiments\track2_advanced\imagine_step8_multiseed.py --seed 2

# 7. 128x128 Visual Imagination Decoder (~12 min) -> imagine_out\vis_decoder_*.png
python experiments\track2_advanced\imagine_vis_decoder.py --epochs 15
```

---

## Grid 7×7 Resolution Ablation & Multi-Step `grid_walk` Boundary

```powershell
# 1. Align Grid-7 Reader on COCO FIRST (~14 min)
python experiments\track2_advanced\imagine_step8_advanced_a0.py --vis grid --grid 7

# 2. Phase A Grid-7 (~85 min) + OOD Eval
python experiments\track2_advanced\imagine_step8_advanced_a.py --data spatial2 --vis grid --grid 7 --n_train 20000 --n_val 2000 --epochs 4
python experiments\track2_advanced\imagine_step8_advanced_a_eval.py --data spatial2 --vis grid --grid 7 --split test_ood --n 2000

# 3. Grid-7 Final-Board Gatekeeper on grid_walk (~36 min)
python experiments\track2_advanced\imagine_step8_walk_final_a.py --grid 7 --epochs 4

# 4. 2D-CNN Multi-Step grid_walk (~68 min) + Causal Boundary Diagnostic (~2 min)
python experiments\track2_advanced\imagine_step8_walk_conv7.py --grid 7 --n_train 5000 --epochs 6
python experiments\track2_advanced\imagine_diag_walk_conv7.py --grid 7
```

---

## External Real-Photo Validation (`CV-Bench` & `A-OKVQA`)

```powershell
# Zero-shot transfer check (no retraining)
python experiments\track2_advanced\imagine_eval_external.py --bench cvbench --grid 3 --n 1000
python experiments\track2_advanced\imagine_eval_external.py --bench cvbench --grid 7 --n 1000
python experiments\track2_advanced\imagine_eval_external.py --bench aokvqa --grid 3 --n 1145

# Full real-photo Phase A + B pipeline on A-OKVQA (~2 hours)
python experiments\track2_advanced\imagine_aokvqa_pipeline.py --grid 3 --epochs_a 3 --epochs_b 3
```

---

## Track 1 — Early SmolLM2-135M Experiments (Steps 1–8d)

```powershell
python experiments\track1_smollm2\imagine_step1.py   # through imagine_step8d.py
```

---

## Common Errors & Fixes

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: imagine_adv_lib` | `lib/` not on Python path | Run `$env:PYTHONPATH = "lib;experiments\track2_advanced"` |
| `OfflineModeIsEnabled` on CLIP | `use_safetensors=True` pings HF API | Run `Remove-Item Env:HF_HUB_OFFLINE -ErrorAction SilentlyContinue` |
| `ValueError: upgrade torch to >= 2.6` | `.bin` weights blocked on torch 2.5 | Fixed via `use_safetensors=True` in `lib/imagine_data.py` |
| Grid-7 Phase A fails (`+0.55 pts`) | Missing Grid-7 A0 checkpoint | Run `imagine_step8_advanced_a0.py --vis grid --grid 7` first |
| CUDA OOM on 6 GB VRAM | Batch size too large | Add `--micro_bs 4 --accum 4` |