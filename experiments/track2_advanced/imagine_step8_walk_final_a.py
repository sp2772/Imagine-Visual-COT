# experiments/track2_advanced/imagine_step8_walk_final_a.py
# Gatekeeper Phase A for grid_walk: trains the aligned Grid-7 reader + LoRA on the
# FINAL board image (steps[-1]["image_path"]) instead of the starting board.
# Goal: check if oracle_final jumps well above const (text-only) on test_ood.
import argparse, json, os, random, torch, torch.nn.functional as F
from tqdm import tqdm
from imagine_adv_lib import *

def load_walk_final(split, grid, n_max=None):
    items = [it for it in get_spatial_items(split, None, "spatial_cot_v2") if it["family"] == "grid_walk"]
    if n_max: items = items[:n_max]
    assert items and items[0]["steps"][-1]["image_path"] is not None, (
        "Final step images missing! Rebuild spatial_cot_v2 with --step_images first."
    )
    paths = [it["steps"][-1]["image_path"] for it in items]
    feats = clip_features(paths, grid, f"walkfinal_{split}{len(items)}")
    return items, VisSet(feats, "grid")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro_bs", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lr_lora", type=float, default=2e-4)
    ap.add_argument("--lr_reader", type=float, default=5e-4)
    ap.add_argument("--p_null", type=float, default=0.15)
    ap.add_argument("--w_contrast", type=float, default=0.0)
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    a = ap.parse_args(); set_seed(0)

    tag = f"{short(a.model)}_grid{a.grid}"
    out = f"{CKPT}/adv_a_{tag}_walkfinal"
    os.makedirs(out, exist_ok=True)

    banner(f"WF-A1: load grid_walk FINAL board images (grid={a.grid})")
    tr, vtr = load_walk_final("train", a.grid)
    va, vva = load_walk_final("val", a.grid)
    print(f"train {len(tr)} | val {len(va)} | visual tokens: {vtr.n_tok} x {vtr.d_v}")

    banner("WF-A2: model + aligned A0 reader")
    tok, model = load_lm(a.model); d_model = model.config.hidden_size
    emb_rms = model.get_input_embeddings().weight.float().pow(2).mean().sqrt().item()
    reader = VisualReader(vtr.d_v, vtr.n_tok, d_model, emb_rms).to(dev)

    init = f"{CKPT}/adv_a0_{tag}/reader.pt"
    if not os.path.exists(init):
        raise SystemExit(f"Missing A0 checkpoint at {init}. Run imagine_step8_advanced_a0.py --vis grid --grid {a.grid} first.")
    reader.load_state_dict(torch.load(init)["reader"])
    print("reader initialised from A0:", init)

    pm = attach_lora(model, a.r)
    parts = lm_parts(pm, grad_ckpt=not a.no_grad_ckpt)
    ans_ids, letter_ids = answer_tokens(tok)
    tokenize_items(tok, tr); tokenize_items(tok, va)

    def eval_split(items, vis, title):
        pm.eval(); reader.eval()
        off = len(items) // 2
        conds = {
            "oracle_final": lambda idx: reader(vis.get(idx).to(dev)),
            "wrong": lambda idx: reader(vis.get([(j + off) % len(items) for j in idx]).to(dev)),
            "const": lambda idx: reader(vis.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev)),
        }
        with torch.no_grad():
            res = eval_conditions(parts, items, ans_ids, letter_ids, conds, desc=title)
        summarize(res, items, title)
        contrast(res, "final board usable  (oracle_final vs wrong)", "oracle_final", "wrong")
        contrast(res, "final board vs text (oracle_final vs const)", "oracle_final", "const")
        torch.cuda.empty_cache()
        return res

    banner("WF-A3: BEFORE training")
    eval_split(va, vva, "val before")

    banner("WF-A4: training on grid_walk final boards")
    lora_params = [p for p in pm.parameters() if p.requires_grad]
    params = list(reader.parameters()) + lora_params
    opt = torch.optim.AdamW(
        [{"params": list(reader.parameters()), "lr": a.lr_reader}, {"params": lora_params, "lr": a.lr_lora}],
        weight_decay=0.01,
    )
    per_step = a.micro_bs * a.accum; steps = len(tr) // per_step
    sched = cosine_lr(opt, steps * a.epochs)

    for ep in range(a.epochs):
        pm.train(); reader.train(); order = list(range(len(tr))); random.shuffle(order)
        la, aa = [], []
        pbar = tqdm(range(steps), desc=f"epoch {ep+1}/{a.epochs}")
        for s in pbar:
            opt.zero_grad()
            for k in range(a.accum):
                idx = order[(s * a.accum + k) * a.micro_bs:(s * a.accum + k + 1) * a.micro_bs]
                batch = [tr[j] for j in idx]
                gold = torch.tensor([it["answer"] for it in batch], device=dev)
                null = torch.rand(len(idx), device=dev) < a.p_null
                with amp():
                    lg = answer_logits(parts, batch, reader(vtr.get(idx).to(dev), null), ans_ids, letter_ids)
                ce = F.cross_entropy(lg, gold, reduction="none"); loss = ce.mean()
                if a.w_contrast > 0:
                    idx_w = idx[1:] + idx[:1]
                    with amp():
                        lg_w = answer_logits(parts, batch, reader(vtr.get(idx_w).to(dev)), ans_ids, letter_ids)
                    ce_w = F.cross_entropy(lg_w, gold, reduction="none")
                    loss = loss + a.w_contrast * (F.relu(a.margin - (ce_w - ce)) * (~null).float()).mean()
                (loss / a.accum).backward()
                la.append(ce.mean().item()); aa.append((lg.argmax(1) == gold).float().mean().item())
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            pbar.set_postfix(loss=f"{sum(la[-20:])/len(la[-20:]):.3f}", acc=f"{sum(aa[-20:])/len(aa[-20:]):.3f}")

        eval_split(va, vva, f"val epoch {ep+1}")
        pm.save_pretrained(f"{out}/lora")
        torch.save({"reader": reader.state_dict(), "epoch": ep + 1, "d_v": vtr.d_v, "n_tok": vtr.n_tok, "emb_rms": emb_rms}, f"{out}/reader.pt")
        json.dump({"epoch": ep + 1, "args": vars(a)}, open(f"{out}/meta.json", "w"))

    banner("WF-A5: GATEKEEPER EVALUATION (test & test_ood)")
    te, vte = load_walk_final("test", a.grid); tokenize_items(tok, te)
    eval_split(te, vte, "TEST grid_walk (final board)")

    ood, vood = load_walk_final("test_ood", a.grid); tokenize_items(tok, ood)
    res_ood = eval_split(ood, vood, "TEST_OOD grid_walk (final board)")

    or_acc = sum(res_ood["oracle_final"]["ok"]) / len(ood) * 100
    co_acc = sum(res_ood["const"]["ok"]) / len(ood) * 100
    gap = or_acc - co_acc
    print(f"\nGATEKEEPER RESULT (test_ood): oracle_final={or_acc:.1f}% vs const={co_acc:.1f}% (gap {gap:+.1f} pts)")
    if or_acc >= 90.0 and gap >= 8.0:
        print("VERDICT: PASS -> CLIP 7x7 CAN read final grid_walk coordinates. Proceed to StepUpdater on top of this checkpoint.")
    else:
        print("VERDICT: FAIL -> CLIP 7x7 cannot reliably read (row, col) coordinates on 7x7/8x8 OOD boards. Stop grid_walk here and lock in your paper.")
    print(f"saved {out}\nSTEP 8-WALK-FINAL-A OK")

if __name__ == "__main__":
    main()