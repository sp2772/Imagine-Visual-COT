# experiments/track2_advanced/imagine_diag_walk_conv7.py
# Causal boundary diagnostic for Grid-7 2D-Conv grid_walk (zero training, ~2 min).
# Separates: (1) StartHead initialization error, (2) 1-step transition error, (3) multi-step drift.
import argparse, os, torch, torch.nn.functional as F
from collections import defaultdict
from imagine_adv_lib import *
from imagine_step8_walk_conv7 import StartHead, ConvStepUpdater, to_tokens, to_grid, load_walk_steps, MOVE_ID

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--grid", type=int, default=7)
    a = ap.parse_args(); set_seed(0)

    tag = f"{short(a.model)}_grid{a.grid}"
    srcA = f"{CKPT}/adv_a_{tag}_walkfinal"
    srcW = f"{CKPT}/adv_walkconv_{tag}/walkconv.pt"
    if not os.path.exists(srcW):
        raise SystemExit(f"Missing {srcW}. Run imagine_step8_walk_conv7.py first.")

    banner("DIAG-1: load frozen Grid-7 walkfinal reader + trained StartHead & ConvStepUpdater")
    tok, model = load_lm(a.model); d_model = model.config.hidden_size
    ckA = torch.load(f"{srcA}/reader.pt")
    reader = VisualReader(ckA["d_v"], ckA["n_tok"], d_model, ckA["emb_rms"]).to(dev)
    reader.load_state_dict(ckA["reader"])
    pm = load_lora(model, f"{srcA}/lora", trainable=False); parts = lm_parts(pm)
    pm.eval(); reader.eval()

    ckW = torch.load(srcW)
    start_head = StartHead(d_model, ckA["d_v"], a.grid).to(dev)
    updater = ConvStepUpdater(ckA["d_v"]).to(dev)
    start_head.load_state_dict(ckW["start_head"]); updater.load_state_dict(ckW["updater"])
    start_head.eval(); updater.eval()
    ans_ids, letter_ids = answer_tokens(tok)

    for split in ("test", "test_ood"):
        banner(f"DIAG-2: causal boundary evaluation on {split}")
        te, fte, ste = load_walk_steps(split, None, a.grid)
        tokenize_items(tok, te)
        H = prompt_hidden(parts, te, desc=f"hidden ({split})")
        off = len(te) // 2

        @torch.no_grad()
        def rollout_from_own(idx):
            z = start_head(H[torch.as_tensor(idx)].to(dev)); batch = [te[j] for j in idx]
            for t in range(max(len(it["spec"]["moves"]) for it in batch)):
                act = [m for m, it in enumerate(batch) if t < len(it["spec"]["moves"])]
                if not act: break
                mv = torch.tensor([MOVE_ID[batch[m]["spec"]["moves"][t]] for m in act], device=dev)
                z[act] = updater(z[act], mv)
            return reader(to_tokens(z))

        @torch.no_grad()
        def rollout_from_true_z0(idx):
            # Tests ConvStepUpdater alone: starts from TRUE z_0, rolls out all T moves
            z0 = torch.stack([F.layer_norm(fte[ste[j][0]].float(), (ckA["d_v"],)) for j in idx]).to(dev)
            z = to_grid(z0, a.grid); batch = [te[j] for j in idx]
            for t in range(max(len(it["spec"]["moves"]) for it in batch)):
                act = [m for m, it in enumerate(batch) if t < len(it["spec"]["moves"])]
                if not act: break
                mv = torch.tensor([MOVE_ID[batch[m]["spec"]["moves"][t]] for m in act], device=dev)
                z[act] = updater(z[act], mv)
            return reader(to_tokens(z))

        @torch.no_grad()
        def one_step_from_true_prev(idx):
            # Tests 1-step local transition: starts from TRUE z_{T-1}, takes only the final move m_T
            zp = torch.stack([F.layer_norm(fte[ste[j][0] + ste[j][1] - 2].float(), (ckA["d_v"],)) for j in idx]).to(dev)
            mv = torch.tensor([MOVE_ID[te[j]["spec"]["moves"][-1]] for j in idx], device=dev)
            z_fin = updater(to_grid(zp, a.grid), mv)
            return reader(to_tokens(z_fin))

        conds = {
            "oracle_final":    lambda idx: reader(torch.stack([fte[ste[j][0] + ste[j][1] - 1].float() for j in idx]).to(dev)),
            "true_prev_1step": one_step_from_true_prev,
            "true_z0_chain":   rollout_from_true_z0,
            "own_chain":       rollout_from_own,
            "own_shuffled":    lambda idx: rollout_from_own([(j + off) % len(te) for j in idx]),
            "const":           lambda idx: reader(torch.stack([fte[ste[j][0]].float() for j in idx]).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev)),
        }

        with torch.no_grad():
            res = eval_conditions(parts, te, ans_ids, letter_ids, conds, desc=f"diag {split}")
        summarize(res, te, f"BOUNDARY TEST: {split} (n={len(te)})")
        contrast(res, "1-step works vs blank        (const - 1step)", "true_prev_1step", "const")
        contrast(res, "true_z0_chain vs blank       (const - true_z0)", "true_z0_chain", "const")
        contrast(res, "init gap: true_z0 vs own     (own - true_z0)", "true_z0_chain", "own_chain")
        contrast(res, "drift gap: 1step vs true_z0  (true_z0 - 1step)", "true_prev_1step", "true_z0_chain")

        # Accuracy stratified by walk length T
        by_T = defaultdict(list)
        for j, it in enumerate(te): by_T[len(it["spec"]["moves"])].append(j)
        print(f"\n  -- accuracy by walk length T (oracle_final | 1step | true_z0 | own_chain | const)")
        for T in sorted(by_T):
            ix = by_T[T]
            cols = [sum(res[k]["ok"][j] for j in ix) / len(ix) * 100 for k in ("oracle_final", "true_prev_1step", "true_z0_chain", "own_chain", "const")]
            print(f"     T={T:2d} (n={len(ix):3d})   " + "   ".join(f"{c:5.1f}%" for c in cols))

    print("\nCONV7 BOUNDARY DIAGNOSTIC OK")

if __name__ == "__main__":
    main()