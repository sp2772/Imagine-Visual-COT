# experiments/track2_advanced/imagine_step8_multistep_walk.py
# Multi-step recurrent imagination on grid_walk: z_0 (start board) -> z_1 -> ... -> z_T (final board)
# Requires spatial_cot_v2 rebuilt with --step_images.
import argparse, os, random, torch, torch.nn as nn, torch.nn.functional as F
from tqdm import tqdm
from imagine_adv_lib import *

MOVE_ID = {"up": 0, "down": 1, "left": 2, "right": 3}

class StepUpdater(nn.Module):
    """Recurrent board-state updater: (z_{t-1}, move_t) -> z_t in CLIP 3x3 patch space."""
    def __init__(self, n_tok, d_v, hidden=1024):
        super().__init__()
        self.n_tok, self.d_v = n_tok, d_v; dim = n_tok * d_v
        self.mv_emb = nn.Embedding(4, 128)
        self.net = nn.Sequential(nn.LayerNorm(dim + 128), nn.Linear(dim + 128, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, dim))
    def forward(self, z_prev, mv_idx):
        B = z_prev.size(0); x = torch.cat([z_prev.reshape(B, -1), self.mv_emb(mv_idx)], -1)
        return z_prev + self.net(x).view(B, self.n_tok, self.d_v)   # residual spatial update

def load_walk_split(split, n_max, grid):
    items = [it for it in get_spatial_items(split, None, "spatial_cot_v2") if it["family"] == "grid_walk"][:n_max]
    assert items and items[0]["steps"][1]["image_path"] is not None, "Rebuild spatial_cot_v2 with --step_images first!"
    paths, spans = [], []
    for it in items:
        s0 = len(paths); ps = [s["image_path"] for s in it["steps"]]
        paths += ps; spans.append((s0, len(ps)))
    feats = clip_features(paths, grid, f"walk_{split}{len(items)}")["grid"]  # [total_steps, n_tok, d_v]
    return items, feats, spans

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--grid", type=int, default=3)
    ap.add_argument("--n_train", type=int, default=3000); ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=5); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--w_div", type=float, default=0.2); ap.add_argument("--margin", type=float, default=0.85)
    a = ap.parse_args(); set_seed(0); tag = f"{short(a.model)}_grid{a.grid}"
    srcA = f"{CKPT}/adv_a_{tag}_spatial2"; srcB = f"{CKPT}/adv_b_{tag}_spatial2_imagine"
    out = f"{CKPT}/adv_walk_{tag}"; os.makedirs(out, exist_ok=True)

    banner("W1: load grid_walk step images + frozen Phase A/B models")
    tr, ftr, str_ = load_walk_split("train", a.n_train, a.grid)
    tok, model = load_lm(a.model); d_model = model.config.hidden_size
    ckA = torch.load(f"{srcA}/reader.pt"); reader = VisualReader(ckA["d_v"], ckA["n_tok"], d_model, ckA["emb_rms"]).to(dev); reader.load_state_dict(ckA["reader"])
    ckB = torch.load(f"{srcB}/head.pt"); head = VisualImaginationHead(d_model, ckB["d_v"], ckB["n_tok"]).to(dev); head.load_state_dict(ckB["head"])
    pm = load_lora(model, f"{srcA}/lora"); parts = lm_parts(pm); pm.eval(); reader.eval(); head.eval()
    for p in list(reader.parameters()) + list(pm.parameters()) + list(head.parameters()): p.requires_grad_(False)
    ans_ids, letter_ids = answer_tokens(tok); tokenize_items(tok, tr); Htr = prompt_hidden(parts, tr, desc="hidden (walk train)")

    updater = StepUpdater(ckA["n_tok"], ckA["d_v"]).to(dev)
    opt = torch.optim.AdamW(updater.parameters(), lr=a.lr, weight_decay=1e-2)
    print(f"walk train items: {len(tr)} | StepUpdater params: {sum(p.numel() for p in updater.parameters())/1e6:.1f}M")

    banner("W2: train recurrent StepUpdater (teacher-forced + scheduled rollout + anti-collapse)")
    for ep in range(a.epochs):
        updater.train(); order = list(range(len(tr))); random.shuffle(order); p_tf = max(0.2, 1.0 - ep * 0.2)
        pbar = tqdm(range(0, len(tr) - a.bs + 1, a.bs), desc=f"epoch {ep+1}/{a.epochs}")
        for i in pbar:
            idx = order[i:i + a.bs]; batch = [tr[j] for j in idx]
            with torch.no_grad(): z = head(Htr[torch.as_tensor(idx)].to(dev))
            max_T = max(len(it["spec"]["moves"]) for it in batch)
            l_feat, l_div, cos_vals = [], [], []
            for t in range(max_T):
                act = [k for k, it in enumerate(batch) if t < len(it["spec"]["moves"])]
                if not act: break
                mv = torch.tensor([MOVE_ID[batch[k]["spec"]["moves"][t]] for k in act], device=dev)
                z_in = z[act]
                if random.random() < p_tf:
                    z_in = torch.stack([F.layer_norm(ftr[str_[idx[k]][0] + t].float(), (ckA["d_v"],)) for k in act]).to(dev)
                z_next = updater(z_in, mv)
                tgt = torch.stack([F.layer_norm(ftr[str_[idx[k]][0] + t + 1].float(), (ckA["d_v"],)) for k in act]).to(dev)
                l_feat.append((1 - F.cosine_similarity(z_next, tgt, dim=-1)).mean() + 0.1 * F.mse_loss(z_next, tgt))
                c = F.cosine_similarity(z_next.mean(1), z_in.mean(1), dim=-1)
                l_div.append(F.relu(c - a.margin).mean()); cos_vals.append(c.mean().item())
                z = z.clone(); z[act] = z_next
            loss = torch.stack(l_feat).mean() + a.w_div * torch.stack(l_div).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(updater.parameters(), 1.0); opt.step()
            pbar.set_postfix(feat=f"{torch.stack(l_feat).mean().item():.3f}", cos=f"{sum(cos_vals)/len(cos_vals):.3f}")
    torch.save({"updater": updater.state_dict()}, f"{out}/updater.pt"); updater.eval()

    for split in ("test", "test_ood"):
        banner(f"W3: evaluate multi-step grid_walk on {split}")
        te, fte, ste = load_walk_split(split, a.n_test, a.grid); tokenize_items(tok, te)
        H = prompt_hidden(parts, te, desc=f"hidden ({split})")
        @torch.no_grad()
        def rollout(idx):
            z = head(H[torch.as_tensor(idx)].to(dev)); batch = [te[j] for j in idx]
            for t in range(max(len(it["spec"]["moves"]) for it in batch)):
                act = [k for k, it in enumerate(batch) if t < len(it["spec"]["moves"])]
                if not act: break
                mv = torch.tensor([MOVE_ID[batch[k]["spec"]["moves"][t]] for k in act], device=dev)
                z[act] = updater(z[act], mv)
            return reader(z)
        off = len(te) // 2
        conds = {"oracle_final": lambda idx: reader(torch.stack([fte[ste[j][0] + ste[j][1] - 1].float() for j in idx]).to(dev)),
                 "own_chain": rollout,
                 "own_shuffled": lambda idx: rollout([(j + off) % len(te) for j in idx]),
                 "const": lambda idx: reader(torch.stack([fte[ste[j][0]].float() for j in idx]).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev))}
        with torch.no_grad(): res = eval_conditions(parts, te, ans_ids, letter_ids, conds, desc=split)
        summarize(res, te, f"{split} grid_walk")
        contrast(res, "own_chain vs blank       (const - own_chain)", "own_chain", "const")
        contrast(res, "own_chain example-spec   (shuf - own_chain)", "own_chain", "own_shuffled")
        contrast(res, "oracle_final vs blank    (const - oracle_final)", "oracle_final", "const")
    print(f"saved {out}/updater.pt\nSTEP 8-MULTISTEP-WALK OK")

if __name__ == "__main__":
    main()