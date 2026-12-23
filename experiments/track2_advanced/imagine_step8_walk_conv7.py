# experiments/track2_advanced/imagine_step8_walk_conv7.py
# Translation-equivariant 2D-CNN recurrent imagination on Grid-7 walkfinal.
# Trains StartHead (h -> z_0) + ConvStepUpdater (z_{t-1}, move_t -> z_t) end-to-end
# with per-step CLIP supervision, anti-collapse, and final-step answer CE + KD.
import argparse, os, random, torch, torch.nn as nn, torch.nn.functional as F
from tqdm import tqdm
from imagine_adv_lib import *

MOVE_ID = {"up": 0, "down": 1, "left": 2, "right": 3}

class StartHead(nn.Module):
    """Maps question hidden state h (896-d) -> initial 7x7 board features [768, 7, 7]."""
    def __init__(self, d_model, d_v=768, grid=7, ch=256):
        super().__init__()
        self.grid, self.ch = grid, ch
        self.fc = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1024), nn.GELU(), nn.Linear(1024, ch * grid * grid))
        self.conv = nn.Sequential(nn.GroupNorm(16, ch), nn.GELU(), nn.Conv2d(ch, d_v, 3, padding=1))
    def forward(self, h):
        x = self.fc(h.float()).view(-1, self.ch, self.grid, self.grid)
        return self.conv(x)

class ConvStepUpdater(nn.Module):
    """2D-CNN spatial shift updater on [B, 768, 7, 7] conditioned on move direction."""
    def __init__(self, d_v=768, ch=256):
        super().__init__()
        self.mv_emb = nn.Embedding(4, 64)
        self.in_proj = nn.Conv2d(d_v + 64, ch, 1)
        self.block1 = nn.Sequential(nn.GroupNorm(16, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1))
        self.block2 = nn.Sequential(nn.GroupNorm(16, ch), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1))
        self.out_proj = nn.Sequential(nn.GroupNorm(16, ch), nn.GELU(), nn.Conv2d(ch, d_v, 1))
    def forward(self, z_prev, mv_idx):
        B, C, H, W = z_prev.shape
        mv = self.mv_emb(mv_idx).view(B, 64, 1, 1).expand(B, 64, H, W)
        x = self.in_proj(torch.cat([z_prev, mv], dim=1))
        x = x + self.block1(x)
        x = x + self.block2(x)
        return z_prev + self.out_proj(x)

def to_tokens(z_2d):
    return z_2d.flatten(2).transpose(1, 2)  # [B, 49, 768]

def to_grid(z_tok, g=7):
    return z_tok.transpose(1, 2).reshape(z_tok.size(0), z_tok.size(2), g, g)

def load_walk_steps(split, n_max, grid):
    items = [it for it in get_spatial_items(split, None, "spatial_cot_v2") if it["family"] == "grid_walk"]
    if n_max: items = items[:n_max]
    assert items and items[0]["steps"][-1]["image_path"] is not None, "Rebuild spatial_cot_v2 with --step_images first."
    paths, spans = [], []
    for it in items:
        s0 = len(paths); ps = [s["image_path"] for s in it["steps"]]
        paths += ps; spans.append((s0, len(ps)))
    feats = clip_features(paths, grid, f"walksteps_{split}{len(items)}")["grid"]  # [total_steps, 49, 768]
    return items, feats, spans

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--grid", type=int, default=7)
    ap.add_argument("--n_train", type=int, default=5000); ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--micro_bs", type=int, default=8); ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--w_div", type=float, default=0.1)
    ap.add_argument("--no_grad_ckpt", action="store_true")
    a = ap.parse_args(); set_seed(0)

    tag = f"{short(a.model)}_grid{a.grid}"
    srcA = f"{CKPT}/adv_a_{tag}_walkfinal"
    out = f"{CKPT}/adv_walkconv_{tag}"
    if not os.path.exists(f"{srcA}/reader.pt"):
        raise SystemExit(f"Missing {srcA}/reader.pt. Run imagine_step8_walk_final_a.py first.")
    os.makedirs(out, exist_ok=True)

    banner("WC-1: load grid_walk step images + frozen Grid-7 walkfinal reader")
    tr, ftr, str_ = load_walk_steps("train", a.n_train, a.grid)
    tok, model = load_lm(a.model); d_model = model.config.hidden_size
    ckA = torch.load(f"{srcA}/reader.pt")
    reader = VisualReader(ckA["d_v"], ckA["n_tok"], d_model, ckA["emb_rms"]).to(dev)
    reader.load_state_dict(ckA["reader"])
    pm = load_lora(model, f"{srcA}/lora", trainable=False)
    parts = lm_parts(pm, grad_ckpt=not a.no_grad_ckpt)
    for p in list(reader.parameters()) + list(pm.parameters()): p.requires_grad_(False)
    ans_ids, letter_ids = answer_tokens(tok); tokenize_items(tok, tr)
    pm.eval(); reader.eval()
    Htr = prompt_hidden(parts, tr, desc="hidden (walk train)")

    start_head = StartHead(d_model, ckA["d_v"], a.grid).to(dev)
    updater = ConvStepUpdater(ckA["d_v"]).to(dev)
    params = list(start_head.parameters()) + list(updater.parameters())
    print(f"StartHead + ConvStepUpdater params: {sum(p.numel() for p in params)/1e6:.1f}M")

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    per_step = a.micro_bs * a.accum; steps = len(tr) // per_step
    sched = cosine_lr(opt, steps * a.epochs)

    banner("WC-2: train StartHead + ConvStepUpdater (per-step CLIP + anti-collapse + final answer CE/KD)")
    for ep in range(a.epochs):
        start_head.train(); updater.train(); pm.train()
        order = list(range(len(tr))); random.shuffle(order)
        p_tf = max(0.0, 0.8 - ep * 0.16)  # anneal teacher forcing from 0.8 -> 0.0
        pbar = tqdm(range(steps), desc=f"ep {ep+1}/{a.epochs} (p_tf={p_tf:.2f})")
        for s in pbar:
            opt.zero_grad()
            for k in range(a.accum):
                idx = order[(s * a.accum + k) * a.micro_bs:(s * a.accum + k + 1) * a.micro_bs]
                batch = [tr[j] for j in idx]; gold = torch.tensor([it["answer"] for it in batch], device=dev)
                with amp():
                    z = start_head(Htr[torch.as_tensor(idx)].to(dev))
                    t0 = torch.stack([F.layer_norm(ftr[str_[j][0]].float(), (ckA["d_v"],)) for j in idx]).to(dev)
                    l_feat = [(1 - F.cosine_similarity(to_tokens(z), t0, dim=-1)).mean() + 0.1 * F.mse_loss(to_tokens(z), t0)]
                    l_div = []
                    max_T = max(len(it["spec"]["moves"]) for it in batch)
                    for t in range(max_T):
                        act = [m for m, it in enumerate(batch) if t < len(it["spec"]["moves"])]
                        if not act: break
                        mv = torch.tensor([MOVE_ID[batch[m]["spec"]["moves"][t]] for m in act], device=dev)
                        z_in = z[act]
                        if random.random() < p_tf:
                            gt_in = torch.stack([F.layer_norm(ftr[str_[idx[m]][0] + t].float(), (ckA["d_v"],)) for m in act]).to(dev)
                            z_in = to_grid(gt_in, a.grid)
                        z_next = updater(z_in, mv)
                        tgt = torch.stack([F.layer_norm(ftr[str_[idx[m]][0] + t + 1].float(), (ckA["d_v"],)) for m in act]).to(dev)
                        l_feat.append((1 - F.cosine_similarity(to_tokens(z_next), tgt, dim=-1)).mean() + 0.1 * F.mse_loss(to_tokens(z_next), tgt))
                        c = F.cosine_similarity(to_tokens(z_next).mean(1), to_tokens(z_in).mean(1), dim=-1)
                        l_div.append(F.relu(c - 0.90).mean())
                        z = z.clone(); z[act] = z_next.to(z.dtype)
                    lg_own = answer_logits(parts, batch, reader(to_tokens(z)), ans_ids, letter_ids)
                    with torch.no_grad():
                        f_fin = torch.stack([ftr[str_[j][0] + str_[j][1] - 1].float() for j in idx]).to(dev)
                        lg_or = answer_logits(parts, batch, reader(f_fin), ans_ids, letter_ids)
                loss = (torch.stack(l_feat).mean() + a.w_div * torch.stack(l_div).mean()
                        + F.cross_entropy(lg_own, gold)
                        + F.kl_div(F.log_softmax(lg_own, -1), F.softmax(lg_or, -1), reduction="batchmean"))
                (loss / a.accum).backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            pbar.set_postfix(feat=f"{torch.stack(l_feat).mean().item():.3f}", acc=f"{(lg_own.argmax(1)==gold).float().mean().item():.2f}")
        torch.save({"start_head": start_head.state_dict(), "updater": updater.state_dict(), "epoch": ep + 1}, f"{out}/walkconv.pt")

    start_head.eval(); updater.eval(); pm.eval(); reader.eval()
    for split in ("test", "test_ood"):
        banner(f"WC-3: evaluate 2D-Conv multi-step grid_walk on {split}")
        te, fte, ste = load_walk_steps(split, None, a.grid); tokenize_items(tok, te)
        H = prompt_hidden(parts, te, desc=f"hidden ({split})")
        @torch.no_grad()
        def rollout(idx):
            z = start_head(H[torch.as_tensor(idx)].to(dev)); batch = [te[j] for j in idx]
            for t in range(max(len(it["spec"]["moves"]) for it in batch)):
                act = [m for m, it in enumerate(batch) if t < len(it["spec"]["moves"])]
                if not act: break
                mv = torch.tensor([MOVE_ID[batch[m]["spec"]["moves"][t]] for m in act], device=dev)
                z[act] = updater(z[act], mv)
            return reader(to_tokens(z))
        off = len(te) // 2
        conds = {
            "oracle_final": lambda idx: reader(torch.stack([fte[ste[j][0] + ste[j][1] - 1].float() for j in idx]).to(dev)),
            "own_chain": rollout,
            "own_shuffled": lambda idx: rollout([(j + off) % len(te) for j in idx]),
            "const": lambda idx: reader(torch.stack([fte[ste[j][0]].float() for j in idx]).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev)),
        }
        with torch.no_grad(): res = eval_conditions(parts, te, ans_ids, letter_ids, conds, desc=split)
        summarize(res, te, f"{split} grid_walk (2D-Conv Grid 7)")
        contrast(res, "own_chain vs blank       (const - own_chain)", "own_chain", "const")
        contrast(res, "own_chain example-spec   (shuf - own_chain)", "own_chain", "own_shuffled")
        contrast(res, "oracle_final vs blank    (const - oracle_final)", "oracle_final", "const")
    print(f"saved {out}/walkconv.pt\nSTEP 8-WALK-CONV7 OK")

if __name__ == "__main__":
    main()