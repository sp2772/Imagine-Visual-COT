# experiments/track2_advanced/imagine_step8_multiseed.py
# Zero-overwrite multi-seed runner for Grid-3 Phase B + Phase C (test & test_ood) + Empirical Gate.
# Never modifies seed-0 checkpoints or existing scripts; refuses to overwrite existing seed folders.
import argparse, json, os, random, torch, torch.nn as nn, torch.nn.functional as F
from tqdm import tqdm
from imagine_adv_lib import *

def sym_nce(a, b, t=0.07):
    a = F.normalize(a - a.mean(0, keepdim=True), dim=-1)
    b = F.normalize(b - b.mean(0, keepdim=True), dim=-1)
    lg = a @ b.T / t
    y = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2

class EmpiricalGate(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 256), nn.GELU(), nn.Linear(256, 1))
    def forward(self, h):
        return self.net(h.float()).squeeze(-1)

@torch.no_grad()
def get_ce(parts, items, ans_ids, letter_ids, fn, bs=16, desc="ce"):
    ces = []
    for i in tqdm(range(0, len(items), bs), desc=desc, leave=False):
        idx = list(range(i, min(i + bs, len(items)))); batch = [items[j] for j in idx]
        gold = torch.tensor([it["answer"] for it in batch], device=dev)
        with amp(): lg = answer_logits(parts, batch, fn(idx), ans_ids, letter_ids)
        ces += F.cross_entropy(lg, gold, reduction="none").tolist()
    return torch.tensor(ces)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True, help="Use 1, 2, ... (never 0)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--vis", default="grid"); ap.add_argument("--grid", type=int, default=3)
    ap.add_argument("--data", default="spatial2"); ap.add_argument("--track", default="imagine")
    ap.add_argument("--n_train", type=int, default=20000); ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_gate_train", type=int, default=6000); ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--micro_bs", type=int, default=8); ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--no_grad_ckpt", action="store_true")
    a = ap.parse_args()

    if a.seed == 0:
        raise SystemExit("Refusing --seed 0 to protect your original seed-0 checkpoints. Pass --seed 1 or --seed 2.")

    set_seed(a.seed)
    tag = tag_of(a)
    srcA = f"{CKPT}/adv_a_{tag}{suffix_of(a)}"
    outB = f"{CKPT}/adv_b_{tag}{suffix_of(a)}{trk_suffix(a)}_seed{a.seed}"
    outG = f"{CKPT}/adv_gate_{tag}{suffix_of(a)}{trk_suffix(a)}_seed{a.seed}"
    outJ = f"{OUT}/multiseed_{tag}{suffix_of(a)}_seed{a.seed}.json"

    for p in (outB, outG, outJ):
        if os.path.exists(p):
            raise SystemExit(f"Safety stop: {p} already exists. Refusing to overwrite.")
    os.makedirs(outB, exist_ok=True); os.makedirs(outG, exist_ok=True)

    banner(f"SEED {a.seed} | 1/3: Phase B (Imagination Head)")
    tr, vtr = prepare_split("train", a.n_train, a.vis, a.grid, source=a.data, track=a.track)
    va, vva = prepare_split("validation", a.n_val, a.vis, a.grid, source=a.data, track=a.track)
    tok, model = load_lm(a.model); d_model = model.config.hidden_size
    ckA = torch.load(f"{srcA}/reader.pt")
    reader = VisualReader(ckA["d_v"], ckA["n_tok"], d_model, ckA["emb_rms"]).to(dev)
    reader.load_state_dict(ckA["reader"])
    pm = load_lora(model, f"{srcA}/lora", trainable=False)
    parts = lm_parts(pm, grad_ckpt=not a.no_grad_ckpt)
    for p in list(reader.parameters()) + list(pm.parameters()): p.requires_grad_(False)
    ans_ids, letter_ids = answer_tokens(tok); tokenize_items(tok, tr); tokenize_items(tok, va)
    pm.eval(); reader.eval()
    Htr = prompt_hidden(parts, tr, desc="hidden (train)")

    head = VisualImaginationHead(d_model, vtr.d_v, vtr.n_tok).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    per_step = a.micro_bs * a.accum; steps = len(tr) // per_step
    sched = cosine_lr(opt, steps * a.epochs)

    for ep in range(a.epochs):
        head.train(); pm.train(); order = list(range(len(tr))); random.shuffle(order)
        pbar = tqdm(range(steps), desc=f"seed{a.seed} ep {ep+1}/{a.epochs}")
        for s in pbar:
            opt.zero_grad()
            for k in range(a.accum):
                idx = order[(s * a.accum + k) * a.micro_bs:(s * a.accum + k + 1) * a.micro_bs]
                batch = [tr[j] for j in idx]; gold = torch.tensor([it["answer"] for it in batch], device=dev)
                tgt = vtr.target(idx).to(dev)
                with amp():
                    imag = head(Htr[torch.as_tensor(idx)].to(dev))
                    lg_own = answer_logits(parts, batch, reader(imag), ans_ids, letter_ids)
                    with torch.no_grad(): lg_or = answer_logits(parts, batch, reader(vtr.get(idx).to(dev)), ans_ids, letter_ids)
                l_feat = (1 - F.cosine_similarity(imag, tgt, dim=-1)).mean() + 0.1 * F.mse_loss(imag, tgt)
                l_nce = sym_nce(imag.mean(1), tgt.mean(1))
                l_ans = F.cross_entropy(lg_own, gold)
                l_kd = F.kl_div(F.log_softmax(lg_own, -1), F.softmax(lg_or, -1), reduction="batchmean")
                ((l_feat + 0.5 * l_nce + l_ans + l_kd) / a.accum).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step()
        torch.save({"head": head.state_dict(), "epoch": ep + 1, "d_v": vtr.d_v, "n_tok": vtr.n_tok, "seed": a.seed}, f"{outB}/head.pt")

    banner(f"SEED {a.seed} | 2/3: Empirical Gate")
    pm.eval(); reader.eval(); head.eval()
    g_tr, g_vtr = prepare_split("train", a.n_gate_train, a.vis, a.grid, source=a.data, track=a.track)
    tokenize_items(tok, g_tr); Hg = prompt_hidden(parts, g_tr, desc="hidden (gate train)")
    ce_own = get_ce(parts, g_tr, ans_ids, letter_ids, lambda idx: reader(head(Hg[torch.as_tensor(idx)].to(dev))), desc="gate own CE")
    ce_con = get_ce(parts, g_tr, ans_ids, letter_ids, lambda idx: reader(g_vtr.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev)), desc="gate const CE")
    y = (ce_con > ce_own).float().to(dev); Hg_d = Hg.to(dev)
    gate = EmpiricalGate(d_model).to(dev); gopt = torch.optim.AdamW(gate.parameters(), lr=1e-3, weight_decay=1e-2)
    for _ in range(30):
        perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), 128):
            idx = perm[i:i + 128]; loss = F.binary_cross_entropy_with_logits(gate(Hg_d[idx]), y[idx])
            gopt.zero_grad(); loss.backward(); gopt.step()
    torch.save({"gate": gate.state_dict(), "seed": a.seed}, f"{outG}/gate.pt"); gate.eval()

    banner(f"SEED {a.seed} | 3/3: Held-Out Evaluation (test & test_ood)")
    summary = {"seed": a.seed, "gate_pos_rate": y.mean().item(), "splits": {}}
    for split in ("test", "test_ood"):
        te, vte = prepare_split(split, a.n_test, a.vis, a.grid, source=a.data, track=a.track)
        tokenize_items(tok, te); H = prompt_hidden(parts, te, desc=f"hidden ({split})")
        off = len(te) // 2
        def gated(idx):
            h = H[torch.as_tensor(idx)].to(dev); g = torch.sigmoid(gate(h)).view(-1, 1, 1)
            return g * reader(head(h)) + (1.0 - g) * reader(vte.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev))
        conds = {
            "oracle": lambda idx: reader(vte.get(idx).to(dev)),
            "own": lambda idx: reader(head(H[torch.as_tensor(idx)].to(dev))),
            "own_shuffled": lambda idx: reader(head(H[torch.as_tensor([(j + off) % len(te) for j in idx])].to(dev))),
            "gated_own": gated,
            "wrong": lambda idx: reader(vte.get([(j + off) % len(te) for j in idx]).to(dev)),
            "const": lambda idx: reader(vte.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev)),
        }
        with torch.no_grad():
            res = eval_conditions(parts, te, ans_ids, letter_ids, conds, desc=split)
            imag = head(H.to(dev)).float().mean(1); true = vte.target(list(range(len(te)))).to(dev).mean(1); mu = true.mean(0, keepdim=True)
            sim = F.normalize(imag - mu, dim=-1) @ F.normalize(true - mu, dim=-1).T
            top1 = (sim.argmax(1) == torch.arange(len(te), device=dev)).float().mean().item()
            top5 = (sim.topk(5, 1).indices == torch.arange(len(te), device=dev)[:, None]).any(1).float().mean().item()
        summarize(res, te, f"SEED {a.seed} | {split}")
        contrast(res, "own is example-specific (shuf - own)", "own", "own_shuffled")
        contrast(res, "own vs blank            (const - own)", "own", "const")
        contrast(res, "gated_own vs raw own    (own - gated)", "gated_own", "own")
        contrast(res, "gated_own vs blank      (const - gated)", "gated_own", "const")
        breakdown(res, te, "family")
        print(f"  retrieval top1={top1:.3f} top5={top5:.3f}")
        summary["splits"][split] = {
            "n": len(te), "top1": top1, "top5": top5,
            "metrics": {k: {"acc": sum(v["ok"]) / len(v["ok"]), "ce": sum(v["ce"]) / len(v["ce"])} for k, v in res.items()},
        }
    json.dump(summary, open(outJ, "w"), indent=2)
    print(f"\nsaved {outB}/head.pt, {outG}/gate.pt, and {outJ}\nMULTISEED {a.seed} OK")

if __name__ == "__main__":
    main()