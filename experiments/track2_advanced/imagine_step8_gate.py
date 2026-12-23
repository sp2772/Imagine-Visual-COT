# experiments/track2_advanced/imagine_step8_gate.py
# Empirical Gate: trains g = sigmoid(W1 * h) to predict when imagination beats blank tokens,
# then blends vtok = g * reader(head(h)) + (1 - g) * reader.null.
import argparse, os, torch, torch.nn as nn, torch.nn.functional as F
from tqdm import tqdm
from imagine_adv_lib import *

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
    ap.add_argument("--model", default=DEFAULT_MODEL); ap.add_argument("--vis", default="grid"); ap.add_argument("--grid", type=int, default=3)
    ap.add_argument("--data", default="spatial2"); ap.add_argument("--track", default="imagine")
    ap.add_argument("--n_train", type=int, default=6000); ap.add_argument("--n_test", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args(); set_seed(0); tag = tag_of(a)
    srcA = f"{CKPT}/adv_a_{tag}{suffix_of(a)}"; srcB = f"{CKPT}/adv_b_{tag}{suffix_of(a)}{trk_suffix(a)}"
    out = f"{CKPT}/adv_gate_{tag}{suffix_of(a)}{trk_suffix(a)}"; os.makedirs(out, exist_ok=True)

    banner("G1: load frozen Phase A + Phase B models")
    tok, model = load_lm(a.model); d_model = model.config.hidden_size
    ckA = torch.load(f"{srcA}/reader.pt"); reader = VisualReader(ckA["d_v"], ckA["n_tok"], d_model, ckA["emb_rms"]).to(dev); reader.load_state_dict(ckA["reader"])
    ckB = torch.load(f"{srcB}/head.pt"); head = VisualImaginationHead(d_model, ckB["d_v"], ckB["n_tok"]).to(dev); head.load_state_dict(ckB["head"])
    pm = load_lora(model, f"{srcA}/lora"); parts = lm_parts(pm); pm.eval(); reader.eval(); head.eval()
    ans_ids, letter_ids = answer_tokens(tok)

    tr, vtr = prepare_split("train", a.n_train, a.vis, a.grid, source=a.data, track=a.track); tokenize_items(tok, tr)
    Htr = prompt_hidden(parts, tr, desc="hidden (train)")
    ce_own = get_ce(parts, tr, ans_ids, letter_ids, lambda idx: reader(head(Htr[torch.as_tensor(idx)].to(dev))), desc="train own CE")
    ce_con = get_ce(parts, tr, ans_ids, letter_ids, lambda idx: reader(vtr.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev)), desc="train const CE")
    y = (ce_con > ce_own).float().to(dev); Htr_d = Htr.to(dev)
    print(f"empirical gate positive rate (own beats const): {y.mean().item()*100:.1f}% (n={len(y)})")

    banner("G2: train empirical gate")
    gate = EmpiricalGate(d_model).to(dev); opt = torch.optim.AdamW(gate.parameters(), lr=a.lr, weight_decay=1e-2)
    for ep in range(a.epochs):
        perm = torch.randperm(len(y), device=dev)
        for i in range(0, len(y), 128):
            idx = perm[i:i + 128]; loss = F.binary_cross_entropy_with_logits(gate(Htr_d[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    torch.save({"gate": gate.state_dict()}, f"{out}/gate.pt"); gate.eval()

    for split in ("test", "test_ood"):
        banner(f"G3: evaluate gated imagination on {split}")
        te, vte = prepare_split(split, a.n_test, a.vis, a.grid, source=a.data, track=a.track); tokenize_items(tok, te)
        H = prompt_hidden(parts, te, desc=f"hidden ({split})")
        def gated(idx):
            h = H[torch.as_tensor(idx)].to(dev); g = torch.sigmoid(gate(h)).view(-1, 1, 1)
            v_own = reader(head(h)); v_con = reader(vte.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev))
            return g * v_own + (1.0 - g) * v_con
        conds = {"oracle": lambda idx: reader(vte.get(idx).to(dev)),
                 "own": lambda idx: reader(head(H[torch.as_tensor(idx)].to(dev))),
                 "gated_own": gated,
                 "const": lambda idx: reader(vte.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev))}
        with torch.no_grad(): res = eval_conditions(parts, te, ans_ids, letter_ids, conds, desc=split)
        summarize(res, te, f"{split} (gated)")
        contrast(res, "gated_own vs blank (const - gated_own)", "gated_own", "const")
        contrast(res, "gated_own vs raw own (own - gated_own)", "gated_own", "own")
        breakdown(res, te, "family")
    print(f"saved {out}/gate.pt\nSTEP 8-GATE OK")

if __name__ == "__main__":
    main()