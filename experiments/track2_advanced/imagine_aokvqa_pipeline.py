# experiments/track2_advanced/imagine_aokvqa_pipeline.py
# Full real-world natural-image validation (Phase A -> Phase B -> Eval) on HuggingFaceM4/A-OKVQA.
# Saves to separate adv_aokvqa_* folders (zero overwrites).
import argparse, os, random, torch, torch.nn.functional as F
from tqdm import tqdm
from imagine_adv_lib import *
from imagine_eval_external import load_aokvqa

def sym_nce(a, b, t=0.07):
    a = F.normalize(a - a.mean(0, keepdim=True), dim=-1)
    b = F.normalize(b - b.mean(0, keepdim=True), dim=-1)
    lg = a @ b.T / t; y = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y)) / 2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=3, choices=[3, 7])
    ap.add_argument("--n_train", type=int, default=17000); ap.add_argument("--n_val", type=int, default=1145)
    ap.add_argument("--epochs_a", type=int, default=3); ap.add_argument("--epochs_b", type=int, default=3)
    ap.add_argument("--micro_bs", type=int, default=8); ap.add_argument("--accum", type=int, default=2)
    a = ap.parse_args(); set_seed(0)

    tag = f"{short(DEFAULT_MODEL)}_grid{a.grid}"
    outA = f"{CKPT}/adv_aokvqa_a_{tag}"; outB = f"{CKPT}/adv_aokvqa_b_{tag}"
    os.makedirs(outA, exist_ok=True); os.makedirs(outB, exist_ok=True)

    banner(f"A-OKVQA 1/3: Download & cache CLIP features (grid={a.grid})")
    tr = load_aokvqa("train", a.n_train); va = load_aokvqa("validation", a.n_val)
    vtr = VisSet(clip_features([i["image_path"] for i in tr], a.grid, f"aokvqa_tr{len(tr)}"), "grid")
    vva = VisSet(clip_features([i["image_path"] for i in va], a.grid, f"aokvqa_va{len(va)}"), "grid")

    tok, model = load_lm(DEFAULT_MODEL); d_model = model.config.hidden_size
    emb_rms = model.get_input_embeddings().weight.float().pow(2).mean().sqrt().item()
    reader = VisualReader(vtr.d_v, vtr.n_tok, d_model, emb_rms).to(dev)
    init = f"{CKPT}/adv_a0_{tag}/reader.pt"
    if os.path.exists(init): reader.load_state_dict(torch.load(init)["reader"]); print("loaded A0:", init)
    pm = attach_lora(model, 16); parts = lm_parts(pm, grad_ckpt=True)
    ans_ids, letter_ids = answer_tokens(tok); tokenize_items(tok, tr); tokenize_items(tok, va)

    banner("A-OKVQA 2/3: Phase A (Reader + LoRA on real photos)")
    lora_p = [p for p in pm.parameters() if p.requires_grad]
    optA = torch.optim.AdamW([{"params": list(reader.parameters()), "lr": 5e-4}, {"params": lora_p, "lr": 2e-4}], weight_decay=0.01)
    steps = len(tr) // (a.micro_bs * a.accum); schedA = cosine_lr(optA, steps * a.epochs_a)
    for ep in range(a.epochs_a):
        pm.train(); reader.train(); order = list(range(len(tr))); random.shuffle(order)
        pbar = tqdm(range(steps), desc=f"A-OKVQA Phase A ep {ep+1}/{a.epochs_a}")
        for s in pbar:
            optA.zero_grad()
            for k in range(a.accum):
                idx = order[(s * a.accum + k) * a.micro_bs:(s * a.accum + k + 1) * a.micro_bs]
                batch = [tr[j] for j in idx]; gold = torch.tensor([it["answer"] for it in batch], device=dev)
                null = torch.rand(len(idx), device=dev) < 0.15
                with amp(): lg = answer_logits(parts, batch, reader(vtr.get(idx).to(dev), null), ans_ids, letter_ids)
                (F.cross_entropy(lg, gold) / a.accum).backward()
            torch.nn.utils.clip_grad_norm_(list(reader.parameters()) + lora_p, 1.0); optA.step(); schedA.step()
    pm.save_pretrained(f"{outA}/lora"); torch.save({"reader": reader.state_dict(), "d_v": vtr.d_v, "n_tok": vtr.n_tok, "emb_rms": emb_rms}, f"{outA}/reader.pt")

    banner("A-OKVQA 3/3: Phase B (Imagination Head on real photos) + Eval")
    for p in list(reader.parameters()) + list(pm.parameters()): p.requires_grad_(False)
    pm.eval(); reader.eval()
    Htr = prompt_hidden(parts, tr, desc="hidden (train)"); Hva = prompt_hidden(parts, va, desc="hidden (val)")
    head = VisualImaginationHead(d_model, vtr.d_v, vtr.n_tok).to(dev)
    optB = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.01); schedB = cosine_lr(optB, steps * a.epochs_b)
    for ep in range(a.epochs_b):
        head.train(); pm.train(); order = list(range(len(tr))); random.shuffle(order)
        pbar = tqdm(range(steps), desc=f"A-OKVQA Phase B ep {ep+1}/{a.epochs_b}")
        for s in pbar:
            optB.zero_grad()
            for k in range(a.accum):
                idx = order[(s * a.accum + k) * a.micro_bs:(s * a.accum + k + 1) * a.micro_bs]
                batch = [tr[j] for j in idx]; gold = torch.tensor([it["answer"] for it in batch], device=dev)
                tgt = vtr.target(idx).to(dev)
                with amp():
                    imag = head(Htr[torch.as_tensor(idx)].to(dev))
                    lg_own = answer_logits(parts, batch, reader(imag), ans_ids, letter_ids)
                    with torch.no_grad(): lg_or = answer_logits(parts, batch, reader(vtr.get(idx).to(dev)), ans_ids, letter_ids)
                loss = ((1 - F.cosine_similarity(imag, tgt, dim=-1)).mean() + 0.1 * F.mse_loss(imag, tgt)
                        + 0.5 * sym_nce(imag.mean(1), tgt.mean(1)) + F.cross_entropy(lg_own, gold)
                        + F.kl_div(F.log_softmax(lg_own, -1), F.softmax(lg_or, -1), reduction="batchmean"))
                (loss / a.accum).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); optB.step(); schedB.step()
    torch.save({"head": head.state_dict(), "d_v": vtr.d_v, "n_tok": vtr.n_tok}, f"{outB}/head.pt")

    pm.eval(); reader.eval(); head.eval(); off = len(va) // 2
    conds = {
        "oracle": lambda idx: reader(vva.get(idx).to(dev)),
        "own": lambda idx: reader(head(Hva[torch.as_tensor(idx)].to(dev))),
        "own_shuffled": lambda idx: reader(head(Hva[torch.as_tensor([(j + off) % len(va) for j in idx])].to(dev))),
        "wrong": lambda idx: reader(vva.get([(j + off) % len(va) for j in idx]).to(dev)),
        "const": lambda idx: reader(vva.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev)),
    }
    with torch.no_grad(): res = eval_conditions(parts, va, ans_ids, letter_ids, conds, desc="A-OKVQA val")
    summarize(res, va, f"A-OKVQA VAL (grid={a.grid})")
    contrast(res, "image usable         (oracle vs wrong)", "oracle", "wrong")
    contrast(res, "image vs blank       (oracle vs const)", "oracle", "const")
    contrast(res, "own example-specific (shuf - own)", "own", "own_shuffled")
    contrast(res, "own vs blank         (const - own)", "own", "const")
    print("\nA-OKVQA PIPELINE OK")

if __name__ == "__main__":
    main()