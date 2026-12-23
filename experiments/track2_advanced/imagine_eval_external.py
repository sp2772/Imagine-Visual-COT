# experiments/track2_advanced/imagine_eval_external.py
# Zero-shot overfitting check: evaluates your trained spatial2 Phase A (+ Phase B) checkpoints
# on real-world photo benchmarks (CV-Bench and A-OKVQA) with ZERO retraining.
import argparse, json, os, torch
from tqdm import tqdm
from datasets import load_dataset
from imagine_adv_lib import *

def load_cvbench(n_max=1000):
    path = f"{CACHE}/ext_cvbench_{n_max}.json"
    if os.path.exists(path):
        items = json.load(open(path, encoding="utf-8"))
        if all(os.path.exists(i["image_path"]) for i in items[:10]):
            print(f"[data] CV-Bench cache hit: {len(items)} items"); return items
    folder = f"{CACHE}/ext_img/cvbench"; os.makedirs(folder, exist_ok=True)
    ds = load_dataset("nyu-visionx/CV-Bench", split="test")
    items = []
    for idx, row in enumerate(tqdm(ds, desc="caching CV-Bench")):
        if len(items) >= n_max: break
        choices = list(row["choices"])
        if len(choices) < 2 or len(choices) > 8: continue
        raw_ans = str(row["answer"]).strip().replace("(", "").replace(")", "")
        if raw_ans in LETTERS[:len(choices)]: ans = LETTERS.index(raw_ans)
        elif raw_ans.isdigit() and int(raw_ans) < len(choices): ans = int(raw_ans)
        else: continue
        img = row["image"].convert("RGB"); img.thumbnail((336, 336))
        p = f"{folder}/{idx:05d}.jpg"; img.save(p, quality=92)
        items.append({"question": row["question"], "choices": choices, "answer": ans,
                      "hint": "", "family": row.get("task", "cvbench"), "image_path": p})
    json.dump(items, open(path, "w", encoding="utf-8"))
    return items

def load_aokvqa(split="validation", n_max=1145):
    path = f"{CACHE}/ext_aokvqa_{split}_{n_max}.json"
    if os.path.exists(path):
        items = json.load(open(path, encoding="utf-8"))
        if all(os.path.exists(i["image_path"]) for i in items[:10]):
            print(f"[data] A-OKVQA[{split}] cache hit: {len(items)} items"); return items
    folder = f"{CACHE}/ext_img/aokvqa_{split}"; os.makedirs(folder, exist_ok=True)
    ds = load_dataset("HuggingFaceM4/A-OKVQA", split=split)
    items = []
    for idx, row in enumerate(tqdm(ds, desc=f"caching A-OKVQA[{split}]")):
        if len(items) >= n_max: break
        if row.get("correct_choice_idx") is None: continue
        img = row["image"].convert("RGB"); img.thumbnail((336, 336))
        p = f"{folder}/{idx:05d}.jpg"; img.save(p, quality=92)
        items.append({"question": row["question"], "choices": list(row["choices"]),
                      "answer": int(row["correct_choice_idx"]), "hint": "",
                      "family": "aokvqa", "image_path": p})
    json.dump(items, open(path, "w", encoding="utf-8"))
    return items

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="cvbench", choices=["cvbench", "aokvqa"])
    ap.add_argument("--grid", type=int, default=3, choices=[3, 7])
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args(); set_seed(0)

    tag = f"{short(DEFAULT_MODEL)}_grid{a.grid}"
    srcA = f"{CKPT}/adv_a_{tag}_spatial2"
    srcB = f"{CKPT}/adv_b_{tag}_spatial2_imagine"

    banner(f"ZERO-SHOT EXTERNAL EVAL: {a.bench.upper()} (using spatial2 grid={a.grid} weights)")
    items = load_cvbench(a.n) if a.bench == "cvbench" else load_aokvqa("validation", a.n)
    feats = clip_features([i["image_path"] for i in items], a.grid, f"ext_{a.bench}{len(items)}")
    vis = VisSet(feats, "grid")

    tok, model = load_lm(DEFAULT_MODEL); d_model = model.config.hidden_size
    ckA = torch.load(f"{srcA}/reader.pt")
    reader = VisualReader(ckA["d_v"], ckA["n_tok"], d_model, ckA["emb_rms"]).to(dev)
    reader.load_state_dict(ckA["reader"])
    pm = load_lora(model, f"{srcA}/lora"); parts = lm_parts(pm)
    pm.eval(); reader.eval(); ans_ids, letter_ids = answer_tokens(tok); tokenize_items(tok, items)

    off = len(items) // 2
    conds = {
        "oracle": lambda idx: reader(vis.get(idx).to(dev)),
        "wrong": lambda idx: reader(vis.get([(j + off) % len(items) for j in idx]).to(dev)),
        "const": lambda idx: reader(vis.get(idx).to(dev), torch.ones(len(idx), dtype=torch.bool, device=dev)),
    }
    if os.path.exists(f"{srcB}/head.pt"):
        ckB = torch.load(f"{srcB}/head.pt")
        head = VisualImaginationHead(d_model, ckB["d_v"], ckB["n_tok"]).to(dev)
        head.load_state_dict(ckB["head"]); head.eval()
        H = prompt_hidden(parts, items, desc="hidden (external)")
        conds["own"] = lambda idx: reader(head(H[torch.as_tensor(idx)].to(dev)))
        conds["own_shuffled"] = lambda idx: reader(head(H[torch.as_tensor([(j + off) % len(items) for j in idx])].to(dev)))

    with torch.no_grad():
        res = eval_conditions(parts, items, ans_ids, letter_ids, conds, desc=a.bench)
    summarize(res, items, f"ZERO-SHOT {a.bench.upper()} (grid={a.grid})")
    contrast(res, "image usable zero-shot (oracle vs wrong)", "oracle", "wrong")
    contrast(res, "image vs blank         (oracle vs const)", "oracle", "const")
    if "own" in res:
        contrast(res, "own example-specific   (shuf - own)", "own", "own_shuffled")
        contrast(res, "own vs blank           (const - own)", "own", "const")
    breakdown(res, items, "family")
    print("\nEXTERNAL EVAL OK")

if __name__ == "__main__":
    main()