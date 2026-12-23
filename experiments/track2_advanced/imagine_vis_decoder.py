# experiments/track2_advanced/imagine_vis_decoder.py
# Trains a lightweight, sharp 128x128 RGB diagram decoder from CLIP 3x3 patch tokens,
# then renders what the blank-slate Imagination Head (Phase B) is actually imagining.
import argparse, os, textwrap, torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from PIL import Image
from tqdm import tqdm
from imagine_adv_lib import *

class SharpDiagramDecoder(nn.Module):
    """[B, 768, 3, 3] -> [B, 3, 128, 128] using bilinear upsample + 3x3 convs (no checkerboards)."""
    def __init__(self, d_v=768):
        super().__init__()
        def up(cin, cout):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
            )
        self.stem = nn.Sequential(nn.Conv2d(d_v, 256, 3, padding=1), nn.GroupNorm(16, 256), nn.SiLU())
        self.net = nn.Sequential(
            up(256, 192),  # 4 -> 8
            up(192, 128),  # 8 -> 16
            up(128, 96),   # 16 -> 32
            up(96, 64),    # 32 -> 64
            up(64, 32),    # 64 -> 128
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )
    def forward(self, z_tok, grid=3):
        x = z_tok.transpose(1, 2).reshape(z_tok.size(0), z_tok.size(2), grid, grid)
        x = F.interpolate(x, size=(4, 4), mode="bilinear", align_corners=False)
        return self.net(self.stem(x))

def edge_loss(pred, tgt):
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]; dx_t = tgt[:, :, :, 1:] - tgt[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]; dy_t = tgt[:, :, 1:, :] - tgt[:, :, :-1, :]
    return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)

def preload_images(items, size=128):
    arr = np.empty((len(items), 3, size, size), dtype=np.uint8)
    for i, it in enumerate(tqdm(items, desc=f"preloading {size}x{size} images", leave=False)):
        im = Image.open(it["image_path"]).convert("RGB").resize((size, size), Image.BILINEAR)
        arr[i] = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)
    return torch.from_numpy(arr)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=20000); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args(); set_seed(0)

    tag = f"{short(DEFAULT_MODEL)}_grid3"
    srcA = f"{CKPT}/adv_a_{tag}_spatial2"; srcB = f"{CKPT}/adv_b_{tag}_spatial2_imagine"
    out = f"{CKPT}/adv_decoder_{tag}"; os.makedirs(out, exist_ok=True)

    banner("VD-1: load spatial2 imagine-track CLIP 3x3 features + preload 128x128 RGB")
    tr, vtr = prepare_split("train", a.n_train, "grid", 3, source="spatial2", track="imagine")
    imgs_u8 = preload_images(tr, 128)
    Z_all = vtr.target(list(range(len(tr))))  # [N, 9, 768] layer-normed (exact Phase B target space)

    dec = SharpDiagramDecoder(vtr.d_v).to(dev)
    opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = cosine_lr(opt, (len(tr) // a.bs) * a.epochs, warmup=50)
    print(f"SharpDiagramDecoder params: {sum(p.numel() for p in dec.parameters())/1e6:.2f}M")

    banner("VD-2: train decoder on true CLIP 3x3 features (L1 + edge loss)")
    for ep in range(a.epochs):
        dec.train(); perm = torch.randperm(len(tr)); ls = []
        pbar = tqdm(range(0, len(tr) - a.bs + 1, a.bs), desc=f"decoder ep {ep+1}/{a.epochs}")
        for i in pbar:
            idx = perm[i:i + a.bs]
            z = Z_all[idx].to(dev); y = imgs_u8[idx].to(dev, dtype=torch.float32) / 255.0
            pred = dec(z)
            # Weight non-white "ink" pixels 15x so outputting all-white is heavily penalized
            ink_w = 1.0 + 15.0 * (y.amin(dim=1, keepdim=True) < 0.92).float()
            loss = (ink_w * (pred - y).abs()).mean() + 2.0 * (ink_w * (pred - y).pow(2)).mean() + 0.5 * edge_loss(pred, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); ls.append(loss.item())
            pbar.set_postfix(loss=f"{sum(ls[-20:])/len(ls[-20:]):.4f}")
    torch.save({"decoder": dec.state_dict()}, f"{out}/decoder.pt"); dec.eval()

    banner("VD-3: render blank-slate imaginations on test & test_ood")
    tok, model = load_lm(DEFAULT_MODEL); d_model = model.config.hidden_size
    pm = load_lora(model, f"{srcA}/lora"); parts = lm_parts(pm); pm.eval()
    ckB = torch.load(f"{srcB}/head.pt")
    head = VisualImaginationHead(d_model, ckB["d_v"], ckB["n_tok"]).to(dev)
    head.load_state_dict(ckB["head"]); head.eval()

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fams = ["fit_ball_box", "fit_rect", "triangle", "spatial_grid", "grid_walk"]

    for split in ("test", "test_ood"):
        te, vte = prepare_split(split, 2000, "grid", 3, source="spatial2", track="imagine")
        tokenize_items(tok, te); H = prompt_hidden(parts, te, desc=f"hidden ({split})")
        # Pick 1 clear example per family (2 for triangle to show Yes & No!)
        picks = []
        for f in fams:
            cands = [j for j, it in enumerate(te) if it["family"] == f]
            if f == "triangle":
                y0 = next((j for j in cands if te[j]["answer"] == 0), cands[0])
                y1 = next((j for j in cands if te[j]["answer"] == 1), cands[1])
                picks += [y0, y1]
            else:
                picks.append(cands[0])

        fig, axes = plt.subplots(len(picks), 4, figsize=(13, 3.0 * len(picks)), squeeze=False)
        with torch.no_grad():
            z_true = vte.target(picks).to(dev)
            z_imag = head(H[torch.as_tensor(picks)].to(dev))
            rec_true = dec(z_true).float().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()
            rec_imag = dec(z_imag).float().cpu().clamp(0, 1).permute(0, 2, 3, 1).numpy()

        for r, j in enumerate(picks):
            it = te[j]
            axes[r, 0].axis("off")
            axes[r, 0].text(0, 0.5, f"[{it['family']}]\n" + textwrap.fill(it["question"], 30) + f"\n\nGold: {it['choices'][it['answer']]}", fontsize=8, va="center")
            axes[r, 1].imshow(Image.open(it["image_path"]).convert("RGB").resize((128, 128)))
            axes[r, 1].set_title("1. True Diagram", fontsize=9); axes[r, 1].axis("off")
            axes[r, 2].imshow(rec_true[r])
            axes[r, 2].set_title("2. Decoder(True CLIP 3x3)", fontsize=9); axes[r, 2].axis("off")
            axes[r, 3].imshow(rec_imag[r])
            axes[r, 3].set_title("3. Decoder(Blank-Slate Imagined)", fontsize=9); axes[r, 3].axis("off")

        plt.tight_layout()
        fn = f"{OUT}/vis_decoder_{split}.png"
        plt.savefig(fn, dpi=130)
        plt.close(fig)
        print("saved visual imagination figure ->", fn)
    print("\nVIS DECODER OK")

if __name__ == "__main__":
    main()