"""Train a multi-label CXR classifier on the *source* acquisition mixture and export scores/features.

Usage: python src/train.py --backbone convnext_tiny --epochs 12
Outputs: results/<backbone>/model.pt, results/<backbone>/outputs.npz, results/<backbone>/train_log.json
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import psutil
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from corruptions import SCENARIOS, apply_mixture, sample_assignment

ROOT = Path(__file__).resolve().parents[1]
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)
MEAN, STD = 0.5, 0.25


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(npz, split: str, device):
    x = torch.from_numpy(npz[f"{split}_images"]).to(device)  # N,H,W uint8
    y = torch.from_numpy(npz[f"{split}_labels"].astype(np.float32))
    return x, y


def to_input(xu8: torch.Tensor) -> torch.Tensor:
    return (xu8.float().unsqueeze(1) / 255.0)


def prep(x: torch.Tensor) -> torch.Tensor:
    return ((x - MEAN) / STD).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


def random_affine(x: torch.Tensor) -> torch.Tensor:
    b = x.shape[0]
    ang = (torch.rand(b, device=x.device) * 2 - 1) * 5 * np.pi / 180
    sc = 1 + (torch.rand(b, device=x.device) * 2 - 1) * 0.05
    th = torch.zeros(b, 2, 3, device=x.device)
    th[:, 0, 0] = sc * torch.cos(ang)
    th[:, 0, 1] = -sc * torch.sin(ang)
    th[:, 1, 0] = sc * torch.sin(ang)
    th[:, 1, 1] = sc * torch.cos(ang)
    th[:, :, 2] = (torch.rand(b, 2, device=x.device) * 2 - 1) * 0.04
    grid = F.affine_grid(th, x.shape, align_corners=False)
    return F.grid_sample(x, grid, padding_mode="border", align_corners=False)


@torch.no_grad()
def corrupt_fixed(xu8: torch.Tensor, scenario: str, seed: int, bs: int = 512) -> torch.Tensor:
    """Deterministically corrupt a split under a scenario; returns uint8 N,H,W on same device."""
    mix, sevp = SCENARIOS[scenario]
    gcpu = torch.Generator().manual_seed(seed)
    fam, sev = sample_assignment(len(xu8), mix, sevp, gcpu)
    gcuda = torch.Generator(device=xu8.device).manual_seed(seed)
    out = torch.empty_like(xu8)
    for i in range(0, len(xu8), bs):
        xb = to_input(xu8[i:i + bs])
        xc = apply_mixture(xb, fam[i:i + bs].to(xu8.device), sev[i:i + bs].to(xu8.device), gcuda)
        out[i:i + bs] = (xc.squeeze(1) * 255).round().clamp(0, 255).to(torch.uint8)
    return out, fam.numpy(), sev.numpy()


@torch.no_grad()
def predict(model, xu8: torch.Tensor, bs: int = 512):
    model.eval()
    probs, feats = [], []
    for i in range(0, len(xu8), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.forward_head(model.forward_features(prep(to_input(xu8[i:i + bs]))), pre_logits=True)
            logit = model.get_classifier()(f)
        probs.append(torch.sigmoid(logit.float()).cpu())
        feats.append(f.float().cpu().half())
    return torch.cat(probs).numpy(), torch.cat(feats).numpy()


def mean_auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=128)
    args = ap.parse_args()
    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    out_dir = ROOT / "results" / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(ROOT / "data" / f"chestmnist_{args.size}.npz")
    xtr, ytr = load_split(npz, "train", dev)
    xva, yva = load_split(npz, "val", dev)
    xte, yte = load_split(npz, "test", dev)
    del npz
    logger.info("data train %s val %s test %s | RAM used %.1f%%", tuple(xtr.shape), tuple(xva.shape), tuple(xte.shape),
                psutil.virtual_memory().percent)

    # fixed source-corrupted validation set (model selection only; seed differs from calibration export)
    xva_src, _, _ = corrupt_fixed(xva, "source", seed=1234)

    model = timm.create_model(args.backbone, pretrained=True, num_classes=ytr.shape[1]).to(dev)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    steps = args.epochs * (len(xtr) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    mix, sevp = SCENARIOS["source"]
    gcpu = torch.Generator().manual_seed(args.seed)
    gcuda = torch.Generator(device=dev).manual_seed(args.seed)
    ytr_d = ytr.to(dev)
    log, best = [], -1.0
    for ep in range(args.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr), device=dev)
        tot = 0.0
        for it in range(len(xtr) // args.bs):
            idx = perm[it * args.bs:(it + 1) * args.bs]
            x = to_input(xtr[idx])
            fam, sev = sample_assignment(len(idx), mix, sevp, gcpu)
            with torch.no_grad():
                x = apply_mixture(random_affine(x), fam.to(dev), sev.to(dev), gcuda)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(model(prep(x)).float(), ytr_d[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        pva, _ = predict(model, xva_src)
        auc = mean_auroc(yva.numpy(), pva)
        rec = {"epoch": ep, "loss": tot / (it + 1), "val_auroc": auc, "sec": time.time() - t0,
               "ram_pct": psutil.virtual_memory().percent,
               "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
        log.append(rec)
        logger.info(json.dumps(rec))
        if auc > best:
            best = auc
            torch.save(model.state_dict(), out_dir / "model.pt")
        (out_dir / "train_log.json").write_text(json.dumps(log, indent=1))

    model.load_state_dict(torch.load(out_dir / "model.pt"))
    export = {"y_val": yva.numpy().astype(np.uint8), "y_test": yte.numpy().astype(np.uint8)}
    # source calibration pool = val split under source mixture (new seed, disjoint from model selection noise)
    xs, fam, sev = corrupt_fixed(xva, "source", seed=2024)
    export["p_val"], export["f_val"] = predict(model, xs)
    export["fam_val"], export["sev_val"] = fam, sev
    for sc in SCENARIOS:
        xt, fam, sev = corrupt_fixed(xte, sc, seed=7 + list(SCENARIOS).index(sc))
        p, f = predict(model, xt)
        export[f"p_{sc}"], export[f"f_{sc}"], export[f"fam_{sc}"], export[f"sev_{sc}"] = p, f, fam, sev
        logger.info("%s test mean AUROC %.4f", sc, mean_auroc(yte.numpy(), p))
        if sc in ("source", "T1_rural_tele", "T4_extreme_photo"):
            np.save(out_dir / f"examples_{sc}.npy", xt[:16].cpu().numpy())
    # clean test (no corruption) for reference
    export["p_clean"], export["f_clean"] = predict(model, xte)
    logger.info("clean test mean AUROC %.4f", mean_auroc(yte.numpy(), export["p_clean"]))
    np.savez_compressed(out_dir / "outputs.npz", **export)
    logger.info("saved %s", out_dir / "outputs.npz")


if __name__ == "__main__":
    main()
