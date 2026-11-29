from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from deadair.budget import TimeBudget
from deadair.constants import SEED
from deadair.features import Encoder, encode_recipe
from deadair.model import DeadAirTemporal, pad_batch
from deadair.recipe import load_jsonl

ROOT = Path(__file__).resolve().parents[1]


class FrameDataset(Dataset):
    def __init__(self, rows: list[dict], cache_dir: Path, enc: Encoder | None, every: int) -> None:
        self.rows = rows
        self.cache_dir = cache_dir
        self.enc = enc
        self.every = every

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        frames = encode_recipe(self.enc, r, self.cache_dir, every=self.every)  # type: ignore[arg-type]
        y = 1.0 if r["label"] == "speech" else 0.0
        return frames, np.float32(y), r["id"]


def _collate(batch, device):
    frames, ys, ids = zip(*batch)
    x, mask = pad_batch(list(frames), device)
    y = torch.tensor(ys, dtype=torch.float32, device=device)
    return x, mask, y, ids


def save_ckpt(path: Path, model: DeadAirTemporal, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load_guard(path: Path, device: str = "cpu") -> tuple[DeadAirTemporal, dict]:
    blob = torch.load(path, map_location=device, weights_only=False)
    meta = blob["meta"]
    model = DeadAirTemporal(
        enc_dim=meta["enc_dim"],
        hidden=meta["hidden"],
        n_heads=meta["n_heads"],
        n_layers=meta["n_layers"],
    )
    model.load_state_dict(blob["state_dict"])
    model.to(device)
    model.eval()
    return model, meta


@torch.no_grad()
def run_epoch_eval(model, loader, device) -> dict:
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    total = 0.0
    n = 0
    correct = 0
    tp = fp = tn = fn = 0
    for x, mask, y, _ids in loader:
        logits = model(x, mask)
        loss = loss_fn(logits, y)
        total += float(loss.item()) * len(y)
        n += len(y)
        pred = (torch.sigmoid(logits) >= 0.5).float()
        correct += int((pred == y).sum().item())
        tp += int(((pred == 1) & (y == 1)).sum().item())
        fp += int(((pred == 1) & (y == 0)).sum().item())
        tn += int(((pred == 0) & (y == 0)).sum().item())
        fn += int(((pred == 0) & (y == 1)).sum().item())
    return {
        "loss": total / max(n, 1),
        "acc": correct / max(n, 1),
        "n": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def precompute(rows, enc, cache_dir, every, budget: TimeBudget | None, tag: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows):
        if budget is not None:
            budget.check(f"feature extract {tag} {i}/{len(rows)}")
        encode_recipe(enc, r, cache_dir, every=every)
        if (i + 1) % 50 == 0:
            print(f"  {tag} features {i+1}/{len(rows)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=ROOT / "manifests" / "train.jsonl")
    p.add_argument("--val", type=Path, default=ROOT / "manifests" / "val.jsonl")
    p.add_argument("--cache", type=Path, default=ROOT / "data" / "features" / "tiny_en")
    p.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "deadair.pt")
    p.add_argument("--log", type=Path, default=ROOT / "results" / "train_log.jsonl")
    p.add_argument("--encoder", default="tiny.en")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--every", type=int, default=4)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-train", type=int, default=0, help="cap train recipes, 0 = all")
    p.add_argument("--max-val", type=int, default=0)
    p.add_argument("--time-budget", type=float, default=0, help="seconds, 0 = no limit")
    args = p.parse_args(argv)

    budget = TimeBudget(args.time_budget) if args.time_budget > 0 else None
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_rows = load_jsonl(args.train)
    val_rows = load_jsonl(args.val)
    if args.smoke:
        # keep class balance: 16 each
        tr_s = [r for r in train_rows if r["label"] == "speech"][:16]
        tr_n = [r for r in train_rows if r["label"] == "non_speech"][:16]
        train_rows = tr_s + tr_n
        va_s = [r for r in val_rows if r["label"] == "speech"][:8]
        va_n = [r for r in val_rows if r["label"] == "non_speech"][:8]
        val_rows = va_s + va_n
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, 8)
        args.layers = 1
        args.out = ROOT / "checkpoints" / "smoke.pt"
        args.log = ROOT / "results" / "train_log_smoke.jsonl"
    if args.max_train:
        train_rows = train_rows[: args.max_train]
    if args.max_val:
        val_rows = val_rows[: args.max_val]

    device = torch.device(args.device)
    enc = Encoder(args.encoder, device=args.device)
    print(f"extracting features with {args.encoder} on {args.device} (train={len(train_rows)} val={len(val_rows)})")
    precompute(train_rows, enc, args.cache, args.every, budget, "train")
    precompute(val_rows, enc, args.cache, args.every, budget, "val")
    enc_dim = enc.n_state
    # free encoder weights; features are on disk
    del enc
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = DeadAirTemporal(
        enc_dim=enc_dim,
        hidden=args.hidden,
        n_heads=args.heads,
        n_layers=args.layers,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    def make_loader(rows, shuffle):
        ds = FrameDataset(rows, args.cache, enc=None, every=args.every)
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=shuffle,
            collate_fn=lambda b: _collate(b, device),
            num_workers=0,
        )

    train_loader = make_loader(train_rows, True)
    val_loader = make_loader(val_rows, False)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    best = None
    best_path = args.out
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        if budget is not None:
            budget.check(f"train epoch {epoch}")
        model.train()
        running = 0.0
        n = 0
        for x, mask, y, _ids in train_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(x, mask)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            running += float(loss.item()) * len(y)
            n += len(y)
        val = run_epoch_eval(model, val_loader, device)
        rec = {
            "epoch": epoch,
            "train_loss": running / max(n, 1),
            "val": val,
            "elapsed": time.time() - t0,
        }
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"epoch {epoch} train_loss={rec['train_loss']:.4f} "
            f"val_loss={val['loss']:.4f} val_acc={val['acc']:.3f}",
            flush=True,
        )
        # Prefer higher val accuracy; if accuracy ties, keep the lower val loss.
        # A placeholder threshold of 0.5 is stored here (the training metric uses
        # sigmoid >= 0.5). The eval threshold is chosen later with --tune-manifest.
        score = (val["acc"], -val["loss"])
        if best is None or score > best:
            best = score
            meta = {
                "encoder": args.encoder,
                "enc_dim": enc_dim,
                "hidden": args.hidden,
                "n_heads": args.heads,
                "n_layers": args.layers,
                "every": args.every,
                "seed": args.seed,
                "threshold": 0.5,
                "epoch": epoch,
                "val": val,
            }
            save_ckpt(best_path, model, meta)
    acc = best[0] if best is not None else 0.0
    print(f"wrote {best_path} (best val acc={acc:.3f})")


if __name__ == "__main__":
    main()
