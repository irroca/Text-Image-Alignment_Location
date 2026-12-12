"""Train lightweight grounding heads on frozen regional and text features."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .dataset import Dataset, batch_order, labels
    from .model import Ranker, absolute, relative, rule_score, spatial_words, unit
else:  # Also support running this file directly.
    from dataset import Dataset, batch_order, labels
    from model import Ranker, absolute, relative, rule_score, spatial_words, unit

# Keep the original experiment module import surface available.
__all__ = [
    "Dataset",
    "Ranker",
    "absolute",
    "batch_order",
    "labels",
    "predict",
    "relative",
    "rule_score",
    "spatial_words",
    "train",
    "unit",
]


@torch.inference_mode()
def predict(dataset, model=None, view="tight", alpha=0.0, permute_geometry=False):
    if model is not None:
        model.eval()
    preds, same_class = [], []
    for idx in batch_order(len(dataset.rows)):
        b = dataset.batch(idx)
        if permute_geometry:
            for i, row_id in enumerate(idx):
                count = dataset.count[row_id]
                order = np.random.default_rng(dataset.rows[row_id]["id"]).permutation(
                    count
                )
                b["boxes"][i, order] = b["boxes"][i, np.roll(order, 1)]
        if model is None:
            score = b["text"] @ b[view].transpose(-1, -2) + alpha * rule_score(b)
            score.masked_fill_(~b["valid"][:, None], -1.0e4)
        else:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score, _ = model(b)
        preds.extend(score.argmax(-1)[b["qvalid"]].cpu().tolist())
        cat = b["category"].gather(1, b["target"])
        valid = (cat[:, :, None] == b["category"][:, None]) & b["valid"][:, None]
        same_class.extend(
            score.masked_fill(~valid, -1.0e4).argmax(-1)[b["qvalid"]].cpu().tolist()
        )
    return np.asarray(preds), np.asarray(same_class)


def train(args):
    trainset = Dataset(args.data, args.cache, "train")
    dev = Dataset(args.data, args.cache, "val")
    truth = labels(dev)
    for variant in args.variants:
        if "tile" in variant:
            trainset.use_tiles(args.cache, "train")
            dev.use_tiles(args.cache, "val")
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Ranker(variant).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.01)
            save = args.out / f"{variant}-{seed}"
            save.mkdir(parents=True, exist_ok=True)
            history = []
            best = -1.0
            start = time.monotonic()
            for epoch in range(1, args.epochs + 1):
                model.train()
                for idx in batch_order(len(trainset.rows), rng):
                    b = trainset.batch(idx)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        scores, visual = model(b)
                        loss = F.cross_entropy(
                            scores[b["qvalid"]], b["target"][b["qvalid"]]
                        )
                        if "distill" in variant:
                            # Frozen tight and context crop embeddings form a training-only teacher.
                            teacher = b["multi"]
                            align = 1 - (visual * teacher).sum(-1)
                            loss = loss + 2 * align[b["valid"]].mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                preds, _ = predict(dev, model)
                accuracy = float((preds == truth).mean())
                history.append(accuracy)
                if accuracy > best:
                    best = accuracy
                    torch.save(model.state_dict(), save / "best.pt")
                print(variant, seed, epoch, round(accuracy, 4), flush=True)
            (save / "fit.json").write_text(
                json.dumps(
                    {
                        "variant": variant,
                        "seed": seed,
                        "val_exact": history,
                        "seconds": time.monotonic() - start,
                        "parameters": sum(p.numel() for p in model.parameters()),
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 42, 91])
    p.add_argument("--epochs", type=int, default=7)
    torch.set_num_threads(2)
    train(p.parse_args())
