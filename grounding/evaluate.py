"""Select on validation, then evaluate the frozen choices on complete testA/B."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .dataset import Dataset, labels
    from .experiment import predict
    from .model import Ranker, spatial_words
else:  # Also support running this file directly.
    from dataset import Dataset, labels
    from experiment import predict
    from model import Ranker, spatial_words


SEEDS = [17, 42, 91]
VARIANTS = [
    "geometry_only",
    "roi_appearance",
    "roi_absolute",
    "roi_absolute_distill",
    "roi_relative",
    "roi_relative_distill",
    "roi_mean_relative",
    "roi_uniform_relative",
    "crop_relative",
]
EXTENSION = [
    "roi_mean_appearance",
    "roi_mean_absolute",
    "roi_mean_uniform_relative",
    "crop_tight_mean_relative",
    "crop_mean_relative",
    "roi_tile_mean_relative",
]


def summarize(ds, predictions, same_category):
    # Average accuracies across independent seeds. No ensemble at inference.
    target = labels(ds)
    exact = predictions == target
    stats = {"exact": float(100 * exact.mean())}
    overlap, competing, spatial, small = [], [], [], []
    pair_hits = np.zeros(len(predictions))
    n_pairs = 0
    for image, start in zip(ds.rows, ds.qstarts):
        boxes = np.asarray(image["boxes"])
        coords, cats = boxes[:, 2:], boxes[:, 1]
        length = len(image["queries"])
        sl = slice(start, start + length)
        local_targets = target[sl]
        pred_box, target_box = coords[predictions[:, sl]], coords[local_targets]
        inter = np.maximum(
            0,
            np.minimum(pred_box[..., 2:], target_box[:, 2:])
            - np.maximum(pred_box[..., :2], target_box[:, :2]),
        ).prod(-1)
        pa = (pred_box[..., 2:] - pred_box[..., :2]).prod(-1)
        ta = (target_box[:, 2:] - target_box[:, :2]).prod(-1)
        small.extend(ta <= 0.05)
        overlap.append(inter / (pa + ta - inter).clip(1e-10) >= 0.5)
        competing.extend((cats[None] == cats[local_targets, None]).sum(1) > 1)
        spatial.extend(any(spatial_words(text)[:5]) for text, _ in image["queries"])
        valid = np.triu(
            (local_targets[:, None] != local_targets)
            & (cats[local_targets, None] == cats[local_targets]),
            k=1,
        )
        pair_hits += (exact[:, sl, None] & exact[:, None, sl] & valid).sum((1, 2))
        n_pairs += int(valid.sum())
    competing, spatial, small = map(np.asarray, (competing, spatial, small))
    stats.update(
        iou50=float(100 * np.concatenate(overlap, axis=1).mean()),
        same_category_only=float(
            100 * (same_category[:, competing] == target[competing]).mean()
        ),
        same_category_pair_both=float(100 * pair_hits.mean() / n_pairs),
        pairs=n_pairs,
        spatial_exact=float(100 * exact[:, spatial].mean()),
        spatial_queries=int(spatial.sum()),
        nonspatial_exact=float(100 * exact[:, ~spatial].mean()),
        competing_queries=int(competing.sum()),
        small_exact=float(100 * exact[:, small].mean()),
        small_queries=int(small.sum()),
        larger_exact=float(100 * exact[:, ~small].mean()),
        seeds_exact=(100 * exact.mean(1)).tolist(),
    )
    return stats


def paired_delta(ds, first, second):
    target = labels(ds)
    diff = (first == target).mean(0) - (second == target).mean(0)
    sums = np.add.reduceat(diff, ds.qstarts)
    rng = np.random.default_rng(42)
    estimates = []
    for _ in range(40):
        sample = rng.integers(len(sums), size=(50, len(sums)))
        estimates.extend(sums[sample].sum(1) / ds.qcount[sample].sum(1))
    return {
        "pp": float(100 * diff.mean()),
        "ci95_pp": (100 * np.quantile(estimates, [0.025, 0.975])).tolist(),
    }


def main(args):
    torch.set_num_threads(2)
    dev = Dataset(args.data, args.cache, "val")
    truth = labels(dev)
    rule_grid = {}
    for view in ("multi", "roi", "tight"):
        rule_grid[view] = {
            str(a): float(100 * (predict(dev, view=view, alpha=a)[0] == truth).mean())
            for a in (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4)
        }
    alphas = {k: float(max(v, key=v.get)) for k, v in rule_grid.items()}
    variants = VARIANTS + (EXTENSION if args.extension else [])
    fit = {
        name: [
            json.loads((args.models / f"{name}-{seed}" / "fit.json").read_text())
            for seed in SEEDS
        ]
        for name in variants
    }
    val_scores = {
        k: 100 * float(np.mean([max(f["val_exact"]) for f in records]))
        for k, records in fit.items()
    }
    chosen = max(
        (k for k in variants if k.startswith("roi_") and "tile" not in k),
        key=val_scores.get,
    )
    crop = max((k for k in variants if k.startswith("crop_")), key=val_scores.get)
    print("Selected on validation:", chosen, val_scores, flush=True)
    result = {
        "selected": chosen,
        "selected_crop": crop,
        "seeds": SEEDS,
        "val_exact": val_scores,
        "rule_val": rule_grid,
        "rule_alphas": alphas,
        "fit": fit,
        "tests": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    del dev
    for split in ("testA", "testB"):
        ds = Dataset(args.data, args.cache, split)
        pred, same = defaultdict(list), defaultdict(list)
        for label, view, alpha in [
            ("tight", "tight", 0),
            ("context", "context", 0),
            ("multi", "multi", 0),
            ("roi", "roi", 0),
            ("multi_rule", "multi", alphas["multi"]),
            ("roi_rule", "roi", alphas["roi"]),
            ("tight_rule", "tight", alphas["tight"]),
        ]:
            p, c = predict(ds, view=view, alpha=alpha)
            pred[label].append(p)
            same[label].append(c)
        for variant in variants:
            if "tile" in variant:
                ds.use_tiles(args.cache, split)
            for seed in SEEDS:
                model = Ranker(variant).cuda().eval()
                weights = args.models / f"{variant}-{seed}" / "best.pt"
                model.load_state_dict(
                    torch.load(weights, map_location="cpu", weights_only=True)
                )
                p, c = predict(ds, model)
                pred[variant].append(p)
                same[variant].append(c)
                if variant == chosen:
                    p, c = predict(ds, model, permute_geometry=True)
                    pred["permuted_geometry"].append(p)
                    same["permuted_geometry"].append(c)
        pred = {k: np.stack(v) for k, v in pred.items()}
        stats = {k: summarize(ds, v, np.stack(same[k])) for k, v in pred.items()}
        comparisons = [
            (chosen, k)
            for k in (
                "tight",
                "multi_rule",
                "roi_appearance",
                "roi_absolute",
                "crop_relative",
                "permuted_geometry",
            )
            if chosen != k
        ]
        comparisons += [
            ("roi_relative", "roi_absolute"),
            ("roi_relative", "roi_uniform_relative"),
            ("roi_relative", "roi_mean_relative"),
            ("roi_relative_distill", "roi_relative"),
        ]
        if args.extension:
            comparisons += [
                (chosen, crop),
                ("roi_mean_absolute", "roi_mean_appearance"),
                ("roi_mean_relative", "roi_mean_absolute"),
                ("roi_mean_relative", "roi_mean_uniform_relative"),
                ("roi_tile_mean_relative", "roi_mean_relative"),
                ("roi_tile_mean_relative", crop),
                ("roi_tile_mean_relative", "crop_mean_relative"),
                (chosen, "crop_tight_mean_relative"),
            ]
        deltas = {
            f"{left} vs {right}": paired_delta(ds, pred[left], pred[right])
            for left, right in comparisons
        }
        result["tests"][split] = {
            "images": len(ds.rows),
            "queries": int(ds.qcount.sum()),
            "candidates": int(ds.count.sum()),
            "metrics": stats,
            "paired": deltas,
        }
        np.savez_compressed(args.out / f"pred-{split}.npz", **pred)
        print(split, stats[chosen], flush=True)
        del ds
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("data", "cache", "models", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--extension", action="store_true")
    main(p.parse_args())
