"""One image and one expression per request, including image transforms and scoring."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

if __package__:
    from .dataset import Dataset
    from .experiment import predict
    from .inference import live_batch
    from .model import Ranker, spatial_words
else:  # Also support running this file directly.
    from dataset import Dataset
    from experiment import predict
    from inference import live_batch
    from model import Ranker, spatial_words


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    ds = Dataset(args.data, args.cache, "val")
    fits = {}
    for p in args.models.glob("*-17/fit.json"):
        name = json.loads(p.read_text())["variant"]
        runs = [
            json.loads((args.models / f"{name}-{s}" / "fit.json").read_text())
            for s in (17, 42, 91)
        ]
        fits[name] = np.mean([max(r["val_exact"]) for r in runs])
    single = max(
        (v for v in fits if v.startswith("roi_") and "tile" not in v), key=fits.get
    )
    dual_crop = max(
        (v for v in fits if v.startswith("crop_") and "tight" not in v), key=fits.get
    )
    variants = [single, "roi_tile_mean_relative", "crop_tight_mean_relative", dual_crop]
    vision = (
        AutoModel.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16
        )
        .cuda()
        .eval()
        .vision_model
    )
    heads, reference = {}, {}
    for name in variants:
        head = Ranker(name).cuda().eval()
        head.load_state_dict(
            torch.load(args.models / f"{name}-42" / "best.pt", weights_only=True)
        )
        heads[name] = head
        if "tile" in name:
            ds.use_tiles(args.cache, "val")
        reference[name] = predict(ds, head)[0]
    rng = np.random.default_rng(2026)
    indices = rng.choice(len(ds.rows), size=args.images + args.warmup, replace=False)
    rows = []
    for step, idx in enumerate(indices):
        row = ds.rows[idx]
        with Image.open(row["path"]) as raw:
            image = raw.convert("RGB")
        boxes = np.asarray(row["boxes"], dtype=np.float32)[:, 2:].copy()
        q = int(rng.integers(len(row["queries"])))
        qid = ds.qstarts[idx] + q
        query = (
            ds.arrays["text"][qid][None, None],
            torch.tensor(
                spatial_words(row["queries"][q][0]), device="cuda", dtype=torch.float32
            )[None, None],
        )
        record = {
            "image_id": row["id"],
            "query_index": q,
            "candidates": len(boxes),
            "ms": {},
            "agreement": {},
        }
        for name in rng.permutation(variants):
            torch.cuda.synchronize()
            start = time.perf_counter()
            b = live_batch(vision, name, image, boxes, query)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores, _ = heads[name](b)
            winner = scores.argmax(-1).item()
            torch.cuda.synchronize()
            record["ms"][name] = 1000 * (time.perf_counter() - start)
            record["agreement"][name] = bool(winner == reference[name][qid])
        if step >= args.warmup:
            rows.append(record)
    summary = {}
    for name in variants:
        ms = [r["ms"][name] for r in rows]
        n = np.asarray([r["candidates"] for r in rows])
        if name.startswith("roi"):
            inputs = np.full(len(n), 5 if "tile" in name else 1)
        else:
            inputs = n if "tight" in name else 2 * n
        summary[name] = {
            "mean_ms": float(np.mean(ms)),
            "p50_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)),
            "mean_inputs": float(inputs.mean()),
            "mean_vision_calls": float(np.ceil(inputs / 64).mean()),
            "agreement_with_cache": float(
                np.mean([r["agreement"][name] for r in rows])
            ),
        }
    out = {
        "gpu": torch.cuda.get_device_name(),
        "images": len(rows),
        "warmup": args.warmup,
        "mean_candidates": float(np.mean([r["candidates"] for r in rows])),
        "summary": summary,
        "records": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("data", "cache", "models", "model", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--images", type=int, default=150)
    p.add_argument("--warmup", type=int, default=12)
    main(p.parse_args())
