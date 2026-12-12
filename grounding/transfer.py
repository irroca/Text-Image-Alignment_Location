"""Evaluate frozen RefCOCO heads with RefCOCO+ expressions on identical images and boxes."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

if __package__:
    from .dataset import Dataset
    from .evaluate import paired_delta, summarize
    from .experiment import predict
    from .features import encode_captions
    from .model import Ranker
else:  # Also support running this file directly.
    from dataset import Dataset
    from evaluate import paired_delta, summarize
    from experiment import predict
    from features import encode_captions
    from model import Ranker


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    locked = json.loads(args.metrics.read_text())
    single, crop = locked["selected"], locked["selected_crop"]
    names = list(
        dict.fromkeys(
            [
                "geometry_only",
                "roi_mean_appearance",
                "roi_mean_absolute",
                single,
                "roi_mean_relative",
                crop,
            ]
        )
    )
    model = (
        AutoModel.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    seen = {
        r["id"]
        for s in ("train", "val")
        for r in json.loads((args.data / f"{s}.json").read_text())
    }
    results = {
        "trained_on": "RefCOCO train subset",
        "seeds": locked["seeds"],
        "tests": {},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for split in ("testA", "testB"):
        data = Dataset(args.data, args.cache, split)
        plus = pq.read_table(
            args.data / f"plus-{split}.parquet",
            columns=["image_id", "ann_id", "captions", "split"],
        ).to_pylist()
        by_image = defaultdict(list)
        for row in plus:
            assert row["split"] == split
            by_image[row["image_id"]].extend(
                (text, row["ann_id"]) for text in row["captions"]
            )
        assert set(by_image) == {r["id"] for r in data.rows}
        assert not seen.intersection(by_image)
        per_image = []
        overlaps = 0
        for pic in data.rows:
            ids = {b[0]: i for i, b in enumerate(pic["boxes"])}
            queries = [[text, ids[ann]] for text, ann in by_image[pic["id"]]]
            original = {(t.lower().strip(), i) for t, i in pic["queries"]}
            overlaps += sum((t.lower().strip(), i) in original for t, i in queries)
            per_image.append(queries)
        captions = [t for qs in per_image for t, _ in qs]
        data.set_queries(
            per_image,
            torch.from_numpy(encode_captions(model, tokenizer, captions)).cuda(),
        )
        preds, stats = {}, {}
        for variant in ["tight", "tight_rule", *names]:
            ps, cs = [], []
            if variant in ("tight", "tight_rule"):
                alpha = locked["rule_alphas"]["tight"] if variant == "tight_rule" else 0
                p, c = predict(data, view="tight", alpha=alpha)
                ps.append(p)
                cs.append(c)
            else:
                for seed in locked["seeds"]:
                    head = Ranker(variant).cuda().eval()
                    head.load_state_dict(
                        torch.load(
                            args.models / f"{variant}-{seed}" / "best.pt",
                            weights_only=True,
                        )
                    )
                    p, c = predict(data, head)
                    ps.append(p)
                    cs.append(c)
            preds[variant] = np.stack(ps)
            stats[variant] = summarize(data, preds[variant], np.stack(cs))
        comparisons = [
            (single, crop),
            ("roi_mean_absolute", "roi_mean_appearance"),
            ("roi_mean_relative", "roi_mean_absolute"),
            (single, "roi_mean_appearance"),
        ]
        pairs = {
            f"{l} vs {r}": paired_delta(data, preds[l], preds[r])
            for l, r in comparisons
        }
        results["tests"][split] = {
            "queries": len(captions),
            "same_original_text_and_target": overlaps,
            "images": len(data.rows),
            "metrics": stats,
            "paired": pairs,
        }
        np.savez_compressed(args.out / f"plus-pred-{split}.npz", **preds)
        print(split, {k: round(v["exact"], 2) for k, v in stats.items()}, flush=True)
    results["seconds"] = time.monotonic() - start
    (args.out / "transfer.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("data", "cache", "models", "model", "metrics", "out"):
        p.add_argument("--" + a, type=Path, required=True)
    main(p.parse_args())
