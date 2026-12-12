"""Independently recount saved predictions against the manifests and draw two examples."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont, ImageOps


def plus_queries(rows, data, split):
    captions = defaultdict(list)
    for ref in pq.read_table(
        data / f"plus-{split}.parquet",
        columns=["image_id", "ann_id", "captions", "split"],
    ).to_pylist():
        assert ref["split"] == split
        captions[ref["image_id"]].extend((t, ref["ann_id"]) for t in ref["captions"])
    assert captions.keys() == {r["id"] for r in rows}
    result = []
    for r in rows:
        index = {b[0]: i for i, b in enumerate(r["boxes"])}
        result.append(dict(r, queries=[[t, index[a]] for t, a in captions[r["id"]]]))
    return result


def recount(rows, predictions):
    hits = overlap_hits = pair_hits = pairs = queries = 0
    for row in rows:
        count = len(row["queries"])
        local = predictions[:, queries : queries + count]
        for i, (_, truth) in enumerate(row["queries"]):
            expected = row["boxes"][truth]
            for output in local[:, i]:
                assert 0 <= output < len(row["boxes"])
                hits += int(output == truth)
                b = row["boxes"][output]
                iw = max(0.0, min(b[4], expected[4]) - max(b[2], expected[2]))
                ih = max(0.0, min(b[5], expected[5]) - max(b[3], expected[3]))
                total = (
                    (b[4] - b[2]) * (b[5] - b[3])
                    + (expected[4] - expected[2]) * (expected[5] - expected[3])
                    - iw * ih
                )
                overlap_hits += int(iw * ih >= 0.5 * total)
            for j, (_, other) in enumerate(row["queries"][:i]):
                if other != truth and row["boxes"][other][1] == expected[1]:
                    pairs += 1
                    pair_hits += sum(
                        int(x == truth and y == other)
                        for x, y in zip(local[:, i], local[:, j])
                    )
        queries += count
    n = len(predictions)
    assert queries == predictions.shape[1]
    return {
        "exact": 100 * hits / (n * queries),
        "iou50": 100 * overlap_hits / (n * queries),
        "same_category_pair_both": 100 * pair_hits / (n * pairs),
        "pairs": pairs,
    }


def draw_cases(rows, preds, single, crop, out):
    # Purposively chosen to illustrate a success and failure, not a frequency estimate.
    cases = [(9017, "bottom right donut"), (119129, "chair with towel on it")]
    rects = []
    canvas = Image.new("RGB", (1060, 515), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    heading = ImageFont.load_default(size=23)
    for k, (image_id, caption) in enumerate(cases):
        offset = 0
        for r in rows:
            if r["id"] == image_id:
                break
            offset += len(r["queries"])
        i = next(i for i, q in enumerate(r["queries"]) if q[0] == caption)
        target = r["queries"][i][1]
        exterior = int(preds["roi_mean_appearance"][1, offset + i])
        shared = int(preds[single][1, offset + i])
        tight = int(preds[crop][1, offset + i])
        with Image.open(r["path"]) as raw:
            frame = ImageOps.contain(raw.convert("RGB"), (505, 355))
        x, y = 14 + k * 532, 48
        draw.text((x, 12), caption, fill="#152626", font=heading)
        canvas.paste(frame, (x, y))
        for label, color in [
            (target, "#34ef87"),
            ((exterior if k == 0 else shared), "#ff8b21"),
        ]:
            b = r["boxes"][label]
            coords = tuple(
                (x if i % 2 == 0 else y) + int(v * frame.size[i % 2])
                for i, v in enumerate(b[2:])
            )
            draw.rectangle(coords, outline=color, width=4)
        line1 = (
            "Green: shared model and target"
            if k == 0
            else "Green: tight crop and target"
        )
        line2 = (
            "Orange: appearance-only prediction"
            if k == 0
            else "Orange: shared model prediction"
        )
        draw.text((x, 418), line1, font=font, fill="#065338")
        draw.text((x, 451), line2, font=font, fill="#a0400a")
        rects.append(
            {
                "image": image_id,
                "text": caption,
                "target": target,
                "appearance": exterior,
                "single": shared,
                "tight": tight,
                "seed": 42,
            }
        )
    canvas.save(out / "cases.jpg", quality=87)
    return rects


def main(args):
    rows = {
        s: json.loads((args.data / f"{s}.json").read_text())
        for s in ("train", "val", "testA", "testB")
    }
    ids = [r["id"] for rs in rows.values() for r in rs]
    assert len(ids) == len(set(ids))
    (args.out / "train-image-ids.json").write_text(
        json.dumps([r["id"] for r in rows["train"]]) + "\n"
    )
    main_result = json.loads((args.out / "metrics.json").read_text())
    single, crop = main_result["selected"], main_result["selected_crop"]
    result = {"disjoint_images": len(ids), "splits": {}, "checks": {}}
    for name, splitrows in rows.items():
        result["splits"][name] = [
            len(splitrows),
            sum(len(r["queries"]) for r in splitrows),
            sum(len(r["boxes"]) for r in splitrows),
        ]
    for name, plus in [("metrics", False), ("transfer", True)]:
        metrics = json.loads((args.out / f"{name}.json").read_text())
        for s in ("testA", "testB"):
            manifest = plus_queries(rows[s], args.data, s) if plus else rows[s]
            prefix = "plus-" if plus else ""
            with np.load(args.out / f"{prefix}pred-{s}.npz") as p:
                for model in (single, crop):
                    summary = recount(manifest, p[model])
                    ref = metrics["tests"][s]["metrics"][model]
                    assert all(abs(ref[k] - v) < 1e-9 for k, v in summary.items())
                    result["checks"][f"{name}/{s}/{model}"] = summary
                if s == "testB" and not plus:
                    result["cases"] = draw_cases(manifest, p, single, crop, args.out)
    feature_time = {}
    for p in sorted(args.cache.glob("*.npz")):
        with np.load(p) as a:
            feature_time[p.stem] = float(a["seconds"])
    result["feature_seconds"] = feature_time
    result["fit_seconds"] = sum(
        f["seconds"] for runs in main_result["fit"].values() for f in runs
    )
    (args.out / "checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "Checks passed for both datasets, both splits and both validation-selected models."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("out", "cache", "data"):
        p.add_argument("--" + a, type=Path, required=True)
    main(p.parse_args())
