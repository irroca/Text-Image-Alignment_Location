"""Shared multiscale region features. All boxes see the same four zoom windows."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

if __package__:
    from .features import as_half, pixels, resize, sample_regions
    from .model import unit
else:  # Also support running this file directly.
    from features import as_half, pixels, resize, sample_regions
    from model import unit


def vision_grids(vision, views):
    sequence = vision(pixel_values=pixels(np.stack(views))).last_hidden_state
    side = int(sequence.shape[1] ** 0.5)
    return sequence.transpose(1, 2).reshape(len(views), -1, side, side)


def region_features(vision, image, boxes, with_tiles):
    views = [resize(image)]
    bounds = []
    if with_tiles:
        w, h = image.size
        tw, th = max(1, round(0.65 * w)), max(1, round(0.65 * h))
        for y in (0, h - th):
            for x in (0, w - tw):
                views.append(resize(image.crop((x, y, x + tw, y + th))))
                bounds.append([x / w, y / h, (x + tw) / w, (y + th) / h])
    grids = vision_grids(vision, views)
    tokens = sample_regions(grids[0], boxes)
    base = unit(vision.head(tokens))
    if not with_tiles:
        return base, tokens, 0

    # Choose the window containing the largest fraction of each candidate.
    # Among tied windows, prefer the center closest to the candidate center.
    windows = np.asarray(bounds, dtype=np.float32)
    size = windows[:, 2:] - windows[:, :2]
    lo = np.maximum(boxes[:, None, :2], windows[None, :, :2])
    hi = np.minimum(boxes[:, None, 2:], windows[None, :, 2:])
    area = (boxes[:, 2:] - boxes[:, :2]).prod(-1)
    coverage = np.maximum(0, hi - lo).prod(-1) / area[:, None]
    centers = (boxes[:, 2:] + boxes[:, :2]) / 2
    distances = ((centers[:, None] - (windows[:, 2:] + windows[:, :2]) / 2) ** 2).sum(
        -1
    )
    best = np.lexsort((distances, -np.round(coverage, 6)), axis=1)[:, 0]
    eligible = coverage[np.arange(len(boxes)), best] >= 0.98
    for j, window in enumerate(windows):
        ids = np.flatnonzero((best == j) & eligible)
        if len(ids):
            scaled = ((boxes[ids].reshape(-1, 2, 2) - window[:2]) / size[j]).clip(0, 1)
            zoom = sample_regions(grids[j + 1], scaled.reshape(-1, 4))
            base[ids] = unit(base[ids] + unit(vision.head(zoom)))
            tokens[ids] = ((tokens[ids].float() + zoom.float()) / 2).to(tokens.dtype)
    return base, tokens, int(eligible.sum())


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    model = (
        AutoModel.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )
    rows = json.loads((args.data / f"{args.split}.json").read_text())
    rois, samples, n_zoom = [], [], 0
    start = time.monotonic()
    for i, row in enumerate(rows):
        boxes = np.asarray(row["boxes"], dtype=np.float32)[:, 2:]
        with Image.open(row["path"]) as raw:
            roi, tokens, zoom = region_features(
                model.vision_model, raw.convert("RGB"), boxes, True
            )
        rois.append(as_half(roi))
        samples.append(as_half(tokens))
        n_zoom += zoom
        if i % 500 == 0:
            print(args.split, i, "/", len(rows), flush=True)
    ids = [b[0] for r in rows for b in r["boxes"]]
    args.out.mkdir(parents=True, exist_ok=True)
    temp = args.out / f"{args.split}-tiles.part.npz"
    np.savez(
        temp,
        roi=np.concatenate(rois),
        tokens=np.concatenate(samples),
        ann_ids=ids,
        eligible=n_zoom,
        seconds=time.monotonic() - start,
    )
    temp.replace(args.out / f"{args.split}-tiles.npz")
    print(
        "complete",
        args.split,
        n_zoom,
        "/",
        len(ids),
        time.monotonic() - start,
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("data", "out", "model"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--split", required=True)
    main(parser.parse_args())
