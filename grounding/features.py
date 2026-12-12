"""Extract two crop baselines and single-image ROI features from the same SigLIP2."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer


def resize(image):
    return np.asarray(image.resize((384, 384), Image.Resampling.BILINEAR))


def crop(image, box, scale):
    x1, y1, x2, y2 = box
    w, h = image.size
    cx, cy = (x1 + x2) * w / 2, (y1 + y2) * h / 2
    dx, dy = (x2 - x1) * w * scale / 2, (y2 - y1) * h * scale / 2
    left = max(0, min(w - 1, int(np.floor(cx - dx))))
    top = max(0, min(h - 1, int(np.floor(cy - dy))))
    right = min(w, max(left + 1, int(np.ceil(cx + dx))))
    bottom = min(h, max(top + 1, int(np.ceil(cy + dy))))
    return resize(image.crop((left, top, right, bottom)))


class Records(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        boxes = np.asarray(row["boxes"], dtype=np.float32)[:, 2:]
        with Image.open(row["path"]) as raw:
            image = raw.convert("RGB")
            views = [
                np.stack([crop(image, box, scale) for box in boxes])
                for scale in (1.0, 1.5)
            ]
            return resize(image), boxes, views


def pixels(images):
    return (
        torch.as_tensor(images, device="cuda")
        .permute(0, 3, 1, 2)
        .float()
        .div_(127.5)
        .sub_(1.0)
        .to(torch.bfloat16)
    )


def sample_regions(patch_grid, boxes, side=4):
    b = torch.as_tensor(boxes, device=patch_grid.device, dtype=torch.float32)
    u = (torch.arange(side, device=b.device) + 0.5) / side
    y, x = torch.meshgrid(u, u, indexing="ij")
    offsets = torch.stack((x, y), dim=-1)
    coords = (
        b[:, None, None, :2] + (b[:, None, None, 2:] - b[:, None, None, :2]) * offsets
    )
    grid = (2 * coords - 1).reshape(1, -1, side, 2)
    sampled = F.grid_sample(
        patch_grid[None].float(), grid, align_corners=False, padding_mode="border"
    )
    return (
        sampled[0].permute(1, 2, 0).reshape(len(b), side * side, -1).to(torch.bfloat16)
    )


def as_half(tensor):
    return tensor.to(torch.float16).cpu().numpy()


def encode_captions(model, tokenizer, captions):
    unique = list(dict.fromkeys(captions))
    index = {text: n for n, text in enumerate(unique)}
    encoded = []
    for offset in range(0, len(unique), 256):
        batch = tokenizer(
            unique[offset : offset + 256],
            truncation=True,
            max_length=64,
            padding="max_length",
            return_tensors="pt",
        ).to("cuda")
        encoded.append(as_half(model.text_model(**batch).pooler_output))
    return np.concatenate(encoded)[[index[t] for t in captions]]


@torch.inference_mode()
def extract(args):
    torch.set_num_threads(2)
    model = (
        AutoModel.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = json.loads((args.data / f"{args.split}.json").read_text())
    loader = DataLoader(Records(rows), batch_size=4, num_workers=4, collate_fn=list)
    result = {k: [] for k in ("tight", "context", "tokens", "roi")}
    start = time.monotonic()
    for batch_id, batch in enumerate(loader):
        full = pixels(np.stack([item[0] for item in batch]))
        h = model.vision_model(pixel_values=full).last_hidden_state
        grid_side = int(h.shape[1] ** 0.5)
        assert grid_side**2 == h.shape[1]
        grids = h.transpose(1, 2).reshape(len(batch), -1, grid_side, grid_side)
        tokens = torch.cat(
            [sample_regions(g, item[1]) for g, item in zip(grids, batch)]
        )
        result["tokens"].append(as_half(tokens))
        result["roi"].append(as_half(model.vision_model.head(tokens)))
        for k, name in enumerate(("tight", "context")):
            views = np.concatenate([item[2][k] for item in batch])
            for begin in range(0, len(views), 64):
                emb = model.vision_model(
                    pixel_values=pixels(views[begin : begin + 64])
                ).pooler_output
                result[name].append(as_half(emb))
        if batch_id % 100 == 0:
            print(args.split, batch_id * 4, "/", len(rows), flush=True)

    captions = [text for row in rows for text, _ in row["queries"]]
    args.out.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.concatenate(blocks) for key, blocks in result.items()}
    arrays["text"] = encode_captions(model, tokenizer, captions)
    arrays["ids"] = np.array([r["id"] for r in rows])
    arrays["ann_ids"] = np.array([b[0] for r in rows for b in r["boxes"]])
    arrays["seconds"] = np.asarray(time.monotonic() - start)
    temp = args.out / f"{args.split}.part.npz"
    np.savez(temp, **arrays)
    temp.replace(args.out / f"{args.split}.npz")
    print(args.split, "complete", float(arrays["seconds"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", required=True)
    extract(p.parse_args())
