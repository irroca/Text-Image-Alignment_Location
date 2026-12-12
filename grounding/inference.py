"""Score candidate boxes for a new RGB image and expression on a CUDA device."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer

if __package__:
    from .features import crop, encode_captions, pixels
    from .model import Ranker, spatial_words, unit
    from .tiles import region_features
else:  # Also support running this file directly.
    from features import crop, encode_captions, pixels
    from model import Ranker, spatial_words, unit
    from tiles import region_features


def live_batch(vision, variant, image, boxes, query):
    b = {
        "boxes": torch.from_numpy(boxes).cuda()[None],
        "valid": torch.ones(1, len(boxes), device="cuda", dtype=torch.bool),
        "text": query[0],
        "words": query[1],
    }
    if not variant.startswith("crop"):
        tiled = "tile" in variant
        base, tokens, _ = region_features(vision, image, boxes, tiled)
        prefix = "tile_" if tiled else ""
        b[prefix + "roi"] = base[None]
        b[prefix + "tokens"] = tokens[None]
    else:
        scales = (1.0,) if "tight" in variant else (1.0, 1.5)
        views = np.stack([crop(image, box, scale) for scale in scales for box in boxes])
        embeddings = []
        for offset in range(0, len(views), 64):
            embeddings.append(
                vision(pixel_values=pixels(views[offset : offset + 64])).pooler_output
            )
        feats = unit(torch.cat(embeddings)).reshape(len(scales), 1, len(boxes), -1)
        b["tight"] = feats[0]
        if len(scales) > 1:
            b["context"] = feats[1]
            b["multi"] = unit(b["tight"] + b["context"])
    return b


@torch.inference_mode()
def main(args):
    torch.set_num_threads(2)
    with Image.open(args.image) as raw:
        image = raw.convert("RGB")
    w, h = image.size
    boxes = np.asarray(json.loads(args.boxes), dtype=np.float32)
    if (
        boxes.ndim != 2
        or boxes.shape[1] != 4
        or not len(boxes)
        or not np.isfinite(boxes).all()
    ):
        raise ValueError(
            "Provide a nonempty JSON array of finite pixel boxes [x1, y1, x2, y2]."
        )
    normalized = boxes / np.array([w, h, w, h], dtype=np.float32)
    if (
        np.any(normalized < 0)
        or np.any(normalized > 1)
        or np.any(normalized[:, 2:] <= normalized[:, :2])
    ):
        raise ValueError("Each box must have positive area and lie within the image.")
    variant = json.loads((args.head / "fit.json").read_text())["variant"]
    model = (
        AutoModel.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16
        )
        .cuda()
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    text = unit(
        torch.from_numpy(encode_captions(model, tokenizer, [args.text])).cuda()
    )[None]
    words = torch.tensor(spatial_words(args.text), dtype=torch.float32, device="cuda")[
        None, None
    ]
    head = Ranker(variant).cuda().eval()
    head.load_state_dict(
        torch.load(args.head / "best.pt", weights_only=True, map_location="cpu")
    )
    b = live_batch(model.vision_model, variant, image, normalized, (text, words))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores, _ = head(b)
    i = int(scores.argmax(-1).item())
    print(
        json.dumps(
            {"text": args.text, "candidate_index": i, "box_xyxy": boxes[i].tolist()},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("model", "head", "image"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument(
        "--boxes", required=True, help="JSON array of pixel boxes in xyxy order"
    )
    p.add_argument("--text", required=True)
    main(p.parse_args())
