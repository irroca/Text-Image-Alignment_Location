"""Load cached image regions and expressions and batch candidates within each image."""

import json

import numpy as np
import torch

if __package__:
    from .model import spatial_words, unit
else:  # Also support running this file directly.
    from model import spatial_words, unit


class Dataset:
    """Keep one split's frozen features on GPU and pad only within each batch."""

    def __init__(self, data, cache, name):
        self.tile_arrays = None
        rows = json.loads((data / f"{name}.json").read_text())
        self.rows = rows
        self.count = np.array([len(r["boxes"]) for r in rows])
        self.starts = np.r_[0, self.count.cumsum()[:-1]]
        with np.load(cache / f"{name}.npz") as z:
            assert np.array_equal(z["ids"], [r["id"] for r in rows])
            boxes = np.array([b for r in rows for b in r["boxes"]])
            assert np.array_equal(z["ann_ids"], boxes[:, 0])
            self.arrays = {
                k: torch.from_numpy(z[k]).cuda()
                for k in ("tight", "context", "roi", "tokens", "text")
            }
        for k in ("tight", "context", "roi"):
            self.arrays[k] = unit(self.arrays[k])
        self.arrays["multi"] = unit(self.arrays["tight"] + self.arrays["context"])
        self.arrays["boxes"] = torch.tensor(
            boxes[:, 2:], dtype=torch.float32, device="cuda"
        )
        self.arrays["category"] = torch.tensor(
            boxes[:, 1], dtype=torch.long, device="cuda"
        )
        self.set_queries([r["queries"] for r in rows], self.arrays["text"])

    def set_queries(self, per_image, embeddings):
        assert len(per_image) == len(self.rows) and all(per_image)
        self.rows = [dict(row, queries=qs) for row, qs in zip(self.rows, per_image)]
        self.qcount = np.array([len(qs) for qs in per_image])
        self.qstarts = np.r_[0, self.qcount.cumsum()[:-1]]
        queries = [q for qs in per_image for q in qs]
        assert len(queries) == len(embeddings)
        self.arrays["text"] = unit(embeddings)
        self.arrays["target"] = torch.tensor([n for _, n in queries], device="cuda")
        self.arrays["words"] = torch.tensor(
            [spatial_words(t) for t, _ in queries], dtype=torch.float32, device="cuda"
        )

    def use_tiles(self, cache, name):
        if self.tile_arrays is None:
            with np.load(cache / f"{name}-tiles.npz") as z:
                ids = [b[0] for row in self.rows for b in row["boxes"]]
                assert np.array_equal(z["ann_ids"], ids)
                self.tile_arrays = {
                    "tile_roi": unit(torch.from_numpy(z["roi"]).cuda()),
                    "tile_tokens": torch.from_numpy(z["tokens"]).cuda(),
                }
        self.arrays.update(self.tile_arrays)

    def batch(self, images):
        def indices(starts, counts):
            x = np.arange(counts[images].max())[None]
            valid = x < counts[images, None]
            ids = np.where(valid, starts[images, None] + x, 0)
            return torch.as_tensor(ids, device="cuda"), torch.as_tensor(
                valid, device="cuda"
            )

        b, bmask = indices(self.starts, self.count)
        q, qmask = indices(self.qstarts, self.qcount)
        out = {"valid": bmask, "qvalid": qmask, "qids": q, "images": images}
        for k, v in self.arrays.items():
            out[k] = v[q] if k in ("text", "target", "words") else v[b]
        return out


def batch_order(n, rng=None):
    idx = np.arange(n) if rng is None else rng.permutation(n)
    return [idx[i : i + 24] for i in range(0, n, 24)]


def labels(dataset):
    return np.asarray([q[1] for r in dataset.rows for q in r["queries"]])
