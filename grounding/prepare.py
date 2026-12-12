"""Prepare an oracle-candidate RefCOCO task from original COCO instance boxes."""

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def collect_refs(data, cache, train_ids=None):
    files = sorted([*cache.glob("*/images/*.jpg"), *cache.glob("*.jpg")])
    available = {
        int(p.stem.rsplit("_", 1)[-1]): p.resolve()
        for p in files
        if p.stem.rsplit("_", 1)[-1].isdigit()
    }
    if train_ids is not None:
        missing = train_ids - available.keys()
        if missing:
            raise ValueError(
                f"Training cache is missing {len(missing)} requested images"
            )
        available = {i: available[i] for i in train_ids}
    splits = {}
    train = {}
    for row in pq.read_table(
        data / "train.parquet", columns=["image_id", "ann_id", "captions", "split"]
    ).to_pylist():
        i = row["image_id"]
        if i in available and row["split"] == "train":
            image = train.setdefault(i, {"path": str(available[i]), "queries": []})
            image["queries"].extend((text, row["ann_id"]) for text in row["captions"])
    splits["train"] = train
    if train_ids is not None:
        assert train.keys() == train_ids
    image_dir = data / "images"
    image_dir.mkdir(exist_ok=True)
    for name in ("val", "testA", "testB"):
        images = {}
        for batch in pq.ParquetFile(data / f"{name}.parquet").iter_batches(
            batch_size=12
        ):
            for row in batch.to_pylist():
                i = row["image_info"]["id"]
                path = image_dir / f"{i}.jpg"
                if not path.exists():
                    path.write_bytes(row["image"]["bytes"])
                queries = [
                    (s["sent"], ref["ref_info"]["ann_id"])
                    for ref in row["ref_list"]
                    for s in ref["ref_info"]["sentences"]
                ]
                assert i not in images
                images[i] = {"path": str(path.resolve()), "queries": queries}
        splits[name] = images
    ids = [i for images in splits.values() for i in images]
    assert len(ids) == len(set(ids)), "Overlapping image IDs between RefCOCO splits"
    return splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--image-cache", type=Path, required=True)
    ap.add_argument(
        "--train-ids", type=Path, help="Restrict training to a saved image ID list"
    )
    args = ap.parse_args()
    ids = set(json.loads(args.train_ids.read_text())) if args.train_ids else None
    splits = collect_refs(args.data, args.image_cache, ids)
    wanted = {i for images in splits.values() for i in images}
    with (
        zipfile.ZipFile(args.data / "coco.zip") as archive,
        archive.open("annotations/instances_train2017.json") as stream,
    ):
        coco = json.load(stream)
    sizes = {row["id"]: (row["width"], row["height"]) for row in coco["images"]}
    candidates = defaultdict(list)
    for ann in coco["annotations"]:
        i = ann["image_id"]
        if i not in wanted or ann["iscrowd"]:
            continue
        w, h = sizes[i]
        x, y, width, height = ann["bbox"]
        box = [
            max(0.0, x / w),
            max(0.0, y / h),
            min(1.0, (x + width) / w),
            min(1.0, (y + height) / h),
        ]
        if box[2] > box[0] and box[3] > box[1]:
            candidates[i].append([ann["id"], ann["category_id"], *box])
    for name, images in splits.items():
        records = []
        lost = 0
        for i, row in sorted(images.items()):
            boxes = sorted(candidates[i])
            index = {box[0]: j for j, box in enumerate(boxes)}
            queries = [[t, index[a]] for t, a in row["queries"] if a in index]
            lost += len(row["queries"]) - len(queries)
            if queries:
                records.append(
                    {"id": i, "path": row["path"], "boxes": boxes, "queries": queries}
                )
        (args.data / f"{name}.json").write_text(json.dumps(records))
        print(
            name,
            len(records),
            "images",
            sum(len(r["queries"]) for r in records),
            "queries",
            sum(len(r["boxes"]) for r in records),
            "candidates",
            lost,
            "missing targets",
            flush=True,
        )


if __name__ == "__main__":
    main()
