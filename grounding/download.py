"""Fetch public experiment inputs by revision and verify their original SHA-256."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import IncompleteRead
import json
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "grounding/results"
MODEL = "google/siglip2-base-patch16-384/resolve/f775b65a79762255128c981547af89addcfe0f88"
COCO = "https://s3.us-east-1.amazonaws.com/images.cocodataset.org"
DATASETS = [
    ("jxu124/refcoco", "9fba8200c5326e996f789191f095bd464ef1d09e", {
        "train": "train-00000-of-00001-94431d5f4bd5b93f.parquet",
    }),
    ("jxu124/refcoco-benchmark", "2f2f892835bbf44b4db81f1c4ad6d46a3e9e4359", {
        "val": "refcoco_unc_val-00000-of-00001-350dcb478fc06c10.parquet",
        "testA": "refcoco_unc_testA-00000-of-00001-fb1cac930bec2ffc.parquet",
        "testB": "refcoco_unc_testB-00000-of-00001-c2632bb854441e46.parquet",
    }),
    ("jxu124/refcocoplus", "12e20b0b6039fbf656e89e2f26597e84c1037847", {
        "plus-testA": "test-00000-of-00001-2b8e5d26906553b9.parquet",
        "plus-testB": "testB-00000-of-00001-4f1178d399f1874a.parquet",
    }),
]


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(job):
    url, path, expected = job
    if path.exists():
        if checksum(path) == expected:
            return
        raise ValueError(f"Existing file differs from the training input: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            partial = Path(tmp) / path.name
            try:
                with urlopen(url, timeout=90) as response, partial.open("wb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
                if checksum(partial) != expected:
                    raise OSError(f"SHA-256 mismatch: {path}")
                partial.replace(path)
                return
            except (OSError, IncompleteRead) as exc:
                if attempt == 3:
                    raise RuntimeError(f"Failed to download {path}: {exc}") from exc
                time.sleep(2 ** attempt)


def jobs(scope):
    hashes = {}
    for line in (RESULTS / "public.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        hashes[name] = digest
    if scope in ("model", "all"):
        for name, digest in hashes.items():
            if name.startswith("downloads/siglip2/"):
                yield f"https://huggingface.co/{MODEL}/{Path(name).name}", ROOT / name, digest
    if scope in ("data", "all"):
        for repo, revision, files in DATASETS:
            for split, filename in files.items():
                name = f"ground_data/{split}.parquet"
                url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/data/{filename}"
                yield url, ROOT / name, hashes[name]
        name = "ground_data/coco.zip"
        yield f"{COCO}/annotations/annotations_trainval2017.zip", ROOT / name, hashes[name]
        for image_id in json.loads((RESULTS / "train-image-ids.json").read_text()):
            name = f"data/train2017/{image_id}.jpg"
            padded = ROOT / f"data/train2017/{image_id:012d}.jpg"
            path = padded if padded.is_file() else ROOT / name
            yield f"{COCO}/train2017/{image_id:012d}.jpg", path, hashes[name]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("model", "data", "all"), default="all", nargs="?")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    tasks = list(jobs(args.scope))
    pool = ThreadPoolExecutor(args.workers)
    try:
        for index, _ in enumerate(pool.map(fetch, tasks), 1):
            if index % 100 == 0 or index == len(tasks):
                print(f"Verified {index}/{len(tasks)}", flush=True)
    finally:
        pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
