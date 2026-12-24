"""Download a subset of CloudSEN12+ (Sentinel-2 L1C, expert labels) to local
memory-mapped arrays.

    python scripts/prepare_data.py --train 2500 --val 300 --test 500

Only patches with high-quality human labels are used, and only 4 of the 13
bands (B02 blue, B03 green, B04 red, B08 near-infrared). Reads are remote
range requests, so only the needed bytes are fetched. The script can be
stopped and started again: finished tiles are skipped.

Dataset: CloudSEN12+ (Aybar et al., 2024), CC0, via tacoreader's v1 reader.
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio as rio
import tacoreader.v1 as tacoreader
from rasterio.windows import Window
from tqdm import tqdm

BAND_INDEXES = [2, 3, 4, 8]      # 1-based rasterio indexes of B02, B03, B04, B08 in L1C
TILE = 512
NODATA_LABEL = 255               # anything that is not 0-3 becomes "ignore"

SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}


def find_split_column(df):
    for col in ("tortilla:data_split", "data_split", "split"):
        if col in df.columns:
            return col
    raise KeyError(f"no split column found in {list(df.columns)}")


def read_sample(ds, row_idx, retries=4):
    """Read one tile, retrying with a growing pause: the dataset host drops
    or throttles connections when many requests arrive at once."""
    for attempt in range(retries + 1):
        try:
            return _read_sample(ds, row_idx)
        except Exception:
            if attempt == retries:
                raise
            time.sleep(5 * 2 ** attempt)


def _read_sample(ds, row_idx):
    sample = ds.read(row_idx)
    img_path, lbl_path = sample.read(0), sample.read(1)
    win = Window(0, 0, TILE, TILE)
    with rio.open(img_path) as src:
        img = src.read(BAND_INDEXES, window=win, boundless=True, fill_value=0).astype(np.uint16)
    with rio.open(lbl_path) as src:
        lbl = src.read(1, window=win, boundless=True, fill_value=NODATA_LABEL).astype(np.uint8)
    lbl[lbl > 3] = NODATA_LABEL
    return img, lbl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--train", type=int, default=2500)
    p.add_argument("--val", type=int, default=300)
    p.add_argument("--test", type=int, default=500)
    p.add_argument("--max-download", type=int, default=0,
                   help="download only the first N tiles of each split's selection (0 = all); "
                        "the rest stay marked as not done and are skipped by training")
    p.add_argument("--splits", default="val,test,train",
                   help="which splits to download, in this order")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("loading CloudSEN12+ L1C index ...")
    ds = tacoreader.load("tacofoundation:cloudsen12-l1c")
    split_col = find_split_column(ds)
    keep = (ds["label_type"] == "high") & (ds["real_proj_shape"] == 509)
    print(f"{int(keep.sum())} high-quality 509 px patches; splits: {ds.loc[keep, split_col].value_counts().to_dict()}")

    # Choose each split's tiles first, always in the same order, so the
    # selection does not depend on which splits are downloaded in this run.
    rng = np.random.default_rng(args.seed)
    selection, manifest = {}, {}
    for split, n in (("train", args.train), ("val", args.val), ("test", args.test)):
        rows = np.flatnonzero(keep.to_numpy() & (ds[split_col] == SPLIT_NAMES[split]).to_numpy())
        selection[split] = np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
        manifest[split] = ds.iloc[selection[split]]["tortilla:id"].tolist()

    for split in args.splits.split(","):
        rows = selection[split]
        img_file, lbl_file, done_file = out / f"{split}_images.npy", out / f"{split}_labels.npy", out / f"{split}_done.npy"
        if img_file.exists() and done_file.exists():
            imgs = np.load(img_file, mmap_mode="r+")
            lbls = np.load(lbl_file, mmap_mode="r+")
            done = np.load(done_file)
        else:
            imgs = np.lib.format.open_memmap(img_file, mode="w+", dtype=np.uint16, shape=(len(rows), 4, TILE, TILE))
            lbls = np.lib.format.open_memmap(lbl_file, mode="w+", dtype=np.uint8, shape=(len(rows), TILE, TILE))
            done = np.zeros(len(rows), dtype=bool)

        limit = len(rows) if args.max_download <= 0 else min(args.max_download, len(rows))
        todo = [i for i in range(limit) if not done[i]]
        print(f"{split}: {len(rows)} tiles, {len(todo)} to download")
        failed = []
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(read_sample, ds, int(rows[i])): i for i in todo}
            for k, fut in enumerate(tqdm(as_completed(futures), total=len(futures), desc=split)):
                i = futures[fut]
                try:
                    imgs[i], lbls[i] = fut.result()
                    done[i] = True
                except Exception as e:                      # network hiccup: retry on next run
                    failed.append((i, repr(e)[:200]))
                if k % 100 == 0:
                    np.save(done_file, done)
        imgs.flush(); lbls.flush()
        np.save(done_file, done)
        if failed:
            print(f"{split}: {len(failed)} tiles failed, run the script again to retry. First error: {failed[0][1]}")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("done")


if __name__ == "__main__":
    main()
