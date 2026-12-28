"""Extract Somya's uploaded ZIPs into a clean 4-class dataset.

Usage:
  python ml/prepare_dataset.py --source ~/workspace/user/files --output data/dataset

Spider-mite images are excluded because V2 is a 4-class model.
Exact duplicate contents are removed with priority: test > validation > training,
so evaluation splits stay as untouched as possible.
"""

import argparse
import csv
import hashlib
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

SPLIT_ZIPS = {
    "validation": [
        "Pepper__bell___healthy.zip",
        "Tomato_healthy_2_umi6.zip",
        "Tomato_Septoria_leaf_spot_3_t2y7.zip",
        "Potato___healthy.zip",
    ],
    "test": [
        "Tomato_Septoria_leaf_spot_7_wfcv.zip",
        "Potato___healthy-96e721de.zip",
        "Pepper__bell___healthy-4f159240.zip",
        "Tomato_healthy.zip",
        "Tomato__Tomato_YellowLeaf__Curl_Virus_9_0u64.zip",
    ],
    "train": [
        "Tomato__Tomato_mosaic_virus.zip",
        "Tomato__Target_Spot_21_lvw3.zip",
        "Tomato_Spider_mites_Two_spotted_spider_mite_22_4ckw.zip",
        "Tomato_Septoria_leaf_spot_23_fbsk.zip",
        "Tomato_Leaf_Mold_24_0key.zip",
        "Tomato_Late_blight_25_368z.zip",
        "Tomato_Early_blight_26_gklx.zip",
        "Tomato_Bacterial_spot_27_4z1x.zip",
        "Potato___healthy-755830a0.zip",
        "Potato___Late_blight_28_133x.zip",
        "Potato___Early_blight_29_6l0m.zip",
        "Pepper__bell___healthy_30_2hih.zip",
        "Pepper__bell___Bacterial_spot_31_ccel.zip",
        "Tomato_healthy_0_w43z.zip",
        "Tomato_YellowLead_Curl_virus_part_2_1_vsfw.zip",
        "Tomato__Tomato_YellowLeaf__Curl_Virus_2_b8lh.zip",
    ],
}

FOLDER_TO_LABEL = {
    "Tomato__Target_Spot": "leaf_spot",
    "Tomato_Septoria_leaf_spot": "leaf_spot",
    "Tomato_Leaf_Mold": "leaf_spot",
    "Tomato_Bacterial_spot": "leaf_spot",
    "Pepper__bell___Bacterial_spot": "leaf_spot",
    "Tomato_Early_blight": "blight",
    "Tomato_Late_blight": "blight",
    "Potato___Early_blight": "blight",
    "Potato___Late_blight": "blight",
    "Tomato_healthy": "healthy",
    "Potato___healthy": "healthy",
    "Pepper__bell___healthy": "healthy",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "virus",
    "Tomato_YellowLead_Curl_virus part 2": "virus",
    "Tomato__Tomato_mosaic_virus": "virus",
    "Tomato_Spider_mites_Two_spotted_spider_mite": None,
}

PRIORITY = {"test": 0, "validation": 1, "train": 2}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/dataset"))
    args = parser.parse_args()

    records = []
    for split, zip_names in SPLIT_ZIPS.items():
        for zip_name in zip_names:
            zip_path = args.source / zip_name
            if not zip_path.exists():
                raise FileNotFoundError(zip_path)
            with zipfile.ZipFile(zip_path) as archive:
                for info in archive.infolist():
                    if info.is_dir():
                        continue
                    folder = info.filename.split("/")[0]
                    label = FOLDER_TO_LABEL.get(folder)
                    if label is None:
                        continue
                    data = archive.read(info.filename)
                    digest = hashlib.sha256(data).hexdigest()
                    records.append(
                        {
                            "split": split,
                            "label": label,
                            "source_folder": folder,
                            "source_zip": zip_name,
                            "source_path": info.filename,
                            "sha256": digest,
                            "data": data,
                        }
                    )

    by_hash = defaultdict(list)
    for record in records:
        by_hash[record["sha256"]].append(record)

    kept = []
    removed = []
    for group in by_hash.values():
        group_sorted = sorted(group, key=lambda r: (PRIORITY[r["split"]], r["source_path"]))
        kept.append(group_sorted[0])
        removed.extend(group_sorted[1:])

    manifest_rows = []
    for record in sorted(kept, key=lambda r: (r["split"], r["label"], r["source_path"])):
        filename = f"{record['sha256'][:16]}_{Path(record['source_path']).name}"
        relative = Path(record["split"]) / record["label"] / filename
        destination = args.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(record["data"])
        manifest_rows.append(
            {
                "split": record["split"],
                "label": record["label"],
                "source_folder": record["source_folder"],
                "source_zip": record["source_zip"],
                "source_path": record["source_path"],
                "output_path": str(relative),
                "sha256": record["sha256"],
            }
        )

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("Kept", len(kept), "images; removed", len(removed), "exact duplicate copies")
    for split in ("train", "validation", "test"):
        counts = Counter(r["label"] for r in kept if r["split"] == split)
        print(split, dict(sorted(counts.items())), "total", sum(counts.values()))


if __name__ == "__main__":
    main()
