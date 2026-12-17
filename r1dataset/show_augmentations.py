#!/usr/bin/env python3
"""Show original vs augmented images side-by-side for visual verification."""

import cv2
import numpy as np
import os
import glob

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo_dataset")
TRAIN_IMG   = os.path.join(DATASET_DIR, "train", "images")
TRAIN_LBL   = os.path.join(DATASET_DIR, "train", "labels")
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "augmentation_preview.jpg")

NAMES = {0: "fake", 1: "real", 2: "r1kfs"}
COLORS = {0: (0, 0, 255), 1: (0, 255, 0), 2: (255, 165, 0)}  # BGR


def draw_bboxes(img, label_path):
    """Draw YOLO bounding boxes on image."""
    h, w = img.shape[:2]
    out = img.copy()
    if not os.path.exists(label_path):
        return out
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls_id = int(parts[0])
            xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            color = COLORS.get(cls_id, (255, 255, 255))
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = NAMES.get(cls_id, str(cls_id))
            cv2.putText(out, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return out


def find_r1kfs_originals(label_dir, count=2):
    """Find original (non-augmented) images containing class 2."""
    results = []
    for lbl_path in sorted(glob.glob(os.path.join(label_dir, "*.txt"))):
        base = os.path.splitext(os.path.basename(lbl_path))[0]
        if any(base.endswith(s) for s in ("_hflip", "_bright", "_combo")):
            continue
        with open(lbl_path, 'r') as f:
            if any(line.strip().startswith("2 ") for line in f):
                results.append(base)
                if len(results) >= count:
                    break
    return results


def main():
    examples = find_r1kfs_originals(TRAIN_LBL, count=2)
    print(f"Showing augmentations for: {examples}")

    rows = []
    for basename in examples:
        variants = [basename, f"{basename}_hflip", f"{basename}_bright", f"{basename}_combo"]
        titles   = ["Original", "H-Flip", "Brightness", "Flip+Bright+Noise"]

        panels = []
        for var, title in zip(variants, titles):
            img_path = os.path.join(TRAIN_IMG, var + ".jpg")
            lbl_path = os.path.join(TRAIN_LBL, var + ".txt")
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, (320, 320))
            img = draw_bboxes(img, lbl_path)
            # Add title bar
            bar = np.zeros((30, 320, 3), dtype=np.uint8)
            cv2.putText(bar, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            panel = np.vstack([bar, img])
            panels.append(panel)

        if panels:
            row = np.hstack(panels)
            rows.append(row)

    if rows:
        canvas = np.vstack(rows)
        cv2.imwrite(OUTPUT_PATH, canvas)
        print(f"\n✅ Preview saved to: {OUTPUT_PATH}")
    else:
        print("No images found!")


if __name__ == "__main__":
    main()
