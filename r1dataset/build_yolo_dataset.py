#!/usr/bin/env python3
"""
Build an Ultralytics YOLO-format dataset from r1dataset raw data.

Classes:
  0: fake
  1: real
  2: r1kfs

Directory layout produced:
  r1dataset/yolo_dataset/
  ├── data.yaml
  ├── train/
  │   ├── images/
  │   └── labels/
  ├── val/
  │   ├── images/
  │   └── labels/
  └── test/
      ├── images/
      └── labels/
"""

import os
import shutil
import zipfile
import random
import glob
import yaml

# ── Configuration ──────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RAW_IMG_DIR = os.path.join(SCRIPT_DIR, "raw_data", "image")
RAW_ZIP_DIR = os.path.join(SCRIPT_DIR, "raw_data", "zip")
OUTPUT_DIR  = os.path.join(SCRIPT_DIR, "yolo_dataset")

# Class mapping (must match what was used during annotation)
CLASS_NAMES = {0: "fake", 1: "real", 2: "r1kfs"}
NUM_CLASSES = len(CLASS_NAMES)

# Train / Val / Test split ratios
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.15
TEST_RATIO  = 0.05

SEED = 42


def extract_all_labels(zip_dir, temp_label_dir):
    """Extract all .txt label files from every zip into a flat temp directory."""
    os.makedirs(temp_label_dir, exist_ok=True)
    zip_files = sorted(glob.glob(os.path.join(zip_dir, "*.zip")))
    print(f"Found {len(zip_files)} annotation zip files")

    for zf_path in zip_files:
        with zipfile.ZipFile(zf_path, 'r') as zf:
            for member in zf.namelist():
                if member.endswith(".txt"):
                    # Extract directly to temp dir, flattening any sub-paths
                    basename = os.path.basename(member)
                    data = zf.read(member)
                    dest = os.path.join(temp_label_dir, basename)
                    with open(dest, 'wb') as f:
                        f.write(data)
    
    label_count = len(glob.glob(os.path.join(temp_label_dir, "*.txt")))
    print(f"Extracted {label_count} label files")
    return label_count


def find_matched_pairs(img_dir, label_dir):
    """Find image-label pairs where both exist."""
    pairs = []
    images = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    
    matched = 0
    unmatched_imgs = []
    
    for img_path in images:
        img_basename = os.path.splitext(os.path.basename(img_path))[0]
        label_path = os.path.join(label_dir, img_basename + ".txt")
        
        if os.path.exists(label_path):
            pairs.append((img_path, label_path))
            matched += 1
        else:
            unmatched_imgs.append(img_basename)
    
    print(f"\nMatched {matched} image-label pairs out of {len(images)} images")
    if unmatched_imgs:
        print(f"  ⚠  {len(unmatched_imgs)} images have no matching label file")
        if len(unmatched_imgs) <= 10:
            for name in unmatched_imgs:
                print(f"     - {name}")
    
    return pairs


def split_dataset(pairs, train_ratio, val_ratio, test_ratio, seed=42):
    """Randomly split pairs into train/val/test."""
    random.seed(seed)
    random.shuffle(pairs)
    
    n = len(pairs)
    n_train = int(n * train_ratio)
    n_val   = int(n * val_ratio)
    # test gets the remainder
    
    train = pairs[:n_train]
    val   = pairs[n_train:n_train + n_val]
    test  = pairs[n_train + n_val:]
    
    print(f"\nSplit: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test


def copy_pairs_to_split(pairs, split_name, output_dir):
    """Copy image-label pairs into the correct YOLO directory structure."""
    img_dir = os.path.join(output_dir, split_name, "images")
    lbl_dir = os.path.join(output_dir, split_name, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    
    for img_path, lbl_path in pairs:
        shutil.copy2(img_path, img_dir)
        shutil.copy2(lbl_path, lbl_dir)
    
    print(f"  {split_name}: {len(pairs)} pairs → {img_dir}")


def write_data_yaml(output_dir, class_names, num_classes):
    """Write the Ultralytics data.yaml config file."""
    data = {
        'path': os.path.abspath(output_dir),
        'train': 'train/images',
        'val': 'val/images',
        'test': 'test/images',
        'nc': num_classes,
        'names': [class_names[i] for i in range(num_classes)],
    }
    
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    print(f"\ndata.yaml written to {yaml_path}")
    print(f"  Classes: {data['names']}")
    return yaml_path


def print_class_distribution(pairs, label="Dataset"):
    """Print how many annotations exist per class across all label files."""
    class_counts = {}
    for _, lbl_path in pairs:
        with open(lbl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
    
    print(f"\n{label} class distribution (annotation counts):")
    for cls_id in sorted(class_counts.keys()):
        name = CLASS_NAMES.get(cls_id, f"unknown_{cls_id}")
        print(f"  Class {cls_id} ({name}): {class_counts[cls_id]} annotations")


def main():
    print("=" * 60)
    print("  Building Ultralytics YOLO Dataset")
    print("=" * 60)
    
    # Clean output dir if it exists
    if os.path.exists(OUTPUT_DIR):
        print(f"\n⚠  Removing existing output: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)
    
    # Step 1: Extract all labels from zips
    print("\n[1/5] Extracting annotation labels from zip files...")
    temp_label_dir = os.path.join(SCRIPT_DIR, "_temp_labels")
    if os.path.exists(temp_label_dir):
        shutil.rmtree(temp_label_dir)
    extract_all_labels(RAW_ZIP_DIR, temp_label_dir)
    
    # Step 2: Match images to labels
    print("\n[2/5] Matching images to labels...")
    pairs = find_matched_pairs(RAW_IMG_DIR, temp_label_dir)
    
    if not pairs:
        print("ERROR: No matched pairs found! Check file naming.")
        return
    
    # Step 3: Print class distribution
    print("\n[3/5] Analyzing class distribution...")
    print_class_distribution(pairs, "Full")
    
    # Step 4: Split and copy
    print("\n[4/5] Splitting and copying dataset...")
    train, val, test = split_dataset(pairs, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    copy_pairs_to_split(train, "train", OUTPUT_DIR)
    copy_pairs_to_split(val, "val", OUTPUT_DIR)
    copy_pairs_to_split(test, "test", OUTPUT_DIR)
    
    # Print per-split class distribution
    print_class_distribution(train, "Train")
    print_class_distribution(val, "Val")
    print_class_distribution(test, "Test")
    
    # Step 5: Write data.yaml
    print("\n[5/5] Writing data.yaml...")
    yaml_path = write_data_yaml(OUTPUT_DIR, CLASS_NAMES, NUM_CLASSES)
    
    # Cleanup temp dir
    shutil.rmtree(temp_label_dir)
    
    print("\n" + "=" * 60)
    print("  ✅ Dataset ready!")
    print(f"  Location: {OUTPUT_DIR}")
    print(f"  Config:   {yaml_path}")
    print("=" * 60)
    print("\n  To train with Ultralytics:")
    print(f'  yolo detect train data="{yaml_path}" model=yolov8n.pt epochs=100 imgsz=640')


if __name__ == "__main__":
    main()
