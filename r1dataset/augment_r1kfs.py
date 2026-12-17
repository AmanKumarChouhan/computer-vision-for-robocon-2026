#!/usr/bin/env python3
"""
Augment r1kfs (class 2) images in the YOLO dataset to fix class imbalance.

For each training image that contains a class-2 annotation, this script
generates augmented copies with:
  1. Horizontal flip
  2. Brightness + contrast jitter
  3. Horizontal flip + brightness jitter (combo)

Labels are adjusted accordingly (horizontal flip mirrors the x-coordinates).
"""

import os
import cv2
import numpy as np
import glob
import random
import shutil

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo_dataset")
TRAIN_IMG   = os.path.join(DATASET_DIR, "train", "images")
TRAIN_LBL   = os.path.join(DATASET_DIR, "train", "labels")

TARGET_CLASS = 2  # r1kfs
SEED = 42


def flip_label_horizontal(label_path):
    """Flip YOLO bounding box labels horizontally (mirror x-center)."""
    new_lines = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = parts[0]
                x_center = float(parts[1])
                y_center = parts[2]
                width = parts[3]
                height = parts[4]
                # Mirror x_center: new_x = 1.0 - x_center
                new_x = 1.0 - x_center
                new_lines.append(f"{cls_id} {new_x:.6f} {y_center} {width} {height}")
    return "\n".join(new_lines) + "\n" if new_lines else ""


def adjust_brightness_contrast(img, alpha_range=(0.7, 1.3), beta_range=(-30, 30)):
    """Randomly adjust brightness and contrast."""
    random.seed(None)  # truly random each call
    alpha = random.uniform(*alpha_range)  # contrast
    beta  = random.uniform(*beta_range)   # brightness
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def add_gaussian_noise(img, mean=0, sigma=15):
    """Add slight Gaussian noise."""
    noise = np.random.normal(mean, sigma, img.shape).astype(np.int16)
    noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return noisy


def find_r1kfs_images(label_dir, target_class=2):
    """Find all label files that contain the target class."""
    matches = []
    for lbl_path in sorted(glob.glob(os.path.join(label_dir, "*.txt"))):
        with open(lbl_path, 'r') as f:
            for line in f:
                if line.strip().startswith(f"{target_class} "):
                    matches.append(lbl_path)
                    break
    return matches


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    
    print("=" * 60)
    print("  Augmenting r1kfs (class 2) images")
    print("=" * 60)
    
    # Find images with r1kfs
    r1kfs_labels = find_r1kfs_images(TRAIN_LBL, TARGET_CLASS)
    print(f"\nFound {len(r1kfs_labels)} training images with r1kfs annotations")
    
    created = 0
    
    for lbl_path in r1kfs_labels:
        basename = os.path.splitext(os.path.basename(lbl_path))[0]
        img_path = os.path.join(TRAIN_IMG, basename + ".jpg")
        
        if not os.path.exists(img_path):
            print(f"  ⚠ Image not found for {basename}, skipping")
            continue
        
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        original_label = open(lbl_path, 'r').read()
        flipped_label  = flip_label_horizontal(lbl_path)
        
        # ── Augmentation 1: Horizontal flip ──
        aug1_name = f"{basename}_hflip"
        aug1_img  = cv2.flip(img, 1)
        cv2.imwrite(os.path.join(TRAIN_IMG, aug1_name + ".jpg"), aug1_img)
        with open(os.path.join(TRAIN_LBL, aug1_name + ".txt"), 'w') as f:
            f.write(flipped_label)
        created += 1
        
        # ── Augmentation 2: Brightness/contrast jitter ──
        aug2_name = f"{basename}_bright"
        aug2_img  = adjust_brightness_contrast(img)
        cv2.imwrite(os.path.join(TRAIN_IMG, aug2_name + ".jpg"), aug2_img)
        with open(os.path.join(TRAIN_LBL, aug2_name + ".txt"), 'w') as f:
            f.write(original_label)  # same bboxes
        created += 1
        
        # ── Augmentation 3: Flip + brightness + noise ──
        aug3_name = f"{basename}_combo"
        aug3_img  = cv2.flip(img, 1)
        aug3_img  = adjust_brightness_contrast(aug3_img, (0.8, 1.2), (-20, 20))
        aug3_img  = add_gaussian_noise(aug3_img, sigma=10)
        cv2.imwrite(os.path.join(TRAIN_IMG, aug3_name + ".jpg"), aug3_img)
        with open(os.path.join(TRAIN_LBL, aug3_name + ".txt"), 'w') as f:
            f.write(flipped_label)
        created += 1
    
    print(f"\n✅ Created {created} augmented images ({created // 3} originals × 3 augmentations)")
    
    # Recount class distribution
    print("\n── Updated class distribution (train) ──")
    class_counts = {}
    img_per_class = {}
    for lbl_path in glob.glob(os.path.join(TRAIN_LBL, "*.txt")):
        classes_in_file = set()
        with open(lbl_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls_id = int(parts[0])
                    class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
                    classes_in_file.add(cls_id)
        for c in classes_in_file:
            img_per_class[c] = img_per_class.get(c, 0) + 1
    
    names = {0: "fake", 1: "real", 2: "r1kfs"}
    total_imgs = len(glob.glob(os.path.join(TRAIN_IMG, "*.jpg")))
    total_lbls = len(glob.glob(os.path.join(TRAIN_LBL, "*.txt")))
    print(f"  Total train images: {total_imgs}")
    print(f"  Total train labels: {total_lbls}")
    print()
    for cls_id in sorted(class_counts.keys()):
        print(f"  Class {cls_id} ({names.get(cls_id, '?'):>5s}): "
              f"{class_counts[cls_id]:>4d} annotations in {img_per_class[cls_id]:>4d} images")
    
    print("\n" + "=" * 60)
    print("  Done! Dataset is now more balanced for r1kfs.")
    print("=" * 60)


if __name__ == "__main__":
    main()
