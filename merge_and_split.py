import os
import shutil
import random

def main():
    incoming_dir = "incoming_annotations"
    final_dir = "final_yolo_dataset"
    
    if not os.path.exists(incoming_dir):
        print(f"Error: Please create a folder named '{incoming_dir}'")
        print(f"and put all your friends' unzipped folders inside it before running this script.")
        return
        
    print(f"Scanning '{incoming_dir}' for images and labels...")
    
    # We will gather all pairs of (image_path, label_path)
    # A valid pair must have both the image and the .txt file.
    valid_pairs = []
    missing_labels = []
    
    # Walk through all subfolders in the incoming directory
    for root, dirs, files in os.walk(incoming_dir):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                base_name = os.path.splitext(file)[0]
                label_file = base_name + ".txt"
                label_path = os.path.join(root, label_file)
                
                # Check if the friend actually created a label file for this image
                if os.path.exists(label_path):
                    valid_pairs.append((img_path, label_path))
                else:
                    missing_labels.append(img_path)
                    
    print(f"Found {len(valid_pairs)} fully annotated images.")
    if missing_labels:
        print(f"Warning: Found {len(missing_labels)} images that are missing their .txt label files! (These will be skipped).")
        
    if not valid_pairs:
        print("No valid annotations found. Make sure your friends' folders contain both images and .txt files.")
        return
        
    # Shuffle the pairs to randomize train/val split
    random.seed(42) # Seeded for reproducibility 
    random.shuffle(valid_pairs)
    
    # 80% train, 20% val
    split_idx = int(len(valid_pairs) * 0.8)
    train_pairs = valid_pairs[:split_idx]
    val_pairs = valid_pairs[split_idx:]
    
    # Create the clean YOLO directory structure
    for split in ["train", "val"]:
        os.makedirs(os.path.join(final_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(final_dir, "labels", split), exist_ok=True)
        
    def copy_pairs(pairs, split_name):
        print(f"Copying {len(pairs)} images to the {split_name} set...")
        for img_src, lbl_src in pairs:
            file_name = os.path.basename(img_src)
            lbl_name = os.path.basename(lbl_src)
            
            img_dst = os.path.join(final_dir, "images", split_name, file_name)
            lbl_dst = os.path.join(final_dir, "labels", split_name, lbl_name)
            
            shutil.copy(img_src, img_dst)
            shutil.copy(lbl_src, lbl_dst)
            
    copy_pairs(train_pairs, "train")
    copy_pairs(val_pairs, "val")
    
    # Write the data.yaml file needed for training
    yaml_path = os.path.join(final_dir, "data.yaml")
    yaml_content = f"""path: {os.path.abspath(final_dir)}
train: images/train
val: images/val

names:
  0: target_object
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
        
    print(f"\nSuccess! Your dataset is merged, split, and ready for training!")
    print(f"Final location: {os.path.abspath(final_dir)}")
    print(f"Train size: {len(train_pairs)} images | Val size: {len(val_pairs)} images")
    print(f"Configuration file created at: {yaml_path}")
    print("\nTo train your model, you can run a command like:")
    print(f"yolo detect train data={yaml_path} model=yolov8n.pt epochs=100")

if __name__ == "__main__":
    main()
