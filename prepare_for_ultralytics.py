import os
import shutil

def main():
    img_root = "incoming_annotations/images"
    lbl_root = "incoming_annotations/label"
    out_dir = "ultralytics_upload"
    
    if not os.path.exists(img_root) or not os.path.exists(lbl_root):
        print(f"Error: Could not find {img_root} or {lbl_root}")
        return
        
    print("Finding all images...")
    img_map = {}
    for root, dirs, files in os.walk(img_root):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                base_name = os.path.splitext(f)[0]
                img_map[base_name] = os.path.join(root, f)
                
    print(f"Found {len(img_map)} total images.")
    
    print("Finding all labels...")
    lbl_map = {}
    for root, dirs, files in os.walk(lbl_root):
        for f in files:
            if f.lower().endswith('.txt') and f.lower() != 'classes.txt':
                base_name = os.path.splitext(f)[0]
                lbl_map[base_name] = os.path.join(root, f)
                
    print(f"Found {len(lbl_map)} total label files.")
    
    # Create Ultralytics Structure
    # Placing everything in a 'train' folder is the safest way to ensure 
    # the Ultralytics platform accepts the ZIP file without structural errors.
    # You can easily adjust the split once it is uploaded to their platform.
    os.makedirs(os.path.join(out_dir, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "labels", "train"), exist_ok=True)
    
    matched_count = 0
    missing_img_count = 0
    
    print("\nMatching labels to images and copying...")
    for base_name, lbl_path in lbl_map.items():
        if base_name in img_map:
            img_path = img_map[base_name]
            
            # Copy to Ultralytics structure
            shutil.copy(img_path, os.path.join(out_dir, "images", "train", os.path.basename(img_path)))
            shutil.copy(lbl_path, os.path.join(out_dir, "labels", "train", os.path.basename(lbl_path)))
            
            matched_count += 1
        else:
            missing_img_count += 1
            
    print(f"Successfully matched and copied {matched_count} annotated images!")
    if missing_img_count > 0:
        print(f"Warning: Found {missing_img_count} label files that didn't have a matching image.")
        
    # Write data.yaml
    yaml_path = os.path.join(out_dir, "data.yaml")
    yaml_content = f"""train: images/train
val: images/train

nc: 1
names: ['box']
"""
    with open(yaml_path, "w") as f:
        f.write(yaml_content)
        
    print("Creating ZIP file for Ultralytics Platform...")
    shutil.make_archive("ultralytics_upload", 'zip', out_dir)
    print("Done! You can now upload 'ultralytics_upload.zip' directly to the Ultralytics Platform.")

if __name__ == "__main__":
    main()
