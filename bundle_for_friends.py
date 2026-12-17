import os
import shutil
import math

def main():
    dataset_dir = "yolo_dataset"
    if not os.path.exists(dataset_dir):
        print(f"Error: Directory '{dataset_dir}' not found!")
        return
        
    output_dir = "friends_annotation_parts"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Collect all images across train and val splits
    images = []
    for split in ["train", "val"]:
        img_dir = os.path.join(dataset_dir, "images", split)
        if os.path.exists(img_dir):
            for file in os.listdir(img_dir):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    images.append((split, file))
                    
    print(f"Found a total of {len(images)} images to divide.")
    
    chunk_size = 200
    total_parts = math.ceil(len(images) / chunk_size)
    
    # Classes file is highly recommended for annotation tools like LabelImg or CVAT
    # Currently set to a single placeholder class. You can change this if needed!
    classes_content = "my_new_class\n"
    
    for i in range(total_parts):
        part_name = f"part_{i+1}"
        part_dir = os.path.join(output_dir, part_name)
        os.makedirs(part_dir, exist_ok=True)
        
        # Write classes.txt for annotation tools
        with open(os.path.join(part_dir, "classes.txt"), "w") as f:
            f.write(classes_content)
            
        # Get the chunk of 200 images
        chunk = images[i*chunk_size : (i+1)*chunk_size]
        
        for split, file_name in chunk:
            base_name = os.path.splitext(file_name)[0]
            
            src_img = os.path.join(dataset_dir, "images", split, file_name)
            src_lbl = os.path.join(dataset_dir, "labels", split, base_name + ".txt")
            
            dst_img = os.path.join(part_dir, file_name)
            dst_lbl = os.path.join(part_dir, base_name + ".txt")
            
            # Copy Image
            shutil.copy(src_img, dst_img)
            
            # (Labels are not copied because we are starting fresh with a new class)
                
        print(f"Organized {part_name} with {len(chunk)} images.")
        
        # Create a ZIP file for easy sharing
        zip_path = os.path.join(output_dir, part_name)
        shutil.make_archive(zip_path, 'zip', part_dir)
        print(f"--> Created {part_name}.zip")

    print(f"\nAll done! You can find the {total_parts} zip files inside the '{output_dir}' folder on your Desktop.")

if __name__ == "__main__":
    main()
