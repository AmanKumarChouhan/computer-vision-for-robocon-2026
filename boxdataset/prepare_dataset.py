import os
import zipfile
import shutil
import tempfile

def prepare_dataset():
    base_dir = '/home/aman/Desktop/amanvideoround/boxdataset'
    image_dir = os.path.join(base_dir, 'image')
    zip_dir = os.path.join(base_dir, 'zip')
    output_dir = os.path.join(base_dir, 'ultralytics_dataset')
    
    images_train = os.path.join(output_dir, 'images', 'train')
    labels_train = os.path.join(output_dir, 'labels', 'train')
    
    # Create output directories
    os.makedirs(images_train, exist_ok=True)
    os.makedirs(labels_train, exist_ok=True)
    
    zip_files = ['part6test.zip', 'part8test.zip']
    
    with tempfile.TemporaryDirectory() as temp_dir:
        # Extract zips
        for zf_name in zip_files:
            zf_path = os.path.join(zip_dir, zf_name)
            if os.path.exists(zf_path):
                print(f"Extracting {zf_name}...")
                with zipfile.ZipFile(zf_path, 'r') as zip_ref:
                    zip_ref.extractall(temp_dir)
            else:
                print(f"Warning: {zf_name} not found.")

        # Process labels and images
        txt_files = [f for f in os.listdir(temp_dir) if f.endswith('.txt') and f != 'classes.txt']
        
        count = 0
        for txt_name in txt_files:
            txt_path = os.path.join(temp_dir, txt_name)
            base_name = os.path.splitext(txt_name)[0]
            
            # Look for the matching image
            img_name = f"{base_name}.jpg"
            img_path = os.path.join(image_dir, img_name)
            
            if not os.path.exists(img_path):
                img_name = f"{base_name}.png"
                img_path = os.path.join(image_dir, img_name)
                
            if os.path.exists(img_path):
                # Process label: force class index to 0
                with open(txt_path, 'r') as f:
                    lines = f.readlines()
                
                new_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        # force class to 0
                        parts[0] = '0'
                        new_lines.append(' '.join(parts) + '\n')
                
                # Write updated label
                with open(os.path.join(labels_train, txt_name), 'w') as f:
                    f.writelines(new_lines)
                
                # Copy image
                shutil.copy2(img_path, os.path.join(images_train, img_name))
                count += 1
            else:
                print(f"Warning: Image for {txt_name} not found.")
                
        print(f"Successfully processed {count} image-label pairs.")

    # Create data.yaml
    yaml_content = f"""path: {output_dir}
train: images/train
val: images/train

nc: 1
names:
  0: box
"""
    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
        
    print("Created data.yaml")
    
    # Zip the dataset
    print("Zipping the dataset...")
    shutil.make_archive(output_dir, 'zip', output_dir)
    print(f"Done! Dataset is ready at: {output_dir}.zip")

if __name__ == '__main__':
    prepare_dataset()
