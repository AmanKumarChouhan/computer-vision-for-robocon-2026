import os
import shutil

src_dir = "r1dataset/r1clean_images"
dst_dir = "r1dataset/split_images"

# Make sure source exists
if not os.path.exists(src_dir):
    print(f"Source directory {src_dir} not found.")
    exit(1)

# Create destination root
os.makedirs(dst_dir, exist_ok=True)

# Get all JPGs and sort them to maintain order
files = [f for f in os.listdir(src_dir) if f.endswith('.jpg')]
files.sort()

print(f"Found {len(files)} images to process.")

counter = 1
part_num = 1
images_in_current_part = 0

for file in files:
    # Determine label from original filename
    if "real" in file.lower():
        label = "real"
    elif "fake" in file.lower():
        label = "fake"
    else:
        label = "unknown"
    
    # New name format: 1_real.jpg
    new_name = f"{counter}_{label}.jpg"
    
    # Create part folder (e.g., part1, part2)
    part_dir = os.path.join(dst_dir, f"part{part_num}")
    os.makedirs(part_dir, exist_ok=True)
    
    src_path = os.path.join(src_dir, file)
    dst_path = os.path.join(part_dir, new_name)
    
    # COPY instead of MOVE to be safe (keeps your original dataset intact)
    shutil.copy(src_path, dst_path)
    
    counter += 1
    images_in_current_part += 1
    
    # After 100 images, move to the next part folder
    if images_in_current_part == 100:
        part_num += 1
        images_in_current_part = 0

print(f"Done! Successfully copied and renamed {counter - 1} images into {part_num if images_in_current_part > 0 else part_num - 1} folders inside {dst_dir}/")
