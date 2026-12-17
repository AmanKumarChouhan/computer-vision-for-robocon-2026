import json
import urllib.request
import os
import concurrent.futures

def download_image(url, save_path):
    try:
        urllib.request.urlretrieve(url, save_path)
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False

def main(ndjson_path, output_dir="yolo_dataset"):
    # Create directories
    images_train = os.path.join(output_dir, "images", "train")
    images_val = os.path.join(output_dir, "images", "val")
    labels_train = os.path.join(output_dir, "labels", "train")
    labels_val = os.path.join(output_dir, "labels", "val")
    
    os.makedirs(images_train, exist_ok=True)
    os.makedirs(images_val, exist_ok=True)
    os.makedirs(labels_train, exist_ok=True)
    os.makedirs(labels_val, exist_ok=True)

    with open(ndjson_path, 'r') as f:
        lines = f.readlines()

    download_tasks = []
    
    for line in lines:
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
            
        if data.get("type") == "image":
            file_name = data.get("file")
            url = data.get("url")
            split = data.get("split", "train") # Default to train
            annotations = data.get("annotations", {}).get("boxes", [])
            
            if split == "val":
                img_dir = images_val
                lbl_dir = labels_val
            else:
                img_dir = images_train
                lbl_dir = labels_train
                
            # 1. Prepare to download image
            img_path = os.path.join(img_dir, file_name)
            download_tasks.append((url, img_path))
            
            # 2. Write label file
            base_name = os.path.splitext(file_name)[0]
            label_path = os.path.join(lbl_dir, base_name + ".txt")
            
            with open(label_path, 'w') as lf:
                for box in annotations:
                    # box is usually [class_id, x_center, y_center, width, height]
                    class_id = box[0]
                    coords = " ".join(map(str, box[1:]))
                    lf.write(f"{class_id} {coords}\n")
    
    print(f"Found {len(download_tasks)} images to download...")
    
    # Download concurrently for speed
    success_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        future_to_url = {executor.submit(download_image, url, path): path for url, path in download_tasks}
        for future in concurrent.futures.as_completed(future_to_url):
            if future.result():
                success_count += 1
                if success_count % 50 == 0:
                    print(f"Downloaded {success_count}/{len(download_tasks)} images...")

    print(f"\nDone! Successfully downloaded {success_count} images to {output_dir}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 custom_downloader.py <ndjson_file>")
        sys.exit(1)
    main(sys.argv[1])
