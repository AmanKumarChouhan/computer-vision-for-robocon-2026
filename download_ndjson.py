import sys
import argparse
import asyncio

try:
    from ultralytics.data.converter import convert_ndjson_to_yolo
except ImportError:
    print("Error: The 'ultralytics' library is required to parse NDJSON files natively.")
    print("Please install or update it using: pip install -U ultralytics")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Download and convert an Ultralytics NDJSON dataset to YOLO format.")
    parser.add_argument("ndjson_file", type=str, help="Path to the .ndjson file downloaded from Ultralytics.")
    parser.add_argument("--output", "-o", type=str, default="yolo_dataset", help="Output directory name. Defaults to 'yolo_dataset'.")
    args = parser.parse_args()

    print(f"Starting download and conversion of: {args.ndjson_file}")
    print(f"Output will be saved to: {args.output}")
    print("This may take some time depending on your internet connection and dataset size...\n")
    
    try:
        # The built-in converter downloads images and creates YOLO label files.
        asyncio.run(convert_ndjson_to_yolo(args.ndjson_file, output_path=args.output))
        print(f"\nSuccess! Dataset has been downloaded and formatted in the '{args.output}' directory.")
    except Exception as e:
        print(f"\nAn error occurred during conversion: {e}")
        print("Make sure you are using a recent version of the ultralytics package (v8.3.183+ recommended).")
        sys.exit(1)

if __name__ == "__main__":
    main()
