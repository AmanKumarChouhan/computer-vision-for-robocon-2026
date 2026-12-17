import cv2
import numpy as np
from ultralytics import YOLO
import torch


model_path = '../boxdetection200.pt' 
try:
    model = YOLO(model_path)
    print(f"Loaded model from {model_path}")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Please make sure 'best.pt' is in this folder, or change the model_path above!")
    exit()

# ---------------------------------------------------------
# 1.5 Setup CUDA (GPU)
# ---------------------------------------------------------
if torch.cuda.is_available():
    print(f"\n✅ CUDA is AVAILABLE — GPU: {torch.cuda.get_device_name(0)}")
    model.to('cuda')
else:
    print("\n⚠️  CUDA is NOT available — running on CPU")
print(f"Model device: {next(model.model.parameters()).device}\n")

# ---------------------------------------------------------
# 2. Setup Preprocessing (Grayscale + CLAHE)
# ---------------------------------------------------------
# clipLimit=2.0 and tileGridSize=(8, 8) matches the training pipeline
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Convert to grayscale, apply CLAHE, and convert back to 3-channel."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe_gray = clahe.apply(gray)
    # YOLO requires 3 channels, so we merge the grayscale channel 3 times
    return cv2.merge([clahe_gray, clahe_gray, clahe_gray])

# ---------------------------------------------------------
# 3. Start Video Feed
# ---------------------------------------------------------
# 0 is usually the default laptop webcam, 1 or 2 for external USB cameras
cap = cv2.VideoCapture(1)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Starting video feed. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Apply exactly the same preprocessing used during training
    processed_frame = preprocess_frame(frame)

    # Run YOLO detection on the preprocessed frame
    # conf=0.5 means it will only show boxes it is 50% or more confident about
    results = model(processed_frame, conf=0.5, imgsz=640)

    # The results object contains the image with the bounding boxes drawn on it
    annotated_frame = results[0].plot()

    # Show the final image with detections
    cv2.imshow("YOLO Box Detection (CLAHE Preprocessed)", annotated_frame)

    # Press 'q' to quit the live feed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
