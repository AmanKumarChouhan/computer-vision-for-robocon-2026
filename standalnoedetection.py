import cv2
import torch
import time
from ultralytics import YOLO

# Enable CUDA auto optimization
torch.backends.cudnn.benchmark = True

# ── EDIT THIS ──────────────────────────────────────
MODEL_PATH = r"twothousahndimges.pt"
CONFIDENCE = 0.70
CAMERA_ID  = 1
# ───────────────────────────────────────────────────

# Check GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Running on: {device}")

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# Load model
model = YOLO(MODEL_PATH)
model.to(device)

# Initialize camera
cap = cv2.VideoCapture(CAMERA_ID)

# Force stable resolution (important for CUDA optimization)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("❌ Could not open camera.")
    exit()

# CLAHE (same preprocessing used during training)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

print("✅ Camera started! Press Q to quit.")

prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    # ── SAME PREPROCESSING AS TRAINING ──
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    processed = clahe.apply(gray)
    model_input = cv2.merge([processed, processed, processed])
    # ────────────────────────────────────

    # Run inference
    results = model(model_input, conf=CONFIDENCE, device=device, verbose=False)

    annotated = results[0].plot()

    # Calculate real FPS
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # GPU memory usage
    if device == "cuda":
        mem = torch.cuda.memory_allocated(0) / 1024**2
        mem_text = f"GPU Mem: {mem:.0f} MB"
    else:
        mem_text = "CPU mode"

    # Overlay stats
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(annotated, mem_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

    cv2.imshow("YOLO Detection", annotated)

    # Print detections to terminal
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf   = float(box.conf[0])
        label  = model.names[cls_id]
        print(f"Detected: {label} ({conf:.0%})")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()