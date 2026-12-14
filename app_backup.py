
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
from ultralytics import YOLOWorld
from collections import Counter
from threading import Lock

import cv2
import numpy as np
import base64


BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="AI Object Detection")

MODEL_PATH = BASE_DIR / "models" / "yolov8s-worldv2.pt"


# Detection settings
CONFIDENCE_THRESHOLD = 0.40
IMAGE_SIZE = 416
MAX_FILE_SIZE = 10 * 1024 * 1024


# Load AI model
print("Loading YOLO-World-S...")

model = YOLOWorld(str(MODEL_PATH))
model_lock = Lock()


# Custom detection classes
classes = [

    # People
    "person",

    # Vehicles
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "scooter",
    "auto rickshaw",
    "tractor",
    "train",
    "airplane",
    "boat",
    "ambulance",
    "police car",

    # Animals
    "dog",
    "cat",
    "horse",
    "cow",
    "sheep",
    "goat",
    "elephant",
    "giraffe",
    "zebra",
    "bear",
    "deer",
    "rabbit",
    "monkey",
    "squirrel",
    "fox",
    "lion",
    "tiger",

    # Birds
    "bird",
    "pigeon",
    "crow",
    "parrot",
    "eagle",

    # Security-related objects
    "gun",
    "rifle",
    "knife",
    "scissors",
    "baseball bat",
    "backpack",
    "suitcase",
    "helmet",
    "fire extinguisher",

    # Aerial objects
    "drone",
    "quadcopter",
    "helicopter",

    # Fire and environmental hazards
    "fire",
    "smoke",
    "flame",
    "wildfire"
]


# Remove duplicate classes
classes = list(dict.fromkeys(classes))


# Configure zero-shot classes
model.set_classes(classes)

print("Custom classes loaded successfully")
print("Total configured classes:", len(classes))
print("Confidence threshold:", CONFIDENCE_THRESHOLD)
print("Image size:", IMAGE_SIZE)
print("Model loaded successfully")


# Static files
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static"
)


# Homepage
@app.get("/")
def home():

    return FileResponse(
        BASE_DIR / "templates" / "index.html"
    )


# Server health endpoint
@app.get("/health")
def health():

    return {
        "status": "running",
        "model": "YOLO-World-S V2",
        "model_loaded": True,
        "device": "CPU",
        "total_classes": len(classes),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "image_size": IMAGE_SIZE
    }


# Object detection endpoint
@app.post("/detect")
def detect(file: UploadFile = File(...)):

    # Read uploaded image
    data = file.file.read(MAX_FILE_SIZE + 1)

    # Validate file size
    if len(data) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB"
        )

    # Validate empty file
    if not data:

        raise HTTPException(
            status_code=400,
            detail="The uploaded image is empty"
        )

    # Decode image
    image = cv2.imdecode(
        np.frombuffer(data, np.uint8),
        cv2.IMREAD_COLOR
    )

    # Validate image
    if image is None:

        raise HTTPException(
            status_code=400,
            detail="Invalid image"
        )

    # Run object detection
    with model_lock:

        result = model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE_THRESHOLD,
            device="cpu",
            verbose=False
        )[0]

        # Draw bounding boxes
        annotated = result.plot()

        counts = Counter()
        detections = []

        # Process detected objects
        for box in result.boxes:

            class_id = int(box.cls.item())

            name = result.names[class_id]

            confidence = float(box.conf.item())

            counts[name] += 1

            detections.append({
                "name": name,
                "confidence": round(
                    confidence * 100, 2
                )
            })

        # Model inference time
        inference_time = round(
            result.speed["inference"], 2
        )

    # Sort detections by confidence
    detections.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    # Encode annotated image
    success, buffer = cv2.imencode(
        ".jpg",
        annotated
    )

    if not success:

        raise HTTPException(
            status_code=500,
            detail="Image encoding failed"
        )

    # Convert image to Base64
    encoded_image = base64.b64encode(
        buffer.tobytes()
    ).decode("utf-8")

    # Return detection results
    return {
        "total_objects": len(detections),
        "counts": dict(counts),
        "detections": detections,
        "inference_time": inference_time,
        "image": "data:image/jpeg;base64," + encoded_image
    }
