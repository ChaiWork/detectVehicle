import numpy as np
from ultralytics import YOLO
import cv2

from sort.sort.sort   import Sort   # ✅ FIXED IMPORT (most common setup)

import util
from util import get_car, read_license_plate, write_csv

# -------------------------
# Storage
# -------------------------
results = {}

# Tracker
mot_tracker = Sort()

# -------------------------
# Load Models
# -------------------------
coco_model = YOLO('yolov8n.pt')
license_plate_detector = YOLO('best.pt')

print("Plate model classes:", license_plate_detector.names)

# -------------------------
# Load Video
# -------------------------
cap = cv2.VideoCapture('traffic_test.mp4')

vehicles = [2, 3, 5, 7]  # car, motorcycle, bus, truck

frame_nmr = -1
ret = True

# -------------------------
# Processing Loop
# -------------------------
while ret:
    frame_nmr += 1
    ret, frame = cap.read()

    if not ret:
        break

    results[frame_nmr] = {}

    # -------------------------
    # Vehicle Detection
    # -------------------------
    detections = coco_model(frame)[0]
    detections_ = []

    if detections.boxes is not None:
        for det in detections.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = det

            if int(class_id) in vehicles:
                detections_.append([x1, y1, x2, y2, score])

    # Tracking
    if len(detections_) > 0:
        track_ids = mot_tracker.update(np.asarray(detections_))
    else:
        track_ids = np.empty((0, 5))

    # -------------------------
    # License Plate Detection
    # -------------------------
    license_plates = license_plate_detector(frame)[0]

    if license_plates.boxes is not None:

        for plate in license_plates.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = plate

            # Match plate to vehicle
            xcar1, ycar1, xcar2, ycar2, car_id = get_car(plate, track_ids)

            if car_id != -1:

                # Safety crop check
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                license_plate_crop = frame[y1:y2, x1:x2]

                if license_plate_crop.size == 0:
                    continue

                # Grayscale
                gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)

                # Threshold
                _, thresh = cv2.threshold(
                    gray, 64, 255, cv2.THRESH_BINARY_INV
                )

                # OCR
                text, text_score = read_license_plate(thresh)

                # Save results
                if text is not None:
                    results[frame_nmr][car_id] = {
                        'car': {
                            'bbox': [xcar1, ycar1, xcar2, ycar2]
                        },
                        'Vehicle registration plate': {
                            'bbox': [x1, y1, x2, y2],
                            'text': text,
                            'bbox_score': score,
                            'text_score': text_score
                        }
                    }

# -------------------------
# Save CSV
# -------------------------
write_csv(results, './test.csv')

# -------------------------
# Cleanup
# -------------------------
cap.release()

# ⚠️ Optional (ONLY if GUI OpenCV installed)
# cv2.destroyAllWindows()