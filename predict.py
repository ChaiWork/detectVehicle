import os
import cv2
import numpy as np
import csv
import string
from ultralytics import YOLO

try:
    import easyocr
except ImportError:
    print("Installing easyocr...")
    os.system('pip install easyocr')
    import easyocr

# ============================================================================
# OCR UTILITIES
# ============================================================================

# Initialize the OCR reader
reader = easyocr.Reader(['en'], gpu=False)

# Mapping dictionaries for character conversion
dict_char_to_int = {'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5'}
dict_int_to_char = {'0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S'}

def license_complies_format(text):
    """Check if license plate text complies with required format (7 characters)."""
    if len(text) != 7:
        return False
    
    if (text[0] in string.ascii_uppercase or text[0] in dict_int_to_char.keys()) and \
       (text[1] in string.ascii_uppercase or text[1] in dict_int_to_char.keys()) and \
       (text[2] in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] or text[2] in dict_char_to_int.keys()) and \
       (text[3] in ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'] or text[3] in dict_char_to_int.keys()) and \
       (text[4] in string.ascii_uppercase or text[4] in dict_int_to_char.keys()) and \
       (text[5] in string.ascii_uppercase or text[5] in dict_int_to_char.keys()) and \
       (text[6] in string.ascii_uppercase or text[6] in dict_int_to_char.keys()):
        return True
    return False

def format_license(text):
    """Format license plate text by converting characters using mapping dictionaries."""
    license_plate_ = ''
    mapping = {0: dict_int_to_char, 1: dict_int_to_char, 4: dict_int_to_char, 5: dict_int_to_char, 6: dict_int_to_char,
               2: dict_char_to_int, 3: dict_char_to_int}
    for j in [0, 1, 2, 3, 4, 5, 6]:
        if text[j] in mapping[j].keys():
            license_plate_ += mapping[j][text[j]]
        else:
            license_plate_ += text[j]
    return license_plate_

def read_license_plate(license_plate_crop):
    """Read license plate text from cropped image using OCR."""
    detections = reader.readtext(license_plate_crop)
    
    for detection in detections:
        bbox, text, score = detection
        text = text.upper().replace(' ', '')
        
        if license_complies_format(text):
            return format_license(text), score
    
    return None, None



# ============================================================================
# MAIN DETECTION PIPELINE
# ============================================================================

# 1. Setup Video Paths
video_path = 'traffic_test.mp4' 
video_path_out = 'traffic_test_out.mp4'
csv_path = 'results.csv'

# 2. Initialize Video Capture
cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()

if not ret:
    print(f"Error: Could not read the video file at {video_path}")
    exit()

# Setup Video Writer
H, W, _ = frame.shape
fps = int(cap.get(cv2.CAP_PROP_FPS))
out = cv2.VideoWriter(video_path_out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H))

# 3. Load Models
print("Loading license plate detection model...")
# License plate detection model only
license_plate_model = YOLO('best.pt')

# Detection settings
threshold = 0.5

# Results storage
results = {}
frame_nmr = -1

# 4. Process Video Frame by Frame
print("Processing video...")
while ret:
    frame_nmr += 1
    ret, frame = cap.read()
    
    if ret:
        results[frame_nmr] = {}
        plate_id = 0
        
        # Detect license plates
        license_plate_detections = license_plate_model(frame)[0]
        
        for license_plate in license_plate_detections.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = license_plate
            
            if score > threshold:
                # Crop license plate
                license_plate_crop = frame[int(y1):int(y2), int(x1):int(x2), :]
                
                if license_plate_crop.size > 0:
                    # Process for OCR
                    license_plate_crop_gray = cv2.cvtColor(license_plate_crop, cv2.COLOR_BGR2GRAY)
                    _, license_plate_crop_thresh = cv2.threshold(license_plate_crop_gray, 64, 255, cv2.THRESH_BINARY_INV)
                    
                    # Read license plate
                    license_plate_text, license_plate_text_score = read_license_plate(license_plate_crop_thresh)
                    
                    if license_plate_text is not None:
                        results[frame_nmr][plate_id] = {
                            'bbox': [x1, y1, x2, y2],
                            'text': license_plate_text,
                            'bbox_score': score,
                            'text_score': license_plate_text_score
                        }
                        
                        # Draw license plate bounding box
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        cv2.putText(frame, license_plate_text, (int(x1), int(y1) - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        plate_id += 1
        
        # Write frame to output video
        out.write(frame)
        
        if frame_nmr % 10 == 0:
            print(f"Processed frame {frame_nmr}")

# 5. Save results to CSV
print("Saving results to CSV...")
with open(csv_path, 'w', newline='') as csvfile:
    fieldnames = ['frame_nmr', 'plate_id', 'bbox', 'bbox_score', 'license_number', 'license_number_score']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
    
    writer.writeheader()
    for frame_nmr in results.keys():
        for plate_id in results[frame_nmr].keys():
            plate_data = results[frame_nmr][plate_id]
            writer.writerow({
                'frame_nmr': frame_nmr,
                'plate_id': plate_id,
                'bbox': plate_data['bbox'],
                'bbox_score': plate_data['bbox_score'],
                'license_number': plate_data['text'],
                'license_number_score': plate_data['text_score']
            })

# 6. Clean up
cap.release()
out.release()
print(f"Finished processing! Saved video to {video_path_out}")
print(f"Saved results to {csv_path}")