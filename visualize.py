import cv2
import numpy as np
import pandas as pd


# -----------------------------
# DRAW BORDER
# -----------------------------
def draw_border(img, top_left, bottom_right, color=(0, 255, 0),
                thickness=10, line_length_x=200, line_length_y=200):

    x1, y1 = top_left
    x2, y2 = bottom_right

    cv2.line(img, (x1, y1), (x1, y1 + line_length_y), color, thickness)
    cv2.line(img, (x1, y1), (x1 + line_length_x, y1), color, thickness)

    cv2.line(img, (x1, y2), (x1, y2 - line_length_y), color, thickness)
    cv2.line(img, (x1, y2), (x1 + line_length_x, y2), color, thickness)

    cv2.line(img, (x2, y1), (x2 - line_length_x, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + line_length_y), color, thickness)

    cv2.line(img, (x2, y2), (x2, y2 - line_length_y), color, thickness)
    cv2.line(img, (x2, y2), (x2 - line_length_x, y2), color, thickness)

    return img


# -----------------------------
# SAFE BBOX PARSER
# -----------------------------
def parse_bbox(text):
    if isinstance(text, str):
        return list(map(float, text.strip().replace('[', '').replace(']', '').split()))
    return [0, 0, 0, 0]


# -----------------------------
# LOAD CSV
# -----------------------------
results = pd.read_csv('./test_interpolated.csv')


# FIX COLUMN NAME (IMPORTANT)
if 'license_plate_bbox' not in results.columns:
    if 'Vehicle registration plate_bbox' in results.columns:
        results['license_plate_bbox'] = results['Vehicle registration plate_bbox']
    elif 'Vehicle registration plate' in results.columns:
        results['license_plate_bbox'] = results['Vehicle registration plate']


# -----------------------------
# LOAD VIDEO
# -----------------------------
video_path = 'traffic_test.mp4'
cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 30

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('./out.mp4', fourcc, fps, (width, height))


# -----------------------------
# BEST LICENSE PER CAR
# -----------------------------
license_plate = {}

for car_id in results['car_id'].unique():

    df_car = results[results['car_id'] == car_id]

    if len(df_car) == 0:
        continue

    max_score = df_car['license_number_score'].max()
    best_row = df_car[df_car['license_number_score'] == max_score].iloc[0]

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(best_row['frame_nmr']))
    ret, frame = cap.read()

    if not ret:
        continue

    x1, y1, x2, y2 = parse_bbox(best_row['license_plate_bbox'])

    x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

    h, w = frame.shape[:2]

    # clamp bounds
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    license_crop = frame[y1:y2, x1:x2]

    if license_crop.size == 0:
        continue

    new_width = int((x2 - x1) * 400 / max((y2 - y1), 1))

    license_crop = cv2.resize(license_crop, (new_width, 400))

    license_plate[int(car_id)] = {
        'license_crop': license_crop,
        'license_plate_number': best_row['license_number']
    }


# -----------------------------
# RESET VIDEO
# -----------------------------
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

frame_nmr = -1
ret = True


# -----------------------------
# PROCESS VIDEO
# -----------------------------
while ret:

    ret, frame = cap.read()
    frame_nmr += 1

    if not ret:
        break

    df_ = results[results['frame_nmr'] == frame_nmr]

    for _, row in df_.iterrows():

        car_id = int(row['car_id'])

        # -------------------------
        # CAR BBOX
        # -------------------------
        car_x1, car_y1, car_x2, car_y2 = parse_bbox(row['car_bbox'])

        draw_border(
            frame,
            (int(car_x1), int(car_y1)),
            (int(car_x2), int(car_y2)),
            (0, 255, 0),
            25
        )

        # -------------------------
        # LICENSE PLATE BBOX
        # -------------------------
        x1, y1, x2, y2 = parse_bbox(row['license_plate_bbox'])

        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 0, 255),
            12
        )

        # -------------------------
        # OVERLAY LICENSE PLATE (SAFELY)
        # -------------------------
        car_data = license_plate.get(car_id, None)

        if car_data is None:
            continue

        license_crop = car_data['license_crop']

        if license_crop is None:
            continue

        H, W, _ = license_crop.shape

        try:
            y_offset = int(car_y1) - H - 100
            x_center = int((car_x1 + car_x2 - W) / 2)
            
            # Get the maximum width of the video frame
            frame_w = frame.shape[1]

            if y_offset > 0:
                # 1. Calculate safe destination boundaries on the frame
                x1_dst = max(0, x_center)
                x2_dst = min(frame_w, x_center + W)
                
                # 2. Calculate the corresponding slice of the license_crop to use
                x1_src = x1_dst - x_center
                x2_src = x2_dst - x_center

                # 3. Apply the overlay only if there is valid space left
                if x1_dst < x2_dst: 
                    frame[
                        y_offset:y_offset + H,
                        x1_dst:x2_dst
                    ] = license_crop[0:H, x1_src:x2_src]

                # Keep text on screen if x_center goes negative
                text_x = max(0, x_center)
                cv2.putText(
                    frame,
                    car_data['license_plate_number'],
                    (text_x, y_offset - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 0, 0),
                    3
                )

        except Exception as e:
            print("Overlay error:", e)

    # ensure correct size BEFORE writing
    frame = cv2.resize(frame, (width, height))
    out.write(frame)


# -----------------------------
# CLEANUP
# -----------------------------
out.release()
cap.release()

# cv2.destroyAllWindows()