import csv
import numpy as np
from scipy.interpolate import interp1d


def parse_bbox(bbox_str):
    return list(map(float, bbox_str.strip().replace('[', '').replace(']', '').split()))


def interpolate_bounding_boxes(data):

    frame_numbers = np.array([int(row['frame_nmr']) for row in data])
    car_ids = np.array([int(float(row['car_id'])) for row in data])

    car_bboxes = np.array([parse_bbox(row['car_bbox']) for row in data])
    license_plate_bboxes = np.array([parse_bbox(row['Vehicle registration plate_bbox']) for row in data])

    interpolated_data = []
    unique_car_ids = np.unique(car_ids)

    for car_id in unique_car_ids:

        car_mask = car_ids == car_id
        car_frame_numbers = frame_numbers[car_mask]

        if len(car_frame_numbers) == 0:
            continue

        car_bboxes_interpolated = []
        license_plate_bboxes_interpolated = []

        first_frame_number = car_frame_numbers[0]
        last_frame_number = car_frame_numbers[-1]

        car_bbox_seq = car_bboxes[car_mask]
        lp_bbox_seq = license_plate_bboxes[car_mask]

        for i in range(len(car_bbox_seq)):

            frame_number = car_frame_numbers[i]

            car_bbox = car_bbox_seq[i]
            license_plate_bbox = lp_bbox_seq[i]

            if i > 0:
                prev_frame_number = car_frame_numbers[i - 1]

                prev_car_bbox = car_bboxes_interpolated[-1]
                prev_lp_bbox = license_plate_bboxes_interpolated[-1]

                if frame_number - prev_frame_number > 1:

                    frames_gap = frame_number - prev_frame_number

                    x = np.array([prev_frame_number, frame_number])
                    x_new = np.linspace(prev_frame_number, frame_number, frames_gap, endpoint=False)

                    interp_car = interp1d(x, np.vstack((prev_car_bbox, car_bbox)), axis=0)
                    interp_lp = interp1d(x, np.vstack((prev_lp_bbox, license_plate_bbox)), axis=0)

                    car_interp = interp_car(x_new)
                    lp_interp = interp_lp(x_new)

                    car_bboxes_interpolated.extend(car_interp[1:])
                    license_plate_bboxes_interpolated.extend(lp_interp[1:])

            car_bboxes_interpolated.append(car_bbox)
            license_plate_bboxes_interpolated.append(license_plate_bbox)

        # ---------------------------
        # Build output
        # ---------------------------
        for i in range(len(car_bboxes_interpolated)):

            frame_number = first_frame_number + i

            row = {
                'frame_nmr': str(frame_number),
                'car_id': str(car_id),
                'car_bbox': ' '.join(map(str, car_bboxes_interpolated[i])),
                'Vehicle registration plate_bbox': ' '.join(map(str, license_plate_bboxes_interpolated[i])),
                'Vehicle registration plate_bbox_score': '0',
                'license_number': '0',
                'license_number_score': '0'
            }

            # overwrite real values if exists
            for original in data:
                if int(original['frame_nmr']) == frame_number and int(float(original['car_id'])) == car_id:
                    row['Vehicle registration plate_bbox_score'] = original.get('Vehicle registration plate_bbox_score', '0')
                    row['license_number'] = original.get('license_number', '0')
                    row['license_number_score'] = original.get('license_number_score', '0')
                    break

            interpolated_data.append(row)

    return interpolated_data


# -------------------------
# LOAD CSV
# -------------------------
with open('test.csv', 'r') as file:
    reader = csv.DictReader(file)
    data = list(reader)

# -------------------------
# INTERPOLATE
# -------------------------
interpolated_data = interpolate_bounding_boxes(data)

# -------------------------
# SAVE CSV
# -------------------------
header = [
    'frame_nmr',
    'car_id',
    'car_bbox',
    'Vehicle registration plate_bbox',
    'Vehicle registration plate_bbox_score',
    'license_number',
    'license_number_score'
]

with open('test_interpolated.csv', 'w', newline='') as file:
    writer = csv.DictWriter(file, fieldnames=header)
    writer.writeheader()
    writer.writerows(interpolated_data)