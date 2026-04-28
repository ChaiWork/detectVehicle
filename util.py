import string
import easyocr

# Initialize OCR
reader = easyocr.Reader(['en'], gpu=False)

# Mapping dictionaries
dict_char_to_int = {
    'O': '0', 'I': '1', 'J': '3', 'A': '4', 'G': '6', 'S': '5'
}

dict_int_to_char = {
    '0': 'O', '1': 'I', '3': 'J', '4': 'A', '6': 'G', '5': 'S'
}


# -----------------------------
# WRITE CSV
# -----------------------------
def write_csv(results, output_path):

    with open(output_path, 'w') as f:

        f.write(
            'frame_nmr,car_id,car_bbox,Vehicle registration plate_bbox,'
            'Vehicle registration plate_bbox_score,license_number,license_number_score\n'
        )

        for frame_nmr in results.keys():
            for car_id in results[frame_nmr].keys():

                data = results[frame_nmr][car_id]

                if (
                    'car' in data and
                    'Vehicle registration plate' in data and
                    'text' in data['Vehicle registration plate']
                ):

                    car_bbox = data['car']['bbox']
                    plate = data['Vehicle registration plate']

                    f.write(
                        '{},{},{},{},{},{},{}\n'.format(
                            frame_nmr,
                            car_id,
                            f'[{car_bbox[0]} {car_bbox[1]} {car_bbox[2]} {car_bbox[3]}]',
                            f'[{plate["bbox"][0]} {plate["bbox"][1]} {plate["bbox"][2]} {plate["bbox"][3]}]',
                            plate['bbox_score'],
                            plate['text'],
                            plate['text_score']
                        )
                    )


# -----------------------------
# FORMAT CHECK
# -----------------------------
def license_complies_format(text):

    if len(text) != 7:
        return False

    return (
        (text[0] in string.ascii_uppercase or text[0] in dict_int_to_char) and
        (text[1] in string.ascii_uppercase or text[1] in dict_int_to_char) and
        (text[2].isdigit() or text[2] in dict_char_to_int) and
        (text[3].isdigit() or text[3] in dict_char_to_int) and
        (text[4] in string.ascii_uppercase or text[4] in dict_int_to_char) and
        (text[5] in string.ascii_uppercase or text[5] in dict_int_to_char) and
        (text[6] in string.ascii_uppercase or text[6] in dict_int_to_char)
    )


# -----------------------------
# FORMAT LICENSE
# -----------------------------
def format_license(text):

    license_plate_ = ''

    mapping = {
        0: dict_int_to_char,
        1: dict_int_to_char,
        2: dict_char_to_int,
        3: dict_char_to_int,
        4: dict_int_to_char,
        5: dict_int_to_char,
        6: dict_int_to_char
    }

    for j in range(min(len(text), 7)):

        if text[j] in mapping[j]:
            license_plate_ += mapping[j][text[j]]
        else:
            license_plate_ += text[j]

    return license_plate_


# -----------------------------
# READ LICENSE PLATE
# -----------------------------
def read_license_plate(license_plate_crop):

    detections = reader.readtext(license_plate_crop, detail=1)

    for detection in detections:

        bbox, text, score = detection

        text = text.upper().replace(' ', '').replace('-', '')

        if license_complies_format(text):
            return format_license(text), score

    return None, None


# -----------------------------
# GET CAR FROM PLATE
# -----------------------------
def get_car(license_plate, vehicle_track_ids):

    x1, y1, x2, y2, score, class_id = license_plate

    plate_cx = (x1 + x2) / 2
    plate_cy = (y1 + y2) / 2

    for i in range(len(vehicle_track_ids)):

        xcar1, ycar1, xcar2, ycar2, car_id = vehicle_track_ids[i]

        if xcar1 < plate_cx < xcar2 and ycar1 < plate_cy < ycar2:
            return vehicle_track_ids[i]

    return -1, -1, -1, -1, -1