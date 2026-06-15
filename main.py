import os
import json
import base64
import argparse
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv
from inference_sdk import InferenceHTTPClient


def get_first_output(result):
    if isinstance(result, list) and len(result) > 0:
        return result[0]
    if isinstance(result, dict):
        return result
    return {}


def save_base64_image(image_obj, output_path):
    if not isinstance(image_obj, dict):
        return False

    if image_obj.get("type") != "base64":
        return False

    image_data = image_obj.get("value", "")

    if image_data.startswith("data:image"):
        image_data = image_data.split(",", 1)[1]

    Path(output_path).write_bytes(base64.b64decode(image_data))
    return True


def load_roi(roi_path):
    with open(roi_path, "r") as f:
        data = json.load(f)

    return np.array(data["roi"], dtype=np.int32)


def is_point_inside_roi(x, y, roi_polygon):
    result = cv2.pointPolygonTest(roi_polygon, (float(x), float(y)), False)
    return result >= 0


def draw_roi_and_boxes(image_path, predictions, roi_polygon, output_path):
    image = cv2.imread(image_path)

    if image is None:
        print("Could not read image for visualization.")
        return

    cv2.polylines(
        image,
        [roi_polygon],
        isClosed=True,
        color=(0, 255, 255),
        thickness=2
    )

    for pred in predictions:
        class_name = pred.get("class")
        confidence = pred.get("confidence", 0)

        x = pred.get("x")
        y = pred.get("y")
        width = pred.get("width")
        height = pred.get("height")

        x1 = int(x - width / 2)
        y1 = int(y - height / 2)
        x2 = int(x + width / 2)
        y2 = int(y + height / 2)

        inside_roi = is_point_inside_roi(x, y, roi_polygon)

        if inside_roi:
            box_color = (0, 255, 0)
        else:
            box_color = (0, 0, 255)

        cv2.rectangle(image, (x1, y1), (x2, y2), box_color, 2)

        label = f"{class_name} {confidence:.2f}"
        cv2.putText(
            image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            box_color,
            2
        )

        cv2.circle(image, (int(x), int(y)), 4, box_color, -1)

    cv2.imwrite(output_path, image)


def main():
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--roi", default="roi.json", help="Path to ROI json file")
    parser.add_argument("--conf", type=float, default=0.25, help="Minimum confidence threshold")
    args = parser.parse_args()

    api_key = os.getenv("ROBOFLOW_API_KEY")

    if not api_key:
        raise ValueError("ROBOFLOW_API_KEY is missing in .env file")

    image_path = args.image

    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    if not Path(args.roi).exists():
        raise FileNotFoundError(f"ROI file not found: {args.roi}")

    roi_polygon = load_roi(args.roi)

    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=api_key
    )

    result = client.run_workflow(
        workspace_name="billionaire-adk",
        workflow_id="detect-count-and-visualize",
        images={
            "image": image_path
        },
        use_cache=True
    )

    output = get_first_output(result)

    prediction_json = output.get("prediction_json", {})
    predictions = prediction_json.get("predictions", [])

    total_passenger_count = 0
    total_staff_count = 0

    roi_passenger_count = 0
    roi_staff_count = 0

    print("\n===== DETECTION DETAILS =====")

    for i, pred in enumerate(predictions, start=1):
        class_name = pred.get("class")
        confidence = float(pred.get("confidence", 0))

        if confidence < args.conf:
            continue

        x = pred.get("x")
        y = pred.get("y")
        width = pred.get("width")
        height = pred.get("height")

        inside_roi = is_point_inside_roi(x, y, roi_polygon)

        if class_name == "Passenger":
            total_passenger_count += 1
            if inside_roi:
                roi_passenger_count += 1

        elif class_name == "Staff":
            total_staff_count += 1
            if inside_roi:
                roi_staff_count += 1

        print(f"Detection {i}")
        print(f"Class: {class_name}")
        print(f"Confidence: {confidence:.2f}")
        print(f"Center: ({x}, {y})")
        print(f"Box size: {width} x {height}")
        print(f"Inside ROI: {inside_roi}")
        print("----------------------")

    print("\n===== FULL IMAGE COUNT =====")
    print("Total passengers detected:", total_passenger_count)
    print("Total staff detected:", total_staff_count)

    print("\n===== ROI COUNT =====")
    print("Passengers inside ROI:", roi_passenger_count)
    print("Staff inside ROI:", roi_staff_count)

    if roi_passenger_count == 0 and roi_staff_count == 0:
        print("Status: No passenger/staff detected inside ROI.")

    elif roi_passenger_count > 0 and roi_staff_count == 0:
        print("Status: Queue has passengers, but no staff detected inside ROI.")

    elif roi_passenger_count == 0 and roi_staff_count > 0:
        print("Status: Staff detected inside ROI, but no passenger queue detected.")

    else:
        ratio = roi_passenger_count / roi_staff_count
        print(f"Passenger-to-staff ratio inside ROI: {ratio:.2f}")

        if ratio > 10:
            print("Status: High passenger load inside ROI.")
        elif ratio > 5:
            print("Status: Moderate passenger load inside ROI.")
        else:
            print("Status: Staff availability is sufficient inside ROI.")

    Path("output").mkdir(exist_ok=True)

    draw_roi_and_boxes(
        image_path=image_path,
        predictions=predictions,
        roi_polygon=roi_polygon,
        output_path="output/roi_output.jpg"
    )

    safe_output = {
        "full_image": {
            "passenger_count": total_passenger_count,
            "staff_count": total_staff_count
        },
        "roi": {
            "passenger_count": roi_passenger_count,
            "staff_count": roi_staff_count,
            "points": roi_polygon.tolist()
        },
        "predictions": predictions
    }

    Path("output/result.json").write_text(
        json.dumps(safe_output, indent=2),
        encoding="utf-8"
    )

    print("\nROI output image saved at: output/roi_output.jpg")
    print("Result JSON saved at: output/result.json")


if __name__ == "__main__":
    main()