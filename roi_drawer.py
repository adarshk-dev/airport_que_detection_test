import cv2
import json
import argparse
import numpy as np
from pathlib import Path

points = []


def mouse_callback(event, x, y, flags, param):
    global points

    if event == cv2.EVENT_LBUTTONDOWN:
        points.append([x, y])

    elif event == cv2.EVENT_RBUTTONDOWN:
        if points:
            points.pop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to image")
    parser.add_argument("--output", default="roi.json", help="Output ROI file")
    args = parser.parse_args()

    image_path = args.image

    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(image_path)

    cv2.namedWindow("Draw ROI")
    cv2.setMouseCallback("Draw ROI", mouse_callback)

    print("Instructions:")
    print("Left click  = add ROI point")
    print("Right click = undo last point")
    print("S           = save ROI")
    print("R           = reset ROI")
    print("Q           = quit")

    while True:
        display = image.copy()

        for point in points:
            cv2.circle(display, tuple(point), 5, (0, 255, 255), -1)

        if len(points) >= 2:
            cv2.polylines(
                display,
                [np.array(points, dtype=np.int32)],
                isClosed=len(points) >= 3,
                color=(0, 255, 255),
                thickness=2
            )

        cv2.imshow("Draw ROI", display)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s"):
            if len(points) < 3:
                print("ROI needs at least 3 points.")
                continue

            roi_data = {
                "roi": points
            }

            with open(args.output, "w") as f:
                json.dump(roi_data, f, indent=2)

            print(f"ROI saved to {args.output}")
            break

        elif key == ord("r"):
            points.clear()
            print("ROI reset.")

        elif key == ord("q"):
            print("Exited without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()