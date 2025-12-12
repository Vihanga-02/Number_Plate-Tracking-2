import cv2
import numpy as np

# --------- SETTINGS ----------
VIDEO_FILE = "videos/pexels-taryn-elliott-5309381 (1080p).mp4"
SHOW_DEBUG = False

AREA_MIN = 600
AREA_MAX = 30000
ASPECT_MIN = 2.0   # width / height
ASPECT_MAX = 7.0


def prepare_frame(img):
    """Convert frame to gray, smooth it, and extract edges."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    smooth = cv2.bilateralFilter(gray, 11, 17, 17)
    edge_map = cv2.Canny(smooth, 50, 180)
    return gray, edge_map


def main():
    cap = cv2.VideoCapture(VIDEO_FILE)
    if not cap.isOpened():
        print("Error: could not open video:", VIDEO_FILE)
        return

    print("Code 1 (Alt): General plate detection | Press 'q' to exit")

    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            break

        frame = cv2.resize(frame, (800, 450))
        gray, edges = prepare_frame(frame)

        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:30]

        plate_box = None
        best_score = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < AREA_MIN or area > AREA_MAX:
                continue

            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            if len(approx) < 4 or len(approx) > 8:
                continue

            x, y, w, h = cv2.boundingRect(approx)
            if h == 0:
                continue
            aspect = float(w) / h
            if aspect < ASPECT_MIN or aspect > ASPECT_MAX:
                continue

            hull = cv2.convexHull(cnt)
            hull_area = cv2.contourArea(hull)
            if hull_area == 0:
                continue
            solidity = float(area) / hull_area
            if solidity < 0.85:
                continue

            # score: larger + decent aspect ratio
            score = area * (1.0 + abs(aspect - 4.0))
            if score > best_score:
                best_score = score
                plate_box = (x, y, w, h)

        if plate_box is not None:
            px, py, pw, ph = plate_box
            cv2.rectangle(frame, (px, py), (px + pw, py + ph), (0, 255, 0), 2)
            cv2.putText(frame, "Plate Detected", (px, py - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Plate Not Found", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        h, w = frame.shape[:2]
        cv2.putText(frame,
                    "Code 1 (Alt): General plate tracking | Press 'Q' to quit",
                    (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1)

        cv2.imshow("Code 1 (Alt) - Number Plate Detection", frame)

        if SHOW_DEBUG:
            cv2.imshow("Code 1 (Alt) - Edges", edges)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
