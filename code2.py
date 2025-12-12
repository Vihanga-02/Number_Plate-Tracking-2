import cv2
import numpy as np

# ---------- CONFIG ----------
VIDEO_FILE = "videos/pexels-taryn-elliott-5309381 (1080p).mp4"
TEMPLATE_FILE = "templates/plate_template.png"

TM_METHOD = cv2.TM_CCOEFF_NORMED
MATCH_LIMIT = 0.60        # base threshold
SCALE_LIST = [0.9, 1.0, 1.1]   # template scales to try

SHOW_DEBUG = False

# When tracking is on, only search near last known position
USE_TRACKING_WINDOW = True
TRACK_MARGIN = 80   # pixels around last bbox


def prepare_for_match(gray_img):
    """Blur + CLAHE (adaptive histogram equalisation) for more robust contrast."""
    blur = cv2.GaussianBlur(gray_img, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    norm = clahe.apply(blur)

    return norm


def multi_scale_match(frame_ready, template_ready):
    """
    Run template matching at multiple scales.
    Returns: best_score, best_top_left, best_w, best_h
    """
    h_frame, w_frame = frame_ready.shape[:2]

    best_score = -1.0
    best_top_left = None
    best_w, best_h = 0, 0

    th0, tw0 = template_ready.shape[:2]

    for scale in SCALE_LIST:
        # resize template
        tw = int(tw0 * scale)
        th = int(th0 * scale)

        if tw < 10 or th < 10:
            continue
        if tw >= w_frame or th >= h_frame:
            continue

        templ_resized = cv2.resize(template_ready, (tw, th), interpolation=cv2.INTER_AREA)

        result = cv2.matchTemplate(frame_ready, templ_resized, TM_METHOD)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)

        if max_val > best_score:
            best_score = max_val
            best_top_left = max_loc
            best_w, best_h = tw, th

    return best_score, best_top_left, best_w, best_h


def main():
    # load template
    plate_template = cv2.imread(TEMPLATE_FILE, cv2.IMREAD_GRAYSCALE)
    if plate_template is None:
        print("[ERROR] Could not load template:", TEMPLATE_FILE)
        return

    th, tw = plate_template.shape[:2]
    print(f"[INFO] Template size: {tw} x {th}")

    template_ready = prepare_for_match(plate_template)

    cap = cv2.VideoCapture(VIDEO_FILE)
    if not cap.isOpened():
        print("[ERROR] Could not open video:", VIDEO_FILE)
        return

    print("[INFO] Code 2 (Improved) - Specific plate tracking using template matching")
    print("[INFO] Press 'q' to exit")

    plate_seen = False
    best_global_score = 0.0

    # last known bounding box (for tracking window)
    last_x = last_y = last_w = last_h = None

    while True:
        grabbed, frame = cap.read()
        if not grabbed:
            print("[INFO] End of video or read error.")
            break

        frame = cv2.resize(frame, (800, 450))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_ready = prepare_for_match(gray)

        search_frame = frame_ready
        offset_x = 0
        offset_y = 0

        # If we already saw the plate, search only around its last known location
        if USE_TRACKING_WINDOW and plate_seen and last_x is not None:
            x0 = max(last_x - TRACK_MARGIN, 0)
            y0 = max(last_y - TRACK_MARGIN, 0)
            x1 = min(last_x + last_w + TRACK_MARGIN, frame_ready.shape[1])
            y1 = min(last_y + last_h + TRACK_MARGIN, frame_ready.shape[0])

            search_frame = frame_ready[y0:y1, x0:x1]
            offset_x = x0
            offset_y = y0

        # run multi-scale template matching
        score, top_left_local, tw_best, th_best = multi_scale_match(search_frame, template_ready)

        is_match = (score is not None) and (score >= MATCH_LIMIT)

        if is_match and top_left_local is not None:
            plate_seen = True
            if score > best_global_score:
                best_global_score = score

            x = top_left_local[0] + offset_x
            y = top_left_local[1] + offset_y
            bottom_right = (x + tw_best, y + th_best)

            # update last known bbox
            last_x, last_y, last_w, last_h = x, y, tw_best, th_best

            cv2.rectangle(frame, (x, y), bottom_right, (0, 255, 0), 2)
            cv2.putText(frame,
                        f"Specific plate FOUND (score={score:.2f})",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA)
        else:
            cv2.putText(frame,
                        f"Specific plate NOT FOUND (best={score:.2f})",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA)

        h, w = frame.shape[:2]
        if plate_seen:
            cv2.putText(frame,
                        f"Overall: plate HAS appeared (best_score={best_global_score:.2f})",
                        (20, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA)
        else:
            cv2.putText(frame,
                        "Overall: plate has NOT appeared yet",
                        (20, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA)

        cv2.putText(frame,
                    "Code 2 (Improved): Template-based tracking | Press 'Q' to quit",
                    (20, h - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA)

        cv2.imshow("Code 2 (Improved) - Specific Number Plate Tracking", frame)

        if SHOW_DEBUG:
            # simple debug: show the preprocessed frame
            cv2.imshow("Debug - preprocessed frame", frame_ready)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
