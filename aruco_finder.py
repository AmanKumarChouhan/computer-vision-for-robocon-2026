"""
ArUco Marker Identifier
========================
Use this when you have a PRINTED marker but don't know:
  - which dictionary family it belongs to (4x4, 5x5, 6x6, 7x7, etc.)
  - what ID number it is

It scans the camera feed against ALL common ArUco dictionaries and reports
every match it finds, live, on screen and in the terminal.

Usage:
    python3 identify_aruco_marker.py

Hold the printed marker steadily in front of the camera, well lit,
filling a reasonable portion of the frame.
"""

import cv2
import time

CAMERA_INDEX = 0
FRAME_WIDTH  = 640
FRAME_HEIGHT = 480

# All standard OpenCV ArUco dictionaries to test against
CANDIDATE_DICTS = {
    "DICT_4X4_50":         cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100":        cv2.aruco.DICT_4X4_100,
    "DICT_4X4_250":        cv2.aruco.DICT_4X4_250,
    "DICT_4X4_1000":       cv2.aruco.DICT_4X4_1000,
    "DICT_5X5_50":         cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100":        cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250":        cv2.aruco.DICT_5X5_250,
    "DICT_5X5_1000":       cv2.aruco.DICT_5X5_1000,
    "DICT_6X6_50":         cv2.aruco.DICT_6X6_50,
    "DICT_6X6_100":        cv2.aruco.DICT_6X6_100,
    "DICT_6X6_250":        cv2.aruco.DICT_6X6_250,
    "DICT_6X6_1000":       cv2.aruco.DICT_6X6_1000,
    "DICT_7X7_50":         cv2.aruco.DICT_7X7_50,
    "DICT_7X7_100":        cv2.aruco.DICT_7X7_100,
    "DICT_7X7_250":        cv2.aruco.DICT_7X7_250,
    "DICT_7X7_1000":       cv2.aruco.DICT_7X7_1000,
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
}

# Pre-build detector objects for each dictionary (new OpenCV API)
def build_detectors():
    detectors = {}
    params = cv2.aruco.DetectorParameters()
    for name, dict_id in CANDIDATE_DICTS.items():
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
        try:
            detector = cv2.aruco.ArucoDetector(aruco_dict, params)
            detectors[name] = ("new", detector, aruco_dict, params)
        except AttributeError:
            detectors[name] = ("old", None, aruco_dict, params)
    return detectors


def main():
    print("[INFO] Building detectors for all dictionaries …")
    detectors = build_detectors()

    print("[INFO] Opening camera …")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {CAMERA_INDEX}")
        return

    print("[INFO] Hold the marker in front of the camera.")
    print("[INFO] Press 'q' to quit.\n")

    last_report_time = 0
    found_any = set()

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        display = frame.copy()
        y_offset = 30
        any_found_this_frame = False

        for name, (api, detector, aruco_dict, params) in detectors.items():
            if api == "new":
                corners, ids, _ = detector.detectMarkers(gray)
            else:
                corners, ids, _ = cv2.aruco.detectMarkers(
                    gray, aruco_dict, parameters=params
                )

            if ids is not None and len(ids) > 0:
                any_found_this_frame = True
                id_list = ids.flatten().tolist()
                text = f"{name}: ID(s) {id_list}"

                # Avoid terminal spam - only print new findings
                key = (name, tuple(id_list))
                if key not in found_any:
                    found_any.add(key)
                    print(f"[MATCH]  {text}")

                cv2.putText(display, text, (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
                cv2.aruco.drawDetectedMarkers(display, corners, ids)
                y_offset += 25

        if not any_found_this_frame:
            cv2.putText(display, "No marker matched in any dictionary",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255), 2)

        cv2.imshow("ArUco Marker Identifier", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print("\n========== SUMMARY ==========")
    if found_any:
        for name, ids in found_any:
            print(f"  Dictionary: {name}   ID(s): {list(ids)}")
        print("\nUse the dictionary + ID combination that matched MOST")
        print("consistently and cleanly (steady box, no jitter) as your")
        print("TARGET_MARKER_ID and ARUCO_DICT_TYPE in the main script.")
    else:
        print("  No matches found in any dictionary.")
        print("  Try: better lighting, hold marker flatter/closer,")
        print("  make sure the full marker (with white border) is visible.")
    print("==============================\n")


if __name__ == "__main__":
    main()