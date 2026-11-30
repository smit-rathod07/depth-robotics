import cv2
import numpy as np

# 1. Open your MacBook camera
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    raise RuntimeError("Could not access camera. Check camera permissions.")

# 2. Parameters for detecting visual features
feature_params = {
    "maxCorners": 200,
    "qualityLevel": 0.01,
    "minDistance": 10,
    "blockSize": 7
}

# 3. Parameters for tracking features¸
lk_params = {
    "winSize": (21, 21),
    "maxLevel": 3,
    "criteria": (
        cv2.TERM_CRITERIA_EPS |
        cv2.TERM_CRITERIA_COUNT,
        30,
        0.01
    )
}

# 4. Capture the first frame
ret, previous_frame = cap.read()

if not ret:
    raise RuntimeError("Could not read first camera frame.")

previous_gray = cv2.cvtColor(
    previous_frame, cv2.COLOR_BGR2GRAY
)

# Find initial feature points
previous_points = cv2.goodFeaturesToTrack(
    previous_gray,
    mask=None,
    **feature_params
)

# Image used to draw movement trails
trail = np.zeros_like(previous_frame)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame unavailable.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 5. Detect fresh points if too few remain
    if previous_points is None or len(previous_points) < 40:
        previous_points = cv2.goodFeaturesToTrack(
            previous_gray,
            mask=None,
            **feature_params
        )

    if previous_points is not None:

        # 6. Track points from previous to current frame
        next_points, status, error = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            gray,
            previous_points,
            None,
            **lk_params
        )

        if next_points is not None and status is not None:

            good_new = next_points[status.flatten() == 1]
            good_old = previous_points[status.flatten() == 1]

            # 7. Draw tracked points and their movement
            for new, old in zip(good_new, good_old):

                x, y = np.round(new.ravel()).astype(int)
                px, py = np.round(old.ravel()).astype(int)

                cv2.line(
                    trail,
                    (px, py),
                    (x, y),
                    (0, 255, 0),
                    2
                )

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 0, 255),
                    -1
                )

            previous_points = good_new.reshape(-1, 1, 2)

            cv2.putText(
                frame,
                f"Tracked features: {len(good_new)}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        else:
            previous_points = None

    # 8. Combine image and movement trails
    output = cv2.add(frame, trail)

    cv2.imshow("My First Visual Tracking System", output)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    previous_gray = gray

cap.release()
cv2.destroyAllWindows()
