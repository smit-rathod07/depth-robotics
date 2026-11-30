import cv2
import time

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

print("Camera opened:", cap.isOpened())

for i in range(10):
    ret, frame = cap.read()
    print(f"Attempt {i+1}: {ret}")

    if ret:
        print("Frame dimensions:", frame.shape)
        break

    time.sleep(0.5)

cap.release()