import cv2
import numpy as np

# 1. Load the two photos in grayscale (use your exact filenames)
img1 = cv2.imread("a.JPG", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread("b.JPG", cv2.IMREAD_GRAYSCALE)
if img1 is None or img2 is None:
    raise SystemExit("Could not read a.JPG or b.JPG. Check the filenames and the folder.")

# 2. Shrink big phone photos so everything runs fast
def shrink(img, width=1000):
    h, w = img.shape
    return cv2.resize(img, (width, int(h * width / w)))

img1, img2 = shrink(img1), shrink(img2)

# 3. Find keypoints + descriptors (the "fingerprints")
orb = cv2.ORB_create(nfeatures=2000)
kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)

# 4. For each point, get its TWO closest matches in the other image
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
pairs = matcher.knnMatch(des1, des2, k=2)

# 5. Ratio test: keep a match only if the best one is clearly better than the runner-up
good = []
for pair in pairs:
    if len(pair) == 2:
        best, second = pair
        if best.distance < 0.75 * second.distance:
            good.append(best)
print("after ratio test:", len(good))

if len(good) < 4:
    raise SystemExit("Too few matches for RANSAC. Try photos with more overlap and texture.")

# 6. RANSAC: keep only matches that agree on ONE consistent motion
pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
mask = mask.ravel().tolist()          # 1 = kept (inlier), 0 = rejected (outlier)
print("after RANSAC:", sum(mask))

# 7. Save both pictures so you can compare them
flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
cv2.imwrite("matches_ratio.jpg",
            cv2.drawMatches(img1, kp1, img2, kp2, good, None, flags=flags))
cv2.imwrite("matches_ransac.jpg",
            cv2.drawMatches(img1, kp1, img2, kp2, good, None, matchesMask=mask, flags=flags))
print("Saved matches_ratio.jpg and matches_ransac.jpg")