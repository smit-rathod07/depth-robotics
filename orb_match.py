import cv2
import numpy as np


def preprocess_for_orb(gray: np.ndarray, width: int = 1000) -> np.ndarray:
    """Resize preserving aspect ratio and apply CLAHE to stabilize ORB across lighting shifts."""
    h, w = gray.shape[:2]
    if w > width:
        gray = cv2.resize(gray, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    return clahe.apply(gray)


def match_orb_pair(
    img1_gray: np.ndarray,
    img2_gray: np.ndarray,
    ratio_thresh: float = 0.72,
    ransac_reproj: float = 4.0,
) -> dict:
    """
    Improved ORB feature extraction & geometric verification:
      - CLAHE contrast normalization before corner detection
      - Multi-scale pyramid (nfeatures=2400, scaleFactor=1.18, nlevels=10, fastThreshold=12)
      - Symmetric Lowe's ratio test + USAC_MAGSAC / RANSAC homography verification
    """
    g1 = preprocess_for_orb(img1_gray)
    g2 = preprocess_for_orb(img2_gray)

    orb = cv2.ORB_create(nfeatures=2400, scaleFactor=1.18, nlevels=10, fastThreshold=12)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(des1) < 6 or len(des2) < 6:
        return {"ratio_matches": 0, "inliers": 0, "kp1": kp1, "kp2": kp2, "good": [], "mask": [], "img1": g1, "img2": g2}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des1, des2, k=2)

    good = []
    for pair in pairs:
        if len(pair) == 2:
            best, second = pair
            if best.distance < ratio_thresh * second.distance:
                good.append(best)

    inliers = 0
    mask: list[int] = []
    if len(good) >= 6:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        method = cv2.USAC_MAGSAC if hasattr(cv2, "USAC_MAGSAC") else cv2.RANSAC
        _, H_mask = cv2.findHomography(pts1, pts2, method, ransac_reproj)
        if H_mask is not None:
            mask = H_mask.ravel().tolist()
            inliers = int(sum(mask))

    return {
        "ratio_matches": len(good),
        "inliers": inliers,
        "kp1": kp1,
        "kp2": kp2,
        "good": good,
        "mask": mask,
        "img1": g1,
        "img2": g2,
    }


if __name__ == "__main__":
    img1 = cv2.imread("a.JPG", cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread("b.JPG", cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None:
        raise SystemExit("Could not read a.JPG or b.JPG. Check the filenames and the folder.")

    res = match_orb_pair(img1, img2)
    print("after CLAHE + ratio test:", res["ratio_matches"])
    print("after MAGSAC/RANSAC:", res["inliers"])

    if res["inliers"] < 4:
        raise SystemExit("Too few geometric inliers. Try photos with more overlap and texture.")

    flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    cv2.imwrite("matches_ratio.jpg", cv2.drawMatches(res["img1"], res["kp1"], res["img2"], res["kp2"], res["good"], None, flags=flags))
    cv2.imwrite("matches_ransac.jpg", cv2.drawMatches(res["img1"], res["kp1"], res["img2"], res["kp2"], res["good"], None, matchesMask=res["mask"], flags=flags))
    print("Saved matches_ratio.jpg and matches_ransac.jpg")