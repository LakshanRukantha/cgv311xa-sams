import cv2
import numpy as np


class SignatureComparator:
    """Distinguishes/compares student signatures using ORB feature matching,
    falling back to pixel correlation for very sparse signatures."""

    def __init__(self, match_ratio_threshold=0.35):
        self.match_ratio_threshold = match_ratio_threshold
        self.orb = cv2.ORB_create(nfeatures=500)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def similarity(self, image_a, image_b):
        size = (200, 100)
        a = cv2.resize(image_a, size)
        b = cv2.resize(image_b, size)

        kp_a, des_a = self.orb.detectAndCompute(a, None)
        kp_b, des_b = self.orb.detectAndCompute(b, None)

        if des_a is None or des_b is None or len(kp_a) < 4 or len(kp_b) < 4:
            return self._pixel_correlation(a, b)

        matches = self.matcher.match(des_a, des_b)
        good_matches = [m for m in matches if m.distance < 60]
        return len(good_matches) / max(len(kp_a), len(kp_b))

    def is_match(self, image_a, image_b):
        return self.similarity(image_a, image_b) >= self.match_ratio_threshold

    def _pixel_correlation(self, a, b):
        a_norm = a.astype("float32") / 255.0
        b_norm = b.astype("float32") / 255.0
        a_norm -= a_norm.mean()
        b_norm -= b_norm.mean()

        denom = np.linalg.norm(a_norm) * np.linalg.norm(b_norm)
        if denom == 0:
            return 0.0
        return float(np.clip((a_norm * b_norm).sum() / denom, 0, 1))
