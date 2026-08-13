import cv2
import numpy as np


class SignatureComparator:
    """Compares two signature crops taken from different signing sheets.

    The crops come straight out of the table extractor, so before anything can be
    compared they have to be made comparable: the ink has to be separated from the
    paper, the leftover cell border removed, and the signature re-centred and
    rescaled. Without that step the score is dominated by how the student happened
    to place the pen in the box rather than by the shape of the signature itself.

    The score combines four cheap, independent cues rather than trusting one:
      * gradient-orientation histograms  - overall stroke direction pattern
      * dilated-mask IoU                 - how far the strokes physically overlap
      * ink projection profiles          - where ink sits horizontally/vertically
      * ink density agreement            - how heavily the signature is written

    Calibration note (see the report's discussion section): measured over the five
    sample sheets, genuine pairs score 0.42 on average against 0.32 for pairs from
    different students. The two distributions overlap substantially, so this is an
    indicator, not proof - the threshold is deliberately set low so that natural
    variation in a student's own handwriting is not reported as a mismatch.
    """

    CANVAS = (256, 128)
    WEIGHTS = {"orientation": 0.40, "overlap": 0.30, "profile": 0.20, "density": 0.10}

    def __init__(self, match_ratio_threshold=0.15):
        self.match_ratio_threshold = match_ratio_threshold

    # ---------- public API ----------

    def similarity(self, image_a, image_b):
        a = self._prepare(image_a)
        b = self._prepare(image_b)
        if a is None or b is None:
            # one of the cells holds no usable ink, so there is nothing to compare
            return 0.0

        scores = {
            "orientation": self._orientation_similarity(a, b),
            "overlap": self._overlap(a["mask"], b["mask"]),
            "profile": self._profile_similarity(a["mask"], b["mask"]),
            "density": self._density_similarity(a["mask"], b["mask"]),
        }
        return float(sum(self.WEIGHTS[k] * v for k, v in scores.items()))

    def is_match(self, image_a, image_b):
        return self.similarity(image_a, image_b) >= self.match_ratio_threshold

    # ---------- preprocessing ----------

    def _prepare(self, image):
        """Isolate the ink, crop to it, and scale it onto a fixed canvas."""
        if image is None:
            return None
        grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # trim the cell border that the extractor leaves around the crop
        h, w = grey.shape
        inset_y, inset_x = int(h * 0.06), int(w * 0.06)
        grey = grey[inset_y:h - inset_y, inset_x:w - inset_x]
        if grey.size == 0:
            return None

        mask = self._ink_mask(grey)
        points = cv2.findNonZero(mask)
        if points is None:
            return None

        x, y, w, h = cv2.boundingRect(points)
        if w < 10 or h < 10:  # a stray speck, not a signature
            return None

        return {
            "mask": self._fit_to_canvas(mask[y:y + h, x:x + w], fill=0),
            "grey": self._fit_to_canvas(grey[y:y + h, x:x + w], fill=255),
        }

    def _ink_mask(self, grey):
        """Binary mask of the pen strokes, with the printed cell rule removed.

        Adaptive thresholding is used because a phone photo of a sheet is lit
        unevenly, so a single global threshold loses ink on the shaded side.
        """
        blurred = cv2.GaussianBlur(grey, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 25, 12
        )

        # the long horizontal rule of the table is not part of the signature
        width = binary.shape[1]
        rule_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(width // 3, 10), 1))
        binary = cv2.subtract(binary, cv2.morphologyEx(binary, cv2.MORPH_OPEN, rule_kernel))

        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return self._drop_specks(binary, min_area=15)

    @staticmethod
    def _drop_specks(binary, min_area):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        clean = np.zeros_like(binary)
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] >= min_area:
                clean[labels == i] = 255
        return clean

    def _fit_to_canvas(self, image, fill):
        """Scale onto a fixed canvas keeping the aspect ratio, so that a signature
        written large and one written small still line up."""
        target_w, target_h = self.CANVAS
        h, w = image.shape
        scale = min(target_w / w, target_h / h)
        new_w, new_h = max(int(w * scale), 1), max(int(h * scale), 1)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

        canvas = np.full((target_h, target_w), fill, np.uint8)
        off_x, off_y = (target_w - new_w) // 2, (target_h - new_h) // 2
        canvas[off_y:off_y + new_h, off_x:off_x + new_w] = resized
        return canvas

    # ---------- individual cues ----------

    def _orientation_similarity(self, a, b):
        return float(np.clip(np.dot(self._orientation_histogram(a["grey"]),
                                    self._orientation_histogram(b["grey"])), 0, 1))

    @staticmethod
    def _orientation_histogram(grey, rows=4, cols=8, bins=9):
        """Gradient orientations, histogrammed over a grid of cells (HOG-style)."""
        grey = grey.astype(np.float32)
        gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3)
        magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        angle %= 180  # a stroke drawn either way round has the same orientation

        h, w = grey.shape
        cells = []
        for i in range(rows):
            for j in range(cols):
                y0, y1 = i * h // rows, (i + 1) * h // rows
                x0, x1 = j * w // cols, (j + 1) * w // cols
                hist, _ = np.histogram(
                    angle[y0:y1, x0:x1], bins=bins, range=(0, 180),
                    weights=magnitude[y0:y1, x0:x1],
                )
                cells.append(hist)

        vector = np.concatenate(cells)
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    @staticmethod
    def _overlap(mask_a, mask_b, tolerance=7):
        """IoU of the strokes, dilated so that near-misses still count."""
        kernel = np.ones((tolerance, tolerance), np.uint8)
        a = cv2.dilate(mask_a, kernel) > 0
        b = cv2.dilate(mask_b, kernel) > 0
        union = np.logical_or(a, b).sum()
        return float(np.logical_and(a, b).sum() / union) if union else 0.0

    @staticmethod
    def _profile_similarity(mask_a, mask_b):
        """Correlation of the horizontal and vertical ink projection profiles."""
        def profile(mask):
            vector = np.concatenate([mask.sum(0), mask.sum(1)]).astype(np.float32) / 255.0
            vector -= vector.mean()
            norm = np.linalg.norm(vector)
            return vector / norm if norm else vector

        return float(np.clip(np.dot(profile(mask_a), profile(mask_b)), 0, 1))

    @staticmethod
    def _density_similarity(mask_a, mask_b):
        """How similarly heavy the two signatures are written."""
        a = cv2.countNonZero(mask_a) / mask_a.size
        b = cv2.countNonZero(mask_b) / mask_b.size
        return float(1 - abs(a - b) / max(a, b, 1e-6))
