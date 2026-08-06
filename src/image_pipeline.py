from pathlib import Path

import cv2
import numpy as np


class ImagePipeline:
    """Runs the image-processing steps on a sheet snapshot and shows each step's
    progress on screen, per the coursework brief. Every stage is also saved to
    output/ so it can be used as a report screenshot."""

    STEP_ORDER = ["original", "greyscale", "deskewed", "denoised", "binary"]

    def __init__(self, output_dir="output", show=True, display_ms=800):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.show = show
        self.display_ms = display_ms

    def run(self, image_path):
        image_path = Path(image_path)
        original = cv2.imread(str(image_path))
        if original is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        stages = {"original": original}
        stages["greyscale"] = self._to_greyscale(original)

        angle = self._estimate_skew(stages["greyscale"])
        stages["deskewed"] = self._rotate(stages["greyscale"], angle, border=255)
        # deskewed colour copy, used later for cropping signature images
        stages["original_deskewed"] = self._rotate(original, angle, border=(255, 255, 255))

        stages["denoised"] = self._denoise(stages["deskewed"])
        stages["binary"] = self._binarize(stages["denoised"])

        for step in self.STEP_ORDER:
            self._report_step(step, stages[step], image_path.stem)

        return stages

    def _to_greyscale(self, image):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def _estimate_skew(self, grey_image):
        """Phone photos are usually rotated a few degrees; a rotated sheet defeats
        straight-line table detection. Estimates the skew by rotating a downscaled
        binary image and maximising the variance of its horizontal projection
        profile (rows of text/lines align -> sharp peaks -> high variance)."""
        small = cv2.resize(grey_image, None, fx=0.25, fy=0.25)
        binary = cv2.adaptiveThreshold(
            small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 35, 11
        )
        h, w = binary.shape
        best_angle, best_score = 0.0, -1.0
        for angle in np.arange(-4, 4.01, 0.25):
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            rotated = cv2.warpAffine(binary, matrix, (w, h))
            score = rotated.sum(axis=1).astype(np.float64).var()
            if score > best_score:
                best_angle, best_score = angle, score
        return best_angle

    def _rotate(self, image, angle, border):
        h, w = image.shape[:2]
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
        return cv2.warpAffine(image, matrix, (w, h), borderValue=border)

    def _denoise(self, grey_image):
        return cv2.GaussianBlur(grey_image, (5, 5), 0)

    def _binarize(self, grey_image):
        return cv2.adaptiveThreshold(
            grey_image,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            35,
            11,
        )

    def _report_step(self, step_name, image, stem):
        print(f"[ImagePipeline] step complete: {step_name}")
        out_path = self.output_dir / f"{stem}_{step_name}.png"
        cv2.imwrite(str(out_path), image)
        if self.show:
            preview = cv2.resize(image, None, fx=0.25, fy=0.25)
            cv2.imshow(step_name, preview)
            cv2.waitKey(self.display_ms)
            cv2.destroyWindow(step_name)
