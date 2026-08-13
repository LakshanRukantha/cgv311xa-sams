import cv2


class PresenceDetector:
    """Decides present/absent per row based on the appearance of a signature
    (ink coverage) inside the signature cell."""

    def __init__(self, ink_ratio_threshold=0.02, border_margin_ratio=0.12):
        self.ink_ratio_threshold = ink_ratio_threshold
        self.border_margin_ratio = border_margin_ratio

    def is_present(self, binary_image, cell_box):
        cell = self._crop_with_margin(binary_image, cell_box)
        if cell.size == 0:
            return False
        ink_ratio = cv2.countNonZero(cell) / cell.size
        return ink_ratio > self.ink_ratio_threshold

    def crop(self, image, cell_box):
        x, y, w, h = cell_box
        return image[y:y + h, x:x + w]

    def _crop_with_margin(self, binary_image, cell_box):
        x, y, w, h = cell_box
        margin_x = int(w * self.border_margin_ratio)
        margin_y = int(h * self.border_margin_ratio)
        return binary_image[y + margin_y:y + h - margin_y, x + margin_x:x + w - margin_x]
