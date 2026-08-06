import cv2
import numpy as np


class TableExtractor:
    """Locates the signature cell of each student row by detecting the sheet's
    printed grid lines (the layout is static, per the brief). Expects a deskewed
    binary image from ImagePipeline. Falls back to a proportional split if the
    grid can't be resolved, so the pipeline always returns one cell per student.

    Grid logic, validated against all five DOCS sample sheets: the page contains
    the lecturer table (3 horizontal lines) above the student table, so the last
    (expected_rows + 2) horizontal lines bound the student table's rows (header
    row + student rows). The signature column always lies between the two
    right-most vertical lines."""

    def __init__(
        self,
        signature_column_ratio=0.30,
        table_top_ratio=0.34,
        table_bottom_ratio=0.55,
        extra_header_rows=2,
    ):
        # Fallback ratios, calibrated against DOCS/1..5.jpeg.
        self.signature_column_ratio = signature_column_ratio
        self.table_top_ratio = table_top_ratio
        self.table_bottom_ratio = table_bottom_ratio
        self.extra_header_rows = extra_header_rows

    def extract_signature_cells(self, binary_image, expected_rows):
        cells = self._extract_via_grid(binary_image, expected_rows)
        if cells is not None:
            return cells
        print("[TableExtractor] grid detection inconclusive, using proportional fallback")
        return self._extract_via_fallback(binary_image, expected_rows)

    def _extract_via_grid(self, binary_image, expected_rows):
        h, w = binary_image.shape

        row_lines = self._horizontal_lines(binary_image)
        # lecturer table contributes extra lines above; the student table is the
        # last (header + expected_rows) rows => expected_rows + 2 boundary lines
        needed = expected_rows + 2
        if len(row_lines) < needed:
            return None
        table_lines = row_lines[-needed:]

        column_lines = self._vertical_lines(binary_image, table_lines[0], table_lines[-1])
        if len(column_lines) < 2:
            return None
        sig_left, sig_right = column_lines[-2], column_lines[-1]
        if sig_right - sig_left < w * 0.08:  # implausibly narrow signature column
            return None

        cells = []
        for j in range(1, expected_rows + 1):  # skip the column-header row
            top, bottom = table_lines[j], table_lines[j + 1]
            cells.append((sig_left, top, sig_right - sig_left, bottom - top))
        return cells

    def _horizontal_lines(self, binary_image):
        h, w = binary_image.shape
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 15, 1))
        lines = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, kernel)
        coverage = lines.sum(axis=1) / 255
        ys = np.where(coverage > w * 0.3)[0]
        return self._cluster(ys, gap=15)

    def _vertical_lines(self, binary_image, table_top, table_bottom):
        band = binary_image[table_top:table_bottom, :]
        band_h = table_bottom - table_top
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, band_h // 10))
        lines = cv2.morphologyEx(band, cv2.MORPH_OPEN, kernel)
        coverage = lines.sum(axis=0) / 255
        xs = np.where(coverage > band_h * 0.5)[0]
        return self._cluster(xs, gap=15)

    @staticmethod
    def _cluster(positions, gap):
        clusters = []
        for p in positions:
            if clusters and p - clusters[-1][-1] <= gap:
                clusters[-1].append(p)
            else:
                clusters.append([p])
        return [int(np.mean(c)) for c in clusters]

    def _extract_via_fallback(self, binary_image, expected_rows):
        h, w = binary_image.shape
        table_top = int(h * self.table_top_ratio)
        table_bottom = int(h * self.table_bottom_ratio)
        total_slots = expected_rows + self.extra_header_rows
        row_height = (table_bottom - table_top) // total_slots
        column_left = int(w * (1 - self.signature_column_ratio))

        cells = []
        for i in range(expected_rows):
            y = table_top + row_height * (self.extra_header_rows + i)
            cells.append((column_left, y, w - column_left, row_height))
        return cells
