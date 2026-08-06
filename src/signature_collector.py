import cv2


class SignatureCollector:
    """Collects a student's signature crops from the processed sheets, for investigate.py."""

    def __init__(self, db):
        self.db = db

    def collect(self, student_index):
        paths = self.db.get_signature_paths_for_student(student_index)
        signatures = []
        for date, path in paths:
            image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if image is not None:
                signatures.append((date, image))
        return signatures
