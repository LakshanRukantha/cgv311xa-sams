"""Draws the detected signature-cell boxes onto each sheet so the team can
visually verify (and then tune TableExtractor's ratios in src/table_extractor.py
for) their own real submission photos."""

import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.image_pipeline import ImagePipeline
from src.info_parser import InfoParser
from src.table_extractor import TableExtractor

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "DOCS"
INFO_PATH = ROOT_DIR / "data" / "info.xml"
DEBUG_DIR = ROOT_DIR / "output" / "debug_cells"


def run_all():
    subject = InfoParser().parse(INFO_PATH)
    pipeline = ImagePipeline(show=False)
    extractor = TableExtractor()
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    for image_path in sorted(DOCS_DIR.glob("*.jpeg")):
        stages = pipeline.run(image_path)
        cells = extractor.extract_signature_cells(stages["binary"], expected_rows=len(subject.students))

        annotated = stages["original_deskewed"].copy()
        for student, (x, y, w, h) in zip(subject.students, cells):
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 4)
            cv2.putText(
                annotated, student.index, (x, max(y - 10, 0)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3,
            )

        out_path = DEBUG_DIR / f"{image_path.stem}_cells.jpg"
        cv2.imwrite(str(out_path), annotated)
        print(f"[debug_cells] saved {out_path}")


if __name__ == "__main__":
    run_all()
