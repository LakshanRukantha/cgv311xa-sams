import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.image_pipeline import ImagePipeline
from src.info_parser import InfoParser
from src.presence_detector import PresenceDetector
from src.table_extractor import TableExtractor

ROOT_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT_DIR / "DOCS"
INFO_PATH = ROOT_DIR / "data" / "info.xml"


def run_all():
    subject = InfoParser().parse(INFO_PATH)
    pipeline = ImagePipeline(show=False)
    extractor = TableExtractor()
    detector = PresenceDetector()

    for image_path in sorted(DOCS_DIR.glob("*.jpeg")):
        print(f"\n=== Testing {image_path.name} ===")
        stages = pipeline.run(image_path)
        cells = extractor.extract_signature_cells(stages["binary"], expected_rows=len(subject.students))
        presence = [detector.is_present(stages["binary"], cell) for cell in cells]
        for student, present in zip(subject.students, presence):
            print(f"  {student.index}  {student.name:<32}  {'PRESENT' if present else 'ABSENT'}")


if __name__ == "__main__":
    run_all()
