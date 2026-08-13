import sys
from pathlib import Path

import cv2

from src.attendance_db import AttendanceDB
from src.attendance_mapper import AttendanceMapper
from src.image_pipeline import ImagePipeline
from src.info_parser import InfoParser
from src.presence_detector import PresenceDetector
from src.table_extractor import TableExtractor


def main():
    if len(sys.argv) != 3:
        print("Usage: python sams.py <sheet-image> <info.xml>")
        sys.exit(1)

    image_path, info_path = sys.argv[1], sys.argv[2]

    subject = InfoParser().parse(info_path)
    print(f"[sams] loaded {len(subject.students)} student records from {info_path}")

    pipeline = ImagePipeline(show=True)
    stages = pipeline.run(image_path)

    extractor = TableExtractor()
    cells = extractor.extract_signature_cells(stages["binary"], expected_rows=len(subject.students))

    detector = PresenceDetector()
    presence = [detector.is_present(stages["binary"], cell) for cell in cells]

    mapper = AttendanceMapper()
    date = mapper.extract_date(image_path)
    records = mapper.map(subject.students, presence, date)

    db = AttendanceDB()
    db.upsert_students(subject.students)
    db.insert_attendance(records)

    signature_dir = Path("output") / "signatures"
    signature_dir.mkdir(parents=True, exist_ok=True)
    for student, cell in zip(subject.students, cells):
        crop = detector.crop(stages["original_deskewed"], cell)
        crop_path = signature_dir / f"{student.index}_{date}.png"
        cv2.imwrite(str(crop_path), crop)
        db.save_signature_crop(student.index, date, crop_path)

    print(f"\n[sams] attendance for {date}:")
    for student, record in zip(subject.students, records):
        print(f"  {student.index}  {student.name:<32}  {record.status.upper()}")


if __name__ == "__main__":
    main()
