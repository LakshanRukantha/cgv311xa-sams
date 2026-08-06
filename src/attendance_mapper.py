import re
from datetime import datetime
from pathlib import Path

from src.models import AttendanceRecord


class AttendanceMapper:
    """Maps the processed image rows to student records from info.xml."""

    DATE_PATTERN = re.compile(r"(\d{1,2})[.\-_](\d{1,2})[.\-_](\d{4})")

    def extract_date(self, image_path):
        stem = Path(image_path).stem
        match = self.DATE_PATTERN.search(stem)
        if match:
            day, month, year = match.groups()
            return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
        return datetime.now().strftime("%Y-%m-%d")

    def map(self, students, presence_flags, date):
        if len(students) != len(presence_flags):
            raise ValueError(
                f"Row count mismatch: {len(students)} students in info.xml "
                f"but {len(presence_flags)} rows detected on the sheet"
            )

        return [
            AttendanceRecord(
                student_index=student.index,
                date=date,
                status="present" if present else "absent",
            )
            for student, present in zip(students, presence_flags)
        ]
