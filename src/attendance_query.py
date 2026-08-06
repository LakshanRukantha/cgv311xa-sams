class AttendanceQuery:
    """Reads a given student's attendance records from the local DB, for infovis.py."""

    def __init__(self, db):
        self.db = db

    def get_summary(self, student_index):
        records = self.db.get_attendance_for_student(student_index)
        present = sum(1 for _, status in records if status == "present")
        total = len(records)
        percentage = (present / total * 100) if total else 0.0

        return {
            "student_index": student_index,
            "student_name": self.db.get_student_name(student_index),
            "records": records,
            "present_count": present,
            "absent_count": total - present,
            "total": total,
            "percentage": percentage,
        }
