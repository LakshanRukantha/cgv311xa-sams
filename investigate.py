import sys

from src.attendance_db import AttendanceDB
from src.mismatch_reporter import MismatchReporter
from src.signature_collector import SignatureCollector
from src.signature_comparator import SignatureComparator


def main():
    if len(sys.argv) != 2:
        print("Usage: python investigate.py <student-index>")
        sys.exit(1)

    student_index = sys.argv[1]

    db = AttendanceDB()
    signatures = SignatureCollector(db).collect(student_index)
    comparator = SignatureComparator()
    MismatchReporter(comparator).investigate(student_index, signatures)


if __name__ == "__main__":
    main()
