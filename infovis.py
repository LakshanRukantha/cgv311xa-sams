import sys

from src.attendance_db import AttendanceDB
from src.attendance_query import AttendanceQuery
from src.summary_visualizer import SummaryVisualizer


def main():
    if len(sys.argv) != 2:
        print("Usage: python infovis.py <student-index>")
        sys.exit(1)

    student_index = sys.argv[1]

    db = AttendanceDB()
    summary = AttendanceQuery(db).get_summary(student_index)
    SummaryVisualizer().plot(summary)


if __name__ == "__main__":
    main()
