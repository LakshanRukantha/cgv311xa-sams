import sqlite3
from pathlib import Path


class AttendanceDB:
    """Stores students, attendance, and signature crops in a single local DB
    shared by sams.py, infovis.py, and investigate.py."""

    def __init__(self, db_path="data/attendance.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_schema(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS students (
                    student_index TEXT PRIMARY KEY,
                    title TEXT,
                    name TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS attendance (
                    student_index TEXT,
                    date TEXT,
                    status TEXT,
                    PRIMARY KEY (student_index, date)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS signatures (
                    student_index TEXT,
                    date TEXT,
                    image_path TEXT,
                    PRIMARY KEY (student_index, date)
                )
                """
            )

    def upsert_students(self, students):
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO students (student_index, title, name) VALUES (?, ?, ?)",
                [(s.index, s.title, s.name) for s in students],
            )

    def insert_attendance(self, records):
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO attendance (student_index, date, status) VALUES (?, ?, ?)",
                [(r.student_index, r.date, r.status) for r in records],
            )

    def save_signature_crop(self, student_index, date, image_path):
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO signatures (student_index, date, image_path) VALUES (?, ?, ?)",
                (student_index, date, str(image_path)),
            )

    def get_attendance_for_student(self, student_index):
        with self._connect() as conn:
            return conn.execute(
                "SELECT date, status FROM attendance WHERE student_index = ? ORDER BY date",
                (student_index,),
            ).fetchall()

    def get_signature_paths_for_student(self, student_index):
        # only dates the student actually signed — an empty (absent) cell must
        # not take part in signature comparison
        with self._connect() as conn:
            return conn.execute(
                """
                SELECT s.date, s.image_path FROM signatures s
                JOIN attendance a ON a.student_index = s.student_index AND a.date = s.date
                WHERE s.student_index = ? AND a.status = 'present'
                ORDER BY s.date
                """,
                (student_index,),
            ).fetchall()

    def get_student_name(self, student_index):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT name FROM students WHERE student_index = ?",
                (student_index,),
            ).fetchone()
        return row[0] if row else student_index
