from dataclasses import dataclass, field


@dataclass
class StudentRecord:
    index: str
    title: str
    name: str


@dataclass
class Subject:
    code: str
    name: str
    students: list = field(default_factory=list)


@dataclass
class AttendanceRecord:
    student_index: str
    date: str
    status: str
