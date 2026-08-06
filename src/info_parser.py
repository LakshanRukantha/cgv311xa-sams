import xml.etree.ElementTree as ET

from src.models import StudentRecord, Subject


class InfoParser:
    """Reads info.xml (student indices and subject info, per Figure 1 of the brief)."""

    def parse(self, info_path):
        tree = ET.parse(info_path)
        root = tree.getroot()

        code = (root.findtext("code") or "").strip()
        name = (root.findtext("name") or "").strip()

        students = [
            StudentRecord(
                index=node.attrib["index"].strip(),
                title=node.attrib.get("title", "").strip(),
                name=node.attrib.get("name", "").strip(),
            )
            for node in root.findall("./students/student")
        ]

        return Subject(code=code, name=name, students=students)
