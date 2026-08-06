from pathlib import Path

import matplotlib.pyplot as plt


class SummaryVisualizer:
    """Displays a student's attendance summary using a suitable graph."""

    def __init__(self, output_dir="output"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot(self, summary):
        if summary["total"] == 0:
            print(f"[infovis] no attendance records found for student {summary['student_index']}")
            return

        dates = [date for date, _ in summary["records"]]
        statuses = [status for _, status in summary["records"]]
        colors = ["#2e7d32" if s == "present" else "#c62828" for s in statuses]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

        ax1.bar(dates, [1] * len(dates), color=colors)
        ax1.set_title(f"Attendance record — {summary['student_name']} ({summary['student_index']})")
        ax1.set_ylabel("Signed")
        ax1.set_yticks([])
        ax1.tick_params(axis="x", rotation=45)

        ax2.pie(
            [summary["present_count"], summary["absent_count"]],
            labels=["Present", "Absent"],
            colors=["#2e7d32", "#c62828"],
            autopct="%1.1f%%",
            startangle=90,
        )
        ax2.set_title(f"Overall attendance: {summary['percentage']:.1f}%")

        fig.tight_layout()
        out_path = self.output_dir / f"attendance_{summary['student_index']}.png"
        fig.savefig(out_path)
        print(f"[infovis] saved chart to {out_path}")
        plt.show()
