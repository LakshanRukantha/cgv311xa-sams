from itertools import combinations


class MismatchReporter:
    """Reports if a student's collected signatures are not matching each other."""

    def __init__(self, comparator):
        self.comparator = comparator

    def investigate(self, student_index, signatures):
        if len(signatures) < 2:
            print(f"[investigate] not enough signature samples for student {student_index} to compare")
            return []

        mismatches = []
        for (date_a, img_a), (date_b, img_b) in combinations(signatures, 2):
            score = self.comparator.similarity(img_a, img_b)
            matched = score >= self.comparator.match_ratio_threshold
            print(f"[investigate] {date_a} vs {date_b}: similarity={score:.2f} -> {'MATCH' if matched else 'MISMATCH'}")
            if not matched:
                mismatches.append((date_a, date_b, score))

        if mismatches:
            print(f"\n[investigate] {len(mismatches)} mismatching pair(s) found for student {student_index}:")
            for date_a, date_b, score in mismatches:
                print(f"  - {date_a} vs {date_b} (similarity={score:.2f})")
        else:
            print(f"\n[investigate] all signatures for student {student_index} are consistent.")

        return mismatches
