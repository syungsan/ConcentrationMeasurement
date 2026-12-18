from __future__ import annotations

import sqlite3
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from lib.face_recognition import (  # noqa: E402
    OnlineFaceIdentityTracker,
    confirm_face_identity,
    update_face_based_exclusion,
    FaceIdentityMatcher,
    select_person_face,
)


class FaceRecognitionTests(unittest.TestCase):
    def make_student_tracker(self, results, hold=2):
        class FakeMatcher:
            def __init__(self):
                self.results = iter(results)

            def match(self, _image):
                return next(self.results), 1.0

        return OnlineFaceIdentityTracker(
            FakeMatcher(), min_matches=2, min_match_ratio=0.5,
            max_frames=4, student_hold_frames=hold,
        )

    def test_student_label_has_bounded_hold_without_excluding_student(self):
        tracker = self.make_student_tracker(['includes/a', 'includes/a', None, None, None])
        for _ in range(4):
            self.assertEqual(tracker.update_person(1, None), (False, None))
        self.assertEqual(tracker.student_name(1), 'a')
        tracker.update_person(1, None)
        self.assertIsNone(tracker.student_name(1))

    def test_conflicting_identity_requires_fresh_confirmation(self):
        tracker = self.make_student_tracker(['includes/a', 'includes/a', 'includes/b', 'includes/b'])
        tracker.update_person(1, None)
        tracker.update_person(1, None)
        tracker.update_person(1, None)
        self.assertIsNone(tracker.student_name(1))
        tracker.update_person(1, None)
        self.assertEqual(tracker.student_name(1), 'b')

    def test_student_reacquires_after_temporary_miss_and_forget_clears_state(self):
        tracker = self.make_student_tracker(['includes/a', 'includes/a', None, 'includes/a'])
        for _ in range(4):
            tracker.update_person(1, None)
        self.assertEqual(tracker.student_name(1), 'a')
        self.assertEqual(tracker.misses[1], 0)
        tracker.forget(1)
        self.assertNotIn(1, tracker.history)
        self.assertNotIn(1, tracker.misses)
        self.assertIsNone(tracker.student_name(1))

    def test_unconfirmed_student_is_not_held(self):
        tracker = self.make_student_tracker(['includes/a', None, None])
        for _ in range(3):
            tracker.update_person(1, None)
            self.assertIsNone(tracker.student_name(1))

    def test_central_face_preferred_over_high_confidence_neighbour(self):
        central = SimpleNamespace(bbox=[80, 20, 120, 60], det_score=.8)
        neighbour = SimpleNamespace(bbox=[0, 20, 45, 65], det_score=.99)
        self.assertIs(select_person_face([neighbour, central], 200), central)

    def test_matcher_retries_preserving_aspect_ratio(self):
        calls = []
        face = SimpleNamespace(bbox=[250, 40, 390, 200], det_score=.9,
                               normed_embedding=np.array([1., 0.]))
        class Detector:
            def get(self, image):
                calls.append(image.copy())
                return [face] if len(calls) == 3 else []

        matcher = FaceIdentityMatcher.__new__(FaceIdentityMatcher)
        matcher.app = Detector()
        matcher.embs = np.array([[1., 0.]])
        matcher.labels = ['includes/a']
        matcher.threshold = .5
        self.assertEqual(matcher.match(np.full((400, 100, 3), 200, np.uint8)), ('includes/a', 1.0))
        self.assertEqual(calls[0].shape, (220, 100, 3))
        self.assertEqual(calls[1].shape, (400, 100, 3))
        y, x = np.where(calls[2][:, :, 0] > 100)
        self.assertAlmostEqual((y.max()-y.min()+1)/(x.max()-x.min()+1), 2.2, delta=.03)

    def test_empty_image_is_unmatched(self):
        matcher = FaceIdentityMatcher.__new__(FaceIdentityMatcher)
        self.assertEqual(matcher.match(np.empty((0, 0, 3))), (None, float('-inf')))

    def test_online_tracker_recovers_after_track_id_switch(self) -> None:
        class FakeMatcher:
            def __init__(self):
                self.results = iter(["teacher", "teacher", None, None, None])

            def match(self, _image):
                return next(self.results), 1.0

        tracker = OnlineFaceIdentityTracker(
            FakeMatcher(), min_matches=2, min_match_ratio=0.5, max_frames=4
        )
        image = object()
        self.assertEqual(tracker.update(1, image), (False, None))
        self.assertEqual(tracker.update(1, image), (True, "teacher"))
        self.assertEqual(tracker.update(1, image), (True, "teacher"))
        self.assertEqual(tracker.update(1, image), (True, "teacher"))
        self.assertEqual(tracker.update(1, image), (False, None))

    def test_requires_count_and_ratio(self) -> None:
        self.assertEqual(
            confirm_face_identity(["teacher", "teacher", None, None], 2, 0.5),
            (True, "teacher", 2, 0.5),
        )
        self.assertFalse(
            confirm_face_identity(["teacher", None, None, None], 2, 0.5)[0]
        )

    def test_manual_exclusion_is_not_overwritten_or_deleted(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.execute("""
            CREATE TABLE excluded_segments(
              segment_id INTEGER PRIMARY KEY,
              reason TEXT NOT NULL,
              excluded_by TEXT
            )
        """)
        conn.execute(
            "INSERT INTO excluded_segments VALUES(1, 'adult', 'rater-a')"
        )
        update_face_based_exclusion(
            conn, 1, excluded=True, matched_name="registered-adult"
        )
        update_face_based_exclusion(conn, 1, excluded=False, matched_name=None)
        self.assertEqual(
            conn.execute(
                "SELECT reason, excluded_by FROM excluded_segments WHERE segment_id=1"
            ).fetchone(),
            ("adult", "rater-a"),
        )
        conn.close()

    def test_automatic_exclusion_can_be_refreshed(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.execute("""
            CREATE TABLE excluded_segments(
              segment_id INTEGER PRIMARY KEY,
              reason TEXT NOT NULL,
              excluded_by TEXT
            )
        """)
        update_face_based_exclusion(conn, 2, excluded=True, matched_name="teacher")
        self.assertEqual(
            conn.execute(
                "SELECT reason FROM excluded_segments WHERE segment_id=2"
            ).fetchone()[0],
            "face_db:teacher",
        )
        update_face_based_exclusion(conn, 2, excluded=False, matched_name=None)
        self.assertIsNone(
            conn.execute(
                "SELECT 1 FROM excluded_segments WHERE segment_id=2"
            ).fetchone()
        )
        conn.close()


if __name__ == "__main__":
    unittest.main()
