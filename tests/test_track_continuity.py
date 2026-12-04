import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lib.track_continuity import TrackContinuity
from lib.seq_buffer import MultiTrackBuffer
import torch


class TrackContinuityTests(unittest.TestCase):
    def test_id_change_keeps_ready_history(self):
        continuity = TrackContinuity()
        buffers = MultiTrackBuffer("skeleton", 2)
        for now, raw in [(0., 1), (.5, 1), (1., 8), (1.5, 8), (2., 9)]:
            tid = continuity.assign([raw], [[0, 0, 100, 100]], now)[0]
            self.assertEqual(tid, 1)
            buf = buffers.get(tid)
            buf.push(frame_tensor=None, pose_tensor=torch.zeros(17, 3), t=now)
            if now >= .5:
                self.assertTrue(buf.ready())

    def test_long_absence_and_distant_person_start_new_history(self):
        for box, now in [([0, 0, 100, 100], 3.), ([200, 0, 300, 100], .5)]:
            c = TrackContinuity()
            c.assign([1], [[0, 0, 100, 100]], 0.)
            self.assertEqual(c.assign([2], [box], now), [2])

    def test_visible_person_history_cannot_be_borrowed(self):
        c = TrackContinuity()
        box = [0, 0, 100, 100]
        c.assign([1], [box], 0.)
        self.assertEqual(c.assign([1, 2], [box, box], .5), [1, 2])

    def test_ambiguous_matches_start_new_history(self):
        box = [0, 0, 100, 100]
        c = TrackContinuity()
        c.assign([1, 2], [box, box], 0.)
        self.assertEqual(c.assign([3], [box], .5), [3])
        c = TrackContinuity()
        c.assign([1], [box], 0.)
        self.assertEqual(c.assign([2, 3], [box, box], .5), [2, 3])

    def test_empty_detections_and_expired_aliases(self):
        c = TrackContinuity()
        box = [0, 0, 100, 100]
        c.assign([1], [box], 0.)
        c.assign([2], [box], .5)
        self.assertEqual(c.assign([], [], 3.), [])
        self.assertEqual(c.aliases, {})
        self.assertEqual(c.assign([2], [box], 3.5), [2])

    def test_original_and_replacement_reappearing_remain_separate(self):
        c = TrackContinuity()
        box = [0, 0, 100, 100]
        c.assign([1], [box], 0.)
        c.assign([2], [box], .5)
        self.assertEqual(c.assign([2, 1], [box, box], 1.), [2, 1])
