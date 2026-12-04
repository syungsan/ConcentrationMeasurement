"""Conservatively retain temporal history across short tracker ID changes."""
from __future__ import annotations


def _iou(a, b):
    area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(
        0., min(a[3], b[3]) - max(a[1], b[1]))
    union = ((a[2] - a[0]) * (a[3] - a[1])
             + (b[2] - b[0]) * (b[3] - b[1]) - area)
    return area / union if union > 0 else 0.


class TrackContinuity:
    def __init__(self, max_gap_sec=2.0, min_iou=0.65):
        self.max_gap_sec = max_gap_sec
        self.min_iou = min_iou
        self.aliases = {}
        self.tracks = {}

    def assign(self, tids, boxes, now):
        self.tracks = {tid: state for tid, state in self.tracks.items()
                       if now - state[1] <= self.max_gap_sec}
        self.aliases = {raw: tid for raw, tid in self.aliases.items() if tid in self.tracks}
        result = [self.aliases.get(int(raw), int(raw)) for raw in tids]
        # A previous raw ID can reappear beside its replacement. Keep one owner.
        for tid in set(result):
            indices = [i for i, value in enumerate(result) if value == tid]
            if len(indices) > 1:
                owner = next((i for i in indices if int(tids[i]) == tid), indices[0])
                for i in indices:
                    if i != owner:
                        result[i] = int(tids[i])
        # Existing IDs always win. Never borrow history from a visible person.
        occupied = {tid for tid in result if tid in self.tracks}
        candidates = {}
        for i, tid in enumerate(result):
            if tid in self.tracks:
                continue
            matches = [old for old, (box, _) in self.tracks.items()
                       if old not in occupied and _iou(boxes[i], box) >= self.min_iou]
            candidates[i] = matches
        for i, matches in candidates.items():
            # Reject ambiguity in either direction (crowds, crossings, duplicates).
            if len(matches) == 1:
                old = matches[0]
                if sum(old in options for options in candidates.values()) == 1:
                    result[i] = old
        for raw, tid, box in zip(tids, result, boxes):
            self.aliases[int(raw)] = tid
            self.tracks[tid] = (tuple(float(v) for v in box), float(now))
        return result
