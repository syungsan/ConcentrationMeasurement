from __future__ import annotations

import warnings
from collections import Counter, deque
from pathlib import Path

from .devices import face_device, face_providers, face_context_id

import numpy as np
from .face_registration import padded_detection_image

warnings.filterwarnings(
    "ignore",
    message=r"`estimate` is deprecated.*",
    category=FutureWarning,
    module=r"insightface\.utils\.face_align",
)


def confirm_face_identity(
    matches: list[str | None], min_matches: int, min_match_ratio: float,
) -> tuple[bool, str | None, int, float]:
    """全照合フレームに対する同一登録者の一致数・割合で判定する。"""
    detected = [name for name in matches if name is not None]
    if not detected:
        return False, None, 0, 0.0
    name, count = Counter(detected).most_common(1)[0]
    ratio = count / len(matches) if matches else 0.0
    confirmed = count >= min_matches and ratio >= min_match_ratio
    return confirmed, name, count, ratio


class FaceIdentityMatcher:
    def __init__(
        self,
        db_path: Path,
        *,
        threshold: float,
        inclusion: bool = False,
        exclusion: bool = True,
        device: str = "auto",
        det_size: tuple[int, int] = (640, 640),
    ) -> None:
        from insightface.app import FaceAnalysis
        import onnxruntime as ort

        device = face_device(device)
        if device.startswith("cuda"):
            try:
                import torch
                if hasattr(ort, "preload_dlls"):
                    torch_lib = Path(torch.__file__).resolve().parent / "lib"
                    ort.preload_dlls(directory=str(torch_lib))
            except ImportError:
                pass
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("顔DB照合用のCUDAExecutionProviderが利用できません。")
        providers = face_providers(device)
        ctx_id = face_context_id(device)

        with np.load(db_path, allow_pickle=True) as data:
            self.names = [str(name) for name in data["names"].tolist()]
            self.embs = np.asarray(data["embs"], dtype=np.float32)
            roles = data["roles"] if "roles" in data else np.full(len(self.names), "excludes")
        if self.embs.ndim != 2 or len(self.names) != len(self.embs):
            raise RuntimeError(f"顔DBの形式が不正です: {db_path}")

        # Normalize legacy database roles at the read boundary.
        role_aliases = {"include": "includes", "includes": "includes",
                        "exclude": "excludes", "excludes": "excludes"}
        if roles.shape != (len(self.names),):
            raise ValueError(f"Invalid face roles: {db_path}")
        try:
            roles = [role_aliases[role] for role in roles.tolist()]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Invalid face roles: {db_path}") from exc
        if inclusion and "includes" not in roles:
            raise ValueError("児童が未登録です。faces/includes に採取し、build_face_db.py を実行してください。")
        self.labels = [
            ("includes/" + name if inclusion else None) if role == "includes"
            else (name if exclusion else None)
            for name, role in zip(self.names, roles)
        ]
        norms = np.linalg.norm(self.embs, axis=1, keepdims=True)
        self.embs = self.embs / np.maximum(norms, 1e-12)
        self.threshold = float(threshold)

        self.app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "recognition"],
            providers=providers,
        )
        for model_name, model in self.app.models.items():
            session = getattr(model, "session", None)
            active = session.get_providers() if session is not None else []
            if device.startswith("cuda") and "CUDAExecutionProvider" not in active:
                raise RuntimeError(f"顔認証モデルがCUDAを使用していません: {model_name}")
        self.app.prepare(ctx_id=ctx_id, det_size=det_size)

    def match(self, image: np.ndarray) -> tuple[str | None, float]:
        if image is None or image.size == 0:
            return None, float("-inf")
        # Preserve native pixels while reducing full-body portrait downscaling.
        height, width = image.shape[:2]
        head = image[:min(height, max(width, int(height * 0.55)))]
        detection_image = head
        faces = self.app.get(head)
        if not faces:
            detection_image = image
            faces = self.app.get(image)
        if not faces:
            detection_image = padded_detection_image(head)
            faces = self.app.get(detection_image)
        if not faces:
            return None, float("-inf")
        face = select_person_face(faces, detection_image.shape[1])
        emb = np.asarray(face.normed_embedding, dtype=np.float32)
        scores = self.embs @ emb
        index = int(np.argmax(scores))
        score = float(scores[index])
        return (self.labels[index] if score >= self.threshold else None), score


def select_person_face(faces, image_width):
    """Prefer a large central face over a neighbour at the crop edge."""
    def priority(face):
        x1, y1, x2, y2 = np.asarray(face.bbox, dtype=float)
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        offset = abs((x1 + x2) / 2 - image_width / 2) / max(image_width / 2, 1)
        return area * max(0.0, float(face.det_score)) * max(0.0, 1 - offset) ** 2
    return max(faces, key=priority)


class OnlineFaceIdentityTracker:
    """追跡IDごとの本人確定、児童名保持、除外判定を管理する。"""

    def __init__(
        self,
        matcher: FaceIdentityMatcher,
        *,
        min_matches: int,
        min_match_ratio: float,
        max_frames: int,
        student_hold_frames: int = 8,
    ) -> None:
        self.matcher = matcher
        self.min_matches = int(min_matches)
        self.min_match_ratio = float(min_match_ratio)
        self.max_frames = max(1, int(max_frames))
        self.student_hold_frames = max(0, int(student_hold_frames))
        self.history: dict[int, deque[str | None]] = {}
        self.names: dict[int, str] = {}
        self.misses: dict[int, int] = {}

    def update(self, track_id: int, image: np.ndarray) -> tuple[bool, str | None]:
        history = self.history.setdefault(
            int(track_id), deque(maxlen=self.max_frames)
        )
        matched_name, _score = self.matcher.match(image)
        previous = self.names.get(int(track_id), "")
        if previous.startswith("includes/") and matched_name is None:
            misses = self.misses.get(int(track_id), 0) + 1
            self.misses[int(track_id)] = misses
            if misses <= self.student_hold_frames:
                # Grace period applies to student labels only, never exclusions.
                return True, previous
            history.clear()
        else:
            self.misses[int(track_id)] = 0
        if (self.names.get(int(track_id), "").startswith("includes/")
                and matched_name is not None and matched_name != self.names[int(track_id)]):
            history.clear()
        history.append(matched_name)
        confirmed, name, _count, _ratio = confirm_face_identity(
            list(history), self.min_matches, self.min_match_ratio,
        )
        if confirmed and name is not None:
            self.names[int(track_id)] = name
        elif not confirmed:
            self.names.pop(int(track_id), None)
        return confirmed, self.names.get(int(track_id))

    def student_name(self, track_id: int) -> str | None:
        label = self.names.get(int(track_id), "")
        return label.split("/", 1)[1] if label.startswith("includes/") else None

    def update_person(self, track_id, image):
        confirmed, name = self.update(track_id, image)
        if self.student_name(track_id) is not None:
            return False, None
        return confirmed, name

    def forget(self, track_id: int) -> None:
        self.history.pop(int(track_id), None)
        self.names.pop(int(track_id), None)
        self.misses.pop(int(track_id), None)


def update_face_based_exclusion(
    conn,
    segment_id: int,
    *,
    excluded: bool,
    matched_name: str | None,
) -> None:
    """手動除外を保護しつつ、顔DB由来の判定だけを更新する。"""
    row = conn.execute(
        "SELECT excluded_by FROM excluded_segments WHERE segment_id=?",
        (int(segment_id),),
    ).fetchone()
    if excluded:
        if row is None or row[0] == "face_recognition":
            conn.execute("""
                INSERT INTO excluded_segments(segment_id, reason, excluded_by)
                VALUES(?, ?, 'face_recognition')
                ON CONFLICT(segment_id) DO UPDATE SET
                  reason=excluded.reason,
                  excluded_by=excluded.excluded_by
            """, (int(segment_id), f"face_db:{matched_name or 'unknown'}"))
    elif row is not None and row[0] == "face_recognition":
        conn.execute(
            "DELETE FROM excluded_segments WHERE segment_id=?",
            (int(segment_id),),
        )
