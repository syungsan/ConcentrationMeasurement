# scripts/07_train.py
from __future__ import annotations

import time
SCRIPT_STARTED_AT = time.perf_counter()

import argparse
import csv
import json
import math
import random
import sqlite3
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from lib.devices import resolve_device
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF

from lib.image_roi import image_model_crop
from lib.pose_norm import normalize_pose_kpts
from lib.model_defs import Cfg, Regressor, SituationClassifier, Agg, situation_cfg  # ★分離import
from lib.training_options import (build_optimizer, build_scheduler, freeze_batchnorm_stats,
                                  balanced_class_weights, concentration_loss, selection_value)
from lib.situation import SITUATIONS, situation_one_hot
from lib.research_schema import eligible_for_training, get_metadata


# -------------------------
# Repo root helper
# -------------------------
def find_repo_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(6):
        if (p / "config.yaml").exists():
            return p
        p = p.parent
    return start.resolve()


def load_yaml_cfg(repo_root: Path) -> dict:
    import yaml
    return yaml.safe_load((repo_root / "config.yaml").read_text(encoding="utf-8"))


def rpath(base: Path, p: str) -> Path:
    return (base / Path(p)).resolve()


def write_csv_dicts(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_figure(fig: plt.Figure, path: Path, *, dpi: int = 160) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    fig.savefig(path.with_suffix(".svg"))


def write_line_plot(
        path: Path,
        rows: List[Dict[str, object]],
        series: List[Tuple[str, str]],
        *,
        title: str,
        y_label: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 6))
    plotted = False
    for key, label in series:
        xs: List[float] = []
        ys: List[float] = []
        for row in rows:
            try:
                x = float(row["epoch"])
                y = float(row[key])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                xs.append(x)
                ys.append(y)
        if xs:
            ax.plot(xs, ys, marker="o", linewidth=2, label=label)
            plotted = True
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(y_label)
    if plotted:
        ax.legend(loc="best")
    else:
        message = (
            "Validation disabled for all-data training"
            if rows and all(row.get("no_validation") for row in rows)
            else "No finite metric values available"
        )
        ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center")
    fig.tight_layout()
    save_figure(fig, path, dpi=160)
    plt.close(fig)


def write_training_artifacts(
        report_dir: Path,
        concentration_history: Dict[str, List[Dict[str, object]]],
        situation_history: Dict[str, List[Dict[str, object]]],
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        report_dir / "history.json",
        {
            "concentration": concentration_history,
            "situation": situation_history,
        },
    )
    for mode, rows in concentration_history.items():
        write_csv_dicts(report_dir / f"concentration_{mode}_history.csv", rows)
        write_line_plot(
            report_dir / f"concentration_{mode}_loss.png",
            rows,
            [("train_loss", "train_loss"), ("val_mse", "val_mse")],
            title=f"Concentration Loss ({mode})",
            y_label="loss",
        )
        write_line_plot(
            report_dir / f"concentration_{mode}_error.png",
            rows,
            [("val_rmse", "val_rmse"), ("val_mae", "val_mae")],
            title=f"Validation Error ({mode})",
            y_label="score error",
        )
        write_line_plot(
            report_dir / f"concentration_{mode}_ordered_metrics.png",
            rows,
            [("val_qwk", "val_qwk"), ("val_spearman", "val_spearman"), ("val_r2", "val_r2")],
            title=f"Validation Ordered Metrics ({mode})",
            y_label="metric",
        )
    for mode, rows in situation_history.items():
        write_csv_dicts(report_dir / f"situation_{mode}_history.csv", rows)
        write_line_plot(
            report_dir / f"situation_{mode}_loss.png",
            rows,
            [("train_loss", "train_loss"), ("val_loss", "val_loss")],
            title=f"Situation Loss ({mode})",
            y_label="loss",
        )
        write_line_plot(
            report_dir / f"situation_{mode}_accuracy.png",
            rows,
            [("val_accuracy", "val_accuracy")],
            title=f"Situation Accuracy ({mode})",
            y_label="accuracy",
        )


# -------------------------
# Helpers
# -------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def snapshot_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    # cpu() alone shares storage with CPU parameters and BatchNorm buffers.
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def validate_unique_databases(db_paths: List[Path]) -> None:
    seen: Dict[Path, int] = {}
    for index, db_path in enumerate(db_paths):
        canonical = db_path.resolve()
        if canonical in seen:
            raise ValueError(
                f"Duplicate training database at positions {seen[canonical] + 1} and {index + 1}: "
                f"{canonical}. List each DB once; duplicates can leak identical windows "
                "between training and validation."
            )
        seen[canonical] = index


def build_split_manifest(cfg: Cfg, train_items, val_items) -> dict:
    return {
        "split_unit": cfg.split_unit,
        "seed": cfg.seed,
        "val_ratio": cfg.val_ratio,
        "no_validation": cfg.no_validation,
        "checkpoint_selection": "final_epoch" if cfg.no_validation else cfg.selection_metric,
        "include_pilot_post": cfg.include_pilot_post,
        "db_paths": [str(path.resolve()) for path in cfg.db_paths],
        "train_items": [list(item) for item in train_items],
        "val_items": [list(item) for item in val_items],
        "dataset_counts": [
            {"data_root": str(root), "db_path": str(cfg.db_paths[index]),
             "train": sum(db_i == index for db_i, _ in train_items),
             "validation": sum(db_i == index for db_i, _ in val_items)}
            for index, root in enumerate(cfg.data_roots)
        ],
    }


def print_training_data_summary(cfg: Cfg, train_items, val_items, *, stage: str, epochs: int) -> None:
    train_counts = Counter(db_i for db_i, _ in train_items)
    val_counts = Counter(db_i for db_i, _ in val_items)
    n_train, n_val = len(train_items), len(val_items)
    print(f"\n=== 学習開始前のデータ件数: {stage} / {cfg.mode} ===")
    print("1件 = 1人の1時間区間（segment）。フレーム数とは別の件数です。")
    for index, root in enumerate(cfg.data_roots):
        tr, va = train_counts[index], val_counts[index]
        print(f"  {root.name}: 採用={tr + va:,}件 / 学習={tr:,}件 / 検証={va:,}件")
    print(f"合計: 採用={n_train + n_val:,}件 / 学習={n_train:,}件 / 検証={n_val:,}件")
    print(f"時系列: 1件につきT={cfg.T}フレーム / 選択方法={cfg.sample_strategy}")
    if cfg.mode in ("image", "fusion"):
        print(f"画像入力: {'常時グレースケール（3チャンネル）' if cfg.grayscale else 'RGB'} / ROI={cfg.image_roi}")
    if cfg.augmentation != "none":
        print("Data Augmentation: 有効（読み込み時にランダム変換）")
        print("保存データの追加: 0件。変換済みデータを別サンプルとして追加する方式ではありません。")
        print(f"1epochの学習件数: {n_train:,}件 → {n_train:,}件（件数倍率1倍）")
        print("同じ区間を再び読み込むと変換を再抽選します。異なる変換の総数は固定ではありません。")
    else:
        print("Data Augmentation: 無効 / 保存データの追加: 0件")
        print(f"1epochの学習件数: {n_train:,}件（件数倍率1倍）")
    print(f"この段階の予定: {epochs}epoch × {n_train:,}件 = 延べ{epochs * n_train:,}件の学習入力")
    if cfg.no_validation:
        print("検証なし: 全対象データで指定epochまで学習し、最終epochを保存します。", flush=True)
    else:
        print(f"検証: 各epoch {n_val:,}件 / Data Augmentationなし", flush=True)


def choose_T_indices(n: int, T: int, strategy: str, is_train: bool) -> List[int]:
    if n <= 0:
        raise ValueError("n must be > 0")
    if n >= T:
        if strategy == "random" and is_train:
            start = random.randint(0, n - T)
            return list(range(start, start + T))
        idxs = np.linspace(0, n - 1, T).round().astype(int).tolist()
        return idxs
    return list(range(n)) + [n - 1] * (T - n)


def agg_scores(scores: List[float], how: Agg) -> float:
    arr = np.array(scores, dtype=np.float32)
    if how == "median":
        return float(np.median(arr))
    return float(np.mean(arr))


def _norm_path_str(p: str) -> str:
    return str(p).replace("\\", "/").strip()


def resolve_asset_path(p: str, *, dataset_root: Path, db_path: Path) -> Optional[Path]:
    if not p:
        return None

    s = _norm_path_str(p)
    pp = Path(s)

    candidates: List[Path] = []

    if pp.is_absolute():
        candidates.append(pp)

    candidates.append((dataset_root / pp).resolve())

    candidates.append((db_path.parent / pp).resolve())
    candidates.append((db_path.parent.parent / pp).resolve())

    if "data/assets/" in s:
        s2 = s.replace("data/assets/", "assets/")
        candidates.append((dataset_root / s2).resolve())

    if s.startswith("data/"):
        s2 = s.replace("data/", "", 1)
        candidates.append((dataset_root / s2).resolve())

    name = pp.name
    if name:
        candidates.append((dataset_root / "assets" / "crops" / name).resolve())
        candidates.append((dataset_root / "assets" / "poses" / name).resolve())

    for c in candidates:
        try:
            if c.exists():
                return c
        except Exception:
            pass
    return None


def horizontal_flip_pose_sequence(poses: np.ndarray) -> np.ndarray:
    """Mirror normalized COCO-17 poses [T,K,D], including confidence swaps."""
    if poses.ndim != 3 or poses.shape[1] != 17 or poses.shape[2] < 2:
        raise ValueError("Horizontal flip requires COCO-17 poses [T,17,D>=2]")
    # nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles
    order = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    mirrored = poses[:, order, :].copy()
    mirrored[:, :, 0] *= -1.0  # normalization centers x around zero
    return mirrored


# -------------------------
# SQLite multi-db Dataset
# -------------------------
class MultiSQLiteSegmentDataset(Dataset):
    """
    1 sample = (db_index, segment_id)

    - crop_path / pose_path の解決を強くする
    - 欠損アセットが混ざっても DataLoader を落とさずにスキップ（リサンプル）する
    """
    def __init__(self, cfg: Cfg, items: List[Tuple[int, int]], is_train: bool):
        self.cfg = cfg
        self.items = items
        self.is_train = is_train
        self.augment = is_train and cfg.augmentation != "none"

        aug = []
        if not self.augment or cfg.augmentation == "mild":
            aug += [
                transforms.Resize(cfg.img_size + 32),
                transforms.CenterCrop(cfg.img_size),
            ]
        self.img_tf = transforms.Compose(
            aug + [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
            ]
        )

        # Sample once per segment: no artificial frame-to-frame flicker.
        self.color_jitter = transforms.ColorJitter(
            brightness=0.1 if cfg.augmentation == "mild" else 0.25,
            contrast=0.1 if cfg.augmentation == "mild" else 0.25,
            saturation=0.0 if cfg.grayscale or cfg.augmentation == "mild" else 0.35,
            hue=0.0 if cfg.grayscale or cfg.augmentation == "mild" else 0.03,
        )
        if self.augment and cfg.mode in ("skeleton", "fusion") and cfg.K != 17:
            raise ValueError("Training horizontal flip requires COCO-17 keypoints")
        self._conns: Dict[int, sqlite3.Connection] = {}

    def _get_conn(self, db_i: int) -> sqlite3.Connection:
        if db_i not in self._conns:
            c = sqlite3.connect(str(self.cfg.db_paths[db_i]))
            c.execute("PRAGMA foreign_keys = ON;")
            self._conns[db_i] = c
        return self._conns[db_i]

    def __len__(self):
        return len(self.items)

    def close(self):
        for connection in self._conns.values():
            connection.close()
        self._conns.clear()

    def _resolve_path(self, db_i: int, p: str) -> Path:
        dataset_root = self.cfg.data_roots[db_i]
        db_path = self.cfg.db_paths[db_i]
        rp = resolve_asset_path(p, dataset_root=dataset_root, db_path=db_path)
        if rp is None:
            raise FileNotFoundError(f"Missing asset: {p}")
        return rp

    def _load_pose(self, db_i: int, pose_path: str) -> np.ndarray:
        K = self.cfg.K
        D = self.cfg.pose_dim
        out = np.zeros((K, D), dtype=np.float32)

        if not pose_path:
            return out

        try:
            p = self._resolve_path(db_i, pose_path)
        except FileNotFoundError:
            return out

        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            kpts = j.get("keypoints", None)
            if not kpts:
                return out
            arr = np.array(kpts, dtype=np.float32)
            kk = min(K, arr.shape[0])
            dd = min(D, arr.shape[1]) if arr.ndim == 2 else 0
            if arr.ndim == 2 and dd > 0:
                out[:kk, :dd] = arr[:kk, :dd]
        except Exception:
            return out

        # ★ normalize (train/infer一致)
        try:
            out = normalize_pose_kpts(out, conf_thr=0.2)
        except Exception:
            out[:, :2] = 0.0
        return out

    def _load_label(self, cur: sqlite3.Cursor, seg_id: int) -> Optional[float]:
        if self.cfg.label_source == "consensus":
            row = cur.execute(
                "SELECT mean_score FROM label_consensus WHERE segment_id=?",
                (int(seg_id),),
            ).fetchone()
            return float(row[0]) if row and row[0] is not None else None
        qmarks = ",".join(["?"] * len(self.cfg.raters))
        rows = cur.execute(
            f"SELECT score FROM labels WHERE segment_id=? AND rater IN ({qmarks})",
            [int(seg_id)] + self.cfg.raters
        ).fetchall()
        if not rows:
            return None
        scores = [float(r[0]) for r in rows if r and r[0] is not None]
        if not scores:
            return None
        return agg_scores(scores, self.cfg.agg)

    def _load_frames_and_poses(self, db_i: int, seg_id: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, float]:
        conn = self._get_conn(db_i)
        cur = conn.cursor()

        y = self._load_label(cur, seg_id)
        if y is None:
            raise RuntimeError(f"segment {seg_id} has no label for raters={self.cfg.raters}")

        situation_row = cur.execute(
            "SELECT w.situation FROM segments s JOIN windows w ON w.id=s.window_id WHERE s.id=?",
            (int(seg_id),)
        ).fetchone()
        if not situation_row or not situation_row[0]:
            raise RuntimeError(f"segment {seg_id} has no situation")
        situation = situation_one_hot(str(situation_row[0]))

        rows = cur.execute(
            "SELECT t, crop_path, pose_path FROM segment_frames WHERE segment_id=? ORDER BY t",
            (int(seg_id),)
        ).fetchall()
        if not rows:
            raise RuntimeError(f"segment {seg_id} has no segment_frames")

        idxs = choose_T_indices(len(rows), self.cfg.T, self.cfg.sample_strategy, self.is_train)

        frames = None
        poses = None
        flip = self.augment and self.cfg.augmentation != "mild" and random.random() < 0.5
        jitter_params = None
        grayscale = False
        if self.augment and self.cfg.mode in ("image", "fusion"):
            jitter = self.color_jitter
            jitter_params = transforms.ColorJitter.get_params(
                jitter.brightness, jitter.contrast, jitter.saturation, jitter.hue
            )
            grayscale = self.cfg.augmentation != "mild" and not self.cfg.grayscale and random.random() < 0.25

        if self.cfg.mode in ("image", "fusion"):
            imgs: List[torch.Tensor] = []
            crop_fractions = None
            for i in idxs:
                _t, crop_path, _pose_path = rows[i]
                p = self._resolve_path(db_i, crop_path)
                im = Image.open(p).convert("RGB")
                im = Image.fromarray(image_model_crop(np.asarray(im), self.cfg.image_roi))
                if self.cfg.grayscale:
                    im = TF.rgb_to_grayscale(im, num_output_channels=3)
                if flip:
                    im = TF.hflip(im)
                if self.augment and self.cfg.augmentation != "mild":
                    if crop_fractions is None:
                        top, left, height, width = transforms.RandomResizedCrop.get_params(
                            im, scale=(0.8, 1.0), ratio=(0.75, 4.0 / 3.0)
                        )
                        crop_fractions = (top / im.height, left / im.width,
                                          height / im.height, width / im.width)
                    # Track crops can change size; keep relative geometry fixed
                    # throughout the sequence instead of inventing camera motion.
                    top_f, left_f, height_f, width_f = crop_fractions
                    top = min(im.height - 1, round(top_f * im.height))
                    left = min(im.width - 1, round(left_f * im.width))
                    height = max(1, min(im.height - top, round(height_f * im.height)))
                    width = max(1, min(im.width - left, round(width_f * im.width)))
                    im = TF.resized_crop(im, top, left, height, width,
                                         [self.cfg.img_size, self.cfg.img_size], antialias=True)
                if jitter_params is not None:
                    order, brightness, contrast, saturation, hue = jitter_params
                    adjustments = (
                        (TF.adjust_brightness, brightness),
                        (TF.adjust_contrast, contrast),
                        (TF.adjust_saturation, saturation),
                        (TF.adjust_hue, hue),
                    )
                    for op in order:
                        adjust, factor = adjustments[int(op)]
                        if factor is not None:
                            im = adjust(im, factor)
                if grayscale:
                    im = TF.rgb_to_grayscale(im, num_output_channels=3)
                imgs.append(self.img_tf(im))
            frames = torch.stack(imgs, dim=0)  # [T,3,H,W]

        if self.cfg.mode in ("skeleton", "fusion"):
            ps: List[np.ndarray] = []
            for i in idxs:
                _t, _crop_path, pose_path = rows[i]
                ps.append(self._load_pose(db_i, pose_path))
            pose_sequence = np.stack(ps, axis=0)
            if flip:
                pose_sequence = horizontal_flip_pose_sequence(pose_sequence)
            poses = torch.from_numpy(pose_sequence)  # [T,K,3]

        return frames, poses, situation, float(y)

    def __getitem__(self, idx: int):
        for _ in range(10):
            db_i, seg_id = self.items[idx]
            try:
                frames, poses, situation, y = self._load_frames_and_poses(int(db_i), int(seg_id))
                return frames, poses, situation, torch.tensor(y, dtype=torch.float32)
            except FileNotFoundError:
                if not self.is_train:
                    # Evaluation must preserve item identity and sample counts.
                    raise
                idx = random.randint(0, len(self.items) - 1)
                continue

        raise FileNotFoundError("Too many missing assets. Please fix DB paths or assets layout.")


def collate_fn(batch):
    frames_list, poses_list, situation_list, y_list = zip(*batch)

    frames = None
    if frames_list[0] is not None:
        frames = torch.stack(frames_list, dim=0)  # [B,T,3,H,W]

    poses = None
    if poses_list[0] is not None:
        poses = torch.stack(poses_list, dim=0)  # [B,T,K,3]

    situations = torch.stack(situation_list, dim=0)  # [B,3]
    y = torch.stack(y_list, dim=0)  # [B]
    return frames, poses, situations, y


# -------------------------
# Train / Eval
# -------------------------
@torch.no_grad()
def evaluate(
        model: nn.Module, loader: DataLoader, device: str,
        situation_model: Optional[SituationClassifier] = None,
) -> Dict[str, float]:
    model.eval()
    preds, ys = [], []
    for frames, poses, situations, y in loader:
        if frames is not None:
            frames = frames.to(device)
        if poses is not None:
            poses = poses.to(device)
        situations = situations.to(device)
        if situation_model is not None:
            situation_logits = situation_model(frames, poses)
            situations = torch.softmax(situation_logits, dim=-1).nan_to_num(
                nan=1.0 / max(1, len(SITUATIONS)),
                posinf=1.0 / max(1, len(SITUATIONS)),
                neginf=0.0,
            )
        y = y.to(device)
        yhat = model(frames, poses, situations)
        preds.append(yhat.detach().cpu())
        ys.append(y.detach().cpu())
    pred = torch.cat(preds)
    y = torch.cat(ys)
    finite_mask = torch.isfinite(pred) & torch.isfinite(y)
    nonfinite_pred = int((~torch.isfinite(pred)).sum().item())
    nonfinite_target = int((~torch.isfinite(y)).sum().item())
    if not bool(finite_mask.all()):
        pred = pred[finite_mask]
        y = y[finite_mask]
    if pred.numel() == 0:
        return {
            "mse": float("nan"), "rmse": float("nan"), "mae": float("nan"),
            "r2": float("nan"), "spearman": float("nan"), "qwk": float("nan"),
            "exact_accuracy": float("nan"), "within_one_accuracy": float("nan"),
            "nonfinite_pred": nonfinite_pred, "nonfinite_target": nonfinite_target,
        }
    mse = F.mse_loss(pred, y).item()
    mae = F.l1_loss(pred, y).item()
    rmse = math.sqrt(mse)

    y_mean = y.mean()
    ss_tot = ((y - y_mean) ** 2).sum().clamp_min(1e-8)
    ss_res = ((y - pred) ** 2).sum()
    r2 = (1.0 - ss_res / ss_tot).item()
    pred_np = pred.numpy()
    y_np = y.numpy()
    spearman = _spearman(y_np, pred_np)
    qwk = _quadratic_weighted_kappa(
        np.clip(np.rint(y_np), 1, 7).astype(int),
        np.clip(np.rint(pred_np), 1, 7).astype(int),
    )
    return {
        "mse": mse, "rmse": rmse, "mae": mae, "r2": r2,
        "spearman": spearman, "qwk": qwk,
        "exact_accuracy": (pred.round().clamp(1, 7) == y.round().clamp(1, 7)).float().mean().item(),
        "within_one_accuracy": ((pred.round().clamp(1, 7) - y.round().clamp(1, 7)).abs() <= 1).float().mean().item(),
        "nonfinite_pred": nonfinite_pred, "nonfinite_target": nonfinite_target,
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[order[j]] == values[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + j - 1) / 2.0 + 1.0
        i = j
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ar, br = _rankdata(a), _rankdata(b)
    if np.std(ar) == 0 or np.std(br) == 0:
        return 0.0
    return float(np.corrcoef(ar, br)[0, 1])


def _quadratic_weighted_kappa(a: np.ndarray, b: np.ndarray) -> float:
    n_class = 7
    observed = np.zeros((n_class, n_class), dtype=np.float64)
    for x, yv in zip(a, b):
        if not np.isfinite(x) or not np.isfinite(yv):
            continue
        xi = int(x)
        yi = int(yv)
        if not (1 <= xi <= n_class and 1 <= yi <= n_class):
            continue
        observed[xi - 1, yi - 1] += 1
    if observed.sum() == 0:
        return float("nan")
    hist_a = observed.sum(axis=1)
    hist_b = observed.sum(axis=0)
    expected = np.outer(hist_a, hist_b) / observed.sum()
    indices = np.arange(n_class)
    weights = ((indices[:, None] - indices[None, :]) / (n_class - 1)) ** 2
    denominator = float((weights * expected).sum())
    return 1.0 - float((weights * observed).sum()) / denominator if denominator else 0.0


def fetch_items_window_split(cfg: Cfg) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    validate_unique_databases(cfg.db_paths)
    set_seed(cfg.seed)

    grouped_items: Dict[str, List[Tuple[int, int]]] = {}

    for db_i, db_path in enumerate(cfg.db_paths):
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        registered = int(cur.execute("SELECT COUNT(*) FROM segments").fetchone()[0])
        print(f"[dataset] {cfg.data_roots[db_i].name}: DB登録={registered:,}区間", flush=True)
        has_excluded_segments = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='excluded_segments'"
        ).fetchone() is not None
        exclusion_filter = """
            AND NOT EXISTS (
                SELECT 1 FROM excluded_segments es
                WHERE es.segment_id=s.id
            )
        """ if has_excluded_segments else ""

        metadata = get_metadata(conn)
        if not cfg.no_validation and cfg.split_unit in {"school", "session"} and metadata is None:
            raise RuntimeError(
                f"{db_path}: research metadata is required for split_unit={cfg.split_unit}; "
                "run 05_configure_research_dataset.py"
            )
        if metadata is not None and not eligible_for_training(metadata, cfg.include_pilot_post):
            print(
                f"[exclude] {db_path}: role={metadata['study_role']} "
                f"phase={metadata['intervention_phase']}"
            )
            conn.close()
            continue

        if cfg.label_source == "consensus":
            filters = ["w.situation IN (?, ?, ?)", "c.rater_count >= ?"]
            params: list[object] = list(SITUATIONS) + [cfg.min_raters]
            if cfg.max_label_std is not None:
                filters.append("c.score_std <= ?")
                params.append(cfg.max_label_std)
            rows = cur.execute(f"""
                SELECT s.id, w.video_id, w.t_start, w.t_end
                FROM segments s
                JOIN windows w ON w.id = s.window_id
                JOIN segment_frames sf ON sf.segment_id = s.id
                JOIN label_consensus c ON c.segment_id = s.id
                WHERE {' AND '.join(filters)} {exclusion_filter}
                GROUP BY s.id
                ORDER BY w.video_id, w.t_start, s.track_id
            """, params).fetchall()
        else:
            qmarks = ",".join(["?"] * len(cfg.raters))
            rows = cur.execute(f"""
                SELECT s.id, w.video_id, w.t_start, w.t_end
                FROM segments s
                JOIN windows w ON w.id = s.window_id
                JOIN segment_frames sf ON sf.segment_id = s.id
                JOIN labels l ON l.segment_id = s.id AND l.rater IN ({qmarks})
                WHERE w.situation IN (?, ?, ?) {exclusion_filter}
                GROUP BY s.id
                ORDER BY w.video_id, w.t_start, s.track_id
            """, cfg.raters + list(SITUATIONS)).fetchall()

        conn.close()

        for seg_id, video_id, t0, t1 in rows:
            if cfg.no_validation:
                group = f"dataset:{db_i}"
            elif cfg.split_unit == "window":
                group = f"window:{db_i}:{int(video_id)}:{float(t0):.6f}:{float(t1):.6f}"
            elif cfg.split_unit == "dataset":
                group = f"dataset:{db_i}"
            elif cfg.split_unit == "session":
                group = f"session:{metadata['school_id']}:{metadata['session_id']}"  # type: ignore[index]
            else:
                group = f"school:{metadata['school_id']}"  # type: ignore[index]
            grouped_items.setdefault(group, []).append((db_i, int(seg_id)))

    groups = sorted(grouped_items)
    if cfg.no_validation:
        items = [item for group in groups for item in grouped_items[group]]
        if not items:
            raise RuntimeError("No eligible training data")
        print("Validation disabled: all eligible segments are used for training; holdout groups are ignored", flush=True)
        return items, []
    if len(groups) < 2:
        raise RuntimeError(
            f"split_unit={cfg.split_unit} produced {len(groups)} group(s); at least 2 are required"
        )
    holdout = set(cfg.holdout_groups or [])
    if holdout:
        unknown = holdout - set(groups)
        if unknown:
            raise RuntimeError(f"unknown holdout groups: {sorted(unknown)}; available={groups}")
        val_groups = holdout
    else:
        random.shuffle(groups)
        n_val = max(1, int(round(len(groups) * cfg.val_ratio)))
        n_val = min(n_val, len(groups) - 1)
        val_groups = set(groups[:n_val])

    tr_items = [item for group, items in grouped_items.items() if group not in val_groups for item in items]
    va_items = [item for group, items in grouped_items.items() if group in val_groups for item in items]
    print(f"split_unit={cfg.split_unit} train_groups={sorted(set(groups)-val_groups)}")
    print(f"split_unit={cfg.split_unit} val_groups={sorted(val_groups)}")

    return tr_items, va_items


def labels_for_items(cfg: Cfg, items) -> List[float]:
    """Read labels once per database rather than issuing one query per segment."""
    lookup = {}
    for db_i in sorted({db_i for db_i, _ in items}):
        connection = sqlite3.connect(str(cfg.db_paths[db_i]))
        try:
            if cfg.label_source == "consensus":
                rows = connection.execute("SELECT segment_id, mean_score FROM label_consensus").fetchall()
                for segment_id, score in rows:
                    if score is not None:
                        lookup[(db_i, int(segment_id))] = float(score)
            else:
                placeholders = ",".join("?" for _ in cfg.raters)
                rows = connection.execute(f"SELECT segment_id, score FROM labels WHERE rater IN ({placeholders})", cfg.raters).fetchall()
                scores = {}
                for segment_id, score in rows:
                    if score is not None:
                        scores.setdefault(int(segment_id), []).append(float(score))
                for segment_id, values in scores.items():
                    lookup[(db_i, segment_id)] = agg_scores(values, cfg.agg)
        finally:
            connection.close()
    return [lookup[item] for item in items]


def train_one(
        cfg: Cfg,
        situation_state: Optional[Dict[str, torch.Tensor]] = None,
        split_manifest_path: Optional[Path] = None,
) -> Tuple[Optional[float], Dict[str, torch.Tensor], List[Dict[str, object]]]:
    set_seed(cfg.seed)

    tr_items, va_items = fetch_items_window_split(cfg)
    if split_manifest_path is not None:
        write_json(split_manifest_path, build_split_manifest(cfg, tr_items, va_items))
    if len(tr_items) == 0 or (not cfg.no_validation and len(va_items) == 0):
        raise RuntimeError(f"Not enough data. train={len(tr_items)} val={len(va_items)}")
    print_training_data_summary(cfg, tr_items, va_items, stage="集中度モデル", epochs=cfg.epochs)

    ds_tr = MultiSQLiteSegmentDataset(cfg, tr_items, is_train=True)
    ds_va = MultiSQLiteSegmentDataset(cfg, va_items, is_train=False)

    dl_tr = DataLoader(
        ds_tr,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.device.startswith("cuda"),
        collate_fn=collate_fn,
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )
    dl_va = DataLoader(
        ds_va,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=cfg.device.startswith("cuda"),
        collate_fn=collate_fn,
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )

    model = Regressor(cfg).to(cfg.device)
    situation_model: Optional[SituationClassifier] = None
    if situation_state is not None and cfg.use_situation_feature:
        situation_model = SituationClassifier(cfg).to(cfg.device)
        situation_model.load_state_dict(situation_state, strict=True)
        situation_model.eval()
        for parameter in situation_model.parameters():
            parameter.requires_grad_(False)
    opt = build_optimizer(model, cfg)
    scheduler = None if cfg.no_validation else build_scheduler(opt, cfg)
    labels = labels_for_items(cfg, tr_items)
    if any(label is None for label in labels):
        raise RuntimeError("training label missing")
    weights, counts = balanced_class_weights(labels)
    class_weights = weights.to(cfg.device) if cfg.class_balance else None
    majority = int(counts.argmax().item()) + 1
    val_labels = torch.tensor(labels_for_items(cfg, va_items))
    baseline = float((val_labels.round() == majority).float().mean()) if len(va_items) else None
    print(f"Training class counts={counts.long().tolist()} majority={majority}; validation constant baseline={baseline}")
    print(f"pose_features={cfg.pose_features} temporal_pool={cfg.temporal_pool} selection={cfg.selection_metric} "
          f"balance={cfg.class_balance} ordered={cfg.ordered_ordinal} scheduler={cfg.lr_schedule}")
    # Do not carry live SQLite connections into spawned DataLoader workers.
    for dataset in (ds_tr, ds_va):
        for connection in dataset._conns.values():
            connection.close()
        dataset._conns.clear()
    best_selection = float("inf")
    stale_epochs = 0

    best_mse = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, object]] = []

    for ep in range(1, cfg.epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        freeze_batchnorm_stats(model, cfg.freeze_batchnorm)
        total = 0.0
        n = 0
        skipped_train_batches = 0
        train_nonfinite_pred = 0
        train_nonfinite_loss = 0
        train_nonfinite_grad = 0

        for batch_index, (frames, poses, situations, y) in enumerate(dl_tr, 1):
            if batch_index == 1 or batch_index % 25 == 0 or batch_index == len(dl_tr):
                print(f"[concentration:{cfg.mode}] epoch {ep}/{cfg.epochs} batch {batch_index}/{len(dl_tr)} elapsed={time.monotonic()-epoch_started:.0f}s", flush=True)
            if frames is not None:
                frames = frames.to(cfg.device, non_blocking=True)
            if poses is not None:
                poses = poses.to(cfg.device, non_blocking=True)
            situations = situations.to(cfg.device, non_blocking=True)
            y = y.to(cfg.device, non_blocking=True)

            if situation_model is not None:
                with torch.no_grad():
                    predicted_situations = torch.softmax(
                        situation_model(frames, poses), dim=-1
                    ).nan_to_num(
                        nan=1.0 / max(1, len(SITUATIONS)),
                        posinf=1.0 / max(1, len(SITUATIONS)),
                        neginf=0.0,
                    )
                keep_truth = (
                    torch.rand(len(y), 1, device=cfg.device)
                    < cfg.situation_teacher_forcing
                )
                situations = torch.where(
                    keep_truth, situations, predicted_situations
                )

            opt.zero_grad(set_to_none=True)
            if cfg.objective == "ordinal":
                logits = model.forward_ordinal_logits(frames, poses, situations)
                yhat = 1.0 + torch.sigmoid(logits).sum(dim=-1)
                if not torch.isfinite(logits).all() or not torch.isfinite(yhat).all():
                    skipped_train_batches += 1
                    train_nonfinite_pred += int((~torch.isfinite(yhat)).sum().item())
                    continue
                loss = concentration_loss(logits, yhat, y, cfg, class_weights)
            else:
                yhat = model(frames, poses, situations)
                if not torch.isfinite(yhat).all():
                    skipped_train_batches += 1
                    train_nonfinite_pred += int((~torch.isfinite(yhat)).sum().item())
                    continue
                loss = concentration_loss(None, yhat, y, cfg, class_weights)
            if not torch.isfinite(loss):
                skipped_train_batches += 1
                train_nonfinite_loss += int(y.size(0))
                continue
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                skipped_train_batches += 1
                train_nonfinite_grad += int(y.size(0))
                continue
            opt.step()

            total += loss.item() * y.size(0)
            n += y.size(0)

        tr_mse = total / n if n > 0 else float("nan")
        # Validation reflects autonomous operation: only predicted situation
        # probabilities are supplied when a classifier is available.
        if not cfg.no_validation:
            print(f"[concentration:{cfg.mode}] epoch {ep}: validation started ({len(dl_va)} batches)", flush=True)
        if cfg.no_validation:
            if n == 0 or not math.isfinite(tr_mse):
                raise RuntimeError("No finite concentration training updates; final model was not saved")
            history.append({"epoch": ep, "mode": cfg.mode, "objective": cfg.objective,
                            "train_loss": tr_mse, "train_samples": n,
                            "train_skipped_batches": skipped_train_batches,
                            "lr": opt.param_groups[0]["lr"], "no_validation": True,
                            "checkpoint_selection": "final_epoch"})
            best_state = snapshot_state(model)
            best_mse = None
            print(f"[{cfg.mode}] epoch {ep}/{cfg.epochs} train_loss={tr_mse:.4f}; validation disabled; retaining final epoch", flush=True)
            continue
        va = evaluate(model, dl_va, cfg.device, situation_model)
        history.append({
            "epoch": ep,
            "mode": cfg.mode,
            "objective": cfg.objective,
            "train_loss": tr_mse,
            "train_samples": n,
            "train_skipped_batches": skipped_train_batches,
            "train_nonfinite_pred": train_nonfinite_pred,
            "train_nonfinite_loss": train_nonfinite_loss,
            "train_nonfinite_grad": train_nonfinite_grad,
            "val_mse": va["mse"],
            "val_rmse": va["rmse"],
            "val_mae": va["mae"],
            "val_r2": va["r2"],
            "val_spearman": va["spearman"],
            "val_qwk": va["qwk"],
            "val_exact_accuracy": va["exact_accuracy"],
            "val_within_one_accuracy": va["within_one_accuracy"],
            "val_constant_baseline": baseline,
            "lr": opt.param_groups[0]["lr"],
            "selection_metric": cfg.selection_metric,
            "val_nonfinite_pred": va.get("nonfinite_pred", 0),
            "val_nonfinite_target": va.get("nonfinite_target", 0),
        })

        print(
            f"[{cfg.mode}] ep{ep:03d} train_mse={tr_mse:.4f} "
            f"val_rmse={va['rmse']:.4f} val_mae={va['mae']:.4f} "
            f"val_exact={va['exact_accuracy']:.4f} val_r2={va['r2']:.4f} val_rho={va['spearman']:.4f} val_qwk={va['qwk']:.4f} "
            f"val_nonfinite_pred={va.get('nonfinite_pred', 0)} "
            f"train_skipped={skipped_train_batches}"
        )

        if not math.isfinite(va["mse"]):
            if best_state is not None:
                model.load_state_dict(best_state, strict=True)
            print(
                f"[WARN] {cfg.mode} ep{ep:03d}: validation became non-finite; "
                "restored best weights and stopped this run."
            )
            break

        criterion = selection_value(va, cfg.selection_metric)
        if not math.isfinite(criterion):
            raise RuntimeError(f"non-finite selection metric: {cfg.selection_metric}")
        if scheduler is not None:
            scheduler.step(criterion)
        if criterion < best_selection:
            best_selection = criterion
            best_mse = va["mse"]
            best_state = snapshot_state(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
        if cfg.early_stopping_patience > 0 and stale_epochs >= cfg.early_stopping_patience:
            print(f"Early stopping: {stale_epochs} epochs without {cfg.selection_metric} improvement")
            break

    assert best_state is not None
    ds_tr.close()
    ds_va.close()
    return best_mse, best_state, history


@torch.no_grad()
def evaluate_situation(
        model: SituationClassifier, loader: DataLoader, device: str,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    skipped = 0
    nonfinite_logits = 0
    for frames, poses, situations, _y in loader:
        if frames is not None:
            frames = frames.to(device)
        if poses is not None:
            poses = poses.to(device)
        target = situations.argmax(dim=1).to(device)
        logits = model(frames, poses)
        finite_rows = torch.isfinite(logits).all(dim=1)
        nonfinite_logits += int((~finite_rows).sum().item())
        if not bool(finite_rows.all()):
            logits = logits[finite_rows]
            target = target[finite_rows]
        if target.numel() == 0:
            skipped += 1
            continue
        loss = F.cross_entropy(logits, target, reduction="sum")
        if not torch.isfinite(loss):
            skipped += 1
            nonfinite_logits += int(target.numel())
            continue
        total_loss += loss.item()
        correct += int((logits.argmax(dim=1) == target).sum().item())
        total += int(target.numel())
    return {
        "loss": total_loss / total if total > 0 else float("nan"),
        "accuracy": correct / total if total > 0 else float("nan"),
        "nonfinite_logits": nonfinite_logits,
        "skipped_batches": skipped,
    }


def train_situation_one(
        cfg: Cfg, epochs: int,
) -> Tuple[Dict[str, float], Dict[str, torch.Tensor], List[Dict[str, object]]]:
    cfg = situation_cfg(cfg)
    set_seed(cfg.seed)
    tr_items, va_items = fetch_items_window_split(cfg)
    print(f"Situation settings: pose={cfg.pose_features}, pool={cfg.temporal_pool}, backbone_lr_scale={cfg.backbone_lr_scale}, freeze_bn={cfg.freeze_batchnorm}, augmentation={cfg.augmentation}", flush=True)
    print_training_data_summary(cfg, tr_items, va_items, stage="シチュエーション分類モデル", epochs=epochs)
    ds_tr = MultiSQLiteSegmentDataset(cfg, tr_items, is_train=True)
    ds_va = MultiSQLiteSegmentDataset(cfg, va_items, is_train=False)
    dl_tr = DataLoader(
        ds_tr, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=cfg.device.startswith("cuda"), collate_fn=collate_fn,
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )
    dl_va = DataLoader(
        ds_va, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.device.startswith("cuda"), collate_fn=collate_fn,
        persistent_workers=(cfg.num_workers > 0),
        prefetch_factor=2 if cfg.num_workers > 0 else None,
    )
    model = SituationClassifier(cfg).to(cfg.device)
    optimizer = build_optimizer(model, cfg)
    scheduler = None if cfg.no_validation else build_scheduler(optimizer, cfg)
    stale_epochs = 0
    best_loss = float("inf")
    best_metrics: Dict[str, float] = {}
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, object]] = []
    for epoch in range(1, epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        freeze_batchnorm_stats(model, cfg.freeze_batchnorm)
        skipped_train_batches = 0
        train_nonfinite_inputs = 0
        train_nonfinite_logits = 0
        train_nonfinite_loss = 0
        train_nonfinite_grad = 0
        training_total, training_count = 0.0, 0
        for batch_index, (frames, poses, situations, _y) in enumerate(dl_tr, 1):
            if batch_index == 1 or batch_index % 25 == 0 or batch_index == len(dl_tr):
                print(f"[situation:{cfg.mode}] epoch {epoch}/{epochs} batch {batch_index}/{len(dl_tr)} elapsed={time.monotonic()-epoch_started:.0f}s", flush=True)
            if frames is not None:
                frames = frames.to(cfg.device, non_blocking=True)
            if poses is not None:
                poses = poses.to(cfg.device, non_blocking=True)
            # Reject invalid inputs before the forward pass can change BatchNorm statistics.
            if any(tensor is not None and not torch.isfinite(tensor).all()
                   for tensor in (frames, poses, situations)):
                train_nonfinite_inputs += 1
                skipped_train_batches += 1
                continue
            target = situations.argmax(dim=1).to(cfg.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(frames, poses)
            if not torch.isfinite(logits).all():
                train_nonfinite_logits += int((~torch.isfinite(logits).all(dim=1)).sum().item())
                skipped_train_batches += 1
                continue
            loss = F.cross_entropy(logits, target)
            if not torch.isfinite(loss):
                skipped_train_batches += 1
                train_nonfinite_loss += 1
                continue
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                train_nonfinite_grad += 1
                skipped_train_batches += 1
                continue
            optimizer.step()
            training_total += float(loss.detach()) * target.numel()
            training_count += target.numel()
        train_stats = {
            "train_samples": training_count,
            "train_skipped_batches": skipped_train_batches,
            "train_nonfinite_input_batches": train_nonfinite_inputs,
            "train_nonfinite_logits": train_nonfinite_logits,
            "train_nonfinite_loss_batches": train_nonfinite_loss,
            "train_nonfinite_grad_batches": train_nonfinite_grad,
        }
        if skipped_train_batches:
            print(f"[situation:{cfg.mode}] epoch {epoch} numerical diagnostics: {train_stats}", flush=True)
        if cfg.no_validation:
            if not training_count:
                raise RuntimeError("No finite situation training updates; final model was not saved")
            best_state = snapshot_state(model)
            best_metrics = {"validation_enabled": False, "train_loss": training_total / training_count}
            history.append({"epoch": epoch, "mode": cfg.mode, "train_loss": best_metrics["train_loss"],
                            **train_stats, "no_validation": True,
                            "lr": optimizer.param_groups[0]["lr"], "checkpoint_selection": "final_epoch"})
            print(f"[situation:{cfg.mode}] epoch {epoch}/{epochs} train_loss={best_metrics['train_loss']:.4f}; validation disabled; retaining final epoch", flush=True)
            continue
        print(f"[situation:{cfg.mode}] epoch {epoch}: validation started ({len(dl_va)} batches)", flush=True)
        metrics = evaluate_situation(model, dl_va, cfg.device)
        history.append({
            "epoch": epoch,
            "mode": cfg.mode,
            "val_loss": metrics["loss"],
            "lr": optimizer.param_groups[0]["lr"],
            "val_accuracy": metrics["accuracy"],
            "val_nonfinite_logits": metrics.get("nonfinite_logits", 0),
            "val_skipped_batches": metrics.get("skipped_batches", 0),
            **train_stats,
        })
        print(
            f"[situation:{cfg.mode}] ep{epoch:03d} "
            f"val_loss={metrics['loss']:.4f} val_acc={metrics['accuracy']:.4f} "
            f"val_nonfinite_logits={metrics.get('nonfinite_logits', 0)} "
            f"train_nonfinite_logits={train_nonfinite_logits} train_skipped={skipped_train_batches}"
        )
        if not training_count or not math.isfinite(metrics["loss"]):
            if best_state is not None:
                print(f"[WARN] Situation epoch {epoch} had no valid training updates or validation loss; "
                      "stopping with the best earlier checkpoint.", flush=True)
            break
        if scheduler is not None and math.isfinite(metrics["loss"]):
            scheduler.step(metrics["loss"])
        if math.isfinite(metrics["loss"]) and metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            best_metrics = metrics
            best_state = snapshot_state(model)
            stale_epochs = 0
        else:
            stale_epochs += 1
        if cfg.early_stopping_patience > 0 and stale_epochs >= cfg.early_stopping_patience:
            print("Early stopping situation classifier")
            break
    if best_state is None:
        raise RuntimeError(
            "Situation classifier has no checkpoint with valid training updates and finite validation loss. "
            "Check the situation numerical diagnostics and validation counters."
        )
    ds_tr.close()
    ds_va.close()
    return best_metrics, best_state, history


# -------------------------
# CLI
# -------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_roots",
        type=str,
        required=True,
        help="授業データrootをカンマ区切りで複数指定 例: datasets/lesson_001,datasets/lesson_002,datasets/lesson_003"
    )
    ap.add_argument(
        "--db_paths", type=str, default="",
        help="data_rootsに対応するDBをカンマ区切りで直接指定（マージ後DB用）",
    )
    ap.add_argument(
        "--raters",
        type=str,
        default="",
        help="ラベラー名をカンマ区切りで複数指定 例: teacherA,teacherB"
    )
    ap.add_argument("--agg", type=str, default="mean", choices=["mean", "median"])
    ap.add_argument("--label_source", type=str, default="individual", choices=["individual", "consensus"],
                    help="individual=評価者別labels / consensus=マージ後の平均ラベル")

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--temporal", type=str, default="gru", choices=["gru", "transformer"])
    ap.add_argument("--mode", type=str, default="fusion", choices=["image", "skeleton", "fusion"])
    ap.add_argument("--no_validation", "--no-validation", action="store_true",
                    help="Use all eligible data; save final epoch, disable validation-based scheduling/early stopping.")
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--objective", choices=["ordinal", "regression"], default="ordinal")
    ap.add_argument(
        "--split_unit", choices=["school", "session", "dataset", "window"],
        default="window",
        help="Validation grouping. Use school for external-generalization development.",
    )
    ap.add_argument(
        "--holdout_groups", default="",
        help="Exact group IDs to reserve, e.g. school:SCHOOL_B,school:SCHOOL_C",
    )
    ap.add_argument(
        "--include_pilot_post", action="store_true",
        help="Allow development-role pilot_post datasets in training/validation.",
    )
    ap.add_argument("--min_raters", type=int, default=2)
    ap.add_argument("--max_label_std", type=float)
    ap.add_argument(
        "--situation_epochs", type=int, default=10,
        help="Epochs for the automatic situation classifier; 0 disables it.",
    )
    ap.add_argument(
        "--situation_teacher_forcing", type=float, default=0.5,
        help="Fraction of concentration batches using true situation labels.",
    )
    situation_feature_group = ap.add_mutually_exclusive_group()
    situation_feature_group.add_argument(
        "--use-situation-feature", "--use_situation_feature",
        dest="use_situation_feature", action="store_true",
        help="Feed situation probabilities into the concentration model (default).",
    )
    situation_feature_group.add_argument(
        "--no-situation-feature", "--no_situation_feature",
        dest="use_situation_feature", action="store_false",
        help="Keep situation classification artifacts, but exclude it from concentration prediction.",
    )
    ap.set_defaults(use_situation_feature=True)

    ap.add_argument("--sample_strategy", type=str, default="uniform", choices=["uniform", "random"])
    ap.add_argument("--augmentation", choices=["standard", "mild", "none"], default="standard",
                    help="none disables image/pose augmentation for controlled comparisons.")
    ap.add_argument("--grayscale", action="store_true",
                    help="Always use grayscale images in training/evaluation/inference; "
                         "can be combined with --augmentation standard.")
    ap.add_argument("--situation_patience", type=int, default=None,
                    help="Override situation early-stopping patience independently; 0 disables it.")
    ap.add_argument("--situation_profile", choices=["shared", "legacy"], default="shared",
                    help="legacy isolates situation classifier from concentration model optimization changes.")
    ap.add_argument("--pose_features", choices=["raw", "motion"], default="raw")
    ap.add_argument("--temporal_pool", choices=["last", "mean"], default="last")
    ap.add_argument("--ordered_ordinal", action="store_true")
    ap.add_argument("--backbone_lr_scale", type=float, default=1.0)
    ap.add_argument("--freeze_batchnorm", action="store_true")
    ap.add_argument("--lr_schedule", choices=["none", "plateau"], default="none")
    ap.add_argument("--early_stopping_patience", type=int, default=0)
    ap.add_argument("--selection_metric", choices=["mse", "mae", "exact_accuracy", "qwk"], default="mse")
    ap.add_argument("--class_balance", action="store_true")
    ap.add_argument("--score_loss_weight", type=float, default=0.0)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--image_roi", type=str, default="", choices=["", "upper_body", "full_body"])
    ap.add_argument(
        "--fusion_image_scale", type=float, default=0.25,
        help="Fusion時のRGB特徴の重み。skeleton中心なら0.1〜0.35推奨。",
    )
    ap.add_argument("--T", type=int, default=0, help="0なら configから自動推定（window_sec*sample_fps）")

    ap.add_argument("--save_name", type=str, default="best_allmodes.pt")
    ap.add_argument(
        "--report_dir",
        type=str,
        default="",
        help="Directory for training history CSV/JSON/PNG/SVG outputs. Default: <save_name stem>_training_report",
    )
    ap.add_argument("--device", default="auto", help="auto, mps, cuda, cuda:0, cpu")
    return ap.parse_args()


def main():
    args = parse_args()
    if not 0.0 <= args.situation_teacher_forcing <= 1.0:
        raise ValueError("situation_teacher_forcing must be between 0 and 1")

    if args.backbone_lr_scale <= 0 or args.score_loss_weight < 0 or args.early_stopping_patience < 0:
        raise ValueError("invalid learning controls: scale > 0, weight/patience >= 0 required")
    if args.pose_features == "motion" and args.sample_strategy != "uniform":
        raise ValueError("motion features require uniform sampling for comparable frame displacements")
    if args.situation_patience is not None and args.situation_patience < 0:
        raise ValueError("situation_patience must be nonnegative")
    if args.epochs < 1 or args.situation_epochs < 0:
        raise ValueError("epochs must be positive; situation_epochs must be nonnegative")
    if args.no_validation:
        print("No validation: saving final epochs; selection_metric, plateau scheduler and early stopping are disabled", flush=True)
    file_here = Path(__file__).resolve()
    repo_root = find_repo_root(file_here.parent)
    ycfg = load_yaml_cfg(repo_root)

    data_roots = [Path(s).resolve() for s in args.data_roots.split(",") if s.strip()]
    if not data_roots:
        raise RuntimeError("no data_roots")

    if args.db_paths.strip():
        db_paths = [Path(s.strip()).resolve() for s in args.db_paths.split(",") if s.strip()]
        if len(db_paths) != len(data_roots):
            raise RuntimeError("db_paths must have the same number of entries as data_roots")
    else:
        db_paths = [rpath(dr, ycfg["paths"]["db_path"]) for dr in data_roots]
    for p in db_paths:
        if not p.exists():
            raise FileNotFoundError(f"DB not found: {p}")

    # T 自動推定: window_sec * sample_fps
    sample_fps = float(ycfg["sampling"]["sample_fps"])
    window_sec = float(ycfg["segments"]["window_sec"])
    T_default = max(1, int(round(sample_fps * window_sec)))
    T = args.T if args.T > 0 else T_default
    image_roi = args.image_roi or str(ycfg.get("sampling", {}).get("image_roi", "upper_body"))

    raters = [s.strip() for s in args.raters.split(",") if s.strip()]
    if args.label_source == "individual" and not raters:
        raise RuntimeError("no raters")

    base = Cfg(
        data_roots=data_roots,
        db_paths=db_paths,
        raters=raters,
        agg=args.agg,  # type: ignore[arg-type]
        label_source=args.label_source,  # type: ignore[arg-type]
        objective=args.objective,
        split_unit=args.split_unit,
        holdout_groups=[s.strip() for s in args.holdout_groups.split(",") if s.strip()],
        include_pilot_post=args.include_pilot_post,
        min_raters=args.min_raters,
        max_label_std=args.max_label_std,
        situation_teacher_forcing=args.situation_teacher_forcing,
        use_situation_feature=args.use_situation_feature,
        mode=args.mode,  # type: ignore[arg-type]
        temporal=args.temporal,  # type: ignore[arg-type]
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=resolve_device(args.device),
        num_workers=args.num_workers,
        sample_strategy=args.sample_strategy,  # type: ignore[arg-type]
        augmentation=args.augmentation,
        grayscale=args.grayscale,
        situation_config=({"pose_features": "raw", "temporal_pool": "last",
                           "backbone_lr_scale": 1.0, "freeze_batchnorm": False,
                           "lr_schedule": "none", "early_stopping_patience": 0,
                           "augmentation": "none"} if args.situation_profile == "legacy" else None),
        pose_features=args.pose_features,
        temporal_pool=args.temporal_pool,
        ordered_ordinal=args.ordered_ordinal,
        backbone_lr_scale=args.backbone_lr_scale,
        freeze_batchnorm=args.freeze_batchnorm,
        lr_schedule=args.lr_schedule,
        early_stopping_patience=args.early_stopping_patience,
        selection_metric=args.selection_metric,
        class_balance=args.class_balance,
        score_loss_weight=args.score_loss_weight,
        img_size=args.img_size,
        image_roi=image_roi,  # type: ignore[arg-type]
        fusion_image_scale=args.fusion_image_scale,
        T=T,
        val_ratio=args.val_ratio,
        no_validation=args.no_validation,
    )

    if args.situation_patience is not None:
        base = replace(base, situation_config={**(base.situation_config or {}),
                                              "early_stopping_patience": args.situation_patience})
    results: Dict[str, Optional[float]] = {}
    states: Dict[str, Dict[str, torch.Tensor]] = {}
    situation_results: Dict[str, Dict[str, float]] = {}
    situation_states: Dict[str, Dict[str, torch.Tensor]] = {}
    concentration_history: Dict[str, List[Dict[str, object]]] = {}
    situation_history: Dict[str, List[Dict[str, object]]] = {}
    split_manifests: Dict[str, dict] = {}
    out = repo_root / args.save_name
    report_dir = (
        Path(args.report_dir).resolve()
        if args.report_dir.strip()
        else out.with_name(f"{out.stem}_training_report")
    )

    # --mode が指定されていればそれだけ、指定がなければ3モード全部
    modes_to_run = [args.mode] if args.mode else ["image", "skeleton", "fusion"]

    for m in modes_to_run:
        cfg = replace(base, mode=m)
        if args.situation_epochs > 0:
            sit_metrics, sit_state, sit_history = train_situation_one(cfg, args.situation_epochs)
            situation_results[m] = sit_metrics
            situation_states[m] = sit_state
            situation_history[m] = sit_history
        best, state, history = train_one(
            cfg, situation_state=situation_states.get(m),
            split_manifest_path=report_dir / f"{m}_split_manifest.json",
        )
        split_manifests[m] = json.loads(
            (report_dir / f"{m}_split_manifest.json").read_text(encoding="utf-8")
        )
        results[m] = best
        states[m] = state
        concentration_history[m] = history
        print(f"FINAL[{m}] epoch={len(history)} (no validation)" if cfg.no_validation else f"BEST[{m}] mse={best:.6f}")

    write_training_artifacts(report_dir, concentration_history, situation_history)
    print("training report:", report_dir)

    # 保存する state_dict は「最後に回した mode」のもの
    # （単体実行ならその mode、全実行なら fusion を優先して保存、無ければ最後）
    if "fusion" in states:
        save_state = states["fusion"]
        save_mode = "fusion"
    else:
        save_mode = modes_to_run[-1]
        save_state = states[save_mode]

    # 07_train.py の保存直前
    cfg_dict = dict(base.__dict__)
    cfg_dict["data_roots"] = [str(p) for p in cfg_dict["data_roots"]]
    cfg_dict["db_paths"]   = [str(p) for p in cfg_dict["db_paths"]]

    torch.save(
        {
            "cfg": cfg_dict,
            "results": results,
            "mode": save_mode,
            "state_dict": save_state,
            "situation_results": situation_results,
            "situation_state_dicts": situation_states,
            "training_history": concentration_history,
            "situation_history": situation_history,
            "training_report_dir": str(report_dir),
            "training_split_manifests": split_manifests,
            "situation_labels": list(SITUATIONS),
            "feature_schema": "image_pose_situation_v5",
        },
        out
    )
    print("saved:", out)
    print("DONE:", results)


if __name__ == "__main__":
    try:
        main()
        from lib.completion_sound import play_completion_sound
        play_completion_sound()
    finally:
        elapsed = time.perf_counter() - SCRIPT_STARTED_AT
        hours, remainder = divmod(elapsed, 3600)
        minutes, seconds = divmod(remainder, 60)
        print(f"所要時間: {int(hours):02d}:{int(minutes):02d}:{seconds:05.2f} ({elapsed:.2f}秒)")

# common command

# 評価者が1名だけの場合
# python scripts/07_train.py --data_roots datasets/{your_folder},(any_datasets) --label_source individual --raters {raters_name} --mode (skeleton or fusion) --save_name models/{your_model_name}.pt --temporal transformer --fusion_image_scale 0.5

# 評価者が複数人でデータベースをマージする場合
# python scripts/tools/merge_rater_databases.py --base-db datasets/{your_folder}/db/dataset.sqlite --inputs returned_dbs/{your_filename1}.sqlite returned_dbs/{your_filename2}.sqlite --output merged/{your_filename}_merged.sqlite --overwrite
# python scripts/07_train.py --data_roots datasets/{your_folder1},datasets/{your_folder2} --label_source (individual or consensus) --raters {raters} --mode {skeleton or fusion} --save_name models/{your_model_name}.pt --temporal transformer --lr 1e-4 (--include_pilot_post) --fusion_image_scale 0.5
