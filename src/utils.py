"""基础几何、IoU、可视化与指标工具函数。"""

from __future__ import annotations

import os
import random
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np


def set_seed(seed: int = 42) -> None:
    """固定随机种子，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def landmarks_to_bbox(landmarks: np.ndarray) -> np.ndarray:
    """根据 (68, 2) 关键点计算外切矩形框 [x1, y1, x2, y2]。"""
    xs = landmarks[:, 0]
    ys = landmarks[:, 1]
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float32)


def compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """计算两个 [x1, y1, x2, y2] 矩形框的 IoU 重叠率。"""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-6 else 0.0


def expand_square_box(
    box: Sequence[float],
    expand_scale: float = 1.5,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    scale_jitter: float = 1.0,
) -> np.ndarray:
    """以输入框为中心生成外扩正方形裁剪框 [x1, y1, x2, y2]。

    Args:
        box: 原始框 [x1, y1, x2, y2]
        expand_scale: 固定外扩倍率（训练和推理保持一致，默认 1.5）
        shift_x: 水平偏移比例（相对框宽，用于模拟双目水平视差）
        shift_y: 垂直偏移比例（相对框高，用于模拟双目垂直视差）
        scale_jitter: 随机缩放系数（用于模拟远近距离缩放差异）
    """
    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    cx = (x1 + x2) * 0.5 + shift_x * w
    cy = (y1 + y2) * 0.5 + shift_y * h
    side = max(w, h) * expand_scale * scale_jitter
    half = side * 0.5
    return np.array([cx - half, cy - half, cx + half, cy + half], dtype=np.float32)


def crop_roi_with_pad(image: np.ndarray, crop_box: Sequence[float], out_size: int = 96) -> np.ndarray:
    """从图像中裁剪 crop_box（越界部分自动补黑边 0），并缩放到 out_size x out_size。"""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in crop_box]
    cw = max(1, x2 - x1)
    ch = max(1, y2 - y1)

    if image.ndim == 2:
        canvas = np.zeros((ch, cw), dtype=image.dtype)
    else:
        canvas = np.zeros((ch, cw, image.shape[2]), dtype=image.dtype)

    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w, x2)
    src_y2 = min(h, y2)

    if src_x2 > src_x1 and src_y2 > src_y1:
        dst_x1 = src_x1 - x1
        dst_y1 = src_y1 - y1
        dst_x2 = dst_x1 + (src_x2 - src_x1)
        dst_y2 = dst_y1 + (src_y2 - src_y1)
        canvas[dst_y1:dst_y2, dst_x1:dst_x2] = image[src_y1:src_y2, src_x1:src_x2]

    return cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def map_landmarks_to_crop(landmarks: np.ndarray, crop_box: Sequence[float]) -> np.ndarray:
    """将原图 68 点坐标转换为裁剪框内的 [0, 1] 相对坐标。"""
    x1, y1, x2, y2 = [float(v) for v in crop_box]
    cw = max(1.0, x2 - x1)
    ch = max(1.0, y2 - y1)
    rel = np.empty_like(landmarks, dtype=np.float32)
    rel[:, 0] = (landmarks[:, 0] - x1) / cw
    rel[:, 1] = (landmarks[:, 1] - y1) / ch
    return rel


def map_landmarks_from_crop(rel_landmarks: np.ndarray, crop_box: Sequence[float]) -> np.ndarray:
    """将裁剪框内的 [0, 1] 相对 68 点坐标还原回原图像素坐标。"""
    x1, y1, x2, y2 = [float(v) for v in crop_box]
    cw = max(1.0, x2 - x1)
    ch = max(1.0, y2 - y1)
    pts = np.empty_like(rel_landmarks, dtype=np.float32)
    pts[:, 0] = rel_landmarks[:, 0] * cw + x1
    pts[:, 1] = rel_landmarks[:, 1] * ch + y1
    return pts


def compute_nme_interocular(pred_pts: np.ndarray, gt_pts: np.ndarray) -> float:
    """计算 68 点标准双眼外眼角归一化平均误差 (Inter-Ocular NME)。

    68 点标准索引：左眼外角 = 36，右眼外角 = 45。
    """
    diff = np.linalg.norm(pred_pts - gt_pts, axis=-1)  # (N, 68)
    interocular = np.linalg.norm(gt_pts[:, 36, :] - gt_pts[:, 45, :], axis=-1)  # (N,)
    interocular = np.maximum(interocular, 1e-4)
    return float(np.mean(np.mean(diff, axis=-1) / interocular))


def draw_debug_result(
    image: np.ndarray,
    rgb_box: Sequence[float] | None = None,
    ir_box: Sequence[float] | None = None,
    landmarks: np.ndarray | None = None,
    label_text: str = "",
) -> np.ndarray:
    """在图像上绘制参考框（蓝）、精修 IR 框（绿）和 68 关键点（红），便于肉眼检查。"""
    if image.ndim == 2:
        vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        vis = image.copy()

    if rgb_box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in rgb_box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 160, 0), 1)

    if ir_box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in ir_box]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 220, 0), 2)

    if landmarks is not None:
        for x, y in landmarks:
            cv2.circle(vis, (int(round(x)), int(round(y))), 1, (0, 0, 255), -1)

    if label_text:
        cv2.putText(vis, label_text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    return vis


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
