"""红外双目定位校准器训练/验证数据集。

核心特性：
1. 读取由 scripts/02_make_labels.py 生成的 JSONL 标注文件（每行含 IR 图片路径、bbox、68 点坐标）。
2. 在线动态切图 + 故意平移/缩放模拟双目物理视差，按与真实人脸框的 IoU 自动生成 3 类样本：
   - cls=2 (正样本): 完整有效 IR 人脸，IoU >= pos_iou_min，参与分类 + 68 点回归训练
   - cls=1 (半脸/偏框): 故意切歪，IoU 落在 [part_iou_min, part_iou_max]，只参与分类训练
   - cls=0 (负样本): 自拍手机黑屏图 + 合成电子屏暗块/反光切片 + 纯背景切块，只参与分类训练
3. 内置 IR 专属光照增强（随机 Gamma、局部过曝斑、亮度对比度抖动、轻微高斯噪声、水平翻转+68点镜像）。
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils import (
    compute_iou,
    crop_roi_with_pad,
    expand_square_box,
    landmarks_to_bbox,
    map_landmarks_to_crop,
)

# 68 点标准左右镜像配对索引（水平翻转图像时同步交换左右五官点）
FLIP_68_PAIRS: Tuple[Tuple[int, int], ...] = (
    # 下巴轮廓 0-16
    (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
    # 眉毛 17-26
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
    # 鼻翼 31-35
    (31, 35), (32, 34),
    # 眼睛 36-47
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    # 外唇 48-59
    (48, 54), (49, 53), (50, 52), (59, 55), (58, 56),
    # 内唇 60-67
    (60, 64), (61, 63), (67, 65),
)


def flip_landmarks_horizontal(rel_pts: np.ndarray) -> np.ndarray:
    """对 [0, 1] 相对坐标的 (68, 2) 关键点执行水平镜像。"""
    pts = rel_pts.copy()
    pts[:, 0] = 1.0 - pts[:, 0]
    for i, j in FLIP_68_PAIRS:
        pts[[i, j]] = pts[[j, i]]
    return pts


def apply_ir_photometric_aug(gray: np.ndarray) -> np.ndarray:
    """针对近红外图像的光照与噪声增强（模拟户外逆光、IR 过曝、暗光）。"""
    img = gray.astype(np.float32)

    # 1. 随机 Gamma（模拟红外补光强弱变化）
    if random.random() < 0.6:
        gamma = random.uniform(0.65, 1.55)
        img = np.power(np.clip(img / 255.0, 1e-4, 1.0), gamma) * 255.0

    # 2. 随机亮度与对比度抖动
    if random.random() < 0.6:
        alpha = random.uniform(0.75, 1.30)
        beta = random.uniform(-22.0, 22.0)
        img = img * alpha + beta

    # 3. 随机局部过曝高光斑（模拟近距离 IR LED 反射或强阳光）
    if random.random() < 0.25:
        h, w = img.shape
        cx = random.randint(0, w - 1)
        cy = random.randint(0, h - 1)
        radius = random.uniform(10.0, 28.0)
        yy, xx = np.ogrid[:h, :w]
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        spot = np.exp(-dist2 / (2.0 * radius * radius)) * random.uniform(30.0, 95.0)
        img = img + spot

    # 4. 轻微高斯噪声或轻微模糊
    if random.random() < 0.25:
        sigma = random.uniform(1.5, 6.0)
        img = img + np.random.normal(0.0, sigma, size=img.shape).astype(np.float32)
    elif random.random() < 0.20:
        img = cv2.GaussianBlur(img, (3, 3), 0)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def synthesize_screen_attack_patch(out_size: int = 96) -> np.ndarray:
    """合成手机/平板电子屏在红外镜头下的典型负样本（黑块、微弱反光渐变、边缘杂波）。"""
    mode = random.random()
    if mode < 0.45:
        # 纯暗/低亮黑屏 + 传感器底噪
        base = random.uniform(0.0, 28.0)
        noise = np.random.normal(0.0, random.uniform(1.0, 6.0), (out_size, out_size))
        patch = base + noise
    elif mode < 0.80:
        # 玻璃镜面斜向反光渐变（模拟手机屏幕反光）
        yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32) / out_size
        angle = random.uniform(0.0, np.pi * 2.0)
        grad = np.cos(angle) * xx + np.sin(angle) * yy
        low = random.uniform(0.0, 35.0)
        high = random.uniform(40.0, 140.0)
        patch = low + (high - low) * np.clip(grad, 0.0, 1.0)
        patch += np.random.normal(0.0, 3.0, (out_size, out_size))
    else:
        # 局部亮条/手拿手机边框的突变亮块
        patch = np.full((out_size, out_size), random.uniform(2.0, 25.0), dtype=np.float32)
        if random.random() < 0.5:
            bw = random.randint(8, out_size // 3)
            if random.random() < 0.5:
                patch[:, :bw] = random.uniform(80.0, 220.0)
            else:
                patch[:, -bw:] = random.uniform(80.0, 220.0)
        else:
            bh = random.randint(8, out_size // 3)
            patch[-bh:, :] = random.uniform(80.0, 220.0)
        patch = cv2.GaussianBlur(patch, (5, 5), 0)
    return np.clip(patch, 0.0, 255.0).astype(np.uint8)


class IROnetDataset(Dataset):
    """三分类 + 68 点红外定位校准数据集。"""

    def __init__(
        self,
        manifest_path: str,
        project_root: str,
        neg_custom_dir: Optional[str] = None,
        is_train: bool = True,
        cfg: Optional[Dict] = None,
    ):
        self.project_root = Path(project_root)
        self.is_train = is_train
        self.cfg = cfg or {}

        self.input_size = int(self.cfg.get("input_size", 96))
        self.expand_scale = float(self.cfg.get("expand_scale", 1.5))
        self.pos_shift_x = float(self.cfg.get("pos_shift_x", 0.25))
        self.pos_shift_y = float(self.cfg.get("pos_shift_y", 0.18))
        self.pos_scale_min = float(self.cfg.get("pos_scale_min", 0.82))
        self.pos_scale_max = float(self.cfg.get("pos_scale_max", 1.22))
        self.pos_iou_min = float(self.cfg.get("pos_iou_min", 0.65))
        self.part_iou_min = float(self.cfg.get("part_iou_min", 0.25))
        self.part_iou_max = float(self.cfg.get("part_iou_max", 0.58))
        self.use_synthetic_screen_neg = bool(self.cfg.get("use_synthetic_screen_neg", True))

        probs = self.cfg.get("sample_probs", {"pos": 0.55, "part": 0.15, "neg": 0.30})
        self.p_pos = float(probs.get("pos", 0.55))
        self.p_part = float(probs.get("part", 0.15))

        self.pos_records: List[Dict] = []
        self.neg_paths: List[str] = []

        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                if item.get("cls", 2) == 2 and item.get("landmarks") is not None:
                    self.pos_records.append(item)
                elif item.get("cls") == 0:
                    self.neg_paths.append(item["ir_path"])

        # 加载用户在 data/neg_custom/ 下自拍的手机黑屏与背景图
        if neg_custom_dir:
            neg_dir = Path(neg_custom_dir)
            if not neg_dir.is_absolute():
                neg_dir = self.project_root / neg_dir
            if neg_dir.exists():
                for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
                    for p in neg_dir.rglob(ext):
                        self.neg_paths.append(str(p))

        if not self.pos_records:
            raise RuntimeError(f"标注文件 {manifest_path} 中没有有效正样本（cls=2 且含 68 点）！")

    def __len__(self) -> int:
        # 验证集按固定 3 档（每个正样本对应 pos/part/neg 确定性评估）更稳
        return len(self.pos_records) if self.is_train else len(self.pos_records) * 2

    def _resolve_path(self, rel_or_abs: str) -> str:
        p = Path(rel_or_abs)
        if p.is_absolute():
            return str(p)
        return str(self.project_root / p)

    def _read_gray(self, path: str) -> np.ndarray:
        img = cv2.imread(self._resolve_path(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"无法读取红外图像: {path}")
        return img

    def _sample_pos(self, rec: Dict, deterministic: bool = False) -> Tuple[np.ndarray, int, np.ndarray, float]:
        gray = self._read_gray(rec["ir_path"])
        pts = np.asarray(rec["landmarks"], dtype=np.float32).reshape(68, 2)
        gt_box = np.asarray(rec.get("bbox") or landmarks_to_bbox(pts), dtype=np.float32)

        if deterministic:
            crop_box = expand_square_box(gt_box, expand_scale=self.expand_scale)
        else:
            crop_box = expand_square_box(gt_box, expand_scale=self.expand_scale)
            for _ in range(12):
                sx = random.uniform(-self.pos_shift_x, self.pos_shift_x)
                sy = random.uniform(-self.pos_shift_y, self.pos_shift_y)
                sj = random.uniform(self.pos_scale_min, self.pos_scale_max)
                sim_box = expand_square_box(gt_box, expand_scale=1.0, shift_x=sx, shift_y=sy, scale_jitter=sj)
                if compute_iou(sim_box, gt_box) >= self.pos_iou_min:
                    crop_box = expand_square_box(gt_box, expand_scale=self.expand_scale, shift_x=sx, shift_y=sy, scale_jitter=sj)
                    break

        patch = crop_roi_with_pad(gray, crop_box, out_size=self.input_size)
        rel_pts = map_landmarks_to_crop(pts, crop_box)

        if self.is_train:
            if random.random() < 0.5:
                patch = cv2.flip(patch, 1)
                rel_pts = flip_landmarks_horizontal(rel_pts)
            patch = apply_ir_photometric_aug(patch)

        return patch, 2, rel_pts.reshape(-1), 1.0

    def _sample_part(self, rec: Dict) -> Tuple[np.ndarray, int, np.ndarray, float]:
        """故意大幅偏移切出半脸/严重偏框样本（cls=1，不计算 68 点误差）。"""
        gray = self._read_gray(rec["ir_path"])
        pts = np.asarray(rec["landmarks"], dtype=np.float32).reshape(68, 2)
        gt_box = np.asarray(rec.get("bbox") or landmarks_to_bbox(pts), dtype=np.float32)

        crop_box = None
        for _ in range(20):
            sx = random.choice([-1.0, 1.0]) * random.uniform(0.35, 0.75)
            sy = random.uniform(-0.55, 0.55)
            sj = random.uniform(0.75, 1.35)
            sim_box = expand_square_box(gt_box, expand_scale=1.0, shift_x=sx, shift_y=sy, scale_jitter=sj)
            iou = compute_iou(sim_box, gt_box)
            if self.part_iou_min <= iou <= self.part_iou_max:
                crop_box = expand_square_box(gt_box, expand_scale=self.expand_scale, shift_x=sx, shift_y=sy, scale_jitter=sj)
                break

        if crop_box is None:
            sx = random.choice([-0.55, 0.55])
            crop_box = expand_square_box(gt_box, expand_scale=self.expand_scale, shift_x=sx, shift_y=0.0)

        patch = crop_roi_with_pad(gray, crop_box, out_size=self.input_size)
        if self.is_train:
            if random.random() < 0.5:
                patch = cv2.flip(patch, 1)
            patch = apply_ir_photometric_aug(patch)

        return patch, 1, np.zeros(136, dtype=np.float32), 0.0

    def _sample_neg(self, rec: Dict) -> Tuple[np.ndarray, int, np.ndarray, float]:
        """采样负样本（cls=0）：真实黑屏/背景切片 + 合成电子屏红外黑块 + 远离人脸的背景块。"""
        r = random.random()
        if self.neg_paths and r < 0.55:
            gray = self._read_gray(random.choice(self.neg_paths))
            h, w = gray.shape[:2]
            side = random.randint(max(32, min(h, w) // 2), max(32, min(h, w)))
            x1 = random.randint(0, max(0, w - side))
            y1 = random.randint(0, max(0, h - side))
            patch = crop_roi_with_pad(gray, [x1, y1, x1 + side, y1 + side], out_size=self.input_size)
        elif self.use_synthetic_screen_neg and r < 0.85:
            patch = synthesize_screen_attack_patch(self.input_size)
        else:
            # 从人脸图边缘/远角切背景块（确保与真脸框 IoU < 0.1）
            gray = self._read_gray(rec["ir_path"])
            h, w = gray.shape[:2]
            pts = np.asarray(rec["landmarks"], dtype=np.float32).reshape(68, 2)
            gt_box = np.asarray(rec.get("bbox") or landmarks_to_bbox(pts), dtype=np.float32)
            patch = None
            for _ in range(12):
                side = random.randint(max(24, min(h, w) // 4), max(32, min(h, w) // 2))
                x1 = random.randint(0, max(0, w - side))
                y1 = random.randint(0, max(0, h - side))
                cand = [x1, y1, x1 + side, y1 + side]
                if compute_iou(cand, gt_box) < 0.10:
                    patch = crop_roi_with_pad(gray, cand, out_size=self.input_size)
                    break
            if patch is None:
                patch = synthesize_screen_attack_patch(self.input_size)

        if self.is_train and random.random() < 0.5:
            patch = cv2.flip(patch, 1)
        return patch, 0, np.zeros(136, dtype=np.float32), 0.0

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self.is_train:
            rec = self.pos_records[idx]
            u = random.random()
            if u < self.p_pos:
                patch, cls_id, lmk, has_lmk = self._sample_pos(rec, deterministic=False)
            elif u < self.p_pos + self.p_part:
                patch, cls_id, lmk, has_lmk = self._sample_part(rec)
            else:
                patch, cls_id, lmk, has_lmk = self._sample_neg(rec)
        else:
            # 验证集：前半全测 pos（精确评估 68 点 NME），后半交替测 part 和 neg（评估防屏与偏框拦截）
            n = len(self.pos_records)
            if idx < n:
                patch, cls_id, lmk, has_lmk = self._sample_pos(self.pos_records[idx], deterministic=True)
            else:
                rec = self.pos_records[idx - n]
                if (idx - n) % 2 == 0:
                    patch, cls_id, lmk, has_lmk = self._sample_neg(rec)
                else:
                    patch, cls_id, lmk, has_lmk = self._sample_part(rec)

        # 归一化到 [-1, 1]：(x - 127.5) / 128.0，与 RKNN mean=127.5 / std=128.0 严格对齐
        tensor_img = (patch.astype(np.float32) - 127.5) / 128.0
        tensor_img = torch.from_numpy(tensor_img).unsqueeze(0)  # [1, 96, 96]

        return {
            "image": tensor_img,
            "cls": torch.tensor(cls_id, dtype=torch.long),
            "landmarks": torch.from_numpy(lmk.astype(np.float32)),
            "has_lmk": torch.tensor(has_lmk, dtype=torch.float32),
        }
