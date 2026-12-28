"""步骤 5：使用导出的 ONNX 模型做单张红外图推理演示（无需 PyTorch，仅需 onnxruntime + OpenCV）。

输入：一张红外图像 + 彩色摄像头给出的粗人脸框 [x1, y1, x2, y2]
输出：三分类结果（是否有效红外人脸）+ 精修 irFaceBox + 68 关键点 + 可视化图片

用法示例：
    python scripts/05_infer_demo.py \
        --onnx weights/ir_onet_align.onnx \
        --image data/raw/CASIA_SURF/Data/Val/real_part/.../ir/0001.jpg \
        --rgb-box 10 10 100 100
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import (
    crop_roi_with_pad,
    draw_debug_result,
    ensure_dir,
    expand_square_box,
    landmarks_to_bbox,
    map_landmarks_from_crop,
)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def run_ir_align(
    session: ort.InferenceSession,
    ir_gray: np.ndarray,
    rgb_box: Sequence[float],
    expand_scale: float = 1.5,
    input_size: int = 96,
    valid_thr: float = 0.70,
    max_offset_ratio: float = 0.40,
) -> Tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
    """执行一次红外定位校准推理。

    Returns:
        passed: 是否通过校准（True=有效 IR 人脸，False=拦截如电子屏/偏框/错配）
        probs: 三分类概率 [p_neg, p_part, p_valid]
        ir_box: 精修后的红外人脸框 [x1, y1, x2, y2]
        pts: 还原到 IR 原图坐标的 (68, 2) 关键点
    """
    crop_box = expand_square_box(rgb_box, expand_scale=expand_scale)
    patch = crop_roi_with_pad(ir_gray, crop_box, out_size=input_size)

    inp = ((patch.astype(np.float32) - 127.5) / 128.0)[None, None, :, :]
    cls_logits, rel_lmk = session.run(None, {"input": inp})

    probs = softmax(cls_logits[0])
    rel_pts = rel_lmk[0].reshape(68, 2)
    pts = map_landmarks_from_crop(rel_pts, crop_box)
    ir_box = landmarks_to_bbox(pts)

    # 门槛 1：有效人脸置信度（拦掉手机/平板黑屏与半脸）
    if float(probs[2]) < valid_thr:
        return False, probs, ir_box, pts

    # 门槛 2：中心偏移合理性校验（防止多人同框时串框）
    rgb_cx = (rgb_box[0] + rgb_box[2]) * 0.5
    rgb_cy = (rgb_box[1] + rgb_box[3]) * 0.5
    rgb_w = max(1.0, rgb_box[2] - rgb_box[0])
    rgb_h = max(1.0, rgb_box[3] - rgb_box[1])

    ir_cx = (ir_box[0] + ir_box[2]) * 0.5
    ir_cy = (ir_box[1] + ir_box[3]) * 0.5
    dx_ratio = abs(ir_cx - rgb_cx) / rgb_w
    dy_ratio = abs(ir_cy - rgb_cy) / rgb_h
    if dx_ratio > max_offset_ratio or dy_ratio > max_offset_ratio:
        return False, probs, ir_box, pts

    return True, probs, ir_box, pts


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX 单图红外定位校准推理演示")
    parser.add_argument("--onnx", type=str, default="weights/ir_onet_align.onnx")
    parser.add_argument("--image", type=str, required=True, help="红外图像路径")
    parser.add_argument("--rgb-box", type=float, nargs=4, default=None, help="模拟 RGB 人脸框: x1 y1 x2 y2（省略则取整图中心 70%）")
    parser.add_argument("--output", type=str, default="outputs/infer_vis.jpg")
    args = parser.parse_args()

    ir_gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if ir_gray is None:
        raise FileNotFoundError(f"无法读取图像: {args.image}")

    h, w = ir_gray.shape[:2]
    if args.rgb_box is None:
        rgb_box = [w * 0.15, h * 0.15, w * 0.85, h * 0.85]
    else:
        rgb_box = args.rgb_box

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    passed, probs, ir_box, pts = run_ir_align(sess, ir_gray, rgb_box)

    print(f"Passed: {passed}")
    print(f"Probs [neg, part, valid]: {[round(float(p), 4) for p in probs]}")
    print(f"Refined irFaceBox: {[round(float(v), 2) for v in ir_box]}")

    vis = draw_debug_result(
        ir_gray,
        rgb_box=rgb_box,
        ir_box=ir_box if passed else None,
        landmarks=pts if passed else None,
        label_text=f"{'PASS' if passed else 'REJECT'} p={probs[2]:.2f}",
    )
    out_path = Path(args.output)
    ensure_dir(str(out_path.parent))
    cv2.imwrite(str(out_path), vis)
    print(f"可视化结果已保存到: {out_path}")


if __name__ == "__main__":
    main()
