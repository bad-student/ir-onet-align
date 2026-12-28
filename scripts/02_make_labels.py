"""步骤 2：自动给 CASIA-SURF 红外真人图像生成 68 关键点标注（train.jsonl / val.jsonl）。

核心流程：
1. 读取 CASIA_SURF 官方 p1 协议中的 Train / Dev 真人样本（label == 0），映射到对应的 ir 图像。
2. 先对红外灰度图做轻度 CLAHE 对比度增强（提升暗光红外图的检测稳定性），再用 face-alignment
   自动预测 68 个五官点坐标并算出外切框 bbox。
3. 自动过滤检测失败或 68 点越界严重的脏样本，写出 JSONL 标注文件，并导出预览图供人工抽检。

用法示例（推荐在带 GPU 的机器上运行）：
    python scripts/02_make_labels.py --device cuda --stride 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import draw_debug_result, ensure_dir, landmarks_to_bbox


def load_live_ir_paths(protocol_file: Path, casia_parent: Path, stride: int = 1, max_samples: int = 0) -> List[Path]:
    paths: List[Path] = []
    with open(protocol_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            if int(parts[1]) != 0:  # 只要 live 真人脸做 68 点打标
                continue
            rel_ir = parts[0].replace("/color/", "/ir/")
            ir_path = casia_parent / rel_ir
            if ir_path.exists():
                paths.append(ir_path)

    if stride > 1:
        paths = paths[::stride]
    if max_samples > 0:
        paths = paths[:max_samples]
    return paths


def enhance_ir_for_labeling(gray: np.ndarray, pad_ratio: float = 0.4) -> Tuple[np.ndarray, int, int]:
    """用 CLAHE 轻度增强红外图对比度，并在四周临时补边。

    CASIA-SURF 的 IR 图本身是紧贴人脸的特写图（约 110~220px），直接送检测器容易漏检；
    四周临时补边后再检测，拿到 68 点后减回 (pad_x, pad_y) 即可大幅提升检出率。
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enh = clahe.apply(gray)
    h, w = enh.shape[:2]
    pad_x = int(round(w * pad_ratio))
    pad_y = int(round(h * pad_ratio))
    padded = cv2.copyMakeBorder(enh, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
    return cv2.cvtColor(padded, cv2.COLOR_GRAY2RGB), pad_x, pad_y


def is_valid_landmarks(pts: np.ndarray, img_w: int, img_h: int, min_face_px: float = 28.0) -> bool:
    if pts.shape != (68, 2) or not np.isfinite(pts).all():
        return False
    box = landmarks_to_bbox(pts)
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    if bw < min_face_px or bh < min_face_px:
        return False
    # 允许极少数边缘点轻微越界，但不能大面积出图
    in_bounds = (
        (pts[:, 0] >= -0.05 * img_w)
        & (pts[:, 0] <= 1.05 * img_w)
        & (pts[:, 1] >= -0.05 * img_h)
        & (pts[:, 1] <= 1.05 * img_h)
    )
    if float(in_bounds.mean()) < 0.90:
        return False
    return True


def run_split(
    fa,
    ir_paths: List[Path],
    out_jsonl: Path,
    preview_dir: Optional[Path] = None,
    max_preview: int = 30,
) -> Tuple[int, int]:
    try:
        from tqdm import tqdm
        iterator = tqdm(ir_paths, desc=f"Labeling {out_jsonl.name}")
    except ImportError:
        iterator = ir_paths

    ensure_dir(str(out_jsonl.parent))
    if preview_dir is not None:
        ensure_dir(str(preview_dir))

    ok_cnt = 0
    fail_cnt = 0
    preview_cnt = 0

    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for ir_path in iterator:
            gray = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                fail_cnt += 1
                continue

            h, w = gray.shape[:2]
            rgb_enh, pad_x, pad_y = enhance_ir_for_labeling(gray)

            try:
                preds = fa.get_landmarks(rgb_enh)
            except Exception:
                preds = None

            if not preds:
                fail_cnt += 1
                continue

            # 若检出多张脸，选 68 点外切框面积最大的一张（还原掉临时补边偏移）
            best_pts = None
            best_area = -1.0
            for p in preds:
                p = np.asarray(p, dtype=np.float32)
                p[:, 0] -= pad_x
                p[:, 1] -= pad_y
                if not is_valid_landmarks(p, w, h):
                    continue
                b = landmarks_to_bbox(p)
                area = float((b[2] - b[0]) * (b[3] - b[1]))
                if area > best_area:
                    best_area = area
                    best_pts = p

            if best_pts is None:
                fail_cnt += 1
                continue

            bbox = landmarks_to_bbox(best_pts)
            try:
                rel_path = str(ir_path.relative_to(PROJECT_ROOT))
            except ValueError:
                rel_path = str(ir_path)

            rec: Dict = {
                "ir_path": rel_path,
                "cls": 2,
                "width": w,
                "height": h,
                "bbox": [round(float(v), 2) for v in bbox.tolist()],
                "landmarks": [[round(float(x), 2), round(float(y), 2)] for x, y in best_pts.tolist()],
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            ok_cnt += 1

            if preview_dir is not None and preview_cnt < max_preview:
                vis = draw_debug_result(gray, ir_box=bbox, landmarks=best_pts, label_text="auto-68")
                cv2.imwrite(str(preview_dir / f"preview_{preview_cnt:03d}.jpg"), vis)
                preview_cnt += 1

    return ok_cnt, fail_cnt


def main() -> None:
    parser = argparse.ArgumentParser(description="使用 face-alignment 自动为 CASIA-SURF 红外图生成 68 点标注")
    parser.add_argument("--data-root", type=str, default="data/raw/CASIA_SURF", help="CASIA_SURF 根目录")
    parser.add_argument("--out-dir", type=str, default="data/processed", help="JSONL 输出目录")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "mps", "cpu"], help="推理设备")
    parser.add_argument("--stride", type=int, default=1, help="抽帧步长（>1 可快速生成子集做实验）")
    parser.add_argument("--max-train", type=int, default=0, help="限制训练集打标上限（0 表示全部）")
    parser.add_argument("--max-val", type=int, default=0, help="限制验证集打标上限（0 表示全部）")
    parser.add_argument("--preview-num", type=int, default=30, help="保存抽检可视化图张数")
    args = parser.parse_args()

    try:
        import face_alignment
    except ImportError as exc:
        raise SystemExit(
            "未安装 face-alignment！请在 GPU/Python 环境中运行:\n"
            "  pip install torch torchvision face-alignment opencv-python tqdm\n"
            f"原始错误: {exc}"
        )

    casia_dir = Path(args.data_root)
    if not casia_dir.is_absolute():
        casia_dir = PROJECT_ROOT / casia_dir
    casia_parent = casia_dir.parent

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir

    print(f"初始化 face_alignment (device={args.device})...")
    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=args.device,
        flip_input=False,
    )

    train_proto = casia_dir / "protocol" / "CASIA_SURF@p1_image_train.txt"
    val_proto = casia_dir / "protocol" / "CASIA_SURF@p1_image_dev.txt"

    train_paths = load_live_ir_paths(train_proto, casia_parent, stride=args.stride, max_samples=args.max_train)
    val_paths = load_live_ir_paths(val_proto, casia_parent, stride=args.stride, max_samples=args.max_val)
    print(f"待打标样本: train={len(train_paths)} 张, val={len(val_paths)} 张")

    tr_ok, tr_fail = run_split(
        fa,
        train_paths,
        out_dir / "train.jsonl",
        preview_dir=PROJECT_ROOT / "outputs" / "label_preview",
        max_preview=args.preview_num,
    )
    va_ok, va_fail = run_split(fa, val_paths, out_dir / "val.jsonl")

    print("\n=== 自动打标完成 ===")
    print(f"Train: 成功 {tr_ok} / 过滤 {tr_fail} -> {out_dir / 'train.jsonl'}")
    print(f"Val  : 成功 {va_ok} / 过滤 {va_fail} -> {out_dir / 'val.jsonl'}")
    print(f"抽检预览图已保存到: {PROJECT_ROOT / 'outputs' / 'label_preview'}")


if __name__ == "__main__":
    main()
