"""步骤 1：检查 CASIA-SURF 解压目录、统计协议中的 IR 图像数量与分辨率。"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import random

import cv2


def parse_protocol(protocol_file: Path, casia_parent: Path):
    """读取 CASIA_SURF protocol 文件，将 color 路径映射为同步 ir 路径。"""
    live_ir = []
    fake_ir = []
    missing_ir = 0

    with open(protocol_file, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rel_color = parts[0]
            label = int(parts[1])  # 0=live, 1=fake
            rel_ir = rel_color.replace("/color/", "/ir/")
            ir_path = casia_parent / rel_ir
            if not ir_path.exists():
                missing_ir += 1
                continue
            if label == 0:
                live_ir.append(ir_path)
            else:
                fake_ir.append(ir_path)

    return live_ir, fake_ir, missing_ir


def main() -> None:
    parser = argparse.ArgumentParser(description="检查 CASIA-SURF 解压结果与 IR 图像规格")
    parser.add_argument("--data-root", type=str, default="data/raw/CASIA_SURF", help="CASIA_SURF 目录路径")
    parser.add_argument("--sample-check", type=int, default=30, help="随机抽查图像尺寸的数量")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    casia_dir = Path(args.data_root)
    if not casia_dir.is_absolute():
        casia_dir = project_root / casia_dir
    casia_parent = casia_dir.parent

    protocol_dir = casia_dir / "protocol"
    if not protocol_dir.exists():
        raise FileNotFoundError(f"找不到 protocol 目录: {protocol_dir}")

    print(f"=== 检查目录: {casia_dir} ===")
    all_live_samples = []
    for split, fname in [
        ("Train", "CASIA_SURF@p1_image_train.txt"),
        ("Dev", "CASIA_SURF@p1_image_dev.txt"),
        ("Test", "CASIA_SURF@p1_image_test.txt"),
    ]:
        pfile = protocol_dir / fname
        if not pfile.exists():
            print(f"[{split}] 缺少协议文件: {pfile}")
            continue
        live_ir, fake_ir, missing = parse_protocol(pfile, casia_parent)
        print(
            f"[{split:5s}] live IR: {len(live_ir):6d} 张 | "
            f"fake IR: {len(fake_ir):6d} 张 | 缺失 IR: {missing}"
        )
        if split == "Train":
            all_live_samples = live_ir

    if all_live_samples:
        rng = random.Random(42)
        picks = rng.sample(all_live_samples, min(args.sample_check, len(all_live_samples)))
        shapes = Counter()
        for p in picks:
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            if img is not None:
                shapes[img.shape] += 1
        print("\n=== 随机抽检 Train Live IR 图像尺寸分布 ===")
        for shp, cnt in shapes.most_common():
            print(f"  shape={shp} : {cnt} 张")
        print(f"  示例路径: {picks[0]}")


if __name__ == "__main__":
    main()
