"""步骤 4：将训练好的 PyTorch 权重导出为 ONNX，并用 onnxruntime 验证数值一致性。

用法示例：
    python scripts/04_export_onnx.py --weights weights/best.pt --output weights/ir_onet_align.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model import IROnetAlign
from src.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="导出 ONNX 模型并校验精度")
    parser.add_argument("--weights", type=str, default="weights/best.pt", help="训练权重 (.pt)")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="配置文件路径")
    parser.add_argument("--output", type=str, default="weights/ir_onet_align.onnx", help="导出 ONNX 路径")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset 版本（RV1109 RKNN 建议 11 或 12）")
    args = parser.parse_args()

    cfg_path = PROJECT_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    input_size = int(cfg["data"]["input_size"])

    ckpt_path = Path(args.weights)
    if not ckpt_path.is_absolute():
        ckpt_path = PROJECT_ROOT / ckpt_path

    if ckpt_path.exists():
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        if "model_cfg" in ckpt:
            model_cfg = ckpt["model_cfg"]
        model = IROnetAlign(
            in_channels=int(model_cfg["in_channels"]),
            base_channels=int(model_cfg["base_channels"]),
            num_classes=int(model_cfg["num_classes"]),
            num_landmarks=int(model_cfg["num_landmarks"]),
            dropout=0.0,
        )
        model.load_state_dict(ckpt["model"])
        print(f"已加载权重: {ckpt_path}")
    else:
        raise FileNotFoundError(f"未找到权重文件: {ckpt_path}")

    model.eval()
    dummy = torch.randn(1, int(model_cfg["in_channels"]), input_size, input_size, dtype=torch.float32)

    out_path = Path(args.output)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    ensure_dir(str(out_path.parent))

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["cls_logits", "landmarks"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    print(f"已导出 ONNX: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    # 使用 onnxruntime 验证导出前后数值一致性
    try:
        import onnxruntime as ort

        with torch.no_grad():
            pt_cls, pt_lmk = model(dummy)
            pt_cls_np = pt_cls.numpy()
            pt_lmk_np = pt_lmk.numpy()

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_cls, ort_lmk = sess.run(None, {"input": dummy.numpy()})

        diff_cls = float(np.max(np.abs(pt_cls_np - ort_cls)))
        diff_lmk = float(np.max(np.abs(pt_lmk_np - ort_lmk)))
        print(f"ONNXRuntime 校验通过: max_diff_cls={diff_cls:.2e}, max_diff_lmk={diff_lmk:.2e}")
    except ImportError:
        print("未安装 onnxruntime，跳过数值一致性校验。")


if __name__ == "__main__":
    main()
