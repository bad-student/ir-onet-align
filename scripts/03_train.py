"""步骤 3：训练双头红外定位校准器（三分类 + 68 关键点）。

用法示例：
    python scripts/03_train.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import IROnetDataset
from src.losses import MultiTaskIRLoss
from src.model import IROnetAlign, count_parameters
from src.utils import compute_nme_interocular, ensure_dir, set_seed


def select_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, criterion: MultiTaskIRLoss, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_cls_loss = 0.0
    total_lmk_loss = 0.0
    total_samples = 0
    correct = 0

    cls0_total = 0
    cls0_correct = 0
    pred_lmk_list = []
    gt_lmk_list = []

    for batch in loader:
        imgs = batch["image"].to(device, non_blocking=True)
        target_cls = batch["cls"].to(device, non_blocking=True)
        target_lmk = batch["landmarks"].to(device, non_blocking=True)
        has_lmk = batch["has_lmk"].to(device, non_blocking=True)

        cls_logits, pred_lmk = model(imgs)
        _, m = criterion(cls_logits, pred_lmk, target_cls, target_lmk, has_lmk)

        bs = imgs.size(0)
        total_loss += m["loss"] * bs
        total_cls_loss += m["loss_cls"] * bs
        total_lmk_loss += m["loss_lmk"] * bs
        total_samples += bs

        pred_cls = cls_logits.argmax(dim=1)
        correct += int((pred_cls == target_cls).sum().item())

        mask0 = target_cls == 0
        if mask0.any():
            cls0_total += int(mask0.sum().item())
            cls0_correct += int((pred_cls[mask0] == 0).sum().item())

        valid = has_lmk > 0.5
        if valid.any():
            pred_lmk_list.append(pred_lmk[valid].cpu().numpy().reshape(-1, 68, 2))
            gt_lmk_list.append(target_lmk[valid].cpu().numpy().reshape(-1, 68, 2))

    nme = 0.0
    if pred_lmk_list:
        all_pred = np.concatenate(pred_lmk_list, axis=0)
        all_gt = np.concatenate(gt_lmk_list, axis=0)
        nme = compute_nme_interocular(all_pred, all_gt)

    return {
        "val_loss": total_loss / max(1, total_samples),
        "val_loss_cls": total_cls_loss / max(1, total_samples),
        "val_loss_lmk": total_lmk_loss / max(1, total_samples),
        "val_acc": correct / max(1, total_samples),
        "val_neg_recall": cls0_correct / max(1, cls0_total),
        "val_nme": nme,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练双头红外定位校准器（三分类 + 68 点）")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="YAML 配置文件路径")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--resume", type=str, default="", help="断点续训权重路径 (.pt)")
    parser.add_argument("--epochs", type=int, default=0, help="覆盖配置中的训练轮数")
    parser.add_argument("--batch-size", type=int, default=0, help="覆盖配置中的 batch_size")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(int(cfg.get("seed", 42)))
    device = select_device(args.device)
    print(f"使用设备: {device}")

    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]

    epochs = args.epochs if args.epochs > 0 else int(train_cfg["epochs"])
    batch_size = args.batch_size if args.batch_size > 0 else int(train_cfg["batch_size"])

    train_manifest = PROJECT_ROOT / data_cfg["train_manifest"]
    val_manifest = PROJECT_ROOT / data_cfg["val_manifest"]
    if not train_manifest.exists() or not val_manifest.exists():
        raise FileNotFoundError(
            f"找不到标注文件 ({train_manifest} 或 {val_manifest})，请先运行 scripts/02_make_labels.py！"
        )

    train_ds = IROnetDataset(
        manifest_path=str(train_manifest),
        project_root=str(PROJECT_ROOT),
        neg_custom_dir=data_cfg.get("neg_custom_dir"),
        is_train=True,
        cfg=data_cfg,
    )
    val_ds = IROnetDataset(
        manifest_path=str(val_manifest),
        project_root=str(PROJECT_ROOT),
        neg_custom_dir=data_cfg.get("neg_custom_dir"),
        is_train=False,
        cfg=data_cfg,
    )

    num_workers = int(train_cfg.get("num_workers", 4))
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = IROnetAlign(
        in_channels=int(model_cfg["in_channels"]),
        base_channels=int(model_cfg["base_channels"]),
        num_classes=int(model_cfg["num_classes"]),
        num_landmarks=int(model_cfg["num_landmarks"]),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)
    print(f"模型参数量: {count_parameters(model):,} ({count_parameters(model) / 1e6:.3f}M)")

    criterion = MultiTaskIRLoss(
        cls_loss_weight=float(train_cfg["cls_loss_weight"]),
        lmk_loss_weight=float(train_cfg["lmk_loss_weight"]),
        smooth_l1_beta=float(train_cfg["smooth_l1_beta"]),
        cls_weights=train_cfg.get("cls_weights"),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=float(train_cfg["min_lr"])
    )

    use_amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 1
    best_score = float("inf")  # 综合指标：val_nme + 0.1 * (1 - val_acc)，越低越好

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", best_score))
        print(f"已从 {args.resume} 恢复训练，start_epoch={start_epoch}")

    save_dir = PROJECT_ROOT / train_cfg["save_dir"]
    log_dir = PROJECT_ROOT / train_cfg["log_dir"]
    ensure_dir(str(save_dir))
    ensure_dir(str(log_dir))
    log_file = log_dir / "train_log.jsonl"

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        tr_cls = 0.0
        tr_lmk = 0.0
        steps = 0

        for batch in train_loader:
            imgs = batch["image"].to(device, non_blocking=True)
            target_cls = batch["cls"].to(device, non_blocking=True)
            target_lmk = batch["landmarks"].to(device, non_blocking=True)
            has_lmk = batch["has_lmk"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                cls_logits, pred_lmk = model(imgs)
                loss, m = criterion(cls_logits, pred_lmk, target_cls, target_lmk, has_lmk)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            tr_loss += m["loss"]
            tr_cls += m["loss_cls"]
            tr_lmk += m["loss_lmk"]
            steps += 1

        scheduler.step()
        val_metrics = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        score = val_metrics["val_nme"] + 0.10 * (1.0 - val_metrics["val_acc"])
        is_best = score < best_score
        if is_best:
            best_score = score

        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "train_loss": round(tr_loss / max(1, steps), 5),
            "train_loss_cls": round(tr_cls / max(1, steps), 5),
            "train_loss_lmk": round(tr_lmk / max(1, steps), 5),
            **{k: round(v, 5) for k, v in val_metrics.items()},
            "time_sec": round(elapsed, 1),
        }
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"[Epoch {epoch:03d}/{epochs:03d}] "
            f"tr_loss={row['train_loss']:.4f} (cls={row['train_loss_cls']:.4f}, lmk={row['train_loss_lmk']:.4f}) | "
            f"val_acc={row['val_acc']:.4f} neg_rec={row['val_neg_recall']:.4f} "
            f"val_nme={row['val_nme']:.4f} | lr={cur_lr:.2e} ({elapsed:.1f}s)"
            + (" *BEST*" if is_best else "")
        )

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_score": best_score,
            "model_cfg": model_cfg,
            "data_cfg": {
                "input_size": data_cfg["input_size"],
                "expand_scale": data_cfg["expand_scale"],
            },
        }
        torch.save(ckpt, save_dir / "last.pt")
        if is_best:
            torch.save(ckpt, save_dir / "best.pt")


if __name__ == "__main__":
    main()
