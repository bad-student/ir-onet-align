# ir-onet-align — 双目活体“红外定位校准器”自训项目

本项目复刻双目红外活体链路中的 `onet_pre_compile.rknn`（IR 侧联合精修器）：

- **输入**：红外黑白图 + 彩色摄像头给出的粗人脸框（以中心外扩 `1.5×` 裁剪并缩放到 **`96×96×1` 单通道灰度图**）
- **输出（双头）**：
  1. **三分类头（3 维）**：`0 = 非人脸/手机黑屏`、`1 = 半脸/偏框`、`2 = 完整有效红外人脸`
  2. **68 关键点回归头（136 维）**：输出 `0~1` 相对坐标，还原回原图后即可得到精修 **`irFaceBox`**（68 点外切框）以及供上半脸活体模型裁剪眼周所需的 **68 个五官点**

---

## 目录结构

```text
ir-onet-align/
├── configs/default.yaml              # 数据、模型、视差模拟、训练超参配置
├── data/
│   ├── raw/CASIA_SURF/               # 已拷贝并解压好的 CASIA-SURF 数据集
│   ├── neg_custom/                   # 把自己用真机拍的手机/平板黑屏 IR 图放这里
│   └── processed/                    # 存放自动打标生成的 train.jsonl / val.jsonl
├── src/
│   ├── model.py                      # 0.25x 窄通道 ResNet + 多尺度特征拼接双头模型 (~0.35M)
│   ├── losses.py                     # 三分类 CE + 仅对有效人脸计算 68 点的掩码 SmoothL1
│   ├── dataset.py                    # 在线模拟双目视差偏移 + IR 光照/黑屏负样本增强
│   └── utils.py                      # IoU、外扩裁剪、坐标映射、NME 指标与画点可视化
├── scripts/
│   ├── 01_inspect_casia_surf.py      # 检查 CASIA-SURF 解压与 IR 图像规格
│   ├── 02_make_labels.py             # 自动给红外图生成 68 点伪标签 + 抽检预览图
│   ├── 03_train.py                   # 完整训练与验证（Acc / 负样本召回 / 68 点 NME）
│   ├── 04_export_onnx.py             # 导出 ONNX 并用 onnxruntime 校验数值一致性
│   ├── 05_infer_demo.py              # 单张红外图端到端推理与画图演示
│   └── convert_rknn_template.py      # RV1109 RKNN INT16 转换脚本模板
├── weights/                          # 保存 best.pt / last.pt / ir_onet_align.onnx
└── outputs/                          # 训练日志与可视化抽检图
```

---

## 快速上手（5 步跑通）

### 第 0 步：安装依赖（推荐在带 NVIDIA GPU 的 Linux 机器或虚拟环境中运行）
```bash
pip install -r requirements.txt
```

### 第 1 步：检查已解压的 `CASIA-SURF` 数据
```bash
python3 scripts/01_inspect_casia_surf.py
```

### 第 2 步：自动给 `CASIA-SURF` 红外真人图打 68 点标签
```bash
# GPU 上跑全量（想先快速试跑可加 --stride 5 或 --max-train 2000 --max-val 500）
python3 scripts/02_make_labels.py --device cuda
```
跑完后去 `outputs/label_preview/` 肉眼抽查 30 张预览图，确认 68 点贴合五官。
*(强烈建议同步往 `data/neg_custom/` 里放几百到几千张你自己双目设备拍的“手机/平板对着镜头”的红外黑屏照片，防电子屏效果会大幅提升！)*

### 第 3 步：开始训练
```bash
python3 scripts/03_train.py --config configs/default.yaml
```
训练过程会实时打印：
- `val_acc`：三分类总准确率
- `val_neg_recall`：负样本（黑屏/非人脸）拦截召回率
- `val_nme`：68 关键点双眼归一化平均误差（通常 `< 0.05` 即非常稳）

最优权重自动保存在 `weights/best.pt`。

### 第 4 步：导出 ONNX（并自动校验精度）
```bash
python3 scripts/04_export_onnx.py --weights weights/best.pt --output weights/ir_onet_align.onnx
```
如需部署到 RV1109 开发板，在安装了瑞芯微 `rknn-toolkit` 1.7.x 的环境参考运行 `scripts/convert_rknn_template.py`（已默认配置 `INT16 DFP` 量化）。

### 第 5 步：单图推理验证
```bash
python3 scripts/05_infer_demo.py \
  --onnx weights/ir_onet_align.onnx \
  --image <你的红外图路径> \
  --rgb-box 10 10 100 100
```
结果可视化图输出到 `outputs/infer_vis.jpg`。
