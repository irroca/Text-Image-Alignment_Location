# 同图指代表达定位 · RefCOCO Grounding

给定一张图、一句英文描述和一组候选框，选出描述指向的实例。这个项目研究两个问题：逐框裁剪后，怎样利用「右下方」这样的线索区分同类物体？把所有候选改为共享一次整图编码，又能节省多少计算？

![RefCOCO 同图定位示例，五个候选框及目标框内的采样位置](grounding/figures/refcoco-sample.png)

## 三个方案

固定 `google/siglip2-base-patch16-384` 双塔。评测在 RefCOCO UNC 的真值候选框上进行，输入包括框坐标，真实类别只用于事后诊断。有监督模型使用 2,607 张训练图和 18,373 条表达，结果为三个种子的单模型均值。

| 配置 | 验证集 Exact@1 | testA | testB | L40 平均延迟 |
| --- | ---: | ---: | ---: | ---: |
| 原生零样本逐框匹配 | 47.90% | 52.34% | 44.91% | 未单测 |
| 有监督紧裁剪，学习外观与位置分数 | **80.80%** | **81.93%** | **78.15%** | 22.42 ms |
| 整图一次编码，从共享 patch 网格读取区域特征 | 78.09% | 79.03% | 76.22% | **7.71 ms** |

两个有监督方案均训练 249,712 个参数。延迟在同一张 L40、150 张验证图上测量，平均每图 9.4 个候选，计入图像预处理、视觉编码、区域读出与打分，文本已预编码。[实验报告与架构图](grounding/实验报告.md) · [完整消融](grounding/results/metrics.json) · [RefCOCO+ 迁移测试](grounding/results/transfer.json)

## 在一张图片上试跑

从仓库根目录执行。已验证的环境为 Linux、Python 3.12 和支持 BF16 的 NVIDIA CUDA 显卡。先按对应平台安装 PyTorch；下例使用 CUDA 12.8。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

python -m grounding.download model

mkdir -p data/demo
curl -fL https://s3.amazonaws.com/images.cocodataset.org/train2017/000000009017.jpg \
  -o data/demo/9017.jpg
python -m grounding.inference \
  --model downloads/siglip2 \
  --head grounding/results/heads/roi_mean_uniform_relative-42 \
  --image data/demo/9017.jpg \
  --boxes '[[249.27,4.48,594.04,106.67],[159.85,74.18,405.86,286.68],[0,233.03,232.08,420.22],[217.75,142.30,468.93,341.91],[0,0,640,425]]' \
  --text 'bottom right donut'
```

预期输出包含 `"candidate_index": 3`。索引从 0 开始，框格式为像素坐标 `[x1, y1, x2, y2]`。切换到 `grounding/results/heads/crop_tight_mean_relative-42` 可以用同一张图运行有监督紧裁剪。仓库包含 [15 种配置 × 3 个种子的全部最佳权重和逐轮记录](grounding/results/heads)，演示只需下载冻结骨干和示例图片。

## 克隆后复核实验

安装依赖后，从仓库根目录执行以下命令。第一条离线校验实验产物，第二条下载固定版本的骨干、标注、评测图像以及训练用的 2,607 张 COCO 图片。重复运行会跳过校验通过的文件。

```bash
shasum -a 256 -c grounding/results/artifacts.sha256
python -m grounding.download all
```

按[复现指南](grounding/README.md#从数据到结果)生成特征后，可直接用随仓库提供的权重复评全部配置。

## 代码入口

| 用途 | 文件 |
| --- | --- |
| 构造清单、提取冻结特征 | [prepare.py](grounding/prepare.py)、[features.py](grounding/features.py)、[共享放大视图](grounding/tiles.py) |
| 区域读出、位置特征、组合打分与模型参数 | [model.py](grounding/model.py) |
| 按图组织候选与表达、训练小头 | [dataset.py](grounding/dataset.py)、[experiment.py](grounding/experiment.py) |
| 评估完整测试集、迁移和延迟 | [evaluate.py](grounding/evaluate.py)、[transfer.py](grounding/transfer.py)、[benchmark.py](grounding/benchmark.py) |
| 单图预测与结果复核 | [inference.py](grounding/inference.py)、[audit.py](grounding/audit.py) |

数据下载、训练 15 种配置、评测和按图像配对的复核命令见[复现指南](grounding/README.md)。数据来源、骨干版本及示例图片均在指南中列出。
