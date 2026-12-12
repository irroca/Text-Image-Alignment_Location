# 训练与评测复现指南

先按[仓库首页](../README.md)建立 CUDA 环境并下载冻结的 SigLIP2 权重。以下命令从仓库根目录执行。原始实验使用 Python 3.12、PyTorch 2.8.0+cu128、Transformers 4.57.6、NumPy 2.2.6、Pillow 12.2.0 和 PyArrow 20.0.0。单卡即可串行复跑。[实验报告](实验报告.md)

## 数据和检查点

原始输入放入 `ground_data/`，生成的缓存和检查点写入下文的 `ground_reproduction/`。迁移测试沿用原测试图像与候选框。

| 放置位置 | 固定来源 |
| --- | --- |
| `downloads/siglip2/` | [google/siglip2-base-patch16-384](https://huggingface.co/google/siglip2-base-patch16-384/tree/f775b65a79762255128c981547af89addcfe0f88) |
| `ground_data/train.parquet` | [RefCOCO 标注 · train-00000-of-00001-94431d5f4bd5b93f.parquet](https://huggingface.co/datasets/jxu124/refcoco/tree/9fba8200c5326e996f789191f095bd464ef1d09e/data) |
| `ground_data/{val,testA,testB}.parquet` | 选名为 `refcoco_unc_{val,testA,testB}-*` 的三个分片，内含评测图像。[RefCOCO benchmark 固定版本](https://huggingface.co/datasets/jxu124/refcoco-benchmark/tree/2f2f892835bbf44b4db81f1c4ad6d46a3e9e4359/data) |
| `ground_data/plus-{testA,testB}.parquet` | 分别取 `test-00000-of-00001-2b8e5d26906553b9.parquet` 和 `testB-00000-of-00001-4f1178d399f1874a.parquet`。前者的 split 字段为 testA。[RefCOCO+ 标注](https://huggingface.co/datasets/jxu124/refcocoplus/tree/12e20b0b6039fbf656e89e2f26597e84c1037847/data) |
| `ground_data/coco.zip` | 从官方实例标注压缩包读取 `annotations/instances_train2017.json`。[COCO 标注](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) |
| 训练图像 | 将 [COCO train2017](https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip) 解压为 `data/train2017/*.jpg`，也可使用已有 COCO 图像。准备程序按仓库保存的 2,607 个 ID 取交集，并核对全部 ID；不同来源的图像压缩可能略有差异。[训练图像清单](results/train-image-ids.json) |

以下命令准备标注和包含验证、测试图像的分片。示例预测图片的来源是 [COCO train2017 的图 9017](https://s3.amazonaws.com/images.cocodataset.org/train2017/000000009017.jpg)。

```bash
mkdir -p ground_data
curl -fL https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip -o ground_data/coco.zip
python - <<'PYDATA'
from pathlib import Path
from shutil import copyfile
from huggingface_hub import hf_hub_download

sources = [
    ("jxu124/refcoco", "9fba8200c5326e996f789191f095bd464ef1d09e", {
        "train": "train-00000-of-00001-94431d5f4bd5b93f.parquet",
    }),
    ("jxu124/refcoco-benchmark", "2f2f892835bbf44b4db81f1c4ad6d46a3e9e4359", {
        "val": "refcoco_unc_val-00000-of-00001-350dcb478fc06c10.parquet",
        "testA": "refcoco_unc_testA-00000-of-00001-fb1cac930bec2ffc.parquet",
        "testB": "refcoco_unc_testB-00000-of-00001-c2632bb854441e46.parquet",
    }),
    ("jxu124/refcocoplus", "12e20b0b6039fbf656e89e2f26597e84c1037847", {
        "plus-testA": "test-00000-of-00001-2b8e5d26906553b9.parquet",
        "plus-testB": "testB-00000-of-00001-4f1178d399f1874a.parquet",
    }),
]
for repo, revision, names in sources:
    for split, name in names.items():
        path = hf_hub_download(repo, "data/" + name, repo_type="dataset", revision=revision)
        copyfile(path, Path("ground_data") / (split + ".parquet"))
PYDATA
```

## 从数据到结果

以下顺序可在单卡串行复跑，原实验把独立的 split 和训练配置分给不同 GPU。复跑到新的输出目录可以保留已有检查点。

```bash
py=python
data=ground_data
run=ground_reproduction
mkdir -p "$run/cache" "$run/models"
"$py" -m grounding.prepare --data "$data" \
  --image-cache data/train2017 --train-ids grounding/results/train-image-ids.json
for split in train val testA testB
do
  "$py" -m grounding.features --model downloads/siglip2 --data "$data" --out "$run/cache" --split "$split"
  "$py" -m grounding.tiles --model downloads/siglip2 --data "$data" --out "$run/cache" --split "$split"
done

"$py" -m grounding.experiment --data "$data" --cache "$run/cache" --out "$run/models" \
  --seeds 17 42 91 --epochs 7 --variants geometry_only roi_appearance roi_absolute \
  roi_absolute_distill roi_relative roi_relative_distill roi_mean_relative \
  roi_uniform_relative crop_relative roi_mean_appearance roi_mean_absolute \
  roi_mean_uniform_relative crop_tight_mean_relative crop_mean_relative roi_tile_mean_relative

"$py" -m grounding.evaluate --extension --data "$data" --cache "$run/cache" \
  --models "$run/models" --out "$run/evaluation"
"$py" -m grounding.transfer --data "$data" --cache "$run/cache" --model downloads/siglip2 \
  --models "$run/models" --metrics "$run/evaluation/metrics.json" --out "$run/evaluation"
"$py" -m grounding.benchmark --data "$data" --cache "$run/cache" --model downloads/siglip2 \
  --models "$run/models" --out "$run/evaluation/latency.json"
"$py" -m grounding.audit --data "$data" --cache "$run/cache" --out "$run/evaluation"
```

训练使用每步 24 张图及其全部表达和候选。AdamW 学习率为 0.0008，权重衰减 0.01，梯度范数上限 2.0。三种种子分别保留验证 Exact@1 最高的轮次。主整图方案和主裁剪方案在各自家族内按三种子平均验证分数选择。零样本位置规则强度同样在验证集选择。训练脚本在同一进程内复用冻结特征，小头权重可迁移到单图推理入口。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| [metrics.json](results/metrics.json) | 验证选型、种子与轮次、RefCOCO 完整消融、分组指标、图像聚类配对区间 |
| [transfer.json](results/transfer.json) | RefCOCO+ 迁移指标与配对区间 |
| [latency.json](results/latency.json) | 150 图逐请求的延迟与缓存预测一致性 |
| [checks.json](results/checks.json) | 独立的实例命中、IoU、成对统计复核和计时 |
| [示例图](results/cases.jpg) | 同图位置区分成功例与外观细节失败例 |

`results` 中四份 `*pred-*.npz` 按各自清单的图像、表达顺序保存零起始的候选行号；每种方法的第一个维度为种子，零样本方法只有一行。首轮验证与评测的留档为 [first_round.json](results/first_round.json)。两份种子 42 的[演示小头](results/heads)适用于仓库首页的预测命令。
