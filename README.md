# 校园场景图像分类系统

基于 ImageNet 预训练 ResNet18 的校园场景四分类项目，类别为教学楼、图书馆、食堂、运动场。数据集每类 40 张、共 160 张，按每类 28/6/6、随机种子 42 固定划分，测试集已锁定。

- 团队：罗楚翔（队长，算法与仓库、最终提交）、耿琪（数据与评估）、黄宇冰（系统与文档）
- 公开仓库：<https://github.com/KaSaFUMA/campus-scene-classifier>
- 完整报告：`docs/校园场景图像分类系统_报告.docx`

## 1. 项目简介

项目以迁移学习为主线，在相同数据划分下比较两种训练方案：

- A 组：冻结 ImageNet 预训练 ResNet18 的主干，只训练最后的分类层；
- B 组：加载 A 组权重，解冻最后一个残差阶段（layer4）和分类层，并加入随机裁剪、水平翻转、旋转与色彩抖动等数据增强。

系统最终通过 Gradio 提供上传图片并返回 Top-3 类别及置信度的交互页面。

## 2. 功能说明

- 读取四类校园图片，按固定规则划分训练、验证、测试集；
- 训练 A/B 两组模型，保存检查点和训练日志；
- 输出测试集 Accuracy、Macro-F1、每类指标、逐图预测与混淆矩阵；
- 上传单张图片，显示 Top-3 类别和置信度。

## 3. 环境依赖

- Python 3.10 及以上；
- PyTorch、torchvision；
- Gradio；
- scikit-learn、matplotlib；
- NumPy、Pandas、Pillow。

本机实际验证环境为 Windows 11、Python 3.13/3.14、CPU 版 PyTorch。详细依赖见 `requirements.txt`。

## 4. 安装步骤

```bash
git clone https://github.com/KaSaFUMA/campus-scene-classifier.git
cd campus-scene-classifier
python -m pip install -r requirements.txt
```

若国内网络下载较慢，可改用镜像：

```bash
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

如果 `download.pytorch.org` 慢或断，改用华为镜像单独安装 torch/torchvision：

```bash
python -m pip install torch==2.16.0 torchvision==0.29.2 -i https://mirrors.huaweicloud.com/repository/pypi/simple/
```

注意：国内源上没有 `2.16.0+cpu` 这个版本串，torch 要写成 `torch==2.16.0`；装好后 `torch.__version__` 仍会显示 `2.16.0+cpu`。

## 5. 数据与权重

数据不放入 GitHub，通过网盘提供；模型权重通过 GitHub Releases 提供。

| 内容 | 获取方式 |
|---|---|
| 数据包（仅复现训练/评估需要；`data/raw`、`data/split`、`data/backup/locked`） | [夸克网盘](https://pan.quark.cn/s/8e17d3edc54d?pwd=RBsx)，提取码：`RBsx` |
| 模型权重（运行系统必需；`checkpoints/A_baseline.pth`、`checkpoints/B_finetune.pth`） | [GitHub Releases v1.0](https://github.com/KaSaFUMA/campus-scene-classifier/releases/tag/v1.0)（下载 `checkpoints.zip`） |

下载后放到项目根目录，保持以下结构：

```text
campus-scene-classifier/
├─ data/
│  ├─ raw/
│  ├─ split/
│  └─ backup/locked/
├─ checkpoints/
│  ├─ A_baseline.pth
│  └─ B_finetune.pth
└─ results/
```

注意：

- 最终测试集是 `data/split/test`，共 24 张，已锁定；不要重新划分或修改；
- 如需从原始图片重做划分，可运行 `src/split_data.py`，但会生成新的划分，不能覆盖已锁定的最终测试集；
- 类别文件夹下不要再建楼栋子文件夹。

## 6. 使用系统与复现训练

> 只使用 Gradio 页面：看 6.1，只需要 `checkpoints/`；6.2—6.4 是复现训练、评估和图表，需要额外下载 `data.zip`，不是运行系统的前置步骤。

### 6.1 启动 Gradio 页面（只运行系统）

```bash
python app/app.py
```

浏览器打开 `http://127.0.0.1:7860`。页面会优先加载 `checkpoints/B_finetune.pth`，上传图片后返回 Top-3 类别和置信度。老师可以直接上传自己拍的照片，不需要下载 `data.zip`。

Windows 若启用系统代理导致本地页面访问异常，可在启动前设置：

```bat
set NO_PROXY=127.0.0.1,localhost
set no_proxy=127.0.0.1,localhost
```

### 6.2 训练 A/B 模型（复现用，可选）

在项目根目录执行：

```bash
python src/train.py --mode A
python src/train.py --mode B
```

输出：

- `checkpoints/A_baseline.pth`
- `checkpoints/B_finetune.pth`
- `results/train_log_A.csv`
- `results/train_log_B.csv`

### 6.3 测试集评估（复现用，可选）

```bash
python src/evaluate.py --mode A
python src/evaluate.py --mode B
```

输出：

- `results/metrics_A.csv`、`results/metrics_B.csv`
- `results/predictions_A.csv`、`results/predictions_B.csv`
- `results/confusion_A.png`、`results/confusion_B.png`

测试集只做最终评估，不使用测试集调参或挑选模型。

### 6.4 实验图表

运行训练和评估后可得到：

- `results/class_counts.png`、`results/sample_grid.png`：数据分布与样例；
- `results/train_log_A.csv`、`results/train_log_B.csv`：训练日志；
- `results/confusion_A.png`、`results/confusion_B.png`：测试集混淆矩阵；
- `results/figures/train_curves.png`、`results/figures/confusion_AB.png`：报告使用的 A/B 对比图（可由训练日志与混淆矩阵生成）。

## 7. 项目目录结构

```text
campus-scene-classifier/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ app/
│  └─ app.py
├─ src/
│  ├─ split_data.py
│  ├─ train.py
│  └─ evaluate.py
├─ data/                 # 不提交，按第 5 节从网盘获取
│  ├─ raw/
│  ├─ split/
│  └─ backup/
├─ checkpoints/          # 不提交，从网盘获取
├─ results/              # 运行后生成，不提交
└─ docs/
   └─ 校园场景图像分类系统_报告.docx
```

## 8. 实验结果

| 组别 | 测试集准确率 | Macro-F1 | 最佳验证准确率 |
|---|---:|---:|---:|
| A（冻结主干） | 0.9167（22/24） | 0.9115 | 0.9167（第 4 轮） |
| B（解冻 layer4 + 数据增强） | 0.9583（23/24） | 0.9580 | 0.9583（第 3 轮） |

B 组测试集只比 A 组多正确 1 张图，不能过度解读；混淆矩阵和误判分析见报告第 5、7 章。

## 9. 注意事项

- 测试集已锁定，A/B 各只做一次最终评估；
- 数据和权重不提交 GitHub；
- 报告中已如实说明小样本、补图样本、单一校区等局限。
