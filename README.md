# 校园场景图像分类系统

本项目是一个基于迁移学习的校园场景图像分类系统，共 4 类：教学楼、图书馆、食堂、运动场。

## 1. 项目简介

使用 ImageNet 预训练的 ResNet18 做迁移学习，对比两种方案：

- A 组：冻结主干，只训练最后分类层；
- B 组：加载 A 组模型，解冻最后残差阶段并加入数据增强。

最后用 Gradio 做一个上传图片、返回 Top-3 类别和置信度的小页面。

## 2. 功能说明

- 读取 4 类校园图片；
- 按 28/6/6 划分训练、验证、测试集；
- 训练 A/B 两组模型并保存；
- 输出测试集准确率、Macro-F1、混淆矩阵；
- 上传图片，显示 Top-3 预测结果。

## 3. 环境依赖

- Python 3.10+
- PyTorch、torchvision
- Gradio
- scikit-learn、matplotlib
- NumPy、Pandas、Pillow

详细依赖见 `requirements.txt`。

## 4. 安装步骤

```bash
git clone <仓库链接>
cd campus-scene-classifier
pip install -r requirements.txt
```

## 5. 运行教程

### 5.1 数据准备

把最终筛选后的图片按 4 个类别放进 `data/raw/`，每个类别恰好 40 张：

```text
data/raw/
├─ teaching_building/
├─ library/
├─ canteen/
└─ sports_field/
```

注意：

- 类别文件夹下面不要再建楼栋子文件夹；
- 每类必须恰好 40 张；
- 不放入 13 号教学楼照片作为 12 号楼数据。

### 5.2 划分数据集

```bash
python src/split_data.py
```

脚本会按每类 28/6/6 划分，并生成类别数量图和样例图。若 `data/split` 已存在，使用：

```bash
python src/split_data.py --force
```

### 5.3 训练 A/B 模型

```bash
python src/train.py --mode A
python src/train.py --mode B
```

### 5.4 评估

```bash
python src/evaluate.py --mode A
python src/evaluate.py --mode B
```

### 5.5 启动 Gradio 页面

```bash
python app/app.py
```

## 6. 项目目录结构

```text
campus-scene-classifier/
├─ README.md
├─ requirements.txt
├─ data/
│  ├─ raw/
│  └─ split/
├─ src/
│  ├─ split_data.py
│  ├─ train.py
│  └─ evaluate.py
├─ app/
│  └─ app.py
├─ checkpoints/
└─ results/
```

## 7. 实验结果样例

- A 组测试集准确率：待补充
- B 组测试集准确率：待补充
- 混淆矩阵：待补充
- Gradio 页面截图：待补充

> 本文件是项目初始骨架，实验完成后请把“待补充”替换成真实结果，不要编造数字。
