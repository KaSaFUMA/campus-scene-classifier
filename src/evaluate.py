"""在测试集上评估 A/B 模型，输出准确率、Macro-F1、混淆矩阵。"""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CN_NAMES = {
    "teaching_building": "教学楼",
    "library": "图书馆",
    "canteen": "食堂",
    "sports_field": "运动场",
}


def build_model(num_classes: int):
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["A", "B"], required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    ckpt_path = Path(
        "checkpoints/A_baseline.pth"
        if args.mode == "A"
        else "checkpoints/B_finetune.pth"
    )
    if not ckpt_path.exists():
        raise SystemExit(f"找不到模型文件：{ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    class_names = ckpt["classes"]
    if len(class_names) != 4:
        raise SystemExit(f"模型类别不是 4 类：{class_names}")

    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    test_ds = datasets.ImageFolder("data/split/test", transform=transform)
    if test_ds.classes != class_names:
        raise SystemExit(
            f"测试集类别顺序与模型不一致：{test_ds.classes} vs {class_names}"
        )

    loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    y_true = []
    y_pred = []
    confidences = []
    paths = []
    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            confidences.extend(probs.max(dim=1).values.cpu().tolist())
            start = i * args.batch_size
            end = start + len(labels)
            paths.extend([sample[0] for sample in test_ds.samples[start:end]])

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / f"metrics_{args.mode}.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "mode",
                "class",
                "precision",
                "recall",
                "f1",
                "support",
                "accuracy",
                "macro_f1",
            ]
        )
        for i, cls in enumerate(class_names):
            row = report[str(i)]
            writer.writerow(
                [
                    args.mode,
                    cls,
                    round(row["precision"], 4),
                    round(row["recall"], 4),
                    round(row["f1-score"], 4),
                    row["support"],
                    "",
                    "",
                ]
            )
        writer.writerow(
            [
                args.mode,
                "ALL",
                "",
                "",
                "",
                len(y_true),
                round(accuracy, 4),
                round(macro_f1, 4),
            ]
        )

    with (results_dir / f"predictions_{args.mode}.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "pred", "confidence"])
        for path, true, pred, conf in zip(paths, y_true, y_pred, confidences):
            writer.writerow(
                [
                    Path(path).as_posix(),
                    class_names[true],
                    class_names[pred],
                    round(conf, 4),
                ]
            )

    # 混淆矩阵图
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams["font.sans-serif"] = [
            "SimHei",
            "Microsoft YaHei",
            "Arial Unicode MS",
        ]
        plt.rcParams["axes.unicode_minus"] = False
        labels_cn = [CN_NAMES.get(c, c) for c in class_names]
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels_cn)))
        ax.set_yticks(range(len(labels_cn)))
        ax.set_xticklabels(labels_cn, rotation=30, ha="right")
        ax.set_yticklabels(labels_cn)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(f"{args.mode} 组测试集混淆矩阵")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(results_dir / f"confusion_{args.mode}.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("未安装 matplotlib，跳过混淆矩阵图。")

    print(f"[{args.mode}] 测试集 accuracy={accuracy:.4f} macro_f1={macro_f1:.4f}")
    print(f"指标：{results_dir / f'metrics_{args.mode}.csv'}")
    print(f"逐图预测：{results_dir / f'predictions_{args.mode}.csv'}")
    print(f"混淆矩阵：{results_dir / f'confusion_{args.mode}.png'}")


if __name__ == "__main__":
    main()
