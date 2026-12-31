"""A/B 两组迁移学习训练脚本。

A 组：ImageNet 预训练 ResNet18，冻结主干，只训练最后分类层，不做数据增强。
B 组：加载 A 组模型，解冻 layer4 和最后分类层，训练时加数据增强。
"""

import argparse
import csv
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(mode: str):
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    eval_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ]
    )

    if mode == "A":
        # A 组不增强：训练、验证、测试使用同样的确定性变换
        train_transform = eval_transform
    else:
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(10),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return train_transform, eval_transform


def build_model(num_classes: int):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return correct / total if total else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["A", "B"], required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("使用设备：", device)

    train_transform, eval_transform = build_transforms(args.mode)
    data_dir = Path("data/split")
    if not data_dir.exists():
        raise SystemExit("找不到 data/split，请先运行 python src/split_data.py")

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_transform)
    if len(train_ds.classes) != 4:
        raise SystemExit(f"类别数不是 4，而是 {train_ds.classes}")
    if train_ds.classes != val_ds.classes:
        raise SystemExit("train 和 val 的类别顺序不一致，请检查目录。")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = build_model(len(train_ds.classes))
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "A":
        # 冻结整个主干，只让最后的分类层更新
        for param in model.parameters():
            param.requires_grad = False
        for param in model.fc.parameters():
            param.requires_grad = True
        optimizer = torch.optim.AdamW(
            model.fc.parameters(), lr=1e-3, weight_decay=1e-4
        )
        out_path = ckpt_dir / "A_baseline.pth"
    else:
        # B 组从 A 组继续：解冻 layer4 和分类层
        a_path = ckpt_dir / "A_baseline.pth"
        if not a_path.exists():
            raise SystemExit("找不到 checkpoints/A_baseline.pth，请先跑 A 组。")
        ckpt = torch.load(a_path, map_location="cpu")
        if ckpt["classes"] != train_ds.classes:
            raise SystemExit("A 组模型的类别顺序与当前数据不一致。")
        model.load_state_dict(ckpt["state_dict"])
        for param in model.parameters():
            param.requires_grad = False
        for param in model.layer4.parameters():
            param.requires_grad = True
        for param in model.fc.parameters():
            param.requires_grad = True
        params = list(model.layer4.parameters()) + list(model.fc.parameters())
        optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
        out_path = ckpt_dir / "B_finetune.pth"

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / f"train_log_{args.mode}.csv"
    log_rows = []
    best_acc = -1.0
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)

        train_loss = running_loss / max(seen, 1)
        val_acc = evaluate(model, val_loader, device)
        log_rows.append(
            {"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc}
        )
        print(
            f"[{args.mode}] epoch {epoch}/{args.epochs} "
            f"train_loss={train_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": train_ds.classes,
                    "mode": args.mode,
                    "val_acc": best_acc,
                    "epoch": best_epoch,
                    "seed": args.seed,
                },
                out_path,
            )

    with log_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["epoch", "train_loss", "val_acc"]
        )
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"最佳验证准确率：{best_acc:.4f}（第 {best_epoch} 轮）")
    print("已保存模型：", out_path)
    print("训练日志：", log_path)


if __name__ == "__main__":
    main()
