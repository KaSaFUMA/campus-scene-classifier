"""按 4 类各 40 张，分成 28/6/6，并生成统计图和样例图。"""

import argparse
import csv
import random
import shutil
from pathlib import Path

from PIL import Image, ImageOps


CLASSES = [
    ("teaching_building", "教学楼"),
    ("library", "图书馆"),
    ("canteen", "食堂"),
    ("sports_field", "运动场"),
]
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def make_figures(source: Path, results: Path, split_counts: list[dict]):
    """如果安装了 matplotlib，就生成类别数量图和样例图。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("未安装 matplotlib，跳过统计图/样例图。")
        return

    results.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False

    # 类别数量图：每类训练/验证/测试张数
    classes_cn = [row["class_cn"] for row in split_counts]
    x = list(range(len(classes_cn)))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for offset, key, label, color in [
        (-width, "train", "训练", "#4C78A8"),
        (0, "val", "验证", "#F58518"),
        (width, "test", "测试", "#54A24B"),
    ]:
        ax.bar(
            [i + offset for i in x],
            [row[key] for row in split_counts],
            width,
            label=label,
            color=color,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(classes_cn)
    ax.set_ylabel("图片数量")
    ax.set_title("各类别训练/验证/测试图片数量")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "class_counts.png", dpi=150)
    plt.close(fig)

    # 样例图：每类 4 张
    fig, axes = plt.subplots(4, 4, figsize=(9, 9))
    for row_idx, (class_en, class_cn) in enumerate(CLASSES):
        files = sorted((source / class_en).glob("*"))
        files = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
        for col_idx in range(4):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(files):
                img = ImageOps.exif_transpose(Image.open(files[col_idx])).convert("RGB")
                ax.imshow(img)
            if col_idx == 0:
                ax.set_title(class_cn, loc="left", fontsize=11)
    fig.suptitle("4 类校园场景样例", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(results / "sample_grid.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/raw")
    parser.add_argument("--out", default="data/split")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source = Path(args.source)
    out = Path(args.out)
    results = Path("results")

    if not source.exists():
        raise SystemExit(f"找不到 {source}。请先建立 data/raw 下 4 个类别文件夹。")

    class_dirs = sorted(p for p in source.iterdir() if p.is_dir())
    expected = {name for name, _ in CLASSES}
    actual = {p.name for p in class_dirs}
    if actual != expected:
        raise SystemExit(
            f"data/raw 下的类别文件夹必须正好是 {sorted(expected)}，"
            f"现在看到的是 {sorted(actual)}。"
        )

    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} 已存在。确认要重做时，加 --force。")
        shutil.rmtree(out)

    rng = random.Random(42)
    records = []
    split_counts = []

    for class_en, class_cn in CLASSES:
        files = sorted(
            p for p in (source / class_en).iterdir() if p.suffix.lower() in IMAGE_EXTS
        )
        if len(files) != args.per_class:
            raise SystemExit(
                f"{class_en} 现在有 {len(files)} 张，必须恰好 {args.per_class} 张。"
                "请先筛掉废图，不要用夜景/被挡/模糊图凑数。"
            )

        # 先给每类单独打乱，再取前 28/6/6，保证每类比例一致。
        rng.shuffle(files)
        n = len(files)
        n_train = int(round(n * 0.7))
        n_val = (n - n_train) // 2
        n_test = n - n_train - n_val
        parts = {
            "train": files[:n_train],
            "val": files[n_train : n_train + n_val],
            "test": files[n_train + n_val :],
        }

        for split_name, split_files in parts.items():
            target_dir = out / split_name / class_en
            target_dir.mkdir(parents=True, exist_ok=True)
            for src in split_files:
                dst = target_dir / src.name
                shutil.copy2(src, dst)
                records.append(
                    {
                        "path": dst.relative_to(out.parent).as_posix(),
                        "label": class_en,
                        "split": split_name,
                    }
                )

        split_counts.append(
            {
                "class_en": class_en,
                "class_cn": class_cn,
                "train": n_train,
                "val": n_val,
                "test": n_test,
                "total": n,
            }
        )

    with (out / "split.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split"])
        writer.writeheader()
        writer.writerows(records)

    results.mkdir(parents=True, exist_ok=True)
    with (results / "split_counts.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_en", "class_cn", "train", "val", "test", "total"],
        )
        writer.writeheader()
        writer.writerows(split_counts)

    make_figures(source, results, split_counts)

    print("划分完成：")
    for row in split_counts:
        print(
            f"  {row['class_cn']}({row['class_en']}): "
            f"train={row['train']}, val={row['val']}, test={row['test']}, "
            f"total={row['total']}"
        )
    print(f"划分记录：{out / 'split.csv'}")
    print(f"统计表：{results / 'split_counts.csv'}")
    if (results / "class_counts.png").exists():
        print(f"统计图：{results / 'class_counts.png'}")
    if (results / "sample_grid.png").exists():
        print(f"样例图：{results / 'sample_grid.png'}")


if __name__ == "__main__":
    main()
