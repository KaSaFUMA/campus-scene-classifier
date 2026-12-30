"""校园场景分类 Gradio 页面。模型未训练时自动显示占位结果。"""

from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision import models, transforms

import gradio as gr


CN_NAMES = {
    "teaching_building": "教学楼",
    "library": "图书馆",
    "canteen": "食堂",
    "sports_field": "运动场",
}
PLACEHOLDER = {
    "教学楼": 0.40,
    "图书馆": 0.30,
    "食堂": 0.20,
    "运动场": 0.10,
}


def load_checkpoint():
    # 优先用 B 组；没有就退回 A 组；都没有就返回空
    for path in [Path("checkpoints/B_finetune.pth"), Path("checkpoints/A_baseline.pth")]:
        if path.exists():
            ckpt = torch.load(path, map_location="cpu")
            model = models.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, len(ckpt["classes"]))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            return model, ckpt["classes"], path
    return None, [], None


MODEL, CLASSES, MODEL_PATH = load_checkpoint()
TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        ),
    ]
)


def predict(image):
    if image is None:
        return {}
    if MODEL is None:
        return PLACEHOLDER

    image = ImageOps.exif_transpose(image).convert("RGB")
    tensor = TRANSFORM(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(MODEL(tensor), dim=1)[0]
        top_probs, top_indices = torch.topk(probs, k=min(3, len(CLASSES)))
    return {
        CN_NAMES.get(CLASSES[idx.item()], CLASSES[idx.item()]): round(
            prob.item(), 4
        )
        for prob, idx in zip(top_probs, top_indices)
    }


desc = "4 类：教学楼、图书馆、食堂、运动场。"
if MODEL is None:
    desc += " 当前没有模型文件，页面先显示占位结果。"
else:
    desc += f" 当前模型：{MODEL_PATH.as_posix()}"

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="上传校园场景图片"),
    outputs=gr.Label(num_top_classes=3, label="Top-3 预测"),
    title="校园场景图像分类 Demo",
    description=desc,
)

if __name__ == "__main__":
    demo.launch()
