"""Backend Flask: prediksi ResNet50 dan MobileNetV2 beserta Grad-CAM."""
import base64
import io
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import nn
from torchvision import models, transforms

OUT_DIR = Path(__file__).parent.parent / "outputs"
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


def load_model(name, filename):
    ckpt = torch.load(OUT_DIR / filename, map_location="cpu", weights_only=True)
    classes = ckpt["classes"]
    if name == "ResNet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, len(classes))
        layer = model.layer4[-1]
    else:
        model = models.mobilenet_v2()
        model.classifier[1] = nn.Linear(model.last_channel, len(classes))
        layer = model.features[-1]
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), layer, classes


MODELS = {n: load_model(n, f) for n, f in
          [("MobileNetV2", "mobilenet_v2.pt"), ("ResNet50", "resnet50.pt")]}


def data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyze(model, layer, classes, x):
    store = {}
    hook = layer.register_forward_hook(lambda m, i, o: store.update(act=o))
    try:
        logits = model(x)
    finally:
        hook.remove()
    probs = logits.softmax(1)[0]
    grad = torch.autograd.grad(logits[0, probs.argmax()], store["act"])[0]
    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    return {"heatmap": data_url(Image.fromarray(heat)),
            "probs": dict(zip(classes, probs.detach().tolist()))}


@app.get("/")
def index():
    path = OUT_DIR / "perbandingan_model.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    return render_template("index.html", rows=rows)


@app.get("/hasil/<name>")
def result_image(name):
    return send_from_directory(OUT_DIR, name if name.endswith(".png") else "")


@app.post("/predict")
def predict():
    file = request.files.get("image")
    try:
        img = ImageOps.exif_transpose(Image.open(file.stream)).convert("RGB")
    except (AttributeError, UnidentifiedImageError, OSError):
        return jsonify(error="File tidak terbaca. Pilih gambar PNG atau JPG."), 400
    side = max(img.size)
    img = ImageOps.pad(img, (side, side), color=(0, 0, 0)).resize((224, 224), Image.BILINEAR)
    x = to_tensor(img).unsqueeze(0)
    return jsonify(image=data_url(img),
                   models={n: analyze(*m, x) for n, m in MODELS.items()})


if __name__ == "__main__":
    app.run(port=5000)
