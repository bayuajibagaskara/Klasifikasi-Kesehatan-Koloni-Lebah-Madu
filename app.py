"""Dashboard klasifikasi kesehatan lebah madu dengan Grad-CAM."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

OUT_DIR = Path(__file__).parent / "outputs"
FILES = {"MobileNetV2": "mobilenet_v2.pt", "ResNet50": "resnet50.pt"}

to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


@st.cache_resource
def load_model(name):
    ckpt = torch.load(OUT_DIR / FILES[name], map_location="cpu", weights_only=True)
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


def preprocess(img):
    side = max(img.size)
    square = ImageOps.pad(img, (side, side), color=(0, 0, 0))
    return square.resize((224, 224), Image.BILINEAR)


def predict_with_cam(model, layer, img):
    store = {}
    hook = layer.register_forward_hook(lambda m, i, o: store.update(act=o))
    try:
        logits = model(to_tensor(img).unsqueeze(0))
    finally:
        hook.remove()
    probs = logits.softmax(1)[0]
    grad = torch.autograd.grad(logits[0, probs.argmax()], store["act"])[0]
    cam = F.relu((grad.mean(dim=(2, 3), keepdim=True) * store["act"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
    cam = (cam / (cam.max() + 1e-8)).detach().numpy()
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255
    overlay = (0.6 * np.array(img) + 0.4 * heat).astype(np.uint8)
    return probs.detach().numpy(), overlay


def main():
    st.set_page_config(page_title="Kesehatan Lebah Madu", page_icon="🐝", layout="wide")
    st.title("🐝 Klasifikasi Kesehatan Koloni Lebah Madu")
    st.caption("ResNet50 dan MobileNetV2 dengan Explainable AI (Grad-CAM)")

    name = st.sidebar.radio("Model", list(FILES))
    st.sidebar.info("Unggah foto close-up satu ekor lebah. Model tidak bisa menolak "
                    "gambar di luar 6 kelas, dan hasilnya bukan diagnosis koloni.")

    tab_predict, tab_compare = st.tabs(["Prediksi", "Perbandingan model"])

    with tab_predict:
        upload = st.file_uploader("Gambar lebah", type=["png", "jpg", "jpeg"])
        if upload:
            img = preprocess(ImageOps.exif_transpose(Image.open(upload)).convert("RGB"))
            model, layer, classes = load_model(name)
            probs, overlay = predict_with_cam(model, layer, img)
            best = int(probs.argmax())
            st.subheader(f"Prediksi: {classes[best]} ({probs[best]:.1%})")
            left, right = st.columns(2)
            left.image(img, caption="Input model", width=350)
            right.image(overlay, caption="Grad-CAM: merah = paling berpengaruh", width=350)
            st.bar_chart(pd.DataFrame({"probabilitas": probs}, index=classes), horizontal=True)

    with tab_compare:
        table = OUT_DIR / "perbandingan_model.csv"
        if table.exists():
            st.dataframe(pd.read_csv(table))
        for file in ["confusion_matrix.png", "kurva_training.png"]:
            if (OUT_DIR / file).exists():
                st.image(str(OUT_DIR / file))
        st.caption("Split acak per gambar: skor bisa terlalu optimistis untuk koloni baru.")


main()
