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


LABELS = {
    "healthy": "Sehat",
    "few varrao, hive beetles": "Sedikit varroa & kumbang",
    "Varroa, Small Hive Beetles": "Varroa & kumbang sarang",
    "ant problems": "Gangguan semut",
    "hive being robbed": "Sarang dijarah",
    "missing queen": "Ratu hilang",
}

CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Nunito+Sans:wght@400;700&display=swap');
.stApp p, .stApp label, .stApp li {font-family:'Nunito Sans',sans-serif}
.stApp h1, .stApp h3, .comb b {font-family:'Bricolage Grotesque',sans-serif}
.block-container {max-width:1080px}
.st-key-panel {background:#fff5d6; border-radius:24px; padding:1.5rem}
.st-key-panel p, .st-key-panel label {color:#2a1c0d}
[data-testid="stFileUploaderDropzone"] {border:3px dashed #a94a16}
.comb {display:grid; grid-template-columns:repeat(3,1fr); gap:10px}
.comb div {aspect-ratio:.866; clip-path:polygon(50% 0,100% 25%,100% 75%,50% 100%,0 75%,0 25%);
  display:flex; flex-direction:column; justify-content:center; align-items:center;
  text-align:center; padding:.5rem; font-size:.8rem; line-height:1.25; background:#24584a; color:#fff5d6}
.comb div.top {background:#f4b32b; color:#2a1c0d}
.comb b {font-size:1.4rem}
</style>"""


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
    return probs.detach().numpy(), heat


def honeycomb(classes, probs):
    cells = ""
    for key, label in LABELS.items():
        value, top = "–", ""
        if probs is not None:
            i = classes.index(key)
            value = f"{probs[i]:.1%}"
            top = "top" if i == probs.argmax() else ""
        cells += f'<div class="{top}"><b>{value}</b>{label}</div>'
    st.markdown(f'<div class="comb">{cells}</div>', unsafe_allow_html=True)


def main():
    st.set_page_config(page_title="Periksa Lebah", page_icon="🐝", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Periksa kondisi lebah madumu")
    st.write("Unggah satu foto close-up lebah. Dua model akan menilai kondisinya dan "
             "menunjukkan bagian gambar yang mereka perhatikan. Hanya cocok untuk foto "
             "yang mirip data latih, dan bukan alat diagnosis.")

    left, right = st.columns(2, gap="large")
    with left, st.container(key="panel"):
        upload = st.file_uploader("Pilih foto lebah", type=["png", "jpg", "jpeg"])
        picture = st.empty()
        opacity = st.slider("Ketebalan heatmap", 0, 100, 45) / 100

    with right:
        name = st.radio("Model", list(FILES), horizontal=True)
        if not upload:
            st.subheader("Hasil akan muncul di sini")
            honeycomb(None, None)
        else:
            img = preprocess(ImageOps.exif_transpose(Image.open(upload)).convert("RGB"))
            results = {}
            for n in FILES:
                model, layer, classes = load_model(n)
                results[n] = (classes, *predict_with_cam(model, layer, img))
            classes, probs, heat = results[name]
            overlay = ((1 - opacity) * np.array(img) + opacity * heat).astype(np.uint8)
            picture.image(overlay, width="stretch")
            best = int(probs.argmax())
            st.subheader(f"{LABELS[classes[best]]} ({probs[best]:.1%})")
            agree = len({int(r[1].argmax()) for r in results.values()}) == 1
            st.write("Kedua model sepakat." if agree else
                     "Kedua model berbeda pendapat. Periksa lebahnya secara langsung.")
            honeycomb(classes, probs)

    st.divider()
    st.subheader("Perbandingan model pada data uji")
    table = OUT_DIR / "perbandingan_model.csv"
    if table.exists():
        st.dataframe(pd.read_csv(table), hide_index=True)
    if (OUT_DIR / "confusion_matrix.png").exists():
        st.image(str(OUT_DIR / "confusion_matrix.png"))
    st.caption("Data dibagi acak per gambar, jadi hasil pada koloni baru bisa lebih rendah.")


main()