const $ = (id) => document.getElementById(id);
const LABELS = {
  "healthy": "Sehat",
  "few varrao, hive beetles": "Sedikit varroa & kumbang",
  "Varroa, Small Hive Beetles": "Varroa & kumbang sarang",
  "ant problems": "Gangguan semut",
  "hive being robbed": "Sarang dijarah",
  "missing queen": "Ratu hilang",
};
let data = null;
let model = "MobileNetV2";

const best = (name) => Object.entries(data.models[name].probs).sort((a, b) => b[1] - a[1])[0];

function drawComb(probs, top) {
  $("comb").innerHTML = Object.entries(LABELS).map(([key, label]) => {
    const value = probs ? (probs[key] * 100).toFixed(1) + "%" : "–";
    return `<li class="${key === top ? "top" : ""}"><b>${value}</b>${label}</li>`;
  }).join("");
}

function render() {
  if (!data) return drawComb();
  const [key, p] = best(model);
  $("verdict").textContent = `${LABELS[key]} (${(p * 100).toFixed(1)}%)`;
  $("agree").textContent = best("MobileNetV2")[0] === best("ResNet50")[0]
    ? "Kedua model sepakat."
    : "Kedua model berbeda pendapat. Periksa lebahnya secara langsung.";
  $("photo").src = data.image;
  $("heat").src = data.models[model].heatmap;
  $("viewer").hidden = false;
  drawComb(data.models[model].probs, key);
}

async function send(file) {
  if (!file) return;
  $("status").textContent = "Memeriksa foto…";
  const body = new FormData();
  body.append("image", file);
  try {
    const res = await fetch("/predict", { method: "POST", body });
    if (res.status === 413) throw new Error("Ukuran file lebih dari 8 MB.");
    const json = await res.json();
    if (!res.ok) throw new Error(json.error);
    data = json;
    $("status").textContent = `Selesai: ${file.name}`;
    render();
  } catch (err) {
    $("status").textContent = `Foto belum bisa diperiksa. ${err.message}`;
  }
}

$("file").addEventListener("change", (e) => send(e.target.files[0]));
["dragover", "dragleave", "drop"].forEach((type) =>
  $("drop").addEventListener(type, (e) => {
    e.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") send(e.dataTransfer.files[0]);
  }));
$("opacity").addEventListener("input", (e) => ($("heat").style.opacity = e.target.value / 100));
$("heat").style.opacity = 0.45;
document.querySelectorAll("[data-model]").forEach((button) =>
  button.addEventListener("click", () => {
    model = button.dataset.model;
    document.querySelectorAll("[data-model]").forEach((b) => b.setAttribute("aria-pressed", b === button));
    render();
  }));
render();
