"""
Optional LOCAL image model (PyTorch) + Grad-CAM heatmap.

* A small CNN trained on PneumoniaMNIST (chest X-ray: normal vs pneumonia).
* Train it once with:  python scripts/train_cnn.py
* If models/pneumonia_cnn.pt does not exist, the app simply skips this tool
  and uses Gemini Flash only (fallback logic).

Grad-CAM (Selvaraju et al., 2017, https://arxiv.org/abs/1610.02391):
  look at the gradients of the predicted class w.r.t. the last conv layer
  -> they tell us WHICH pixels pushed the model to that decision.
"""
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "pneumonia_cnn.pt"
CLASSES = ["normal", "pneumonia"]
IMG_SIZE = 64


def is_available() -> bool:
    if not MODEL_PATH.exists():
        return False
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def build_model():
    import torch.nn as nn

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),   # 32x32
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),  # 16x16
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),                   # last conv -> Grad-CAM
            )
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Linear(64, len(CLASSES))

        def forward(self, x):
            x = self.features(x)
            return self.classifier(self.pool(x).flatten(1))

    return SmallCNN()


def preprocess(path_or_pil):
    import torch
    img = path_or_pil if isinstance(path_or_pil, Image.Image) else Image.open(path_or_pil)
    img = img.convert("L").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr)[None, None]  # shape (1, 1, H, W)


_MODEL = None


def _load():
    global _MODEL
    if _MODEL is None:
        import torch
        model = build_model()
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
        model.eval()
        _MODEL = model
    return _MODEL


def predict_with_gradcam(image_path: str, out_path: str | None = None, model=None):
    """Returns {label, confidence, probabilities, gradcam_path}."""
    import torch
    model = model or _load()
    x = preprocess(image_path)

    activations, gradients = {}, {}
    last_conv = model.features[-1]   # output of the last conv block (after ReLU)
    h1 = last_conv.register_forward_hook(lambda m, i, o: activations.update(a=o))
    h2 = last_conv.register_full_backward_hook(lambda m, gi, go: gradients.update(g=go[0]))

    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0].detach()
    idx = int(probs.argmax())
    model.zero_grad()
    logits[0, idx].backward()
    h1.remove()
    h2.remove()

    # Grad-CAM = ReLU( sum_k  mean(gradient_k) * activation_k )
    weights = gradients["g"].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations["a"]).sum(dim=1))[0].detach().numpy()
    cam = cam / (cam.max() + 1e-8)

    gradcam_path = None
    if out_path:
        gradcam_path = save_overlay(image_path, cam, out_path)

    return {
        "label": CLASSES[idx],
        "confidence": round(float(probs[idx]), 3),
        "probabilities": {c: round(float(p), 3) for c, p in zip(CLASSES, probs)},
        "gradcam_path": gradcam_path,
    }


def save_overlay(image_path, cam, out_path, size=256):
    """Red heatmap on top of the grey image."""
    base = Image.open(image_path).convert("RGB").resize((size, size))
    heat = Image.fromarray(np.uint8(cam * 255)).resize((size, size), Image.BILINEAR)
    heat_arr = np.asarray(heat, dtype=np.float32) / 255.0
    color = np.zeros((size, size, 3), dtype=np.float32)
    color[..., 0] = 255 * heat_arr               # red channel = importance
    color[..., 1] = 80 * heat_arr
    blended = (0.6 * np.asarray(base, dtype=np.float32) + 0.4 * color).clip(0, 255).astype(np.uint8)
    Image.fromarray(blended).save(out_path)
    return out_path
