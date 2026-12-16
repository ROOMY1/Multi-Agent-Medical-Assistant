"""
OPTIONAL: train the small local CNN on PneumoniaMNIST (CPU is fine, ~2-5 min).
It becomes the image agent's fallback model and gives Grad-CAM heatmaps.

Run:  python scripts/train_cnn.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from medmnist import PneumoniaMNIST  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import transforms  # noqa: E402

from tools.local_cnn import IMG_SIZE, MODEL_PATH, build_model  # noqa: E402

transform = transforms.Compose([transforms.Grayscale(), transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])


def loader(split, shuffle):
    ds = PneumoniaMNIST(split=split, download=True, size=IMG_SIZE, transform=transform, root=str(ROOT / "data"))
    return DataLoader(ds, batch_size=64, shuffle=shuffle)


def f1_macro(y_true, y_pred):
    scores = []
    for c in (0, 1):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return float(np.mean(scores))


def evaluate(model, data):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in data:
            preds.append(model(x).argmax(1).numpy())
            labels.append(y.squeeze(1).numpy())
    return f1_macro(np.concatenate(labels), np.concatenate(preds))


def main(epochs=5):
    torch.manual_seed(0)
    train, val, test = loader("train", True), loader("val", False), loader("test", False)
    model = build_model()
    # PneumoniaMNIST has ~3x more pneumonia than normal -> weight the loss
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([2.9, 1.0]))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best = 0.0
    for epoch in range(epochs):
        model.train()
        for x, y in train:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y.squeeze(1).long())
            loss.backward()
            optimizer.step()
        val_f1 = evaluate(model, val)
        print(f"epoch {epoch + 1}: loss={loss.item():.3f}  val macro-F1={val_f1:.3f}")
        if val_f1 > best:
            best = val_f1
            MODEL_PATH.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)

    model.load_state_dict(torch.load(MODEL_PATH))
    print(f"TEST macro-F1 = {evaluate(model, test):.3f}  (saved to {MODEL_PATH})")


if __name__ == "__main__":
    main()
