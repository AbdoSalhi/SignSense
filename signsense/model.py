"""One preprocessing implementation shared by training, evaluation and inference."""
import random
import numpy as np
import torch
from torch import nn
from torchvision import models, transforms as T

PREPROCESS = {"size": 96, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225], "resize": "bilinear", "crop": "whole_sign"}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for(value="auto"):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def yolo_device(device):
    """Ultralytics CUDA devices use numeric indices, e.g. 0, rather than cuda."""
    return str(device.index or 0) if device.type == "cuda" else str(device)


def transform(cfg=None, training=False):
    cfg = cfg or PREPROCESS
    ops = [T.Resize((cfg["size"], cfg["size"]), interpolation=T.InterpolationMode.BILINEAR)]
    if training:
        ops += [T.RandomApply([T.ColorJitter(brightness=.2, contrast=.2, saturation=.1)], p=.6),
                T.RandomRotation(8), T.RandomPerspective(distortion_scale=.12, p=.2),
                T.RandomApply([T.GaussianBlur(3, sigma=(.1, 1.0))], p=.15)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])


def build_classifier(pretrained=False):
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 43)
    return model


def load_classifier(path, device):
    # Only load locally trained, trusted checkpoints. weights_only avoids arbitrary pickle code.
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("class_ids") != list(range(43)) or ckpt.get("architecture") != "mobilenet_v3_small":
        raise ValueError("Incompatible classifier: expected MobileNetV3-Small, official IDs 0..42")
    cfg = ckpt["preprocess"]
    if cfg.get("crop") != "whole_sign" or cfg.get("resize") != "bilinear":
        raise ValueError("Unsupported classifier preprocessing")
    model = build_classifier()
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), transform(cfg), ckpt
