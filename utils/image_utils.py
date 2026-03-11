import cv2
import torch
import numpy as np
import os
import torch.nn.functional as F

def load_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def to_tensor(img):
    img = img / 255.0
    img = torch.tensor(img).permute(2, 0, 1).float()
    return img.unsqueeze(0)

def preprocess_image(img_rgb: np.ndarray) -> torch.Tensor:
    """
    Input: H x W x 3 uint8 RGB
    Output: 1 x 3 x 160 x 160 float32 in [0,1]
    """
    img = cv2.resize(img_rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    x = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return x

def tensor_to_image(t):
    img = t.squeeze().permute(1, 2, 0).cpu().numpy()
    img = (img * 255).astype(np.uint8)
    return img

def load_rgb_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def save_rgb_image(path: str, img_rgb: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(path, img_bgr)


def list_images(folder: str):
    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    return sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(valid_exts)
    ])

def postprocess_tensor(x: torch.Tensor, original_shape: tuple[int, int, int]) -> np.ndarray:
    """
    Input: 1 x 3 x 160 x 160 in [0,1]
    Output: original H x W x 3 uint8 RGB
    """
    img = x.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

    h, w = original_shape[:2]
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    return img


def total_variation(x: torch.Tensor) -> torch.Tensor:
    tv_h = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    tv_w = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return tv_h + tv_w


def cosine_similarity_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=1)