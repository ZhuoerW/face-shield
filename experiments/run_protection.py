import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import cv2
from tqdm import tqdm

from models.face_model import FaceEmbedder
from utils.image_utils import load_image, save_rgb_image, preprocess_image, postprocess_tensor
from attacks.simple_protection import SimpleProtection
from attacks.pgd_identity_attack import PGDEmbeddingProtection
import numpy as np

embedder = FaceEmbedder(device="cpu")

from torchvision.datasets import CelebA
from torchvision import transforms
from torch.utils.data import DataLoader

# Create output directory for protected images
output_dir = "experiments/protected_images"
os.makedirs(output_dir, exist_ok=True)

# Option A: iterate over raw files (original behavior)
data_dir = "data/images/celeba/archive/img_align_celeba/img_align_celeba"
files = sorted(os.listdir(data_dir))

# Debug: print total files and filtered images
image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
print(f"Total files in directory: {len(files)}")
print(f"Image files found: {len(image_files)}")

results = []
saved_count = 0

for f in tqdm(image_files[:1000]):
    path = os.path.join(data_dir, f)
    orig_rgb = load_image(path)
    
    if orig_rgb is None:
        print(f"Warning: Could not load image {f}")
        continue
    
    print(f"Loaded image {f}, shape: {orig_rgb.shape}")

    
    print(f"Got embedding for {f}")

    img = preprocess_image(orig_rgb)
    protection = PGDEmbeddingProtection(model=embedder)
    x_adv, sim_before, sim_after = protection.protect(img)
    prot_rgb = postprocess_tensor(x_adv, orig_rgb.shape)
    save_rgb_image(os.path.join(output_dir, "_8_" + f), prot_rgb)
    results.append(sim_after)

print(results)
if len(results) == 0:
    print("Error: No valid results found. Check image loading and embedding extraction.")
else:
    print("Average similarity after protection:", sum(results) / len(results))
    print(f"Protected images saved to: {output_dir}")