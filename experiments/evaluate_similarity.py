import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from utils.image_utils import load_rgb_image, list_images
from models.face_model import FaceEmbedder
from models.face_model_simple import FaceEmbedderSimple

ORIG_DIR = "data/images/celeba/archive/img_align_celeba/img_align_celeba"
PROT_DIR = "experiments/protected_images"
OUT_DIR = "outputs/metrics"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    embedder = FaceEmbedderSimple()
    filenames = list_images(ORIG_DIR)[:100]

    similarities = []
    valid_files = []

    for fname in tqdm(filenames, desc="Evaluating similarity"):
        orig_path = os.path.join(ORIG_DIR, fname)
        prot_path = os.path.join(PROT_DIR, "_6_" + fname)

        if not os.path.exists(prot_path):
            continue

        img_orig = load_rgb_image(orig_path)
        img_prot = load_rgb_image(prot_path)

        emb1 = embedder.get_embedding(img_orig)
        emb2 = embedder.get_embedding(img_prot)

        if emb1 is None or emb2 is None:
            print(f"Skip {fname}: face not detected")
            continue

        sim = embedder.cosine_similarity(emb1, emb2)
        similarities.append(sim)
        valid_files.append(fname)

    similarities = np.array(similarities, dtype=np.float32)

    np.save(os.path.join(OUT_DIR, "similarities_6.npy"), similarities)

    with open(os.path.join(OUT_DIR, "similarities_6.csv"), "w", encoding="utf-8") as f:
        f.write("filename,cosine_similarity\n")
        for fname, sim in zip(valid_files, similarities):
            f.write(f"{fname},{sim:.6f}\n")

    print(f"Num valid pairs: {len(similarities)}")
    print(f"Average similarity: {similarities.mean():.4f}")
    print(f"Min similarity: {similarities.min():.4f}")
    print(f"Max similarity: {similarities.max():.4f}")

    plt.figure(figsize=(6, 4))
    plt.hist(similarities, bins=20)
    plt.xlabel("Cosine similarity")
    plt.ylabel("Count")
    plt.title("Original vs Protected Similarity")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "similarity_hist_6.png"), dpi=200)
    plt.close()

    print(f"Saved outputs to: {OUT_DIR}")


if __name__ == "__main__":
    main()