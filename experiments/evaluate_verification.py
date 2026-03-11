import os
import itertools
import random
import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.image_utils import load_rgb_image, list_images
from models.face_model import FaceEmbedder
from insightface.app import FaceAnalysis

app = FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0)

ORIG_DIR = "data/images/celeba/archive/img_align_celeba/img_align_celeba"
PROT_DIR = "experiments/protected_images"
OUT_DIR = "outputs/verification"
RANDOM_SEED = 42


def parse_identity(filename: str) -> str:
    # identity is the prefix before first "_"
    return filename.split("_")[0]

def read_identity_file(identity_file):
    """Read identity_CelebA.txt and return mapping of filename to person_id"""
    identity_map = {}
    count = 0
    with open(identity_file, 'r') as f:
        for line in f:
            if count >= 1000:  # Limit to first 1000 identities
                break
            count += 1
            parts = line.strip().split()
            filename = parts[0]
            person_id = int(parts[1])
            identity_map[filename] = person_id
    return identity_map

def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    os.makedirs(OUT_DIR, exist_ok=True)

    embedder = FaceEmbedder(device="cpu")
    filenames = list_images(ORIG_DIR)[:1000]

    emb_orig = {}
    emb_prot = {}
    # identities = {}
    identities = read_identity_file("data/images/celeba/archive/identity_CelebA.txt")
    
    for fname in filenames:
        orig_path = os.path.join(ORIG_DIR, fname)
        prot_path = os.path.join(PROT_DIR, "_8_" + fname)
        if not os.path.exists(prot_path):
            continue

        img_orig = load_rgb_image(orig_path)
        img_prot = load_rgb_image(prot_path)

        e1 = app.get(img_orig)
        e2 = app.get(img_prot)

        if e1 is None or e2 is None:
            continue
        
        # app.get() returns a list of Face objects, take the first one (largest face)
        if isinstance(e1, list):
            e1 = e1[0] if len(e1) > 0 else None
        if isinstance(e2, list):
            e2 = e2[0] if len(e2) > 0 else None
        
        if e1 is None or e2 is None:
            continue

        emb_orig[fname] = e1
        emb_prot[fname] = e2
        #identities[fname] = parse_identity(fname)

    valid_files = list(emb_orig.keys())
    print(f"Valid files: {len(valid_files)}")

    # same-person original vs original
    genuine_orig = []

    # same-person original vs protected
    genuine_prot = []

    # different-person original vs original
    imposter = []

    # group by identity
    by_id = {}
    for fname, ident in identities.items():
        by_id.setdefault(ident, []).append(fname)

    # genuine pairs
    for ident, files in by_id.items():
        if len(files) < 2:
            continue

        for f1, f2 in itertools.combinations(files, 2):
            try:
                sim_oo = embedder.cosine_similarity(emb_orig[f1].embedding, emb_orig[f2].embedding)
                genuine_orig.append(sim_oo)

                sim_op = embedder.cosine_similarity(emb_orig[f1].embedding, emb_prot[f2].embedding)
                genuine_prot.append(sim_op)
            except Exception as e:
                print(f"Error occurred while processing {f1} and {f2}: {e}")
                continue

    # imposter pairs
    all_pairs = list(itertools.combinations(valid_files, 2))
    random.shuffle(all_pairs)

    for f1, f2 in all_pairs:
        if identities[f1] != identities[f2]:
            sim = embedder.cosine_similarity(emb_orig[f1].embedding, emb_orig[f2].embedding)
            imposter.append(sim)
        if len(imposter) >= max(100, len(genuine_orig)):
            break

    genuine_orig = np.array(genuine_orig, dtype=np.float32)
    genuine_prot = np.array(genuine_prot, dtype=np.float32)
    imposter = np.array(imposter, dtype=np.float32)

    np.save(os.path.join(OUT_DIR, "genuine_orig.npy"), genuine_orig)
    np.save(os.path.join(OUT_DIR, "genuine_prot.npy"), genuine_prot)
    np.save(os.path.join(OUT_DIR, "imposter.npy"), imposter)

    # simple threshold
    threshold = 0.5
    genuine_accept_orig = (genuine_orig >= threshold).mean() if len(genuine_orig) > 0 else 0
    genuine_accept_prot = (genuine_prot >= threshold).mean() if len(genuine_prot) > 0 else 0
    imposter_accept = (imposter >= threshold).mean() if len(imposter) > 0 else 0

    print(f"Genuine accept rate (orig-orig): {genuine_accept_orig:.4f}")
    print(f"Genuine accept rate (orig-prot): {genuine_accept_prot:.4f}")
    print(f"Imposter accept rate: {imposter_accept:.4f}")

    # histogram
    plt.figure(figsize=(7, 5))
    if len(genuine_orig) > 0:
        plt.hist(genuine_orig, bins=20, alpha=0.6, label="Genuine orig-orig")
    if len(genuine_prot) > 0:
        plt.hist(genuine_prot, bins=20, alpha=0.6, label="Genuine orig-prot")
    if len(imposter) > 0:
        plt.hist(imposter, bins=20, alpha=0.6, label="Imposter")
    plt.axvline(threshold, linestyle="--")
    plt.xlabel("Cosine similarity")
    plt.ylabel("Count")
    plt.title("Verification Similarity Distributions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "verification_hist.png"), dpi=200)
    plt.close()

    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"Num genuine orig-orig pairs: {len(genuine_orig)}\n")
        f.write(f"Num genuine orig-prot pairs: {len(genuine_prot)}\n")
        f.write(f"Num imposter pairs: {len(imposter)}\n")
        f.write(f"Threshold: {threshold}\n")
        f.write(f"Genuine accept rate (orig-orig): {genuine_accept_orig:.6f}\n")
        f.write(f"Genuine accept rate (orig-prot): {genuine_accept_prot:.6f}\n")
        f.write(f"Imposter accept rate: {imposter_accept:.6f}\n")

    print(f"Saved verification results to: {OUT_DIR}")


if __name__ == "__main__":
    main()