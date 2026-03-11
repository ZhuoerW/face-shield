from insightface.app import FaceAnalysis
import cv2
import numpy as np
import os
from tqdm import tqdm
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.image_utils import list_images
app = FaceAnalysis(providers=['CPUExecutionProvider'])
app.prepare(ctx_id=0)


def cosine_similarity(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return np.dot(a, b)


original_dir = "data/images/celeba/archive/img_align_celeba/img_align_celeba"
protected_dir = "experiments/protected_images"

files = list_images(original_dir)[:1000]

similarities = []

for f in tqdm(files):

    orig = cv2.imread(os.path.join(original_dir, f))
    prot = cv2.imread(os.path.join(protected_dir, "_8_" + f))

    orig = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
    prot = cv2.cvtColor(prot, cv2.COLOR_BGR2RGB)

    face1 = app.get(orig)
    face2 = app.get(prot)

    if len(face1) == 0 or len(face2) == 0:
        continue

    emb1 = face1[0].embedding
    emb2 = face2[0].embedding

    sim = cosine_similarity(emb1, emb2)

    similarities.append(sim)

similarities = np.array(similarities)

print("Average similarity:", similarities.mean())
print("Min similarity:", similarities.min())
print("Max similarity:", similarities.max())