import insightface
import numpy as np
import torch

class FaceEmbedderSimple:
    def __init__(self):
        self.app = insightface.app.FaceAnalysis(
            providers=["CPUExecutionProvider"]
        )
        self.app.prepare(ctx_id=0)

    def get_embedding(self, image):
        faces = self.app.get(image)
        if len(faces) == 0:
            return None
        return faces[0].embedding

    def cosine_similarity(self, emb1, emb2):
        emb1 = emb1 / np.linalg.norm(emb1)
        emb2 = emb2 / np.linalg.norm(emb2)
        return np.dot(emb1, emb2)