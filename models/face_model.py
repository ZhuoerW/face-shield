import torch
import torch.nn as nn
import torch.nn.functional as F
import ssl
import numpy as np
from facenet_pytorch import InceptionResnetV1

class FaceEmbedder(nn.Module):
    def __init__(self, device: str):
        super().__init__()
        # Disable SSL verification for model download
        ssl._create_default_https_context = ssl._create_unverified_context

        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(device)
        self.device = device

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.model(x)
        emb = F.normalize(emb, dim=1)
        return emb
    
    def get_embedding(self, image):
        """
        Get face embedding from an image.
        
        Args:
            image: numpy array (H, W, 3) with values in [0, 255] or torch.Tensor
            
        Returns:
            numpy array of shape (512,) representing the face embedding,
            or None if face detection fails
        """
        # Convert numpy to torch tensor if needed
        if isinstance(image, np.ndarray):
            # Assume image is (H, W, 3) in [0, 255]
            # Normalize to [0, 1]
            img_tensor = torch.from_numpy(image).float() / 255.0
            # Convert to (C, H, W) format
            img_tensor = img_tensor.permute(2, 0, 1)
        else:
            img_tensor = image
        
        # Add batch dimension if needed
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        
        # Move to device
        img_tensor = img_tensor.to(self.device)
        
        # Get embedding
        with torch.no_grad():
            embedding = self.forward(img_tensor)
        
        # Return as numpy array
        return embedding.squeeze(0).cpu().numpy()
    
    def cosine_similarity(self, emb1, emb2):
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            emb1: numpy array, torch.Tensor, or insightface Face object
            emb2: numpy array, torch.Tensor, or insightface Face object
            
        Returns:
            float: cosine similarity in range [-1, 1]
        """
        # Handle insightface Face objects - extract embedding attribute
        if hasattr(emb1, 'embedding'):
            # Convert insightface embedding directly using item access
            try:
                emb1 = np.array(emb1.embedding, dtype=np.float32, copy=True)
            except (ValueError, TypeError):
                # Try a more direct approach
                emb1_list = emb1.embedding.tolist() if hasattr(emb1.embedding, 'tolist') else list(emb1.embedding)
                emb1 = np.array(emb1_list, dtype=np.float32)
        
        if hasattr(emb2, 'embedding'):
            # Convert insightface embedding directly using item access
            try:
                emb2 = np.array(emb2.embedding, dtype=np.float32, copy=True)
            except (ValueError, TypeError):
                # Try a more direct approach
                emb2_list = emb2.embedding.tolist() if hasattr(emb2.embedding, 'tolist') else list(emb2.embedding)
                emb2 = np.array(emb2_list, dtype=np.float32)
        
        # Convert torch tensors to numpy
        if isinstance(emb1, torch.Tensor):
            emb1 = emb1.cpu().detach().numpy().copy()
        
        if isinstance(emb2, torch.Tensor):
            emb2 = emb2.cpu().detach().numpy().copy()
        
        # Ensure they are numpy arrays
        if not isinstance(emb1, np.ndarray):
            emb1 = np.array(emb1, dtype=np.float32)
        if not isinstance(emb2, np.ndarray):
            emb2 = np.array(emb2, dtype=np.float32)
        
        # Flatten to 1D if needed
        emb1 = emb1.flatten()
        emb2 = emb2.flatten()
        
        # Normalize embeddings
        norm1 = np.linalg.norm(emb1)
        norm2 = np.linalg.norm(emb2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        emb1_normalized = emb1 / norm1
        emb2_normalized = emb2 / norm2
        
        # Compute cosine similarity
        return float(np.dot(emb1_normalized, emb2_normalized))