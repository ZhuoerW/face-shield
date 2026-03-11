import torch
import torch.nn.functional as F
import torch.nn as nn

def cosine_similarity_torch(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=1)

def total_variation(x: torch.Tensor) -> torch.Tensor:
    tv_h = torch.mean(torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]))
    tv_w = torch.mean(torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]))
    return tv_h + tv_w

class PGDEmbeddingProtection:
    def __init__(
        self,
        model: nn.Module,
        epsilon: float = 8 / 255.0,
        alpha: float = 1 / 255.0,
        steps: int = 20,
        tv_weight: float = 1e-3,
        device: str = "cpu",
    ):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.steps = steps
        self.tv_weight = tv_weight
        self.device = device

    def protect(self, x: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        """
        x: 1 x 3 x H x W, range [0,1]
        Returns:
            x_adv
            original cosine similarity (should be ~1.0)
            final cosine similarity
        """
        x = x.detach().to(self.device)

        with torch.no_grad():
            emb_orig = self.model(x)

        x_adv = x.clone().detach()

        for _ in range(self.steps):
            x_adv.requires_grad_(True)

            emb_adv = self.model(x_adv)

            cos_sim = cosine_similarity_torch(emb_orig, emb_adv).mean()
            tv = total_variation(x_adv - x)

            # minimize similarity while keeping perturbation smoother
            loss = cos_sim + self.tv_weight * tv
            loss.backward()

            grad = x_adv.grad.sign()
            x_adv = x_adv - self.alpha * grad

            delta = torch.clamp(x_adv - x, min=-self.epsilon, max=self.epsilon)
            x_adv = torch.clamp(x + delta, 0.0, 1.0).detach()

        with torch.no_grad():
            emb_final = self.model(x_adv)
            sim_before = cosine_similarity_torch(emb_orig, emb_orig).mean().item()
            sim_after = cosine_similarity_torch(emb_orig, emb_final).mean().item()

        return x_adv, sim_before, sim_after