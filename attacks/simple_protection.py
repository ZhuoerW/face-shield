import numpy as np


class SimpleProtection:
    def __init__(self, sigma: float = 1.5):
        """
        sigma is noise std in pixel space [0,255]
        """
        self.sigma = sigma

    def protect(self, image_rgb: np.ndarray) -> np.ndarray:
        noise = np.random.normal(
            loc=0.0,
            scale=self.sigma,
            size=image_rgb.shape
        ).astype(np.float32)

        protected = image_rgb.astype(np.float32) + noise
        protected = np.clip(protected, 0, 255).astype(np.uint8)
        return protected