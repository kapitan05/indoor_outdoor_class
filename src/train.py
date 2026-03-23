from typing import Tuple

import numpy as np
import torch

from src.losses import FocalLossWithSmoothing


def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.2) -> \
               Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Applies MixUp to the batch."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion: torch.nn.Module, pred: torch.Tensor, y_a: torch.Tensor, \
                    y_b: torch.Tensor, lam: float) -> torch.Tensor:
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

@torch.no_grad()
def evaluate_with_tta(model: torch.nn.Module, image: torch.Tensor, device: str = "cuda") -> int:
    """
    Test-Time Augmentation (TTA).
    Predicts on the original image and a horizontally flipped version, averaging the logits.
    """
    model.eval()
    image = image.to(device)
    image_flipped = torch.flip(image, dims=[3]) # Horizontal flip
    
    logits_orig = model(image.unsqueeze(0))
    logits_flip = model(image_flipped.unsqueeze(0))
    
    avg_logits = (logits_orig + logits_flip) / 2.0
    prediction = torch.argmax(avg_logits, dim=1).item()
    return int(prediction)