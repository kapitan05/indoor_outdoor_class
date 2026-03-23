import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLossWithSmoothing(nn.Module):
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, smoothing: float = 0.1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Apply label smoothing
        num_classes = inputs.size(1)
        smooth_targets = F.one_hot(targets, num_classes=num_classes).float()
        smooth_targets = smooth_targets * (1 - self.smoothing) + self.smoothing / num_classes

        # Calculate Focal Loss
        bce_loss = F.binary_cross_entropy_with_logits(inputs, smooth_targets, reduction='none')
        pt = torch.exp(-bce_loss) # Probability of the target class
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        
        return focal_loss.mean()