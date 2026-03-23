import torch.nn as nn
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


def build_student_model(num_classes: int = 2) -> nn.Module:
    """Builds a MobileNetV3 initialized with ImageNet weights."""
    weights = MobileNet_V3_Large_Weights.DEFAULT
    model = mobilenet_v3_large(weights=weights)
    
    # Replace the classification head for our binary task
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    
    return model