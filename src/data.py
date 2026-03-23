from typing import Tuple

from datasets import IterableDataset, load_dataset
from PIL import Image
from torchvision import transforms


def get_wit_stream() -> IterableDataset:
    """Loads the wikimedia/wit_base dataset"""
    return load_dataset("wikimedia/wit_base", split="train", streaming=True)

def get_student_transforms() -> transforms.Compose:
    """Strong augmentations for the Student model."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandAugment(num_ops=2, magnitude=9),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def get_teacher_transforms() -> transforms.Compose:
    """Clean, basic transforms for the Teacher (CLIP) inference."""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], 
                             std=[0.26862954, 0.26130258, 0.27577711])
    ])