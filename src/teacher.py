from typing import Optional, Tuple

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class ZeroShotTeacher:
    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.prompts = ["a photo of an outdoor scene", "a photo of an indoor scene"]

    @torch.no_grad()
    def ruthless_filter(self, image: Image.Image, threshold: float = 0.90) -> Optional[int]:
        """
        Returns 0 (Outdoor) or 1 (Indoor) if confidence > threshold. 
        Otherwise, returns None (discard).
        """
        inputs = self.processor(text=self.prompts, images=image, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        outputs = self.model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0]
        
        outdoor_prob, indoor_prob = probs[0].item(), probs[1].item()
        
        if indoor_prob > threshold:
            return 1 # Hard label: Indoor
        elif outdoor_prob > threshold:
            return 0 # Hard label: Outdoor
        
        return None # Discard ambiguous images