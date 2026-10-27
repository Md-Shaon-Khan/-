
import torch
from torch import nn
from torchvision import models

import config
from utils.image_utils import bytes_to_pil_image, build_transform


class PaddyDetector:
    def __init__(self, weights_path=config.PADDY_MODEL_PATH):
        self.device = config.DEVICE
        self.classes = config.PADDY_CLASSES
        self.threshold = config.PADDY_CONFIDENCE_THRESHOLD

        self.transform = build_transform(
            config.PADDY_IMG_SIZE,
            config.IMAGENET_MEAN,
            config.IMAGENET_STD,
        )

        self.model = models.mobilenet_v3_small(weights=None)
        self.model.classifier[3] = nn.Linear(
            self.model.classifier[3].in_features,
            2,
        )

        # Load the trained weights and prepare the model for inference.
        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, image_bytes: bytes):
        """Return the paddy classification and its confidence."""
        image = bytes_to_pil_image(image_bytes)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

        prob_not_paddy = float(probs[0].item())
        prob_paddy = float(probs[1].item())

        if prob_paddy >= self.threshold:
            return True, prob_paddy
        elif prob_not_paddy >= self.threshold:
            return False, prob_not_paddy
        else:
            # Treat uncertain predictions as not paddy.
            return False, max(prob_paddy, prob_not_paddy)
