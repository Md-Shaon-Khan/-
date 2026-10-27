
import torch
from torch import nn
from torchvision import models

import config
from utils.image_utils import bytes_to_pil_image, build_transform


class DiseaseClassifier:
    def __init__(self, weights_path=config.DISEASE_MODEL_PATH):
        self.device = config.DEVICE
        self.classes = config.DISEASE_CLASSES
        self.labels = config.DISEASE_LABELS

        self.transform = build_transform(
            config.DISEASE_IMG_SIZE,
            config.IMAGENET_MEAN,
            config.IMAGENET_STD,
        )

        # Set up the model for four pathogen classes.
        self.model = models.convnext_tiny(weights=None)
        in_features = self.model.classifier[2].in_features
        self.model.classifier[2] = nn.Linear(in_features, len(self.classes))

        # Load the trained weights and prepare the model for inference.
        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, image_bytes: bytes):
        """Predict the pathogen type and return its label and confidence."""
        image = bytes_to_pil_image(image_bytes)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        confidence = float(probs[pred_idx].item())

        pathogen_key = self.classes[pred_idx]
        pathogen_label = self.labels.get(pathogen_key, pathogen_key)

        return pathogen_key, pathogen_label, confidence
