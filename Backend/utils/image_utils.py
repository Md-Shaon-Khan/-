
import io

from PIL import Image
from torchvision import transforms


def bytes_to_pil_image(file_bytes: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(file_bytes))
    return image.convert("RGB")


def build_transform(
    img_size: int,
    mean: list,
    std: list,
) -> transforms.Compose:
    # Match the preprocessing settings used during training.
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
