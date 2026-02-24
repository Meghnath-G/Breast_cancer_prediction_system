from torchvision import transforms
from PIL import Image
import torch

def get_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def preprocess_image(image: Image.Image):
    transform = get_transform()
    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0)
    return tensor
