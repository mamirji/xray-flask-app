import torch
import torchvision.transforms as T


def preprocess_image(pil_img):
    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])
    img_tensor = transform(pil_img)
    return img_tensor.unsqueeze(0)
