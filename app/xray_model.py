import torch
import torchvision.transforms as transforms
import torchxrayvision as xrv
from PIL import Image

def load_model():
    # Load pretrained DenseNet-121 from TorchXRayVision
    model = xrv.models.DenseNet(weights="densenet121-res224-all")
    model.eval()
    return model

def preprocess_image(img_path):
    img = Image.open(img_path).convert("L")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    tensor = transform(img).unsqueeze(0)
    return tensor

def run_inference(model, img_tensor):
    with torch.no_grad():
        preds = model(img_tensor)[0]

    labels = xrv.datasets.default_pathologies  # XRV list of 18 labels

    probs = {labels[i]: float(preds[i]) for i in range(len(labels))}
    return probs
