import cv2
import numpy as np
import torch

def generate_heatmap(model, img_tensor, original_path):

    # ---- 1. Get last conv layer ----
    target_layer = model.features[-1]     # DenseNet121 last conv layer

    activations = []
    gradients = []

    # ---- 2. Forward hook ----
    def forward_hook(module, inp, out):
        activations.append(out.cpu().detach())

    # ---- 3. Backward hook ----
    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].cpu().detach())

    # register hooks
    fwd = target_layer.register_forward_hook(forward_hook)
    bwd = target_layer.register_backward_hook(backward_hook)

    # ---- 4. Forward pass ----
    img_tensor = img_tensor.requires_grad_(True)
    output = model(img_tensor)

    class_idx = torch.argmax(output)

    # ---- 5. Backprop ----
    model.zero_grad()
    output[0, class_idx].backward()

    # remove hooks
    fwd.remove()
    bwd.remove()

    # ---- 6. Extract tensors ----
    act = activations[0][0]        # shape: [C, H, W]
    grad = gradients[0]            # shape: [C, H, W]

    # ---- 7
