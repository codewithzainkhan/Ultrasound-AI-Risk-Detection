
import torch
import numpy as np
import cv2
from torchvision import transforms
from model import FusionClassifier
from PIL import Image
import shap

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        # register hooks
        def forward_hook(module, inp, out):
            self.activations = out.detach()
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)
    def __call__(self, input_img, maternal, trim=1):
        # input_img: tensor (1,3,H,W)
        self.model.eval()
        # forward pass
        img1 = input_img if trim==1 else torch.zeros_like(input_img)
        img2 = input_img if trim==2 else torch.zeros_like(input_img)
        img3 = input_img if trim==3 else torch.zeros_like(input_img)
        maternal = maternal
        prob = self.model(img1, img2, img3, maternal.unsqueeze(0))
        self.model.zero_grad()
        prob.backward()
        grads = self.gradients.cpu().numpy()[0]  # (C,H,W)
        acts = self.activations.cpu().numpy()[0]  # (C,H,W)
        weights = np.mean(grads, axis=(1,2))  # global average pooling
        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for i,w in enumerate(weights):
            cam += w * acts[i]
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_img.shape[3], input_img.shape[2]))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return prob.item(), cam

def shap_tabular_example(model, background_tabular, sample_tabular):
    # SHAP kernel/explainer for the tabular maternal model
    explainer = shap.KernelExplainer(lambda x: model.maternal(torch.tensor(x,dtype=torch.float32)).detach().numpy(), background_tabular)
    shap_vals = explainer.shap_values(sample_tabular)
    return shap_vals
