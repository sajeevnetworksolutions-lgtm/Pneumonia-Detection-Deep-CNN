"""
Grad-CAM (Gradient-Weighted Class Activation Mapping) Explainability Engine
Generates genuine gradient-weighted class activation heatmaps from Conv Block 4
(`model.block4.relu`) against the pre-sigmoid pneumonia logit.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer=None, layer_label: str = "Conv Block 4 (block4.relu)"):
        self.model = model
        self.target_layer = target_layer if target_layer is not None else self.model.block4.relu
        self.layer_label = layer_label
        self.gradients = None
        self.activations = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self):
        """Attaches forward and backward hooks to the configured convolutional target layer."""
        target_layer = self.target_layer

        def forward_hook(module, inp, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self._handles.append(target_layer.register_forward_hook(forward_hook))
        self._handles.append(target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate_heatmap(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Executes genuine Grad-CAM against the pre-sigmoid pneumonia logit:
        1. Forward pass in eval mode (no dropout noise, frozen BN stats).
        2. Backward pass from raw logit w.r.t. Conv Block 4 activations.
        3. Global average pooling across spatial dimensions for channel importance weights.
        4. ReLU of weighted sum, normalized to [0.0, 1.0].
        """
        was_training = self.model.training
        self.model.eval()
        self.model.zero_grad()
        self.gradients = None
        self.activations = None

        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model.forward_logits(x)
        score = logits[0, 0]
        score.backward()

        if self.gradients is None or self.activations is None:
            if was_training:
                self.model.train()
            return np.zeros((18, 18), dtype=np.float32)

        gradients = self.gradients.detach()
        activations = self.activations.detach()

        # Global Average Pooling of gradients: alpha_k = (1/Z) * sum_{i,j} d(score)/d(A^k_{i,j})
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-7:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        if was_training:
            self.model.train()
        return cam_np


def overlay_heatmap(
    base_image: np.ndarray,
    heatmap: np.ndarray,
    colormap: str = "turbo",
    alpha: float = 0.50,
) -> dict:
    """
    Resizes the Grad-CAM activation map to match the original radiograph dimensions
    and overlays it cleanly using the requested OpenCV colormap.
    """
    h, w = base_image.shape[:2]

    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    heatmap_resized = np.clip(heatmap_resized, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    cmap_dict = {
        "jet": cv2.COLORMAP_JET,
        "turbo": cv2.COLORMAP_TURBO,
        "viridis": cv2.COLORMAP_VIRIDIS,
        "inferno": cv2.COLORMAP_INFERNO,
    }
    cv2_cmap = cmap_dict.get(colormap.lower(), cv2.COLORMAP_TURBO)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2_cmap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    if len(base_image.shape) == 2:
        base_rgb = cv2.cvtColor(base_image, cv2.COLOR_GRAY2RGB)
    else:
        base_rgb = base_image.copy()

    blended = cv2.addWeighted(base_rgb, 1.0 - alpha, colored_rgb, alpha, 0)
    _, max_val, _, max_loc = cv2.minMaxLoc(heatmap_resized)

    # Normalized [0, 1] peak coordinates so UI overlays scale cleanly at any viewport size
    norm_x = float(max_loc[0]) / max(1, w)
    norm_y = float(max_loc[1]) / max(1, h)

    return {
        "blended_rgb": blended,
        "heatmap_colored": colored_rgb,
        "original_rgb": base_rgb,
        "peak_location": [int(max_loc[0]), int(max_loc[1])],
        "peak_location_norm": [round(norm_x, 4), round(norm_y, 4)],
        "peak_intensity": float(max_val),
    }


def create_side_by_side_panel(original_rgb: np.ndarray, heatmap_rgb: np.ndarray, blended_rgb: np.ndarray) -> np.ndarray:
    """Creates a clean horizontal side-by-side comparison (Original | Heatmap | Overlay) for export."""
    h, w = original_rgb.shape[:2]
    target_h = 360
    target_w = max(120, int(w * (target_h / max(1, h))))

    p1 = cv2.resize(original_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    p2 = cv2.resize(heatmap_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
    p3 = cv2.resize(blended_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # Add header strip with labels
    pad = 28
    sep = np.full((target_h + pad, 6, 3), 24, dtype=np.uint8)
    panels = []
    for img_p, title in [(p1, "Original CXR"), (p2, "Grad-CAM Heatmap"), (p3, "Overlay")]:
        canvas = np.full((target_h + pad, target_w, 3), 20, dtype=np.uint8)
        canvas[pad:, :] = img_p
        cv2.putText(canvas, title, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 255), 1, cv2.LINE_AA)
        panels.append(canvas)

    composite = np.concatenate([panels[0], sep, panels[1], sep, panels[2]], axis=1)
    return composite
