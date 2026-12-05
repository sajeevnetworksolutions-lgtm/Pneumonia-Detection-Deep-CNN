"""
M.Tech Dissertation Architecture Implementation (PyTorch 2.x)
Automated Pneumonia Detection from Chest Radiographs Using Deep
Convolutional Neural Networks with Batch-Normalized Spatial Regularization

Canonical Paper Specification (Section 8):
- Input: (B, 1, 150, 150) normalized grayscale [0, 1]
- Conv Block 1: Conv2d(1 -> 32, 3x3, stride=1, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2x2) + Dropout2d(0.20) -> (B, 32, 75, 75)
- Conv Block 2: Conv2d(32 -> 64, 3x3, stride=1, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2x2) + Dropout2d(0.20) -> (B, 64, 37, 37)
- Conv Block 3: Conv2d(64 -> 128, 3x3, stride=1, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2x2) + Dropout2d(0.25) -> (B, 128, 18, 18)
- Conv Block 4: Conv2d(128 -> 256, 3x3, stride=1, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2x2) + Dropout2d(0.30) -> (B, 256, 9, 9)
- Flatten: 9 * 9 * 256 = 20,736
- Dense Hidden: Linear(20736 -> 128) + BatchNorm1d + ReLU + Dropout(0.40) -> (B, 128)
- Output: Linear(128 -> 1) + Sigmoid -> (B, 1)

Exact parameter count (proposed 150x150): 3,043,521 trainable parameters (~3.04M),
plus 1,216 BatchNorm running mean/var state buffers.
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Single hierarchical convolutional block with optional BatchNorm and Spatial Dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout_rate: float = 0.20,
        use_bn: bool = True,
        bn_before_relu: bool = True,
    ):
        super().__init__()
        self.use_bn = use_bn
        self.bn_before_relu = bn_before_relu
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=False)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn_before_relu:
            x = self.bn(x)
            x = self.relu(x)
        else:
            x = self.relu(x)
            x = self.bn(x)
        x = self.pool(x)
        x = self.dropout(x)
        return x


class PneumoniaCNN(nn.Module):
    """4-Tier Batch-Normalized Spatial-Regularized CNN for binary chest radiograph classification."""

    def __init__(
        self,
        input_size: int = 150,
        use_bn: bool = True,
        dropout_rates: Tuple[float, float, float, float, float] = (0.20, 0.20, 0.25, 0.30, 0.40),
        bn_before_relu: bool = True,
    ):
        super().__init__()
        if len(dropout_rates) != 5:
            raise ValueError("dropout_rates must have 5 floats: (block1, block2, block3, block4, dense).")

        self.input_size = input_size
        self.use_bn = use_bn
        self.dropout_rates = tuple(dropout_rates)
        self.bn_before_relu = bn_before_relu

        self.block1 = ConvBlock(1, 32, dropout_rate=dropout_rates[0], use_bn=use_bn, bn_before_relu=bn_before_relu)
        self.block2 = ConvBlock(32, 64, dropout_rate=dropout_rates[1], use_bn=use_bn, bn_before_relu=bn_before_relu)
        self.block3 = ConvBlock(64, 128, dropout_rate=dropout_rates[2], use_bn=use_bn, bn_before_relu=bn_before_relu)
        self.block4 = ConvBlock(128, 256, dropout_rate=dropout_rates[3], use_bn=use_bn, bn_before_relu=bn_before_relu)

        # Compute exact spatial dimension after 4 MaxPool2d(2, 2) layers
        s = input_size
        for _ in range(4):
            s = s // 2
        self.final_spatial = s
        self.flatten_dim = s * s * 256

        self.fc1 = nn.Linear(self.flatten_dim, 128)
        self.bn_dense = nn.BatchNorm1d(128) if use_bn else nn.Identity()
        self.relu_dense = nn.ReLU(inplace=False)
        self.dropout_dense = nn.Dropout(p=dropout_rates[4]) if dropout_rates[4] > 0.0 else nn.Identity()
        self.out = nn.Linear(128, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts final spatial feature maps after Conv Block 4."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        return x

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning pre-sigmoid logits (useful for Grad-CAM and loss)."""
        feat = self.forward_features(x)
        flat = torch.flatten(feat, 1)
        h = self.fc1(flat)
        if self.bn_before_relu:
            h = self.bn_dense(h)
            h = self.relu_dense(h)
        else:
            h = self.relu_dense(h)
            h = self.bn_dense(h)
        h = self.dropout_dense(h)
        return self.out(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning sigmoid probabilities in [0, 1]."""
        logits = self.forward_logits(x)
        return torch.sigmoid(logits)

    def get_parameter_summary(self) -> Dict:
        """Returns exact parameter counts and layer-by-layer breakdown."""
        summary = []
        total_params = 0
        trainable_params = 0
        for name, param in self.named_parameters():
            num = param.numel()
            total_params += num
            if param.requires_grad:
                trainable_params += num
            summary.append({
                "layer": name,
                "shape": list(param.shape),
                "params": num,
                "trainable": param.requires_grad,
            })

        buffer_count = sum(b.numel() for b in self.buffers() if b.dtype.is_floating_point)
        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "bn_running_state_buffers": buffer_count,
            "total_params_including_bn_buffers": total_params + buffer_count,
            "flatten_dim": self.flatten_dim,
            "layer_breakdown": summary,
        }

    def trace_tensor_dimensions(self) -> List[Dict]:
        """Runs a dummy forward trace to empirically verify every block output shape."""
        was_training = self.training
        self.eval()
        shapes = []
        with torch.no_grad():
            x = torch.zeros(1, 1, self.input_size, self.input_size)
            shapes.append({"stage": "Input", "shape": list(x.shape)})
            for idx, blk in enumerate([self.block1, self.block2, self.block3, self.block4], start=1):
                x = blk(x)
                shapes.append({"stage": f"Conv Block {idx}", "shape": list(x.shape)})
            flat = torch.flatten(x, 1)
            shapes.append({"stage": "Flatten", "shape": list(flat.shape)})
            h = self.dropout_dense(self.relu_dense(self.bn_dense(self.fc1(flat))))
            shapes.append({"stage": "Dense Hidden (128)", "shape": list(h.shape)})
            out = torch.sigmoid(self.out(h))
            shapes.append({"stage": "Output (Sigmoid)", "shape": list(out.shape)})
        if was_training:
            self.train()
        return shapes


def initialize_model(
    device: str = "cpu",
    input_size: int = 150,
    use_bn: bool = True,
    dropout_rates: Tuple[float, float, float, float, float] = (0.20, 0.20, 0.25, 0.30, 0.40),
    bn_before_relu: bool = True,
) -> PneumoniaCNN:
    """Instantiates the PneumoniaCNN model on the target device in eval mode."""
    model = PneumoniaCNN(
        input_size=input_size,
        use_bn=use_bn,
        dropout_rates=dropout_rates,
        bn_before_relu=bn_before_relu,
    ).to(device)
    model.eval()
    return model
