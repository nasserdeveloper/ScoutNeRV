"""
decoder/scoutnet.py
--------------------
ScoutNet: lightweight CNN that classifies a video frame into a domain.
Returns the domain index used by ExpertRouter to load the correct
HiNeRV expert from the Memory Bank.

~190 K parameters. Accepts any input resolution via adaptive pooling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBnReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size=3,
                      stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class ScoutNet(nn.Module):
    """
    5-stage lightweight CNN for domain classification.

    Input : (B, 3, H, W)  float tensor, pixel values in [0, 1]
    Output: (B, num_domains) logits

    Args:
        num_domains (int): number of expert domains in the Memory Bank
    """

    def __init__(self, num_domains: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            ConvBnReLU(3,  16, stride=2),   # → H/2
            ConvBnReLU(16, 32, stride=2),   # → H/4
            ConvBnReLU(32, 64, stride=2),   # → H/8
            ConvBnReLU(64, 64, stride=2),   # → H/16
            nn.AdaptiveAvgPool2d(1),         # → (B, 64, 1, 1)
        )
        self.classifier = nn.Linear(64, num_domains)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Resize to fixed 64×64 regardless of input resolution (720p / 1080p etc.)
        x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
        feat = self.features(x).view(x.size(0), -1)
        return self.classifier(feat)

    @torch.no_grad()
    def predict(self, frame: torch.Tensor):
        """
        Single-frame inference.

        Args:
            frame: (3, H, W) or (1, 3, H, W) float tensor in [0, 1]
        Returns:
            domain_idx (int)          – index of the best-matching expert
            confidence (float)        – softmax probability of that domain
        """
        self.eval()
        if frame.dim() == 3:
            frame = frame.unsqueeze(0)
        logits = self.forward(frame)
        probs  = torch.softmax(logits, dim=-1).squeeze(0)
        domain_idx = int(probs.argmax().item())
        confidence = float(probs[domain_idx].item())
        return domain_idx, confidence, probs
