"""PneumoNet: EfficientNet-B0 with CBAM attention and multi-scale feature fusion."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class ChannelAttention(nn.Module):
    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(ch, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, ch)
        )
    def forward(self, x):
        avg = self.mlp(x.mean((2, 3)))
        mx = self.mlp(x.amax((2, 3)))
        return x * torch.sigmoid(avg + mx)[:, :, None, None]

class SpatialAttention(nn.Module):
    def __init__(self, kernel: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel, padding=kernel // 2, bias=False
        )
    def forward(self, x):
        s = torch.cat([
            x.mean(1, keepdim=True),
            x.amax(1, keepdim=True)
        ], dim=1)
        return x * torch.sigmoid(self.conv(s))

class CBAM(nn.Module):
    """Convolutional Block Attention Module (Woo et al., 2018)."""
    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        self.ca = ChannelAttention(ch, reduction)
        self.sa = SpatialAttention()
    def forward(self, x):
        return self.sa(self.ca(x))

def conv_bn_act(cin, cout, k):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True)
    )

class PneumoNet(nn.Module):
    def __init__(
        self,
        cbam=False,
        fusion=False,
        pretrained=True,
        fusion_dim=128,
        dropout=0.3,
        num_classes=2,
        img_size=224
    ):
        super().__init__()

        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        features = models.efficientnet_b0(weights=weights).features

        self.mid = features[:6]
        self.deep = features[6:]

        self.use_cbam = cbam
        self.use_fusion = fusion

        # Determine feature channel dimensions.
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, img_size, img_size)
            m = self.mid(dummy)
            d = self.deep(m)

        c_mid, c_deep = m.shape[1], d.shape[1]

        self.cbam_mid = CBAM(c_mid) if (cbam and fusion) else nn.Identity()
        self.cbam_deep = CBAM(c_deep) if cbam else nn.Identity()

        if fusion:
            self.proj_mid = conv_bn_act(c_mid, fusion_dim, 1)
            self.proj_deep = conv_bn_act(c_deep, fusion_dim, 1)
            self.smooth = conv_bn_act(fusion_dim, fusion_dim, 3)
            feat_dim = 2 * fusion_dim
        else:
            feat_dim = c_deep

        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(feat_dim, num_classes)

    @property
    def cam_layer(self):
        """Feature-map layer used for Grad-CAM."""
        return self.cbam_deep if self.use_cbam else self.deep

    def forward(self, x):
        m = self.mid(x)
        d = self.deep(m)

        m = self.cbam_mid(m)
        d = self.cbam_deep(d)

        if self.use_fusion:
            dp = self.proj_deep(d)
            mp = self.proj_mid(m) + F.interpolate(
                dp, size=m.shape[-2:], mode="nearest"
            )
            mp = self.smooth(mp)

            feat = torch.cat([
                mp.mean((2, 3)),
                dp.mean((2, 3))
            ], dim=1)
        else:
            feat = d.mean((2, 3))

        return self.fc(self.drop(feat))

def build_model(cfg, pretrained=True):
    return PneumoNet(
        cbam=bool(cfg["cbam"]),
        fusion=bool(cfg["fusion"]),
        pretrained=pretrained,
        dropout=float(cfg.get("dropout", 0.3)),
        img_size=int(cfg.get("img_size", 224))
    )