
import torch
import torch.nn as nn
import torchvision.models as models

class TrimesterEncoder(nn.Module):
    def __init__(self, backbone='resnet18', out_dim=512, pretrained=True):
        super().__init__()
        if backbone == 'resnet18':
            m = models.resnet18(pretrained=pretrained)
            feats = m.fc.in_features
            m.fc = nn.Identity()
            self.backbone = m
            self.fc = nn.Linear(feats, out_dim)
        else:
            # fallback simple conv encoder
            self.backbone = nn.Sequential(
                nn.Conv2d(3,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                nn.Flatten()
            )
            self.fc = nn.Linear(64, out_dim)
    def forward(self,x):
        x = self.backbone(x)
        x = self.fc(x)
        return x

class MaternalMLP(nn.Module):
    def __init__(self, in_dim, out_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,out_dim),
            nn.ReLU()
        )
    def forward(self,x):
        return self.net(x)

class FusionClassifier(nn.Module):
    def __init__(self, encoder_out=512, maternal_dim=32, hidden=512, use_shared_encoder=True):
        super().__init__()
        self.use_shared = use_shared_encoder
        if use_shared_encoder:
            self.shared_encoder = TrimesterEncoder(out_dim=encoder_out)
            self.enc1 = self.enc2 = self.enc3 = None
        else:
            self.enc1 = TrimesterEncoder(out_dim=encoder_out)
            self.enc2 = TrimesterEncoder(out_dim=encoder_out)
            self.enc3 = TrimesterEncoder(out_dim=encoder_out)
            self.shared_encoder = None
        self.maternal = MaternalMLP(in_dim=maternal_dim)
        # learned placeholders for missing trimesters
        self.placeholder = nn.Parameter(torch.randn(encoder_out))
        total_dim = encoder_out*3 + maternal_dim
        self.head = nn.Sequential(
            nn.Linear(total_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 128),
            nn.ReLU(),
            nn.Linear(128,1)
        )
    def encode_trim(self, x, idx):
        if self.use_shared:
            return self.shared_encoder(x)
        else:
            if idx == 1: return self.enc1(x)
            if idx == 2: return self.enc2(x)
            return self.enc3(x)
    def forward(self, img1, img2, img3, maternal):
        # img*: tensors (B,3,H,W) - if zero images are used for missing, model can learn placeholders
        b = img1.size(0)
        e1 = self.encode_trim(img1,1) if img1 is not None else self.placeholder.unsqueeze(0).expand(b,-1)
        e2 = self.encode_trim(img2,2) if img2 is not None else self.placeholder.unsqueeze(0).expand(b,-1)
        e3 = self.encode_trim(img3,3) if img3 is not None else self.placeholder.unsqueeze(0).expand(b,-1)
        m = self.maternal(maternal)
        fused = torch.cat([e1,e2,e3,m], dim=1)
        logits = self.head(fused)
        prob = torch.sigmoid(logits).squeeze(1)
        return prob
