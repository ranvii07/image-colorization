# ==============================================================================
# AUTOMATIC IMAGE COLORIZATION: JOINT GLOBAL-LOCAL PRIORS WITH PERCEPTUAL LOSS
# Base Paper: Iizuka et al. (SIGGRAPH 2016)
# Novelty: VGG-16 Perceptual Loss Enhancement
# Dataset: STL-10
# ==============================================================================

# Install required packages (uncomment if running in a new environment)
# !pip install torch torchvision kornia scikit-image matplotlib numpy Pillow

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import kornia.color as kc

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage import color as skcolor
import os
import warnings
warnings.filterwarnings('ignore')

# ------------------------------------------------------------------------------
# 1. Environment & Device Setup
# ------------------------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'PyTorch version: {torch.__version__}')
print(f'Device: {device}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

# ------------------------------------------------------------------------------
# 2. Dataset Download (STL-10)
# ------------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath('.')), 'dataset')
os.makedirs(DATA_DIR, exist_ok=True)
IMG_SIZE = 96  

print(f'Downloading STL-10 dataset to {DATA_DIR}...')
train_stl = torchvision.datasets.STL10(
    root=DATA_DIR, split='train', download=True,
    transform=transforms.Compose([
        transforms.RandomHorizontalFlip(0.5),
        transforms.ToTensor()
    ])
)

test_stl = torchvision.datasets.STL10(
    root=DATA_DIR, split='test', download=True,
    transform=transforms.ToTensor()
)

print(f'Training images: {len(train_stl)} | Test images: {len(test_stl)}')

# ------------------------------------------------------------------------------
# 3. Custom DataLoader Wrapper (RGB to L*a*b*)
# ------------------------------------------------------------------------------
class LABColorizationDataset(Dataset):
    def __init__(self, base_dataset):
        self.base = base_dataset
    
    def __len__(self):
        return len(self.base)
    
    def __getitem__(self, idx):
        img_tensor, label = self.base[idx]  
        img_np = img_tensor.permute(1, 2, 0).numpy()
        
        # RGB -> L*a*b* conversion
        lab = skcolor.rgb2lab(img_np)  
        
        # L channel (Input) - Normalize to [0, 1]
        L = lab[:, :, 0] / 100.0
        L_tensor = torch.FloatTensor(L).unsqueeze(0)  
        
        # ab channels (Target) - Normalize to [0, 1]
        ab = (lab[:, :, 1:] + 128.0) / 255.0
        ab_tensor = torch.FloatTensor(ab).permute(2, 0, 1)  
        
        # Half resolution target for the colorization network
        ab_half = F.interpolate(
            ab_tensor.unsqueeze(0),
            scale_factor=0.5, mode='bilinear', align_corners=False
        ).squeeze(0)  
        
        # RGB target strictly for the VGG Perceptual Loss
        rgb_target = torch.FloatTensor(img_np).permute(2, 0, 1)

        return L_tensor, ab_half, rgb_target, label

BATCH_SIZE = 32
train_dataset = LABColorizationDataset(train_stl)
test_dataset = LABColorizationDataset(test_stl)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ------------------------------------------------------------------------------
# 4. Model Architecture (Strictly 2016 Baseline)
# ------------------------------------------------------------------------------
class LowLevelFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 3, stride=1, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 256, 3, stride=1, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Conv2d(256, 512, 3, stride=1, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
        )
    def forward(self, x): return self.layers(x)

class GlobalFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(512, 512, 3, stride=2, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, stride=1, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, stride=2, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 512, 3, stride=1, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((3, 3))
        self.fc1 = nn.Linear(512 * 3 * 3, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.fc2 = nn.Linear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc3 = nn.Linear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.adaptive_pool(x).view(x.size(0), -1)
        x = F.relu(self.bn1(self.fc1(x)))
        feat_512 = F.relu(self.bn2(self.fc2(x)))
        feat_256 = F.relu(self.bn3(self.fc3(feat_512)))
        return feat_256, feat_512

class MidLevelFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(512, 512, 3, stride=1, padding=1), nn.BatchNorm2d(512), nn.ReLU(True),
            nn.Conv2d(512, 256, 3, stride=1, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
        )
    def forward(self, x): return self.layers(x)

class LinearFusionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(512, 256, 1), nn.BatchNorm2d(256), nn.ReLU(True))
    def forward(self, global_feat, mid_feat):
        B, C, H, W = mid_feat.shape
        g = global_feat.unsqueeze(2).unsqueeze(3).expand(B, 256, H, W)
        return self.fuse(torch.cat([g, mid_feat], dim=1))

class ColorizationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 2, 3, padding=1),
            nn.Sigmoid()
        )
    def forward(self, x): return self.layers(x)

class ClassificationHead(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True),
            nn.Linear(256, num_classes)
        )
    def forward(self, x): return self.layers(x)

class ColorizationModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.low_level = LowLevelFeatures()
        self.global_feat = GlobalFeatures()
        self.mid_level = MidLevelFeatures()
        self.fusion = LinearFusionLayer()
        self.colorize = ColorizationHead()
        self.classify = ClassificationHead(num_classes)
    
    def forward(self, x):
        low = self.low_level(x)
        g256, g512 = self.global_feat(low)
        mid = self.mid_level(low)
        fused = self.fusion(g256, mid)
        ab = self.colorize(fused)
        cls = self.classify(g512)
        return ab, cls

# ------------------------------------------------------------------------------
# 5. NOVELTY: VGG-16 Perceptual Loss
# ------------------------------------------------------------------------------
class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg16(pretrained=True).features
        self.vgg_submodel = nn.Sequential(*list(vgg.children())[:16])
        for param in self.vgg_submodel.parameters():
            param.requires_grad = False
        self.mse = nn.MSELoss()

    def forward(self, predicted_rgb, target_rgb):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(predicted_rgb.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(predicted_rgb.device)
        pred_norm = (predicted_rgb - mean) / std
        target_norm = (target_rgb - mean) / std
        
        pred_features = self.vgg_submodel(pred_norm)
        target_features = self.vgg_submodel(target_norm)
        return self.mse(pred_features, target_features)

# ------------------------------------------------------------------------------
# 6. Training Initialization
# ------------------------------------------------------------------------------
model = ColorizationModel(num_classes=10).to(device)
optimizer = optim.Adadelta(model.parameters(), lr=1.0)
mse_loss_fn = nn.MSELoss()
ce_loss_fn = nn.CrossEntropyLoss()
perceptual_loss_fn = VGGPerceptualLoss().to(device)

def lab_to_rgb_differentiable(L_norm, ab_norm_half):
    # Upsample ab back to original resolution
    ab_norm = F.interpolate(ab_norm_half, scale_factor=2, mode='bilinear', align_corners=False)
    
    # Denormalize back to standard ranges before conversion
    L_denorm = L_norm * 100.0
    ab_denorm = (ab_norm * 255.0) - 128.0
    
    # Concat and convert differentiably
    lab = torch.cat([L_denorm, ab_denorm], dim=1)
    return kc.lab_to_rgb(lab)

# ------------------------------------------------------------------------------
# 7. Training Loop
# ------------------------------------------------------------------------------
num_epochs = 10
lambda_p = 0.01        # Perceptual loss weight
lambda_c = 1.0/300.0   # Class weight (as per foundation paper)

print("\nStarting Training...")
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch_idx, (L_in, ab_target, rgb_target, labels) in enumerate(train_loader):
        L_in, ab_target, rgb_target, labels = L_in.to(device), ab_target.to(device), rgb_target.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        ab_pred, cls_pred = model(L_in)
        
        # Calculate Base Losses
        loss_mse = mse_loss_fn(ab_pred, ab_target)
        loss_cls = ce_loss_fn(cls_pred, labels)
        
        # Calculate Perceptual Loss
        rgb_pred = lab_to_rgb_differentiable(L_in, ab_pred)
        loss_percep = perceptual_loss_fn(rgb_pred, rgb_target)
        
        # Combined Loss
        loss = loss_mse + (lambda_c * loss_cls) + (lambda_p * loss_percep)
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        if batch_idx % 50 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}] Batch [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}")
            
    print(f"Epoch {epoch+1} Complete - Average Loss: {total_loss/len(train_loader):.4f}")

print("Training Complete!")

# ------------------------------------------------------------------------------
# 8. Evaluation & Plotting
# ------------------------------------------------------------------------------
model.eval()

with torch.no_grad():
    L_in, ab_target, rgb_target, labels = next(iter(test_loader))
    L_in = L_in.to(device)
    
    ab_pred, _ = model(L_in)
    rgb_pred_tensors = lab_to_rgb_differentiable(L_in, ab_pred).cpu()

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
fig.suptitle('Colorization Results: Grayscale -> Predicted Color -> Ground Truth', fontsize=16)

for i in range(4):
    gray = L_in[i].cpu().permute(1, 2, 0).numpy()
    pred = rgb_pred_tensors[i].permute(1, 2, 0).clamp(0, 1).numpy()
    true = rgb_target[i].permute(1, 2, 0).numpy()
    
    axes[0, i].imshow(gray, cmap='gray')
    axes[0, i].set_title("Grayscale Input")
    axes[0, i].axis('off')
    
    axes[1, i].imshow(pred)
    axes[1, i].set_title("Perceptual Colorization")
    axes[1, i].axis('off')
    
    axes[2, i].imshow(true)
    axes[2, i].set_title("Ground Truth")
    axes[2, i].axis('off')

plt.tight_layout()
plt.show()