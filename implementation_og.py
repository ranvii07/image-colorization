import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import kornia.color as kc
import matplotlib.pyplot as plt

# setup device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# setup STL-10 dataset
data_path = './dataset'
os.makedirs(data_path, exist_ok=True)

train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

# load datasets directly (we'll handle color space conversion on the GPU for speed)
train_set = torchvision.datasets.STL10(root=data_path, split='train', download=True, transform=train_transform)
test_set = torchvision.datasets.STL10(root=data_path, split='test', download=True, transform=transforms.ToTensor())

# increased num_workers to prevent CPU bottlenecking
train_loader = DataLoader(train_set, batch_size=32, shuffle=True, num_workers=2)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False, num_workers=2)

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
    def forward(self, x): 
        return self.layers(x)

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
    def forward(self, x): 
        return self.layers(x)

class LinearFusionLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(512, 256, 1), nn.BatchNorm2d(256), nn.ReLU(True))

    def forward(self, global_feat, mid_feat):
        B, _, H, W = mid_feat.shape
        # tile the global feature map spatially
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
    def forward(self, x): 
        return self.layers(x)

class ClassificationHead(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(True),
            nn.Linear(256, num_classes)
        )
    def forward(self, x): 
        return self.layers(x)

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

class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        # use the modern weights API and slice up to relu3_3 (layer 16)
        vgg_features = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.vgg_submodel = vgg_features[:16]
        
        for param in self.vgg_submodel.parameters():
            param.requires_grad = False
            
        # put vgg in eval mode so dropout/batchnorm stay frozen
        self.vgg_submodel.eval()
        self.mse = nn.MSELoss()

    def forward(self, predicted_rgb, target_rgb):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(predicted_rgb.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(predicted_rgb.device)
        
        pred_norm = (predicted_rgb - mean) / std
        target_norm = (target_rgb - mean) / std
        
        pred_features = self.vgg_submodel(pred_norm)
        target_features = self.vgg_submodel(target_norm)
        return self.mse(pred_features, target_features)


# init training
model = ColorizationModel(num_classes=10).to(device)
optimizer = optim.Adadelta(model.parameters(), lr=1.0)

mse_loss_fn = nn.MSELoss()
ce_loss_fn = nn.CrossEntropyLoss()
perceptual_loss_fn = VGGPerceptualLoss().to(device)

epochs = 10
w_percep = 0.01
w_class = 1.0 / 300.0

print("starting training...")

for epoch in range(epochs):
    model.train()
    running_loss = 0
    
    for i, (rgb_imgs, labels) in enumerate(train_loader):
        rgb_imgs = rgb_imgs.to(device)
        labels = labels.to(device)
        
        # apply kornia rgb -> lab conversion entirely on the gpu to prevent cpu bottlenecks
        lab_imgs = kc.rgb_to_lab(rgb_imgs)
        
        # split out channels and normalize
        l_in = lab_imgs[:, 0:1, :, :] / 100.0
        ab_target = (lab_imgs[:, 1:3, :, :] + 128.0) / 255.0
        
        # the colorization head outputs at half resolution, so we downsample the target
        ab_target_half = F.interpolate(ab_target, scale_factor=0.5, mode='bilinear', align_corners=False)
        
        optimizer.zero_grad()
        
        ab_pred, cls_pred = model(l_in)
        
        # base losses
        l_mse = mse_loss_fn(ab_pred, ab_target_half)
        l_cls = ce_loss_fn(cls_pred, labels)
        
        # reconstruct the predicted rgb image for the vgg loss
        ab_pred_up = F.interpolate(ab_pred, scale_factor=2, mode='bilinear', align_corners=False)
        pred_lab = torch.cat([l_in * 100.0, (ab_pred_up * 255.0) - 128.0], dim=1)
        pred_rgb = kc.lab_to_rgb(pred_lab)
        
        l_percep = perceptual_loss_fn(pred_rgb, rgb_imgs)
        
        total_loss = l_mse + (w_class * l_cls) + (w_percep * l_percep)
        
        total_loss.backward()
        optimizer.step()
        running_loss += total_loss.item()
        
        if i % 50 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] Batch [{i}/{len(train_loader)}] Loss: {total_loss.item():.4f}")
            
    print(f"Epoch {epoch+1} complete - avg loss: {running_loss/len(train_loader):.4f}")


# evaluation & plotting
model.eval()

with torch.no_grad():
    # grab a batch from the test set
    test_imgs, _ = next(iter(test_loader))
    test_imgs = test_imgs.to(device)
    
    lab_test = kc.rgb_to_lab(test_imgs)
    l_in = lab_test[:, 0:1, :, :] / 100.0
    
    ab_out, _ = model(l_in)
    
    # upsample and convert back to rgb for display
    ab_out_up = F.interpolate(ab_out, scale_factor=2, mode='bilinear', align_corners=False)
    out_lab = torch.cat([l_in * 100.0, (ab_out_up * 255.0) - 128.0], dim=1)
    
    # clamp ensures matplotlib doesn't complain about out-of-bounds float values
    out_rgb = kc.lab_to_rgb(out_lab).cpu().clamp(0, 1)

fig, axes = plt.subplots(3, 4, figsize=(16, 12))

for i in range(4):
    gray_display = l_in[i].cpu().permute(1, 2, 0).numpy()
    pred_display = out_rgb[i].permute(1, 2, 0).numpy()
    true_display = test_imgs[i].cpu().permute(1, 2, 0).numpy()
    
    axes[0, i].imshow(gray_display, cmap='gray')
    axes[0, i].axis('off')
    if i == 0: axes[0, i].set_title("Grayscale Input")
    
    axes[1, i].imshow(pred_display)
    axes[1, i].axis('off')
    if i == 0: axes[1, i].set_title("Perceptual Colorization")
    
    axes[2, i].imshow(true_display)
    axes[2, i].axis('off')
    if i == 0: axes[2, i].set_title("Ground Truth")

plt.tight_layout()
plt.show()