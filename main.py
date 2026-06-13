import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models, utils
from PIL import Image
from glob import glob
from torch.cuda.amp import autocast, GradScaler
import warnings

# Set environment variable to reduce memory fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

warnings.filterwarnings('ignore')

# ==========================================
# CONFIGURATION
# ==========================================
class Config:
    dataset_dir = "Datasets" # Ensure this folder contains your FFHQ .png or .jpg files
    model_dir = "models"
    results_dir = "results"
    
    # Reduced for 6GB GPU
    img_size = 128          # Reduced from 224 to save memory
    batch_size = 16         # Reduced from 64 to fit in 6GB
    n_epochs = 20           
    lr_d = 0.0001           # Reduced discriminator learning rate
    lr_g = 0.0002           # Increased generator learning rate
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # New parameters for better training balance
    morph_ratio = 0.5       # Ratio of morphed vs real images
    morph_strength = 0.15   # Reduced morph strength to make it harder to detect
    
    # Training balance parameters
    d_steps = 1             # Discriminator steps per generator step
    g_steps = 2             # Generator steps per discriminator step
    
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

# ==========================================
# 1. FAST DATASET LOADER WITH MEMORY EFFICIENCY
# ==========================================
class FastFaceDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        # Search for images in the root and one level of subdirectories
        self.image_paths = glob(os.path.join(root_dir, '**', '*.png'), recursive=True) + \
                           glob(os.path.join(root_dir, '**', '*.jpg'), recursive=True)
        self.transform = transform
        if len(self.image_paths) == 0:
            raise RuntimeError(f"No images found in {root_dir}. Check your path!")
        print(f"Loaded {len(self.image_paths)} images.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert('RGB')
            if self.transform:
                img = self.transform(img)
            return img
        except:
            # Return a small tensor instead of full size to save memory
            return torch.zeros((3, Config.img_size, Config.img_size))

# ==========================================
# 2. IMPROVED MODEL DEFINITIONS
# ==========================================

class AttackGenerator(nn.Module):
    def __init__(self):
        super(AttackGenerator, self).__init__()
        # Stronger generator with more capacity
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Tanh() 
        )

    def forward(self, x):
        # Slightly larger perturbation to be more effective
        return self.net(x) * 0.05

class RobustDetector(nn.Module):
    def __init__(self):
        super(RobustDetector, self).__init__()
        
        self.model = models.resnet18(pretrained=True)
        num_ftrs = self.model.fc.in_features
        # Output Logits (No Sigmoid here for BCEWithLogitsLoss stability)
        self.model.fc = nn.Linear(num_ftrs, 1)
        
        # Add dropout to prevent overfitting
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        x = self.model(x)
        return self.dropout(x)


def create_batch_morphs(images, device, morph_strength=0.15):
    batch_size = images.size(0)
    # Use in-place operations to save memory
    perm = torch.randperm(batch_size, device=device)
    images_shuffle = images[perm]
    
    # Create more subtle morphs that are harder to detect
    alphas = torch.rand(batch_size, 1, 1, 1, device=device) * morph_strength + (0.5 - morph_strength/2)
    
    # Add some noise to make morphs more challenging
    noise = torch.randn_like(images) * 0.01
    morphed = alphas * images + (1 - alphas) * images_shuffle + noise
    
    return torch.clamp(morphed, -1, 1)  # Ensure values are in valid range

# ==========================================
# 4. BALANCED TRAINING FUNCTION
# ==========================================
def train():
    cfg = Config()
    print(f"Targeting device: {cfg.device}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Standard ResNet normalization
    transform = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = FastFaceDataset(cfg.dataset_dir, transform=transform)
    # Reduced num_workers to save memory
    dataloader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, 
                            num_workers=2, pin_memory=True, drop_last=True)

    generator = AttackGenerator().to(cfg.device)
    discriminator = RobustDetector().to(cfg.device)

    # Use different learning rates for better balance
    opt_g = optim.Adam(generator.parameters(), lr=cfg.lr_g, betas=(0.5, 0.999))
    opt_d = optim.Adam(discriminator.parameters(), lr=cfg.lr_d, betas=(0.5, 0.999))
    
    # Learning rate schedulers for better convergence
    scheduler_g = optim.lr_scheduler.StepLR(opt_g, step_size=5, gamma=0.9)
    scheduler_d = optim.lr_scheduler.StepLR(opt_d, step_size=5, gamma=0.9)
    
    # BCEWithLogitsLoss is safe for Autocast (Mixed Precision)
    criterion = nn.BCEWithLogitsLoss() 
    scaler = GradScaler()

    print("Starting balanced training loop...")

    # Clear cache before training
    torch.cuda.empty_cache()
    
    # Track best model
    best_acc = 0.0
    
    for epoch in range(cfg.n_epochs):
        epoch_acc = []
        epoch_start_time = time.time()
        
        # Track which step we're on
        step_count = 0
        
        for i, real_imgs in enumerate(dataloader):
            # Skip if batch size is not consistent
            if real_imgs.size(0) != cfg.batch_size:
                continue
                
            real_imgs = real_imgs.to(cfg.device, non_blocking=True)
            b_size = real_imgs.size(0)
            
            # Create morphs and labels
            morphed_imgs = create_batch_morphs(real_imgs, cfg.device, cfg.morph_strength)
            label_real = torch.zeros(b_size, 1, device=cfg.device)
            label_morph = torch.ones(b_size, 1, device=cfg.device)
            
            # Decide which model to train based on step count
            if step_count % (cfg.d_steps + cfg.g_steps) < cfg.d_steps:
                # --- TRAIN DISCRIMINATOR ---
                opt_d.zero_grad(set_to_none=True)
                
                with autocast():
                    # Real images
                    logits_real = discriminator(real_imgs)
                    loss_real = criterion(logits_real, label_real)
                    
                    # Morphed images
                    logits_morph = discriminator(morphed_imgs)
                    loss_morph = criterion(logits_morph, label_morph)
                    
                    loss_d = (loss_real + loss_morph) / 2
                
                scaler.scale(loss_d).backward()
                scaler.step(opt_d)
                scaler.update()
                
                # Track metrics
                if i % 50 == 0:
                    with torch.no_grad():
                        pred_real = torch.sigmoid(logits_real)
                        pred_morph = torch.sigmoid(logits_morph)
                        
                        acc_real = (pred_real < 0.5).float().mean()
                        acc_morph = (pred_morph > 0.5).float().mean()
                        total_acc = (acc_real + acc_morph) / 2 * 100
                        epoch_acc.append(total_acc.item())
                    
                    memory_used = torch.cuda.memory_allocated() / 1e9
                    memory_reserved = torch.cuda.memory_reserved() / 1e9
                    
                    print(f"Epoch [{epoch}/{cfg.n_epochs}] Batch {i}/{len(dataloader)} | "
                          f"D-Acc: {total_acc:.2f}% | D-Loss: {loss_d.item():.4f} | "
                          f"GPU Mem: {memory_used:.1f}/{memory_reserved:.1f}GB")
            else:
                # --- TRAIN GENERATOR ---
                opt_g.zero_grad(set_to_none=True)
                
                with autocast():
                    # Generator creates perturbation to 'hide' the morph
                    adv_morphed = morphed_imgs + generator(morphed_imgs)
                    g_logits = discriminator(adv_morphed)
                    loss_g = criterion(g_logits, label_real) 
                
                scaler.scale(loss_g).backward()
                scaler.step(opt_g)
                scaler.update()
                
                # Track metrics
                if i % 50 == 0:
                    with torch.no_grad():
                        pred_adv = torch.sigmoid(g_logits)
                        acc_adv = (pred_adv < 0.5).float().mean() * 100
                        
                        memory_used = torch.cuda.memory_allocated() / 1e9
                        memory_reserved = torch.cuda.memory_reserved() / 1e9
                        
                        print(f"Epoch [{epoch}/{cfg.n_epochs}] Batch {i}/{len(dataloader)} | "
                              f"G-Acc: {acc_adv:.2f}% | G-Loss: {loss_g.item():.4f} | "
                              f"GPU Mem: {memory_used:.1f}/{memory_reserved:.1f}GB")
            
            step_count += 1
            
            # Clear cache periodically
            if i % 100 == 0:
                torch.cuda.empty_cache()

        # --- End of Epoch Actions ---
        avg_epoch_acc = np.mean(epoch_acc) if epoch_acc else 0
        epoch_time = time.time() - epoch_start_time
        remaining_time = epoch_time * (cfg.n_epochs - epoch - 1)
        
        print(f"==> Epoch {epoch} Complete. Avg Accuracy: {avg_epoch_acc:.2f}% | "
              f"Time: {epoch_time:.1f}s, Est. remaining: {remaining_time/60:.1f}min")
        
        # Update learning rate
        scheduler_g.step()
        scheduler_d.step()
        
        # Save latest model
        latest_path = os.path.join(cfg.model_dir, "detector_latest.pth")
        torch.save(discriminator.state_dict(), latest_path)
        
        # Save best model if accuracy improved
        if avg_epoch_acc > best_acc:
            best_acc = avg_epoch_acc
            best_model_path = os.path.join(cfg.model_dir, "detector_best.pth")
            torch.save(discriminator.state_dict(), best_model_path)
            print(f"🏆 New best model saved with accuracy: {best_acc:.2f}%")
        
        # Clear cache at end of epoch
        torch.cuda.empty_cache()
        
        # Early stopping if accuracy is good
        if avg_epoch_acc > 85:
            print(f"🎉 Target accuracy reached! Stopping early.")
            break

if __name__ == "__main__":
    train()