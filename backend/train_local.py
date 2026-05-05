import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torchvision import transforms
from model import QCCNN

dataset_path = r"D:\Cataract_Detection_PyTorch\backend\data"

class CataractDataset(Dataset):
    def __init__(self, path, transform=None):
        self.images = []
        self.labels = []
        self.transform = transform
        classes = ["normal", "cataract"]

        for label, cls in enumerate(classes):
            folder = os.path.join(path, cls)
            if not os.path.exists(folder):
                continue
            for img in os.listdir(folder):
                self.images.append(os.path.join(folder, img))
                self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = cv2.imread(self.images[idx], cv2.IMREAD_GRAYSCALE)
        image = np.stack([image], axis=-1)  # (H, W, 1)
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((64, 64)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

dataset = CataractDataset(dataset_path, transform=transform)
print(f"Total images: {len(dataset)}", flush=True)

train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_ds, val_ds, test_ds = random_split(dataset, [train_size, val_size, test_size])

train_labels = [dataset.labels[i] for i in train_ds.indices]
class_counts = [train_labels.count(0), train_labels.count(1)]
if class_counts[1] == 0:
    class_counts[1] = 1 # Avoid division by zero
class_weights = [1.0 / (c ** 0.5) for c in class_counts]
sample_weights = [class_weights[l] for l in train_labels]

sampler = WeightedRandomSampler(
    weights=torch.tensor(sample_weights, dtype=torch.float32),
    num_samples=len(sample_weights),
    replacement=True
)

train_loader = DataLoader(train_ds, batch_size=8, sampler=sampler)
val_loader = DataLoader(val_ds, batch_size=8)
test_loader = DataLoader(test_ds, batch_size=8)

def add_noise(images):
    noise = torch.randn_like(images) * 0.05
    noisy = images + noise
    return torch.clamp(noisy, -1, 1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

model = QCCNN().to(device)

# Pos weight calculation
num_positive = np.sum(np.array(dataset.labels) == 1)
num_negative = np.sum(np.array(dataset.labels) == 0)
pos_weight = num_negative / max(num_positive, 1)

criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]).to(device))

# Phase 1: CNN Warmup
model.quantum.weights.requires_grad_(False)
optimizer = optim.Adam([
    {"params": model.conv.parameters(), "lr": 0.0003},
    {"params": model.fc1.parameters(),  "lr": 0.0003},
    {"params": model.fc2.parameters(),  "lr": 0.0003},
    {"params": model.fc3.parameters(),  "lr": 0.0003},
], weight_decay=1e-4)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.3)
best_val_loss = float("inf")
save_path = r"D:\Cataract_Detection_PyTorch\backend\Trained_models\best_qccnn.pth"
os.makedirs(os.path.dirname(save_path), exist_ok=True)

print("Starting Phase 1", flush=True)
for epoch in range(5):
    model.train()
    total_loss = 0
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.float().unsqueeze(1).to(device)
        images = add_noise(images)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        if batch_idx % 5 == 0:
            print(f"Phase 1 - Epoch {epoch+1:02d} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}", flush=True)

    epoch_loss = total_loss / len(train_loader.dataset)
    
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.float().unsqueeze(1).to(device)
            out = model(images)
            val_loss += criterion(out, labels).item() * images.size(0)
    
    val_loss /= len(val_loader.dataset)
    scheduler.step(val_loss)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), save_path)
    print(f"Phase 1 - Epoch {epoch+1:02d} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f}", flush=True)

# Phase 2: Joint Training
print("Starting Phase 2", flush=True)
model.load_state_dict(torch.load(save_path))
model.quantum.weights.requires_grad_(True)
best_val_loss = float("inf")

optimizer = optim.Adam([
    {"params": model.conv.parameters(),    "lr": 0.00005},
    {"params": model.fc1.parameters(),     "lr": 0.00005},
    {"params": model.fc2.parameters(),     "lr": 0.00005},
    {"params": model.fc3.parameters(),     "lr": 0.0001},
    {"params": model.quantum.parameters(), "lr": 0.001},
], weight_decay=1e-4)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.3)

for epoch in range(5):
    model.train()
    total_loss = 0
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.float().unsqueeze(1).to(device)
        images = add_noise(images)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        if batch_idx % 5 == 0:
            print(f"Phase 2 - Epoch {epoch+1:02d} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}", flush=True)

    epoch_loss = total_loss / len(train_loader.dataset)
    
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.float().unsqueeze(1).to(device)
            out = model(images)
            val_loss += criterion(out, labels).item() * images.size(0)
    
    val_loss /= len(val_loader.dataset)
    scheduler.step(val_loss)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), save_path)
    print(f"Phase 2 - Epoch {epoch+1:02d} | Train Loss: {epoch_loss:.4f} | Val Loss: {val_loss:.4f}", flush=True)

print(f"Training complete. Best model saved to {save_path}", flush=True)
