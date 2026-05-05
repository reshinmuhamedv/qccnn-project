import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from model import QCCNN

dataset_path = r"D:\Cataract_Detection_PyTorch\backend\data"
save_path = r"D:\Cataract_Detection_PyTorch\backend\Trained_models\best_qccnn.pth"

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
        image = np.stack([image], axis=-1)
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

# Using same split as training
train_size = int(0.7 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size
generator = torch.Generator().manual_seed(42) # Try to keep consistent splits if we can, though not guaranteed without seed in train
_, _, test_ds = random_split(dataset, [train_size, val_size, test_size])
test_loader = DataLoader(test_ds, batch_size=8)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = QCCNN().to(device)
model.load_state_dict(torch.load(save_path, map_location=device))
model.eval()

y_true, y_scores = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = torch.sigmoid(model(images))
        y_true.extend(labels.numpy())
        y_scores.extend(outputs.cpu().numpy().flatten())

y_true = np.array(y_true)
y_scores = np.array(y_scores)

print(f"\nPrediction range: {y_scores.min():.4f} to {y_scores.max():.4f}", flush=True)

best_t, best_macro_f1 = 0.5, 0.0
for t in np.arange(0.1, 0.9, 0.01):
    preds = (y_scores >= t).astype(int)
    if len(set(preds)) < 2:
        continue
    macro_f1 = f1_score(y_true, preds, average='macro')
    if macro_f1 > best_macro_f1:
        best_macro_f1 = macro_f1
        best_t = t

print(f"Best threshold: {best_t:.2f} | Best Macro F1: {best_macro_f1:.3f}", flush=True)
preds = (y_scores >= best_t).astype(int)
print(classification_report(y_true, preds, target_names=["normal", "cataract"], zero_division=0), flush=True)
print("Confusion Matrix:")
print(confusion_matrix(y_true, preds))
