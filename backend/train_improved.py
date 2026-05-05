"""
Improved QC-CNN Training Script
================================
Key improvements over train_local.py:
  1. Strong data augmentation (flip, rotation, affine, color jitter)
  2. Larger CNN backbone (3 conv blocks, more filters)
  3. More training epochs with cosine-annealing LR schedule
  4. Deeper quantum circuit (2 variational layers)
  5. Label smoothing in the loss function
  6. Early stopping with patience
  7. Reproducible splits with a fixed seed
"""

import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torchvision import transforms
from sklearn.metrics import f1_score
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit.quantum_info import SparsePauliOp
from torch.autograd import Function

# ─── Config ──────────────────────────────────────────────────────────────────
DATASET_PATH = r"D:\Cataract_Detection_PyTorch\backend\data"
SAVE_PATH    = r"D:\Cataract_Detection_PyTorch\backend\Trained_models\best_qccnn.pth"
SEED         = 42
N_QUBITS     = 4
N_Q_LAYERS   = 2          # deeper quantum circuit
BATCH_SIZE   = 16
P1_EPOCHS    = 15          # phase 1: CNN warm-up
P2_EPOCHS    = 15          # phase 2: joint fine-tune
P1_LR        = 5e-4
P2_CNN_LR    = 3e-5
P2_FC_LR     = 1e-4
P2_Q_LR      = 1e-3
PATIENCE     = 5           # early stopping patience
LABEL_SMOOTH = 0.05
IMG_SIZE     = 64

torch.manual_seed(SEED)
np.random.seed(SEED)

# ─── Dataset ─────────────────────────────────────────────────────────────────
class CataractDataset(Dataset):
    def __init__(self, path, transform=None):
        self.images, self.labels = [], []
        self.transform = transform
        for label, cls in enumerate(["normal", "cataract"]):
            folder = os.path.join(path, cls)
            if not os.path.exists(folder):
                continue
            for img_name in sorted(os.listdir(folder)):
                self.images.append(os.path.join(folder, img_name))
                self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = cv2.imread(self.images[idx], cv2.IMREAD_GRAYSCALE)
        image = np.stack([image], axis=-1)
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]


# Augmented transforms for training
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE + 8, IMG_SIZE + 8)),   # slight up-size for random crop
    transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(15),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
    transforms.RandomErasing(p=0.15, scale=(0.02, 0.1)),
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])


# ─── Quantum Circuit (deeper: N_Q_LAYERS variational layers) ────────────────
def create_quantum_circuit(n_qubits=N_QUBITS, n_layers=N_Q_LAYERS):
    n_weights = n_qubits * n_layers * 2   # RX + RZ per qubit per layer
    x_params = ParameterVector("x", n_qubits)
    w_params = ParameterVector("w", n_weights)

    qc = QuantumCircuit(n_qubits)

    # Feature encoding
    for i in range(n_qubits):
        qc.ry(x_params[i], i)

    # Multiple variational layers
    w_idx = 0
    for layer in range(n_layers):
        for i in range(n_qubits):
            qc.rx(w_params[w_idx], i);    w_idx += 1
            qc.rz(w_params[w_idx], i);    w_idx += 1
        # ring entanglement
        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)
        qc.cx(n_qubits - 1, 0)

    return qc, x_params, w_params, n_weights


# ─── Autograd function for QNN ──────────────────────────────────────────────
class QuantumFunction(Function):
    @staticmethod
    def forward(ctx, inputs, weights, qnn):
        ctx.qnn = qnn
        ctx.save_for_backward(inputs, weights)
        inputs_np  = inputs.detach().cpu().numpy()
        weights_np = weights.detach().cpu().numpy()
        results = []
        for inp in inputs_np:
            raw = qnn.forward(inp, weights_np)
            results.append(float(np.array(raw).flatten()[0]))
        return torch.tensor(results, dtype=torch.float32).unsqueeze(1).to(inputs.device)

    @staticmethod
    def backward(ctx, grad_output):
        inputs, weights = ctx.saved_tensors
        qnn = ctx.qnn
        inputs_np  = inputs.detach().cpu().numpy()
        weights_np = weights.detach().cpu().numpy()
        eps = 0.01

        input_grads = torch.zeros_like(inputs)
        for b in range(inputs_np.shape[0]):
            for i in range(inputs_np.shape[1]):
                inp_p = inputs_np[b].copy(); inp_p[i] += eps
                inp_m = inputs_np[b].copy(); inp_m[i] -= eps
                f_p = float(np.array(qnn.forward(inp_p, weights_np)).flatten()[0])
                f_m = float(np.array(qnn.forward(inp_m, weights_np)).flatten()[0])
                input_grads[b, i] = (f_p - f_m) / (2 * eps)
        input_grads = input_grads * grad_output

        weight_grads = torch.zeros_like(weights)
        for i in range(weights_np.shape[0]):
            w_p = weights_np.copy(); w_p[i] += eps
            w_m = weights_np.copy(); w_m[i] -= eps
            batch_grad = 0.0
            for b in range(inputs_np.shape[0]):
                f_p = float(np.array(qnn.forward(inputs_np[b], w_p)).flatten()[0])
                f_m = float(np.array(qnn.forward(inputs_np[b], w_m)).flatten()[0])
                batch_grad += (f_p - f_m) / (2 * eps)
            weight_grads[i] = batch_grad * grad_output.mean()

        return input_grads, weight_grads, None


# ─── Quantum Layer ───────────────────────────────────────────────────────────
class QuantumLayerV2(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, n_layers=N_Q_LAYERS):
        super().__init__()
        self.n_qubits = n_qubits
        qc, x_params, w_params, n_weights = create_quantum_circuit(n_qubits, n_layers)
        self.qnn = EstimatorQNN(
            circuit=qc,
            input_params=x_params,
            weight_params=w_params,
            observables=SparsePauliOp("Z" * n_qubits),
        )
        self.weights = nn.Parameter(torch.randn(n_weights) * 0.01)

    def forward(self, x):
        return QuantumFunction.apply(x, self.weights, self.qnn)


# ─── Improved QC-CNN ─────────────────────────────────────────────────────────
class ImprovedQCCNN(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, n_q_layers=N_Q_LAYERS):
        super().__init__()
        self.n_qubits = n_qubits

        # Deeper CNN backbone (3 conv blocks)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),                # 32x32

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),                # 16x16

            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)),   # 2x2
        )

        # 64 * 2 * 2 = 256
        self.fc1 = nn.Linear(256, 128)
        self.fc2 = nn.Linear(128, 32)
        self.fc3 = nn.Linear(32, n_qubits, bias=False)

        self.dropout = nn.Dropout(0.4)
        self.quantum = QuantumLayerV2(n_qubits, n_q_layers)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        x = torch.tanh(x) * torch.pi
        x = self.quantum(x)
        return x


# ─── Smoothed BCE Loss ───────────────────────────────────────────────────────
class SmoothedBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight=None, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing
        self.loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, targets):
        targets = targets * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return self.loss_fn(logits, targets)


# ─── Training helpers ────────────────────────────────────────────────────────
def add_noise(images, std=0.03):
    noise = torch.randn_like(images) * std
    return torch.clamp(images + noise, -1, 1)


def train_one_epoch(model, loader, optimizer, criterion, device, phase_name, epoch):
    model.train()
    total_loss, n_samples = 0.0, 0
    for batch_idx, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)
        images = add_noise(images)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        n_samples += images.size(0)
        if batch_idx % 10 == 0:
            print(f"  {phase_name} Epoch {epoch:02d} | Batch {batch_idx}/{len(loader)} | Loss: {loss.item():.4f}", flush=True)

    return total_loss / n_samples


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, n_samples = 0.0, 0
    y_true, y_scores = [], []
    for images, labels in loader:
        images = images.to(device)
        labels_t = labels.float().unsqueeze(1).to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels_t).item() * images.size(0)
        n_samples += images.size(0)
        y_true.extend(labels.numpy())
        y_scores.extend(torch.sigmoid(outputs).cpu().numpy().flatten())

    avg_loss = total_loss / n_samples
    y_true, y_scores = np.array(y_true), np.array(y_scores)

    # find best threshold by macro-F1
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.3, 0.7, 0.01):
        preds = (y_scores >= t).astype(int)
        if len(set(preds)) < 2:
            continue
        mf1 = f1_score(y_true, preds, average='macro')
        if mf1 > best_f1:
            best_f1, best_t = mf1, t

    return avg_loss, best_f1, best_t


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # --- Dataset & splits ---
    full_dataset = CataractDataset(DATASET_PATH, transform=None)   # transforms applied per-split
    total = len(full_dataset)
    train_size = int(0.7 * total)
    val_size   = int(0.15 * total)
    test_size  = total - train_size - val_size

    generator = torch.Generator().manual_seed(SEED)
    train_ds, val_ds, test_ds = random_split(full_dataset, [train_size, val_size, test_size], generator=generator)

    # Wrap with transforms
    class TransformSubset(Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            image, label = self.subset[idx]
            if self.transform:
                image = self.transform(image)
            return image, label

    # Override __getitem__ in original dataset to return raw image
    class RawCataractDataset(CataractDataset):
        def __getitem__(self, idx):
            image = cv2.imread(self.images[idx], cv2.IMREAD_GRAYSCALE)
            image = np.stack([image], axis=-1)
            return image, self.labels[idx]

    # Re-create with raw images
    raw_dataset = RawCataractDataset(DATASET_PATH)
    generator2 = torch.Generator().manual_seed(SEED)
    train_ds, val_ds, test_ds = random_split(raw_dataset, [train_size, val_size, test_size], generator=generator2)

    train_ds_aug = TransformSubset(train_ds, train_transform)
    val_ds_t     = TransformSubset(val_ds,   val_transform)
    test_ds_t    = TransformSubset(test_ds,  val_transform)

    # Weighted sampler for class imbalance
    train_labels = [raw_dataset.labels[i] for i in train_ds.indices]
    class_counts = [train_labels.count(0), train_labels.count(1)]
    print(f"Train class distribution: normal={class_counts[0]}, cataract={class_counts[1]}", flush=True)
    class_weights = [1.0 / max(c, 1) for c in class_counts]
    sample_weights = [class_weights[l] for l in train_labels]
    sampler = WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.float32),
                                     num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds_aug, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader   = DataLoader(val_ds_t,     batch_size=BATCH_SIZE, num_workers=0)
    test_loader  = DataLoader(test_ds_t,    batch_size=BATCH_SIZE, num_workers=0)

    print(f"Split sizes - train: {train_size} | val: {val_size} | test: {test_size}", flush=True)

    # --- Model ---
    model = ImprovedQCCNN(N_QUBITS, N_Q_LAYERS).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params}", flush=True)

    # --- Loss ---
    num_pos = sum(1 for l in raw_dataset.labels if l == 1)
    num_neg = sum(1 for l in raw_dataset.labels if l == 0)
    pos_weight = torch.tensor([num_neg / max(num_pos, 1)], dtype=torch.float32).to(device)
    criterion = SmoothedBCEWithLogitsLoss(pos_weight=pos_weight, smoothing=LABEL_SMOOTH)

    # ═══════════════════════════════════════════════════════════════════════════
    #  PHASE 1: CNN Warm-up (quantum weights frozen)
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "="*60, flush=True)
    print(" PHASE 1: CNN Warm-up", flush=True)
    print("="*60, flush=True)

    model.quantum.weights.requires_grad_(False)
    optimizer = optim.AdamW([
        {"params": model.conv.parameters(), "lr": P1_LR},
        {"params": model.fc1.parameters(),  "lr": P1_LR},
        {"params": model.fc2.parameters(),  "lr": P1_LR},
        {"params": model.fc3.parameters(),  "lr": P1_LR},
    ], weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=P1_EPOCHS, eta_min=1e-6)

    best_val_f1 = 0.0
    wait = 0
    for epoch in range(1, P1_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, "P1", epoch)
        val_loss, val_f1, val_t = validate(model, val_loader, criterion, device)
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]
        print(f"P1 Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val F1: {val_f1:.3f} (t={val_t:.2f}) | LR: {lr_now:.2e}", flush=True)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  * Saved (best F1={best_val_f1:.3f})", flush=True)
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stopping at epoch {epoch}", flush=True)
                break

    # ═══════════════════════════════════════════════════════════════════════════
    #  PHASE 2: Joint fine-tuning (all weights trainable)
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "="*60, flush=True)
    print(" PHASE 2: Joint Fine-tune", flush=True)
    print("="*60, flush=True)

    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    model.quantum.weights.requires_grad_(True)

    optimizer = optim.AdamW([
        {"params": model.conv.parameters(),    "lr": P2_CNN_LR},
        {"params": model.fc1.parameters(),     "lr": P2_FC_LR},
        {"params": model.fc2.parameters(),     "lr": P2_FC_LR},
        {"params": model.fc3.parameters(),     "lr": P2_FC_LR},
        {"params": model.quantum.parameters(), "lr": P2_Q_LR},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=P2_EPOCHS, eta_min=1e-6)

    best_val_f1 = 0.0
    wait = 0
    for epoch in range(1, P2_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, "P2", epoch)
        val_loss, val_f1, val_t = validate(model, val_loader, criterion, device)
        scheduler.step()
        lr_now = scheduler.get_last_lr()[0]
        print(f"P2 Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val F1: {val_f1:.3f} (t={val_t:.2f}) | LR: {lr_now:.2e}", flush=True)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  * Saved (best F1={best_val_f1:.3f})", flush=True)
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print(f"  Early stopping at epoch {epoch}", flush=True)
                break

    # ═══════════════════════════════════════════════════════════════════════════
    #  Final evaluation on test set
    # ═══════════════════════════════════════════════════════════════════════════
    print("\n" + "="*60, flush=True)
    print(" Final Evaluation on Test Set", flush=True)
    print("="*60, flush=True)

    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    test_loss, test_f1, test_t = validate(model, test_loader, criterion, device)

    # Full classification report
    from sklearn.metrics import classification_report, confusion_matrix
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
    preds = (y_scores >= test_t).astype(int)

    print(f"\nPrediction range: {y_scores.min():.4f} to {y_scores.max():.4f}")
    print(f"Optimal threshold: {test_t:.2f} | Test Macro F1: {test_f1:.3f}")
    print(classification_report(y_true, preds, target_names=["normal", "cataract"], zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, preds))
    print(f"\nBest model saved to: {SAVE_PATH}", flush=True)


if __name__ == "__main__":
    main()
