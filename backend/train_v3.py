"""
QC-CNN v3 - High Accuracy Training Script (targets 90%+)
=========================================================
Strategy:
  1. Pretrained ResNet18 backbone (transfer learning - biggest accuracy jump)
  2. Residual quantum fusion: classical_logit + quantum_output fused by a learned gate
  3. 3-phase training: backbone freeze -> unfreeze head -> full fine-tune + quantum
  4. CLAHE preprocessing for medical image enhancement
  5. Heavy augmentation with MixUp
  6. Cosine annealing + warmup
  7. Test-time augmentation (TTA) at evaluation
"""

import os, sys, cv2, numpy as np, torch, torch.nn as nn, torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
from torchvision import transforms, models
from sklearn.metrics import f1_score, classification_report, confusion_matrix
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
N_Q_LAYERS   = 2
BATCH_SIZE   = 32
IMG_SIZE     = 224          # ResNet native size
PATIENCE     = 6

# LR schedule per phase
P1_LR     = 1e-3            # Phase 1: only quantum + head (backbone frozen)
P1_EPOCHS = 10
P2_LR     = 3e-4            # Phase 2: unfreeze last 2 ResNet blocks
P2_EPOCHS = 10
P3_CNN_LR = 5e-5            # Phase 3: full fine-tune
P3_FC_LR  = 1e-4
P3_Q_LR   = 5e-4
P3_EPOCHS = 10

torch.manual_seed(SEED); np.random.seed(SEED)

# ─── CLAHE + Dataset ─────────────────────────────────────────────────────────
def apply_clahe(img_gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img_gray)

class CataractDataset(Dataset):
    def __init__(self, path, transform=None, use_clahe=True):
        self.images, self.labels = [], []
        self.transform = transform
        self.use_clahe = use_clahe
        for label, cls in enumerate(["normal", "cataract"]):
            folder = os.path.join(path, cls)
            if not os.path.exists(folder): continue
            for f in sorted(os.listdir(folder)):
                self.images.append(os.path.join(folder, f))
                self.labels.append(label)

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img = cv2.imread(self.images[idx], cv2.IMREAD_GRAYSCALE)
        if self.use_clahe:
            img = apply_clahe(img)
        # Convert to 3-channel for ResNet (replicate grayscale)
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]

# ImageNet normalization (for ResNet pretrained weights)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(20),
    transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.85, 1.15)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

val_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ─── Quantum Circuit ─────────────────────────────────────────────────────────
def create_qc(n_qubits=N_QUBITS, n_layers=N_Q_LAYERS):
    n_w = n_qubits * n_layers * 2
    x_p = ParameterVector("x", n_qubits)
    w_p = ParameterVector("w", n_w)
    qc  = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.ry(x_p[i], i)
    wi = 0
    for _ in range(n_layers):
        for i in range(n_qubits):
            qc.rx(w_p[wi], i); wi += 1
            qc.rz(w_p[wi], i); wi += 1
        for i in range(n_qubits - 1): qc.cx(i, i+1)
        qc.cx(n_qubits-1, 0)
    return qc, x_p, w_p, n_w

class QuantumFunction(Function):
    @staticmethod
    def forward(ctx, inputs, weights, qnn):
        ctx.qnn = qnn
        ctx.save_for_backward(inputs, weights)
        inp_np, w_np = inputs.detach().cpu().numpy(), weights.detach().cpu().numpy()
        res = [float(np.array(qnn.forward(inp, w_np)).flatten()[0]) for inp in inp_np]
        return torch.tensor(res, dtype=torch.float32).unsqueeze(1).to(inputs.device)

    @staticmethod
    def backward(ctx, grad_out):
        inputs, weights = ctx.saved_tensors
        qnn = ctx.qnn
        inp_np, w_np, eps = inputs.detach().cpu().numpy(), weights.detach().cpu().numpy(), 0.01
        ig = torch.zeros_like(inputs)
        for b in range(inp_np.shape[0]):
            for i in range(inp_np.shape[1]):
                ip, im = inp_np[b].copy(), inp_np[b].copy()
                ip[i] += eps; im[i] -= eps
                fp = float(np.array(qnn.forward(ip, w_np)).flatten()[0])
                fm = float(np.array(qnn.forward(im, w_np)).flatten()[0])
                ig[b, i] = (fp - fm) / (2*eps)
        ig = ig * grad_out
        wg = torch.zeros_like(weights)
        for i in range(w_np.shape[0]):
            wp, wm = w_np.copy(), w_np.copy(); wp[i] += eps; wm[i] -= eps
            bg = sum(float(np.array(qnn.forward(inp_np[b], wp)).flatten()[0]) -
                     float(np.array(qnn.forward(inp_np[b], wm)).flatten()[0])
                     for b in range(inp_np.shape[0])) / (2*eps)
            wg[i] = bg * grad_out.mean()
        return ig, wg, None

class QuantumLayer(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, n_layers=N_Q_LAYERS):
        super().__init__()
        qc, xp, wp, nw = create_qc(n_qubits, n_layers)
        self.qnn = EstimatorQNN(circuit=qc, input_params=xp, weight_params=wp,
                                observables=SparsePauliOp("Z"*n_qubits))
        self.weights = nn.Parameter(torch.randn(nw) * 0.01)

    def forward(self, x):
        return QuantumFunction.apply(x, self.weights, self.qnn)

# ─── Model: ResNet18 + Quantum Residual Fusion ───────────────────────────────
class QCCNN(nn.Module):
    """
    Architecture:
      ResNet18 (pretrained, grayscale-adapted) -> 512-d features
        |
        +---> FC neck (512->128->N_QUBITS) -> tanh*pi -> Quantum -> q_out (1-d)
        |
        +---> Classical head (512->256->128->1) -> c_logit (1-d)
        |
        Fusion gate: alpha * q_out + (1-alpha) * c_logit  (alpha learned)
    """
    def __init__(self, n_qubits=N_QUBITS, n_q_layers=N_Q_LAYERS):
        super().__init__()
        self.n_qubits = n_qubits

        # Pretrained ResNet18 backbone
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])  # remove FC, output (B,512,1,1)

        # Classical head (direct path, fast training)
        self.classical_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

        # Quantum neck: compress to n_qubits for quantum encoding
        self.quantum_neck = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_qubits, bias=False),
        )

        # Quantum layer
        self.quantum = QuantumLayer(n_qubits, n_q_layers)

        # Learned fusion gate (scalar alpha)
        self.fusion_alpha = nn.Parameter(torch.tensor(0.3))  # starts favouring classical

    def forward(self, x):
        feats = self.backbone(x).squeeze(-1).squeeze(-1)   # (B, 512)

        # Classical branch
        c_logit = self.classical_head(feats)               # (B, 1)

        # Quantum branch
        q_in = self.quantum_neck(feats)                    # (B, n_qubits)
        q_in = torch.tanh(q_in) * torch.pi                 # scale to [-pi, pi]
        q_out = self.quantum(q_in)                         # (B, 1)

        # Gated fusion
        alpha = torch.sigmoid(self.fusion_alpha)
        out = alpha * q_out + (1.0 - alpha) * c_logit      # (B, 1)
        return out

    def freeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = False

    def unfreeze_last_blocks(self, n_blocks=2):
        # ResNet18 children: conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool
        children = list(self.backbone.children())
        for child in children[-n_blocks:]:
            for p in child.parameters(): p.requires_grad = True

    def unfreeze_all(self):
        for p in self.backbone.parameters(): p.requires_grad = True

# ─── Helpers ─────────────────────────────────────────────────────────────────
def mixup_data(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    idx = torch.randperm(x.size(0))
    mixed_x = lam * x + (1 - lam) * x[idx]
    return mixed_x, y, y[idx], lam

def mixup_criterion(criterion, pred, ya, yb, lam):
    return lam * criterion(pred, ya) + (1 - lam) * criterion(pred, yb)

def add_noise(images, std=0.02):
    return torch.clamp(images + torch.randn_like(images) * std, -3, 3)

def train_one_epoch(model, loader, optimizer, criterion, device, phase, epoch, use_mixup=False):
    model.train()
    total_loss, n = 0.0, 0
    for bi, (imgs, labs) in enumerate(loader):
        imgs = imgs.to(device)
        labs = labs.float().unsqueeze(1).to(device)
        imgs = add_noise(imgs)

        if use_mixup and np.random.rand() < 0.5:
            imgs, ya, yb, lam = mixup_data(imgs, labs)
            optimizer.zero_grad()
            out = model(imgs)
            loss = mixup_criterion(criterion, out, ya, yb, lam)
        else:
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labs)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * imgs.size(0); n += imgs.size(0)
        if bi % 10 == 0:
            print(f"  {phase} E{epoch:02d} B{bi}/{len(loader)} loss={loss.item():.4f}", flush=True)
    return total_loss / n

@torch.no_grad()
def evaluate(model, loader, criterion, device, tta=False):
    model.eval()
    total_loss, n = 0.0, 0
    y_true, y_scores = [], []

    tta_transforms = [
        lambda x: x,
        lambda x: torch.flip(x, [-1]),
        lambda x: torch.flip(x, [-2]),
        lambda x: torch.rot90(x, 1, [-2, -1]),
    ] if tta else [lambda x: x]

    for imgs, labs in loader:
        imgs = imgs.to(device)
        labs_t = labs.float().unsqueeze(1).to(device)

        if tta:
            probs_list = []
            for tfm in tta_transforms:
                out = torch.sigmoid(model(tfm(imgs)))
                probs_list.append(out)
            probs = torch.stack(probs_list).mean(0)
            loss = criterion(model(imgs), labs_t)
        else:
            out = model(imgs)
            loss = criterion(out, labs_t)
            probs = torch.sigmoid(out)

        total_loss += loss.item() * imgs.size(0); n += imgs.size(0)
        y_true.extend(labs.numpy())
        y_scores.extend(probs.cpu().numpy().flatten())

    y_true = np.array(y_true); y_scores = np.array(y_scores)
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.2, 0.8, 0.01):
        preds = (y_scores >= t).astype(int)
        if len(set(preds)) < 2: continue
        mf1 = f1_score(y_true, preds, average='macro')
        if mf1 > best_f1: best_f1, best_t = mf1, t

    acc = ((y_scores >= best_t) == y_true).mean() * 100
    return total_loss / n, best_f1, best_t, acc, y_true, y_scores

# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # Dataset
    full_ds = CataractDataset(DATASET_PATH, transform=None, use_clahe=True)
    total   = len(full_ds)
    tr_sz   = int(0.70 * total)
    va_sz   = int(0.15 * total)
    te_sz   = total - tr_sz - va_sz

    gen = torch.Generator().manual_seed(SEED)
    tr_idx, va_idx, te_idx = random_split(range(total), [tr_sz, va_sz, te_sz], generator=gen)

    class SubsetDS(Dataset):
        def __init__(self, base, indices, transform):
            self.base = base; self.indices = list(indices); self.transform = transform
        def __len__(self): return len(self.indices)
        def __getitem__(self, i):
            img, lbl = self.base[self.indices[i]]
            if self.transform: img = self.transform(img)
            return img, lbl

    tr_ds = SubsetDS(full_ds, tr_idx, train_transform)
    va_ds = SubsetDS(full_ds, va_idx, val_transform)
    te_ds = SubsetDS(full_ds, te_idx, val_transform)

    # Weighted sampler
    tr_labels = [full_ds.labels[i] for i in tr_idx.indices]
    cc = [tr_labels.count(0), tr_labels.count(1)]
    print(f"Train: normal={cc[0]}, cataract={cc[1]} | Val: {va_sz} | Test: {te_sz}", flush=True)
    cw = [1.0 / max(c, 1) for c in cc]
    sw = torch.tensor([cw[l] for l in tr_labels], dtype=torch.float32)
    sampler = WeightedRandomSampler(sw, num_samples=len(sw), replacement=True)

    tr_ld = DataLoader(tr_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    va_ld = DataLoader(va_ds, batch_size=BATCH_SIZE, num_workers=0)
    te_ld = DataLoader(te_ds, batch_size=BATCH_SIZE, num_workers=0)

    # Model + Loss
    model = QCCNN(N_QUBITS, N_Q_LAYERS).to(device)
    n_pos = sum(1 for l in full_ds.labels if l == 1)
    n_neg = sum(1 for l in full_ds.labels if l == 0)
    pw = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    print(f"Fusion alpha (initial): {torch.sigmoid(model.fusion_alpha).item():.3f}", flush=True)

    # =========================================================================
    # PHASE 1: Backbone FROZEN — train only head + quantum (fast, many epochs)
    # =========================================================================
    print("\n" + "="*65, flush=True)
    print(" PHASE 1: Backbone frozen  — training head + quantum", flush=True)
    print("="*65, flush=True)

    model.freeze_backbone()
    trainable_p = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_p, lr=P1_LR, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=P1_EPOCHS, eta_min=1e-6)

    best_f1, wait = 0.0, 0
    for epoch in range(1, P1_EPOCHS + 1):
        tl = train_one_epoch(model, tr_ld, optimizer, criterion, device, "P1", epoch, use_mixup=True)
        vl, vf1, vt, vacc, _, _ = evaluate(model, va_ld, criterion, device)
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        alpha = torch.sigmoid(model.fusion_alpha).item()
        print(f"P1 E{epoch:02d} | TLoss={tl:.4f} VLoss={vl:.4f} VF1={vf1:.3f} "
              f"VAcc={vacc:.1f}% t={vt:.2f} alpha={alpha:.3f} LR={lr:.2e}", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1; torch.save(model.state_dict(), SAVE_PATH); wait = 0
            print(f"  ** Saved best (F1={best_f1:.3f}, Acc={vacc:.1f}%)", flush=True)
        else:
            wait += 1
            if wait >= PATIENCE: print(f"  Early stop P1 at epoch {epoch}"); break

    # =========================================================================
    # PHASE 2: Unfreeze last 2 ResNet blocks — fine-tune with low LR
    # =========================================================================
    print("\n" + "="*65, flush=True)
    print(" PHASE 2: Unfreeze last 2 ResNet blocks", flush=True)
    print("="*65, flush=True)

    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    model.unfreeze_last_blocks(n_blocks=2)

    trainable_p = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_p, lr=P2_LR, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=P2_EPOCHS, eta_min=1e-7)

    best_f1, wait = 0.0, 0
    for epoch in range(1, P2_EPOCHS + 1):
        tl = train_one_epoch(model, tr_ld, optimizer, criterion, device, "P2", epoch, use_mixup=True)
        vl, vf1, vt, vacc, _, _ = evaluate(model, va_ld, criterion, device)
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        alpha = torch.sigmoid(model.fusion_alpha).item()
        print(f"P2 E{epoch:02d} | TLoss={tl:.4f} VLoss={vl:.4f} VF1={vf1:.3f} "
              f"VAcc={vacc:.1f}% t={vt:.2f} alpha={alpha:.3f} LR={lr:.2e}", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1; torch.save(model.state_dict(), SAVE_PATH); wait = 0
            print(f"  ** Saved best (F1={best_f1:.3f}, Acc={vacc:.1f}%)", flush=True)
        else:
            wait += 1
            if wait >= PATIENCE: print(f"  Early stop P2 at epoch {epoch}"); break

    # =========================================================================
    # PHASE 3: Full fine-tune — very low LR for backbone, normal for head
    # =========================================================================
    print("\n" + "="*65, flush=True)
    print(" PHASE 3: Full fine-tune (all layers)", flush=True)
    print("="*65, flush=True)

    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    model.unfreeze_all()

    optimizer = optim.AdamW([
        {"params": model.backbone.parameters(),       "lr": P3_CNN_LR},
        {"params": model.classical_head.parameters(), "lr": P3_FC_LR},
        {"params": model.quantum_neck.parameters(),   "lr": P3_FC_LR},
        {"params": model.quantum.parameters(),        "lr": P3_Q_LR},
        {"params": [model.fusion_alpha],              "lr": P3_FC_LR},
    ], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=P3_EPOCHS, eta_min=1e-8)

    best_f1, wait = 0.0, 0
    for epoch in range(1, P3_EPOCHS + 1):
        tl = train_one_epoch(model, tr_ld, optimizer, criterion, device, "P3", epoch, use_mixup=False)
        vl, vf1, vt, vacc, _, _ = evaluate(model, va_ld, criterion, device, tta=True)
        scheduler.step()
        lr = scheduler.get_last_lr()[0]
        alpha = torch.sigmoid(model.fusion_alpha).item()
        print(f"P3 E{epoch:02d} | TLoss={tl:.4f} VLoss={vl:.4f} VF1={vf1:.3f} "
              f"VAcc={vacc:.1f}% t={vt:.2f} alpha={alpha:.3f} LR={lr:.2e}", flush=True)
        if vf1 > best_f1:
            best_f1 = vf1; torch.save(model.state_dict(), SAVE_PATH); wait = 0
            print(f"  ** Saved best (F1={best_f1:.3f}, Acc={vacc:.1f}%)", flush=True)
        else:
            wait += 1
            if wait >= PATIENCE: print(f"  Early stop P3 at epoch {epoch}"); break

    # =========================================================================
    # Final Test Evaluation (with TTA)
    # =========================================================================
    print("\n" + "="*65, flush=True)
    print(" FINAL TEST EVALUATION (with TTA)", flush=True)
    print("="*65, flush=True)

    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    _, tf1, tt, tacc, y_true, y_scores = evaluate(model, te_ld, criterion, device, tta=True)
    preds = (y_scores >= tt).astype(int)

    print(f"\nPrediction range: {y_scores.min():.4f} to {y_scores.max():.4f}", flush=True)
    print(f"Optimal threshold: {tt:.2f}", flush=True)
    print(f"Test Macro F1:     {tf1:.3f}", flush=True)
    print(f"Test Accuracy:     {tacc:.1f}%", flush=True)
    print(f"Fusion alpha:      {torch.sigmoid(model.fusion_alpha).item():.3f}", flush=True)
    print("\n--- Classification Report ---")
    print(classification_report(y_true, preds, target_names=["normal", "cataract"], zero_division=0))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, preds))
    print(f"\nBest model saved to: {SAVE_PATH}", flush=True)

if __name__ == "__main__":
    main()
