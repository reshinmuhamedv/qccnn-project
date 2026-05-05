
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit.quantum_info import SparsePauliOp
from torch.autograd import Function
from torchvision import models

N_QUBITS  = 4
N_Q_LAYERS = 2

# ── Quantum Circuit ──────────────────────────────────────────────────────────
def create_quantum_circuit(n_qubits=N_QUBITS, n_layers=N_Q_LAYERS):
    n_weights = n_qubits * n_layers * 2
    x_params  = ParameterVector("x", n_qubits)
    w_params  = ParameterVector("w", n_weights)
    qc = QuantumCircuit(n_qubits)
    for i in range(n_qubits):
        qc.ry(x_params[i], i)
    wi = 0
    for _ in range(n_layers):
        for i in range(n_qubits):
            qc.rx(w_params[wi], i); wi += 1
            qc.rz(w_params[wi], i); wi += 1
        for i in range(n_qubits - 1):
            qc.cx(i, i + 1)
        qc.cx(n_qubits - 1, 0)
    return qc, x_params, w_params, n_weights

# ── Autograd bridge ──────────────────────────────────────────────────────────
class QuantumFunction(Function):
    @staticmethod
    def forward(ctx, inputs, weights, qnn):
        ctx.qnn = qnn
        ctx.save_for_backward(inputs, weights)
        inp_np = inputs.detach().cpu().numpy()
        w_np   = weights.detach().cpu().numpy()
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
                ig[b, i] = (float(np.array(qnn.forward(ip, w_np)).flatten()[0]) -
                            float(np.array(qnn.forward(im, w_np)).flatten()[0])) / (2*eps)
        ig *= grad_out
        wg = torch.zeros_like(weights)
        for i in range(w_np.shape[0]):
            wp, wm = w_np.copy(), w_np.copy(); wp[i] += eps; wm[i] -= eps
            bg = sum(float(np.array(qnn.forward(inp_np[b], wp)).flatten()[0]) -
                     float(np.array(qnn.forward(inp_np[b], wm)).flatten()[0])
                     for b in range(inp_np.shape[0])) / (2*eps)
            wg[i] = bg * grad_out.mean()
        return ig, wg, None

# ── Quantum Layer ────────────────────────────────────────────────────────────
class QuantumLayer(nn.Module):
    def __init__(self, n_qubits=N_QUBITS, n_layers=N_Q_LAYERS):
        super().__init__()
        qc, xp, wp, nw = create_quantum_circuit(n_qubits, n_layers)
        self.qnn = EstimatorQNN(circuit=qc, input_params=xp, weight_params=wp,
                                observables=SparsePauliOp("Z" * n_qubits))
        self.weights = nn.Parameter(torch.randn(nw) * 0.01)

    def forward(self, x):
        return QuantumFunction.apply(x, self.weights, self.qnn)

# ── QCCNN: ResNet18 backbone + Quantum Residual Fusion ──────────────────────
class QCCNN(nn.Module):
    """
    ResNet18 (pretrained) -> 512-d features
      Classical head: 512 -> 256 -> 128 -> 1 (c_logit)
      Quantum neck:   512 -> 128 -> N_QUBITS -> tanh*pi -> Quantum (q_out)
      Output: sigmoid(alpha)*q_out + (1-sigmoid(alpha))*c_logit
    """
    def __init__(self, n_qubits=N_QUBITS, n_q_layers=N_Q_LAYERS):
        super().__init__()
        self.n_qubits = n_qubits

        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])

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

        self.quantum_neck = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_qubits, bias=False),
        )

        self.quantum = QuantumLayer(n_qubits, n_q_layers)
        self.fusion_alpha = nn.Parameter(torch.tensor(0.3))

    def forward(self, x):
        feats   = self.backbone(x).squeeze(-1).squeeze(-1)
        c_logit = self.classical_head(feats)
        q_in    = torch.tanh(self.quantum_neck(feats)) * torch.pi
        q_out   = self.quantum(q_in)
        alpha   = torch.sigmoid(self.fusion_alpha)
        return alpha * q_out + (1.0 - alpha) * c_logit

    def freeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = False

    def unfreeze_last_blocks(self, n_blocks=2):
        for child in list(self.backbone.children())[-n_blocks:]:
            for p in child.parameters(): p.requires_grad = True

    def unfreeze_all(self):
        for p in self.backbone.parameters(): p.requires_grad = True
