"""Five-class ECG classification: power-of-two INT8 quantization-aware training."""

import os
import copy
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_pruning as tp
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score

# Configuration
DATA_DIR = os.environ.get('ECG_DATA_DIR', 'data')
SOURCE_CHECKPOINT = os.environ.get('ECG_PRUNED_CHECKPOINT', 'best_pruned_25_finetuned.pth')
OUT_CKPT = os.environ.get('ECG_QAT_CHECKPOINT', 'best_pruned_25_hw_qat_v2.pth')
OUT_METRICS = 'best_pruned_25_hw_qat_v2_metrics.json'
NUM_CLASSES = 5
LABELS = ['Normal', 'LBBB', 'RBBB', 'PVC', 'APB']
BATCH = 64
EVAL_BATCH = 256
WORKERS = 2
QMIN = -128
QMAX = 127
WEIGHT_F_MIN = -2
WEIGHT_F_MAX = 12
BIAS_F_MIN = -4
BIAS_F_MAX = 15
ACT_F_MIN = -4
ACT_F_MAX = 12
SIGMOID_OUT_F = 7
RECIP_MAX_SHIFT = 24
CALIB_SAMPLES = 16000
CALIB_BATCH = 256
OBS_CAPACITY = 8192
CALIB_MAX_CLIP_RATE = 0.001
CALIB_BALANCED_FRACTION = 0.5
CALIB_SEED = 2026
QAT_SEEDS = [123, 42, 7]
QAT_EPOCHS = 42
ENABLE_STAGE2_EPOCH = 4
ENABLE_STAGE3_EPOCH = 7
ENABLE_HEAD_EPOCH = 10
FREEZE_QFORMAT_EPOCH = 22
WEIGHT_LR = 4e-06
QFORMAT_LR = 0.0008
MIN_LR = 2e-07
WEIGHT_DECAY = 1e-06
GRAD_CLIP = 1.0
HARD_W = 0.9
KD_W = 0.1
KD_T = 2.0
FOCAL_GAMMA = 1.5
DEFAULT_ALPHA = [1.0, 1.0, 1.0, 1.08, 1.18]
QAT_ALPHA_MULT = [1.0, 1.0, 1.0, 1.02, 1.08]
MIN_VAL_ACC = 0.986
MIN_VAL_MACRO_F1 = 0.96
MIN_VAL_PVC = 0.96
MIN_VAL_APB = 0.84
REFINE_ACT_QFORMATS = True
REFINE_VAL_SAMPLES = 5000
REFINE_PASSES = 1
REFINE_SEED = 303
EPS = 1e-12


# Reproducibility and straight-through rounding
# --------------------------------------------------------
def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def round_ste(x):
    return x + (torch.round(x) - x).detach()


# Power-of-two INT8 fake quantization
# --------------------------------------------------------
class Pow2Q(nn.Module):
    """Signed INT8 fake quantizer with a learnable power-of-two exponent.
    Calibration selects a low-clipping scale with minimum reconstruction error.
    """

    def __init__(self, name, group, fmin, fmax, fixed_f=None, trainable=True, is_parameter=False):
        super().__init__()
        self.qname = str(name)
        self.group = int(group)
        self.fmin = int(fmin)
        self.fmax = int(fmax)
        self.fixed = fixed_f is not None
        self.is_parameter = bool(is_parameter)
        init = float(fixed_f if fixed_f is not None else min(max(4, self.fmin), self.fmax))
        self.f_param = nn.Parameter(torch.tensor(init), requires_grad=trainable and (not self.fixed))
        self.quant_enabled = True
        self.observer_enabled = False
        self._obs = []

    def f_tensor(self):
        return torch.clamp(round_ste(self.f_param), self.fmin, self.fmax)

    def f_int(self):
        return int(torch.clamp(torch.round(self.f_param.detach()), self.fmin, self.fmax).item())

    def scale(self):
        f = self.f_tensor()
        return torch.pow(torch.tensor(2.0, dtype=self.f_param.dtype, device=self.f_param.device), -f)

    def best_f(self, x):
        x = x.detach().float().reshape(-1)
        if x.numel() == 0:
            return min(max(0, self.fmin), self.fmax)
        if x.numel() > 150000:
            idx = torch.linspace(0, x.numel() - 1, steps=150000, device=x.device).long()
            x = x[idx]
        energy = torch.mean(x * x).item() + 1e-12
        candidates = []
        for f in range(self.fmin, self.fmax + 1):
            s = 2.0 ** (-f)
            raw = x / s
            clip = torch.mean(((raw < QMIN) | (raw > QMAX)).float()).item()
            xq = torch.clamp(torch.round(raw), QMIN, QMAX) * s
            mse = torch.mean((xq - x) ** 2).item()
            nmse = mse / energy
            candidates.append({'f': f, 'mse': mse, 'nmse': nmse, 'clip': clip, 'fallback_score': nmse + 5.0 * clip})
        low_clip = [c for c in candidates if c['clip'] <= CALIB_MAX_CLIP_RATE]
        if low_clip:
            best = min(low_clip, key=lambda c: (c['mse'], c['clip'], -c['f']))
        else:
            best = min(candidates, key=lambda c: (c['fallback_score'], c['clip']))
        return int(best['f'])

    def init_from_tensor(self, x):
        if self.fixed:
            return
        self.f_param.data.fill_(float(self.best_f(x)))

    def observe(self, x):
        if not self.observer_enabled or len(self._obs) >= OBS_CAPACITY:
            return
        flat = x.detach().float().reshape(-1)
        if flat.numel() == 0:
            return
        remaining = OBS_CAPACITY - len(self._obs)
        take = min(256, remaining, flat.numel())
        if take <= 0:
            return
        if flat.numel() > take:
            idx = torch.linspace(0, flat.numel() - 1, steps=take, device=flat.device).long()
            flat = flat[idx]
        self._obs.extend(flat.cpu().tolist())

    def finalize_observer(self):
        if self.fixed:
            self.observer_enabled = False
            self._obs = []
            return
        if self._obs:
            values = torch.tensor(self._obs, dtype=torch.float32)
            self.f_param.data.fill_(float(self.best_f(values)))
        self.observer_enabled = False
        self._obs = []

    def freeze_f(self):
        self.f_param.data.copy_(torch.clamp(torch.round(self.f_param.data), self.fmin, self.fmax))
        self.f_param.requires_grad_(False)

    def forward(self, x):
        self.observe(x)
        if not self.quant_enabled:
            return x
        s = self.scale()
        raw = x / s
        q = torch.clamp(round_ste(raw), QMIN, QMAX)
        return q * s


def make_weight_q(name, group):
    return Pow2Q(name=name, group=group, fmin=WEIGHT_F_MIN, fmax=WEIGHT_F_MAX, is_parameter=True)


def make_bias_q(name, group):
    return Pow2Q(name=name, group=group, fmin=BIAS_F_MIN, fmax=BIAS_F_MAX, is_parameter=True)


def make_act_q(name, group, fixed_f=None, trainable=True):
    return Pow2Q(name=name, group=group, fmin=ACT_F_MIN, fmax=ACT_F_MAX, fixed_f=fixed_f, trainable=trainable, is_parameter=False)


# Quantized pooling and sigmoid
# --------------------------------------------------------
def choose_int8_reciprocal(length, max_shift=RECIP_MAX_SHIFT):
    """Find a signed INT8 coefficient and power-of-two scale approximating 1 / length."""
    target = 1.0 / float(length)
    best = None
    for shift in range(0, max_shift + 1):
        coeff = int(round(target * 2 ** shift))
        if coeff < 1 or coeff > 127:
            continue
        approx = coeff * 2.0 ** (-shift)
        rel_err = abs(approx - target) / target
        candidate = {
            'length': int(length),
            'coeff_int8': int(coeff),
            'F_recip': int(shift),
            'approx': float(approx),
            'target': float(target),
            'relative_error': float(rel_err)
        }
        if (best is None
                or candidate['relative_error'] < best['relative_error'] - 1e-15
                or (abs(candidate['relative_error'] - best['relative_error']) <= 1e-15
                    and candidate['F_recip'] > best['F_recip'])):
            best = candidate
    if best is None:
        raise RuntimeError(f'Cannot form INT8 reciprocal for length={length}')
    return best


class QuantizedAveragePool(nn.Module):
    """Average pooling with the original quantized reciprocal approximation during QAT."""

    def __init__(self, length, name, group):
        super().__init__()
        self.length = int(length)
        info = choose_int8_reciprocal(self.length)
        self.recip_coeff = int(info['coeff_int8'])
        self.recip_f = int(info['F_recip'])
        self.recip_approx = float(info['approx'])
        self.recip_rel_error = float(info['relative_error'])
        self.out_q = make_act_q(name + '.output', group)

    def forward(self, x):
        if not self.out_q.quant_enabled:
            y = x.mean(dim=-1)
            return self.out_q(y)
        sum_wide = x.sum(dim=-1)
        recip = self.recip_coeff * 2.0 ** (-self.recip_f)
        y = sum_wide * recip
        return self.out_q(y)


class QuantizedSigmoid(nn.Module):
    """Quantize sigmoid input and output on the original INT8 grids; no LUT export."""

    def __init__(self, name, group):
        super().__init__()
        self.input_q = make_act_q(name + '.input', group)
        self.output_q = make_act_q(name + '.output', group, fixed_f=SIGMOID_OUT_F, trainable=False)

    def forward(self, x):
        if not self.input_q.quant_enabled:
            x_obs = self.input_q(x)
            return torch.sigmoid(x_obs)
        xq = self.input_q(x)
        y = torch.sigmoid(xq)
        return self.output_q(y)


# ECG model architecture
# --------------------------------------------------------
class SEBlock(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()
        r = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, r)
        self.fc2 = nn.Linear(r, channels)

    def forward(self, x):
        if hasattr(self, 'hw_gap'):
            s = self.hw_gap(x)
            s = F.relu(self.fc1(s))
            if isinstance(self.fc2, QuantizedLinear):
                pre_sigmoid = self.fc2.raw(s)
            else:
                pre_sigmoid = self.fc2(s)
            gate = self.sigmoid_hw(pre_sigmoid)
            y = x * gate.unsqueeze(-1)
            y = self.mul_out_q(y)
            return y
        s = x.mean(dim=2)
        s = F.relu(self.fc1(s))
        s = self.fc2(s)
        s = torch.sigmoid(s)
        return x * s.unsqueeze(-1)


class InceptionModule(nn.Module):

    def __init__(self, in_channels, d_model):
        super().__init__()
        d = max(1, d_model // 4)
        self.bottleneck = nn.Conv1d(in_channels, d, 1)
        self.p1 = nn.Conv1d(in_channels, d, 1)
        self.p2 = nn.Conv1d(d, d, 3, padding=1)
        self.p3 = nn.Conv1d(d, d, 5, padding=2)
        self.p4 = nn.Conv1d(d, d, 7, padding=3)

    def forward(self, x):
        b = self.bottleneck(x)
        pooled = F.max_pool1d(x, 3, stride=1, padding=1)
        if hasattr(self, 'branch_out_q'):
            p1 = self.branch_out_q(self.p1.raw(pooled))
            p2 = self.branch_out_q(self.p2.raw(b))
            p3 = self.branch_out_q(self.p3.raw(b))
            p4 = self.branch_out_q(self.p4.raw(b))
            y = torch.cat([p1, p2, p3, p4], dim=1)
            return F.relu(y)
        return F.relu(torch.cat([self.p1(pooled), self.p2(b), self.p3(b), self.p4(b)], dim=1))


class Stage(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1)
        self.inc1 = InceptionModule(in_channels, out_channels)
        self.inc2 = InceptionModule(out_channels, out_channels)
        self.se = SEBlock(out_channels)

    def forward(self, x):
        sc = self.shortcut(x)
        y = self.se(self.inc2(self.inc1(x)))
        y = y + sc
        if hasattr(self, 'add_out_q'):
            y = self.add_out_q(y)
        return F.max_pool1d(y, 2, stride=2)


class ECGModel(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()
        self.stem = nn.Conv1d(1, 8, 11, stride=2, padding=5)
        self.stage1 = Stage(8, 8)
        self.stage2 = Stage(8, 16)
        self.stage3 = Stage(16, 32)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(32, num_classes)

    def forward(self, x):
        if hasattr(self, 'input_q'):
            x = self.input_q(x)
        x = F.relu(self.stem(x))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        if hasattr(self, 'final_gap'):
            x = self.final_gap(x)
        else:
            x = self.pool(x).squeeze(-1)
        return self.classifier(x)


# Quantized weighted layers
# --------------------------------------------------------
class QuantizedConv1d(nn.Module):
    """Fake-quantized Conv1D weights, biases and output. Shared output scales are applied by the caller."""

    def __init__(self, src, name, group, quantize_output=True):
        super().__init__()
        self.name = str(name)
        self.in_channels = src.in_channels
        self.out_channels = src.out_channels
        self.kernel_size = src.kernel_size
        self.stride = src.stride
        self.padding = src.padding
        self.dilation = src.dilation
        self.groups = src.groups
        self.weight = nn.Parameter(src.weight.detach().clone())
        self.bias = nn.Parameter(src.bias.detach().clone()) if src.bias is not None else None
        self.weight_q = make_weight_q(name + '.weight', group)
        self.bias_q = make_bias_q(name + '.bias', group) if self.bias is not None else None
        self.out_q = make_act_q(name + '.preact', group) if quantize_output else None
        self.weight_q.init_from_tensor(self.weight)
        if self.bias_q is not None:
            self.bias_q.init_from_tensor(self.bias)

    def raw(self, x):
        w = self.weight_q(self.weight)
        b = self.bias_q(self.bias) if self.bias is not None else None
        return F.conv1d(x, w, b, stride=self.stride, padding=self.padding, dilation=self.dilation, groups=self.groups)

    def forward(self, x):
        y = self.raw(x)
        if self.out_q is not None:
            y = self.out_q(y)
        return y


class QuantizedLinear(nn.Module):

    def __init__(self, src, name, group, quantize_output=True):
        super().__init__()
        self.name = str(name)
        self.in_features = src.in_features
        self.out_features = src.out_features
        self.weight = nn.Parameter(src.weight.detach().clone())
        self.bias = nn.Parameter(src.bias.detach().clone()) if src.bias is not None else None
        self.weight_q = make_weight_q(name + '.weight', group)
        self.bias_q = make_bias_q(name + '.bias', group) if self.bias is not None else None
        self.out_q = make_act_q(name + '.preact', group) if quantize_output else None
        self.weight_q.init_from_tensor(self.weight)
        if self.bias_q is not None:
            self.bias_q.init_from_tensor(self.bias)

    def raw(self, x):
        w = self.weight_q(self.weight)
        b = self.bias_q(self.bias) if self.bias is not None else None
        return F.linear(x, w, b)

    def forward(self, x):
        y = self.raw(x)
        if self.out_q is not None:
            y = self.out_q(y)
        return y


# Focal loss and knowledge distillation
# --------------------------------------------------------
class SparseFocalLoss(nn.Module):

    def __init__(self, gamma=1.5, alpha=None):
        super().__init__()
        self.gamma = float(gamma)
        if alpha is None:
            self.alpha = None
        else:
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))

    def forward(self, logits, y):
        y = y.long().view(-1)
        p = torch.softmax(logits, dim=1).clamp(1e-07, 1.0 - 1e-07)
        target = F.one_hot(y, NUM_CLASSES).to(p.dtype)
        pt = (target * p).sum(dim=1).clamp(1e-07, 1.0 - 1e-07)
        loss = (1.0 - pt) ** self.gamma * -torch.log(pt)
        if self.alpha is not None:
            loss = loss * self.alpha[y]
        return loss.mean()


def kd_loss(student, teacher, temperature):
    t = float(temperature)
    return F.kl_div(F.log_softmax(student / t, dim=1), F.softmax(teacher / t, dim=1), reduction='batchmean') * (t * t)


# Data loading and calibration sampling
# --------------------------------------------------------
def normalize(x):
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-08)


def load_train_val():
    xt = normalize(np.load(os.path.join(DATA_DIR, 'X_train_physionet.npy')).astype(np.float32))
    yt = np.load(os.path.join(DATA_DIR, 'y_train_physionet.npy')).astype(np.int64)
    xv = normalize(np.load(os.path.join(DATA_DIR, 'X_val_physionet.npy')).astype(np.float32))
    yv = np.load(os.path.join(DATA_DIR, 'y_val_physionet.npy')).astype(np.int64)
    xt = torch.from_numpy(xt).permute(0, 2, 1).contiguous()
    xv = torch.from_numpy(xv).permute(0, 2, 1).contiguous()
    yt = torch.from_numpy(yt)
    yv = torch.from_numpy(yv)
    print('Train:', tuple(xt.shape), tuple(yt.shape))
    print('Val  :', tuple(xv.shape), tuple(yv.shape))
    return (xt, yt, xv, yv)


def load_test():
    x = normalize(np.load(os.path.join(DATA_DIR, 'X_test_physionet.npy')).astype(np.float32))
    y = np.load(os.path.join(DATA_DIR, 'y_test_physionet.npy')).astype(np.int64)
    x = torch.from_numpy(x).permute(0, 2, 1).contiguous()
    y = torch.from_numpy(y)
    print('Test :', tuple(x.shape), tuple(y.shape))
    return (x, y)


def make_loader(x, y, batch, shuffle, seed=None, pin=False):
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(x, y),
        batch_size=batch,
        shuffle=shuffle,
        generator=generator,
        num_workers=WORKERS,
        pin_memory=pin,
        persistent_workers=WORKERS > 0
    )


def stratified_indices(y, n, seed):
    rng = np.random.default_rng(seed)
    y_np = y.detach().cpu().numpy()
    classes = np.unique(y_np)
    per_class = max(1, n // len(classes))
    result = []
    for c in classes:
        idx = np.flatnonzero(y_np == c)
        take = min(per_class, len(idx))
        chosen = rng.choice(idx, size=take, replace=False)
        result.extend(chosen.tolist())
    if len(result) < n:
        remaining = np.setdiff1d(np.arange(len(y_np)), np.asarray(result, dtype=np.int64), assume_unique=False)
        take = min(n - len(result), len(remaining))
        if take > 0:
            result.extend(rng.choice(remaining, size=take, replace=False).tolist())
    rng.shuffle(result)
    return torch.tensor(result[:n], dtype=torch.long)


def mixed_calibration_indices(y, n, balanced_fraction, seed):
    rng = np.random.default_rng(seed)
    n = min(int(n), len(y))
    n_balanced = int(round(n * balanced_fraction))
    n_natural = n - n_balanced
    y_np = y.detach().cpu().numpy()
    natural = rng.choice(np.arange(len(y_np)), size=n_natural, replace=False)
    balanced = stratified_indices(y, n_balanced, seed + 1).numpy()
    combined = np.unique(np.concatenate([natural, balanced]))
    if len(combined) < n:
        remaining = np.setdiff1d(np.arange(len(y_np)), combined, assume_unique=False)
        take = min(n - len(combined), len(remaining))
        if take > 0:
            combined = np.concatenate([combined, rng.choice(remaining, size=take, replace=False)])
    rng.shuffle(combined)
    return torch.tensor(combined[:n], dtype=torch.long)


# Reconstruct the pruned checkpoint
# --------------------------------------------------------
def apply_pruning_plan(model, plan, example):
    for stage_name, key in [('stage2', 'stage2_shortcut_out'), ('stage3', 'stage3_shortcut_out')]:
        idxs = plan.get(key, [])
        if not idxs:
            continue
        root = getattr(model, stage_name).shortcut
        dg = tp.DependencyGraph().build_dependency(model, example_inputs=example)
        group = dg.get_pruning_group(root, tp.prune_conv_out_channels, idxs=idxs)
        if not dg.check_pruning_group(group):
            raise RuntimeError('Cannot reconstruct ' + stage_name)
        group.prune()
    return model


def build_source(ckpt, device):
    m = ECGModel(ckpt.get('num_classes', NUM_CLASSES)).to(device)
    ex = torch.randn(1, 1, 320, device=device)
    m = apply_pruning_plan(m, ckpt['pruning_plan'], ex)
    shape = (m.stage1.shortcut.out_channels, m.stage2.shortcut.out_channels, m.stage3.shortcut.out_channels, m.classifier.in_features)
    if shape != (8, 12, 24, 24):
        raise RuntimeError(f'Expected [8,12,24] pruned structure, got {shape}')
    m.load_state_dict(ckpt['model_state_dict'])
    m.eval()
    with torch.no_grad():
        out = m(ex)
    if tuple(out.shape) != (1, NUM_CLASSES):
        raise RuntimeError('Source forward sanity failed')
    return m


# Attach quantizers
# --------------------------------------------------------
def group_from_name(name):
    if name.startswith('stage1'):
        return 1
    if name.startswith('stage2'):
        return 2
    if name.startswith('stage3'):
        return 3
    if name.startswith('classifier'):
        return 4
    return 0


def should_defer_output_quant(full_name):
    if full_name.endswith(('.p1', '.p2', '.p3', '.p4')):
        return True
    if full_name.endswith('.se.fc2'):
        return True
    return False


def replace_layers(module, prefix=''):
    for child_name, child in list(module.named_children()):
        full_name = child_name if not prefix else prefix + '.' + child_name
        group = group_from_name(full_name)
        quant_out = not should_defer_output_quant(full_name)
        if isinstance(child, nn.Conv1d):
            setattr(module, child_name, QuantizedConv1d(child, full_name, group, quantize_output=quant_out))
        elif isinstance(child, nn.Linear):
            setattr(module, child_name, QuantizedLinear(child, full_name, group, quantize_output=quant_out))
        else:
            replace_layers(child, full_name)


def attach_activation_quantizers(m):
    # Shared branch scales avoid an extra quantization after concatenation.
    m.input_q = make_act_q('input', 0)
    stage_lengths = {1: 160, 2: 80, 3: 40}
    for i, st in enumerate([m.stage1, m.stage2, m.stage3], start=1):
        st.inc1.branch_out_q = make_act_q(f'stage{i}.inc1.branch_output', i)
        st.inc2.branch_out_q = make_act_q(f'stage{i}.inc2.branch_output', i)
        st.se.hw_gap = QuantizedAveragePool(length=stage_lengths[i], name=f'stage{i}.se.gap', group=i)
        st.se.sigmoid_hw = QuantizedSigmoid(name=f'stage{i}.se.sigmoid', group=i)
        st.se.mul_out_q = make_act_q(f'stage{i}.se.multiply_output', i)
        st.add_out_q = make_act_q(f'stage{i}.add_output', i)
    m.final_gap = QuantizedAveragePool(length=20, name='final_gap', group=4)


def build_qat_model(source):
    m = copy.deepcopy(source)
    replace_layers(m)
    attach_activation_quantizers(m)
    return m


def all_q(m):
    return [q for q in m.modules() if isinstance(q, Pow2Q)]


def param_q(m):
    return [q for q in all_q(m) if q.is_parameter]


def act_q(m):
    return [q for q in all_q(m) if not q.is_parameter]


def set_param_quant(m, on=True):
    for q in param_q(m):
        q.quant_enabled = bool(on)


def set_act_quant(m, on=True):
    for q in act_q(m):
        q.quant_enabled = bool(on)


def enable_groups(m, max_group):
    for q in act_q(m):
        q.quant_enabled = q.group <= max_group


def freeze_qformats(m):
    for q in all_q(m):
        q.freeze_f()


# Train-only calibration
# --------------------------------------------------------
@torch.inference_mode()
def calibrate(m, xtrain, ytrain, device):
    print('\nTRAIN-only mixed natural/balanced saturation-aware calibration')
    set_param_quant(m, False)
    set_act_quant(m, False)
    for q in act_q(m):
        q.observer_enabled = True
    idx = mixed_calibration_indices(y=ytrain, n=CALIB_SAMPLES, balanced_fraction=CALIB_BALANCED_FRACTION, seed=CALIB_SEED)
    x = xtrain[idx]
    y = ytrain[idx]
    counts = torch.bincount(y, minlength=NUM_CLASSES).tolist()
    print('Calibration class counts:', dict(zip(LABELS, counts)))
    dl = DataLoader(
        TensorDataset(x),
        batch_size=CALIB_BATCH,
        shuffle=False,
        num_workers=WORKERS,
        pin_memory=device.type == 'cuda',
        persistent_workers=WORKERS > 0
    )
    m.eval()
    for bi, (xb,) in enumerate(dl, start=1):
        _ = m(xb.to(device, non_blocking=True))
        if bi == 1 or bi % 10 == 0 or bi == len(dl):
            print(f'  calibration {bi}/{len(dl)}')
    for q in act_q(m):
        q.finalize_observer()
    set_param_quant(m, True)
    set_act_quant(m, False)


# Evaluation and validation-based selection
# --------------------------------------------------------
@torch.inference_mode()
def evaluate(m, dl, criterion, device):
    m.eval()
    total_loss = 0.0
    total = 0
    yt = []
    yp = []
    for xb, yb in dl:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        z = m(xb)
        loss = criterion(z, yb)
        pred = z.argmax(dim=1)
        bs = yb.size(0)
        total_loss += loss.item() * bs
        total += bs
        yt.append(yb.cpu().numpy())
        yp.append(pred.cpu().numpy())
    yt = np.concatenate(yt)
    yp = np.concatenate(yp)
    recalls = recall_score(yt, yp, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    return {
        'loss': total_loss / total,
        'accuracy': float(np.mean(yt == yp)),
        'macro_f1': float(f1_score(yt, yp, labels=list(range(NUM_CLASSES)), average='macro', zero_division=0)),
        'macro_recall': float(np.mean(recalls)),
        'minority_recall': float((recalls[3] + recalls[4]) / 2.0),
        'recalls': recalls,
        'y_true': yt,
        'y_pred': yp
    }


def cmetrics(m):
    return {
        'accuracy': float(m['accuracy']),
        'macro_f1': float(m['macro_f1']),
        'macro_recall': float(m['macro_recall']),
        'minority_recall': float(m['minority_recall']),
        'recalls': m['recalls'].copy()
    }


def selection_score(m):
    return float(0.4 * m['accuracy'] + 0.2 * m['macro_f1'] + 0.15 * m['recalls'][3] + 0.25 * m['recalls'][4])


def passes(m):
    return (m['accuracy'] >= MIN_VAL_ACC and m['macro_f1'] >= MIN_VAL_MACRO_F1
            and m['recalls'][3] >= MIN_VAL_PVC and m['recalls'][4] >= MIN_VAL_APB)


def better(a, b):
    if b is None:
        return True
    sa = selection_score(a)
    sb = selection_score(b)
    if sa > sb + EPS:
        return True
    if abs(sa - sb) <= EPS:
        if a['accuracy'] > b['accuracy'] + EPS:
            return True
        if abs(a['accuracy'] - b['accuracy']) <= EPS:
            return a['macro_f1'] > b['macro_f1'] + EPS
    return False


def print_metrics(title, m):
    print('\n' + title)
    print(f"Accuracy     : {m['accuracy'] * 100:.4f}%")
    print(f"Macro-F1     : {m['macro_f1'] * 100:.4f}%")
    print(f"Macro Recall : {m['macro_recall'] * 100:.4f}%")
    print(f"PVC/APB Mean : {m['minority_recall'] * 100:.4f}%")
    print(f'SelectionScore: {selection_score(m):.6f}')
    for name, value in zip(LABELS, m['recalls']):
        print(f'{name:<7} Recall: {value * 100:.4f}%')


# Progressive quantization-aware training
# --------------------------------------------------------
def train_epoch(student, teacher, dl, criterion, opt, device):
    student.train()
    teacher.eval()
    total_loss = 0.0
    total_hard = 0.0
    total_kd = 0.0
    correct = 0
    total = 0
    for xb, yb in dl:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            teacher_logits = teacher(xb)
        student_logits = student(xb)
        hard = criterion(student_logits, yb)
        kd = kd_loss(student_logits, teacher_logits, KD_T)
        loss = HARD_W * hard + KD_W * kd
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), GRAD_CLIP)
        opt.step()
        bs = yb.size(0)
        total_loss += loss.item() * bs
        total_hard += hard.item() * bs
        total_kd += kd.item() * bs
        correct += int((student_logits.argmax(dim=1) == yb).sum().item())
        total += bs
    return {'loss': total_loss / total, 'hard': total_hard / total, 'kd': total_kd / total, 'accuracy': correct / total}


def group_for_epoch(epoch):
    if epoch < ENABLE_STAGE2_EPOCH:
        return 1
    if epoch < ENABLE_STAGE3_EPOCH:
        return 2
    if epoch < ENABLE_HEAD_EPOCH:
        return 3
    return 4


# Checkpoint and validation refinement
# --------------------------------------------------------
def save_ckpt(path, m, source_ckpt, seed, epoch, val, gate, refined=False):
    torch.save({
        'hw_qat_state_dict': m.state_dict(),
        'source_checkpoint': SOURCE_CHECKPOINT,
        'source_pruning_plan': source_ckpt['pruning_plan'],
        'seed': int(seed),
        'epoch': int(epoch),
        'refined_qformats': bool(refined),
        'val_accuracy': float(val['accuracy']),
        'val_macro_f1': float(val['macro_f1']),
        'val_macro_recall': float(val['macro_recall']),
        'val_per_class_recall': [float(x) for x in val['recalls']],
        'selection_score': selection_score(val),
        'quality_gate_passed': bool(gate),
        'quantization': {'payload': 'signed_int8', 'scale': '2**(-F)', 'zero_point': 0}
    }, path)


@torch.inference_mode()
def refine_activation_qformats(m, xval, yval, criterion, device):
    if not REFINE_ACT_QFORMATS:
        return None
    print('\nDiscrete validation refinement: testing F-1/F/F+1 for activation quantizers only')
    idx = stratified_indices(y=yval, n=min(REFINE_VAL_SAMPLES, len(yval)), seed=REFINE_SEED)
    x = xval[idx]
    y = yval[idx]
    dl = make_loader(x, y, EVAL_BATCH, False, pin=device.type == 'cuda')
    set_param_quant(m, True)
    set_act_quant(m, True)
    base = evaluate(m, dl, criterion, device)
    print(f"Refinement start: score={selection_score(base):.6f} "
          f"acc={base['accuracy'] * 100:.4f}% | macro-F1={base['macro_f1'] * 100:.4f}%")
    for refine_pass in range(REFINE_PASSES):
        changed = 0
        for name, q in m.named_modules():
            if not isinstance(q, Pow2Q) or q.is_parameter or q.fixed:
                continue
            current_f = q.f_int()
            best_f = current_f
            best_metrics = base
            for candidate_f in [current_f - 1, current_f + 1]:
                if candidate_f < q.fmin or candidate_f > q.fmax:
                    continue
                q.f_param.data.fill_(float(candidate_f))
                metrics = evaluate(m, dl, criterion, device)
                if better(metrics, best_metrics):
                    best_metrics = metrics
                    best_f = candidate_f
            q.f_param.data.fill_(float(best_f))
            if best_f != current_f:
                changed += 1
                base = best_metrics
                print(f"{name}: F {current_f} -> {best_f} | score={selection_score(base):.6f}")
        print(f'  refinement pass {refine_pass + 1}: changed {changed} Q formats')
        if changed == 0:
            break
    freeze_qformats(m)
    return base


# Final evaluation report
# --------------------------------------------------------
def mjson(m):
    return {
        'accuracy': float(m['accuracy']),
        'macro_f1': float(m['macro_f1']),
        'macro_recall': float(m['macro_recall']),
        'minority_recall': float(m['minority_recall']),
        'selection_score': selection_score(m),
        'per_class_recall': {name: float(value) for name, value in zip(LABELS, m['recalls'])}
    }


# Training and final test
# --------------------------------------------------------
def main():
    print('POWER-OF-TWO INT8 QUANTIZATION-AWARE TRAINING')
    print('Signed INT8 weights, biases and activations; simulated quantization.')
    if not os.path.exists(SOURCE_CHECKPOINT):
        raise FileNotFoundError(SOURCE_CHECKPOINT)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, '| PyTorch:', torch.__version__)
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))
    print('\nExponent ranges:')
    print(f'  Weight F: [{WEIGHT_F_MIN},{WEIGHT_F_MAX}]')
    print(f'  Bias   F: [{BIAS_F_MIN},{BIAS_F_MAX}]')
    print(f'  Act    F: [{ACT_F_MIN},{ACT_F_MAX}]')
    print('All payloads remain signed INT8; F only controls power-of-two shifts.')
    ckpt = torch.load(SOURCE_CHECKPOINT, map_location='cpu', weights_only=False)
    base_alpha = ckpt.get('class_alpha', DEFAULT_ALPHA)
    if base_alpha is None:
        base_alpha = DEFAULT_ALPHA
    base_alpha = [float(x) for x in base_alpha]
    qat_alpha = [base_alpha[i] * QAT_ALPHA_MULT[i] for i in range(NUM_CLASSES)]
    gamma = float(ckpt.get('focal_gamma', FOCAL_GAMMA))
    print('Source focal alpha:', base_alpha)
    print('QAT minority-aware alpha:', qat_alpha)
    xtr, ytr, xv, yv = load_train_val()
    pin = device.type == 'cuda'
    val_cpu = make_loader(xv, yv, EVAL_BATCH, False, pin=False)
    source = build_source(ckpt, torch.device('cpu'))
    crit_cpu = SparseFocalLoss(gamma, base_alpha)
    fp32_val = evaluate(source, val_cpu, crit_cpu, torch.device('cpu'))
    print_metrics('SOURCE PRUNED 25% FP32 - VALIDATION', fp32_val)
    teacher = copy.deepcopy(source).to(device).eval()
    crit = SparseFocalLoss(gamma, qat_alpha).to(device)
    cal = build_qat_model(source).to(device)
    calibrate(cal, xtr, ytr, device)
    initial = copy.deepcopy(cal.state_dict())
    del cal
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Select across seeds using validation metrics only.
    best_pass = None
    best_pass_meta = None
    best_fallback = None
    best_fallback_meta = None
    best_fallback_state = None
    summaries = []
    for seed in QAT_SEEDS:
        print('HW-QAT V2 SEED', seed)
        set_seed(seed)
        m = build_qat_model(source).to(device)
        m.load_state_dict(initial)
        set_param_quant(m, True)
        enable_groups(m, 1)
        qparams = [p for name, p in m.named_parameters() if name.endswith('f_param') and p.requires_grad]
        wparams = [p for name, p in m.named_parameters() if not name.endswith('f_param')]
        opt = torch.optim.AdamW([{
            'params': wparams,
            'lr': WEIGHT_LR,
            'weight_decay': WEIGHT_DECAY
        }, {'params': qparams, 'lr': QFORMAT_LR, 'weight_decay': 0.0}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=QAT_EPOCHS, eta_min=MIN_LR)
        tr = make_loader(xtr, ytr, BATCH, True, seed=seed, pin=pin)
        seed_best = None
        seed_epoch = 0
        for epoch in range(1, QAT_EPOCHS + 1):
            group = group_for_epoch(epoch)
            enable_groups(m, group)
            if epoch == FREEZE_QFORMAT_EPOCH:
                freeze_qformats(m)
                print('  Quantization exponents frozen.')
            train = train_epoch(m, teacher, tr, crit, opt, device)
            sched.step()
            old_states = [(q, q.quant_enabled) for q in act_q(m)]
            set_act_quant(m, True)
            vdl = make_loader(xv, yv, EVAL_BATCH, False, pin=pin)
            val = evaluate(m, vdl, crit, device)
            del vdl
            for q, old in old_states:
                q.quant_enabled = old
            gate = passes(val)
            status = 'PASS' if gate else 'FALLBACK'
            print(f"Seed {seed} | epoch {epoch:02d}/{QAT_EPOCHS} | group {group} | {status} "
                  f"acc={val['accuracy'] * 100:.4f}% | macro-F1={val['macro_f1'] * 100:.4f}%")
            if better(val, seed_best):
                seed_best = cmetrics(val)
                seed_epoch = epoch
            if better(val, best_fallback):
                best_fallback = cmetrics(val)
                best_fallback_meta = (seed, epoch)
                set_act_quant(m, True)
                best_fallback_state = copy.deepcopy(m.state_dict())
                enable_groups(m, group)
            if gate and better(val, best_pass):
                best_pass = cmetrics(val)
                best_pass_meta = (seed, epoch)
                set_act_quant(m, True)
                save_ckpt(OUT_CKPT, m, ckpt, seed, epoch, val, True, refined=False)
                enable_groups(m, group)
                print('  >>> NEW BEST PASS CHECKPOINT')
        summaries.append((seed, seed_epoch, seed_best))
        del m
        del opt
        del sched
        del tr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if best_pass is None:
        selected = best_fallback
        seed, epoch = best_fallback_meta
        print('\nNo strict PASS; saving best validation fallback.')
        temp = build_qat_model(source)
        temp.load_state_dict(best_fallback_state)
        set_param_quant(temp, True)
        set_act_quant(temp, True)
        save_ckpt(OUT_CKPT, temp, ckpt, seed, epoch, selected, False, refined=False)
        del temp
    else:
        selected = best_pass
        seed, epoch = best_pass_meta
    print('MULTI-SEED VALIDATION SUMMARY')
    for s, e, metrics in summaries:
        print(f"Seed {s} | epoch {e} | acc={metrics['accuracy'] * 100:.4f}% "
              f"macro-F1={metrics['macro_f1'] * 100:.4f}%")
    print('Selected:', seed, 'epoch', epoch)
    print_metrics('SELECTED PRE-REFINE W8/B8/A8 - VALIDATION', selected)
    saved = torch.load(OUT_CKPT, map_location='cpu', weights_only=False)
    final = build_qat_model(source).to(device)
    final.load_state_dict(saved['hw_qat_state_dict'])
    set_param_quant(final, True)
    set_act_quant(final, True)
    refinement_accepted = False
    pre_refine_state = copy.deepcopy(final.state_dict())
    pre_refine_full_val_loader = make_loader(xv, yv, EVAL_BATCH, False, pin=pin)
    pre_refine_full_val = evaluate(final, pre_refine_full_val_loader, crit, device)
    del pre_refine_full_val_loader
    if REFINE_ACT_QFORMATS:
        _ = refine_activation_qformats(final, xv, yv, crit, device)
        full_val_loader = make_loader(xv, yv, EVAL_BATCH, False, pin=pin)
        refined_full_val = evaluate(final, full_val_loader, crit, device)
        del full_val_loader
        print_metrics('REFINED FULL VALIDATION', refined_full_val)
        if passes(refined_full_val) and better(refined_full_val, pre_refine_full_val):
            refinement_accepted = True
            selected = cmetrics(refined_full_val)
            print('  >>> Keeping refined activation Q formats.')
            save_ckpt(OUT_CKPT, final, ckpt, seed, epoch, refined_full_val, True, refined=True)
        else:
            print('  >>> Refinement did not improve full validation; reverting.')
            final.load_state_dict(pre_refine_state)
            selected = cmetrics(pre_refine_full_val)
    freeze_qformats(final)
    set_param_quant(final, True)
    set_act_quant(final, True)
    final.eval()
    save_ckpt(OUT_CKPT, final, ckpt, seed, epoch, selected, passes(selected), refined=refinement_accepted)
    final = final.to(torch.device('cpu'))
    teacher = teacher.to(torch.device('cpu'))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # Test data is loaded only after model selection and refinement.
    xt, yt = load_test()
    tdl = make_loader(xt, yt, EVAL_BATCH, False, pin=False)
    fp32_test = evaluate(source, tdl, crit_cpu, torch.device('cpu'))
    hw_test = evaluate(final, tdl, crit_cpu, torch.device('cpu'))
    print('FINAL INT8 QAT RESULTS')
    print('Signed INT8 with power-of-two scaling.')
    print('Quality gate:', passes(selected))
    print_metrics('FP32 PRUNED 25% - FINAL TEST', fp32_test)
    print_metrics('HW-QAT V2 - FINAL TEST', hw_test)
    print('\nFINAL TEST DELTAS (HW-QAT V2 minus FP32)')
    print(f"Accuracy delta : {(hw_test['accuracy'] - fp32_test['accuracy']) * 100:+.4f} pp")
    print(f"Macro-F1 delta : {(hw_test['macro_f1'] - fp32_test['macro_f1']) * 100:+.4f} pp")
    for i, name in enumerate(LABELS):
        print(f"{name:<7} delta: {(hw_test['recalls'][i] - fp32_test['recalls'][i]) * 100:+.4f} pp")
    print('\nCLASSIFICATION REPORT')
    print(classification_report(
        hw_test['y_true'],
        hw_test['y_pred'],
        labels=list(range(NUM_CLASSES)),
        target_names=LABELS,
        digits=4,
        zero_division=0
    ))
    cm = confusion_matrix(hw_test['y_true'], hw_test['y_pred'], labels=list(range(NUM_CLASSES)))
    print('CONFUSION MATRIX:\n', cm)
    with open(OUT_METRICS, 'w', encoding='utf-8') as f:
        json.dump({
            'source': SOURCE_CHECKPOINT,
            'selected_seed': seed,
            'selected_epoch': epoch,
            'quality_gate': bool(passes(selected)),
            'fp32_validation': mjson(fp32_val),
            'selected_hw_validation': mjson(selected),
            'fp32_test': mjson(fp32_test),
            'hw_test': mjson(hw_test),
            'qat_alpha': qat_alpha,
            'selection_weights': {'accuracy': 0.4, 'macro_f1': 0.2, 'PVC_recall': 0.15, 'APB_recall': 0.25}
        }, f, indent=2)
    print('\nSaved checkpoint:', OUT_CKPT)
    print('Saved metrics:', OUT_METRICS)


if __name__ == '__main__':
    main()
