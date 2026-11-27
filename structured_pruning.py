"""Five-class ECG classification: dependency-aware structured pruning and fine-tuning."""

import os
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
SOURCE_CHECKPOINT = os.environ.get('ECG_FP32_CHECKPOINT', 'best_finetuned_v2.pth')
OUTPUT_CHECKPOINT = os.environ.get('ECG_PRUNED_CHECKPOINT', 'best_pruned_25_finetuned.pth')
NUM_CLASSES = 5
LABEL_NAMES = ['Normal', 'LBBB', 'RBBB', 'PVC', 'APB']
BATCH_SIZE = 20
NUM_WORKERS = 2
SEED = 123
STAGE2_PRUNE_CHANNELS = 4
STAGE3_PRUNE_CHANNELS = 8
FINETUNE_EPOCHS = 30
FINETUNE_LR = 5e-05
MIN_LR = 5e-06
FOCAL_GAMMA = 1.5
DEFAULT_CLASS_ALPHA = [1.0, 1.0, 1.0, 1.08, 1.18]


# Reproducibility
# --------------------------------------------------------
def set_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Model architecture
# --------------------------------------------------------
class SEBlock(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()
        reduced = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, reduced)
        self.fc2 = nn.Linear(reduced, channels)

    def forward(self, x):
        s = x.mean(dim=2)
        s = F.relu(self.fc1(s))
        s = torch.sigmoid(self.fc2(s)).unsqueeze(-1)
        return x * s


class InceptionModule(nn.Module):

    def __init__(self, in_channels, d_model):
        super().__init__()
        dim = max(1, d_model // 4)
        self.bottleneck = nn.Conv1d(in_channels, dim, 1)
        self.p1 = nn.Conv1d(in_channels, dim, 1)
        self.p2 = nn.Conv1d(dim, dim, 3, padding=1)
        self.p3 = nn.Conv1d(dim, dim, 5, padding=2)
        self.p4 = nn.Conv1d(dim, dim, 7, padding=3)

    def forward(self, x):
        b = self.bottleneck(x)
        pooled = F.max_pool1d(x, 3, stride=1, padding=1)
        p1 = self.p1(pooled)
        p2 = self.p2(b)
        p3 = self.p3(b)
        p4 = self.p4(b)
        return F.relu(torch.cat([p1, p2, p3, p4], dim=1))


class Stage(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.shortcut = nn.Conv1d(in_channels, out_channels, 1)
        self.inc1 = InceptionModule(in_channels, out_channels)
        self.inc2 = InceptionModule(out_channels, out_channels)
        self.se = SEBlock(out_channels)

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.inc1(x)
        x = self.inc2(x)
        x = self.se(x)
        x = x + shortcut
        return F.max_pool1d(x, 2, stride=2)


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
        x = F.relu(self.stem(x))
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x).squeeze(-1)
        return self.classifier(x)


# Weighted focal loss
# --------------------------------------------------------
class SparseFocalLoss(nn.Module):

    def __init__(self, gamma=1.5, num_classes=5, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.num_classes = num_classes
        if alpha is None:
            self.alpha = None
        else:
            if len(alpha) != num_classes:
                raise ValueError('alpha must have exactly one weight per class')
            self.register_buffer('alpha', torch.tensor(alpha, dtype=torch.float32))

    def forward(self, logits, y_true):
        y_true = y_true.long().view(-1)
        probs = torch.softmax(logits, dim=1).clamp(1e-07, 1.0 - 1e-07)
        target = F.one_hot(y_true, num_classes=self.num_classes).to(probs.dtype)
        p_t = (target * probs).sum(dim=1).clamp(1e-07, 1.0 - 1e-07)
        loss = torch.pow(1.0 - p_t, self.gamma) * -torch.log(p_t)
        if self.alpha is not None:
            loss = loss * self.alpha[y_true]
        return loss.mean()


# Data loading and Z-score normalization
# --------------------------------------------------------
def load_data():
    X_train = np.load(os.path.join(DATA_DIR, 'X_train_physionet.npy')).astype(np.float32)
    y_train = np.load(os.path.join(DATA_DIR, 'y_train_physionet.npy')).astype(np.int64)
    X_val = np.load(os.path.join(DATA_DIR, 'X_val_physionet.npy')).astype(np.float32)
    y_val = np.load(os.path.join(DATA_DIR, 'y_val_physionet.npy')).astype(np.int64)
    X_test = np.load(os.path.join(DATA_DIR, 'X_test_physionet.npy')).astype(np.float32)
    y_test = np.load(os.path.join(DATA_DIR, 'y_test_physionet.npy')).astype(np.int64)
    X_train = (X_train - X_train.mean(axis=1, keepdims=True)) / (X_train.std(axis=1, keepdims=True) + 1e-08)
    X_val = (X_val - X_val.mean(axis=1, keepdims=True)) / (X_val.std(axis=1, keepdims=True) + 1e-08)
    X_test = (X_test - X_test.mean(axis=1, keepdims=True)) / (X_test.std(axis=1, keepdims=True) + 1e-08)
    X_train = torch.from_numpy(X_train).permute(0, 2, 1).contiguous()
    X_val = torch.from_numpy(X_val).permute(0, 2, 1).contiguous()
    X_test = torch.from_numpy(X_test).permute(0, 2, 1).contiguous()
    y_train = torch.from_numpy(y_train)
    y_val = torch.from_numpy(y_val)
    y_test = torch.from_numpy(y_test)
    print('Train:', tuple(X_train.shape), tuple(y_train.shape))
    print('Val  :', tuple(X_val.shape), tuple(y_val.shape))
    print('Test :', tuple(X_test.shape), tuple(y_test.shape))
    return (X_train, y_train, X_val, y_val, X_test, y_test)


def make_loader(X, y, shuffle, seed=None, pin_memory=False):
    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(X, y),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=NUM_WORKERS > 0
    )


# Evaluation
# --------------------------------------------------------
@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    y_true = []
    y_pred = []
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        preds = logits.argmax(dim=1)
        total_loss += loss.item() * y_batch.size(0)
        total += y_batch.size(0)
        y_true.append(y_batch.cpu().numpy())
        y_pred.append(preds.cpu().numpy())
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    accuracy = float(np.mean(y_true == y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average='macro', zero_division=0))
    recalls = recall_score(y_true, y_pred, labels=list(range(NUM_CLASSES)), average=None, zero_division=0)
    macro_recall = float(np.mean(recalls))
    return {
        'loss': total_loss / total,
        'accuracy': accuracy,
        'macro_f1': macro_f1,
        'macro_recall': macro_recall,
        'recalls': recalls,
        'y_true': y_true,
        'y_pred': y_pred
    }


def print_metrics(title, m):
    print('\n' + title)
    print(f"Loss         : {m['loss']:.6f}")
    print(f"Accuracy     : {m['accuracy'] * 100:.4f}%")
    print(f"Macro-F1     : {m['macro_f1'] * 100:.4f}%")
    print(f"Macro Recall : {m['macro_recall'] * 100:.4f}%")
    for name, value in zip(LABEL_NAMES, m['recalls']):
        print(f'{name:<7} Recall: {value * 100:.4f}%')


# Structured channel pruning
# --------------------------------------------------------
def count_model(model, example_inputs):
    macs, params = tp.utils.count_ops_and_params(model, example_inputs)
    return (float(macs), int(params))


def print_model_size(tag, model, example_inputs):
    macs, params = count_model(model, example_inputs)
    print(f'\n{tag}')
    print(f'Parameters       : {params:,}')
    print(f'MACs/sample      : {macs:,.0f}')
    print(f'FP32 weight size : {params * 4 / 1024:.2f} KiB')
    return (macs, params)


def sanity_forward(model, example_inputs, stage_name):
    model.eval()
    with torch.no_grad():
        out = model(example_inputs)
    if tuple(out.shape) != (example_inputs.shape[0], NUM_CLASSES):
        raise RuntimeError(f'Unexpected output after pruning {stage_name}: {tuple(out.shape)}')
    print(f'Forward sanity after {stage_name}: OK -> {tuple(out.shape)}')


def select_and_prune_group(model, root_layer, n_prune, example_inputs, stage_name):
    model.eval()
    if n_prune <= 0 or n_prune >= root_layer.out_channels:
        raise ValueError(f'Invalid n_prune={n_prune} for {stage_name} with {root_layer.out_channels} channels')
    DG = tp.DependencyGraph().build_dependency(model, example_inputs=example_inputs)
    all_idxs = list(range(root_layer.out_channels))
    full_group = DG.get_pruning_group(root_layer, tp.prune_conv_out_channels, idxs=all_idxs)
    importance = tp.importance.GroupMagnitudeImportance(p=2, group_reduction='mean', normalizer='mean')
    # Rank dependency-coupled channels by group L2 magnitude.
    scores = importance(full_group)
    if scores is None:
        raise RuntimeError(f'Could not compute importance for {stage_name}')
    if scores.numel() != root_layer.out_channels:
        raise RuntimeError(f'Importance size mismatch for {stage_name}: {scores.numel()} vs {root_layer.out_channels}')
    prune_idxs = torch.argsort(scores)[:n_prune].detach().cpu().tolist()
    print(f'PRUNING {stage_name}')
    print(f'Before channels : {root_layer.out_channels}')
    print(f'Remove channels : {n_prune}')
    print(f'Selected indices: {prune_idxs}')
    group = DG.get_pruning_group(root_layer, tp.prune_conv_out_channels, idxs=prune_idxs)
    if not DG.check_pruning_group(group):
        raise RuntimeError(f'Torch-Pruning rejected pruning group for {stage_name}')
    group.prune()
    sanity_forward(model, example_inputs, stage_name)
    return prune_idxs


def apply_pruning_plan(model, plan, example_inputs):
    """Rebuild the pruned structure from a fresh ECGModel."""
    for stage_name, key in [('stage2', 'stage2_shortcut_out'), ('stage3', 'stage3_shortcut_out')]:
        idxs = plan.get(key, [])
        if not idxs:
            continue
        root_layer = getattr(model, stage_name).shortcut
        DG = tp.DependencyGraph().build_dependency(model, example_inputs=example_inputs)
        group = DG.get_pruning_group(root_layer, tp.prune_conv_out_channels, idxs=idxs)
        if not DG.check_pruning_group(group):
            raise RuntimeError(f'Cannot reconstruct pruning plan for {stage_name}')
        group.prune()
    sanity_forward(model, example_inputs, 'reconstructed model')
    return model


# Post-pruning fine-tuning
# --------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y_batch.size(0)
        correct += (logits.argmax(dim=1) == y_batch).sum().item()
        total += y_batch.size(0)
    return (total_loss / total, correct / total)


def save_pruned_checkpoint(
    path,
    model,
    source_checkpoint,
    pruning_plan,
    epoch,
    val_metrics,
    base_macs,
    base_params,
    pruned_macs,
    pruned_params
):
    torch.save({
        'model_state_dict': model.state_dict(),
        'pruning_plan': pruning_plan,
        'source_checkpoint': SOURCE_CHECKPOINT,
        'source_seed': source_checkpoint.get('source_seed', source_checkpoint.get('seed')),
        'source_epoch': source_checkpoint.get('fine_tune_epoch', source_checkpoint.get('epoch')),
        'fine_tune_epoch': epoch,
        'val_accuracy': float(val_metrics['accuracy']),
        'val_macro_f1': float(val_metrics['macro_f1']),
        'val_macro_recall': float(val_metrics['macro_recall']),
        'val_per_class_recall': [float(x) for x in val_metrics['recalls']],
        'base_params': base_params,
        'pruned_params': pruned_params,
        'parameter_reduction': 1.0 - pruned_params / base_params,
        'base_macs': base_macs,
        'pruned_macs': pruned_macs,
        'mac_reduction': 1.0 - pruned_macs / base_macs,
        'stage_channels': {'stage1': model.stage1.shortcut.out_channels, 'stage2': model.stage2.shortcut.out_channels, 'stage3': model.stage3.shortcut.out_channels},
        'num_classes': NUM_CLASSES,
        'input_length': 320,
        'pruning_method': 'dependency-aware group L2 magnitude structured channel pruning',
        'selection_metric': 'validation_macro_f1_then_accuracy'
    }, path)


# Training and final test
# --------------------------------------------------------
def main():
    set_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('STRUCTURED PRUNING 25%: stage2 16->12, stage3 32->24')
    print('Source:', SOURCE_CHECKPOINT)
    print('PyTorch:', torch.__version__)
    print('Torch-Pruning:', getattr(tp, '__version__', 'unknown'))
    print('Device:', device)
    if device.type == 'cuda':
        print('GPU:', torch.cuda.get_device_name(0))
    if not os.path.exists(SOURCE_CHECKPOINT):
        raise FileNotFoundError(f'Missing FP32 checkpoint: {SOURCE_CHECKPOINT}')
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    pin_memory = device.type == 'cuda'
    train_loader = make_loader(X_train, y_train, shuffle=True, seed=SEED, pin_memory=pin_memory)
    val_loader = make_loader(X_val, y_val, shuffle=False, pin_memory=pin_memory)
    test_loader = make_loader(X_test, y_test, shuffle=False, pin_memory=pin_memory)
    source_checkpoint = torch.load(SOURCE_CHECKPOINT, map_location=device, weights_only=False)
    model = ECGModel(source_checkpoint.get('num_classes', NUM_CLASSES)).to(device)
    model.load_state_dict(source_checkpoint['model_state_dict'])
    alpha = source_checkpoint.get('class_alpha', DEFAULT_CLASS_ALPHA)
    gamma = float(source_checkpoint.get('focal_gamma', FOCAL_GAMMA))
    criterion = SparseFocalLoss(gamma=gamma, num_classes=NUM_CLASSES, alpha=alpha).to(device)
    example_inputs = torch.randn(1, 1, 320, device=device)
    base_macs, base_params = print_model_size('FULL MODEL BEFORE PRUNING', model, example_inputs)
    source_val = evaluate(model, val_loader, criterion, device)
    print_metrics('SOURCE VALIDATION', source_val)
    pruning_plan = {}
    pruning_plan['stage2_shortcut_out'] = select_and_prune_group(
        model,
        model.stage2.shortcut,
        STAGE2_PRUNE_CHANNELS,
        example_inputs,
        'stage2'
    )
    pruning_plan['stage3_shortcut_out'] = select_and_prune_group(
        model,
        model.stage3.shortcut,
        STAGE3_PRUNE_CHANNELS,
        example_inputs,
        'stage3'
    )
    print('\nFINAL STRUCTURE AFTER PRUNING')
    print('stage1 output      :', model.stage1.shortcut.out_channels)
    print('stage2 output      :', model.stage2.shortcut.out_channels)
    print('stage3 output      :', model.stage3.shortcut.out_channels)
    print('classifier input   :', model.classifier.in_features)
    print('Pruning plan       :', pruning_plan)
    if model.stage2.shortcut.out_channels != 12:
        raise RuntimeError('Expected stage2 output=12 after pruning')
    if model.stage3.shortcut.out_channels != 24:
        raise RuntimeError('Expected stage3 output=24 after pruning')
    if model.classifier.in_features != 24:
        raise RuntimeError('Expected classifier.in_features=24. Dependency propagation did not behave as expected.')
    pruned_macs, pruned_params = print_model_size('MODEL AFTER PRUNING', model, example_inputs)
    print('\nCOMPRESSION')
    print(f'Parameter reduction: {(1 - pruned_params / base_params) * 100:.2f}%')
    print(f'MAC reduction      : {(1 - pruned_macs / base_macs) * 100:.2f}%')
    pruned_val = evaluate(model, val_loader, criterion, device)
    print_metrics('PRUNED VALIDATION - BEFORE FINE-TUNING', pruned_val)
    optimizer = torch.optim.Adam(model.parameters(), lr=FINETUNE_LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FINETUNE_EPOCHS, eta_min=MIN_LR)
    # Choose the checkpoint on validation only; reserve test data for final evaluation.
    best_val_f1 = pruned_val['macro_f1']
    best_val_acc = pruned_val['accuracy']
    best_epoch = 0
    save_pruned_checkpoint(
        OUTPUT_CHECKPOINT,
        model,
        source_checkpoint,
        pruning_plan,
        epoch=0,
        val_metrics=pruned_val,
        base_macs=base_macs,
        base_params=base_params,
        pruned_macs=pruned_macs,
        pruned_params=pruned_params
    )
    print('POST-PRUNING FINE-TUNING')
    print(f'Epochs={FINETUNE_EPOCHS} | LR={FINETUNE_LR} -> {MIN_LR}')
    print(f'Alpha={alpha} | Gamma={gamma}')
    print('Checkpoint metric: Validation Macro-F1, tie-break Accuracy')
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        val = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d}/{FINETUNE_EPOCHS} | train_acc={train_acc * 100:.2f}% "
              f"val_acc={val['accuracy'] * 100:.4f}% | macro-F1={val['macro_f1'] * 100:.4f}%")
        better = val['macro_f1'] > best_val_f1 + 1e-12 or (abs(val['macro_f1'] - best_val_f1) <= 1e-12 and val['accuracy'] > best_val_acc)
        if better:
            best_val_f1 = val['macro_f1']
            best_val_acc = val['accuracy']
            best_epoch = epoch
            save_pruned_checkpoint(
                OUTPUT_CHECKPOINT,
                model,
                source_checkpoint,
                pruning_plan,
                epoch=epoch,
                val_metrics=val,
                base_macs=base_macs,
                base_params=base_params,
                pruned_macs=pruned_macs,
                pruned_params=pruned_params
            )
            print(f'Best checkpoint: epoch={epoch}, macro-F1={best_val_f1 * 100:.4f}%')
    best_checkpoint = torch.load(OUTPUT_CHECKPOINT, map_location=device, weights_only=False)
    best_model = ECGModel(best_checkpoint.get('num_classes', NUM_CLASSES)).to(device)
    best_model = apply_pruning_plan(best_model, best_checkpoint['pruning_plan'], example_inputs)
    best_model.load_state_dict(best_checkpoint['model_state_dict'])
    test = evaluate(best_model, test_loader, criterion, device)
    print('BEST PRUNED MODEL')
    print('Best fine-tune epoch:', best_checkpoint['fine_tune_epoch'])
    print('Stage channels       :', best_checkpoint['stage_channels'])
    print(f"Parameter reduction  : {best_checkpoint['parameter_reduction'] * 100:.2f}%")
    print(f"MAC reduction        : {best_checkpoint['mac_reduction'] * 100:.2f}%")
    print(f"Val Accuracy         : {best_checkpoint['val_accuracy'] * 100:.4f}%")
    print(f"Val Macro-F1         : {best_checkpoint['val_macro_f1'] * 100:.4f}%")
    print_metrics('FINAL UNTOUCHED TEST', test)
    print('\nCLASSIFICATION REPORT')
    print(classification_report(
        test['y_true'],
        test['y_pred'],
        labels=list(range(NUM_CLASSES)),
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0
    ))
    cm = confusion_matrix(test['y_true'], test['y_pred'], labels=list(range(NUM_CLASSES)))
    print('CONFUSION MATRIX:')
    print(cm)
    print('\nSaved:', OUTPUT_CHECKPOINT)


if __name__ == '__main__':
    main()
