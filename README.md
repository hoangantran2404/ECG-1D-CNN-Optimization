# ECG-Based 1D CNN for Heartbeat Classification

Hardware-aware optimization of a five-class ECG classifier using squeeze-and-excitation (SE) blocks, structured channel pruning, and signed INT8 quantization-aware training (QAT).

This project extends an inherited 1D CNN architecture with SE channel attention and investigates model compression for resource-constrained inference. The TensorFlow/Keras model definition and PyTorch optimization scripts are included.

## Model architecture

The model accepts 320-sample, single-channel ECG segments and predicts five heartbeat classes: Normal, LBBB, RBBB, PVC, and APB.

```mermaid
flowchart TD
    A["ECG input: 320 × 1"] --> B["Conv1D stem: 8 channels"]
    B --> C["Stage 1: 8 channels"]
    C --> D["Stage 2: 16 channels"]
    D --> E["Stage 3: 32 channels"]
    E --> F["Global average pooling"]
    F --> G["Dense classifier: 5 classes"]
```

Each stage contains two multi-scale Inception modules with bottleneck convolutions, an SE block (reduction ratio 4), a residual shortcut, and max pooling. The Inception branches use kernel sizes 1, 3, 5, and 7. The PyTorch optimization scripts apply per-segment Z-score normalization and class-weighted focal loss.

## Optimization workflow

1. **FP32 architecture:** Extend the inherited CNN with SE channel attention. The Keras model definition is provided as an architectural reference.
2. **Structured pruning:** Use dependency-aware group L2 magnitude importance to remove 25% of the output channels in Stages 2 and 3 (16 → 12 and 32 → 24), keeping Stage 1 at 8 channels. Fine-tune the remaining parameters and select the checkpoint using validation macro-F1.
3. **INT8 QAT:** Apply signed 8-bit power-of-two fake quantization with saturation-aware calibration, progressive activation quantization, learnable scale exponents, and knowledge distillation. Freeze the exponents for evaluation.

The pruning percentage refers to selected stage output channels, not the total parameter count. The pruning script reports the actual parameter and MAC reductions. QAT uses floating-point simulation of quantized values, not a standalone integer-only inference engine.

## Experimental results

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| FP32 (reported experiment) | 99.10% | 97.14% |
| Structured channel pruning | 98.69% | 96.66% |
| Pruning + INT8 QAT | **98.69%** | **96.22%** |

The table reports the author's original experimental metrics. The supplied FP32 fine-tuning confusion matrix independently yields 99.05% accuracy and 97.14% macro-F1, whereas the reported FP32 accuracy is 99.10%. The INT8 confusion matrix yields 98.69% accuracy and 96.22% macro-F1. Both matrices contain 15,009 predictions. The FP32 discrepancy should be reconciled against the original experiment logs before treating the table and figure as the same run. The released scripts have not independently reproduced these metrics.

### FP32 training and fine-tuning

Training curves (best seed: 123; selected epoch: 145):

![FP32 training and validation curves](results/fp32/training_curves.png)

Classifier-only fine-tuning curves:

![FP32 fine-tuning curves](results/fp32/fine_tuning_curves.png)

### Confusion matrices

<p align="center">
  <img src="results/fp32/confusion_matrix.png" alt="FP32 fine-tuning confusion matrix" width="48%">
  <img src="results/int8/confusion_matrix.png" alt="Pruned INT8 QAT confusion matrix" width="48%">
</p>

<p align="center"><sub>Left: FP32 fine-tuning. Right: structured pruning + INT8 QAT. Counts and row-normalized values are shown.</sub></p>

## Repository structure

```text
.
├── README.md
├── models/
│   └── se_res_inception.py
├── structured_pruning.py
├── qat_int8.py
├── results/
│   ├── fp32/
│   │   ├── training_curves.png
│   │   ├── fine_tuning_curves.png
│   │   └── confusion_matrix.png
│   └── int8/
│       └── confusion_matrix.png
├── requirements.txt
└── .gitignore
```

- `models/se_res_inception.py`: TensorFlow/Keras architecture definition and model summary.
- `structured_pruning.py`: PyTorch model, data normalization, structured pruning, fine-tuning, and evaluation.
- `qat_int8.py`: Pruned checkpoint reconstruction, calibration, QAT, and evaluation.
- `results/`: Figures from the original experiments. No pruning-only figure has been supplied.

## Getting started

Install the PyTorch optimization dependencies in a suitable Python environment:

```bash
python -m pip install -r requirements.txt
```

To inspect the TensorFlow/Keras model definition separately:

```bash
python -m pip install tensorflow
python models/se_res_inception.py
```

The Keras script defines the model only; the original FP32 training and checkpoint conversion code are not included. The PyTorch model is defined separately in the optimization scripts. A Keras checkpoint cannot be loaded directly as a PyTorch checkpoint.

To run pruning and QAT, prepare the following input files locally (not included):

```text
data/
├── X_train_physionet.npy
├── y_train_physionet.npy
├── X_val_physionet.npy
├── y_val_physionet.npy
├── X_test_physionet.npy
└── y_test_physionet.npy
best_finetuned_v2.pth
```

The input arrays must have shape `(N, 320, 1)` and integer labels of shape `(N,)` using the class order listed above. The initial PyTorch checkpoint must contain a compatible `model_state_dict` for the unpruned `[8, 16, 32]` model. Optional metadata includes `num_classes`, `class_alpha`, and `focal_gamma`. Load only trusted checkpoints.

From the repository root:

```bash
python structured_pruning.py
python qat_int8.py
```

Pruning writes `best_pruned_25_finetuned.pth`, which QAT uses as its input. QAT writes `best_pruned_25_hw_qat_v2.pth` and `best_pruned_25_hw_qat_v2_metrics.json`. Paths can be configured using `ECG_DATA_DIR`, `ECG_FP32_CHECKPOINT`, `ECG_PRUNED_CHECKPOINT`, and `ECG_QAT_CHECKPOINT`.

## Scope and attribution

This repository documents the author's SE-based model extension and compression work. The original architecture, dataset preparation, FP32 training scripts, datasets, trained checkpoints, and hardware exports are not distributed here. The original architecture and dataset should be credited with their verified citations before public release. This is research code, not a clinically validated diagnostic system.
