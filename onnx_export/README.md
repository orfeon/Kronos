# Kronos ONNX Export

This module provides tools to export Kronos models to ONNX format for deployment in production environments.

## Overview

The ONNX export splits the Kronos inference pipeline into 4 separate models:

| Model | Description | Input | Output |
|-------|-------------|-------|--------|
| `tokenizer_encode.onnx` | Encodes OHLCV data to tokens | `(batch, seq_len, 6)` float32 | `s1_indices`, `s2_indices` int64 |
| `tokenizer_decode.onnx` | Decodes tokens to OHLCV data | `s1_indices`, `s2_indices` int64 | `(batch, seq_len, 6)` float32 |
| `model_decode_s1.onnx` | Predicts s1 tokens | `s1_ids`, `s2_ids`, `stamp` | `s1_logits`, `context` |
| `model_decode_s2.onnx` | Predicts s2 tokens (conditioned on s1) | `context`, `s1_ids` | `s2_logits` |

## Architecture

### Design Decisions

1. **Separate Models**: The autoregressive inference loop cannot be directly exported to ONNX. Instead, we export individual components and handle the loop externally in Python/C++.

2. **Deterministic Sampling**: `torch.multinomial()` is not supported in ONNX. We use `argmax` for deterministic token selection, which provides reproducible results.

3. **Arithmetic Bit Operations**: ONNX doesn't support bitwise AND for non-boolean tensors. Bit extraction is implemented using floor division and modulo operations.

4. **TorchScript Export**: We use `dynamo=False` for compatibility, leveraging the TorchScript-based ONNX exporter.

### Wrapper Classes

The module provides ONNX-compatible wrapper classes in `wrappers.py`:

- **TokenizerEncodeWrapper**: Wraps `KronosTokenizer.encode(half=True)`
- **TokenizerDecodeWrapper**: Wraps `KronosTokenizer.decode(half=True)`
- **KronosDecodeS1Wrapper**: Wraps `Kronos.decode_s1()`
- **KronosDecodeS2Wrapper**: Wraps `Kronos.decode_s2()`

## Installation

```bash
pip install onnx onnxruntime  # or onnxruntime-gpu for CUDA support
```

## Usage

### Exporting Models

**Using Python API:**

```python
from model import Kronos, KronosTokenizer
from onnx_export import export_all

# Load models
tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
model = Kronos.from_pretrained("NeoQuasar/Kronos-small")

# Export to ONNX
export_all(
    tokenizer,
    model,
    output_dir="./onnx_models",
    opset_version=14,
    max_seq_len=512
)
```

**Using CLI:**

```bash
python -m onnx_export.export_models \
    --tokenizer NeoQuasar/Kronos-Tokenizer-base \
    --model NeoQuasar/Kronos-small \
    --output-dir ./onnx_models \
    --max-seq-len 512 \
    --opset-version 14
```

### Running Inference

**Using KronosONNXInference:**

```python
import numpy as np
from onnx_export import KronosONNXInference

# Load ONNX models
inference = KronosONNXInference(
    onnx_dir="./onnx_models",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)

# Prepare input data
data = np.random.randn(1, 100, 6).astype(np.float32)  # Normalized OHLCV
x_stamp = np.zeros((1, 100, 5), dtype=np.int64)       # Input timestamps
y_stamp = np.zeros((1, 10, 5), dtype=np.int64)        # Future timestamps

# Run prediction
predictions = inference.predict(
    data=data,
    x_stamp=x_stamp,
    y_stamp=y_stamp,
    pred_len=10,
    max_context=512,
    clip=5.0
)

print(predictions.shape)  # (1, 10, 6)
```

**Low-level API:**

```python
# Encode data to tokens
s1_indices, s2_indices = inference.encode(data)

# Predict next tokens (single step)
s1_pred, s2_pred = inference.predict_next_tokens(s1_ids, s2_ids, stamp)

# Decode tokens back to data
reconstructed = inference.decode(s1_indices, s2_indices)
```

### Input/Output Specifications

**Timestamp format** (`stamp` input):
- Shape: `(batch, seq_len, 5)`
- Channels: `[minute, hour, weekday, day, month]`
- Types: int64 with ranges: minute [0-59], hour [0-23], weekday [0-6], day [0-31], month [0-12]

**OHLCV data format**:
- Shape: `(batch, seq_len, 6)`
- Channels: `[open, high, low, close, volume, amount]`
- Data should be normalized (z-score) before encoding

## Limitations

### Current Limitations

1. **Deterministic Only**: The ONNX export uses `argmax` instead of `multinomial` sampling. This means:
   - No temperature-based sampling
   - No top-k or top-p (nucleus) sampling
   - Results are fully deterministic and reproducible
   - May produce less diverse predictions compared to PyTorch inference

2. **No Probabilistic Forecasting**: The `sample_count` parameter from `KronosPredictor` is not supported. Only single-path predictions are generated.

3. **Fixed Maximum Sequence Length**: The RoPE (Rotary Position Embedding) cache is pre-computed for the specified `max_seq_len`. Sequences longer than this will be truncated.

4. **No Padding Mask Support**: The current wrappers don't expose padding mask functionality. All positions are treated as valid.

5. **Python 3.14 Compatibility**: `onnxruntime` may not be available for Python 3.14. Use Python 3.10-3.12 for full compatibility.

### ONNX Opset Requirements

- Minimum opset version: 14
- Recommended opset version: 14-18

### Model Size Reference

| Model Variant | tokenizer_encode | tokenizer_decode | model_decode_s1 | model_decode_s2 | Total |
|---------------|------------------|------------------|-----------------|-----------------|-------|
| Kronos-small | 7.7 MB | 7.7 MB | 89 MB | 8.1 MB | ~113 MB |

## File Structure

```
onnx_export/
├── __init__.py           # Package exports
├── wrappers.py           # ONNX-compatible wrapper classes
├── export_models.py      # Export functions and CLI
├── inference_onnx.py     # ONNX Runtime inference class
└── README.md             # This file
```

## Troubleshooting

### Export Errors

**"ONNX export does NOT support exporting bitwise AND"**
- This is handled in the wrapper classes using arithmetic operations
- If you see this error, ensure you're using the latest wrapper classes

**"No module named 'onnxscript'"**
- Install with: `pip install onnxscript`

### Runtime Errors

**"onnxruntime not found"**
- Install with: `pip install onnxruntime` or `pip install onnxruntime-gpu`
- For Python 3.13+, onnxruntime may not be available yet

**CUDA out of memory**
- Use CPU provider: `providers=["CPUExecutionProvider"]`
- Reduce batch size or sequence length

## Numerical Equivalence

The ONNX models produce numerically equivalent results to the PyTorch models:
- Tokenizer encode/decode: Exact match
- Model decode_s1: Exact match
- Model decode_s2: Exact match

The only difference is in the sampling strategy (argmax vs multinomial), which affects the final predictions but not the model computations themselves.
