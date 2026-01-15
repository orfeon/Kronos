# ONNX Export Implementation Work Log

This document chronicles the planning, implementation, and troubleshooting process for converting Kronos models to ONNX format.

## Project Timeline

**Date**: January 14, 2026

---

## Phase 1: Requirements Gathering

### User Requirements
- Convert Kronos models to ONNX format
- Include both Tokenizer and Model components
- Handle the sampling strategy (multinomial is not ONNX-compatible)

### Clarification Questions Asked
1. **Which components to convert?**
   - Options: Tokenizer + Model (recommended), Model only, Tokenizer only
   - User choice: **Tokenizer + Model**

2. **How to handle sampling?**
   - Options: Replace with argmax (recommended), External loop processing
   - User choice: **argmax replacement** (deterministic inference)

---

## Phase 2: Codebase Analysis

### Key Files Examined
- `model/kronos.py` - KronosTokenizer, Kronos, KronosPredictor classes
- `model/module.py` - BSQuantizer, TransformerBlock, RoPE, attention implementations

### Architecture Understanding

**KronosTokenizer**:
- `encode(x, half=True)` → Returns `[s1_indices, s2_indices]`
- `decode(indices, half=True)` → Returns reconstructed OHLCV data
- Uses BSQuantizer with Binary Spherical Quantization

**Kronos Model**:
- `decode_s1(s1_ids, s2_ids, stamp)` → Returns `(s1_logits, context)`
- `decode_s2(context, s1_ids)` → Returns `s2_logits`
- Uses HierarchicalEmbedding, TemporalEmbedding, TransformerBlocks

### Identified ONNX Conversion Challenges

| Challenge | Location | Severity |
|-----------|----------|----------|
| Autoregressive loop | `auto_regressive_inference()` | Critical |
| `torch.multinomial()` | Multiple locations | Critical |
| Bitwise operations (`&`, `>>`) | `indices_to_bits()` | High |
| `einops.rearrange()` | `module.py` | Medium |
| `F.scaled_dot_product_attention()` | `module.py:345` | Medium |
| RoPE dynamic caching | `module.py:293-300` | Medium |
| `DifferentiableEntropyFunction` | `module.py:10-32` | Low (training only) |

---

## Phase 3: Design Decisions

### Decision 1: Export Strategy
**Choice**: Export 4 separate ONNX models instead of a single model

**Rationale**:
- Autoregressive inference loop cannot be directly exported to ONNX
- Separating components allows external control of the generation loop
- Each component can be optimized independently

**Components**:
1. `tokenizer_encode.onnx` - Data to tokens
2. `tokenizer_decode.onnx` - Tokens to data
3. `model_decode_s1.onnx` - S1 token prediction
4. `model_decode_s2.onnx` - S2 token prediction (conditioned on S1)

### Decision 2: Sampling Strategy
**Choice**: Use `argmax` instead of `multinomial`

**Rationale**:
- `torch.multinomial()` is not supported in ONNX
- `argmax` provides deterministic, reproducible results
- Simpler to implement and debug

**Trade-off**: Loss of probabilistic sampling capabilities (temperature, top-k, top-p)

### Decision 3: Bit Operation Handling
**Choice**: Convert bitwise operations to arithmetic equivalents

**Original code**:
```python
x = (indices.unsqueeze(-1) & mask) != 0
```

**ONNX-compatible**:
```python
x = (torch.div(indices.unsqueeze(-1), divisors, rounding_mode='floor') % 2) == 1
```

---

## Phase 4: Implementation

### Files Created

1. **`onnx_export/__init__.py`**
   - Package initialization
   - Exports main classes and functions

2. **`onnx_export/wrappers.py`**
   - `TokenizerEncodeWrapper` - Wraps tokenizer encode
   - `TokenizerDecodeWrapper` - Wraps tokenizer decode
   - `KronosDecodeS1Wrapper` - Wraps model decode_s1
   - `KronosDecodeS2Wrapper` - Wraps model decode_s2

3. **`onnx_export/export_models.py`**
   - Individual export functions for each component
   - Combined `export_all()` function
   - CLI entry point with argument parsing

4. **`onnx_export/inference_onnx.py`**
   - `KronosONNXInference` class
   - Autoregressive inference implementation using ONNX Runtime
   - Rolling buffer context window management

---

## Phase 5: Testing and Troubleshooting

### Test 1: Wrapper Numerical Equivalence

**TokenizerEncodeWrapper**:
```
Original s1: torch.Size([1, 100]), Wrapper s1: torch.Size([1, 100])
S1 match: True
S2 match: True
```
✅ Passed

**TokenizerDecodeWrapper**:
```
Max difference: 0.0
Decode match: True
```
✅ Passed

**KronosDecodeS1Wrapper**:
```
S1 logits match: True
Context match: True
```
✅ Passed

### Issue 1: KronosDecodeS2Wrapper Mismatch

**Symptom**:
```
S2 logits max diff: 7.946844100952148
S2 logits match: False
```

**Root Cause**:
The wrapper incorrectly scaled the sibling embedding with `math.sqrt(d_model)`:
```python
# Incorrect
sibling_embed = self.emb_s1(s1_ids) * math.sqrt(self.d_model)
```

The original `decode_s2()` method does NOT apply this scaling (unlike `HierarchicalEmbedding.forward()`).

**Fix**:
```python
# Correct
sibling_embed = self.emb_s1(s1_ids)
```

**Result after fix**:
```
S2 logits max diff: 0.0
S2 logits match: True
```
✅ Passed

### Test 2: ONNX Export

**Attempt 1**: Missing `onnxscript` module
```
ModuleNotFoundError: No module named 'onnxscript'
```
**Fix**: `pip install onnxscript`

**Attempt 2**: TypeError in onnxscript
```
TypeError: Expecting a type not f<class 'typing.Union'> for typeinfo.
```
**Root Cause**: Compatibility issue with dynamo-based export in newer PyTorch versions

**Fix**: Added `dynamo=False` to use TorchScript-based export:
```python
torch.onnx.export(
    ...,
    dynamo=False,
)
```

**Attempt 3**: Bitwise AND not supported
```
SymbolicValueError: ONNX export does NOT support exporting bitwise AND for non-boolean input values
```

**Root Cause**: `TokenizerDecodeWrapper` used bitwise operations:
```python
x1 = (s1_indices.unsqueeze(-1) & mask1) != 0
```

**Fix**: Converted to arithmetic operations:
```python
divisors1 = 2 ** torch.arange(self.s1_bits, device=s1_indices.device, dtype=torch.long)
x1 = (torch.div(s1_indices.unsqueeze(-1), divisors1, rounding_mode='floor') % 2) == 1
```

**Final Result**:
```
Exporting tokenizer_encode.onnx...
Exporting tokenizer_decode.onnx...
Exporting model_decode_s1.onnx...
Exporting model_decode_s2.onnx...

All models exported to onnx_models
```
✅ Passed

### Exported Model Sizes

| File | Size |
|------|------|
| tokenizer_encode.onnx | 7.7 MB |
| tokenizer_decode.onnx | 7.7 MB |
| model_decode_s1.onnx | 89 MB |
| model_decode_s2.onnx | 8.1 MB |
| **Total** | **~113 MB** |

---

## Phase 6: Documentation

Created documentation files:
- `onnx_export/README.md` - Usage guide and API reference
- `onnx_export/work.md` - This work log

---

## Lessons Learned

### 1. ONNX Compatibility
- Always check ONNX operator support before implementation
- Bitwise operations require special handling
- Dynamic operations (caching, variable loops) need redesign

### 2. PyTorch Export Modes
- `dynamo=True` (default in newer PyTorch) may have compatibility issues
- `dynamo=False` uses the more stable TorchScript-based export
- Opset version affects available operators

### 3. Numerical Precision
- Always verify numerical equivalence between wrappers and original code
- Small differences in implementation (like scaling) can cause large output differences
- Use `torch.allclose()` with appropriate tolerances

### 4. Testing Strategy
- Test each component individually before integration
- Compare wrapper outputs with original model outputs
- Test export before testing inference

---

## Future Improvements

1. **Add Temperature Sampling**: Implement temperature-based argmax or external sampling
2. **Support Padding Masks**: Expose padding_mask parameter in wrappers
3. **Optimize Model Size**: Apply quantization (INT8/FP16) for smaller deployment
4. **Add Batched Inference**: Optimize `autoregressive_inference` for batch processing
5. **ONNX Runtime Optimization**: Enable graph optimizations and operator fusion

---

## Environment Information

- **OS**: Windows
- **Python**: 3.14 (note: onnxruntime not available for this version)
- **PyTorch**: 2.x
- **ONNX**: 1.20.1
- **Model**: Kronos-small (NeoQuasar/Kronos-small)
- **Tokenizer**: Kronos-Tokenizer-base (NeoQuasar/Kronos-Tokenizer-base)
