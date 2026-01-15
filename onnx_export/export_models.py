"""
ONNX export script for Kronos models.

Exports KronosTokenizer and Kronos model to ONNX format for deployment.
"""

import argparse
from pathlib import Path

import torch

from .wrappers import (
    TokenizerEncodeWrapper,
    TokenizerDecodeWrapper,
    KronosDecodeS1Wrapper,
    KronosDecodeS2Wrapper,
)


def export_tokenizer_encode(
    tokenizer,
    output_path: Path,
    opset_version: int = 14,
    max_seq_len: int = 512
) -> str:
    """
    Export tokenizer encode to ONNX.

    Args:
        tokenizer: KronosTokenizer instance
        output_path: Directory to save ONNX file
        opset_version: ONNX opset version
        max_seq_len: Maximum sequence length for dummy input

    Returns:
        Path to exported ONNX file
    """
    wrapper = TokenizerEncodeWrapper(tokenizer)
    wrapper.eval()

    # Dummy input
    dummy_input = torch.randn(1, max_seq_len, 6)

    output_file = output_path / "tokenizer_encode.onnx"

    torch.onnx.export(
        wrapper,
        dummy_input,
        str(output_file),
        input_names=["data"],
        output_names=["s1_indices", "s2_indices"],
        dynamic_axes={
            "data": {0: "batch_size", 1: "seq_len"},
            "s1_indices": {0: "batch_size", 1: "seq_len"},
            "s2_indices": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    return str(output_file)


def export_tokenizer_decode(
    tokenizer,
    output_path: Path,
    opset_version: int = 14,
    max_seq_len: int = 512
) -> str:
    """
    Export tokenizer decode to ONNX.

    Args:
        tokenizer: KronosTokenizer instance
        output_path: Directory to save ONNX file
        opset_version: ONNX opset version
        max_seq_len: Maximum sequence length for dummy input

    Returns:
        Path to exported ONNX file
    """
    wrapper = TokenizerDecodeWrapper(tokenizer)
    wrapper.eval()

    # Dummy inputs
    dummy_s1 = torch.randint(0, 2 ** tokenizer.s1_bits, (1, max_seq_len), dtype=torch.long)
    dummy_s2 = torch.randint(0, 2 ** tokenizer.s2_bits, (1, max_seq_len), dtype=torch.long)

    output_file = output_path / "tokenizer_decode.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_s1, dummy_s2),
        str(output_file),
        input_names=["s1_indices", "s2_indices"],
        output_names=["reconstructed"],
        dynamic_axes={
            "s1_indices": {0: "batch_size", 1: "seq_len"},
            "s2_indices": {0: "batch_size", 1: "seq_len"},
            "reconstructed": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    return str(output_file)


def export_model_decode_s1(
    model,
    output_path: Path,
    opset_version: int = 14,
    max_seq_len: int = 512
) -> str:
    """
    Export Kronos decode_s1 to ONNX.

    Args:
        model: Kronos model instance
        output_path: Directory to save ONNX file
        opset_version: ONNX opset version
        max_seq_len: Maximum sequence length

    Returns:
        Path to exported ONNX file
    """
    wrapper = KronosDecodeS1Wrapper(model, max_seq_len)
    wrapper.eval()

    s1_bits = model.s1_bits
    s2_bits = model.s2_bits

    # Dummy inputs
    dummy_s1 = torch.randint(0, 2 ** s1_bits, (1, max_seq_len), dtype=torch.long)
    dummy_s2 = torch.randint(0, 2 ** s2_bits, (1, max_seq_len), dtype=torch.long)
    dummy_stamp = torch.zeros((1, max_seq_len, 5), dtype=torch.long)

    output_file = output_path / "model_decode_s1.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_s1, dummy_s2, dummy_stamp),
        str(output_file),
        input_names=["s1_ids", "s2_ids", "stamp"],
        output_names=["s1_logits", "context"],
        dynamic_axes={
            "s1_ids": {0: "batch_size", 1: "seq_len"},
            "s2_ids": {0: "batch_size", 1: "seq_len"},
            "stamp": {0: "batch_size", 1: "seq_len"},
            "s1_logits": {0: "batch_size", 1: "seq_len"},
            "context": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    return str(output_file)


def export_model_decode_s2(
    model,
    output_path: Path,
    opset_version: int = 14,
    max_seq_len: int = 512
) -> str:
    """
    Export Kronos decode_s2 to ONNX.

    Args:
        model: Kronos model instance
        output_path: Directory to save ONNX file
        opset_version: ONNX opset version
        max_seq_len: Maximum sequence length

    Returns:
        Path to exported ONNX file
    """
    wrapper = KronosDecodeS2Wrapper(model)
    wrapper.eval()

    d_model = model.d_model
    s1_bits = model.s1_bits

    # Dummy inputs
    dummy_context = torch.randn(1, max_seq_len, d_model)
    dummy_s1 = torch.randint(0, 2 ** s1_bits, (1, max_seq_len), dtype=torch.long)

    output_file = output_path / "model_decode_s2.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_context, dummy_s1),
        str(output_file),
        input_names=["context", "s1_ids"],
        output_names=["s2_logits"],
        dynamic_axes={
            "context": {0: "batch_size", 1: "seq_len"},
            "s1_ids": {0: "batch_size", 1: "seq_len"},
            "s2_logits": {0: "batch_size", 1: "seq_len"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
        dynamo=False,
    )

    return str(output_file)


def export_tokenizer(
    tokenizer,
    output_dir: str,
    opset_version: int = 14,
    max_seq_len: int = 512
) -> dict:
    """
    Export tokenizer (encode and decode) to ONNX.

    Args:
        tokenizer: KronosTokenizer instance
        output_dir: Output directory for ONNX files
        opset_version: ONNX opset version
        max_seq_len: Maximum sequence length

    Returns:
        Dict with paths to exported ONNX files
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    paths = {}

    print("Exporting tokenizer_encode.onnx...")
    paths["tokenizer_encode"] = export_tokenizer_encode(
        tokenizer, output_path, opset_version, max_seq_len
    )

    print("Exporting tokenizer_decode.onnx...")
    paths["tokenizer_decode"] = export_tokenizer_decode(
        tokenizer, output_path, opset_version, max_seq_len
    )

    return paths


def export_model(
    model,
    output_dir: str,
    opset_version: int = 14,
    max_seq_len: int = 512
) -> dict:
    """
    Export model (decode_s1 and decode_s2) to ONNX.

    Args:
        model: Kronos model instance
        output_dir: Output directory for ONNX files
        opset_version: ONNX opset version
        max_seq_len: Maximum sequence length

    Returns:
        Dict with paths to exported ONNX files
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    paths = {}

    print("Exporting model_decode_s1.onnx...")
    paths["model_decode_s1"] = export_model_decode_s1(
        model, output_path, opset_version, max_seq_len
    )

    print("Exporting model_decode_s2.onnx...")
    paths["model_decode_s2"] = export_model_decode_s2(
        model, output_path, opset_version, max_seq_len
    )

    return paths


def export_all(
    tokenizer,
    model,
    output_dir: str,
    opset_version: int = 14,
    max_seq_len: int = 512
) -> dict:
    """
    Export all Kronos components to ONNX format.

    Creates 4 ONNX files:
    - tokenizer_encode.onnx: Converts OHLCV data to tokens
    - tokenizer_decode.onnx: Converts tokens back to OHLCV data
    - model_decode_s1.onnx: Predicts s1 tokens
    - model_decode_s2.onnx: Predicts s2 tokens (conditioned on s1)

    Args:
        tokenizer: KronosTokenizer instance
        model: Kronos model instance
        output_dir: Output directory for ONNX files
        opset_version: ONNX opset version (default: 14)
        max_seq_len: Maximum sequence length (default: 512)

    Returns:
        Dict with paths to all exported ONNX files
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    paths = {}

    # Export tokenizer
    tokenizer_paths = export_tokenizer(tokenizer, output_dir, opset_version, max_seq_len)
    paths.update(tokenizer_paths)

    # Export model
    model_paths = export_model(model, output_dir, opset_version, max_seq_len)
    paths.update(model_paths)

    print(f"\nAll models exported to {output_path}")
    print("Exported files:")
    for name, path in paths.items():
        print(f"  - {name}: {path}")

    return paths


def main():
    """Main entry point for CLI."""
    parser = argparse.ArgumentParser(
        description="Export Kronos models to ONNX format"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="NeoQuasar/Kronos-Tokenizer-base",
        help="Tokenizer model name or path (default: NeoQuasar/Kronos-Tokenizer-base)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="NeoQuasar/Kronos-small",
        help="Model name or path (default: NeoQuasar/Kronos-small)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./onnx_models",
        help="Output directory for ONNX files (default: ./onnx_models)",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=512,
        help="Maximum sequence length (default: 512)",
    )
    parser.add_argument(
        "--opset-version",
        type=int,
        default=14,
        help="ONNX opset version (default: 14)",
    )
    args = parser.parse_args()

    # Import here to avoid circular imports
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from model import Kronos, KronosTokenizer

    print(f"Loading tokenizer from {args.tokenizer}...")
    tokenizer = KronosTokenizer.from_pretrained(args.tokenizer)
    tokenizer.eval()

    print(f"Loading model from {args.model}...")
    model = Kronos.from_pretrained(args.model)
    model.eval()

    export_all(
        tokenizer,
        model,
        args.output_dir,
        args.opset_version,
        args.max_seq_len,
    )


if __name__ == "__main__":
    main()
