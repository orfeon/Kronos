"""
ONNX Runtime inference for Kronos models.

Provides a high-level interface for running inference on exported ONNX models
with deterministic (argmax) sampling.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np


class KronosONNXInference:
    """
    ONNX Runtime inference for Kronos models with deterministic (argmax) sampling.

    This class loads the exported ONNX models and provides methods for:
    - Encoding OHLCV data to tokens
    - Decoding tokens back to OHLCV data
    - Autoregressive inference for time series forecasting

    Example:
        >>> inference = KronosONNXInference("./onnx_models")
        >>> predictions = inference.autoregressive_inference(
        ...     data, x_stamp, y_stamp, pred_len=10
        ... )
    """

    def __init__(
        self,
        onnx_dir: str,
        providers: Optional[List[str]] = None,
    ):
        """
        Initialize ONNX inference sessions.

        Args:
            onnx_dir: Directory containing exported ONNX files
            providers: ONNX Runtime execution providers
                       (default: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
        """
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "onnxruntime is required for ONNX inference. "
                "Install it with: pip install onnxruntime or pip install onnxruntime-gpu"
            )

        onnx_path = Path(onnx_dir)

        if providers is None:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

        # Load all ONNX models
        self.tokenizer_encode = ort.InferenceSession(
            str(onnx_path / "tokenizer_encode.onnx"),
            providers=providers,
        )
        self.tokenizer_decode = ort.InferenceSession(
            str(onnx_path / "tokenizer_decode.onnx"),
            providers=providers,
        )
        self.model_decode_s1 = ort.InferenceSession(
            str(onnx_path / "model_decode_s1.onnx"),
            providers=providers,
        )
        self.model_decode_s2 = ort.InferenceSession(
            str(onnx_path / "model_decode_s2.onnx"),
            providers=providers,
        )

    def encode(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode OHLCV data to token indices.

        Args:
            data: Shape (batch, seq_len, 6) - normalized OHLCV data (float32)

        Returns:
            s1_indices: Shape (batch, seq_len) - primary token indices (int64)
            s2_indices: Shape (batch, seq_len) - secondary token indices (int64)
        """
        result = self.tokenizer_encode.run(
            None,
            {"data": data.astype(np.float32)},
        )
        return result[0], result[1]

    def decode(
        self,
        s1_indices: np.ndarray,
        s2_indices: np.ndarray
    ) -> np.ndarray:
        """
        Decode token indices to OHLCV data.

        Args:
            s1_indices: Shape (batch, seq_len) - primary token indices (int64)
            s2_indices: Shape (batch, seq_len) - secondary token indices (int64)

        Returns:
            reconstructed: Shape (batch, seq_len, 6) - reconstructed OHLCV data
        """
        result = self.tokenizer_decode.run(
            None,
            {
                "s1_indices": s1_indices.astype(np.int64),
                "s2_indices": s2_indices.astype(np.int64),
            },
        )
        return result[0]

    def predict_step(
        self,
        s1_ids: np.ndarray,
        s2_ids: np.ndarray,
        stamp: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict next tokens for one step.

        Args:
            s1_ids: Shape (batch, seq_len) - s1 token indices
            s2_ids: Shape (batch, seq_len) - s2 token indices
            stamp: Shape (batch, seq_len, 5) - temporal features

        Returns:
            s1_logits: Shape (batch, seq_len, vocab_s1) - s1 logits
            s2_logits: Shape (batch, seq_len, vocab_s2) - s2 logits
            context: Shape (batch, seq_len, d_model) - context for reuse
        """
        # Get s1 logits and context
        s1_logits, context = self.model_decode_s1.run(
            None,
            {
                "s1_ids": s1_ids.astype(np.int64),
                "s2_ids": s2_ids.astype(np.int64),
                "stamp": stamp.astype(np.int64),
            },
        )

        # Use argmax for s1 prediction (deterministic)
        s1_pred = np.argmax(s1_logits[:, -1:, :], axis=-1)

        # Get s2 logits conditioned on predicted s1
        s2_logits = self.model_decode_s2.run(
            None,
            {
                "context": context.astype(np.float32),
                "s1_ids": s1_pred.astype(np.int64),
            },
        )[0]

        return s1_logits, s2_logits, context

    def predict_next_tokens(
        self,
        s1_ids: np.ndarray,
        s2_ids: np.ndarray,
        stamp: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict next s1 and s2 tokens using argmax (deterministic).

        Args:
            s1_ids: Shape (batch, seq_len) - s1 token indices
            s2_ids: Shape (batch, seq_len) - s2 token indices
            stamp: Shape (batch, seq_len, 5) - temporal features

        Returns:
            s1_pred: Shape (batch,) - predicted s1 tokens
            s2_pred: Shape (batch,) - predicted s2 tokens
        """
        # Get s1 logits and context
        s1_logits, context = self.model_decode_s1.run(
            None,
            {
                "s1_ids": s1_ids.astype(np.int64),
                "s2_ids": s2_ids.astype(np.int64),
                "stamp": stamp.astype(np.int64),
            },
        )

        # Argmax for s1 (deterministic instead of multinomial)
        s1_pred = np.argmax(s1_logits[:, -1, :], axis=-1)

        # Get s2 logits conditioned on s1
        # Note: s1_pred needs to be expanded for the full sequence
        s1_pred_expanded = np.broadcast_to(
            s1_pred[:, np.newaxis],
            (s1_pred.shape[0], s1_ids.shape[1])
        ).copy()

        s2_logits = self.model_decode_s2.run(
            None,
            {
                "context": context.astype(np.float32),
                "s1_ids": s1_pred_expanded.astype(np.int64),
            },
        )[0]

        # Argmax for s2 (deterministic)
        s2_pred = np.argmax(s2_logits[:, -1, :], axis=-1)

        return s1_pred, s2_pred

    def autoregressive_inference(
        self,
        data: np.ndarray,
        x_stamp: np.ndarray,
        y_stamp: np.ndarray,
        pred_len: int,
        max_context: int = 512,
        clip: float = 5.0,
    ) -> np.ndarray:
        """
        Full autoregressive inference using ONNX models.

        Performs deterministic (argmax) token prediction for forecasting.

        Args:
            data: Shape (batch, seq_len, 6) - normalized input OHLCV data
            x_stamp: Shape (batch, seq_len, 5) - input timestamps
                     (minute, hour, weekday, day, month)
            y_stamp: Shape (batch, pred_len, 5) - future timestamps
            pred_len: Number of steps to predict
            max_context: Maximum context window (default: 512)
            clip: Value to clip input data (default: 5.0)

        Returns:
            predictions: Shape (batch, pred_len, 6) - predicted OHLCV data
        """
        # Clip input data
        data = np.clip(data, -clip, clip)

        batch_size = data.shape[0]
        initial_seq_len = data.shape[1]

        # Encode input
        s1_ids, s2_ids = self.encode(data)

        # Concatenate timestamps
        full_stamp = np.concatenate([x_stamp, y_stamp], axis=1)

        # Initialize buffers for generated tokens
        generated_s1 = np.zeros((batch_size, pred_len), dtype=np.int64)
        generated_s2 = np.zeros((batch_size, pred_len), dtype=np.int64)

        # Rolling buffer for context window
        s1_buffer = np.zeros((batch_size, max_context), dtype=np.int64)
        s2_buffer = np.zeros((batch_size, max_context), dtype=np.int64)

        # Initialize buffer with encoded input
        buffer_len = min(initial_seq_len, max_context)
        if buffer_len > 0:
            start_idx = max(0, initial_seq_len - max_context)
            s1_buffer[:, :buffer_len] = s1_ids[:, start_idx:start_idx + buffer_len]
            s2_buffer[:, :buffer_len] = s2_ids[:, start_idx:start_idx + buffer_len]

        # Autoregressive generation loop
        for i in range(pred_len):
            current_seq_len = initial_seq_len + i
            window_len = min(current_seq_len, max_context)

            # Prepare inputs
            if current_seq_len <= max_context:
                input_s1 = s1_buffer[:, :window_len]
                input_s2 = s2_buffer[:, :window_len]
            else:
                input_s1 = s1_buffer
                input_s2 = s2_buffer

            # Get timestamp context
            context_end = current_seq_len
            context_start = max(0, context_end - max_context)
            current_stamp = full_stamp[:, context_start:context_end, :]

            # Predict next tokens
            next_s1, next_s2 = self.predict_next_tokens(input_s1, input_s2, current_stamp)

            # Store predictions
            generated_s1[:, i] = next_s1
            generated_s2[:, i] = next_s2

            # Update buffer
            if current_seq_len < max_context:
                s1_buffer[:, current_seq_len] = next_s1
                s2_buffer[:, current_seq_len] = next_s2
            else:
                # Roll buffer and append new tokens
                s1_buffer = np.roll(s1_buffer, -1, axis=1)
                s2_buffer = np.roll(s2_buffer, -1, axis=1)
                s1_buffer[:, -1] = next_s1
                s2_buffer[:, -1] = next_s2

        # Decode predictions
        predictions = self.decode(generated_s1, generated_s2)

        return predictions

    def predict(
        self,
        data: np.ndarray,
        x_stamp: np.ndarray,
        y_stamp: np.ndarray,
        pred_len: int,
        max_context: int = 512,
        clip: float = 5.0,
    ) -> np.ndarray:
        """
        Alias for autoregressive_inference.

        Args:
            data: Shape (batch, seq_len, 6) - normalized input OHLCV data
            x_stamp: Shape (batch, seq_len, 5) - input timestamps
            y_stamp: Shape (batch, pred_len, 5) - future timestamps
            pred_len: Number of steps to predict
            max_context: Maximum context window
            clip: Value to clip input data

        Returns:
            predictions: Shape (batch, pred_len, 6) - predicted OHLCV data
        """
        return self.autoregressive_inference(
            data, x_stamp, y_stamp, pred_len, max_context, clip
        )
