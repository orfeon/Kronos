"""
ONNX-compatible wrapper classes for Kronos models.

These wrappers convert the Kronos tokenizer and model into ONNX-exportable modules
by handling incompatible operations (einops, multinomial, dynamic caching).
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenizerEncodeWrapper(nn.Module):
    """
    ONNX-exportable wrapper for KronosTokenizer.encode() with half=True.

    Converts normalized OHLCV data to hierarchical token indices (s1, s2).
    """

    def __init__(self, tokenizer):
        """
        Args:
            tokenizer: KronosTokenizer instance
        """
        super().__init__()
        self.embed = tokenizer.embed
        self.encoder = tokenizer.encoder
        self.quant_embed = tokenizer.quant_embed
        self.s1_bits = tokenizer.s1_bits
        self.s2_bits = tokenizer.s2_bits
        self.codebook_dim = tokenizer.codebook_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input data to token indices.

        Args:
            x: Input tensor of shape (batch, seq_len, 6) - normalized OHLCV data

        Returns:
            s1_indices: Shape (batch, seq_len) - primary token indices
            s2_indices: Shape (batch, seq_len) - secondary token indices
        """
        z = self.embed(x)

        for layer in self.encoder:
            z = layer(z)

        z = self.quant_embed(z)

        # Normalize (from BSQuantizer)
        z = F.normalize(z, dim=-1)

        # Quantize: straight-through estimator
        quantized = torch.where(
            z > 0,
            torch.ones_like(z),
            -torch.ones_like(z)
        )

        # Scale (from BSQuantizer with l2_norm=True)
        q_scale = 1.0 / (self.codebook_dim ** 0.5)
        quantized = quantized * q_scale

        # Split into s1 and s2 parts
        # Note: quantized is already scaled, but for indices we need unscaled bits
        q_unscaled = torch.where(z > 0, torch.ones_like(z), -torch.ones_like(z))
        q_pre = q_unscaled[:, :, :self.s1_bits]
        q_post = q_unscaled[:, :, self.s1_bits:]

        # Convert bits to indices (inline bits_to_indices)
        indices_pre = 2 ** torch.arange(0, self.s1_bits, device=x.device, dtype=torch.long)
        indices_post = 2 ** torch.arange(0, self.s2_bits, device=x.device, dtype=torch.long)

        s1_indices = ((q_pre >= 0).long() * indices_pre).sum(-1)
        s2_indices = ((q_post >= 0).long() * indices_post).sum(-1)

        return s1_indices, s2_indices


class TokenizerDecodeWrapper(nn.Module):
    """
    ONNX-exportable wrapper for KronosTokenizer.decode() with half=True.

    Converts token indices back to OHLCV data.
    """

    def __init__(self, tokenizer):
        """
        Args:
            tokenizer: KronosTokenizer instance
        """
        super().__init__()
        self.post_quant_embed = tokenizer.post_quant_embed
        self.decoder = tokenizer.decoder
        self.head = tokenizer.head
        self.s1_bits = tokenizer.s1_bits
        self.s2_bits = tokenizer.s2_bits
        self.codebook_dim = tokenizer.codebook_dim

    def forward(self, s1_indices: torch.Tensor, s2_indices: torch.Tensor) -> torch.Tensor:
        """
        Decode token indices to OHLCV data.

        Args:
            s1_indices: Shape (batch, seq_len) - primary token indices (int64)
            s2_indices: Shape (batch, seq_len) - secondary token indices (int64)

        Returns:
            reconstructed: Shape (batch, seq_len, 6) - reconstructed OHLCV data
        """
        # Convert indices to bits using arithmetic operations (ONNX compatible)
        # Instead of bitwise: (index & (2^i)) != 0
        # Use arithmetic: ((index // (2^i)) % 2) == 1
        divisors1 = 2 ** torch.arange(self.s1_bits, device=s1_indices.device, dtype=torch.long)
        divisors2 = 2 ** torch.arange(self.s2_bits, device=s2_indices.device, dtype=torch.long)

        # Extract bits using floor division and modulo
        # s1_indices: (batch, seq_len) -> (batch, seq_len, s1_bits)
        x1 = (torch.div(s1_indices.unsqueeze(-1), divisors1, rounding_mode='floor') % 2) == 1
        x2 = (torch.div(s2_indices.unsqueeze(-1), divisors2, rounding_mode='floor') % 2) == 1

        # Concatenate and convert to bipolar (-1, 1)
        x = torch.cat([x1, x2], dim=-1).float() * 2 - 1

        # Scale
        q_scale = 1.0 / (self.codebook_dim ** 0.5)
        quantized = x * q_scale

        # Decode
        z = self.post_quant_embed(quantized)
        for layer in self.decoder:
            z = layer(z)
        z = self.head(z)

        return z


class KronosDecodeS1Wrapper(nn.Module):
    """
    ONNX-exportable wrapper for Kronos.decode_s1().

    Predicts s1 token logits from input token sequences.
    """

    def __init__(self, model, max_seq_len: int = 512):
        """
        Args:
            model: Kronos model instance
            max_seq_len: Maximum sequence length for pre-computed RoPE embeddings
        """
        super().__init__()
        self.embedding = model.embedding
        self.time_emb = model.time_emb
        self.transformer = model.transformer
        self.norm = model.norm
        self.head = model.head
        self.d_model = model.d_model
        self.max_seq_len = max_seq_len

    def forward(
        self,
        s1_ids: torch.Tensor,
        s2_ids: torch.Tensor,
        stamp: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode s1 tokens and return logits with context.

        Args:
            s1_ids: Shape (batch, seq_len) - s1 token indices (int64)
            s2_ids: Shape (batch, seq_len) - s2 token indices (int64)
            stamp: Shape (batch, seq_len, 5) - temporal features (minute, hour, weekday, day, month)

        Returns:
            s1_logits: Shape (batch, seq_len, vocab_s1) - logits for s1 predictions
            context: Shape (batch, seq_len, d_model) - context for s2 decoding
        """
        # Get embeddings
        x = self.embedding([s1_ids, s2_ids])

        # Add temporal embedding
        time_embedding = self.time_emb(stamp)
        x = x + time_embedding

        # Note: token_drop is skipped in eval mode (dropout=0)

        # Transformer layers
        for layer in self.transformer:
            x = layer(x, key_padding_mask=None)

        # Normalize
        x = self.norm(x)

        # Get s1 logits
        s1_logits = self.head(x)

        return s1_logits, x


class KronosDecodeS2Wrapper(nn.Module):
    """
    ONNX-exportable wrapper for Kronos.decode_s2().

    Predicts s2 token logits conditioned on s1 tokens and context.
    """

    def __init__(self, model):
        """
        Args:
            model: Kronos model instance
        """
        super().__init__()
        self.emb_s1 = model.embedding.emb_s1
        self.d_model = model.d_model
        self.dep_layer = model.dep_layer
        self.head = model.head

    def forward(
        self,
        context: torch.Tensor,
        s1_ids: torch.Tensor
    ) -> torch.Tensor:
        """
        Decode s2 tokens conditioned on context and s1 predictions.

        Args:
            context: Shape (batch, seq_len, d_model) - context from decode_s1
            s1_ids: Shape (batch, seq_len) - predicted s1 token indices (int64)

        Returns:
            s2_logits: Shape (batch, seq_len, vocab_s2) - logits for s2 predictions
        """
        # Get s1 embeddings (no scaling in decode_s2)
        sibling_embed = self.emb_s1(s1_ids)

        # Apply dependency-aware layer
        x2 = self.dep_layer(context, sibling_embed, key_padding_mask=None)

        # Get s2 logits
        s2_logits = self.head.cond_forward(x2)

        return s2_logits
