"""SignSeek pose encoder (inference).

Architecture:
- RTMPose keypoints split into four articulators: face (18), body (9), and the
  left and right hands (21 each)
- Articulator-specific encoders: adaptive graph convolution + temporal
  convolution + squeeze-and-excitation, then per-frame joint aggregation
- One hand encoder shared by both hands (the right hand is mirrored along x)
- Conformer temporal fusion with attentive pooling
- A projection head producing the final embedding
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Squeeze-and-Excitation Block
# =============================================================================
class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation block for channel-wise recalibration.
    Reference: Hu et al., "Squeeze-and-Excitation Networks" (CVPR 2018)
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, N) - batch, channels, positions
        Returns:
            Recalibrated features of same shape
        """
        b, c, _ = x.shape
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1)
        return x * y


# =============================================================================
# Adaptive Graph Convolution
# =============================================================================
class AdaptiveGraphConv(nn.Module):
    """
    Adaptive graph convolution with a fully learned adjacency.
    Reference: Shi et al., "Two-Stream Adaptive Graph Convolutional Networks" (CVPR 2019)
    """
    def __init__(self, in_channels: int, out_channels: int, num_joints: int,
                 num_subsets: int = 3):
        super().__init__()
        self.num_subsets = num_subsets
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Learnable adjacency matrices
        self.PA = nn.Parameter(torch.zeros(num_subsets, num_joints, num_joints))
        nn.init.uniform_(self.PA, -1e-6, 1e-6)
        self.A_alpha = nn.Parameter(torch.zeros(num_subsets, num_joints, num_joints))
        self.A_beta = nn.Parameter(torch.zeros(num_subsets, num_joints, num_joints))

        # Convolutions for each subset
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            for _ in range(num_subsets)
        ])

        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # Residual connection
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, N) - batch, channels, num_joints
        Returns:
            Graph convolved features (B, C_out, N)
        """
        res = self.residual(x)

        A = self.PA + self.A_alpha + self.A_beta   # (K, N, N)
        A = F.softmax(A, dim=-1)

        z = torch.einsum('bcn,knm->kbcm', x, A)    # (K, B, C, N)
        out = sum(self.convs[k](z[k]) for k in range(self.num_subsets))

        out = self.bn(out)
        out = self.relu(out + res)
        return out


# =============================================================================
# AGCN Block (Graph Conv + Temporal Conv + SE)
# =============================================================================
class AGCNBlock(nn.Module):
    """
    Spatial graph convolution over joints, temporal convolution over frames,
    and SE channel recalibration. Operates on (B, C, F, J).
    """
    def __init__(self, in_channels: int, out_channels: int, num_joints: int,
                 temporal_kernel_size: int = 7, se_reduction: int = 16):
        super().__init__()
        self.gcn = AdaptiveGraphConv(in_channels, out_channels, num_joints)

        temporal_padding = (temporal_kernel_size - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, kernel_size=temporal_kernel_size,
                      padding=temporal_padding),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.se = SEBlock(out_channels, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, F, J) - batch, channels, frames, joints
        Returns:
            (B, C_out, F, J)
        """
        B, C, F, J = x.shape

        # Spatial GCN, per frame: (B*F, C, J)
        x = x.permute(0, 2, 1, 3).reshape(B * F, C, J)
        x = self.gcn(x)
        C_out = x.shape[1]
        x = x.reshape(B, F, C_out, J).permute(0, 2, 1, 3)

        # Temporal conv, per joint: (B*J, C_out, F)
        x = x.permute(0, 3, 1, 2).reshape(B * J, C_out, F)
        x = self.tcn(x)
        x = x.reshape(B, J, C_out, F).permute(0, 2, 3, 1)

        # SE over (B, C_out, F*J)
        x = x.reshape(B, C_out, F * J)
        x = self.se(x)
        return x.reshape(B, C_out, F, J)


# =============================================================================
# Articulator Encoder
# =============================================================================
class ArticulatorEncoder(nn.Module):
    """
    Encoder for one articulator (face, body, or hand).

    - Linear projection to C_in channels
    - 4 AGCN blocks with channel scaling [2, 1, 1.5, 2] (final C = 6 * C_in)
    - Per-frame joint aggregation via a linear projection
    """
    def __init__(self, num_joints: int, input_dim: int = 3, c_in: int = 64,
                 temporal_kernel_size: int = 7, se_reduction: int = 16):
        super().__init__()
        self.num_joints = num_joints
        self.c_in = c_in
        self.channel_dims = [c_in, 2 * c_in, 2 * c_in, 3 * c_in, 6 * c_in]

        self.input_proj = nn.Linear(input_dim, c_in)

        self.agcn_layers = nn.ModuleList([
            AGCNBlock(self.channel_dims[i], self.channel_dims[i + 1], num_joints,
                      temporal_kernel_size, se_reduction)
            for i in range(4)
        ])

        final_c = self.channel_dims[-1]
        self.joint_aggregation = nn.Linear(num_joints * final_c, final_c)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: (B, F, J, D) - batch, frames, joints, coordinates
            frame_mask: (B, F) bool, True = valid frame
        Returns:
            features: (B, F, C) where C = 6 * C_in
        """
        B, F, _, _ = x.shape

        x = self.input_proj(x)          # (B, F, J, C_in)
        x = x.permute(0, 3, 1, 2)       # (B, C_in, F, J)

        # Zero padded frames: the projection bias makes all-zero padded
        # keypoints non-zero otherwise.
        if frame_mask is not None:
            x = x * frame_mask.unsqueeze(1).unsqueeze(-1).to(x.dtype)

        for layer in self.agcn_layers:
            x = layer(x)

        x = x.permute(0, 2, 3, 1)       # (B, F, J, C)
        x = x.reshape(B, F, -1)         # (B, F, J*C)
        return self.joint_aggregation(x)


# =============================================================================
# Conformer Components
# =============================================================================
class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class ConvolutionModule(nn.Module):
    """Conformer convolution module."""
    def __init__(self, d_model: int, kernel_size: int = 31, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2, groups=d_model
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:    (B, T, C)
            mask: (B, T) bool, True = valid frame
        Returns:
            (B, T, C)
        """
        x = self.layer_norm(x)
        x = x.transpose(1, 2)  # (B, C, T)
        x = self.pointwise_conv1(x)
        x = self.glu(x)
        # Zero padded positions around the depthwise conv so they do not mix
        # into valid boundary frames.
        if mask is not None:
            x = x * mask.unsqueeze(1).to(x.dtype)
        x = self.depthwise_conv(x)
        if mask is not None:
            x = x * mask.unsqueeze(1).to(x.dtype)
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)
        x = self.dropout(x)
        return x.transpose(1, 2)  # (B, T, C)


class FeedForwardModule(nn.Module):
    """Conformer feed-forward module."""
    def __init__(self, d_model: int, expansion_factor: int = 4, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_model * expansion_factor)
        self.activation = nn.SiLU()
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_model * expansion_factor, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        return self.dropout2(x)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self attention module."""
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x_norm = self.layer_norm(x)
        # key_padding_mask: True = position to ignore, so invert the validity mask
        key_padding_mask = ~mask if mask is not None else None
        attn_out, attn_weights = self.attention(
            x_norm, x_norm, x_norm,
            key_padding_mask=key_padding_mask,
            need_weights=True
        )
        return self.dropout(attn_out), attn_weights


class ConformerBlock(nn.Module):
    """Single Conformer block: FFN -> MHSA -> Conv -> FFN."""
    def __init__(self, d_model: int, num_heads: int = 8, conv_kernel_size: int = 5,
                 ff_expansion: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ffn1 = FeedForwardModule(d_model, ff_expansion, dropout)
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = FeedForwardModule(d_model, ff_expansion, dropout)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        x = x + 0.5 * self.ffn1(x)
        attn_out, attn_weights = self.mhsa(x, mask=mask)
        x = x + attn_out
        # Re-zero padded positions before the depthwise conv
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        x = x + self.conv(x, mask=mask)
        x = x + 0.5 * self.ffn2(x)
        x = self.layer_norm(x)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)
        return x, attn_weights


class AttentivePooling(nn.Module):
    """
    Averages the attention maps of all Conformer blocks, uses them to re-weight
    the final block output, then takes a masked temporal mean.
    """
    def forward(self, x: torch.Tensor, attention_maps: list,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:              (B, T, C) - output of the final Conformer block
            attention_maps: list of (B, T, T) attention weights, one per block
            mask:           (B, T) bool, True = valid frame
        Returns:
            pooled: (B, C)
        """
        mean_attn = torch.stack(attention_maps, dim=0).mean(dim=0)  # (B, T, T)
        if mask is not None:
            # Drop padded keys and re-normalise each row over valid frames
            mean_attn = mean_attn * mask.unsqueeze(1).to(mean_attn.dtype)
            mean_attn = mean_attn / mean_attn.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        weighted = torch.bmm(mean_attn, x)  # (B, T, C)

        if mask is not None:
            valid = mask.unsqueeze(-1).to(weighted.dtype)
            return (weighted * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return weighted.mean(dim=1)


class Conformer(nn.Module):
    """Conformer encoder with attentive pooling."""
    def __init__(self, d_model: int, num_blocks: int = 2, num_heads: int = 8,
                 conv_kernel_size: int = 5, ff_expansion: int = 2, dropout: float = 0.1):
        super().__init__()
        self.pos_encoding = PositionalEncoding(d_model, dropout=dropout)
        self.blocks = nn.ModuleList([
            ConformerBlock(d_model, num_heads, conv_kernel_size, ff_expansion, dropout)
            for _ in range(num_blocks)
        ])
        self.attentive_pool = AttentivePooling()

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x:    (B, F, C)
            mask: (B, F) bool, True = valid frame
        Returns:
            pooled: (B, C)
        """
        x = self.pos_encoding(x)
        if mask is not None:
            x = x * mask.unsqueeze(-1).to(x.dtype)

        attention_maps = []
        for block in self.blocks:
            x, attn = block(x, mask=mask)
            attention_maps.append(attn)

        return self.attentive_pool(x, attention_maps, mask=mask)


# =============================================================================
# Pose Backbone
# =============================================================================
class PoseBackbone(nn.Module):
    """
    Articulatory graph encoders + Conformer temporal fusion.

    Input keypoints (RTMPose, 2D + confidence, so D=3):
        'face_all': (B, F, 18, 3)
        'body':     (B, F, 9, 3)
        'left':     (B, F, 21, 3)
        'right':    (B, F, 21, 3)
    """

    ARTICULATORS = ('face', 'body', 'left_hand', 'right_hand')

    def __init__(
        self,
        num_face_joints: int = 18,
        num_body_joints: int = 9,
        num_hand_joints: int = 21,
        input_dim: int = 3,
        c_in: int = 64,
        c_out: int = 256,
        feature_dim: int = 128,
        num_conformer_blocks: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.feature_dim = 6 * c_in  # per-articulator channels after the AGCN stack

        self.face_encoder = ArticulatorEncoder(num_face_joints, input_dim, c_in)
        self.body_encoder = ArticulatorEncoder(num_body_joints, input_dim, c_in)
        # Shared by both hands; the right hand is mirrored first
        self.hand_encoder = ArticulatorEncoder(num_hand_joints, input_dim, c_in)

        self.feature_proj = nn.Linear(len(self.ARTICULATORS) * self.feature_dim, c_out)

        self.conformer = Conformer(
            d_model=c_out,
            num_blocks=num_conformer_blocks,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Projection head. build_encoder() wraps this into
        # Sequential(Linear, GELU, fc) to match the released weights.
        self.fc = nn.Linear(c_out, feature_dim)

    @staticmethod
    def flip_right_hand(hand_keypoints: torch.Tensor) -> torch.Tensor:
        """Mirror the right hand along x so it matches the left-hand layout."""
        flipped = hand_keypoints.clone()
        flipped[..., 0] = -flipped[..., 0]
        return flipped

    def forward(self, keypoints: dict, mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            keypoints: dict with 'face_all', 'body', 'left', 'right' (see class docstring)
            mask:      (B, F) bool, True = valid (non-padded) frame
        Returns:
            embedding: (B, feature_dim)
        """
        features = [
            self.face_encoder(keypoints['face_all'], frame_mask=mask),
            self.body_encoder(keypoints['body'], frame_mask=mask),
            self.hand_encoder(keypoints['left'], frame_mask=mask),
            self.hand_encoder(self.flip_right_hand(keypoints['right']), frame_mask=mask),
        ]
        concat = torch.cat(features, dim=-1)  # (B, F, 4*C)

        projected = self.feature_proj(concat.to(self.feature_proj.weight.dtype))
        pooled = self.conformer(projected, mask=mask)
        return self.fc(pooled)
