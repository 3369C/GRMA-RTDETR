import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange

from ..modules.conv import Conv, autopad
from ..modules.transformer import TransformerEncoderLayer
from .attention import DAttention, HiLo, EfficientAdditiveAttnetion
from .prepbn import RepBN, LinearNorm

ln = nn.LayerNorm
linearnorm = partial(LinearNorm, norm1=ln, norm2=RepBN, step=60000)

__all__ = ['TransformerEncoderLayer_LocalWindowAttention', 'AIFI_LPE', 'TransformerEncoderLayer_DAttention', 'TransformerEncoderLayer_HiLo', 
           'TransformerEncoderLayer_EfficientAdditiveAttnetion', 'AIFI_RepBN', 'TransformerEncoderLayer_AdditiveTokenMixer',
           'TransformerEncoderLayer_MSMHSA']

######################################## TransformerEncoderLayer_LocalWindowAttention start ########################################

class LayerNorm(nn.Module):
    """ LayerNorm that supports two data formats: channels_last (default) or channels_first. 
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with 
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs 
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError 
        self.normalized_shape = (normalized_shape, )
    
    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x

class Conv2d_BN(torch.nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, dilation=1,
                 groups=1, bn_weight_init=1, resolution=-10000):
        super().__init__()
        self.add_module('c', torch.nn.Conv2d(
            a, b, ks, stride, pad, dilation, groups, bias=False))
        self.add_module('bn', torch.nn.BatchNorm2d(b))
        torch.nn.init.constant_(self.bn.weight, bn_weight_init)
        torch.nn.init.constant_(self.bn.bias, 0)

    @torch.no_grad()
    def switch_to_deploy(self):
        c, bn = self._modules.values()
        w = bn.weight / (bn.running_var + bn.eps)**0.5
        w = c.weight * w[:, None, None, None]
        b = bn.bias - bn.running_mean * bn.weight / \
            (bn.running_var + bn.eps)**0.5
        m = torch.nn.Conv2d(w.size(1) * self.c.groups, w.size(
            0), w.shape[2:], stride=self.c.stride, padding=self.c.padding, dilation=self.c.dilation, groups=self.c.groups)
        m.weight.data.copy_(w)
        m.bias.data.copy_(b)
        return m

class CascadedGroupAttention(torch.nn.Module):
    r""" Cascaded Group Attention.

    Args:
        dim (int): Number of input channels.
        key_dim (int): The dimension for query and key.
        num_heads (int): Number of attention heads.
        attn_ratio (int): Multiplier for the query dim for value dimension.
        resolution (int): Input resolution, correspond to the window size.
        kernels (List[int]): The kernel size of the dw conv on query.
    """
    def __init__(self, dim, key_dim, num_heads=4,
                 attn_ratio=4,
                 resolution=14,
                 kernels=[5, 5, 5, 5]):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.d = dim // num_heads
        self.attn_ratio = attn_ratio

        qkvs = []
        dws = []
        for i in range(num_heads):
            qkvs.append(Conv2d_BN(dim // (num_heads), self.key_dim * 2 + self.d, resolution=resolution))
            dws.append(Conv2d_BN(self.key_dim, self.key_dim, kernels[i], 1, kernels[i]//2, groups=self.key_dim, resolution=resolution))
        self.qkvs = torch.nn.ModuleList(qkvs)
        self.dws = torch.nn.ModuleList(dws)
        self.proj = torch.nn.Sequential(torch.nn.ReLU(), Conv2d_BN(
            self.d * num_heads, dim, bn_weight_init=0, resolution=resolution))

        points = list(itertools.product(range(resolution), range(resolution)))
        N = len(points)
        attention_offsets = {}
        idxs = []
        for p1 in points:
            for p2 in points:
                offset = (abs(p1[0] - p2[0]), abs(p1[1] - p2[1]))
                if offset not in attention_offsets:
                    attention_offsets[offset] = len(attention_offsets)
                idxs.append(attention_offsets[offset])
        self.attention_biases = torch.nn.Parameter(
            torch.zeros(num_heads, len(attention_offsets)))
        self.register_buffer('attention_bias_idxs', torch.LongTensor(idxs).view(N, N))

    @torch.no_grad()
    def train(self, mode=True):
        super().train(mode)
        if mode and hasattr(self, 'ab'):
            del self.ab
        else:
            self.ab = self.attention_biases[:, self.attention_bias_idxs]

    def forward(self, x):  # x (B,C,H,W)
        B, C, H, W = x.shape
        trainingab = self.attention_biases[:, self.attention_bias_idxs]
        feats_in = x.chunk(len(self.qkvs), dim=1)
        feats_out = []
        feat = feats_in[0]
        for i, qkv in enumerate(self.qkvs):
            if i > 0: # add the previous output to the input
                feat = feat + feats_in[i]
            feat = qkv(feat)
            q, k, v = feat.view(B, -1, H, W).split([self.key_dim, self.key_dim, self.d], dim=1) # B, C/h, H, W
            q = self.dws[i](q)
            q, k, v = q.flatten(2), k.flatten(2), v.flatten(2) # B, C/h, N
            attn = (
                (q.transpose(-2, -1) @ k) * self.scale
                +
                (trainingab[i] if self.training else self.ab[i])
            )
            attn = attn.softmax(dim=-1) # BNN
            feat = (v @ attn.transpose(-2, -1)).view(B, self.d, H, W) # BCHW
            feats_out.append(feat)
        x = self.proj(torch.cat(feats_out, 1))
        return x


class LocalWindowAttention(torch.nn.Module):
    r""" Local Window Attention.

    Args:
        dim (int): Number of input channels.
        key_dim (int): The dimension for query and key.
        num_heads (int): Number of attention heads.
        attn_ratio (int): Multiplier for the query dim for value dimension.
        resolution (int): Input resolution.
        window_resolution (int): Local window resolution.
        kernels (List[int]): The kernel size of the dw conv on query.
    """
    def __init__(self, dim, key_dim=16, num_heads=4,
                 attn_ratio=4,
                 resolution=14,
                 window_resolution=7,
                 kernels=[5, 5, 5, 5]):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.resolution = resolution
        assert window_resolution > 0, 'window_size must be greater than 0'
        self.window_resolution = window_resolution
        
        self.attn = CascadedGroupAttention(dim, key_dim, num_heads,
                                attn_ratio=attn_ratio, 
                                resolution=window_resolution,
                                kernels=kernels)

    def forward(self, x):
        B, C, H, W = x.shape
               
        if H <= self.window_resolution and W <= self.window_resolution:
            x = self.attn(x)
        else:
            x = x.permute(0, 2, 3, 1)
            pad_b = (self.window_resolution - H %
                     self.window_resolution) % self.window_resolution
            pad_r = (self.window_resolution - W %
                     self.window_resolution) % self.window_resolution
            padding = pad_b > 0 or pad_r > 0

            if padding:
                x = torch.nn.functional.pad(x, (0, 0, 0, pad_r, 0, pad_b))

            pH, pW = H + pad_b, W + pad_r
            nH = pH // self.window_resolution
            nW = pW // self.window_resolution
            # window partition, BHWC -> B(nHh)(nWw)C -> BnHnWhwC -> (BnHnW)hwC -> (BnHnW)Chw
            x = x.view(B, nH, self.window_resolution, nW, self.window_resolution, C).transpose(2, 3).reshape(
                B * nH * nW, self.window_resolution, self.window_resolution, C
            ).permute(0, 3, 1, 2)
            x = self.attn(x)
            # window reverse, (BnHnW)Chw -> (BnHnW)hwC -> BnHnWhwC -> B(nHh)(nWw)C -> BHWC
            x = x.permute(0, 2, 3, 1).view(B, nH, nW, self.window_resolution, self.window_resolution,
                       C).transpose(2, 3).reshape(B, pH, pW, C)

            if padding:
                x = x[:, :H, :W].contiguous()

            x = x.permute(0, 3, 1, 2)

        return x

class TransformerEncoderLayer_LocalWindowAttention(nn.Module):
    """Defines a single layer of the transformer encoder."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
        """Initialize the TransformerEncoderLayer with specified parameters."""
        super().__init__()
        self.local_windows_attention = LocalWindowAttention(c1, num_heads=num_heads)
        # Implementation of Feedforward model
        self.fc1 = nn.Conv2d(c1, cm, 1)
        self.fc2 = nn.Conv2d(cm, c1, 1)

        self.norm1 = LayerNorm(c1)
        self.norm2 = LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act
        self.normalize_before = normalize_before

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Performs forward pass with post-normalization."""
        src2 = self.local_windows_attention(src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = src + self.dropout2(src2)
        return self.norm2(src)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Forward propagates the input through the encoder module."""
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)

######################################## TransformerEncoderLayer_LocalWindowAttention end ########################################

######################################## LearnedPositionalEncoding start ########################################

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_position_embeddings, embedding_dim, seq_length):
        super(LearnedPositionalEncoding, self).__init__()
        self.pe = nn.Embedding(max_position_embeddings, embedding_dim)
        self.seq_length = seq_length

        self.register_buffer(
            "position_ids", torch.arange(self.seq_length).expand((1, -1))
        )

    def forward(self, x, position_ids=None):
        if position_ids is None:
            position_ids = self.position_ids[:, :self.seq_length]  # self.position_ids???????

        position_embeddings = self.pe(position_ids)
        return position_embeddings

class AIFI_LPE(TransformerEncoderLayer):
    """Defines the AIFI transformer layer."""

    def __init__(self, c1, cm=2048, num_heads=8, fmap_size=20 * 20, dropout=0, act=nn.GELU(), normalize_before=False):
        """Initialize the AIFI instance with specified parameters."""
        super().__init__(c1, cm, num_heads, dropout, act, normalize_before)
        self.LPE = LearnedPositionalEncoding(fmap_size, c1, fmap_size)

    def forward(self, x):
        """Forward pass for the AIFI transformer layer."""
        c, h, w = x.shape[1:]
        pos_embed = self.LPE(x)
        # Flatten [B, C, H, W] to [B, HxW, C]
        x = super().forward(x.flatten(2).permute(0, 2, 1), pos=pos_embed.to(device=x.device, dtype=x.dtype))
        return x.permute(0, 2, 1).view([-1, c, h, w]).contiguous()

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.0):
        """Builds 2D sine-cosine position embedding."""
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]

        return torch.cat([torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], 1)[None]


######################################## LearnedPositionalEncoding end ########################################

######################################## TransformerEncoderLayer_DAttention start ########################################

class TransformerEncoderLayer_DAttention(nn.Module):
    """Defines a single layer of the transformer encoder."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
        """Initialize the TransformerEncoderLayer with specified parameters."""
        super().__init__()
        self.DAttention = DAttention(channel=c1, q_size=(20, 20))
        # Implementation of Feedforward model
        self.fc1 = nn.Conv2d(c1, cm, 1)
        self.fc2 = nn.Conv2d(cm, c1, 1)

        self.norm1 = LayerNorm(c1)
        self.norm2 = LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act
        self.normalize_before = normalize_before

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Performs forward pass with post-normalization."""
        src2 = self.DAttention(src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = src + self.dropout2(src2)
        return self.norm2(src)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Forward propagates the input through the encoder module."""
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)

######################################## TransformerEncoderLayer_DAttention end ########################################

######################################## TransformerEncoderLayer_DAttention start ########################################

class TransformerEncoderLayer_HiLo(nn.Module):
    """Defines a single layer of the transformer encoder."""

    # def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
    #     """Initialize the TransformerEncoderLayer with specified parameters."""
    #     super().__init__()
    #     self.HiLo = HiLo(c1)
    #     # Implementation of Feedforward model
    #     self.fc1 = nn.Conv2d(c1, cm, 1)
    #     self.fc2 = nn.Conv2d(cm, c1, 1)
    #
    #     self.norm1 = LayerNorm(c1)
    #     self.norm2 = LayerNorm(c1)
    #     self.dropout = nn.Dropout(dropout)
    #     self.dropout1 = nn.Dropout(dropout)
    #     self.dropout2 = nn.Dropout(dropout)
    #
    #     self.act = act
    #     self.normalize_before = normalize_before
    #
    # def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
    #     """Performs forward pass with post-normalization."""
    #     src2 = self.HiLo(src)
    #     src = src + self.dropout1(src2)
    #     src = self.norm1(src)
    #     src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
    #     src = src + self.dropout2(src2)
    #     return self.norm2(src)
    #
    # def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
    #     """Forward propagates the input through the encoder module."""
    #     return self.forward_post(src, src_mask, src_key_padding_mask, pos)

#*********************************************新***************************************************************#

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0.1, act=nn.GELU(), normalize_before=False):
        super().__init__()
        self.HiLo = self.HiLoModule(c1)
        self.self_attention = nn.MultiheadAttention(embed_dim=c1, num_heads=num_heads, dropout=dropout)
        self.fc1 = nn.Conv2d(c1, cm, 1)
        self.fc2 = nn.Conv2d(cm, c1, 1)

        self.norm1 = nn.LayerNorm(c1)
        self.norm2 = nn.LayerNorm(c1)
        self.norm_attention = nn.LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act
        self.normalize_before = normalize_before

    class HiLoModule(nn.Module):
        def __init__(self, c1):
            super().__init__()
            pass

        def forward(self, x):
            return x

    def forward_with_postnorm(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        # Convert (batch_size, channels, height, width) to (height * width, batch_size, channels)
        batch_size, channels, height, width = src.shape
        src_reshape = src.view(batch_size, channels, -1).permute(2, 0, 1)

        # Apply self-attention
        src2, _ = self.self_attention(src_reshape, src_reshape, src_reshape, attn_mask=src_mask,
                                      key_padding_mask=src_key_padding_mask)
        src2 = self.dropout1(src2)

        # Convert back to (batch_size, channels, height, width)
        src2 = src2.permute(1, 2, 0).view(batch_size, channels, height, width)
        src = src + src2

        # Flatten the spatial dimensions (height and width) before LayerNorm
        src_flattened = src.view(batch_size, channels, -1).permute(0, 2, 1)  # (batch_size, height * width, channels)
        src_flattened = self.norm_attention(src_flattened)
        src = src_flattened.permute(0, 2, 1).view(batch_size, channels, height, width)

        src2 = self.HiLo(src)
        src = src + self.dropout1(src2)

        # Flatten again for LayerNorm
        src_flattened = src.view(batch_size, channels, -1).permute(0, 2, 1)
        src_flattened = self.norm1(src_flattened)
        src = src_flattened.permute(0, 2, 1).view(batch_size, channels, height, width)

        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = src + self.dropout2(src2)

        # Apply norm2 after flattening
        src_flattened = src.view(batch_size, channels, -1).permute(0, 2, 1)
        src_flattened = self.norm2(src_flattened)
        src = src_flattened.permute(0, 2, 1).view(batch_size, channels, height, width)

        return src

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        return self.forward_with_postnorm(src, src_mask, src_key_padding_mask, pos)

#*********************************************新***************************************************************#


######################################## TransformerEncoderLayer_DAttention end ########################################

######################################## TransformerEncoderLayer_EfficientAdditiveAttnetion start ########################################

class TransformerEncoderLayer_EfficientAdditiveAttnetion(nn.Module):
#     """Defines a single layer of the transformer encoder."""
#
#     def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
#         """Initialize the TransformerEncoderLayer with specified parameters."""
#         super().__init__()
#         self.effaddattention = EfficientAdditiveAttnetion(c1)
#         # Implementation of Feedforward model
#         self.fc1 = nn.Conv2d(c1, cm, 1)
#         self.fc2 = nn.Conv2d(cm, c1, 1)
#
#         self.norm1 = LayerNorm(c1)
#         self.norm2 = LayerNorm(c1)
#         self.dropout = nn.Dropout(dropout)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#
#         self.act = act
#         self.normalize_before = normalize_before
#
#     def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
#         """Performs forward pass with post-normalization."""
#         src2 = self.effaddattention(src)
#         src = src + self.dropout1(src2)
#         src = self.norm1(src)
#         src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
#         src = src + self.dropout2(src2)
#         return self.norm2(src)
#
#     def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
#         """Forward propagates the input through the encoder module."""
#         return self.forward_post(src, src_mask, src_key_padding_mask, pos)

#*****************************************新****************************************************************#

# class TransformerEncoderLayer_EfficientAdditiveAttention(nn.Module):
#     """Defines a single layer of the transformer encoder with improvements for complex target detection."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
        """Initialize the TransformerEncoderLayer with specified parameters."""
        super().__init__()
        self.effaddattention = EfficientAdditiveAttention(c1, num_heads=num_heads)  # Multi-head attention
        # Adding dynamic convolution for adaptability to target shape and size variation
        self.dynamic_conv = DynamicConv2d(c1, cm, kernel_sizes=[1, 3, 5], stride=1)  # Multi-scale feature extraction
        self.fc1 = nn.Conv2d(cm, cm, 1)
        self.fc2 = nn.Conv2d(cm, c1, 1)

        self.norm1 = LayerNorm(c1)
        self.norm2 = LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act
        self.normalize_before = normalize_before

        # Add learnable positional encoding
        self.pos_encoding = nn.Parameter(torch.randn(1, c1, 1, 1))  # Learnable positional encoding

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Performs forward pass with post-normalization."""
        # Apply position encoding
        if pos is None:
            pos = self.pos_encoding
        src = src + pos

        # Efficient Additive Attention
        src2 = self.effaddattention(src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # Dynamic convolution for multi-scale feature extraction
        src2 = self.fc2(self.dropout(self.act(self.dynamic_conv(src))))
        src = src + self.dropout2(src2)
        return self.norm2(src)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Forward propagates the input through the encoder module."""
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class DynamicConv2d(nn.Module):
    """动态卷积，用于适应不同目标大小和形状，使用多尺度卷积核。"""

    def __init__(self, in_channels, out_channels, kernel_sizes=[3], stride=1):
        super().__init__()
        # 动态设置padding，确保输出尺寸与输入尺寸一致
        self.convs = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels, kernel_size=k, stride=stride, padding=k // 2)
            for k in kernel_sizes
        ])

    def forward(self, x):
        # 应用多尺度卷积并对结果求和
        out = sum([conv(x) for conv in self.convs])
        return out / len(self.convs)  # 通过卷积核的数量进行归一化


class EfficientAdditiveAttention(nn.Module):
    """An example of an efficient additive attention mechanism (simplified for illustration)."""

    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(embed_dim, num_heads)

    def forward(self, x):
        # Assuming x is in the shape [B, C, H, W], need to reshape for attention
        B, C, H, W = x.shape
        x_reshaped = x.view(B, C, H * W).permute(2, 0, 1)  # Reshape for multi-head attention
        x_out, _ = self.attention(x_reshaped, x_reshaped, x_reshaped)
        x_out = x_out.permute(1, 2, 0).view(B, C, H, W)  # Reshape back to original form
        return x_out


class LayerNorm(nn.Module):
    """A simple LayerNorm for 2D input."""

    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, x):
        # Assuming x is in shape [B, C, H, W], apply layer norm over C
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

#*****************************************新****************************************************************#

######################################## TransformerEncoderLayer_EfficientAdditiveAttnetion end ########################################

######################################## AIFI_RepBN start ########################################

class TransformerEncoderLayer_RepBN(TransformerEncoderLayer):
    def __init__(self, c1, cm=2048, num_heads=8, dropout=0, act=..., normalize_before=False):
        super().__init__(c1, cm, num_heads, dropout, act, normalize_before)
        
        self.norm1 = linearnorm(c1)
        self.norm2 = linearnorm(c1)


class LocalEnhanceConv(nn.Module):
    """局部增强卷积模块，用于捕捉细节特征"""

    def __init__(self, in_channels, kernel_size=3, padding=1):
        super(LocalEnhanceConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, in_channels, kernel_size=1)  # 逐点卷积

    def forward(self, x):
        return F.relu(self.pointwise(self.conv(x)))


class AIFI_RepBN(TransformerEncoderLayer_RepBN):
    """改进后的 AIFI transformer layer with enhanced local features."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0, act=nn.GELU(), normalize_before=False):
        super().__init__(c1, cm, num_heads, dropout, act, normalize_before)

        # 新增局部增强卷积模块
        self.local_enhance = LocalEnhanceConv(c1)  # 用于增强局部信息捕捉
        self.norm_local = nn.BatchNorm2d(c1)  # 增加归一化以稳定局部特征

    def forward(self, x):
        """保持输入输出一致的前向传播，并增强局部特征"""
        # 获取特征的形状信息
        b, c, h, w = x.shape

        # 局部特征增强
        local_x = self.local_enhance(x)
        local_x = self.norm_local(local_x)

        # 与全局特征直接相加融合
        x = x + local_x  # 保持原输入输出的一致性

        # 保持使用原位置嵌入函数
        pos_embed = self.build_2d_sincos_position_embedding(w, h, c).to(x.device, dtype=x.dtype)

        # 使用 Transformer 编码器进行编码
        x = super().forward(x.flatten(2).permute(0, 2, 1), pos=pos_embed)  # 调用父类的 forward 方法
        return x.permute(0, 2, 1).view(b, c, h, w)  # 重新调整输出维度

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.0):
        """保持原始2D正余弦位置嵌入"""
        assert embed_dim % 4 == 0, "Embed dimension must be divisible by 4 for 2D sin-cos position embedding"
        grid_w = torch.arange(w, dtype=torch.float32)
        grid_h = torch.arange(h, dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / (temperature ** omega)

        out_w = grid_w.flatten()[..., None] * omega[None]
        out_h = grid_h.flatten()[..., None] * omega[None]

        return torch.cat([torch.sin(out_w), torch.cos(out_w), torch.sin(out_h), torch.cos(out_h)], 1)[None]


######################################## AIFI_RepBN end ########################################

######################################## TransformerEncoderLayer_AdditiveTokenMixer start ########################################

class SpatialOperation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            nn.BatchNorm2d(dim),
            nn.ReLU(True),
            nn.Conv2d(dim, 1, 1, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.block(x)

class ChannelOperation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(dim, dim, 1, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.block(x)

class AdditiveTokenMixer(nn.Module):
    """
    改变了proj函数的输入，不对q+k卷积，而是对融合之后的结果proj
    """
    def __init__(self, dim=512, attn_bias=False, proj_drop=0.):
        super().__init__()
        self.qkv = nn.Conv2d(dim, 3 * dim, 1, stride=1, padding=0, bias=attn_bias)
        self.oper_q = nn.Sequential(
            SpatialOperation(dim),
            ChannelOperation(dim),
        )
        self.oper_k = nn.Sequential(
            SpatialOperation(dim),
            ChannelOperation(dim),
        )
        self.dwc = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

        self.proj = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=1)
        q = self.oper_q(q)
        k = self.oper_k(k)
        out = self.proj(self.dwc(q + k) * v)
        out = self.proj_drop(out)
        return out

class TransformerEncoderLayer_AdditiveTokenMixer(nn.Module):
    """Defines a single layer of the transformer encoder."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
        """Initialize the TransformerEncoderLayer with specified parameters."""
        super().__init__()
        self.additivetoken = AdditiveTokenMixer(c1)
        # Implementation of Feedforward model
        self.fc1 = nn.Conv2d(c1, cm, 1)
        self.fc2 = nn.Conv2d(cm, c1, 1)

        self.norm1 = LayerNorm(c1)
        self.norm2 = LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act
        self.normalize_before = normalize_before

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Performs forward pass with post-normalization."""
        src2 = self.additivetoken(src)
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        src = src + self.dropout2(src2)
        return self.norm2(src)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Forward propagates the input through the encoder module."""
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)

######################################## TransformerEncoderLayer_AdditiveTokenMixer end ########################################

######################################## TransformerEncoderLayer_AdditiveTokenMixer start ########################################

class MutilScal(nn.Module):
    def __init__(self, dim=512, fc_ratio=4, dilation=[3, 5, 7], pool_ratio=16):
        super(MutilScal, self).__init__()
        self.conv0_1 = Conv(dim, dim//fc_ratio)
        self.conv0_2 = Conv(dim//fc_ratio, dim//fc_ratio, 3, d=dilation[-3], g=dim//fc_ratio)
        self.conv0_3 = Conv(dim//fc_ratio, dim, 1)

        self.conv1_2 = Conv(dim//fc_ratio, dim//fc_ratio, 3, d=dilation[-2], g=dim // fc_ratio)
        self.conv1_3 = Conv(dim//fc_ratio, dim, 1)

        self.conv2_2 = Conv(dim//fc_ratio, dim//fc_ratio, 3, d=dilation[-1], g=dim//fc_ratio)
        self.conv2_3 = Conv(dim//fc_ratio, dim, 1)

        self.conv3 = Conv(dim, dim, 1)

        self.Avg = nn.AdaptiveAvgPool2d(pool_ratio)

    def forward(self, x):
        u = x.clone()

        attn0_1 = self.conv0_1(x)
        attn0_2 = self.conv0_2(attn0_1)
        attn0_3 = self.conv0_3(attn0_2)

        attn1_2 = self.conv1_2(attn0_1)
        attn1_3 = self.conv1_3(attn1_2)

        attn2_2 = self.conv2_2(attn0_1)
        attn2_3 = self.conv2_3(attn2_2)

        attn = attn0_3 + attn1_3 + attn2_3
        attn = self.conv3(attn)
        attn = attn * u

        pool = self.Avg(attn)

        return pool

class Mutilscal_MHSA(nn.Module):
    def __init__(self, dim, num_heads=8, atten_drop = 0., proj_drop = 0., dilation = [3, 5, 7], fc_ratio=4, pool_ratio=16):
        super(Mutilscal_MHSA, self).__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.atten_drop = nn.Dropout(atten_drop)
        self.proj_drop = nn.Dropout(proj_drop)

        self.MSC = MutilScal(dim=dim, fc_ratio=fc_ratio, dilation=dilation, pool_ratio=pool_ratio)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels=dim, out_channels=dim//fc_ratio, kernel_size=1),
            nn.ReLU6(),
            nn.Conv2d(in_channels=dim//fc_ratio, out_channels=dim, kernel_size=1),
            nn.Sigmoid()
        )
        self.kv = Conv(dim, 2 * dim, 1)

    def forward(self, x):
        u = x.clone()
        B, C, H, W = x.shape
        kv = self.MSC(x)
        kv = self.kv(kv)

        B1, C1, H1, W1 = kv.shape

        q = rearrange(x, 'b (h d) (hh) (ww) -> (b) h (hh ww) d', h=self.num_heads,
                      d=C // self.num_heads, hh=H, ww=W)
        k, v = rearrange(kv, 'b (kv h d) (hh) (ww) -> kv (b) h (hh ww) d', h=self.num_heads,
                         d=C // self.num_heads, hh=H1, ww=W1, kv=2)

        dots = (q @ k.transpose(-2, -1)) * self.scale
        attn = dots.softmax(dim=-1)
        attn = self.atten_drop(attn)
        attn = attn @ v

        attn = rearrange(attn, '(b) h (hh ww) d -> b (h d) (hh) (ww)', h=self.num_heads,
                         d=C // self.num_heads, hh=H, ww=W)
        c_attn = self.avgpool(x)
        c_attn = self.fc(c_attn)
        c_attn = c_attn * u
        return attn + c_attn

# class TransformerEncoderLayer_MSMHSA(nn.Module):
#     """Defines a single layer of the transformer encoder."""
#
#     def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
#         """Initialize the TransformerEncoderLayer with specified parameters."""
#         super().__init__()
#         self.additivetoken = Mutilscal_MHSA(c1)
#         # Implementation of Feedforward model
#         self.fc1 = nn.Conv2d(c1, cm, 1)
#         self.fc2 = nn.Conv2d(cm, c1, 1)
#
#         self.norm1 = LayerNorm(c1)
#         self.norm2 = LayerNorm(c1)
#         self.dropout = nn.Dropout(dropout)
#         self.dropout1 = nn.Dropout(dropout)
#         self.dropout2 = nn.Dropout(dropout)
#
#         self.act = act
#         self.normalize_before = normalize_before
#
#     def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
#         """Performs forward pass with post-normalization."""
#         src2 = self.additivetoken(src)
#         src = src + self.dropout1(src2)
#         src = self.norm1(src)
#         src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
#         src = src + self.dropout2(src2)
#         return self.norm2(src)
#
#     def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
#         """Forward propagates the input through the encoder module."""
#         return self.forward_post(src, src_mask, src_key_padding_mask, pos)

#******************************************新*************************************************#

class GlobalContextModule(nn.Module):
    """Captures global context by aggregating spatial information."""

    def __init__(self, in_channels):
        super(GlobalContextModule, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // 4, 1, bias=False)
        self.fc2 = nn.Conv2d(in_channels // 4, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        context = self.pool(x)
        context = self.fc1(context)
        context = self.fc2(context)
        return x * self.sigmoid(context)


class AdaptiveFeatureEnhancement(nn.Module):
    """Enhances features adaptively based on channel importance."""

    def __init__(self, in_channels, reduction=4):
        super(AdaptiveFeatureEnhancement, self).__init__()
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False)
        self.fc2 = nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attention = torch.mean(x, dim=(2, 3), keepdim=True)  # Global average pooling (channel-wise)
        attention = self.fc1(attention)
        attention = self.fc2(attention)
        return x * self.sigmoid(attention)  # Feature re-weighting


class TransformerEncoderLayer_MSMHSA(nn.Module):
    """Defines a single layer of the transformer encoder with improvements for object detection."""

    def __init__(self, c1, cm=2048, num_heads=8, dropout=0.0, act=nn.GELU(), normalize_before=False):
        """Initialize the TransformerEncoderLayer with specified parameters."""
        super().__init__()
        self.additivetoken = Mutilscal_MHSA(c1)
        self.global_context = GlobalContextModule(c1)  # New global context module
        self.feature_enhancement = AdaptiveFeatureEnhancement(c1)  # New feature enhancement module

        # Implementation of Feedforward model
        self.fc1 = nn.Conv2d(c1, cm, 1)
        self.fc2 = nn.Conv2d(cm, c1, 1)

        self.norm1 = LayerNorm(c1)
        self.norm2 = LayerNorm(c1)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.act = act
        self.normalize_before = normalize_before

    def forward_post(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Performs forward pass with post-normalization."""
        # Multi-scale attention
        src2 = self.additivetoken(src)

        # Global context aggregation
        src2 = self.global_context(src2)

        # Add and normalize
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # Feedforward
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))

        # Feature enhancement
        src2 = self.feature_enhancement(src2)

        # Add and normalize
        src = src + self.dropout2(src2)
        return self.norm2(src)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        """Forward propagates the input through the encoder module."""
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)

#****************************************新************************************************#

######################################## TransformerEncoderLayer_AdditiveTokenMixer end ########################################