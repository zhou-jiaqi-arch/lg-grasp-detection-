"""
LG-GraspNet: Language-Guided Multi-Scale Grasp Network with
Dual-Path Cross-Modal Conditioning (DCMC).

Supports three ablation variants:
  - 'baseline': Single-scale CLIP ViT features + broadcast text concatenation
  - 'film_ms':  Multi-scale CLIP ViT features (layers 4, 8, 12) + Global FiLM modulation
  - 'full':     Multi-scale CLIP ViT features + DCMC (Global FiLM + Token-Level Spatial Cross-Attention)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel


class ResUpBlock(nn.Module):
    """Residual upsampling block for dense grasp map decoding."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.gelu(out + self.shortcut(x))


class GlobalFiLM(nn.Module):
    """Global Feature-wise Linear Modulation conditioned on sentence-level text embedding."""

    def __init__(self, text_dim: int, feat_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(text_dim, feat_dim * 2),
            nn.GELU(),
            nn.Linear(feat_dim * 2, feat_dim * 2),
        )

    def forward(self, feat: torch.Tensor, text_pooled: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H, W), text_pooled: (B, D_t)
        gamma_beta = self.mlp(text_pooled)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return feat * (1.0 + gamma) + beta


class TokenCrossAttention(nn.Module):
    """
    Token-Level Spatial Cross-Attention:
    Visual spatial tokens (Q) attend to word-level text tokens (K, V)
    to ground part-specific grasping cues (e.g., 'handle', 'neck', 'rim').
    """

    def __init__(self, vis_dim: int, text_dim: int, attn_dim: int = 256, num_heads: int = 8):
        super().__init__()
        self.q_proj = nn.Linear(vis_dim, attn_dim)
        self.k_proj = nn.Linear(text_dim, attn_dim)
        self.v_proj = nn.Linear(text_dim, attn_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=attn_dim, num_heads=num_heads, dropout=0.1, batch_first=True
        )
        self.out_proj = nn.Linear(attn_dim, vis_dim)
        self.norm1 = nn.LayerNorm(vis_dim)
        self.norm2 = nn.LayerNorm(vis_dim)
        self.ffn = nn.Sequential(
            nn.Linear(vis_dim, vis_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(vis_dim * 2, vis_dim),
        )

    def forward(
        self,
        feat: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
    ):
        # feat: (B, C, H, W) -> (B, H*W, C)
        B, C, H, W = feat.shape
        x = feat.flatten(2).transpose(1, 2)
        x_norm = self.norm1(x)

        q = self.q_proj(x_norm)
        k = self.k_proj(text_tokens)
        v = self.v_proj(text_tokens)

        # key_padding_mask: True where token is padding
        key_padding_mask = (text_mask == 0)
        attn_out, attn_weights = self.attn(
            q, k, v, key_padding_mask=key_padding_mask, need_weights=True
        )
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))

        out_feat = x.transpose(1, 2).reshape(B, C, H, W)
        return out_feat, attn_weights


class LGGraspNet(nn.Module):
    """
    Language-Guided Multi-Scale Grasp Network.
    Outputs 5 dense maps at 224x224: (q_logits, cos2t, sin2t, w, h).
    """

    def __init__(
        self,
        clip_name: str = "openai/clip-vit-base-patch16",
        variant: str = "full",
        feat_dim: int = 256,
        unfreeze_vision_layers: int = 2,
    ):
        super().__init__()
        assert variant in ("vision_only", "baseline", "film_ms", "full")
        self.variant = variant
        self.clip = CLIPModel.from_pretrained(clip_name)

        # Freeze CLIP parameters by default
        for p in self.clip.parameters():
            p.requires_grad = False

        # Optionally unfreeze last K vision transformer blocks for domain adaptation
        if unfreeze_vision_layers > 0:
            vision_layers = self.clip.vision_model.encoder.layers
            for layer in vision_layers[-unfreeze_vision_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.clip.vision_model.post_layernorm.parameters():
                p.requires_grad = True

        vis_dim = self.clip.vision_model.config.hidden_size  # 768 for ViT-B/16
        text_dim = self.clip.text_model.config.hidden_size   # 512 for ViT-B/16

        if variant == "vision_only":
            self.vis_proj = nn.Sequential(
                nn.Conv2d(vis_dim, feat_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(feat_dim),
                nn.GELU(),
            )
        elif variant == "baseline":
            self.vis_proj = nn.Sequential(
                nn.Conv2d(vis_dim, feat_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(feat_dim),
                nn.GELU(),
            )
            self.text_proj = nn.Linear(text_dim, feat_dim)
            self.fuse_conv = nn.Sequential(
                nn.Conv2d(feat_dim * 2, feat_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(feat_dim),
                nn.GELU(),
            )
        else:
            # Multi-scale projection from ViT layers 4, 8, 12
            self.ms_proj = nn.Sequential(
                nn.Conv2d(vis_dim * 3, feat_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(feat_dim),
                nn.GELU(),
                nn.Conv2d(feat_dim, feat_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(feat_dim),
                nn.GELU(),
            )
            self.global_film = GlobalFiLM(text_dim, feat_dim)
            if variant == "full":
                self.token_cross_attn = TokenCrossAttention(
                    vis_dim=feat_dim, text_dim=text_dim, attn_dim=feat_dim, num_heads=8
                )
                self.gate = nn.Parameter(torch.tensor(0.5))

        # 14x14 -> 28x28 -> 56x56 -> 112x112 -> 224x224
        self.decoder = nn.Sequential(
            ResUpBlock(feat_dim, 192),
            ResUpBlock(192, 128),
            ResUpBlock(128, 64),
            ResUpBlock(64, 32),
        )
        self.head_q = nn.Conv2d(32, 1, kernel_size=1)
        self.head_cos = nn.Conv2d(32, 1, kernel_size=1)
        self.head_sin = nn.Conv2d(32, 1, kernel_size=1)
        self.head_w = nn.Conv2d(32, 1, kernel_size=1)
        self.head_h = nn.Conv2d(32, 1, kernel_size=1)

    def _tokens_to_2d(self, tokens: torch.Tensor) -> torch.Tensor:
        # Remove CLS token: (B, 1+H*W, C) -> (B, C, H, W)
        patch_tokens = tokens[:, 1:, :]
        B, N, C = patch_tokens.shape
        S = int(N ** 0.5)
        return patch_tokens.transpose(1, 2).reshape(B, C, S, S)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_attn: bool = False,
    ):
        vis_out = self.clip.vision_model(
            pixel_values=pixel_values, output_hidden_states=True
        )

        attn_weights = None
        if self.variant == "vision_only":
            f_last = self._tokens_to_2d(vis_out.last_hidden_state)
            fused = self.vis_proj(f_last)
        else:
            text_out = self.clip.text_model(
                input_ids=input_ids, attention_mask=attention_mask
            )
            text_tokens = text_out.last_hidden_state          # (B, L, 512)
            text_pooled = text_out.pooler_output              # (B, 512)

            if self.variant == "baseline":
                f_last = self._tokens_to_2d(vis_out.last_hidden_state)
                f_vis = self.vis_proj(f_last)
                t_vec = self.text_proj(text_pooled).unsqueeze(-1).unsqueeze(-1)
                t_map = t_vec.expand(-1, -1, f_vis.shape[2], f_vis.shape[3])
                fused = self.fuse_conv(torch.cat([f_vis, t_map], dim=1))
            else:
                hs = vis_out.hidden_states
                f4 = self._tokens_to_2d(hs[4])
                f8 = self._tokens_to_2d(hs[8])
                f12 = self._tokens_to_2d(hs[12])
                f_vis = self.ms_proj(torch.cat([f4, f8, f12], dim=1))
                f_film = self.global_film(f_vis, text_pooled)

                if self.variant == "film_ms":
                    fused = f_film
                else:
                    f_attn, attn_weights = self.token_cross_attn(
                        f_film, text_tokens, attention_mask
                    )
                    fused = f_film + torch.sigmoid(self.gate) * (f_attn - f_film)

        dec = self.decoder(fused)
        out = {
            "q_logits": self.head_q(dec),
            "cos": torch.tanh(self.head_cos(dec)),
            "sin": torch.tanh(self.head_sin(dec)),
            "w": torch.sigmoid(self.head_w(dec)),
            "h": torch.sigmoid(self.head_h(dec)),
        }
        if return_attn:
            out["attn_weights"] = attn_weights
        return out
