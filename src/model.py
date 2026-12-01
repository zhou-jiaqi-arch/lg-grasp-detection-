"""
LG-GraspNet v2: Part-Affordance Guided Multi-Scale Grasp Network
with Dual-Path Cross-Modal Conditioning (DCMC) and High-Res Edge Skip Connections.

Supports 5 controlled ablation variants at 288x288 resolution:
  1. 'vision_only': Single-scale CLIP ViT + ResDecoder (no text input)
  2. 'baseline':    Single-scale CLIP ViT + Broadcast Pooled-Text Concatenation
  3. 'film_ms':     Multi-scale ViT {4,8,12} + High-Res ConvEdge Skip + Global FiLM
  4. 'dcmc':        film_ms + Gated Token-Level Spatial Cross-Attention + Top-2 Text Tuning
  5. 'full':        dcmc + Auxiliary Part-Mask Supervision & Part-Affordance Spatial Refinement
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel


class ConvEdgeStem(nn.Module):
    """Lightweight CNN stem preserving crisp 144x144 and 72x72 object/part boundaries."""

    def __init__(self, c1: int = 32, c2: int = 64):
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )  # 144x144
        self.stage2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
        )  # 72x72

    def forward(self, x: torch.Tensor):
        s144 = self.stage1(x)
        s72 = self.stage2(s144)
        return s72, s144


class ResUpBlock(nn.Module):
    """Residual bilinear upsampling block with optional high-res skip fusion."""

    def __init__(self, in_ch: int, out_ch: int, skip_ch: int = 0):
        super().__init__()
        tot_in = in_ch + skip_ch
        self.conv1 = nn.Conv2d(tot_in, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = nn.Sequential(
            nn.Conv2d(tot_in, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor = None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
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
        gamma, beta = self.mlp(text_pooled).chunk(2, dim=-1)
        return feat * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]


class TokenCrossAttention(nn.Module):
    """
    Token-Level Spatial Cross-Attention:
    Visual spatial patches (Q) attend to word-level text tokens (K, V).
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

    def forward(self, feat: torch.Tensor, text_tokens: torch.Tensor, text_mask: torch.Tensor):
        B, C, H, W = feat.shape
        x = feat.flatten(2).transpose(1, 2)
        x_norm = self.norm1(x)

        q = self.q_proj(x_norm)
        k = self.k_proj(text_tokens)
        v = self.v_proj(text_tokens)

        key_padding_mask = (text_mask == 0)
        attn_out, attn_weights = self.attn(
            q, k, v, key_padding_mask=key_padding_mask, need_weights=True
        )
        x = x + self.out_proj(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x.transpose(1, 2).reshape(B, C, H, W), attn_weights


class LGGraspNet(nn.Module):
    """
    LG-GraspNet v2 at 288x288 resolution (18x18 ViT patch grid -> 288x288 dense maps).
    """

    def __init__(
        self,
        clip_name: str = "openai/clip-vit-base-patch16",
        variant: str = "full",
        feat_dim: int = 256,
        unfreeze_vision_layers: int = 3,
    ):
        super().__init__()
        assert variant in ("vision_only", "baseline", "film_ms", "dcmc", "full")
        self.variant = variant
        self.use_edge_skip = variant in ("film_ms", "dcmc", "full")
        self.use_part_head = (variant == "full")

        self.clip = CLIPModel.from_pretrained(clip_name)
        for p in self.clip.parameters():
            p.requires_grad = False

        # Unfreeze top K vision transformer layers
        if unfreeze_vision_layers > 0:
            for layer in self.clip.vision_model.encoder.layers[-unfreeze_vision_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.clip.vision_model.post_layernorm.parameters():
                p.requires_grad = True

        # Unfreeze top 2 text transformer layers for DCMC / Full variants to adapt to part syntax
        if variant in ("dcmc", "full"):
            for layer in self.clip.text_model.encoder.layers[-2:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.clip.text_model.final_layer_norm.parameters():
                p.requires_grad = True

        vis_dim = self.clip.vision_model.config.hidden_size   # 768
        text_dim = self.clip.text_model.config.hidden_size    # 512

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
            self.edge_stem = ConvEdgeStem(c1=32, c2=64)
            self.ms_proj = nn.Sequential(
                nn.Conv2d(vis_dim * 3, feat_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(feat_dim),
                nn.GELU(),
                nn.Conv2d(feat_dim, feat_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(feat_dim),
                nn.GELU(),
            )
            self.global_film = GlobalFiLM(text_dim, feat_dim)
            if variant in ("dcmc", "full"):
                self.token_cross_attn = TokenCrossAttention(
                    vis_dim=feat_dim, text_dim=text_dim, attn_dim=feat_dim, num_heads=8
                )
                self.gate = nn.Parameter(torch.tensor(0.5))

        # Progressive 4-stage upsampling: 18 -> 36 -> 72 -> 144 -> 288
        skip72_ch = 64 if self.use_edge_skip else 0
        skip144_ch = 32 if self.use_edge_skip else 0
        self.up1 = ResUpBlock(feat_dim, 192, skip_ch=0)
        self.up2 = ResUpBlock(192, 128, skip_ch=skip72_ch)
        self.up3 = ResUpBlock(128, 64, skip_ch=skip144_ch)
        self.up4 = ResUpBlock(64, 32, skip_ch=0)

        if self.use_part_head:
            self.head_mask = nn.Conv2d(32, 1, kernel_size=1)
            self.part_refine = nn.Sequential(
                nn.Conv2d(32 * 2 + 1, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.GELU(),
            )

        self.head_q = nn.Conv2d(32, 1, kernel_size=1)
        self.head_cos = nn.Conv2d(32, 1, kernel_size=1)
        self.head_sin = nn.Conv2d(32, 1, kernel_size=1)
        self.head_w = nn.Conv2d(32, 1, kernel_size=1)
        self.head_h = nn.Conv2d(32, 1, kernel_size=1)

    def _tokens_to_2d(self, tokens: torch.Tensor) -> torch.Tensor:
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
            pixel_values=pixel_values,
            output_hidden_states=True,
            interpolate_pos_encoding=True,
        )

        attn_weights = None
        s72, s144 = (None, None)

        if self.variant == "vision_only":
            f_last = self._tokens_to_2d(vis_out.last_hidden_state)
            fused = self.vis_proj(f_last)
        else:
            text_out = self.clip.text_model(
                input_ids=input_ids, attention_mask=attention_mask
            )
            text_tokens = text_out.last_hidden_state
            text_pooled = text_out.pooler_output

            if self.variant == "baseline":
                f_last = self._tokens_to_2d(vis_out.last_hidden_state)
                f_vis = self.vis_proj(f_last)
                t_map = self.text_proj(text_pooled)[:, :, None, None].expand_as(f_vis)
                fused = self.fuse_conv(torch.cat([f_vis, t_map], dim=1))
            else:
                s72, s144 = self.edge_stem(pixel_values)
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

        d1 = self.up1(fused)
        d2 = self.up2(d1, s72)
        d3 = self.up3(d2, s144)
        dec = self.up4(d3)

        mask_logits = None
        if self.use_part_head:
            mask_logits = self.head_mask(dec)
            part_prob = torch.sigmoid(mask_logits)
            grasp_feat = dec + self.part_refine(torch.cat([dec, dec * part_prob, part_prob], dim=1))
        else:
            grasp_feat = dec

        out = {
            "q_logits": self.head_q(grasp_feat),
            "cos": torch.tanh(self.head_cos(grasp_feat)),
            "sin": torch.tanh(self.head_sin(grasp_feat)),
            "w": torch.sigmoid(self.head_w(grasp_feat)),
            "h": torch.sigmoid(self.head_h(grasp_feat)),
        }
        if mask_logits is not None:
            out["mask_logits"] = mask_logits
        if return_attn:
            out["attn_weights"] = attn_weights
        return out
