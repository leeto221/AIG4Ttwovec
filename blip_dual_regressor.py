import torch
import torch.nn as nn
import torch.nn.functional as F
from inspect import isfunction
from einops import rearrange, repeat
from torch import einsum
import ImageReward


def exists(val):
    return val is not None


def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


class CrossAttention(nn.Module):
    def __init__(self, query_dim, context_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = heads * dim_head
        context_dim = default(context_dim, query_dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, query_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, context=None, mask=None):
        h = self.heads
        context = default(context, x)

        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)

        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> (b h) n d", h=h), (q, k, v))
        sim = einsum("b i d, b j d -> b i j", q, k) * self.scale

        if exists(mask):
            mask = rearrange(mask, "b ... -> b (...)")
            mask = repeat(mask, "b j -> (b h) () j", h=h)
            max_neg_value = -torch.finfo(sim.dtype).max
            sim.masked_fill_(~mask, max_neg_value)

        attn = sim.softmax(dim=-1)
        out = einsum("b i j, b j d -> b i d", attn, v)
        out = rearrange(out, "(b h) n d -> b n (h d)", h=h)
        return self.to_out(out)


class MultimodalRegressionHead(nn.Module):
    """Multimodal interaction head used as a regression enhancer before scalar prediction."""
    def __init__(self, vision_dim=1024, text_dim=768, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.vision_proj = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, hidden_dim),
            nn.GELU(),
        )
        self.text_proj = nn.Sequential(
            nn.LayerNorm(text_dim),
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
        )
        self.cross_attn = CrossAttention(
            query_dim=hidden_dim,
            context_dim=hidden_dim,
            heads=8,
            dim_head=max(hidden_dim // 8, 32),
            dropout=dropout,
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, vision_tokens, text_tokens):
        """
        vision_tokens: [B, L, C]
        text_tokens:   [B, T, C]
        """
        v = self.vision_proj(vision_tokens)
        t = self.text_proj(text_tokens)

        enhanced = v + self.cross_attn(v, t)
        enhanced = enhanced + self.ffn(enhanced)
        pooled = enhanced.mean(dim=1)
        pred = self.predictor(pooled)
        return pred, pooled


class BLIPDualRegressor(nn.Module):
    """Dual-head Quality/Alignment regressor on an ImageReward/BLIP backbone."""
    def __init__(
        self,
        imagereward_name="ImageReward-v1.0",
        hidden_dim=512,
        dropout=0.1,
        freeze_mode="partial",
        fix_rate=0.5,
        quality_use_all_views=True,
    ):
        super().__init__()
        self.reward = ImageReward.load(imagereward_name)
        self.blip = self.reward.blip
        self.quality_use_all_views = quality_use_all_views

        self.quality_head = MultimodalRegressionHead(
            vision_dim=1024,
            text_dim=768,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.alignment_head = MultimodalRegressionHead(
            vision_dim=1024,
            text_dim=768,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )

        self.apply_freeze(freeze_mode=freeze_mode, fix_rate=fix_rate)

    def apply_freeze(self, freeze_mode="partial", fix_rate=0.5):
        if freeze_mode == "none":
            return

        if freeze_mode == "full":
            for p in self.blip.parameters():
                p.requires_grad = False
            return

        if freeze_mode != "partial":
            raise ValueError(f"Unknown freeze_mode: {freeze_mode}")

        for p in self.blip.parameters():
            p.requires_grad = True

        text_cut = max(0, min(11, int(12 * fix_rate) - 1))
        vision_cut = max(0, min(23, int(24 * fix_rate) - 1))

        for name, p in self.blip.text_encoder.named_parameters():
            if any(f"layer.{i}." in name for i in range(text_cut + 1)):
                p.requires_grad = False

        for name, p in self.blip.visual_encoder.named_parameters():
            if any(f"blocks.{i}." in name for i in range(vision_cut + 1)):
                p.requires_grad = False

        for name, p in self.reward.named_parameters():
            if "mlp" in name or "_proj" in name:
                p.requires_grad = False

    def encode_image_views(self, images):
        """
        images: [B, N, C, H, W]
        returns:
            all_view_tokens: [B, N, L, C]
            global_tokens:   [B, L, C]  (last view)
        """
        bsz, num_views = images.shape[:2]
        flat = images.view(bsz * num_views, *images.shape[2:])
        image_embeds = self.blip.visual_encoder(flat)
        all_view_tokens = image_embeds.view(bsz, num_views, image_embeds.size(1), image_embeds.size(2))
        global_tokens = all_view_tokens[:, -1, :, :]
        return all_view_tokens, global_tokens

    def encode_text_with_image(self, prompts, image_tokens):
        """
        prompts: list[str]
        image_tokens: [B, L, C]
        """
        device = image_tokens.device
        text_input = self.blip.tokenizer(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=35,
            return_tensors="pt",
        ).to(device)

        image_atts = torch.ones(image_tokens.size()[:-1], dtype=torch.long, device=device)
        text_output = self.blip.text_encoder(
            text_input.input_ids,
            attention_mask=text_input.attention_mask,
            encoder_hidden_states=image_tokens,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        return text_output.last_hidden_state

    def forward(self, images, prompts):
        """
        images:  [B, N, C, H, W]
        prompts: list[str]
        """
        all_view_tokens, global_tokens = self.encode_image_views(images)

        text_tokens = self.encode_text_with_image(prompts, global_tokens)
        alignment_text_tokens = text_tokens
        quality_text_tokens = text_tokens

        if self.quality_use_all_views:
            quality_vision_tokens = all_view_tokens[:, :, 1:, :].reshape(
                all_view_tokens.size(0), -1, all_view_tokens.size(-1)
            )
        else:
            quality_vision_tokens = global_tokens[:, 1:, :]

        alignment_vision_tokens = global_tokens[:, 1:, :]

        q_pred, q_feat = self.quality_head(quality_vision_tokens, quality_text_tokens)
        a_pred, a_feat = self.alignment_head(alignment_vision_tokens, alignment_text_tokens)

        return {
            "quality": q_pred.squeeze(-1),
            "alignment": a_pred.squeeze(-1),
            "quality_feature": q_feat,
            "alignment_feature": a_feat,
        }


__all__ = ["BLIPDualRegressor"]
