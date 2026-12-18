"""The VLA network: vision encoder -> projector -> causal LM over action tokens.

This follows OpenVLA's recipe, at a size that trains on a laptop:

===========================  ======================================  ==========================
OpenVLA                      here                                     why it is the same idea
===========================  ======================================  ==========================
SigLIP + DINOv2 encoders     one ``ViTModel`` (HF Transformers)       patch-token image features
MLP projector into LM space  ``Linear -> GELU -> Linear``             same role, same place
Llama-2 7B decoder           ``GPT2LMHeadModel`` (HF Transformers)    causal LM over a prefix
256 action bins overwriting  last 256 ids of this model's vocab       action = next-token
the rarest LM tokens                                                  prediction
===========================  ======================================  ==========================

The sequence the decoder sees is

    [ vision patch embeddings ] [ instruction tokens ] [ACT] [ a1 ... a7 ]

with the loss applied **only** at the seven action positions.  Vision enters as
``inputs_embeds`` rather than as token ids, exactly as in a real VLM.

``VLAModelConfig.language_model_id`` switches the decoder to any HuggingFace
causal LM (including ``openvla/openvla-7b``); left as ``None``, the model is
built from a local config so the pipeline runs offline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, ViTConfig, ViTModel

from ..data.schema import ACTION_DIM

IGNORE_INDEX = -100


@dataclass
class VLAModelConfig:
    """Architecture knobs. Defaults are the offline, laptop-sized model."""

    # --- vision tower
    image_size: int = 64
    patch_size: int = 8
    vision_hidden: int = 192
    vision_layers: int = 4
    vision_heads: int = 3
    # --- language/action decoder
    lm_hidden: int = 256
    lm_layers: int = 4
    lm_heads: int = 4
    max_position_embeddings: int = 128
    dropout: float = 0.1
    # --- interfaces
    vocab_size: int = 512            # overwritten from the built tokenizers
    max_text_tokens: int = 16
    n_action_bins: int = 256
    #: HuggingFace id for a pretrained decoder (needs network access)
    language_model_id: str | None = None
    #: freeze the vision tower (the usual choice when fine-tuning a VLA)
    freeze_vision: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n_vision_tokens(self) -> int:
        return (self.image_size // self.patch_size) ** 2 + 1   # +1 for [CLS]

    @property
    def sequence_length(self) -> int:
        return self.n_vision_tokens + self.max_text_tokens + 1 + ACTION_DIM


class VLAModel(nn.Module):
    """Vision-language-action policy."""

    def __init__(self, cfg: VLAModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.sequence_length > cfg.max_position_embeddings:
            raise ValueError(
                f"sequence length {cfg.sequence_length} exceeds "
                f"max_position_embeddings {cfg.max_position_embeddings}"
            )

        self.vision = ViTModel(
            ViTConfig(
                image_size=cfg.image_size,
                patch_size=cfg.patch_size,
                num_channels=3,
                hidden_size=cfg.vision_hidden,
                num_hidden_layers=cfg.vision_layers,
                num_attention_heads=cfg.vision_heads,
                intermediate_size=cfg.vision_hidden * 4,
                hidden_dropout_prob=cfg.dropout,
            ),
            add_pooling_layer=False,
        )
        if cfg.freeze_vision:
            for p in self.vision.parameters():
                p.requires_grad_(False)

        self.language_model = self._build_language_model(cfg)
        lm_hidden = int(self.language_model.config.hidden_size)

        self.projector = nn.Sequential(
            nn.Linear(cfg.vision_hidden, lm_hidden),
            nn.GELU(),
            nn.Linear(lm_hidden, lm_hidden),
            nn.LayerNorm(lm_hidden),
        )
        #: learned separator that tells the decoder the action block starts
        self.action_prompt = nn.Parameter(torch.zeros(1, 1, lm_hidden))
        nn.init.normal_(self.action_prompt, std=0.02)

    # ------------------------------------------------------------- building
    @staticmethod
    def _build_language_model(cfg: VLAModelConfig):
        if cfg.language_model_id:
            # Pretrained path (needs a download, and a GPU for 7B-class models).
            # trust_remote_code is required by openvla/openvla-7b.
            model = AutoModelForCausalLM.from_pretrained(
                cfg.language_model_id, trust_remote_code=True
            )
            if model.get_input_embeddings().num_embeddings < cfg.vocab_size:
                model.resize_token_embeddings(cfg.vocab_size)
            return model
        return GPT2LMHeadModel(
            GPT2Config(
                vocab_size=cfg.vocab_size,
                n_positions=cfg.max_position_embeddings,
                n_embd=cfg.lm_hidden,
                n_layer=cfg.lm_layers,
                n_head=cfg.lm_heads,
                resid_pdrop=cfg.dropout,
                embd_pdrop=cfg.dropout,
                attn_pdrop=cfg.dropout,
                bos_token_id=None,
                eos_token_id=None,
            )
        )

    # -------------------------------------------------------------- forward
    def embed_inputs(
        self,
        image: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        action_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Build ``inputs_embeds`` and the attention mask for one batch."""
        B = image.shape[0]
        patches = self.vision(pixel_values=image).last_hidden_state   # (B, Nv, Dv)
        vision_embeds = self.projector(patches)                       # (B, Nv, D)

        embed_tokens = self.language_model.get_input_embeddings()
        text_embeds = embed_tokens(text_ids)
        prompt = self.action_prompt.expand(B, 1, -1)

        parts = [vision_embeds, text_embeds, prompt]
        masks = [
            torch.ones(B, vision_embeds.shape[1], dtype=text_mask.dtype, device=text_mask.device),
            text_mask,
            torch.ones(B, 1, dtype=text_mask.dtype, device=text_mask.device),
        ]
        prefix_len = sum(p.shape[1] for p in parts)
        if action_tokens is not None:
            parts.append(embed_tokens(action_tokens))
            masks.append(
                torch.ones(
                    B, action_tokens.shape[1], dtype=text_mask.dtype, device=text_mask.device
                )
            )
        return torch.cat(parts, dim=1), torch.cat(masks, dim=1), prefix_len

    def forward(
        self,
        image: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        action_tokens: torch.Tensor,
    ):
        """Teacher-forced forward pass; loss only on the action positions."""
        embeds, mask, prefix_len = self.embed_inputs(
            image, text_ids, text_mask, action_tokens
        )
        labels = torch.full(
            embeds.shape[:2], IGNORE_INDEX, dtype=torch.long, device=embeds.device
        )
        labels[:, prefix_len:] = action_tokens
        return self.language_model(
            inputs_embeds=embeds, attention_mask=mask, labels=labels
        )

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def predict_action_tokens(
        self,
        image: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
        n_tokens: int = ACTION_DIM,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Greedy autoregressive decode of the action block.

        Greedy, not sampled: the OpenVLA evaluation protocol is deterministic
        given a checkpoint and a seed, and sampling would add variance that has
        nothing to do with the ablation being measured.

        Decoding is constrained to the reserved action ids - a partially
        trained model would otherwise emit language tokens that decode to
        nothing, and early checkpoints could not be scored at all.

        With ``use_cache`` the prefix (vision + instruction) is encoded once and
        reused for all seven tokens, which is what makes closed-loop evaluation
        affordable: without it every token re-runs attention over the whole
        89-token sequence.
        """
        self.eval()
        embeds, mask, _ = self.embed_inputs(image, text_ids, text_mask, None)
        embed_tokens = self.language_model.get_input_embeddings()
        first_action_id = self.cfg.vocab_size - self.cfg.n_action_bins

        # transformers >= 5 renamed the KV-cache argument from
        # `past_key_values` to `cache`; support whichever this version takes
        cache_kwarg = self._cache_kwarg()

        out: list[torch.Tensor] = []
        past = None
        step_embeds = embeds
        for _ in range(n_tokens):
            extra = {cache_kwarg: past} if past is not None else {}
            result = self.language_model(
                inputs_embeds=step_embeds,
                attention_mask=mask,
                use_cache=use_cache,
                **extra,
            )
            logits = result.logits[:, -1, :].clone()
            logits[:, :first_action_id] = float("-inf")
            nxt = torch.argmax(logits, dim=-1)
            out.append(nxt)

            next_embed = embed_tokens(nxt)[:, None, :]
            mask = torch.cat(
                [mask, torch.ones(mask.shape[0], 1, dtype=mask.dtype, device=mask.device)],
                dim=1,
            )
            # read the modern attribute first: touching `past_key_values` on a
            # transformers>=5 output emits a deprecation warning
            new_cache = getattr(result, "cache", None)
            if new_cache is None:
                new_cache = getattr(result, "past_key_values", None)
            if use_cache and new_cache is not None:
                past = new_cache
                step_embeds = next_embed
            else:
                past = None
                step_embeds = torch.cat([step_embeds, next_embed], dim=1)
        return torch.stack(out, dim=1)

    @staticmethod
    def _cache_kwarg() -> str:
        import inspect

        from transformers import GPT2LMHeadModel

        params = inspect.signature(GPT2LMHeadModel.forward).parameters
        return "cache" if "cache" in params else "past_key_values"

    # ----------------------------------------------------------- bookkeeping
    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "vision": sum(p.numel() for p in self.vision.parameters()),
            "language_model": sum(p.numel() for p in self.language_model.parameters()),
            "projector": sum(p.numel() for p in self.projector.parameters()),
        }
