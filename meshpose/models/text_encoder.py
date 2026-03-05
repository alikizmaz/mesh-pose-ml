"""Text encoder using pretrained CLIP for pose descriptions."""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPTokenizer


class TextEncoder(nn.Module):
    """Encode pose descriptions into embeddings using CLIP text encoder.

    CLIP provides strong zero-shot text understanding of spatial/pose concepts
    ("arms raised", "crouching", "T-pose") without task-specific fine-tuning.
    """

    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        embed_dim: int = 512,
        freeze: bool = True,
    ):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name)

        clip_dim = self.clip.config.text_config.hidden_size
        self.projection = nn.Linear(clip_dim, embed_dim)

        if freeze:
            for param in self.clip.parameters():
                param.requires_grad = False

    def forward(self, descriptions: list[str]) -> torch.Tensor:
        """Encode text descriptions.

        Args:
            descriptions: List of pose description strings.

        Returns:
            (batch_size, embed_dim) text embeddings.
        """
        tokens = self.tokenizer(
            descriptions,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        )
        tokens = {k: v.to(next(self.parameters()).device) for k, v in tokens.items()}

        text_outputs = self.clip.get_text_features(**tokens)  # (B, clip_dim)
        return self.projection(text_outputs)  # (B, embed_dim)
