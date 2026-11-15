"""Class-query decoder (Query2Label [6] / ML-Decoder [5] style), Section 4, Steps 3-4.

Each of the 309 class-name embeddings is a query. The decoder cross-attends to ONE
evidence stream only (audio, video, or fused AV), so no module can "cheat" by
looking at the other modality. A linear + sigmoid head gives one probability per class.
"""
import torch
from torch import nn


class QueryDecoder(nn.Module):
    def __init__(self, dim: int = 1024, layers: int = 2, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerDecoderLayer(
            d_model=dim, nhead=heads, dropout=dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=layers)
        self.head = nn.Linear(dim, 1)

    def forward(self, class_queries: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        """class_queries: (C, D) or (B, C, D); evidence: (B, T, D) -> logits (B, C)."""
        if class_queries.dim() == 2:
            class_queries = class_queries.unsqueeze(0).expand(evidence.size(0), -1, -1)
        out = self.decoder(tgt=class_queries, memory=evidence)
        return self.head(out).squeeze(-1)
