"""DCN-V2 model for categorical CTR prediction."""

from typing import Sequence

import torch
from torch import nn


class CrossLayerV2(nn.Module):
    """Full-rank DCN-V2 cross layer: x_(l+1) = x_0 * (W_l x_l + b_l) + x_l."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError("input_dim must be positive")
        self.projection = nn.Linear(input_dim, input_dim)
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return x0 * self.projection(xl) + xl


class DCNV2(nn.Module):
    """Parallel DCN-V2 with a full-rank cross network and an MLP branch."""

    def __init__(
        self,
        num_features: int,
        num_fields: int,
        embedding_dim: int = 8,
        num_cross_layers: int = 3,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_features <= 0 or num_fields <= 0 or embedding_dim <= 0:
            raise ValueError("num_features, num_fields and embedding_dim must be positive")
        if num_cross_layers <= 0:
            raise ValueError("num_cross_layers must be positive")
        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive values")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.num_features = num_features
        self.num_fields = num_fields
        self.embedding_dim = embedding_dim
        self.num_cross_layers = num_cross_layers
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout

        self.embedding = nn.Embedding(num_features, embedding_dim)
        input_dim = num_fields * embedding_dim
        self.cross_layers = nn.ModuleList(
            CrossLayerV2(input_dim) for _ in range(num_cross_layers)
        )

        deep_layers = []
        previous_dim = input_dim
        for hidden_dim in self.hidden_dims:
            deep_layers.extend(
                [nn.Linear(previous_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            )
            previous_dim = hidden_dim
        self.deep = nn.Sequential(*deep_layers)
        self.output = nn.Linear(input_dim + previous_dim, 1)

        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2:
            raise ValueError("x must have shape [batch_size, num_fields]")
        if x.size(1) != self.num_fields:
            raise ValueError(
                f"expected {self.num_fields} fields, but received {x.size(1)}"
            )

        x0 = self.embedding(x).flatten(start_dim=1)
        cross_output = x0
        for cross_layer in self.cross_layers:
            cross_output = cross_layer(x0, cross_output)
        deep_output = self.deep(x0)
        return self.output(torch.cat([cross_output, deep_output], dim=1)).squeeze(1)
