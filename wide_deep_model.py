import torch
import torch.nn as nn


class WideDeep(nn.Module):
    """Wide & Deep for multi-field categorical CTR features.

    The wide branch learns one linear weight per global feature ID. The deep
    branch embeds every field and feeds the flattened embeddings to an MLP.
    This implementation intentionally does not add hand-crafted crosses so it
    can share the exact same input and split with FM and DeepFM.
    """

    def __init__(
        self,
        num_features,
        num_fields,
        embedding_dim=16,
        hidden_dims=(128, 64),
        dropout=0.2,
        num_wide_features=None,
        num_wide_fields=None,
    ):
        super().__init__()
        if num_features <= 0:
            raise ValueError("num_features must be positive")
        if num_fields <= 0:
            raise ValueError("num_fields must be positive")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if not hidden_dims or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions")

        self.num_features = num_features
        self.num_fields = num_fields
        self.num_wide_features = num_wide_features or num_features
        self.num_wide_fields = num_wide_fields or num_fields
        self.embedding_dim = embedding_dim
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout

        self.bias = nn.Parameter(torch.zeros(1))
        self.wide = nn.Embedding(self.num_wide_features, 1)
        self.embedding = nn.Embedding(num_features, embedding_dim)

        layers = []
        input_dim = num_fields * embedding_dim
        for hidden_dim in hidden_dims:
            layers.extend(
                (
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
            )
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.deep = nn.Sequential(*layers)

        nn.init.zeros_(self.wide.weight)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.01)
        for module in self.deep:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.ndim != 2:
            raise ValueError(f"x must have shape [batch, fields], got {tuple(x.shape)}")
        if x.size(1) != self.num_wide_fields:
            raise ValueError(
                f"expected {self.num_wide_fields} fields, got {x.size(1)}"
            )

        wide_logit = self.wide(x).sum(dim=1).squeeze(-1)
        # Hand-crafted crosses, when present, are appended after the original
        # fields and are deliberately visible only to the wide branch.
        deep_x = x[:, : self.num_fields]
        embeddings = self.embedding(deep_x)
        deep_logit = self.deep(embeddings.flatten(start_dim=1)).squeeze(-1)
        return self.bias + wide_logit + deep_logit
