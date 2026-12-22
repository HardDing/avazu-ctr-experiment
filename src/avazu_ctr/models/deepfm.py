import torch
import torch.nn as nn


class DeepFM(nn.Module):
    """DeepFM with a shared feature embedding for FM and deep components."""

    def __init__(self, num_features, num_fields, embedding_dim=16, hidden_dims=(128, 64), dropout=0.2):
        super().__init__()
        self.num_features = num_features
        self.num_fields = num_fields
        self.embedding_dim = embedding_dim
        self.bias = nn.Parameter(torch.zeros(1))
        self.linear = nn.Embedding(num_features, 1)
        self.embedding = nn.Embedding(num_features, embedding_dim)

        layers = []
        input_dim = num_fields * embedding_dim
        for hidden_dim in hidden_dims:
            layers.extend((nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)))
            input_dim = hidden_dim
        layers.append(nn.Linear(input_dim, 1))
        self.deep = nn.Sequential(*layers)

        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.01)
        for module in self.deep:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        linear_part = self.linear(x).sum(dim=1).squeeze(-1)
        embeddings = self.embedding(x)
        summed = embeddings.sum(dim=1)
        interaction_part = 0.5 * (summed.pow(2) - embeddings.pow(2).sum(dim=1)).sum(dim=1)
        deep_part = self.deep(embeddings.flatten(start_dim=1)).squeeze(-1)
        return self.bias + linear_part + interaction_part + deep_part
