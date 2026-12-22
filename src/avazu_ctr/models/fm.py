import torch
import torch.nn as nn

class FM(nn.Module):
    #embedding_dim是指隐向量维度
    def __init__(self, num_features, embedding_dim):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.linear = nn.Embedding(num_features, 1)
        self.embedding = nn.Embedding(num_features, embedding_dim)
        nn.init.zeros_(self.linear.weight)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.01)
    def forward(self, x):
        linear_part =(
            self.linear(x)
            .sum(dim=1)
            .squeeze(-1)
        )
        embeddings = self.embedding(x)
        sum_embeddings = embeddings.sum(dim=1)
        square_of_sum = sum_embeddings ** 2
        sum_of_square = (embeddings ** 2).sum(dim=1)
        interaction_part = 0.5 * (square_of_sum - sum_of_square).sum(dim=1)
        logits = self.bias + linear_part + interaction_part
        return logits
