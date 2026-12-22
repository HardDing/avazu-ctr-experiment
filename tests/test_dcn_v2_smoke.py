import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score

from avazu_ctr.models import DCNV2


class DCNV2SmokeTest(unittest.TestCase):
    def test_end_to_end_and_checkpoint_roundtrip(self):
        torch.manual_seed(2026)
        model = DCNV2(
            num_features=64,
            num_fields=6,
            embedding_dim=4,
            num_cross_layers=2,
            hidden_dims=(16, 8),
            dropout=0.0,
        )
        features = torch.randint(0, 64, (32, 6))
        labels = torch.tensor([0, 1] * 16, dtype=torch.float32)

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = torch.nn.BCEWithLogitsLoss()
        logits = model(features)
        loss = criterion(logits, labels)
        self.assertTrue(torch.isfinite(loss))
        optimizer.zero_grad()
        loss.backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.parameters())
        )
        optimizer.step()

        model.eval()
        with torch.no_grad():
            probabilities = torch.sigmoid(model(features)).cpu().numpy()
        auc = roc_auc_score(labels.numpy(), probabilities)
        validation_logloss = log_loss(labels.numpy(), probabilities)
        self.assertTrue(np.isfinite(auc))
        self.assertTrue(np.isfinite(validation_logloss))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "dcn_v2.pt"
            torch.save(model.state_dict(), checkpoint)
            restored = DCNV2(
                num_features=64,
                num_fields=6,
                embedding_dim=4,
                num_cross_layers=2,
                hidden_dims=(16, 8),
                dropout=0.0,
            )
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))
            restored.eval()
            with torch.no_grad():
                restored_logits = restored(features)
            self.assertTrue(torch.allclose(model(features), restored_logits))

    def test_rejects_wrong_field_count(self):
        model = DCNV2(num_features=32, num_fields=5)
        with self.assertRaises(ValueError):
            model(torch.randint(0, 32, (4, 4)))


if __name__ == "__main__":
    unittest.main()
