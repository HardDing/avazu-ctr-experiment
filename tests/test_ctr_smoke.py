import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader

from avazu_ctr.training import evaluate
from avazu_ctr.models import DeepFM
from avazu_ctr.data import AvazuFMDataset, CAT_COLS, TARGET, UNK_TOKEN, build_feature_maps
from avazu_ctr.models import FM
from avazu_ctr.models import WideDeep


class CTRSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        rows = 128
        data = {col: [f"{col}_{value}" for value in rng.integers(0, 5, rows)] for col in CAT_COLS}
        data[TARGET] = np.tile([0, 1], rows // 2)
        cls.frame = pd.DataFrame(data)
        cls.maps, cls.num_features = build_feature_maps(cls.frame, CAT_COLS, UNK_TOKEN)
        cls.loader = DataLoader(AvazuFMDataset(cls.frame, cls.maps, CAT_COLS, TARGET, UNK_TOKEN), batch_size=32)

    def _check_model(self, model, constructor):
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        x, y = next(iter(self.loader))
        before = next(model.parameters()).detach().clone()
        logits = model(x)
        self.assertEqual(logits.shape, (len(x),))
        loss = criterion(logits, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(before, next(model.parameters()).detach()))
        val_loss, auc, ll = evaluate(model, self.loader, criterion, torch.device("cpu"))
        self.assertTrue(np.isfinite(val_loss))
        self.assertTrue(0.0 <= auc <= 1.0)
        self.assertTrue(np.isfinite(ll))
        probs = torch.sigmoid(model(x)).detach().numpy()
        self.assertTrue(np.isfinite(roc_auc_score(y.numpy(), probs)))
        self.assertTrue(np.isfinite(log_loss(y.numpy(), probs)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(model.state_dict(), path)
            restored = constructor()
            restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval(); restored.eval()
            self.assertTrue(torch.allclose(model(x), restored(x), atol=1e-7))

    def test_fm_end_to_end(self):
        self._check_model(FM(self.num_features, 8), lambda: FM(self.num_features, 8))

    def test_deepfm_end_to_end(self):
        make = lambda: DeepFM(self.num_features, len(CAT_COLS), 8, (16, 8), 0.0)
        self._check_model(make(), make)

    def test_wide_deep_end_to_end(self):
        make = lambda: WideDeep(self.num_features, len(CAT_COLS), 8, (16, 8), 0.0)
        self._check_model(make(), make)

    def test_wide_deep_rejects_wrong_field_count(self):
        model = WideDeep(self.num_features, len(CAT_COLS), 8, (16, 8), 0.0)
        wrong_x = torch.zeros(4, len(CAT_COLS) - 1, dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "expected"):
            model(wrong_x)

    def test_wide_crosses_are_excluded_from_deep_branch(self):
        make = lambda: WideDeep(
            self.num_features,
            len(CAT_COLS),
            8,
            (16, 8),
            0.0,
            num_wide_features=self.num_features + 4,
            num_wide_fields=len(CAT_COLS) + 1,
        )
        model = make()
        x, _ = next(iter(self.loader))
        cross_id = torch.full((len(x), 1), self.num_features, dtype=torch.long)
        logits = model(torch.cat([x, cross_id], dim=1))
        self.assertEqual(logits.shape, (len(x),))


if __name__ == "__main__":
    unittest.main()
