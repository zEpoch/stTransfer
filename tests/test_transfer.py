import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import anndata as ad
import numpy as np
import pandas as pd
import torch

from stTransfer import spatial_refine, transfer


class TestTransfer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(37)
        self.p = rng.dirichlet(np.ones(3), 260).astype("float32")
        self.xy = rng.normal(size=(260, 2))

    def test_graph(self):
        self.p[0] = [0.92, 0.03, 0.05]
        state = torch.get_rng_state()
        threads = torch.get_num_threads()
        q = spatial_refine(self.p, self.xy)
        np.testing.assert_array_equal(q, spatial_refine(self.p, self.xy))
        np.testing.assert_allclose(q.sum(1), 1, atol=1e-6)
        np.testing.assert_array_equal(q[0], self.p[0])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(threads, torch.get_num_threads())

    def test_inputs(self):
        with self.assertRaises(ValueError):
            spatial_refine(self.p[:128], self.xy[:128])
        with self.assertRaises(ValueError):
            spatial_refine(self.p * 2, self.xy)
        with self.assertRaises(ValueError):
            spatial_refine(self.p, self.xy[:-1])
        np.testing.assert_array_equal(spatial_refine(self.p, self.xy, strength=0), self.p)

    @patch("stTransfer.stTransfer.scTrain_entry._train_teacher")
    def test_saved_labels_and_section_order(self, fit):
        names = np.array(["A", "B", "C"])
        fit.return_value = (None, dict(enumerate(names)), self.p, names[self.p.argmax(1)])
        data = ad.AnnData(np.ones((260, 5), dtype="float32"))
        data.obs_names = [f"spot_{i}" for i in range(260)]
        data.obs["section"] = np.tile(["S2", "S1"], 130)
        data.obs["cell_type"] = names[np.arange(260) % 3]
        data.obsm["spatial"] = self.xy
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.h5ad"
            data.write_h5ad(path)
            transfer(path, path, "cell_type", tmp, sp_filter=False, section_key="section",
                     spatial_method="prior128")
            folder = Path(tmp) / "stTransfer"
            saved = ad.read_h5ad(folder / "celltype_label.h5ad")
            np.testing.assert_array_equal(saved.obs_names, data.obs_names)
            q = pd.read_csv(folder / "outputs.csv", index_col=0)
            for first in (0, 1):
                ix = slice(first, None, 2)
                expected = spatial_refine(self.p[ix], self.xy[ix], method="prior128")
                np.testing.assert_allclose(q.values[ix], expected, atol=1e-6)
            np.testing.assert_array_equal(saved.obs["celltype_pred"], names[q.values.argmax(1)])
            del data.obsm["spatial"]
            data.write_h5ad(path)
            res = transfer(path, path, "cell_type", tmp, sp_filter=False,
                           name="teacher", with_spatial_info=False)
            np.testing.assert_array_equal(res.obs["celltype_pred"], names[self.p.argmax(1)])
