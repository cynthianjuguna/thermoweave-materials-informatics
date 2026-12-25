from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
import numpy as np

from therm.__main__ import load_phase


class ImportChecks(unittest.TestCase):
    def test_binary_roundtrip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'phase.npy'
            x = np.arange(120).reshape(4,5,6)%2
            np.save(path,x)
            np.testing.assert_array_equal(load_phase(path),x.astype(bool))

    def test_wrong_dimension_or_labels(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'phase.npy'
            for x in [np.ones((2,3)), np.full((3,4,5),.5), np.ones((1,4,5))]:
                np.save(path,x)
                with self.assertRaises(ValueError):
                    load_phase(path)
