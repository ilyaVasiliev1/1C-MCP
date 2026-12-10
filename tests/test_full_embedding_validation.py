import unittest

import numpy as np

from onec_mcp.full_embedding_validation import vector_errors
from onec_mcp.voyage import DIMENSIONS


class StoredVectorValidationTests(unittest.TestCase):
    def test_detects_invalid_storage_independently(self):
        normalized = np.ones(DIMENSIONS, dtype=np.float32) / np.sqrt(DIMENSIONS)
        zero = np.zeros(DIMENSIONS, dtype=np.float32)
        nan = zero.copy()
        nan[0] = np.nan
        rows = [
            (normalized.astype(np.float32).tobytes(),),
            (zero.tobytes(),),
            (nan.tobytes(),),
            (b"bad",),
        ]
        seen, errors = vector_errors(rows)
        self.assertEqual(seen, 4)
        self.assertEqual(errors, {"dimension": 1, "nonfinite": 1, "not_normalized": 1})
