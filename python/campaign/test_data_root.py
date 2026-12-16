import os
import unittest
from pathlib import Path
from unittest import mock

from campaign import data_root as D


class DataRootTest(unittest.TestCase):
    def test_env_var_wins(self):
        with mock.patch.dict(os.environ, {D.ENV_VAR: "/tmp/eyelab-data"}):
            self.assertEqual(D.default_root(), Path("/tmp/eyelab-data"))

    def test_legacy_default(self):
        with mock.patch.dict(os.environ, {D.ENV_VAR: "  "}):
            self.assertEqual(D.default_root(), D.LEGACY_ROOT)
        self.assertEqual(D.LEGACY_ROOT.name, "campaign_runs")


if __name__ == "__main__":
    unittest.main()
