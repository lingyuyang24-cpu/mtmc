import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from web.engine_process import engine_paths, external_python


class TrackerSetupTests(unittest.TestCase):
    def test_bundled_models_use_server_python_and_relative_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            root = Path(directory)
            os.environ['MTMC_TRACKERS_DIR'] = str(root)
            for version, model, source, checkpoint in (
                ('crossmot_original', 'CrossMOT_repro', 'CrossMOT/src/lib/deep_sort/mvtracker.py',
                 'CrossMOT/models/model_last/model_last.pth'),
                ('gmt', 'GMT_repro', 'GMT/configs/DIVO_test.yaml', 'weights/GMT_DIVO.pth'),
            ):
                bundled = root / model
                for file in (bundled / source, bundled / checkpoint):
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.touch()
                self.assertEqual(engine_paths(version), (bundled, bundled / checkpoint))
                self.assertEqual(external_python(version), sys.executable)

            os.environ['MTMC_GMT_ROOT'] = str(root / 'custom')
            os.environ['MTMC_GMT_WEIGHTS'] = str(root / 'custom.pth')
            os.environ['MTMC_EXTERNAL_TRACKER_PYTHON'] = 'custom-python'
            self.assertEqual(engine_paths('gmt'), (root / 'custom', root / 'custom.pth'))
            self.assertEqual(external_python('gmt'), 'custom-python')
