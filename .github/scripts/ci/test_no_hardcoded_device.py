import tempfile
import unittest
from pathlib import Path

from check_no_hardcoded_device import GUARDED, scan


class HardcodedDeviceTests(unittest.TestCase):
    def test_checkpoint_directory_is_guarded(self):
        self.assertIn("colossalai/checkpoint_io", GUARDED)

    def test_device_constructors_and_keyword_arguments(self):
        for expression in (
            'torch.device("cuda")',
            "torch.device('cuda:1')",
            'torch.zeros(2, device="cuda")',
            "torch.zeros(2, device = 'cuda:0')",
        ):
            with self.subTest(expression=expression), tempfile.TemporaryDirectory() as directory:
                Path(directory, "sample.py").write_text(expression, encoding="utf-8")
                self.assertTrue(scan(Path(directory)))

    def test_portable_code_and_documented_exception(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "sample.py").write_text(
                'torch.device("cpu")\n'
                "tensor.to(get_current_device())\n"
                'if tensor.device.type == "cuda": pass\n'
                'torch.device("cuda")  # allow-hardcoded-device: CUDA-only extension\n',
                encoding="utf-8",
            )
            self.assertEqual(scan(Path(directory)), [])


if __name__ == "__main__":
    unittest.main()
