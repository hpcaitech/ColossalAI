import subprocess
import sys
import textwrap


def test_import_gemini_does_not_query_current_device():
    code = textwrap.dedent(
        """
        from unittest.mock import patch

        from colossalai.accelerator import NpuAccelerator, set_accelerator

        set_accelerator("npu")
        with patch.object(
            NpuAccelerator,
            "get_current_device",
            side_effect=RuntimeError("device cannot be queried before launch"),
        ):
            from colossalai.zero import GeminiOptimizer
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
