"""Synchronized diagnostic timing; results are not throughput measurements."""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch


class PhaseProfile:
    def __init__(self, output):
        self.output = Path(output)
        self.rank = int(os.environ.get("RANK", "0"))
        self.values = {}
        self.step = 0

    @contextmanager
    def section(self, name):
        torch.npu.synchronize()
        start = time.monotonic()
        try:
            yield
        finally:
            torch.npu.synchronize()
            self.values[name] = self.values.get(name, 0.0) + time.monotonic() - start
            self.values[name + "_calls"] = self.values.get(name + "_calls", 0) + 1

    def finish(self):
        self.step += 1
        self.output.mkdir(parents=True, exist_ok=True)
        if hasattr(torch, "npu") and torch.npu.is_available():
            self.values.update(
                alloc_bytes=torch.npu.memory_allocated(),
                reserved_bytes=torch.npu.memory_reserved(),
                peak_alloc_bytes=torch.npu.max_memory_allocated(),
                peak_reserved_bytes=torch.npu.max_memory_reserved(),
            )
        with (self.output / f"phase-profile-rank{self.rank:02d}.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(step=self.step, **self.values)) + "\n")
        self.values.clear()
