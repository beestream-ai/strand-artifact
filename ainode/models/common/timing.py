# Copyright (c) 2026 Beestream Ltd
# SPDX-License-Identifier: Apache-2.0
"""Per-stage wall times of one baseline call, the AINode counterpart of the UDFs' StageTimer.

With STRAND_AINODE_TIMING=FILE in AINode's environment, each call appends ``epoch_ms,model,n,stage=ms;...``.
"""
import os
import threading
import time

_FILE = os.environ.get("STRAND_AINODE_TIMING")
_LOCK = threading.Lock()


class StageTimer:
    def __init__(self, name):
        self.name = name
        self.stages = []
        self.last = time.perf_counter()

    def mark(self, stage):
        now = time.perf_counter()
        self.stages.append((stage, (now - self.last) * 1e3))
        self.last = now

    def write(self, n):
        if not _FILE:
            return
        line = f"{int(time.time() * 1000)},{self.name},{n}," + ";".join(f"{s}={ms:.3f}" for s, ms in self.stages)
        with _LOCK, open(_FILE, "a") as f:
            f.write(line + "\n")


def sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
