# Copyright (c) 2026 Beestream Ltd
# SPDX-License-Identifier: Apache-2.0
"""The model object AINode loads for a custom model (``hub_mixin_cls`` in config.json).

AINode's registration requires config.json and model.safetensors and builds the model with
``from_pretrained``; the baselines here keep no weights of their own, so the model is a stub that carries the
configuration (for example the checkpoint path of the official Chronos-2) to the pipeline.
"""
import torch
from huggingface_hub import PyTorchModelHubMixin


class Stub(torch.nn.Module, PyTorchModelHubMixin):
    def __init__(self, checkpoint: str = ""):
        super().__init__()
        self.checkpoint = checkpoint
        self.dummy = torch.nn.Parameter(torch.zeros(1))
