# Copyright (c) 2026 Beestream Ltd
# SPDX-License-Identifier: Apache-2.0
"""Starts AINode with per-request stage timings, without changing its code.

    STRAND_AINODE_TIMING=FILE python ainode_timed.py start

Wraps, in AINode's main process, the functions an inference or forecast request goes through and appends one
line per request to FILE: ``epoch_ms,rpc:<inference|forecast>:<model>,n,deserialize=ms;pipeline_load=ms;
infer=ms;serialize=ms;total=ms``. ``n`` is the number of input values. ``infer`` covers preprocess, the model and
postprocess (the model's own stages are logged by the baselines' pipelines); ``serialize`` is the conversion of
the outputs to TsBlocks. Everything else of the RPC (Thrift decoding and encoding of the frames) is the
difference between the DataNode's view and ``total``.

With STRAND_AINODE_FAST_SERDE=1, AINode's result conversion (``convert_tensor_to_tsblock``) is replaced by
``fast_tensor_to_tsblock``, which writes the same bytes with numpy instead of appending one value at a time to a
``bytes`` object (the experiment that separates AINode's design from that implementation).

With STRAND_AINODE_BIND_PORT=PORT, AINode's Thrift server listens on PORT while AINode still registers its
configured ain_rpc_port with the ConfigNode, so the DataNode's connections to that port can be routed through a
network path of one's choice (scripts/ainode/remote-path.sh) and back to PORT.
"""
import functools
import os
import sys
import threading
import time

FILE = os.environ.get("STRAND_AINODE_TIMING")
_LOCK = threading.Lock()
_local = threading.local()


def _add(stage, ms):
    st = getattr(_local, "stages", None)
    if st is not None:
        st[stage] = st.get(stage, 0.0) + ms


def _timed(stage, fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            _add(stage, (time.perf_counter() - t) * 1e3)
    return wrapper


def _request(kind, fn):
    @functools.wraps(fn)
    def wrapper(self, req):
        _local.stages = {}
        _local.n = 0
        t = time.perf_counter()
        try:
            return fn(self, req)
        finally:
            total = (time.perf_counter() - t) * 1e3
            st = _local.stages
            _local.stages = None
            if FILE:
                infer = total - sum(st.values())
                parts = dict(st)
                parts["infer"] = infer
                parts["total"] = total
                line = (f"{int(time.time() * 1000)},rpc:{kind}:{req.modelId},{_local.n},"
                        + ";".join(f"{k}={v:.3f}" for k, v in parts.items()))
                with _LOCK, open(FILE, "a") as f:
                    f.write(line + "\n")
    return wrapper


def fast_tensor_to_tsblock(data_tensor):
    """AINode's convert_tensor_to_tsblock, vectorised: the same TsBlock bytes, built with numpy."""
    import numpy as np
    import torch
    from iotdb.ainode.core.util import serde

    if data_tensor.dim() == 0:
        data_tensor = data_tensor.unsqueeze(0).unsqueeze(0)
    elif data_tensor.dim() == 1:
        data_tensor = data_tensor.unsqueeze(0)
    cols = data_tensor.detach().cpu().numpy()  # [target_count, sequence_length]
    value_column_size, position_count = cols.shape[0], cols.shape[1]
    dtype = str(cols.dtype)
    parts = [value_column_size.to_bytes(4, byteorder="big")]
    parts += [serde._get_type_in_byte(dtype)] * value_column_size
    parts.append(position_count.to_bytes(4, byteorder="big"))
    parts.append(b"\x02")
    parts += [serde._get_encoder(dtype)] * value_column_size
    parts.append(b"\x00")
    parts.append(bytes(8 * position_count))  # the time column: two big-endian int32 zeros per row
    for c in cols:
        parts.append(b"\x00")
        parts.append(np.ascontiguousarray(c).astype(c.dtype.newbyteorder(">")).tobytes())
    return b"".join(parts)


def install():
    from iotdb.ainode.core.manager import inference_manager as im

    bind = os.environ.get("STRAND_AINODE_BIND_PORT")
    if bind:
        from thrift.transport import TSocket, TSSLSocket  # noqa: F401  (TSSLSocket subclasses the original first)

        class BoundElsewhere(TSocket.TServerSocket):
            def __init__(self, host=None, port=9090, *a, **kw):
                super().__init__(host, int(bind), *a, **kw)

        TSocket.TServerSocket = BoundElsewhere

    if os.environ.get("STRAND_AINODE_FAST_SERDE") == "1":
        im.convert_tensor_to_tsblock = fast_tensor_to_tsblock

    deser = im.convert_tsblock_to_tensor

    def counting_deser(raw):
        out = deser(raw)
        _local.n = int(out.numel())
        return out
    im.convert_tsblock_to_tensor = _timed("deserialize", counting_deser)
    im.convert_tensor_to_tsblock = _timed("serialize", im.convert_tensor_to_tsblock)
    im.load_pipeline = _timed("pipeline_load", im.load_pipeline)
    im.InferenceManager.inference = _request("inference", im.InferenceManager.inference)
    im.InferenceManager.forecast = _request("forecast", im.InferenceManager.forecast)


if __name__ == "__main__":
    import torch.multiprocessing as mp

    mp.set_start_method("spawn", force=True)
    install()
    from iotdb.ainode.core import script

    sys.argv = [script.__file__] + sys.argv[1:]
    script.main()
