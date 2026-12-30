# SPDX-FileCopyrightText: 2026 James R. Barlow
# SPDX-License-Identifier: MPL-2.0

"""Running RapidOCR's models on a GPU, through ONNX Runtime's WebGPU provider.

WebGPU runs on Vulkan, so this works on AMD, Intel and NVIDIA GPUs without
ROCm or CUDA. It needs the onnxruntime-webgpu package in place of onnxruntime.
"""

from __future__ import annotations

import logging
import threading
from functools import cache
from pathlib import Path
from typing import Any

from ocrmypdf.exceptions import MissingDependencyError

log = logging.getLogger(__name__)

INSTALL_HINT = (
    "Install OCRmyPDF with its rapidocr-webgpu extra, instead of its rapidocr "
    "extra, in a new environment. See 'Run RapidOCR on a GPU' in the documentation."
)

WEBGPU_PROVIDER = 'WebGpuExecutionProvider'

#: Held to create or run any WebGPU session. ONNX Runtime's sessions share one
#: WebGPU device, and running two at once from different threads crashes.
_gpu_lock = threading.Lock()


class _LockedSession:
    """An InferenceSession that worker threads can share."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def run(self, *args: Any, **kwargs: Any) -> Any:
        with _gpu_lock:
            return self._session.run(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def check_webgpu() -> None:
    """Raise MissingDependencyError unless the WebGPU provider can be used."""
    try:
        import onnx  # noqa: F401
        import onnxruntime
    except ImportError as e:
        raise MissingDependencyError(
            "--rapidocr-device webgpu requires the onnx and onnxruntime-webgpu "
            "packages. " + INSTALL_HINT
        ) from e
    if WEBGPU_PROVIDER not in onnxruntime.get_available_providers():
        raise MissingDependencyError(
            "--rapidocr-device webgpu requires the onnxruntime-webgpu package, "
            "installed in place of onnxruntime. " + INSTALL_HINT
        )


def _session(model: bytes) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 4
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model,
        sess_options=options,
        providers=[
            (WEBGPU_PROVIDER, {'powerPreference': 'high-performance'}),
            'CPUExecutionProvider',
        ],
    )
    if WEBGPU_PROVIDER not in session.get_providers():
        raise MissingDependencyError("ONNX Runtime found no GPU usable by WebGPU")
    return session


def _with_argmax(path: Path) -> bytes:
    """The recognition model, returning the best class and score per step.

    Its own output has a score for each of some 19,000 characters at each
    step: over 100 MB for a batch of lines, which takes longer to copy from
    the GPU than to compute.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    logits = graph.output[0].name
    opset = next(o.version for o in model.opset_import if o.domain in ('', 'ai.onnx'))
    nodes = [
        helper.make_node('ArgMax', [logits], ['ocrmypdf_idx'], axis=-1, keepdims=0)
    ]
    if opset >= 18:
        import numpy as np

        graph.initializer.append(
            numpy_helper.from_array(np.array([-1], dtype=np.int64), 'ocrmypdf_axes')
        )
        nodes.append(
            helper.make_node(
                'ReduceMax',
                [logits, 'ocrmypdf_axes'],
                ['ocrmypdf_max'],
                keepdims=0,
            )
        )
    else:
        nodes.append(
            helper.make_node(
                'ReduceMax', [logits], ['ocrmypdf_max'], axes=[-1], keepdims=0
            )
        )
    graph.node.extend(nodes)
    shape = [None, None]  # batch, step
    del graph.output[:]
    graph.output.extend(
        [
            helper.make_tensor_value_info('ocrmypdf_idx', TensorProto.INT64, shape),
            helper.make_tensor_value_info('ocrmypdf_max', TensorProto.FLOAT, shape),
        ]
    )
    return model.SerializeToString()


def _half_precision(model: bytes) -> bytes:
    """The model, computing in 16 bit floats. Its inputs and outputs stay 32 bit."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    return convert_float_to_float16(
        onnx.load_from_string(model), keep_io_types=True
    ).SerializeToString()


def _fastest_session(model: bytes, trial_shape: tuple[int, ...]) -> Any:
    """A session computing in half precision, if the GPU can, or else in full.

    Not every GPU has 16 bit floats, and a session may fail only when it is
    run, so it is tried on an input of trial_shape.
    """
    import numpy as np

    try:
        session = _session(_half_precision(model))
        trial = np.random.default_rng(0).random(trial_shape, dtype=np.float32)
        outputs = session.run(None, {session.get_inputs()[0].name: trial})
        if all(np.isfinite(output).all() for output in outputs):
            return session
        reason = "it gave results that are not finite"
    except MissingDependencyError:
        raise  # No GPU at all
    except Exception as e:  # ONNX Runtime's exceptions have no narrower base
        reason = str(e)
    log.debug("Not using half precision on the GPU: %s", reason)
    return _session(model)


@cache
def _det_session(path: str) -> _LockedSession:
    return _LockedSession(_fastest_session(Path(path).read_bytes(), (1, 3, 64, 64)))


@cache
def _rec_session(path: str) -> _LockedSession:
    return _LockedSession(_fastest_session(_with_argmax(Path(path)), (1, 3, 48, 320)))


def move_to_webgpu(engine: Any) -> None:
    """Replace a RapidOCR instance's CPU sessions with WebGPU ones."""
    det = engine._load_det_model().session
    rec = engine._load_rec_model().session
    with _gpu_lock:  # functools.cache may otherwise create a session twice
        det_session = _det_session(str(det.session._model_path))
        session = _rec_session(str(rec.session._model_path))
    det.session = det_session
    name = session.get_inputs()[0].name

    def infer_argmax(batch: Any) -> tuple[Any, Any]:
        idx, best = session.run(None, {name: batch})
        return idx, best

    rec.infer_argmax = infer_argmax
