# SPDX-FileCopyrightText: 2026 James R. Barlow
# SPDX-License-Identifier: MPL-2.0

"""Tests for running RapidOCR on a GPU.

Most tests need no GPU. Those in TestLive run the models on one, and are
skipped where ONNX Runtime's WebGPU provider or a usable GPU is missing.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from ocrmypdf.builtin_plugins import pypdfium, rapidocr_ocr
from ocrmypdf.cli import get_options_and_plugins
from ocrmypdf.exceptions import MissingDependencyError
from ocrmypdf.rapidocr import engine as rapidocr_engine
from ocrmypdf.rapidocr import gpu
from ocrmypdf.rapidocr.languages import rec_model_for_languages


def _options(*args):
    options, _ = get_options_and_plugins(
        args=['--ocr-engine', 'rapidocr', *args, 'in.pdf', 'out.pdf']
    )
    return options


@pytest.fixture
def clean_sessions():
    """Keep stand-in sessions out of the process-wide caches."""
    gpu._det_session.cache_clear()
    gpu._rec_session.cache_clear()
    yield
    gpu._det_session.cache_clear()
    gpu._rec_session.cache_clear()


class TestOption:
    def test_default_is_cpu(self):
        assert _options().rapidocr.device == 'cpu'
        assert rapidocr_ocr._engine_config(_options()).device == 'cpu'

    def test_webgpu_reaches_engine_config(self):
        options = _options('--rapidocr-device', 'webgpu')
        assert rapidocr_ocr._engine_config(options).device == 'webgpu'

    def test_unknown_device_rejected(self):
        with pytest.raises(SystemExit):
            _options('--rapidocr-device', 'abacus')

    @pytest.mark.parametrize('device, checks', [('cpu', 0), ('webgpu', 1)])
    def test_dependencies_checked_only_for_webgpu(self, monkeypatch, device, checks):
        calls = []
        monkeypatch.setattr(rapidocr_ocr, '_import_rapidocr', lambda: None)
        monkeypatch.setattr(rapidocr_ocr, 'check_webgpu', lambda: calls.append(1))
        rapidocr_ocr.check_options(_options('--rapidocr-device', device))
        assert len(calls) == checks


class TestCheckWebgpu:
    @staticmethod
    def _install(monkeypatch, providers):
        monkeypatch.setitem(sys.modules, 'onnx', SimpleNamespace())
        monkeypatch.setitem(
            sys.modules,
            'onnxruntime',
            SimpleNamespace(get_available_providers=lambda: providers),
        )

    def test_provider_available(self, monkeypatch):
        self._install(monkeypatch, [gpu.WEBGPU_PROVIDER, 'CPUExecutionProvider'])
        gpu.check_webgpu()

    def test_cpu_only_onnxruntime(self, monkeypatch):
        self._install(monkeypatch, ['CPUExecutionProvider'])
        with pytest.raises(MissingDependencyError, match='rapidocr-webgpu'):
            gpu.check_webgpu()

    @pytest.mark.parametrize('missing', ['onnx', 'onnxruntime'])
    def test_package_missing(self, monkeypatch, missing):
        self._install(monkeypatch, [gpu.WEBGPU_PROVIDER])
        monkeypatch.setitem(sys.modules, missing, None)
        with pytest.raises(MissingDependencyError, match='rapidocr-webgpu'):
            gpu.check_webgpu()


@pytest.mark.parametrize('opset', [13, 17, 18, 21])
def test_with_argmax_matches_full_scores(tmp_path, opset):
    """The best class and score agree with reducing the model's own output."""
    onnx = pytest.importorskip('onnx')
    from onnx import TensorProto, helper
    from onnx.reference import ReferenceEvaluator

    shape = ['batch', 'step', 'character']
    graph = helper.make_graph(
        [helper.make_node('Identity', ['x'], ['scores'])],
        'recognizer',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info('scores', TensorProto.FLOAT, shape)],
    )
    path = tmp_path / 'rec.onnx'
    onnx.save(
        helper.make_model(
            graph, opset_imports=[helper.make_opsetid('', opset)], ir_version=8
        ),
        str(path),
    )
    reduced = onnx.load_from_string(gpu._with_argmax(path))
    onnx.checker.check_model(reduced)
    scores = np.random.default_rng(0).random((2, 5, 11), dtype=np.float32)
    index, best = ReferenceEvaluator(reduced).run(None, {'x': scores})
    np.testing.assert_array_equal(index, scores.argmax(axis=-1))
    np.testing.assert_array_equal(best, scores.max(axis=-1))


def test_sessions_never_run_at_once():
    """Two WebGPU sessions running at once crash the process."""
    running = 0
    most = 0

    class Session:
        def run(self, *args):
            nonlocal running, most
            running += 1
            most = max(most, running)
            time.sleep(0.005)
            running -= 1

    sessions = [gpu._LockedSession(Session()) for _ in range(2)]
    start = threading.Barrier(8)

    def work(n):
        start.wait()
        for _ in range(3):
            sessions[n % 2].run(None, {})

    threads = [threading.Thread(target=work, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert most == 1


def test_lock_released_after_failure():
    class Session:
        def run(self, *args):
            raise RuntimeError("device lost")

    with pytest.raises(RuntimeError, match="device lost"):
        gpu._LockedSession(Session()).run(None, {})
    assert not gpu._gpu_lock.locked()


def test_half_precision_keeps_inputs_and_outputs():
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    from onnx import TensorProto, helper, numpy_helper

    weights = np.array([[0.5, 0.25], [1.5, 2.0]], dtype=np.float32)
    graph = helper.make_graph(
        [helper.make_node('MatMul', ['x', 'w'], ['y'])],
        'g',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 2])],
        [numpy_helper.from_array(weights, 'w')],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8
    )
    converted = gpu._half_precision(model.SerializeToString())
    half = onnx.load_from_string(converted)
    assert [i.data_type for i in half.graph.initializer] == [TensorProto.FLOAT16]
    for value in (*half.graph.input, *half.graph.output):
        assert value.type.tensor_type.elem_type == TensorProto.FLOAT
    session = ort.InferenceSession(converted, providers=['CPUExecutionProvider'])
    (y,) = session.run(None, {'x': np.array([[1, 2]], dtype=np.float32)})
    np.testing.assert_allclose(y, [[3.5, 4.25]])


class TestFastestSession:
    """Half precision is used only where it works."""

    @staticmethod
    def _choose(monkeypatch, half_outcome):
        class Session:
            def __init__(self, model):
                self.model = model

            def get_inputs(self):
                return [SimpleNamespace(name='x')]

            def run(self, outputs, feed):
                assert feed['x'].shape == (1, 3, 8, 8)
                if isinstance(half_outcome, Exception):
                    raise half_outcome
                return [np.array([half_outcome])]

        monkeypatch.setattr(gpu, '_session', Session)
        monkeypatch.setattr(gpu, '_half_precision', lambda model: b'half')
        return gpu._fastest_session(b'full', (1, 3, 8, 8)).model

    def test_works(self, monkeypatch):
        assert self._choose(monkeypatch, 1.0) == b'half'

    def test_unsupported(self, monkeypatch):
        assert self._choose(monkeypatch, RuntimeError("no shader-f16")) == b'full'

    @pytest.mark.parametrize('value', [np.nan, np.inf])
    def test_overflow(self, monkeypatch, value):
        assert self._choose(monkeypatch, value) == b'full'

    def test_no_gpu(self, monkeypatch):
        def no_gpu(model):
            raise MissingDependencyError("no GPU")

        monkeypatch.setattr(gpu, '_session', no_gpu)
        monkeypatch.setattr(gpu, '_half_precision', lambda model: b'half')
        with pytest.raises(MissingDependencyError):
            gpu._fastest_session(b'full', (1, 3, 8, 8))


def _fake_engine():
    det = SimpleNamespace(session=SimpleNamespace(_model_path='det.onnx'))
    rec = SimpleNamespace(session=SimpleNamespace(_model_path='rec.onnx'))
    return SimpleNamespace(
        det=det,
        rec=rec,
        _load_det_model=lambda: SimpleNamespace(session=det),
        _load_rec_model=lambda: SimpleNamespace(session=rec),
    )


def test_engines_share_sessions(monkeypatch, clean_sessions):
    """Every worker thread's engine uses the same two GPU sessions."""
    created = []

    class Session:
        def __init__(self, model, trial_shape):
            created.append(model)

        def get_inputs(self):
            return [SimpleNamespace(name='x')]

        def run(self, outputs, feed):
            return ['index', feed['x']]

    monkeypatch.setattr(gpu, '_fastest_session', Session)
    monkeypatch.setattr(gpu.Path, 'read_bytes', lambda path: f'bytes:{path}')
    monkeypatch.setattr(gpu, '_with_argmax', lambda path: f'argmax:{path}')
    first, second = _fake_engine(), _fake_engine()
    gpu.move_to_webgpu(first)
    gpu.move_to_webgpu(second)

    assert created == ['bytes:det.onnx', 'argmax:rec.onnx']
    assert first.det.session is second.det.session
    assert first.rec.infer_argmax('batch') == ('index', 'batch')


class TestTemporaryPng:
    """Page images are compressed lightly only if they stay out of the output."""

    @pytest.mark.parametrize(
        'args, temporary', [((), True), (('--force-ocr',), False), (('-d',), False)]
    )
    def test_rasterize(self, monkeypatch, resources, tmp_path, args, temporary):
        from ocrmypdf.helpers import Resolution

        seen = []
        monkeypatch.setattr(
            pypdfium, '_save_image', lambda *a, temporary: seen.append(temporary)
        )
        pypdfium.rasterize_pdf_page(
            input_file=resources / 'graph.pdf',
            output_file=tmp_path / 'out.png',
            raster_device='pnggray',
            raster_dpi=Resolution(50, 50),
            pageno=1,
            page_dpi=None,
            rotation=0,
            filter_vector=False,
            stop_on_soft_error=True,
            options=_options(*args),
            use_cropbox=False,
        )
        assert seen == [temporary]

    def test_same_pixels(self, tmp_path):
        image = Image.effect_noise((200, 200), 20)
        image.info['dpi'] = (300, 300)
        for name, temporary in (('a.png', True), ('b.png', False)):
            pypdfium._save_image(image, tmp_path / name, 'PNG', temporary=temporary)
        with Image.open(tmp_path / 'a.png') as a, Image.open(tmp_path / 'b.png') as b:
            assert a.tobytes() == b.tobytes() == image.tobytes()
            assert a.info['dpi'] == b.info['dpi']


_PROBE = """
from ocrmypdf.rapidocr import gpu
gpu.check_webgpu()
import onnx
from onnx import TensorProto, helper
x, y = (helper.make_tensor_value_info(n, TensorProto.FLOAT, [2, 2]) for n in 'xy')
graph = helper.make_graph([helper.make_node('Add', ['x', 'x'], ['y'])], 'g', [x], [y])
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8
)
import numpy as np
out = gpu._session(model.SerializeToString()).run(
    None, {'x': np.ones((2, 2), np.float32)}
)
assert (out[0] == 2).all()
"""


@pytest.fixture(scope='module')
def webgpu():
    """Skip unless a GPU works, tried in a process of its own in case it crashes."""
    if importlib.util.find_spec('rapidocr') is None:
        pytest.skip("rapidocr not installed")
    try:
        gpu.check_webgpu()
    except MissingDependencyError as e:
        pytest.skip(str(e))
    probe = subprocess.run(
        [sys.executable, '-c', _PROBE], capture_output=True, text=True, timeout=120
    )
    if probe.returncode != 0:
        pytest.skip(f"no usable GPU: {probe.stderr[-300:]}")


def _page():
    image = Image.new('L', (1200, 500), 255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=48)
    for n, text in enumerate(['Invoice number 48213', 'Total amount 9,750 yen']):
        draw.text((80, 100 + 150 * n), text, fill=0, font=font)
    return rapidocr_engine.PageImage(image, 200.0)


def _config(device):
    return rapidocr_engine.EngineConfig(
        2000, rec_model_for_languages(['eng']), device=device
    )


def _read(device):
    from ocrmypdf.rapidocr.output import ocr_tree_to_text

    return ocr_tree_to_text(rapidocr_engine.read_page(_page(), _config(device)))


@pytest.mark.usefixtures('webgpu')
class TestLive:
    def test_reads_the_same_as_the_cpu(self):
        text = _read('webgpu')
        assert '48213' in text
        assert '9,750' in text
        assert text == _read('cpu')

    def test_models_run_on_the_gpu(self):
        engine = rapidocr_engine._get_engine(_config('webgpu'))
        det = engine._load_det_model().session.session
        assert det.get_providers()[0] == gpu.WEBGPU_PROVIDER

    def test_half_precision_in_use(self, monkeypatch, clean_sessions):
        """The fallback would otherwise hide that half precision is broken."""
        models = []
        session = gpu._session
        monkeypatch.setattr(
            gpu, '_session', lambda model: models.append(model) or session(model)
        )
        rapidocr_engine._create_engine(_config('webgpu'))
        assert len(models) == 2  # detection and recognition, without fallback

    def test_worker_threads(self):
        """Concurrent pages used to crash the process."""
        texts = []
        threads = [
            threading.Thread(target=lambda: texts.append(_read('webgpu')))
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(texts) == 4
        assert len(set(texts)) == 1
        assert '48213' in texts[0]
