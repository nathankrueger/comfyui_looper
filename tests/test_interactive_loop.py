"""Tests for the interactive loop: pausing, overrides, restarts, seeds and failures."""

import io
import json
import os
import threading
import time
from unittest.mock import MagicMock

import pytest
from PIL import Image

from interactive.loop_state import LoopState, LoopStatus
from interactive.interactive_loop import _run_iteration, interactive_looper_main
from utils.image_store import FilesystemImageStore
from utils.json_spec import LoopSettings
from utils.util import get_loop_img_filename
from workflow.looper_workflow import WorkflowEngine


def _make_test_image():
    return Image.new('RGB', (64, 64), color='red')


def _make_loopsettings(**overrides):
    """Create a minimal LoopSettings suitable for testing."""
    ls = LoopSettings(loop_iterations=10)
    ls.offset = 0
    ls.prompt = "test prompt"
    ls.neg_prompt = "test neg"
    ls.denoise_amt = 0.5
    ls.denoise_steps = 20
    ls.cfg = 7.0
    ls.seed = 42
    ls.transforms = []
    ls.loras = []
    ls.canny = None
    ls.con_deltas = []
    ls.clip = []
    ls.checkpoint = "test.safetensors"
    for k, v in overrides.items():
        setattr(ls, k, v)
    return ls


def _make_mocks(loopsettings):
    """Create engine and settings manager mocks that work with _run_iteration."""
    engine = MagicMock()
    engine.compute_iteration.return_value = _make_test_image()
    engine.get_default_for_setting.return_value = None

    sm = MagicMock()
    sm.get_elaborated_loopsettings_for_iter.return_value = loopsettings
    sm.get_wavefile.return_value = None
    sm.get_total_iterations.return_value = 10

    return engine, sm


def _init_state_with_pre_elaborated(state, sm, loopsettings):
    """Initialize pre-elaborated settings on state using a mock SM."""
    sm.get_elaborated_loopsettings_for_iter.side_effect = lambda i: _make_loopsettings(
        **{k: getattr(loopsettings, k) for k in ['prompt', 'neg_prompt', 'denoise_amt',
           'denoise_steps', 'cfg', 'seed', 'transforms', 'loras', 'canny', 'con_deltas',
           'clip', 'checkpoint']}
    )
    state.init_pre_elaborated(sm, 'test.json', {})
    # Reset side_effect so _handle_restart's call to _run_iteration works
    sm.get_elaborated_loopsettings_for_iter.side_effect = None
    sm.get_elaborated_loopsettings_for_iter.return_value = loopsettings


class TestRunIterationPauseDiscard:
    """In-flight iterations should be discarded (not saved) when paused."""

    def test_discards_when_paused(self, tmp_path):
        """_run_iteration returns False when state is PAUSED after compute."""
        state = LoopState(total_iterations=10, output_folder=str(tmp_path))
        image_store = FilesystemImageStore(str(tmp_path))
        loop_img_path = os.path.join(tmp_path, 'looper.png')
        _make_test_image().save(loop_img_path)
        log_file = io.StringIO()

        loopsettings = _make_loopsettings()
        engine, sm = _make_mocks(loopsettings)
        _init_state_with_pre_elaborated(state, sm, loopsettings)

        # Pause BEFORE calling _run_iteration (simulates pause arriving during compute)
        state.pause()

        saved = _run_iteration(
            engine=engine, sm=sm, iter=0, total_iter=10,
            loop_img_path=loop_img_path,
            log_file=log_file, state=state, image_store=image_store,
            used_seeds={},
        )

        assert saved is False
        # Engine still computed (can't cancel GPU work)
        engine.compute_iteration.assert_called_once()
        # Image should NOT be written to the store
        assert not image_store.has_image(get_loop_img_filename(1))

    def test_saves_when_running(self, tmp_path):
        """_run_iteration returns True when state is RUNNING."""
        state = LoopState(total_iterations=10, output_folder=str(tmp_path))
        image_store = FilesystemImageStore(str(tmp_path))
        loop_img_path = os.path.join(tmp_path, 'looper.png')
        _make_test_image().save(loop_img_path)
        log_file = io.StringIO()

        loopsettings = _make_loopsettings()
        engine, sm = _make_mocks(loopsettings)
        _init_state_with_pre_elaborated(state, sm, loopsettings)

        saved = _run_iteration(
            engine=engine, sm=sm, iter=0, total_iter=10,
            loop_img_path=loop_img_path,
            log_file=log_file, state=state, image_store=image_store,
            used_seeds={},
        )

        assert saved is True
        assert image_store.has_image(get_loop_img_filename(1))

    def test_always_save_ignores_pause(self, tmp_path):
        """_run_iteration with always_save=True saves even when paused."""
        state = LoopState(total_iterations=10, output_folder=str(tmp_path))
        image_store = FilesystemImageStore(str(tmp_path))
        loop_img_path = os.path.join(tmp_path, 'looper.png')
        _make_test_image().save(loop_img_path)
        log_file = io.StringIO()

        loopsettings = _make_loopsettings()
        engine, sm = _make_mocks(loopsettings)
        _init_state_with_pre_elaborated(state, sm, loopsettings)

        state.pause()

        saved = _run_iteration(
            engine=engine, sm=sm, iter=0, total_iter=10,
            loop_img_path=loop_img_path,
            log_file=log_file, state=state, image_store=image_store,
            used_seeds={}, always_save=True,
        )

        assert saved is True
        assert image_store.has_image(get_loop_img_filename(1))


class FakeEngine(WorkflowEngine):
    """Records the settings of each frame it is asked for, and can be told to block or fail."""

    def __init__(self):
        self.calls = []
        self.gate = threading.Event()   # clear this to hold a frame "on the GPU"
        self.gate.set()
        self.started = threading.Event()
        self.failure = None             # called with the settings; returns an exception or None

    def create_blank_image_for_model(self, output_paths):
        for path in output_paths:
            _make_test_image().save(path)

    def compute_iteration(self, image, loopsettings):
        self.calls.append(loopsettings)
        self.started.set()
        assert self.gate.wait(5)
        error = self.failure and self.failure(loopsettings)
        if error:
            raise error
        return _make_test_image()


class LoopRunner:
    """Runs the real loop on a thread, as the web UI does."""

    def __init__(self, tmp_path, sections):
        json_path = tmp_path / 'workflow.json'
        json_path.write_text(json.dumps({'all_settings': sections, 'version': 1}))
        total = sum(s['loop_iterations'] for s in sections)
        output = tmp_path / 'out'
        output.mkdir()
        self.engine = FakeEngine()
        self.store = FilesystemImageStore(str(output))
        self.state = LoopState(total, str(output), no_input_image=True)
        loop_img_path = str(tmp_path / 'looper.png')
        _make_test_image().save(loop_img_path)
        self.thread = threading.Thread(daemon=True, target=interactive_looper_main, kwargs=dict(
            engine=self.engine, loop_img_path=loop_img_path, output_folder=str(output),
            json_file=str(json_path), animation_file=None, animation_type='gif', animation_params={},
            log_file=io.StringIO(), state=self.state, image_store=self.store, no_input_image=True,
        ))

    def start(self):
        self.thread.start()
        return self

    def wait(self, condition, timeout=5):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, f"timed out; status {self.state.get_status()}, warning {self.state.get_warning()}"
            time.sleep(0.01)

    def wait_for_status(self, status):
        self.wait(lambda: self.state.get_status() == status)

    def frame_seeds(self):
        total = self.state.get_total_iterations()
        return [json.loads(self.state.get_settings(i))['seed'] for i in range(total)]


@pytest.fixture
def make_loop(tmp_path):
    runners = []

    def make(sections=None):
        runner = LoopRunner(tmp_path, sections or [{'loop_iterations': 6, 'prompt': 'a cat', 'denoise_amt': 0.5}])
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        runner.engine.gate.set()
        runner.state.request_stop()
        runner.state.resume()
        runner.thread.join(5)
        assert not runner.thread.is_alive()


@pytest.mark.filterwarnings("ignore")
class TestSeeds:
    def test_every_frame_gets_its_own_seed(self, make_loop):
        """Reusing one seed on every other frame burns its noise into the image."""
        loop = make_loop([{'loop_iterations': 8, 'prompt': 'a'}, {'loop_iterations': 8, 'prompt': 'b'}]).start()
        loop.wait_for_status(LoopStatus.COMPLETED)
        seeds = loop.frame_seeds()
        assert len(set(seeds)) == 16

    def test_workflow_seed_is_used_for_the_first_frame_of_its_section(self, make_loop):
        loop = make_loop([{'loop_iterations': 3, 'seed': 11}, {'loop_iterations': 3, 'seed': 22}]).start()
        loop.wait_for_status(LoopStatus.COMPLETED)
        seeds = loop.frame_seeds()
        assert (seeds[0], seeds[3]) == (11, 22)
        assert seeds.count(11) == seeds.count(22) == 1

    def test_restart_uses_a_new_seed_but_keeps_later_workflow_seeds(self, make_loop):
        loop = make_loop([{'loop_iterations': 3, 'seed': 11}, {'loop_iterations': 3, 'seed': 22}]).start()
        loop.wait_for_status(LoopStatus.COMPLETED)
        loop.state.request_restart(1)
        loop.wait(lambda: len(loop.engine.calls) == 12)
        loop.wait_for_status(LoopStatus.COMPLETED)
        seeds = loop.frame_seeds()
        assert seeds[0] != 11
        assert seeds[3] == 22


@pytest.mark.filterwarnings("ignore")
class TestPauseAndOverrides:
    def test_override_applies_to_the_frame_in_flight_even_after_a_quick_resume(self, make_loop):
        """The frame being computed used the old settings, so it must be redone."""
        loop = make_loop()
        loop.engine.gate.clear()
        loop.start()
        assert loop.engine.started.wait(5)
        loop.state.pause()
        loop.state.apply_frame_override(0, {'prompt': 'a dog'})
        loop.state.resume()
        loop.engine.gate.set()
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert [c.prompt for c in loop.engine.calls[:2]] == ['a cat', 'a dog']
        assert json.loads(loop.state.get_settings(0))['prompt'] == 'a dog'

    def test_overrides_survive_a_restart(self, make_loop):
        loop = make_loop().start()
        loop.wait_for_status(LoopStatus.COMPLETED)
        loop.state.apply_frame_override(2, {'denoise_amt': 0.99})
        loop.state.request_restart(3)
        loop.wait(lambda: len(loop.engine.calls) == 10)
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert loop.engine.calls[6].denoise_amt == 0.99
        assert loop.state.get_all_overridden_frames() == {2: ['denoise_amt']}
        assert loop.state.get_latest_image_index() == 6

    def test_pausing_a_finished_loop_does_nothing(self, make_loop):
        """Otherwise resuming would report it as running with nothing left to run."""
        loop = make_loop().start()
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert loop.state.pause() is False
        loop.state.resume()
        assert loop.state.get_status() == LoopStatus.COMPLETED


@pytest.mark.filterwarnings("ignore")
class TestFailures:
    def test_bad_settings_pause_the_loop_and_can_be_fixed(self, make_loop):
        """Retrying cannot fix a missing LoRA, so stop and say what is wrong."""
        loop = make_loop()
        loop.engine.failure = lambda ls: RuntimeError('lora not found') if ls.prompt == 'a cat' else None
        loop.start()
        loop.wait_for_status(LoopStatus.PAUSED)
        assert loop.state.get_warning() == 'Image 1 failed: lora not found'
        assert len(loop.engine.calls) == 1
        for i in range(6):
            loop.state.apply_frame_override(i, {'prompt': 'a dog'})
        loop.state.resume()
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert loop.state.get_warning() is None

    def test_restart_works_while_waiting_to_reconnect(self, make_loop):
        """The wait is 10 s or more, so this only passes in time if commands interrupt it."""
        loop = make_loop()
        loop.engine.failure = lambda ls: ConnectionError('refused') if len(loop.engine.calls) == 4 else None
        loop.start()
        loop.wait(lambda: 'Connection lost' in (loop.state.get_warning() or ''))
        loop.state.request_restart(2)
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert len(loop.engine.calls) == 4 + 5

    def test_losing_the_connection_during_a_restart_does_not_end_the_session(self, make_loop, monkeypatch):
        monkeypatch.setattr('interactive.interactive_loop.RECONNECT_BACKOFF_SECS', 0)
        loop = make_loop().start()
        loop.wait_for_status(LoopStatus.COMPLETED)
        loop.engine.failure = lambda ls: ConnectionError('refused') if len(loop.engine.calls) == 7 else None
        loop.state.request_restart(4)
        loop.wait(lambda: len(loop.engine.calls) == 6 + 1 + 3)
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert loop.state.get_error() is None

    def test_restart_from_a_missing_image_keeps_the_session_and_its_images(self, make_loop):
        loop = make_loop()
        loop.engine.failure = lambda ls: RuntimeError('stop here') if len(loop.engine.calls) == 4 else None
        loop.start()
        loop.wait_for_status(LoopStatus.PAUSED)
        loop.state.request_restart(500)
        loop.wait(lambda: 'Cannot restart' in (loop.state.get_warning() or ''))
        assert loop.state.get_latest_image_index() == 3
        loop.state.resume()
        loop.wait_for_status(LoopStatus.COMPLETED)
