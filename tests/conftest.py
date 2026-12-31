"""The real loop on a thread, with a stand-in for the image model. Shared by the tests that need a run."""

import io
import json
import threading
import time

import pytest
from PIL import Image

from interactive.loop_state import LoopStatus
from workflow.looper_workflow import WorkflowEngine, looper_main, open_run


def make_test_image(color='red'):
    return Image.new('RGB', (64, 64), color=color)


class FakeEngine(WorkflowEngine):
    """Records the settings of each frame it is asked for, and can be told to block or fail."""

    def __init__(self):
        self.calls = []
        self.gate = threading.Event()   # clear this to hold a frame "on the GPU"
        self.gate.set()
        self.started = threading.Event()
        self.failure = None             # called with the settings; returns an exception or None
        self.color = 'red'

    def create_blank_image_for_model(self, output_paths):
        for path in output_paths:
            make_test_image().save(path)

    def resize_images_for_model(self, input_path, output_paths):
        for path in output_paths:
            Image.open(input_path).resize((64, 64)).save(path)

    def compute_iteration(self, image, loopsettings):
        self.calls.append(loopsettings)
        self.started.set()
        assert self.gate.wait(5)
        error = self.failure and self.failure(loopsettings)
        if error:
            raise error
        return make_test_image(self.color)


class LoopRunner:
    """Runs the real loop on a thread, as the web UI does."""

    def __init__(self, tmp_path, sections, use_zip=False, unattended=False):
        json_path = tmp_path / 'workflow.json'
        json_path.write_text(json.dumps({'all_settings': sections, 'version': 1}))
        self.folder = tmp_path / 'out'
        self.engine = FakeEngine()
        self.loop_img_path = str(tmp_path / 'looper.png')
        self.state, self.store = open_run(
            self.engine, str(json_path), str(self.folder), None, {}, use_zip, self.loop_img_path)
        self.supervisor = None
        self.error = None
        self.thread = threading.Thread(daemon=True, target=self._run, args=(unattended,))

    def _run(self, unattended):
        try:
            looper_main(
                engine=self.engine, loop_img_path=self.loop_img_path, animation_file=None, animation_type='gif',
                log_file=io.StringIO(), state=self.state, image_store=self.store, unattended=unattended,
                supervisor=self.supervisor)
        except Exception as e:
            self.error = e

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

    def finish(self):
        self.start()
        self.wait_for_status(LoopStatus.COMPLETED)
        return self

    def restart(self, image, **changes):
        """Restart from an image and wait until the run is complete again."""
        expected = len(self.engine.calls) + self.state.get_total_iterations() - image + 1
        self.state.request_restart(image, **changes)
        self.wait(lambda: len(self.engine.calls) == expected and self.state.get_status() == LoopStatus.COMPLETED)

    def events(self, kind):
        return [e for e in self.state.events.get() if e['event'] == kind]

    def takes(self):
        return {p.parent.name: json.loads(p.read_text()) for p in sorted(self.folder.glob('takes/*/take.json'))}

    def frame_seeds(self):
        total = self.state.get_total_iterations()
        return [json.loads(self.state.get_settings(i))['seed'] for i in range(total)]


@pytest.fixture
def make_loop(tmp_path):
    runners = []

    def make(sections=None, **kwargs):
        runner = LoopRunner(tmp_path, sections or [{'loop_iterations': 6, 'prompt': 'a cat', 'denoise_amt': 0.5}], **kwargs)
        runners.append(runner)
        return runner

    yield make
    for runner in runners:
        runner.engine.gate.set()
        runner.state.request_stop()
        runner.state.resume()
        if runner.thread.ident:
            runner.thread.join(5)
        assert not runner.thread.is_alive()
