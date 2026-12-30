"""Tests for the main loop: pausing, changes, restarts, takes, seeds, failures and unattended runs."""

import io
import json
import threading
import time

import pytest
from PIL import Image

from interactive.loop_state import LoopState, LoopStatus
from utils.event_log import EventLog
from utils.json_spec import SettingsManager
from utils.util import get_loop_img_filename
from workflow.looper_workflow import WorkflowEngine, looper_main, open_run


def _make_test_image(color='red'):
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
            _make_test_image().save(path)

    def compute_iteration(self, image, loopsettings):
        self.calls.append(loopsettings)
        self.started.set()
        assert self.gate.wait(5)
        error = self.failure and self.failure(loopsettings)
        if error:
            raise error
        return _make_test_image(self.color)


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
        self.error = None
        self.thread = threading.Thread(daemon=True, target=self._run, args=(unattended,))

    def _run(self, unattended):
        try:
            looper_main(
                engine=self.engine, loop_img_path=self.loop_img_path, animation_file=None, animation_type='gif',
                log_file=io.StringIO(), state=self.state, image_store=self.store, unattended=unattended)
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


    def test_a_seed_given_with_a_restart_is_used_once(self, make_loop):
        """For the image it was given for, whether the change is to that image or to its scene."""
        loop = make_loop().finish()
        loop.restart(3, frame_overrides={'seed': 77})
        assert (loop.frame_seeds()[2], loop.frame_seeds().count(77)) == (77, 1)
        loop.restart(5, scene_overrides={'seed': 88})
        assert (loop.frame_seeds()[4], loop.frame_seeds().count(88)) == (88, 1)

    def test_a_resumed_run_does_not_use_the_workflow_seed_again(self, make_loop):
        loop = make_loop([{'loop_iterations': 6, 'seed': 11}])
        for i in range(3):
            loop.store.write_image(get_loop_img_filename(i + 1), _make_test_image())
        looper_main(engine=loop.engine, loop_img_path=loop.loop_img_path, animation_file=None, animation_type='gif',
                    log_file=io.StringIO(), state=loop.state, image_store=loop.store, start_iter=3, unattended=True)
        assert len(loop.engine.calls) == 3
        assert 11 not in [call.seed for call in loop.engine.calls]


@pytest.mark.filterwarnings("ignore")
class TestPauseAndOverrides:
    def test_frame_in_flight_is_dropped_when_paused(self, make_loop):
        loop = make_loop()
        loop.engine.gate.clear()
        loop.start()
        assert loop.engine.started.wait(5)
        loop.state.pause()
        loop.engine.gate.set()
        time.sleep(0.1)
        assert loop.store.list_images() == []
        assert loop.state.get_latest_image_index() == 0
        loop.state.resume()
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert len(loop.engine.calls) == 7

    def test_pausing_right_after_a_restart_still_shows_the_new_image(self, make_loop):
        loop = make_loop().finish()
        loop.engine.gate.clear()
        loop.state.request_restart(3)
        loop.wait(lambda: len(loop.engine.calls) == 7)
        loop.state.pause()
        loop.engine.gate.set()
        loop.wait(lambda: loop.state.get_latest_image_index() == 3)
        time.sleep(0.1)
        assert (loop.state.get_status(), len(loop.engine.calls)) == (LoopStatus.PAUSED, 7)

    def test_change_made_while_running_applies_to_the_frame_in_flight(self, make_loop):
        loop = make_loop()
        loop.engine.gate.clear()
        loop.start()
        assert loop.engine.started.wait(5)
        loop.state.apply_scene_override(0, {'prompt': 'a dog'})
        loop.engine.gate.set()
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert [c.prompt for c in loop.engine.calls] == ['a cat'] + ['a dog'] * 6

    def test_change_to_a_later_image_does_not_disturb_the_frame_in_flight(self, make_loop):
        loop = make_loop()
        loop.engine.gate.clear()
        loop.start()
        assert loop.engine.started.wait(5)
        loop.state.apply_frame_override(4, {'prompt': 'a dog'})
        loop.engine.gate.set()
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert [c.prompt for c in loop.engine.calls] == ['a cat'] * 4 + ['a dog', 'a cat']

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
        assert loop.state.get_overridden_frames() == {2: ['denoise_amt']}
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
        monkeypatch.setattr('workflow.looper_workflow.RECONNECT_BACKOFF_SECS', 0)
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
        loop.wait(lambda: 'Cannot restart from image 500' in (loop.state.get_warning() or ''))
        assert loop.state.get_latest_image_index() == 3
        loop.state.resume()
        loop.wait_for_status(LoopStatus.COMPLETED)

    def test_failed_restart_leaves_every_image_in_place(self, make_loop, monkeypatch):
        """For example a full disk, or an image that another program has open on Windows."""
        loop = make_loop().finish()
        def refuse(filenames, folder):
            raise PermissionError('in use')
        monkeypatch.setattr(loop.store, 'move_images', refuse)
        loop.state.request_restart(3)
        loop.wait(lambda: 'in use' in (loop.state.get_warning() or ''))
        assert len(loop.store.list_images()) == 6
        assert loop.state.get_latest_image_index() == 6
        assert not list(loop.folder.glob('takes/*'))

    def test_unwritable_animation_does_not_end_the_session(self, make_loop, monkeypatch):
        loop = make_loop()
        monkeypatch.setattr('workflow.looper_workflow._write_animation', lambda *a: 1 / 0)
        looper_kwargs = dict(engine=loop.engine, loop_img_path=loop.loop_img_path, animation_file='x.gif', animation_type='gif',
                             log_file=io.StringIO(), state=loop.state, image_store=loop.store)
        loop.thread = threading.Thread(daemon=True, target=looper_main, kwargs=looper_kwargs)
        loop.finish()
        loop.wait(lambda: 'animation could not be written' in (loop.state.get_warning() or ''))
        loop.restart(6)
        assert loop.state.get_error() is None


@pytest.mark.filterwarnings("ignore")
class TestRestartWithChanges:
    SCENES = [{'loop_iterations': 6, 'prompt': 'a cat', 'cfg': 7.0, 'denoise_amt': 0.5}, {'loop_iterations': 4}]

    def test_changes_and_restart_are_one_step(self, make_loop):
        """The second scene inherits cfg from the first, but not the change to the rest of the first."""
        loop = make_loop(self.SCENES).finish()
        loop.restart(4, frame_overrides={'denoise_amt': 0.8}, scene_overrides={'cfg': '5 + n'})
        redone = loop.engine.calls[10:]
        assert [c.denoise_amt for c in redone] == [0.8] + [0.5] * 6
        assert [c.cfg for c in redone] == [8, 9, 10] + [7.0] * 4
        saved = json.loads((loop.folder / 'workflow.json').read_text())
        assert saved['frame_overrides'] == {'3': {'denoise_amt': 0.8}}
        assert saved['scene_overrides'] == {'3': {'cfg': '5 + n'}}

    @pytest.mark.parametrize('changes, cfg', [({}, 7.0), ({'scene_overrides': {'cfg': 3.0}}, 3.0)])
    def test_restart_while_running_drops_the_frame_in_flight(self, make_loop, changes, cfg):
        loop = make_loop(self.SCENES)
        loop.engine.failure = lambda ls: loop.engine.gate.clear() if len(loop.engine.calls) == 5 else None
        loop.start()
        loop.wait(lambda: len(loop.engine.calls) == 6)      # image 6 is on the GPU
        loop.state.request_restart(4, **changes)
        loop.engine.gate.set()
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert [c.cfg for c in loop.engine.calls[6:]] == [cfg] * 3 + [7.0] * 4
        assert loop.takes()['001']['images'] == 2           # 4 and 5 were finished, 6 was not

    def test_two_restarts_at_once_keep_the_changes_of_both(self, make_loop):
        loop = make_loop(self.SCENES).finish()
        loop.engine.gate.clear()
        loop.state.request_restart(8)
        loop.wait(lambda: len(loop.engine.calls) == 11)
        loop.state.request_restart(3, frame_overrides={'cfg': 1.0})
        loop.state.request_restart(2, frame_overrides={'cfg': 2.0})
        loop.engine.gate.set()
        loop.wait_for_status(LoopStatus.COMPLETED)
        assert [c.cfg for c in loop.engine.calls[11:14]] == [2.0, 1.0, 7.0]

    def test_resuming_later_gives_the_same_settings(self, make_loop, tmp_path):
        """A change to the rest of a scene must not spread to the start of the scene, or to the next one."""
        loop = make_loop(self.SCENES).finish()
        loop.restart(4, scene_overrides={'cfg': 9.0})
        before = [loop.state.begin_frame(i).cfg for i in range(10)]
        sm = SettingsManager(str(loop.folder / 'workflow.json'), {})
        resumed = LoopState(10, str(loop.folder))
        resumed.init_pre_elaborated(sm, str(loop.folder / 'workflow.json'))
        assert [resumed.begin_frame(i).cfg for i in range(10)] == before == [7.0] * 3 + [9.0] * 3 + [7.0] * 4

    def test_changing_the_rest_of_a_scene_replaces_later_changes_to_it(self, make_loop):
        state = make_loop(self.SCENES).state
        state.apply_scene_override(4, {'cfg': 1.0, 'denoise_amt': 0.9})
        state.apply_scene_override(2, {'cfg': 2.0})
        assert [state.begin_frame(i).cfg for i in range(7)] == [7.0] * 2 + [2.0] * 4 + [7.0]
        assert state.begin_frame(4).denoise_amt == 0.9
        assert state.get_overridden_scenes() == {2: ['cfg'], 4: ['denoise_amt']}
        assert state.get_raw_settings(5)['cfg'] == 2.0
        assert state.remove_scene_override(2) and not state.remove_scene_override(2)
        assert [state.begin_frame(i).cfg for i in range(7)] == [7.0] * 7


@pytest.mark.filterwarnings("ignore")
class TestTakesAndEvents:
    @pytest.mark.parametrize('use_zip', [False, True])
    def test_restart_keeps_the_old_images(self, make_loop, use_zip):
        loop = make_loop(use_zip=use_zip)
        loop.engine.color = 'blue'
        loop.finish()
        (loop.folder / 'mask.png').write_bytes(b'not a frame')
        loop.engine.color = 'green'
        loop.restart(5, frame_overrides={'cfg': 3.0}, by='muse', reason='lost the subject')
        loop.restart(6)

        assert loop.takes() == {
            '001': {'first_image': 5, 'images': 2, 'scene_overrides': {}, 'frame_overrides': {}},
            '002': {'first_image': 6, 'images': 1, 'scene_overrides': {}, 'frame_overrides': {'4': {'cfg': 3.0}}},
        }
        old = Image.open(loop.folder / 'takes' / '001' / 'loop_img_000005.png')
        assert old.getpixel((0, 0)) == (0, 0, 255)
        assert json.loads(old.text['looper_settings'])['prompt'] == 'a cat'
        assert [n for n in loop.store.list_images() if n.startswith('loop')] == [get_loop_img_filename(i) for i in range(1, 7)]
        assert loop.store.read_image(get_loop_img_filename(5)).getpixel((0, 0)) == (0, 128, 0)
        assert (loop.folder / 'mask.png').exists()

        first, second = loop.events('restart')
        del first['time'], second['time']
        assert first == {'event': 'restart', 'image': 5, 'take': 1, 'images': 2, 'set': {'cfg': 3.0},
                         'by': 'muse', 'reason': 'lost the subject'}
        assert second == {'event': 'restart', 'image': 6, 'take': 2, 'images': 1}

    def test_restarting_from_the_next_image_makes_no_take(self, make_loop):
        loop = make_loop()
        loop.engine.failure = lambda ls: RuntimeError('no') if len(loop.engine.calls) == 3 else None
        loop.start().wait_for_status(LoopStatus.PAUSED)
        loop.restart(3)
        assert loop.takes() == {}
        assert [e['event'] for e in loop.state.events.get()] == ['start', 'problem', 'restart', 'complete']

    def test_events_survive_a_crash_in_the_middle_of_a_line(self, tmp_path):
        log = EventLog(str(tmp_path))
        log.add('start', image=1)
        with open(tmp_path / 'events.jsonl', 'a') as f:
            f.write('{"event": "pau')
        EventLog(str(tmp_path)).add('reopen', image=4)
        again = EventLog(str(tmp_path))
        assert [e['event'] for e in again.get()] == ['start', 'reopen']
        assert [e['event'] for e in again.get(after=1)] == ['reopen']

    def test_a_missing_folder_does_not_stop_anything(self, tmp_path):
        log = EventLog(str(tmp_path / 'gone'))
        log.add('start')
        assert len(log) == 1


@pytest.mark.filterwarnings("ignore")
class TestUnattended:
    def test_returns_when_done_and_can_be_resumed_later(self, make_loop):
        loop = make_loop(unattended=True).start()
        loop.thread.join(5)
        assert not loop.thread.is_alive() and loop.error is None
        assert len(loop.store.list_images()) == 6
        assert (loop.folder / 'workflow.json').exists()

    def test_uses_changes_saved_in_the_workflow(self, tmp_path):
        """Batch mode used to ignore them."""
        path = tmp_path / 'saved.json'
        path.write_text(json.dumps({
            'all_settings': [{'loop_iterations': 3, 'prompt': 'a cat', 'cfg': 7.0}], 'version': 1,
            'frame_overrides': {'1': {'prompt': 'a dog'}}, 'formula_overrides': {'0': {'cfg': 4.0}},
        }))
        engine = FakeEngine()
        img = str(tmp_path / 'looper.png')
        state, store = open_run(engine, str(path), str(tmp_path / 'out'), None, {}, False, img)
        looper_main(engine=engine, loop_img_path=img, animation_file='x.gif', animation_type='gif',
                    log_file=io.StringIO(), state=state, image_store=store, unattended=True)
        assert [(c.prompt, c.cfg) for c in engine.calls] == [('a cat', 4.0), ('a dog', 4.0), ('a cat', 4.0)]
        assert (tmp_path / 'out' / 'x.gif').exists()

    def test_errors_are_raised(self, make_loop):
        """Nobody is there to fix them, so waiting would hang forever."""
        loop = make_loop(unattended=True)
        loop.engine.failure = lambda ls: RuntimeError('lora not found') if len(loop.engine.calls) == 3 else None
        loop.start().thread.join(5)
        assert str(loop.error) == 'lora not found'
        assert loop.events('problem')[0]['message'] == 'The run ended: lora not found'

    def test_rides_out_a_lost_connection_but_not_forever(self, make_loop, monkeypatch):
        monkeypatch.setattr('workflow.looper_workflow.RECONNECT_BACKOFF_SECS', 0)
        loop = make_loop(unattended=True)
        loop.engine.failure = lambda ls: ConnectionError('refused') if len(loop.engine.calls) in (2, 3) else None
        loop.start().thread.join(5)
        assert loop.error is None and len(loop.store.list_images()) == 6
        assert len(loop.events('problem')) == 1

    def test_gives_up_on_a_connection_that_stays_lost(self, make_loop, monkeypatch):
        monkeypatch.setattr('workflow.looper_workflow.RECONNECT_BACKOFF_SECS', 0)
        monkeypatch.setattr('workflow.looper_workflow.UNATTENDED_GIVE_UP_SECS', 0.05)
        loop = make_loop(unattended=True)
        loop.engine.failure = lambda ls: ConnectionError('refused')
        loop.start().thread.join(5)
        assert isinstance(loop.error, ConnectionError)
        assert len(loop.engine.calls) > 1

    def test_workflow_already_in_the_output_folder(self, tmp_path):
        path = tmp_path / 'w.json'
        path.write_text(json.dumps({'all_settings': [{'loop_iterations': 1}], 'version': 1}))
        open_run(FakeEngine(), str(path), str(tmp_path), None, {}, False, str(tmp_path / 'looper.png'))
        assert json.loads(path.read_text())['version'] == 1
