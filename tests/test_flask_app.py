import io
import json
import os
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from interactive.loop_state import LoopState, LoopStatus
from interactive.app_state import AppState
from interactive.flask_app import create_app
from supervisor.judge import JudgeConfig
from supervisor.supervisor import Supervisor
from utils.image_store import FilesystemImageStore, ZipImageStore
from utils.json_spec import SettingsManager


class _TestAppState:
    """Minimal AppState-like wrapper for tests that wraps a pre-existing LoopState."""

    def __init__(self, loop_state: LoopState, image_store=None, json_name: str = 'test.json', supervisor=None):
        self._supervisor = supervisor
        self._loop_state = loop_state
        self._image_store = image_store
        self._json_name = json_name

    def is_loop_running(self):
        return self._loop_state is not None

    def get_loop_state(self):
        return self._loop_state

    def get_current_json_name(self):
        return self._json_name

    def get_current_json_file(self):
        return self._json_name

    def get_current_output_folder(self):
        return self._loop_state.get_output_folder() if self._loop_state else None

    def get_image_store(self):
        return self._image_store

    def get_supervisor(self):
        return self._supervisor

    def get_judge_name(self):
        return 'muse' if self._supervisor else None

    def start_loop(self, json_file, output_folder=None):
        raise NotImplementedError("Not used in tests")

    def stop_loop(self):
        self._loop_state = None


@pytest.fixture
def app_and_state(tmp_path):
    state = LoopState(total_iterations=10, output_folder=str(tmp_path))
    image_store = FilesystemImageStore(str(tmp_path))
    app_state = _TestAppState(state, image_store=image_store)
    app = create_app(app_state)
    app.config['TESTING'] = True
    return app, state, tmp_path


class TestStatusEndpoint:
    def test_returns_initial_state(self, app_and_state):
        app, state, _ = app_and_state
        with app.test_client() as client:
            resp = client.get('/api/status')
            data = resp.get_json()
            assert resp.status_code == 200
            assert data['status'] == 'running'
            assert data['total_iterations'] == 10
            assert data['latest_image_index'] == 0
            assert data['current_iteration'] == 0
            assert data['error'] is None
            assert data['json_name'] == 'test.json'

    def test_reflects_state_changes(self, app_and_state):
        app, state, _ = app_and_state
        state.set_current_iteration(5)
        state.set_latest_image_index(6)
        state.pause()

        with app.test_client() as client:
            data = client.get('/api/status').get_json()
            assert data['status'] == 'paused'
            assert data['current_iteration'] == 5
            assert data['latest_image_index'] == 6

    def test_shows_error(self, app_and_state):
        app, state, _ = app_and_state
        state.set_error("something broke")

        with app.test_client() as client:
            data = client.get('/api/status').get_json()
            assert data['status'] == 'stopped'
            assert data['error'] == 'something broke'


class TestImageEndpoint:
    def test_image_not_found(self, app_and_state):
        app, _, _ = app_and_state
        with app.test_client() as client:
            resp = client.get('/api/image/999')
            assert resp.status_code == 404

    def test_image_found(self, app_and_state):
        app, state, tmp_path = app_and_state
        img = Image.new('RGB', (10, 10), color='red')
        img.save(str(tmp_path / 'loop_img_000001.png'))
        state.set_latest_image_index(1)

        with app.test_client() as client:
            resp = client.get('/api/image/1')
            assert resp.status_code == 200
            assert resp.content_type == 'image/png'

    def test_starting_image(self, app_and_state):
        app, _, tmp_path = app_and_state
        img = Image.new('RGB', (10, 10), color='blue')
        img.save(str(tmp_path / 'loop_img_000000.png'))

        with app.test_client() as client:
            resp = client.get('/api/image/0')
            assert resp.status_code == 200


class TestSettingsEndpoint:
    def test_starting_image_settings(self, app_and_state):
        app, _, _ = app_and_state
        with app.test_client() as client:
            resp = client.get('/api/settings/0')
            data = resp.get_json()
            assert resp.status_code == 200
            assert 'Starting image' in data['settings']

    def test_stored_settings(self, app_and_state):
        app, state, _ = app_and_state
        state.store_settings(0, '{"seed": 42, "prompt": "test"}')

        with app.test_client() as client:
            resp = client.get('/api/settings/1')  # file index 1 = iteration 0
            data = resp.get_json()
            assert resp.status_code == 200
            assert data['settings'] == '{"seed": 42, "prompt": "test"}'

    def test_missing_settings(self, app_and_state):
        app, _, _ = app_and_state
        with app.test_client() as client:
            resp = client.get('/api/settings/99')
            assert resp.status_code == 404


class TestPauseResumeEndpoints:
    def test_pause(self, app_and_state):
        app, state, _ = app_and_state
        with app.test_client() as client:
            resp = client.post('/api/pause')
            assert resp.status_code == 200
            assert state.get_status() == LoopStatus.PAUSED

    def test_resume(self, app_and_state):
        app, state, _ = app_and_state
        state.pause()
        with app.test_client() as client:
            resp = client.post('/api/resume')
            assert resp.status_code == 200
            assert state.get_status() == LoopStatus.RUNNING


class TestRestartEndpoint:
    def test_restart_valid(self, app_and_state):
        app, state, _ = app_and_state
        state.set_latest_image_index(5)
        with app.test_client() as client:
            resp = client.post('/api/restart',
                data=json.dumps({'from_image_index': 5}),
                content_type='application/json')
            assert resp.status_code == 200
            data = resp.get_json()
            assert data['from_image_index'] == 5

    def test_restart_invalid_index_zero(self, app_and_state):
        app, _, _ = app_and_state
        with app.test_client() as client:
            resp = client.post('/api/restart',
                data=json.dumps({'from_image_index': 0}),
                content_type='application/json')
            assert resp.status_code == 400

    def test_restart_missing_index(self, app_and_state):
        app, _, _ = app_and_state
        with app.test_client() as client:
            resp = client.post('/api/restart',
                data=json.dumps({}),
                content_type='application/json')
            assert resp.status_code == 400

    def test_restart_from_paused_resumes_loop(self, app_and_state):
        app, state, _ = app_and_state
        state.set_latest_image_index(5)
        state.pause()
        with app.test_client() as client:
            client.post('/api/restart',
                data=json.dumps({'from_image_index': 3}),
                content_type='application/json')
            # State should be RUNNING (resume was called to unblock the loop)
            assert state.get_status() == LoopStatus.RUNNING
            # But the restart request should still be set
            assert state.get_and_clear_restart_request().image == 3


@pytest.fixture
def app_with_overrides(tmp_path):
    """Fixture that provides an app with pre-elaborated state for override tests."""
    # Create a real JSON file so persist_overrides() can read it
    json_path = str(tmp_path / 'workflow.json')
    with open(json_path, 'w') as f:
        json.dump({"all_settings": [{"loop_iterations": 10, "denoise_amt": 0.5}], "version": 1}, f, indent=4)
    output_dir = str(tmp_path / 'output')
    os.makedirs(output_dir)
    state = LoopState(total_iterations=10, output_folder=output_dir)
    sm = SettingsManager(json_path, {})
    state.init_pre_elaborated(sm, json_path)
    image_store = FilesystemImageStore(output_dir)
    app_state = _TestAppState(state, image_store=image_store)
    app = create_app(app_state)
    app.config['TESTING'] = True
    return app, state


def _post(client, url, **body):
    resp = client.post(url, data=json.dumps(body), content_type='application/json')
    return resp.status_code, resp.get_json()


class TestSupervisor:
    @pytest.fixture
    def client(self, app_with_overrides):
        _, state = app_with_overrides
        judge = SimpleNamespace(config=JudgeConfig(url='http://judge'), share=False, release=lambda for_good: None)
        supervisor = Supervisor(state, None, judge)
        app = create_app(_TestAppState(state, supervisor=supervisor))
        with app.test_client() as client:
            client.state = state
            yield client

    def test_can_be_turned_on_and_off(self, client):
        shown = client.get('/api/status').get_json()['supervisor']
        assert (shown['name'], shown['on'], shown['status'], shown['every']) == ('muse', False, 'off', 25)

        code, shown = _post(client, '/api/supervisor', on=True, every=12, then='continue')
        assert code == 200 and shown['on'] and (shown['every'], shown['tries'], shown['then']) == (12, 3, 'continue')
        assert client.state.events.get()[-1].items() >= {'event': 'supervise', 'on': True, 'every': 12, 'by': 'person'}.items()

        code, shown = _post(client, '/api/supervisor', on=False)
        assert code == 200 and not shown['on'] and client.state.events.get()[-1]['on'] is False

    @pytest.mark.parametrize('bad', [{'every': 1}, {'tries': 'many'}, {'then': 'stop'}])
    def test_bad_options_change_nothing(self, client, bad):
        code, answer = _post(client, '/api/supervisor', on=True, **bad)
        assert code == 400 and next(iter(bad)) in answer['error']
        assert not client.get('/api/status').get_json()['supervisor']['on']

    def test_a_change_by_a_person_makes_it_stand_by(self, client):
        _post(client, '/api/supervisor', on=True)
        _post(client, '/api/override/scene', iteration=2, overrides={'cfg': 5})
        assert client.get('/api/status').get_json()['supervisor']['status'] == 'standing_by'
        _post(client, '/api/supervisor', on=True)
        assert client.get('/api/status').get_json()['supervisor']['status'] == 'watching'

    def test_without_a_judge(self, app_with_overrides):
        app, _ = app_with_overrides
        with app.test_client() as client:
            assert client.get('/api/status').get_json()['supervisor'] is None
            assert client.get('/api/app-status').get_json()['supervisor'] is None
            assert _post(client, '/api/supervisor', on=True)[0] == 503


@pytest.mark.filterwarnings("ignore")
class TestOverrideValidation:
    """Mistakes must be reported when they are made, not when the frame is generated."""

    @pytest.mark.parametrize('overrides, message', [
        ({'transforms': [{'name': 'zoom_inn', 'zoom_amt': 0.1}]}, "Unknown transform 'zoom_inn'"),
        ({'transforms': [{'name': 'zoom_in'}]}, 'missing required params'),
        ({'transforms': [{'name': 'zoom_in', 'zoom_amt': '0.1*q'}]}, 'undefined variable: q'),
        ({'denoise_amt': '0.1*q'}, 'undefined variable: q'),
        ({'cfg': 'print'}, 'undefined variable: print'),
        ({'canny': {'low_thresh': 0.1, 'high_thresh': 0.2, 'strength': -1}}, 'must not be negative'),
        ({'prompt': 7}, 'prompt'),
        ({'nonsense': 1}, 'not allowed'),
    ])
    @pytest.mark.parametrize('mode', ['frame', 'scene'])
    def test_bad_values_are_rejected_and_nothing_changes(self, app_with_overrides, mode, overrides, message):
        app, state = app_with_overrides
        state.pause()
        before = state.begin_frame(1).to_dict()
        with app.test_client() as client:
            status, data = _post(client, f'/api/override/{mode}', iteration=1, overrides=overrides)
        assert status == 400
        assert message in data['error']
        assert state.begin_frame(1).to_dict() == before

    def test_bad_change_in_a_restart_stops_all_of_it(self, app_with_overrides):
        """The good half must not be applied, and nothing may be made again."""
        app, state = app_with_overrides
        state.set_latest_image_index(5)
        with app.test_client() as client:
            for changes in ({'overrides': {'cfg': 5}, 'scene_overrides': {'denoise_amt': 'q'}},
                            {'overrides': {'goal': 'a dog'}, 'scene_overrides': {'cfg': 5}},
                            {'overrides': {'loop_iterations': 500}}, {'scene_overrides': 'cfg=5'}):
                assert _post(client, '/api/restart', from_image_index=3, **changes)[0] == 400
        assert state.get_and_clear_restart_request() is None
        assert state.get_overridden_frames() == state.get_overridden_scenes() == {}

    def test_expression_in_a_frame_override_is_evaluated_for_that_frame(self, app_with_overrides):
        app, state = app_with_overrides
        state.pause()
        with app.test_client() as client:
            assert _post(client, '/api/override/frame', iteration=4, overrides={'denoise_amt': '0.1*n'})[0] == 200
        assert state.begin_frame(4).denoise_amt == 0.4
        assert state.begin_frame(5).denoise_amt == 0.5

    def test_a_morph_is_for_the_rest_of_a_scene(self, app_with_overrides):
        app, state = app_with_overrides
        client = app.test_client()
        change = {'iteration': 1, 'overrides': {'morph': 3}}
        refused = client.post('/api/override/frame', json=change)
        assert refused.status_code == 400 and 'morph' in refused.get_json()['error']
        assert client.post('/api/override/scene', json=change).status_code == 200
        assert client.get('/api/settings/3').get_json()['morph'] == {'step': 2, 'length': 3}
        assert client.get('/api/settings/1').get_json()['morph'] is None

    def test_a_run_starts_with_the_morph_that_was_asked_for(self, app_with_overrides, monkeypatch, tmp_path):
        app, _ = app_with_overrides
        asked = {}
        monkeypatch.setattr(_TestAppState, 'is_loop_running', lambda self: False)
        monkeypatch.setattr(_TestAppState, 'start_loop', lambda self, *args, **options: asked.update(options) or {})
        app.test_client().post('/api/start', json={'json_file': 'w.json', 'morph': 8})
        assert asked['morph'] == 8

    def test_iteration_out_of_range(self, app_with_overrides):
        app, state = app_with_overrides
        state.pause()
        with app.test_client() as client:
            assert _post(client, '/api/override/frame', iteration=10, overrides={'cfg': 5})[0] == 400

    def test_allowed_after_the_run_completes(self, app_with_overrides):
        """So that a finished run can still be adjusted and rerolled."""
        app, state = app_with_overrides
        state.set_status(LoopStatus.COMPLETED)
        with app.test_client() as client:
            assert _post(client, '/api/override/frame', iteration=1, overrides={'cfg': 5})[0] == 200


class TestCommandChecks:
    def test_restart_beyond_the_latest_image_is_rejected(self, app_and_state):
        app, state, _ = app_and_state
        state.set_latest_image_index(4)
        with app.test_client() as client:
            assert _post(client, '/api/restart', from_image_index=6)[0] == 400
            assert _post(client, '/api/restart', from_image_index=5)[0] == 200

    def test_pausing_a_finished_loop_is_rejected(self, app_and_state):
        app, state, _ = app_and_state
        state.set_status(LoopStatus.COMPLETED)
        with app.test_client() as client:
            assert _post(client, '/api/pause')[0] == 409

    def test_active_run_cannot_be_deleted(self, app_and_state, monkeypatch):
        app, _, tmp_path = app_and_state
        monkeypatch.setattr('interactive.flask_app._get_output_dir', lambda: str(tmp_path.parent))
        with app.test_client() as client:
            assert client.delete(f'/api/output-folders/{tmp_path.name}').status_code == 409
        assert tmp_path.exists()

    def test_workflow_outside_the_user_folder_cannot_be_deleted(self, app_and_state, monkeypatch):
        """'user_backup' starts with 'user' but is a different folder."""
        app, _, tmp_path = app_and_state
        monkeypatch.setattr('interactive.flask_app._get_data_dir', lambda: str(tmp_path))
        (tmp_path / 'user').mkdir()
        (tmp_path / 'user_backup').mkdir()
        victim = tmp_path / 'user_backup' / 'a.json'
        victim.write_text('{}')
        with app.test_client() as client:
            for path in (str(victim), str(tmp_path / 'user' / '..' / 'user_backup' / 'a.json')):
                resp = client.delete('/api/workflows', data=json.dumps({'path': path}), content_type='application/json')
                assert resp.status_code == 403
        assert victim.exists()


class TestExport:
    @pytest.mark.parametrize('store_class', [FilesystemImageStore, ZipImageStore])
    def test_export_works_for_both_kinds_of_storage(self, tmp_path, store_class):
        state = LoopState(total_iterations=3, output_folder=str(tmp_path))
        store = store_class(str(tmp_path))
        for i in range(3):
            store.write_image(f'loop_img_{i:06}.png', Image.new('RGB', (32, 32), (i * 80, 0, 0)))
        app = create_app(_TestAppState(state, image_store=store))
        with app.test_client() as client:
            assert _post(client, '/api/export', format='gif', filename='x')[0] == 200
            deadline = time.monotonic() + 10
            while state.get_export_status() == 'running' and time.monotonic() < deadline:
                time.sleep(0.02)
        assert (state.get_export_status(), state.get_export_error()) == ('done', None)
        assert (tmp_path / 'x.gif').exists()


class TestWhatThePagesNeed:
    def test_thumbnail_is_scaled_and_never_enlarged(self, app_and_state):
        app, _, tmp_path = app_and_state
        Image.new('RGB', (200, 100)).save(tmp_path / 'loop_img_000001.png')
        client = app.test_client()
        for asked, expected in ((80, (80, 40)), (4000, (200, 100))):
            resp = client.get(f'/api/image/1?width={asked}')
            assert resp.mimetype == 'image/jpeg'
            assert Image.open(io.BytesIO(resp.data)).size == expected

    def test_scenes_have_a_position_and_title(self, app_with_overrides):
        app = app_with_overrides[0]
        scenes = app.test_client().get('/api/scenes').get_json()['scenes']
        assert scenes[0]['start'] == 1
        assert all(b['start'] == a['start'] + a['length'] for a, b in zip(scenes, scenes[1:]))
        assert all(isinstance(s['title'], str) for s in scenes)

    def test_workflow_list_reports_broken_and_suspicious_files(self, app_and_state, monkeypatch):
        app, _, tmp_path = app_and_state
        monkeypatch.setattr('interactive.flask_app._get_data_dir', lambda: str(tmp_path / 'data'))
        (tmp_path / 'data').mkdir()
        scene = {'loop_iterations': 4, 'prompt': 'a cat, vivid', 'denoise_amt': 0.5, 'seed': 1}
        files = {
            'good.json': [scene],
            'broken.json': [{**scene, 'cfg': 'nope(n)'}],
            'hot.json': [scene, {**scene, 'denoise_amt': '0.5 + 0.2*n'}],
        }
        for name, settings in files.items():
            (tmp_path / 'data' / name).write_text(json.dumps({'all_settings': settings, 'version': 1}))
        found = {w['name']: w for w in app.test_client().get('/api/workflows').get_json()['workflows']}
        assert found['good.json']['scenes'] == [{'start': 1, 'length': 4, 'title': 'a cat', 'goal': 'a cat, vivid'}]
        assert (found['good.json']['error'], found['good.json']['warnings']) == (None, [])
        assert 'nope' in found['broken.json']['error']
        assert found['hot.json']['error'] is None
        assert found['hot.json']['warnings'][0].startswith('Scene 2: denoise reaches 1.90')


@pytest.mark.filterwarnings("ignore")
class TestChangesAndEvents:
    def test_changes_are_accepted_while_running_and_can_be_taken_back(self, app_with_overrides):
        app, state = app_with_overrides
        client = app.test_client()
        assert state.get_status() == LoopStatus.RUNNING
        assert _post(client, '/api/override/frame', iteration=1, overrides={'cfg': 10})[0] == 200
        assert _post(client, '/api/override/scene', iteration=4, overrides={'denoise_amt': '0.1 + 0.1*(n-offset)'})[0] == 200
        assert client.get('/api/overrides').get_json() == {'frames': {'1': ['cfg']}, 'scenes': {'4': ['denoise_amt']}}
        assert [round(state.begin_frame(i).denoise_amt, 3) for i in (3, 4, 5)] == [0.5, 0.5, 0.6]
        assert client.get('/api/settings/6/raw').get_json()['raw_settings']['denoise_amt'] == '0.1 + 0.1*(n-offset)'
        assert client.get('/api/settings/4/raw').get_json()['raw_settings']['denoise_amt'] == 0.5
        for url in ('/api/override/scene/4', '/api/override/scene/4', '/api/override/frame/1'):
            assert client.delete(url).status_code == 200
        assert client.get('/api/overrides').get_json() == {'frames': {}, 'scenes': {}}
        kinds = [(e['event'], e['image'], e['by']) for e in client.get('/api/events').get_json()['events']]
        assert kinds == [('change', 2, 'person'), ('change', 5, 'person'), ('undo', 5, 'person'), ('undo', 2, 'person')]

    def test_restart_with_changes(self, app_with_overrides):
        app, state = app_with_overrides
        state.set_latest_image_index(5)
        client = app.test_client()
        status, _ = _post(client, '/api/restart', from_image_index=3, overrides={'denoise_amt': 0.8},
                          scene_overrides={'cfg': 8}, reason='lost the subject', by='muse')
        assert status == 200
        assert (state.begin_frame(2).denoise_amt, state.begin_frame(9).denoise_amt, state.begin_frame(9).cfg) == (0.8, 0.5, 8)
        request = state.get_and_clear_restart_request()
        assert request.image == 3
        assert request.details == {'set': {'denoise_amt': 0.8}, 'set_scene': {'cfg': 8}, 'by': 'muse', 'reason': 'lost the subject'}
        assert request.overrides_before == {'scene_overrides': {}, 'frame_overrides': {}}

    def test_pausing_twice_is_one_event(self, app_with_overrides):
        app, _ = app_with_overrides
        client = app.test_client()
        for url in ('/api/pause', '/api/pause', '/api/resume', '/api/resume'):
            assert client.post(url).status_code == 200
        assert [e['event'] for e in client.get('/api/events').get_json()['events']] == ['pause', 'resume']
        assert client.get('/api/status').get_json()['event_count'] == 2
        assert len(client.get('/api/events?after=1').get_json()['events']) == 1
