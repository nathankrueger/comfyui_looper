import gc
import glob
import io
import json as json_mod
import os
import re
import shutil
import threading
import zipfile
from PIL import Image
from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename
from interactive.loop_state import LoopState, LoopStatus
from interactive.app_state import AppState
from image_processing.animator import make_animation, get_image_paths
from utils.json_spec import (
    EMPTY_OBJECT, EMPTY_LIST, OverrideError, SettingsManager,
    parse_overrides, serialize_override_value,
)
from utils.util import get_loop_img_filename

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}


def _strip_json_comments(text: str) -> str:
    """Remove single-line // comments from JSON text (same as SettingsManager)."""
    return re.sub(r'^\s*//.*$', '', text, flags=re.MULTILINE)


def _is_within(path: str, directory: str) -> bool:
    """Whether a path is inside a directory, after resolving any '..' and links."""
    path, directory = os.path.realpath(path), os.path.realpath(directory)
    return path != directory and os.path.commonpath([path, directory]) == directory


def _get_data_dir() -> str:
    """Return the path to the data/ directory at project root."""
    # interactive/flask_app.py -> interactive/ -> comfyui_looper/ -> project root
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'data')


def _get_output_dir() -> str:
    """Return the path to the output/ directory at project root."""
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'output')


def _describe_scenes(sm: SettingsManager) -> list[dict]:
    """Where each scene starts (as an image number), how long it is, what it shows and what it should show."""
    scenes = []
    for i, ls in enumerate(sm.workflow.all_settings):
        prompt = sm.get_setting_for_iter('prompt', ls.offset) or ''
        scenes.append({
            'start': ls.offset + 1,
            'length': ls.loop_iterations,
            'title': prompt.split(',')[0].strip()[:60],
            'goal': sm.get_goal(i),
        })
    return scenes


def create_app(app_state: AppState) -> Flask:
    app = Flask(__name__, static_folder='static', static_url_path='/static')

    def _require_loop_state():
        """Return the active LoopState or None. Caller should check and return 503."""
        return app_state.get_loop_state()

    def _who() -> dict:
        """Who is asking and why, for the event log. The pages say neither, so that means a person."""
        data = request.get_json(silent=True) or {}
        return {'by': str(data.get('by') or 'person'), 'reason': str(data.get('reason') or '')}

    # --- Routing ---

    @app.route('/')
    def index():
        if app_state.is_loop_running():
            return send_from_directory(app.static_folder, 'index.html')
        else:
            return send_from_directory(app.static_folder, 'picker.html')

    # --- App-level status ---

    @app.route('/api/app-status')
    def api_app_status():
        return jsonify({
            'loop_running': app_state.is_loop_running(),
            'json_file': app_state.get_current_json_name(),
            'output_folder': app_state.get_current_output_folder(),
            'supervisor': app_state.get_judge_name(),
        })

    # --- Workflow management ---

    @app.route('/api/workflows')
    def api_workflows():
        data_dir = _get_data_dir()
        user_dir = os.path.join(data_dir, 'user')
        workflows = []

        def _scan_dir(directory, source_label):
            if not os.path.isdir(directory):
                return
            for f in sorted(os.listdir(directory)):
                if not f.endswith('.json'):
                    continue
                full_path = os.path.join(directory, f)
                if not os.path.isfile(full_path):
                    continue
                total, scenes, problems, morph, error = None, [], [], None, None
                try:
                    sm = SettingsManager(full_path, {})
                    sm.validate()
                    total = sm.get_total_iterations()
                    scenes = _describe_scenes(sm)
                    problems = sm.get_warnings()
                    morph = sm.workflow.morph
                except Exception as e:
                    error = str(e) or type(e).__name__
                workflows.append({
                    'name': f,
                    'path': full_path,
                    'total_iterations': total,
                    'scenes': scenes,
                    'warnings': problems,
                    'morph': morph,
                    'error': error,
                    'source': source_label,
                })

        _scan_dir(data_dir, 'built-in')
        _scan_dir(user_dir, 'user')
        return jsonify({'workflows': workflows})

    @app.route('/api/start', methods=['POST'])
    def api_start():
        if app_state.is_loop_running():
            return jsonify({'error': 'Loop already running'}), 409
        data = request.get_json()
        json_file = data.get('json_file')
        if not json_file:
            return jsonify({'error': 'json_file required'}), 400
        output_folder = data.get('output_folder') or None
        input_img = data.get('input_img')  # None=CLI default, ""=txt2img, path=use image
        # Validate image path if provided and non-empty
        if input_img:
            if not _is_within(input_img, os.path.join(_get_data_dir(), 'img')) or not os.path.isfile(input_img):
                return jsonify({'error': 'Invalid input image path'}), 400
        try:
            result = app_state.start_loop(json_file, output_folder, input_img=input_img,
                                          supervise=data.get('supervise'), morph=data.get('morph'),
                                          rehearse=bool(data.get('rehearse')))
            return jsonify(result)
        except Exception as e:
            msg = str(e) or f"{type(e).__name__} (no details)"
            return jsonify({'error': msg}), 500

    @app.route('/api/reset', methods=['POST'])
    def api_reset():
        app_state.stop_loop()
        return jsonify({'status': 'stopped'})

    # --- Resume from previous output folder ---

    @app.route('/api/output-folders')
    def api_output_folders():
        """List output folders that can be resumed (have a JSON file + images)."""
        output_dir = _get_output_dir()
        if not os.path.isdir(output_dir):
            return jsonify([])
        folders = []
        for name in os.listdir(output_dir):
            d = os.path.join(output_dir, name)
            if not os.path.isdir(d):
                continue
            # Find workflow JSON files (skip hidden files)
            json_files = [f for f in os.listdir(d)
                          if f.endswith('.json') and not f.startswith('.')]
            if not json_files:
                continue
            # Count images
            zip_path = os.path.join(d, 'images.zip')
            if os.path.exists(zip_path):
                try:
                    with zipfile.ZipFile(zip_path) as z:
                        frame_count = len([n for n in z.namelist()
                                           if n.startswith('loop_img_')])
                except Exception:
                    frame_count = 0
            else:
                frame_count = len(glob.glob(os.path.join(d, 'loop_img_*.png')))
            if frame_count == 0:
                continue
            folders.append({
                'name': name,
                'frame_count': frame_count,
                'json_name': json_files[0],
            })
        # Sort by modification time, newest first
        folders.sort(key=lambda f: os.path.getmtime(os.path.join(output_dir, f['name'])),
                     reverse=True)
        return jsonify(folders)

    @app.route('/api/output-folders/<name>/thumbnail')
    def api_output_folder_thumbnail(name: str):
        """Serve the latest image from a specific output folder."""
        output_dir = _get_output_dir()
        folder = os.path.join(output_dir, name)
        if not os.path.isdir(folder):
            return jsonify({'error': 'Folder not found'}), 404
        # Prevent path traversal
        if os.path.abspath(folder) != os.path.join(os.path.abspath(output_dir), name):
            return jsonify({'error': 'Invalid folder name'}), 400

        zip_path = os.path.join(folder, 'images.zip')
        if os.path.exists(zip_path):
            try:
                with zipfile.ZipFile(zip_path) as z:
                    loop_imgs = sorted([n for n in z.namelist()
                                        if n.startswith('loop_img_')])
                    if not loop_imgs:
                        return jsonify({'error': 'No images'}), 404
                    image_bytes = z.read(loop_imgs[-1])
                    return send_file(io.BytesIO(image_bytes), mimetype='image/png')
            except Exception:
                return jsonify({'error': 'Failed to read zip'}), 500
        else:
            pngs = sorted(glob.glob(os.path.join(folder, 'loop_img_*.png')))
            if not pngs:
                return jsonify({'error': 'No images'}), 404
            return send_file(pngs[-1], mimetype='image/png')

    @app.route('/api/output-folders/<name>', methods=['DELETE'])
    def api_delete_output_folder(name: str):
        """Delete an output folder permanently."""
        output_dir = _get_output_dir()
        folder = os.path.join(output_dir, name)
        if not os.path.isdir(folder):
            return jsonify({'error': 'Folder not found'}), 404
        # Prevent path traversal
        if os.path.abspath(folder) != os.path.join(os.path.abspath(output_dir), name):
            return jsonify({'error': 'Invalid folder name'}), 400
        current = app_state.get_current_output_folder()
        if current and os.path.realpath(current) == os.path.realpath(folder):
            return jsonify({'error': 'This run is active. Stop it first.'}), 409
        shutil.rmtree(folder)
        return jsonify({'status': 'deleted'})

    @app.route('/api/resume-run', methods=['POST'])
    def api_resume_run():
        """Resume a previous loop from an output folder. Starts paused."""
        if app_state.is_loop_running():
            return jsonify({'error': 'Loop already running'}), 409
        data = request.get_json()
        folder_name = data.get('folder_name')
        if not folder_name:
            return jsonify({'error': 'folder_name required'}), 400
        try:
            result = app_state.resume_loop(folder_name)
            return jsonify(result)
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    @app.route('/api/workflows/clone', methods=['POST'])
    def api_clone_workflow():
        data = request.get_json()
        source = data.get('source')
        new_name = data.get('name', '').strip()
        content = data.get('content')  # optional edited JSON content

        if not new_name:
            return jsonify({'error': 'name is required'}), 400
        if not source and content is None:
            return jsonify({'error': 'source or content is required'}), 400

        # Sanitize name
        new_name = re.sub(r'[^\w\-.]', '_', new_name)
        if not new_name.endswith('.json'):
            new_name += '.json'

        data_dir = _get_data_dir()
        user_dir = os.path.join(data_dir, 'user')
        os.makedirs(user_dir, exist_ok=True)
        dest_path = os.path.join(user_dir, new_name)

        if os.path.exists(dest_path):
            return jsonify({'error': f'File already exists: {new_name}'}), 409

        if content is not None:
            # Validate JSON
            try:
                json_mod.loads(_strip_json_comments(content))
            except json_mod.JSONDecodeError as e:
                return jsonify({'error': f'Invalid JSON: {e}'}), 400
            with open(dest_path, 'w', encoding='utf-8') as f:
                f.write(content)
        else:
            # Find source in data/ or data/user/
            source_basename = os.path.basename(source)
            source_path = os.path.join(data_dir, source_basename)
            if not os.path.isfile(source_path):
                source_path = os.path.join(user_dir, source_basename)
            if not os.path.isfile(source_path):
                return jsonify({'error': f'Source file not found: {source}'}), 404
            shutil.copy2(source_path, dest_path)

        return jsonify({'status': 'ok', 'name': new_name, 'path': dest_path})

    @app.route('/api/workflows/read', methods=['POST'])
    def api_read_workflow():
        """Read the raw content of a workflow JSON file for editing."""
        data = request.get_json()
        path = data.get('path')
        if not path or not os.path.isfile(path):
            return jsonify({'error': 'File not found'}), 404
        # Verify it's within the data directory
        abs_path = os.path.abspath(path)
        if not _is_within(abs_path, _get_data_dir()):
            return jsonify({'error': 'Access denied'}), 403
        with open(abs_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return jsonify({'content': content})

    @app.route('/api/workflows/save', methods=['POST'])
    def api_save_workflow():
        """Save edits to an existing user workflow."""
        data = request.get_json()
        path = data.get('path')
        content = data.get('content')
        if not path or not content:
            return jsonify({'error': 'path and content are required'}), 400
        # Only allow saving to data/user/
        abs_path = os.path.abspath(path)
        if not _is_within(abs_path, os.path.join(_get_data_dir(), 'user')):
            return jsonify({'error': 'Can only edit user workflows'}), 403
        if not os.path.isfile(abs_path):
            return jsonify({'error': 'File not found'}), 404
        try:
            json_mod.loads(_strip_json_comments(content))
        except json_mod.JSONDecodeError as e:
            return jsonify({'error': f'Invalid JSON: {e}'}), 400
        with open(abs_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return jsonify({'status': 'ok'})

    @app.route('/api/workflows', methods=['DELETE'])
    def api_delete_workflow():
        """Delete a user workflow."""
        data = request.get_json()
        path = data.get('path')
        if not path:
            return jsonify({'error': 'path is required'}), 400
        abs_path = os.path.abspath(path)
        if not _is_within(abs_path, os.path.join(_get_data_dir(), 'user')):
            return jsonify({'error': 'Can only delete user workflows'}), 403
        if not os.path.isfile(abs_path):
            return jsonify({'error': 'File not found'}), 404
        os.remove(abs_path)
        return jsonify({'status': 'ok'})

    # --- Image management ---

    def _get_img_dir():
        return os.path.join(_get_data_dir(), 'img')

    @app.route('/api/images')
    def api_images():
        """List available starting images."""
        img_dir = _get_img_dir()
        gen_dir = os.path.join(img_dir, 'user')
        images = []

        def _scan_images(directory, source_label):
            if not os.path.isdir(directory):
                return
            for f in sorted(os.listdir(directory)):
                if os.path.splitext(f)[1].lower() not in IMAGE_EXTENSIONS:
                    continue
                full_path = os.path.join(directory, f)
                if os.path.isfile(full_path):
                    images.append({'name': f, 'path': full_path, 'source': source_label})

        _scan_images(img_dir, 'sample')
        _scan_images(gen_dir, 'uploaded')
        return jsonify({'images': images})

    @app.route('/api/images/upload', methods=['POST'])
    def api_upload_image():
        """Upload an image to data/img/user/."""
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        f = request.files['file']
        if not f.filename:
            return jsonify({'error': 'No filename'}), 400
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in IMAGE_EXTENSIONS:
            return jsonify({'error': f'Invalid image type: {ext}'}), 400
        filename = secure_filename(f.filename)
        if not filename:
            return jsonify({'error': 'Invalid filename'}), 400
        gen_dir = os.path.join(_get_img_dir(), 'user')
        os.makedirs(gen_dir, exist_ok=True)
        dest = os.path.join(gen_dir, filename)
        f.save(dest)
        return jsonify({'name': filename, 'path': dest})

    @app.route('/api/images/file')
    def api_image_file():
        """Serve an image file for preview."""
        path = request.args.get('path')
        if not path:
            return jsonify({'error': 'path required'}), 400
        abs_path = os.path.abspath(path)
        if not _is_within(abs_path, _get_img_dir()) or not os.path.isfile(abs_path):
            return jsonify({'error': 'Not found'}), 404
        return send_file(abs_path)

    # --- Loop status ---

    @app.route('/api/status')
    def api_status():
        state = _require_loop_state()
        if state is None:
            return jsonify({
                'status': 'stopped',
                'current_iteration': 0,
                'total_iterations': 0,
                'latest_image_index': 0,
                'error': None,
                'json_name': None,
                'has_input_image': True,
            })
        supervisor = app_state.get_supervisor()
        return jsonify({
            'status': state.get_status().value,
            'current_iteration': state.get_current_iteration(),
            'total_iterations': state.get_total_iterations(),
            'latest_image_index': state.get_latest_image_index(),
            'error': state.get_error(),
            'warning': state.get_warning(),
            'json_name': app_state.get_current_json_name(),
            'has_input_image': state.has_input_image(),
            'event_count': len(state.events),
            'supervisor': supervisor.describe() if supervisor else None,
        })

    @app.route('/api/supervisor', methods=['POST'])
    def api_supervisor():
        """Let the supervisor take over, or stop it: `on`, and optionally `every`, `tries`, `then` and `first_look`."""
        supervisor = app_state.get_supervisor()
        if supervisor is None:
            return jsonify({'error': 'Nobody is set up to supervise. See supervisor.example.json.'}), 503
        data = request.get_json()
        if data.get('on'):
            try:
                options = supervisor.with_defaults({k: data[k] for k in ('every', 'tries', 'then', 'first_look') if k in data})
            except ValueError as e:
                return jsonify({'error': str(e)}), 400
            supervisor.start(options, **_who())
        else:
            supervisor.stop(**_who())
        return jsonify(supervisor.describe())

    @app.route('/api/events')
    def api_events():
        """What has happened in this run, without the first `after` events."""
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        return jsonify({'events': state.events.get(request.args.get('after', 0, type=int))})

    @app.route('/api/scenes')
    def api_scenes():
        state = _require_loop_state()
        if state is None:
            return jsonify({'scenes': []})
        sm = state.get_settings_manager()
        if sm is None:
            return jsonify({'scenes': []})
        return jsonify({'scenes': _describe_scenes(sm)})

    @app.route('/api/image/<int:index>')
    def api_image(index: int):
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        image_store = app_state.get_image_store()
        if image_store is None:
            return jsonify({'error': 'No active loop'}), 503
        filename = get_loop_img_filename(index)
        if not image_store.has_image(filename):
            return jsonify({'error': f'Image {index} not found'}), 404
        image_bytes = image_store.read_image_bytes(filename)
        width = request.args.get('width', type=int)
        if width:
            img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            width = min(max(width, 16), img.width)
            img.thumbnail((width, img.height))
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=80)
            buf.seek(0)
            return send_file(buf, mimetype='image/jpeg')
        quality = request.args.get('quality', 'png').lower()
        if quality.startswith('jpg') and quality[3:].isdigit():
            level = min(max(int(quality[3:]), 1), 10)
            jpeg_quality = min(level * 10, 95)
            img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=jpeg_quality)
            buf.seek(0)
            return send_file(buf, mimetype='image/jpeg')
        return send_file(io.BytesIO(image_bytes), mimetype='image/png')

    @app.route('/api/settings/<int:index>')
    def api_settings(index: int):
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        if index == 0:
            return jsonify({'settings': 'Starting image (no iteration settings)'})
        iteration = index - 1
        settings_json = state.get_settings(iteration)
        if settings_json is not None:
            morph = state.get_morph(iteration)
            return jsonify({'settings': settings_json, 'morph': morph and {'step': morph.step, 'length': morph.length}})
        else:
            return jsonify({'error': f'Settings for image {index} not available'}), 404

    @app.route('/api/progress')
    def api_progress():
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        return jsonify(state.get_progress_info())

    @app.route('/api/pause', methods=['POST'])
    def api_pause():
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        was_paused = state.get_status() == LoopStatus.PAUSED
        if not state.pause():
            return jsonify({'error': f'Nothing to pause: the loop is {state.get_status().value}'}), 409
        if not was_paused:
            state.events.add('pause', image=state.get_latest_image_index(), **_who())
        return jsonify({'status': 'paused'})

    @app.route('/api/resume', methods=['POST'])
    def api_resume():
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        if state.get_status() == LoopStatus.PAUSED:
            state.events.add('resume', image=state.get_latest_image_index(), **_who())
        state.resume()
        return jsonify({'status': 'resumed'})

    @app.route('/api/restart', methods=['POST'])
    def api_restart():
        """Make images again from one on. `overrides` changes that image and `scene_overrides` the
        rest of its scene, in the same step. Nothing happens unless all of it is valid."""
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        data = request.get_json()
        from_image_index = data.get('from_image_index')
        # One past the latest image is allowed: it is the next one to be generated.
        newest = min(state.get_latest_image_index() + 1, state.get_total_iterations())
        if not isinstance(from_image_index, int) or not 1 <= from_image_index <= newest:
            return jsonify({'error': f'from_image_index must be between 1 and {newest}'}), 400
        if state.get_status() == LoopStatus.STOPPED:
            return jsonify({'error': 'The loop has stopped'}), 409
        iteration = from_image_index - 1
        state.request_restart(
            from_image_index,
            frame_overrides=_check_overrides(state, iteration, data.get('overrides'), for_section=False),
            scene_overrides=_check_overrides(state, iteration, data.get('scene_overrides'), for_section=True),
            **_who(),
        )
        return jsonify({'status': 'restart_requested', 'from_image_index': from_image_index})

    @app.route('/api/export', methods=['POST'])
    def api_export():
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        if state.get_export_status() == 'running':
            return jsonify({'error': 'Export already in progress'}), 409

        data = request.get_json()
        fmt = data.get('format', 'gif')
        if fmt not in ('gif', 'mp4'):
            return jsonify({'error': 'format must be gif or mp4'}), 400

        filename = data.get('filename', 'export')
        filename = re.sub(r'[^\w\-]', '_', filename)
        if not filename:
            filename = 'export'

        params = {}
        params['frame_delay'] = str(data.get('frame_delay', 125))
        params['max_dim'] = str(data.get('max_dim', 1024))

        start_frame = data.get('start_frame', 0)
        end_frame = data.get('end_frame', -1)
        if start_frame > 0:
            params['start_frame'] = str(start_frame)
        if end_frame >= 0:
            params['end_frame'] = str(end_frame)

        if fmt == 'mp4':
            params['v_bitrate'] = str(data.get('v_bitrate', '12000k'))
            mp3_file = data.get('mp3_file', '')
            if mp3_file:
                params['mp3_file'] = mp3_file

        if data.get('bounce', False):
            params['bounce'] = 'true'
            params['bounce_frame_skip'] = str(data.get('bounce_frame_skip', 3))

        output_path = os.path.join(state.get_output_folder(), f'{filename}.{fmt}')

        generation = state.start_export(output_path)

        image_store = app_state.get_image_store()

        def run_export():
            try:
                state.set_export_progress(0.0, 'extracting')

                def on_extract(frac):
                    state.set_export_progress(frac * 0.15, 'extracting')

                anim_folder, needs_cleanup = image_store.get_paths_for_animation(
                    progress_callback=on_extract)

                total_frames = len(get_image_paths(input_folder=anim_folder, params=params))
                state.set_export_progress(0.15, 'encoding', total_frames)

                has_audio = 'mp3_file' in params

                def on_progress(fraction: float, phase: str):
                    if has_audio and phase == 'encoding audio':
                        # Audio encoding: 15% → 25%
                        state.set_export_progress(0.15 + fraction * 0.10, phase)
                    elif has_audio:
                        # Video encoding (with audio): 25% → 100%
                        state.set_export_progress(0.25 + fraction * 0.75, phase)
                    else:
                        # Video encoding (no audio): 15% → 100%
                        state.set_export_progress(0.15 + fraction * 0.85, phase)

                try:
                    make_animation(
                        type=fmt,
                        input_folder=anim_folder,
                        output_animation=output_path,
                        params=params,
                        progress_callback=on_progress
                    )
                finally:
                    if needs_cleanup:
                        shutil.rmtree(anim_folder, ignore_errors=True)
                state.finish_export(generation, 'done')
            except Exception as e:
                state.finish_export(generation, 'error', str(e))
            finally:
                gc.collect()

        threading.Thread(target=run_export, daemon=True).start()
        return jsonify({'status': 'started'})

    @app.route('/api/export/status')
    def api_export_status():
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        progress, phase, total_frames = state.get_export_progress()
        return jsonify({
            'status': state.get_export_status(),
            'error': state.get_export_error(),
            'progress': round(progress, 3),
            'phase': phase,
            'total_frames': total_frames,
        })

    @app.route('/api/export/cancel', methods=['POST'])
    def api_export_cancel():
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        if state.get_export_status() != 'running':
            return jsonify({'error': 'No export in progress'}), 409
        filepath = state.cancel_export()
        if filepath and os.path.exists(filepath):
            try:
                os.remove(filepath)
            except OSError:
                pass
        return jsonify({'status': 'cancelled'})

    @app.route('/api/export/download')
    def api_export_download():
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        if state.get_export_status() != 'done':
            return jsonify({'error': 'No export ready for download'}), 404
        filepath = state.get_export_file()
        if not filepath or not os.path.exists(filepath):
            return jsonify({'error': 'Export file not found'}), 404

        basename = os.path.basename(filepath)
        file_size = os.path.getsize(filepath)
        state.clear_export()
        response = send_file(filepath, as_attachment=True, download_name=basename)
        response.headers['Content-Length'] = file_size
        return response

    # --- Settings overrides ---

    OVERRIDE_ALLOWED_FIELDS = {
        'prompt', 'neg_prompt', 'denoise_amt', 'denoise_steps', 'cfg', 'hold', 'seed',
        'checkpoint', 'loras', 'transforms', 'canny', 'con_deltas', 'morph',
    }

    def _serialize_setting_val(val):
        """Convert a LoopSettings field value to JSON-serializable form."""
        if val is EMPTY_OBJECT or (isinstance(val, list) and val == EMPTY_LIST):
            return None
        return serialize_override_value(val)

    def _check_overrides(state: LoopState, iteration: int, raw, for_section: bool) -> dict:
        """Check override values and return them as typed settings, or raise OverrideError."""
        if not raw:
            return {}
        if not isinstance(raw, dict):
            raise OverrideError('Overrides must be an object: {"setting": value}')
        for key in raw:
            if key not in OVERRIDE_ALLOWED_FIELDS:
                raise OverrideError(f'Field {key} not allowed')
        if 'morph' in raw and not for_section:
            raise OverrideError('morph: only makes sense for the rest of a scene, not for one image')
        return parse_overrides(state.get_settings_manager(), iteration, raw, for_section=for_section)

    @app.errorhandler(OverrideError)
    def handle_override_error(e: OverrideError):
        return jsonify({'error': str(e)}), 400

    @app.route('/api/settings/<int:index>/raw')
    def api_settings_raw(index: int):
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        if index == 0:
            return jsonify({'error': 'No settings for starting image'}), 400
        if not 1 <= index <= state.get_total_iterations():
            return jsonify({'error': f'There is no image {index} in this run'}), 404
        settings = state.get_raw_settings(index - 1)
        return jsonify({'raw_settings': {name: _serialize_setting_val(settings[name]) for name in OVERRIDE_ALLOWED_FIELDS}})

    # A change can be made at any time. If it affects the image being made, that one is made again.
    # Images that already exist stay as they are until someone restarts from them.

    @app.route('/api/override/<any(frame, scene):scope>', methods=['POST'])
    def api_override(scope: str):
        """Change one image, or everything from it to the end of its scene."""
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        data = request.get_json()
        iteration, total = data.get('iteration'), state.get_total_iterations()
        if not isinstance(iteration, int) or not 0 <= iteration < total:
            return jsonify({'error': f'iteration must be between 0 and {total - 1}'}), 400
        overrides = _check_overrides(state, iteration, data.get('overrides'), for_section=scope == 'scene')
        if not overrides:
            return jsonify({'error': 'overrides required'}), 400
        if scope == 'scene':
            state.apply_scene_override(iteration, overrides)
        else:
            state.apply_frame_override(iteration, overrides)
        state.persist_overrides()
        changed = {name: serialize_override_value(value) for name, value in overrides.items()}
        state.events.add('change', image=iteration + 1, **{'set_scene' if scope == 'scene' else 'set': changed}, **_who())
        return jsonify({'status': 'ok', 'iteration': iteration, 'overrides': list(overrides)})

    @app.route('/api/override/<any(frame, scene):scope>/<int:iteration>', methods=['DELETE'])
    def api_delete_override(scope: str, iteration: int):
        """Take back a change, named by the iteration it was made at."""
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        remove = state.remove_scene_override if scope == 'scene' else state.remove_frame_override
        if remove(iteration):
            state.persist_overrides()
            state.events.add('undo', image=iteration + 1, scope=scope, **_who())
        return jsonify({'status': 'ok', 'iteration': iteration})

    @app.route('/api/overrides')
    def api_get_overrides():
        """The names of the changed settings, by the iteration each change was made at."""
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        return jsonify({'frames': state.get_overridden_frames(), 'scenes': state.get_overridden_scenes()})

    @app.route('/api/override/reset', methods=['POST'])
    def api_override_reset():
        """Take back every change."""
        state = _require_loop_state()
        if state is None:
            return jsonify({'error': 'No active loop'}), 503
        state.reset_all_overrides()
        state.persist_overrides()
        state.events.add('undo_all', **_who())
        return jsonify({'status': 'reset'})

    return app
