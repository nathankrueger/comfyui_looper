from __future__ import annotations

import json
import re
import os
import time
import threading
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Optional

from image_processing.morph import MAX_MORPH, MorphStep
from utils.event_log import EventLog
from utils.json_spec import LoopSettings, SettingsManager, normalize_overrides, serialize_override_value


def _serialize_fields(overrides: dict[str, Any]) -> dict[str, Any]:
    return {name: serialize_override_value(value) for name, value in overrides.items()}


def _find_json_fields(text: str) -> tuple[str, dict[str, tuple[int, int]], int]:
    """
    Locate the top-level fields of a workflow without changing it, so that it can be edited in place
    and keep its comments. Returns the text with comments blanked out (same length), where each
    field starts and ends, and where the closing brace is.
    """
    plain = re.sub(r'^[ \t]*//.*$', lambda m: ' ' * len(m.group()), text, flags=re.MULTILINE)
    skip = lambda pos, chars: re.compile(f'[{chars}]*').match(plain, pos).end()
    decoder = json.JSONDecoder()
    fields = {}
    pos = skip(plain.index('{') + 1, r'\s')
    while plain[pos] != '}':
        start = pos
        name, pos = decoder.raw_decode(plain, pos)
        _, end = decoder.raw_decode(plain, skip(pos, r'\s:'))
        fields[name] = (start, end)
        pos = skip(end, r'\s,')
    return plain, fields, pos


def _remove_json_field(text: str, field_name: str) -> str:
    """Remove a top-level field, preserving comments. Does nothing if it is absent."""
    plain, fields, _ = _find_json_fields(text)
    if field_name not in fields:
        return text
    start, end = fields[field_name]
    before = len(plain[:start].rstrip())
    after = re.compile(r'\s*,').match(plain, end)
    if after:
        end = after.end()
    elif plain[before - 1] == ',':
        # It was the last field, so the comma before it has to go
        text = text[:before - 1] + ' ' + text[before:]
    # Take the indentation with it, but nothing that is only blank because it was a comment
    start = len(text[:start].rstrip())
    return text[:start] + text[end:]


def _inject_json_field(text: str, field_name: str, value: Any) -> str:
    """Add a top-level field after the last one, preserving comments."""
    plain, fields, closing = _find_json_fields(text)
    last = len(plain[:closing].rstrip())
    comma = ',' if fields and plain[last - 1] != ',' else ''
    formatted = json.dumps({field_name: value}, indent=4)[1:-1].rstrip()
    rest = text[last:]
    return text[:last] + comma + formatted + (rest if rest.startswith('\n') else '\n' + rest)


# Every field that changes have been saved in. The last is how older runs did it.
OVERRIDE_FIELDS = ('scene_overrides', 'frame_overrides', 'formula_overrides')


def _write_workflow_with_overrides(input_path: str, output_path: str, overrides: dict[str, dict]):
    """Write a copy of a workflow file with exactly these overrides in it. The paths may be the same."""
    with open(input_path, 'r', encoding='utf-8') as f:
        text = f.read()
    for name in OVERRIDE_FIELDS:
        text = _remove_json_field(text, name)
    for name, value in overrides.items():
        if value:
            text = _inject_json_field(text, name, value)
    _replace_file(output_path, text)


def set_workflow_field(path: str, name: str, value: Any):
    """Set a top-level field of a workflow file, preserving comments."""
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    _replace_file(path, _inject_json_field(_remove_json_field(text, name), name, value))


def _replace_file(path: str, text: str):
    """Write a file in one step, so that a crash cannot leave half of it."""
    temp_path = path + '.tmp'
    with open(temp_path, 'w', encoding='utf-8') as f:
        f.write(text)
    os.replace(temp_path, path)


@dataclass
class RestartRequest:
    image: int                          # the first image to make again
    details: dict[str, Any]             # who asked, why, and what was changed, for the event log
    overrides_before: dict[str, dict]   # what was in force for the images about to be replaced
    restore_take: Optional[int] = None  # bring back the images of this take instead of making new ones


class LoopStatus(Enum):
    RUNNING = "running"
    PAUSED = "paused"
    STOPPED = "stopped"
    COMPLETED = "completed"


class LoopState:
    """Thread-safe shared state between the GPU loop and whoever controls it, such as the Flask server."""

    def __init__(self, total_iterations: int, output_folder: str, no_input_image: bool = False):
        self._lock = threading.Lock()
        self._status = LoopStatus.RUNNING
        self._current_iteration = 0
        self._total_iterations = total_iterations
        self._output_folder = output_folder
        self._latest_image_index = 0
        self._no_input_image = no_input_image
        self._elaborated_settings: dict[int, str] = {}
        self._pause_event = threading.Event()
        self._pause_event.set()  # starts unpaused
        self._restart_request: Optional[RestartRequest] = None
        self._error: Optional[str] = None
        self._export_status: Optional[str] = None
        self._export_error: Optional[str] = None
        self._export_file: Optional[str] = None
        self._export_generation: int = 0
        self._export_progress: float = 0.0
        self._export_progress_phase: str = ''
        self._export_total_frames: int = 0
        self._warning: Optional[str] = None
        self._settings_manager: Optional[SettingsManager] = None
        self._iteration_timestamps: list[float] = []
        self._iter_start_time: Optional[float] = None
        self._stop_event = threading.Event()  # starts unset (not stopped)

        # The settings of every image, and the changes made to them, all by iteration. A scene
        # override applies from its iteration to the end of the scene, and may hold expressions.
        self._pre_elaborated: dict[int, LoopSettings] = {}
        self._frame_overrides: dict[int, dict[str, Any]] = {}
        self._scene_overrides: dict[int, dict[str, Any]] = {}
        self._json_file: Optional[str] = None
        self._persist_lock = threading.Lock()
        self._revision = 0      # see get_revision()

        # The image being made, and whether something has happened that makes it out of date
        self._frame_in_progress: Optional[int] = None
        self._frame_outdated = False
        self._paused_during_frame = False

        self.events = EventLog(output_folder)

    # --- Status ---

    def get_status(self) -> LoopStatus:
        with self._lock:
            return self._status

    def set_status(self, status: LoopStatus):
        with self._lock:
            self._status = status

    # --- Iteration tracking ---

    def get_current_iteration(self) -> int:
        with self._lock:
            return self._current_iteration

    def set_current_iteration(self, iter_num: int):
        with self._lock:
            self._current_iteration = iter_num

    def get_total_iterations(self) -> int:
        with self._lock:
            return self._total_iterations

    def get_latest_image_index(self) -> int:
        with self._lock:
            return self._latest_image_index

    def set_latest_image_index(self, idx: int):
        with self._lock:
            self._latest_image_index = idx

    def get_output_folder(self) -> str:
        return self._output_folder

    def has_input_image(self) -> bool:
        return not self._no_input_image

    # --- Settings cache (View tab JSON strings) ---

    def store_settings(self, iter_num: int, settings_json: str):
        with self._lock:
            self._elaborated_settings[iter_num] = settings_json

    def get_settings(self, iter_num: int) -> Optional[str]:
        with self._lock:
            cached = self._elaborated_settings.get(iter_num)
            if cached is not None:
                return cached
            # Fall back to pre-elaborated settings (e.g. after override cleared the cache)
            ls = self._pre_elaborated.get(iter_num)
            if ls is not None:
                return ls.to_json(indent=4)
            return None

    def clear_settings_from(self, iter_num: int):
        with self._lock:
            keys_to_remove = [k for k in self._elaborated_settings if k >= iter_num]
            for k in keys_to_remove:
                del self._elaborated_settings[k]

    # --- Pause/resume ---

    def pause(self) -> bool:
        """Pause the loop. Does nothing if it already stopped or completed, since
        there is no loop left to resume. Returns whether the loop is now paused."""
        with self._lock:
            if self._status == LoopStatus.RUNNING:
                self._pause_event.clear()
                self._paused_during_frame = True
                self._status = LoopStatus.PAUSED
            return self._status == LoopStatus.PAUSED

    def mark_running(self) -> bool:
        """Enter RUNNING unless a pause has just been requested. Returns False if paused."""
        with self._lock:
            if self._status == LoopStatus.PAUSED:
                return False
            self._status = LoopStatus.RUNNING
            return True

    def resume(self):
        with self._lock:
            if self._status == LoopStatus.PAUSED:
                self._status = LoopStatus.RUNNING
        self._pause_event.set()

    def wait_if_paused(self):
        self._pause_event.wait()

    # --- Restart ---

    def get_revision(self) -> int:
        """
        Goes up whenever settings are changed or images are made again. Whoever read the run at
        one revision can pass it along with a command, which is then refused if someone else has
        stepped in since.
        """
        with self._lock:
            return self._revision

    def request_restart(self, from_image_index: int, frame_overrides: Optional[dict[str, Any]] = None,
                        scene_overrides: Optional[dict[str, Any]] = None,
                        instead_of: Optional[dict[str, dict]] = None, if_revision: Optional[int] = None, **who) -> bool:
        """
        Make images again from this one on, optionally with changes to that image or to the rest
        of its scene. The changes and the restart take effect together, whatever the loop is doing.
        `instead_of` first puts all changes back to what get_overrides() returned earlier.
        Returns False, with nothing changed, if the run is no longer at `if_revision`.
        """
        frame_overrides, scene_overrides = frame_overrides or {}, scene_overrides or {}
        with self._lock:
            if if_revision not in (None, self._revision):
                return False
            before = self._restart_request.overrides_before if self._restart_request else self._serialize_overrides()
            if instead_of is not None:
                self._replace_overrides(instead_of)
            self._apply_overrides(from_image_index - 1, frame_overrides, scene_overrides)
            self._submit_restart(RestartRequest(from_image_index, {
                'set': _serialize_fields(frame_overrides), 'set_scene': _serialize_fields(scene_overrides), **who,
            }, before))
        if frame_overrides or scene_overrides or instead_of is not None:
            self.persist_overrides()
        return True

    def request_restore(self, take: int, if_revision: Optional[int] = None, **who) -> bool:
        """
        Bring back the images of a take, and the changes that were in force for them. The images
        they replace become a take themselves. Raises OSError or ValueError if the take cannot be
        read, and returns False as request_restart() does.
        """
        with open(os.path.join(self._output_folder, 'takes', f'{take:03}', 'take.json'), 'r', encoding='utf-8') as f:
            note = json.load(f)
        with self._lock:
            if if_revision not in (None, self._revision) or self._restart_request is not None:
                return False
            before = self._serialize_overrides()
            self._replace_overrides(note)
            self._submit_restart(RestartRequest(note['first_image'], who, before, restore_take=take))
        self.persist_overrides()
        return True

    def _submit_restart(self, request: RestartRequest):
        self._restart_request = request
        self._revision += 1
        # Move out of PAUSED so the loop thread proceeds after waking.
        if self._status == LoopStatus.PAUSED:
            self._status = LoopStatus.RUNNING
        # Unblock the pause event so the loop thread can pick up the request.
        self._pause_event.set()

    def get_and_clear_restart_request(self) -> Optional[RestartRequest]:
        with self._lock:
            req = self._restart_request
            self._restart_request = None
            return req

    def has_pending_command(self) -> bool:
        """Whether a stop, restart or pause is waiting for the loop thread's attention."""
        with self._lock:
            return (self._stop_event.is_set() or self._restart_request is not None
                    or self._status == LoopStatus.PAUSED)

    # --- Error ---

    def set_error(self, error: str):
        with self._lock:
            self._error = error
            self._status = LoopStatus.STOPPED

    def get_error(self) -> Optional[str]:
        with self._lock:
            return self._error

    # --- Warning (transient, non-fatal) ---

    def set_warning(self, warning: Optional[str]):
        with self._lock:
            self._warning = warning

    def get_warning(self) -> Optional[str]:
        with self._lock:
            return self._warning

    # --- Export ---

    def get_export_status(self) -> Optional[str]:
        with self._lock:
            return self._export_status

    def set_export_status(self, status: Optional[str]):
        with self._lock:
            self._export_status = status

    def get_export_error(self) -> Optional[str]:
        with self._lock:
            return self._export_error

    def set_export_error(self, error: Optional[str]):
        with self._lock:
            self._export_error = error

    def get_export_file(self) -> Optional[str]:
        with self._lock:
            return self._export_file

    def set_export_file(self, filepath: Optional[str]):
        with self._lock:
            self._export_file = filepath

    def get_export_progress(self) -> tuple[float, str, int]:
        with self._lock:
            return (self._export_progress, self._export_progress_phase, self._export_total_frames)

    def set_export_progress(self, progress: float, phase: str = '', total_frames: int = 0):
        with self._lock:
            self._export_progress = progress
            if phase:
                self._export_progress_phase = phase
            if total_frames > 0:
                self._export_total_frames = total_frames

    def clear_export(self):
        with self._lock:
            self._export_status = None
            self._export_error = None
            self._export_file = None
            self._export_progress = 0.0
            self._export_progress_phase = ''
            self._export_total_frames = 0

    def start_export(self, filepath: str) -> int:
        """Prepare export state and return the generation token."""
        with self._lock:
            self._export_generation += 1
            self._export_file = filepath
            self._export_error = None
            self._export_status = 'running'
            self._export_progress = 0.0
            self._export_progress_phase = ''
            self._export_total_frames = 0
            return self._export_generation

    def finish_export(self, generation: int, status: str, error: str = None):
        """Set export result only if generation still matches (not cancelled)."""
        with self._lock:
            if self._export_generation != generation:
                return
            self._export_status = status
            self._export_error = error

    def cancel_export(self) -> Optional[str]:
        """Cancel in-progress export. Returns the file path for cleanup."""
        with self._lock:
            self._export_generation += 1
            filepath = self._export_file
            self._export_status = 'cancelled'
            self._export_error = None
            self._export_file = None
            return filepath

    # --- Settings of every image, and changes to them ---

    def init_pre_elaborated(self, sm: SettingsManager, json_file: str):
        """Work out the settings of every image at the start of a run, with the changes saved in the workflow."""
        with self._lock:
            self._settings_manager = sm
            self._json_file = json_file
            total = sm.get_total_iterations()
            self._frame_overrides, self._scene_overrides = (
                {i: dict(changes) for i, changes in (saved or {}).items() if 0 <= i < total}
                for saved in (sm.workflow.frame_overrides, sm.workflow.scene_overrides)
            )
            self._pre_elaborated = {}
            self._elaborate(range(total))

    def _elaborate(self, iterations: Iterable[int]):
        """
        Work out settings: what the workflow says, then scene overrides, then frame overrides.
        The workflow itself is never changed, so taking an override away needs nothing else, and
        later scenes do not inherit it. Call with the lock held, as for all methods with a _.
        """
        sm = self._settings_manager
        for i in iterations:
            ls = sm.get_elaborated_loopsettings_for_iter(i)
            for name, value in self._scene_overrides_at(i).items():
                setattr(ls, name, sm.eval_expressions(i, name, value, ls))
            for name, value in self._frame_overrides.get(i, {}).items():
                setattr(ls, name, value)
            self._pre_elaborated[i] = ls
            # Show the new settings, not the ones the image was made with
            self._elaborated_settings.pop(i, None)
            if i == self._frame_in_progress:
                self._frame_outdated = True

    def _scene_overrides_at(self, iter: int) -> dict[str, Any]:
        """The scene overrides in force at an iteration, expressions and all. Later ones win."""
        result = {}
        for start in sorted(self._scene_overrides):
            if start <= iter < self._scene_end(start):
                result.update(self._scene_overrides[start])
        return result

    def _scene_end(self, iter: int) -> int:
        """The first iteration after the scene that this one is in."""
        section = self._settings_manager.get_loopsettings_for_iter(iter)[1]
        return section.offset + section.loop_iterations

    def _apply_overrides(self, iter: int, frame_overrides: dict[str, Any], scene_overrides: dict[str, Any]):
        if frame_overrides:
            self._frame_overrides.setdefault(iter, {}).update(frame_overrides)
        if scene_overrides:
            # The rest of the scene includes the part that an earlier change set from a later image on
            for start in [i for i in self._scene_overrides if iter < i < self._scene_end(iter)]:
                for name in scene_overrides:
                    self._scene_overrides[start].pop(name, None)
            self._scene_overrides.setdefault(iter, {}).update(scene_overrides)
        if frame_overrides or scene_overrides:
            self._revision += 1
            self._elaborate(range(iter, self._scene_end(iter) if scene_overrides else iter + 1))

    def get_overrides(self) -> dict[str, dict]:
        """Every change in force, as saved in the workflow file."""
        with self._lock:
            return self._serialize_overrides()

    def _replace_overrides(self, saved: dict[str, dict]):
        """Put all changes back to what they were, given what get_overrides() returned then."""
        affected = self._overridden_iterations()
        self._scene_overrides, self._frame_overrides = (
            normalize_overrides(saved.get(name) or {}) for name in ('scene_overrides', 'frame_overrides'))
        self._elaborate(sorted(affected | self._overridden_iterations()))

    def _overridden_iterations(self) -> set[int]:
        return set(self._frame_overrides).union(*(range(i, self._scene_end(i)) for i in self._scene_overrides))

    def apply_frame_override(self, iter: int, overrides: dict[str, Any]):
        """Change the settings of one image."""
        with self._lock:
            self._apply_overrides(iter, overrides, {})

    def apply_scene_override(self, iter: int, overrides: dict[str, Any]):
        """Change the settings from one image to the end of its scene."""
        with self._lock:
            self._apply_overrides(iter, {}, overrides)

    def remove_frame_override(self, iter: int) -> bool:
        """Take back the changes made to one image. Returns whether there were any."""
        with self._lock:
            removed = self._frame_overrides.pop(iter, None)
            if removed:
                self._revision += 1
                self._elaborate([iter])
            return bool(removed)

    def remove_scene_override(self, iter: int) -> bool:
        """Take back the changes made from one image to the end of its scene. Returns whether there were any."""
        with self._lock:
            removed = self._scene_overrides.pop(iter, None)
            if removed:
                self._revision += 1
                self._elaborate(range(iter, self._scene_end(iter)))
            return bool(removed)

    def reset_all_overrides(self):
        """Take back every change."""
        with self._lock:
            self._revision += 1
            self._replace_overrides({})

    def get_overridden_frames(self) -> dict[int, list[str]]:
        """Return {iteration: [field_names]} for changes to single images."""
        with self._lock:
            return {i: list(changes) for i, changes in self._frame_overrides.items() if changes}

    def get_overridden_scenes(self) -> dict[int, list[str]]:
        """Return {first iteration: [field_names]} for changes to the rest of a scene."""
        with self._lock:
            return {i: list(changes) for i, changes in self._scene_overrides.items() if changes}

    def find_setting(self, name: str, iter: int) -> Any:
        """A setting as written, expressions and all, with any change to the scene."""
        with self._lock:
            changes = self._scene_overrides_at(iter)
            return deepcopy(changes[name] if name in changes else self._settings_manager.find_setting(name, iter))

    def get_written_setting(self, name: str, iter: int) -> Any:
        """A setting as the workflow has it, without any changes."""
        with self._lock:
            return deepcopy(self._settings_manager.find_setting(name, iter))

    def get_scene_range(self, iter: int) -> tuple[int, int]:
        """The first and last image of the scene that this iteration is in."""
        with self._lock:
            return self._settings_manager.get_loopsettings_for_iter(iter)[1].offset + 1, self._scene_end(iter)

    def get_morph(self, iter: int) -> Optional[MorphStep]:
        """Where an iteration is on the way from one scene to the next, or None if it is not in a morph."""
        with self._lock:
            for start in range(iter, max(-1, iter - MAX_MORPH), -1):
                length = self._morph_from(start)
                if length is not None:
                    break
            else:
                return None
            # The next one may begin before this one is through
            end = min(start + length, self._total_iterations)
            end = next((i for i in range(start + 1, end) if self._morph_from(i) is not None), end)
            if iter >= end or end - start < 2:
                return None
            return MorphStep(start, iter - start + 1, end - start)

    def get_picture_start(self, iter: int) -> int:
        """The iteration at which the picture that this one shows began: with its prompt, or with a morph."""
        with self._lock:
            return next((i for i in range(iter, 0, -1) if self._morph_from(i) is not None), 0)

    def get_given_picture(self, start: int) -> Optional[str]:
        """The picture that the workflow gives for the scene starting here, unless the scene was changed to show something else."""
        with self._lock:
            changes = self._scene_overrides_at(start)
            if 'picture' in changes or 'prompt' in changes:
                return changes.get('picture')
            return self._settings_manager.get_loopsettings_for_iter(start)[1].picture

    def _morph_from(self, iter: int) -> Optional[int]:
        """
        The length of the morph that begins at an iteration, or None if none does. One begins with
        every new prompt, whether from the workflow or from a change, and where a change asks for it.
        """
        asked_for = self._scene_overrides.get(iter, {}).get('morph')
        if iter == 0:
            # The very first image has nothing to come from, unless someone wants another start
            return asked_for if not self._no_input_image else None
        if asked_for is None and self._prompt_at(iter) == self._prompt_at(iter - 1):
            return None
        return self._morph_length_at(iter)

    def _morph_length_at(self, iter: int) -> int:
        """How long a morph into this scene takes: what a change says, else the scene, else the workflow."""
        for value in (self._scene_overrides_at(iter).get('morph'), self._settings_manager.get_loopsettings_for_iter(iter)[1].morph):
            if value is not None:
                return value
        return self._settings_manager.workflow.morph or 0

    def get_morph_length(self, iter: int) -> int:
        with self._lock:
            return self._morph_length_at(iter)

    def _prompt_at(self, iter: int) -> Optional[str]:
        """The prompt of the scene. One that was set for a single image does not count."""
        changes = self._scene_overrides_at(iter)
        return changes['prompt'] if 'prompt' in changes else self._settings_manager.find_setting('prompt', iter)

    def get_raw_settings(self, iter: int) -> dict[str, Any]:
        """The settings of a scene as written, before inheritance and expressions, with any changes to it."""
        with self._lock:
            section = self._settings_manager.get_loopsettings_for_iter(iter)[1]
            return {**vars(section), **self._scene_overrides_at(iter)}

    def is_field_overridden(self, iter: int, field: str) -> bool:
        """Whether the user set this field for exactly this image, on its own or as the start of a scene change."""
        with self._lock:
            return field in self._frame_overrides.get(iter, {}) or field in self._scene_overrides.get(iter, {})

    def _serialize_overrides(self) -> dict[str, dict]:
        return {
            name: {str(i): _serialize_fields(changes) for i, changes in sorted(overrides.items()) if changes}
            for name, overrides in (('scene_overrides', self._scene_overrides), ('frame_overrides', self._frame_overrides))
        }

    def persist_overrides(self):
        """Save the changes in the output folder's copy of the workflow, so that resuming the run keeps them."""
        with self._persist_lock:
            with self._lock:
                overrides, json_file = self._serialize_overrides(), self._json_file
            if json_file:
                output_path = os.path.join(self._output_folder, os.path.basename(json_file))
                _write_workflow_with_overrides(json_file, output_path, overrides)

    # --- The image being made ---

    def begin_frame(self, iter: int) -> LoopSettings:
        """Return a copy of the settings to make an image with, and start watching for anything that outdates it."""
        with self._lock:
            self._frame_in_progress = iter
            self._frame_outdated = False
            self._paused_during_frame = False
            return deepcopy(self._pre_elaborated[iter])

    def get_frame_settings(self, iter: int) -> LoopSettings:
        """A copy of the settings of an image."""
        with self._lock:
            return deepcopy(self._pre_elaborated[iter])

    def end_frame(self, keep_if_paused: bool) -> bool:
        """
        Whether to keep the image that was just made. It is dropped if its settings changed or a
        restart was requested in the meantime. A pause drops it too, unless told otherwise, even
        if the loop has been resumed since.
        """
        with self._lock:
            self._frame_in_progress = None
            paused = self._paused_during_frame or self._status == LoopStatus.PAUSED
            return self._restart_request is None and not self._frame_outdated and (keep_if_paused or not paused)

    # --- Iteration timing ---

    def mark_iteration_start(self):
        with self._lock:
            self._iter_start_time = time.monotonic()

    def mark_iteration_complete(self):
        with self._lock:
            if self._iter_start_time is not None:
                self._iteration_timestamps.append(time.monotonic() - self._iter_start_time)
                self._iter_start_time = None

    def clear_timestamps_from(self, iter_num: int):
        with self._lock:
            if iter_num < len(self._iteration_timestamps):
                self._iteration_timestamps = self._iteration_timestamps[:iter_num]

    def get_progress_info(self) -> dict:
        with self._lock:
            completed = self._latest_image_index
            total = self._total_iterations
            remaining = total - completed
            timestamps = self._iteration_timestamps

            if len(timestamps) == 0:
                return {
                    'completed': completed,
                    'total': total,
                    'remaining': remaining,
                    'avg_secs': None,
                    'eta_secs': None,
                    'elapsed_secs': None,
                }

            # Use recent window (last 10) for avg to account for changing iteration cost
            window = timestamps[-10:]
            avg_secs = sum(window) / len(window)
            eta_secs = avg_secs * remaining
            elapsed_secs = sum(timestamps)

            return {
                'completed': completed,
                'total': total,
                'remaining': remaining,
                'avg_secs': round(avg_secs, 1),
                'eta_secs': round(eta_secs, 1),
                'elapsed_secs': round(elapsed_secs, 1),
            }

    # --- Stop ---

    def request_stop(self):
        self._stop_event.set()

    def is_stop_requested(self) -> bool:
        return self._stop_event.is_set()

    # --- Settings manager reference ---

    def get_settings_manager(self) -> Optional[SettingsManager]:
        return self._settings_manager
