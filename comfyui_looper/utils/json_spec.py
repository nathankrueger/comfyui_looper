import os
import random
import warnings
from typing import Any, Optional
from dataclasses import dataclass, field, fields
from dataclasses_json import dataclass_json

try:
    import folder_paths
    HAS_FOLDER_PATHS = True
except ImportError:
    HAS_FOLDER_PATHS = False

from image_processing.transforms import Transform, AutomaticTransformParams, get_elaborated_transform_values, resolve_img_path
from image_processing.animator import get_animation_param_value
from image_processing.morph import check_morph
from utils.simple_expr_eval import SimpleExprEval
from utils.fft import WaveFile

CURRENT_WORKFLOW_VERSION = 1

class JSONFormatException(Exception):
    pass

EMPTY_DICT = {'null':'null'}
def empty_dict_factory() -> dict:
    return dict(EMPTY_DICT)

EMPTY_LIST = [None]
def empty_list_factory() -> list:
    return list(EMPTY_LIST)

# Largest integer that survives a trip through JavaScript, which the web UI's seed field needs
MAX_SEED = 2**53 - 1

def default_seed() -> int:
    return random.randint(1, MAX_SEED)

@dataclass_json
@dataclass
class EmptyObject:
    pass

EMPTY_OBJECT = EmptyObject()
def empty_object_factory():
    return EMPTY_OBJECT

def _validate_not_negative(obj: Any, *field_names: str):
    """Check plain numbers. Expressions (strings) are checked when they are evaluated."""
    for name in field_names:
        value = getattr(obj, name)
        assert isinstance(value, str) or value >= 0, f"{name} must not be negative: {value}"

@dataclass_json
@dataclass
class ConDelta:
    pos: str
    neg: str
    strength: float | str

    def validate(self):
        assert len(self.neg) > 0
        assert len(self.pos) > 0

@dataclass_json
@dataclass(unsafe_hash=True)
class LoraFilter:
    lora_path: str
    lora_strength: float | str

    def validate(self):
        if HAS_FOLDER_PATHS:
            assert os.path.exists(os.path.join(folder_paths.get_folder_paths("loras")[0], self.lora_path))
        _validate_not_negative(self, 'lora_strength')

@dataclass_json
@dataclass
class Canny:
    low_thresh: float | str
    high_thresh: float | str
    strength: float | str

    def validate(self):
        _validate_not_negative(self, 'low_thresh', 'high_thresh', 'strength')

@dataclass_json
@dataclass
class LoopSettings:
    loop_iterations: int = 1

    # What must stay recognizable in this scene, for whoever is judging the pictures. The image
    # model never sees it. Read it with SettingsManager.get_goal(), which knows the default.
    goal: Optional[str] = None

    # Over how many images the scene before turns into this one. Without it, the workflow's own
    # `morph` counts. 0 lets the scene just start.
    morph: Optional[int] = None

    # What this scene should look like: an image that it turns into and then holds on to. Without
    # one, the model draws it. In the settings of a finished image: the one it was made with.
    picture: Optional[str] = None

    # all of these have empty defaults -- they will grab the value from the previous LoopSettings, if available
    seed: int = field(default_factory=default_seed)
    checkpoint: Optional[str | EmptyObject] = field(default_factory=empty_object_factory)
    prompt: Optional[str | EmptyObject] = field(default_factory=empty_object_factory)
    neg_prompt: Optional[str | EmptyObject] = field(default_factory=empty_object_factory)
    denoise_steps: Optional[int | str | EmptyObject] = field(default_factory=empty_object_factory)
    denoise_amt: Optional[float | str | EmptyObject] = field(default_factory=empty_object_factory)
    cfg: Optional[float | str | EmptyObject] = field(default_factory=empty_object_factory)
    # How much of the picture that the scene began with goes back into every image, from 0 to 1
    hold: Optional[float | str | EmptyObject] = field(default_factory=empty_object_factory)
    canny: Optional[Canny | EmptyObject] = field(default_factory=empty_object_factory)
    clip: list[str | None] = field(default_factory=empty_list_factory)
    con_deltas: list[ConDelta | None]  = field(default_factory=empty_list_factory)
    loras: list[LoraFilter | None] = field(default_factory=empty_list_factory)
    transforms: list[dict[str, Any] | None] = field(default_factory=empty_list_factory)

    def __post_init__(self):
        self.offset = None
        if self.canny == []:    # an empty list also turns it off, as it does for loras and transforms
            self.canny = None

    def validate(self):
        assert self.goal is None or self.goal.strip(), "goal must not be empty"
        if self.morph is not None:
            check_morph(self.morph)

        if self.picture is not None:
            assert os.path.isfile(resolve_img_path(self.picture)), f"there is no picture {self.picture}"
        if self.hold is not None and self.hold != EMPTY_OBJECT and not isinstance(self.hold, str):
            assert isinstance(self.hold, (int, float)) and 0 <= self.hold <= 1, "hold must be a number from 0 to 1"

        # transforms
        transform_params = [tdict for tdict in self.transforms if tdict is not None]
        Transform.validate_transformation_params(transform_params)

        # canny
        if isinstance(self.canny, Canny):
            self.canny.validate()

        # lora
        if self.loras != EMPTY_LIST:
            for lora in self.loras:
                assert isinstance(lora, LoraFilter)
                lora.validate()

        # model files
        if HAS_FOLDER_PATHS and self.checkpoint is not None and self.checkpoint is not EMPTY_OBJECT:
            ckpt_found = False
            for folder_query in {"checkpoints", "diffusion_models"}:
                for specific_folder in folder_paths.get_folder_paths(folder_query):
                    path = os.path.join(specific_folder, self.checkpoint)
                    ckpt_found |= os.path.exists(path)
            assert ckpt_found

        # con delta
        if self.con_deltas != EMPTY_LIST:
            for cd in self.con_deltas:
                cd.validate()

def serialize_override_value(value: Any) -> Any:
    """Convert a typed override value to JSON-serializable form."""
    if hasattr(value, 'to_dict'):
        return value.to_dict()
    if isinstance(value, list):
        return [item.to_dict() if hasattr(item, 'to_dict') else item for item in value]
    return value


def deserialize_override_value(key: str, value: Any) -> Any:
    """Convert a JSON override value back to the appropriate Python type.

    Delegates to LoopSettings' own dataclass_json schema so that new fields
    are handled automatically without per-field maintenance.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        result = LoopSettings.schema().load({key: value}, partial=True)
    return getattr(result, key)


def normalize_overrides(raw: Optional[dict]) -> Optional[dict[int, dict[str, Any]]]:
    """Convert raw JSON overrides (string keys, raw values) to int keys and typed values."""
    if raw is None:
        return None
    return {
        int(k): {fn: deserialize_override_value(fn, v) for fn, v in fields_dict.items()}
        for k, fields_dict in raw.items()
    }


@dataclass_json
@dataclass
class Workflow:
    all_settings: list[LoopSettings]
    version: int = CURRENT_WORKFLOW_VERSION
    morph: Optional[int] = None     # for every scene that does not say otherwise. None is the same as 0.

    # Changes made during a run, by iteration: to that one, or from there to the end of its scene
    frame_overrides: Optional[dict[int, dict[str, Any]]] = None
    scene_overrides: Optional[dict[int, dict[str, Any]]] = None
    # How older runs saved changes to a whole scene, by scene number. Turned into scene_overrides.
    formula_overrides: Optional[dict[int, dict[str, Any]]] = None

    def __post_init__(self):
        self.frame_overrides = normalize_overrides(self.frame_overrides)
        self.scene_overrides = normalize_overrides(self.scene_overrides)
        if self.formula_overrides:
            older = {
                sum(ls.loop_iterations for ls in self.all_settings[:scene]): changes
                for scene, changes in normalize_overrides(self.formula_overrides).items()
                if scene < len(self.all_settings)
            }
            self.scene_overrides = {**older, **(self.scene_overrides or {})}
        self.formula_overrides = None

    def get_total_iterations(self) -> int:
        cnt = 0
        for setting in self.all_settings:
            cnt += setting.loop_iterations
        return cnt

class SettingsManager:
    EXPR_LS_VARIABLES = {
        'denoise_amt',
        'denoise_steps',
        'con_deltas',
        'loras',
        'canny',
        'cfg',
        'hold',
    }

    def __init__(self, workflow_json_path: str, animation_params: dict[str, str]):
        with open(workflow_json_path, "r", encoding="utf-8") as json_file:
            json_no_comments = os.linesep.join([line for line in json_file.readlines() if not line.strip().startswith("//")])
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", module="dataclasses_json")
                self.workflow: Workflow = Workflow.schema().loads(json_no_comments)

        assert self.workflow.version == CURRENT_WORKFLOW_VERSION
        self.iter_to_setting_map: dict[int, tuple[int, LoopSettings]] = {}
        
        # set offsets
        running_offset = 0
        for ls in self.workflow.all_settings:
            ls.offset = running_offset
            running_offset += ls.loop_iterations

        self.total_iterations: int = self.workflow.get_total_iterations()
        self.animation_params = animation_params

        # audio handling
        if 'mp3_file' in self.animation_params:
            animation_length = self.get_total_iterations() * (float(get_animation_param_value('frame_delay', self.animation_params)) / 1000.0)
            self.wavefile = WaveFile.get_wavefile(self.animation_params['mp3_file'], animation_length)
        else:
            self.wavefile = None

    def get_wavefile(self):
        return self.wavefile

    def validate(self):
        check_morph(self.workflow.morph or 0)
        for ls in self.workflow.all_settings:
            ls.validate()

        # by prepopulating all elaborated loopsettings, we are evaluating
        # all expressions up-front, avoiding costly issues deep into a run.
        for i in range(self.get_total_iterations()):
            self.get_elaborated_loopsettings_for_iter(i)

    def get_warnings(self) -> list[str]:
        """
        Settings that are legal but probably not what the author meant.
        """
        result = []
        for number, ls in enumerate(self.workflow.all_settings, start=1):
            amounts = [self.get_setting_for_iter('denoise_amt', ls.offset + i) or 0 for i in range(ls.loop_iterations)]
            # Asking for exactly 1 is a fair way to start over. Asking for more is a mistake.
            if max(amounts, default=0) > 1.0:
                scratch = sum(round(a, 2) >= 1.0 for a in amounts)
                share = f'all {scratch} images' if scratch == len(amounts) else f'{scratch} of {len(amounts)} images'
                warning = (f'Scene {number}: denoise reaches {max(amounts):.2f} but is capped at 1, so '
                           f'{share} are drawn from scratch and ignore the image before.')
                # A ramp that starts past the cap was almost certainly meant to start from zero
                if number > 1 and scratch == len(amounts):
                    warning += ' In expressions, n counts from the start of the run. (n-offset) counts from the start of the scene.'
                result.append(warning)
        return result

    def log_elaborated_settings(self, log_path: str):
        ls_texts = []
        for i in range(self.get_total_iterations()):
            ls = self.get_elaborated_loopsettings_for_iter(i)
            ls_texts.append(f'Iteration: {i:04}\n' + ls.to_json(indent=4))
        
        with open(log_path, 'w') as lf:
            lf.write('\n\n'.join(ls_texts))

    def get_goal(self, scene: int) -> str:
        """
        What a scene should keep showing: its goal or, if it has none, its prompt. A scene with
        neither uses the prompt of an earlier scene, so it has the goal of that scene too.
        """
        for ls in reversed(self.workflow.all_settings[:scene + 1]):
            if ls.goal:
                return ls.goal
            if not SettingsManager.should_infer_setting(ls.prompt):
                return ls.prompt or ''
        return ''

    @staticmethod
    def should_infer_setting(setting_val: Any) -> bool:
        if setting_val == EMPTY_OBJECT:
            return True
        elif (isinstance(setting_val, list) and setting_val == EMPTY_LIST):
            return True
        elif (isinstance(setting_val, dict) and setting_val == EMPTY_DICT):
            return True
        else:
            return False

    def get_loopsettings_for_iter(self, iter: int) -> tuple[int, LoopSettings]:
        if iter in self.iter_to_setting_map:
            return self.iter_to_setting_map[iter]

        offset = 0
        for idx, loopsetting in enumerate(self.workflow.all_settings):
            if iter < (offset + loopsetting.loop_iterations):
                self.iter_to_setting_map[iter] = (idx, loopsetting)
                break
            else:
                offset += loopsetting.loop_iterations

        if iter in self.iter_to_setting_map:
            return self.iter_to_setting_map[iter]
        else:
            raise Exception(f"Invalid iteration: {iter}")

    def get_total_iterations(self) -> int:
        return self.total_iterations

    def eval_expressions(self, iter: int, setting_name: str, setting_val: Any, loopsetting: LoopSettings) -> float:
        """
        n       --> total iteration sequence number
        offset  --> current LoopSettings sequence number
        total_n --> length of entire workflow
        """

        def get_power_at_freq_range(low_f: int, high_f: int):
            if self.wavefile is not None:
                start_percent = (iter / self.total_iterations) * 100.0
                end_percent = ((iter + 1) / self.total_iterations) * 100.0
                pow_at_frange = self.wavefile.get_power_in_freq_ranges(start_percent, end_percent, [(low_f, high_f)])[0]
                return pow_at_frange
            else:
                print("Warning no audio file specified, nothing to do for 'get_power_at_freq_range()'")
                return 0

        if setting_name in SettingsManager.EXPR_LS_VARIABLES:
            iter_vars = {'n':iter, 'offset':loopsetting.offset, 'total_n':self.get_total_iterations()}
            expr_eval = SimpleExprEval(local_vars=iter_vars, permitted_fns={"get_power_at_freq_range":get_power_at_freq_range})
            if isinstance(setting_val, str):
                return expr_eval(setting_val)
            elif isinstance(setting_val, Canny):
                # a new object: changing this one would freeze its expressions at this iteration
                values = {f.name: getattr(setting_val, f.name) for f in fields(setting_val)}
                return Canny(**{k: expr_eval(v) if isinstance(v, str) else v for k, v in values.items()})
            elif isinstance(setting_val, list):
                result = []
                for item in setting_val:
                    if isinstance(item, ConDelta) and isinstance(item.strength, str):
                        strength_eval = expr_eval(item.strength)
                        cd_eval = ConDelta(pos=item.pos, neg=item.neg, strength=strength_eval)
                        result.append(cd_eval)
                    elif isinstance(item, LoraFilter) and isinstance(item.lora_strength, str):
                        strength_eval = expr_eval(item.lora_strength)
                        lora_eval = LoraFilter(lora_path=item.lora_path, lora_strength=strength_eval)
                        result.append(lora_eval)
                    else:
                        result.append(item)
                return result

        # pass through
        return setting_val

    def find_setting(self, setting_name: str, iter: int) -> Any:
        """
        A setting as written, expressions and all: from the scene that the iteration is in or, if
        it does not say, from the nearest earlier scene that does.
        """

        setting_idx = self.get_loopsettings_for_iter(iter)[0]
        for loopsetting in reversed(self.workflow.all_settings[:setting_idx + 1]):
            setting_val = getattr(loopsetting, setting_name)
            if not SettingsManager.should_infer_setting(setting_val):
                return setting_val
        # nobody ever set it
        return [] if setting_val == EMPTY_LIST else None

    def get_setting_for_iter(self, setting_name: str, iter: int) -> Any:
        """
        The value of a setting at an iteration. An inherited expression uses the offset of the
        scene that inherits it.
        """

        loopsetting = self.get_loopsettings_for_iter(iter)[1]
        return self.eval_expressions(iter, setting_name, self.find_setting(setting_name, iter), loopsetting)

    def get_elaborated_loopsettings_for_iter(self, iter:int) -> LoopSettings:
        """
        Used by workflows which use a fully populated LoopSettings as their input
        """

        _, loopsetting = self.get_loopsettings_for_iter(iter)
        result = LoopSettings()
        
        # assign the non-dataclass fields
        result.offset = loopsetting.offset

        # grab dataclass fields
        for dc_field in fields(loopsetting):
            result.__setattr__(dc_field.name, self.get_setting_for_iter(dc_field.name, iter))

        # minor detail, but from the perspective of a given image or compute iteration this is 1
        result.loop_iterations = 1

        return result


class OverrideError(ValueError):
    """An override that cannot be applied, with a message that says why."""


def parse_overrides(sm: SettingsManager, iter: int, raw: dict[str, Any], for_section: bool) -> dict[str, Any]:
    """
    Turn override values from JSON into typed settings, checking them the way a workflow file
    is checked, so that a mistake is reported now rather than in the middle of the run.

    for_section=True keeps expressions, to be evaluated for each iteration from `iter` to the
    end of its section. Otherwise the override is for one frame, and expressions are evaluated
    for that frame.
    """
    section = sm.get_loopsettings_for_iter(iter)[1]
    if for_section:
        check_iters = range(iter, section.offset + section.loop_iterations)
    else:
        check_iters = [iter]

    result = {}
    for name, raw_value in raw.items():
        try:
            value = raw_value
            if name in ('loras', 'canny', 'con_deltas', 'transforms') or not isinstance(raw_value, str):
                value = deserialize_override_value(name, raw_value)

            if value is None:   # turns the setting off
                result[name] = None
                continue

            candidate = LoopSettings()
            setattr(candidate, name, value)
            candidate.validate()
            if name in ('prompt', 'neg_prompt', 'checkpoint'):
                assert isinstance(value, str), "must be text"

            for i in check_iters:
                evaluated = sm.eval_expressions(i, name, value, section)
                if name in ('denoise_amt', 'denoise_steps', 'cfg', 'hold', 'seed'):
                    assert isinstance(evaluated, (int, float)) and not isinstance(evaluated, bool), \
                        f"must be a number, got {evaluated!r}"
                if name == 'transforms':
                    evaluated = get_elaborated_transform_values(value, AutomaticTransformParams(
                        n=i, offset=section.offset, total_n=sm.get_total_iterations(), wavefile=sm.get_wavefile()))
        except Exception as e:
            raise OverrideError(f"{name}: {e or type(e).__name__}") from e
        # transforms are evaluated again when they are applied, so keep them as written
        result[name] = value if for_section or name == 'transforms' else evaluated
    return result
