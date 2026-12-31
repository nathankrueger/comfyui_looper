"""Talks to the vision model that judges the images, and shares the graphics card with it."""

import base64
import io
import json
import time
from dataclasses import dataclass, fields
from typing import Any, Callable, Optional

import requests
from PIL import Image, ImageDraw, ImageFont

from utils.comfyui_client import ComfyUIClient
from utils.util import PROJECT_ROOT

CONFIG_FILE = str(PROJECT_ROOT / 'supervisor.json')

TILE_WIDTH = 384
LOAD_TIMEOUT_SECS = 60
UNLOAD_TIMEOUT_SECS = 15
FREE_TIMEOUT_SECS = 20
ANSWER_TIMEOUT_SECS = 90
POLL_SECS = 0.25


class JudgeError(Exception):
    """The judge has no answer. The run goes on without one."""


class Cancelled(Exception):
    """Nobody is waiting for the answer any more."""


@dataclass
class JudgeConfig:
    """Where the judge is. Read from supervisor.json, which is not part of the repository."""
    url: str                        # a llama.cpp server that loads models on request
    model: str = 'muse-lite'
    name: str = 'muse'              # what it is called on the page and in the event log
    host: Optional[str] = None      # Host header, if the server insists on a name the address lacks
    key_file: Optional[str] = None
    vram_gb: float = 17.5           # what the model needs before it is loaded
    share: Optional[bool] = None    # keep it loaded next to the image model? Default: only for SDXL

    @classmethod
    def load(cls, path: str = CONFIG_FILE) -> 'Optional[JudgeConfig]':
        """Returns None if there is no such file, which means that nobody supervises."""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                raw = json.load(f)
        except FileNotFoundError:
            return None
        known = {f.name for f in fields(cls)}
        if 'url' not in raw or set(raw) - known:
            raise ValueError(f"it needs a \"url\" and may have {', '.join(sorted(known - {'url'}))}")
        return cls(**raw)


def to_jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert('RGB').save(buffer, format='JPEG', quality=88)
    return buffer.getvalue()


def make_sheet(images: list[tuple[int, Image.Image]], columns: int = 3) -> Image.Image:
    """Put images next to each other, in order, each with its number in the corner."""
    width, height = images[0][1].size
    tile = (TILE_WIDTH, round(TILE_WIDTH * height / width))
    rows = -(-len(images) // columns)
    sheet = Image.new('RGB', (tile[0] * columns, tile[1] * rows))
    font = ImageFont.load_default(size=24)
    for i, (number, image) in enumerate(images):
        small = image.convert('RGB').resize(tile, Image.Resampling.BOX)
        draw = ImageDraw.Draw(small)
        draw.rectangle((0, 0, 92, 32), fill='black')
        draw.text((6, 2), f'#{number}', fill='white', font=font)
        sheet.paste(small, (i % columns * tile[0], i // columns * tile[1]))
    return sheet


def make_look_sheet(images: list[tuple[int, Image.Image]]) -> Image.Image:
    """The last image large enough to see a face in, and the ones before it small, in a row underneath."""
    number, last = images[-1]
    width, height = last.size
    big = (2 * TILE_WIDTH, round(2 * TILE_WIDTH * height / width))
    earlier = images[:-1]
    small = (big[0] // max(len(earlier), 1), round(big[0] // max(len(earlier), 1) * height / width))
    sheet = Image.new('RGB', (big[0], big[1] + (small[1] if earlier else 0)))
    font = ImageFont.load_default(size=24)

    def tile(image: Image.Image, size: tuple[int, int], number: int) -> Image.Image:
        image = image.convert('RGB').resize(size, Image.Resampling.BOX)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 92, 32), fill='black')
        draw.text((6, 2), f'#{number}', fill='white', font=font)
        return image

    sheet.paste(tile(last, big, number), (0, 0))
    for i, (n, image) in enumerate(earlier):
        sheet.paste(tile(image, small, n), (i * small[0], big[1]))
    return sheet


class Judge:
    """
    Asks a vision model about images. The model and the image model use the same card, so there is
    an order to it: acquire(), any number of ask(), release().
    """

    def __init__(self, config: JudgeConfig, comfyui: ComfyUIClient, share: bool):
        self.config = config
        self.share = share if config.share is None else config.share
        self._comfyui = comfyui
        self._loaded = False        # whether we loaded the model and have not unloaded it yet
        self._url = config.url.rstrip('/')

    def _headers(self) -> dict[str, str]:
        headers = {}
        if self.config.host:
            headers['Host'] = self.config.host
        if self.config.key_file:
            with open(self.config.key_file, 'r', encoding='utf-8') as f:
                headers['Authorization'] = 'Bearer ' + f.read().strip()
        return headers

    def _models(self) -> dict[str, str]:
        """What each model on the server is doing: loaded, loading, sleeping or unloaded."""
        response = requests.get(f'{self._url}/models', headers=self._headers(), timeout=10)
        response.raise_for_status()
        return {m['id']: m['status']['value'] for m in response.json()['data']}

    def _command(self, action: str):
        response = requests.post(f'{self._url}/models/{action}', headers=self._headers(),
                                 json={'model': self.config.model}, timeout=30)
        response.raise_for_status()

    def _wait_for(self, state: str, timeout: float, cancelled: Callable[[], bool] = lambda: False):
        deadline = time.monotonic() + timeout
        while self._models().get(self.config.model) != state:
            if cancelled():
                raise Cancelled()
            if time.monotonic() > deadline:
                raise JudgeError(f"{self.config.model} was not {state} after {timeout:.0f} seconds")
            time.sleep(POLL_SECS)

    def acquire(self, cancelled: Callable[[], bool]):
        """Get the model onto the card, unless someone else is using the server."""
        models = self._models()
        if self.config.model not in models:
            raise JudgeError(f"the server has no model called {self.config.model}")
        others = [name for name, state in models.items()
                  if name != self.config.model and state not in ('unloaded', 'sleeping')]
        if others:
            raise JudgeError(f"the server is busy with {others[0]}")
        if models[self.config.model] == 'loaded':
            return
        # Both at once do not fit while the image model has the card to itself. Once the judge is
        # loaded, ComfyUI makes do with the memory that is left.
        self._comfyui.unload_models()
        self._wait_for_memory(cancelled)
        if models[self.config.model] == 'sleeping':     # after idle minutes: only a fresh start wakes it for sure
            self._command('unload')
            self._wait_for('unloaded', UNLOAD_TIMEOUT_SECS, cancelled)
        self._loaded = True
        self._command('load')
        self._wait_for('loaded', LOAD_TIMEOUT_SECS, cancelled)

    def _wait_for_memory(self, cancelled: Callable[[], bool]):
        """ComfyUI answers before it has unloaded anything, so watch the card itself."""
        deadline = time.monotonic() + FREE_TIMEOUT_SECS
        while (free := self._comfyui.get_free_vram() / 2**30) < self.config.vram_gb:
            if cancelled():
                raise Cancelled()
            if time.monotonic() > deadline:
                raise JudgeError(f"it needs {self.config.vram_gb:.1f} GB of video memory and only {free:.1f} are free")
            time.sleep(POLL_SECS)

    def release(self, for_good: bool = False):
        """Give the card back to the image model. When sharing, that is only needed at the end."""
        if self._loaded and (for_good or not self.share):
            self._command('unload')
            self._loaded = False
            if not for_good:
                self._wait_for('unloaded', UNLOAD_TIMEOUT_SECS)

    def ask(self, instructions: str, image: Image.Image, question: str, schema: dict[str, Any],
            cancelled: Callable[[], bool]) -> dict[str, Any]:
        """Show one picture, ask one question, and get an answer in the shape of the schema."""
        picture = 'data:image/jpeg;base64,' + base64.b64encode(to_jpeg(image)).decode()
        request = {
            'model': self.config.model,
            'stream': True,     # so that hanging up stops the model
            'max_tokens': 2500,
            'reasoning_effort': 'low',
            'messages': [
                {'role': 'system', 'content': instructions},
                {'role': 'user', 'content': [
                    {'type': 'image_url', 'image_url': {'url': picture}},
                    {'type': 'text', 'text': question},
                ]},
            ],
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'answer', 'schema': schema}},
        }
        deadline = time.monotonic() + ANSWER_TIMEOUT_SECS
        text = ''
        with requests.post(f'{self._url}/v1/chat/completions', headers=self._headers(), json=request,
                           stream=True, timeout=(10, ANSWER_TIMEOUT_SECS)) as response:
            if not response.ok:
                raise JudgeError(f"the server answered HTTP {response.status_code}")
            for line in response.iter_lines():
                if cancelled():
                    raise Cancelled()
                if time.monotonic() > deadline:
                    raise JudgeError(f"no answer after {ANSWER_TIMEOUT_SECS} seconds")
                if not line.startswith(b'data: ') or line == b'data: [DONE]':
                    continue
                for choice in json.loads(line[6:]).get('choices', []):
                    text += choice.get('delta', {}).get('content') or ''
        try:
            answer = json.loads(text)
            missing = [name for name in schema['required'] if name not in answer]
        except (ValueError, TypeError):
            raise JudgeError("the answer was cut off or not readable")
        if missing:
            raise JudgeError(f"the answer has no {missing[0]}")
        return answer
