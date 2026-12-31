"""
Turns one scene into the next over several images, and keeps a scene from falling apart afterwards.

Denoise cannot do that on its own. Up to some value the old picture stays, and a little above it the
new one is there at once. So the new picture is made first, in one step, but only as a destination.
Every image of the morph then takes over some more patches of it, and the image model redraws the
mixture into one picture.

After that, a loop decays: detail melts, one color takes over and the subject grows out of the frame.
So every image gets back a share of the picture that its scene began with (hold_on).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

MAX_MORPH = 100         # images
# Effects that turn the whole picture into another one at once. In a morph, they come in with the destination.
INSTANT_EFFECTS = {'kaleidoscope', 'mirror'}
PATCH_GRIDS = (4, 1.0), (8, 0.6), (16, 0.3)     # cells per side, and how much they count
SOFT_BORDER = 0.25      # how gradually a patch ends
REFRESH = 0.5           # share of the destination where it has already arrived, so that it does not drift away
HOLD_COLORS = 2.4, 0.6  # how much of the colors is restored: this many times the hold, but never more than this


@dataclass(frozen=True)
class MorphStep:
    """Where an image is on the way from one scene to the next."""
    start: int                      # the first iteration of the morph
    step: int                       # 1 for the first image, `length` for the last
    length: int


def check_morph(value: object) -> int:
    """The number of images a morph may take. 0 means that the next scene just starts."""
    if not isinstance(value, int) or isinstance(value, bool) or not (value == 0 or 2 <= value <= MAX_MORPH):
        raise ValueError(f"morph must be 0 (off) or a whole number from 2 to {MAX_MORPH}")
    return value


def _arrival_order(size: tuple[int, int], seed: int) -> np.ndarray:
    """When each spot changes, from 0 to 1. Neighbors change at about the same time, and every moment is equally busy."""
    rng = np.random.default_rng(seed)
    clouds = sum(
        weight * np.asarray(Image.fromarray(rng.random((cells, cells), dtype=np.float32)).resize((128, 128), Image.Resampling.BICUBIC))
        for cells, weight in PATCH_GRIDS)
    order = clouds.ravel().argsort().argsort().reshape(clouds.shape) / clouds.size
    return np.asarray(Image.fromarray(order.astype(np.float32)).resize(size, Image.Resampling.BICUBIC))


def pull_toward(image: Image.Image, destination: Image.Image, step: int, length: int, seed: int = 0) -> Image.Image:
    """The image with the share of the destination that belongs to this step. Use one seed for a whole morph."""
    order = _arrival_order(image.size, seed)
    arrived = lambda share: np.clip((share * (1 + SOFT_BORDER) - order) / SOFT_BORDER, 0, 1)
    share = (arrived(step / length) * (1 - (1 - REFRESH) * arrived((step - 1) / length)))[..., None]

    return _mix(image, destination, share)


def hold_on(image: Image.Image, picture: Image.Image, amount: float) -> Image.Image:
    """The image with some of its scene's own picture in it, and most of that picture's colors."""
    amount = min(max(amount, 0), 1)
    mixed = cv2.cvtColor(np.asarray(_mix(image, picture, np.float32(amount))), cv2.COLOR_RGB2LAB).astype(np.float32)
    colors = cv2.cvtColor(np.asarray(picture.convert('RGB')), cv2.COLOR_RGB2LAB).astype(np.float32)
    whole = (0, 1)
    restored = (mixed - mixed.mean(whole)) * colors.std(whole) / np.maximum(mixed.std(whole), 1) + colors.mean(whole)
    share = min(HOLD_COLORS[0] * amount, HOLD_COLORS[1])
    mixed = np.clip(mixed * (1 - share) + restored * share, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(mixed, cv2.COLOR_LAB2RGB))


def _mix(image: Image.Image, other: Image.Image, share: np.ndarray) -> Image.Image:
    old = np.asarray(image.convert('RGB'), np.float32)
    new = np.asarray(other.convert('RGB').resize(image.size), np.float32)
    mixed = old * (1 - share) + new * share
    # Averaging two pictures washes them out, more with every step, so put the contrast back
    whole = (0, 1)
    contrast = old.std(whole) * (1 - share.mean()) + new.std(whole) * share.mean()
    mean = mixed.mean(whole)
    mixed = (mixed - mean) * contrast / np.maximum(mixed.std(whole), 1) + mean
    return Image.fromarray(np.clip(mixed, 0, 255).astype(np.uint8))
