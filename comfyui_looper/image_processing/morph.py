"""
Turns one scene into the next over several images, and keeps a scene from falling apart afterwards.

Denoise cannot do that on its own. Up to some value the old picture stays, and a little above it the
new one is there at once. So the new picture is made first, in one step, but only as a destination.
Every image of the morph then takes over some more patches of it, and the image model redraws the
mixture into one picture.

After that, a loop decays: detail melts, one color takes over and the subject grows out of the frame.
So every image gets back a share of the picture that its scene began with (hold_on). The scene zooms,
turns and drifts meanwhile. Mixing the picture in where it was used to hold the scene in place, but it
also drew a second, smaller face into the first, and cartoon eyes got several pupils. So hold does
both of its jobs on their own: it moves the image part of the way back to where its picture was, and
then mixes in the picture where the image shows it now.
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
ALIGN_SIZE = 256        # pixels per side when finding where the picture now is
ALIGN_SCALES = np.geomspace(0.5, 3.0, 37)   # sizes to try first, before refining the best few
ALIGN_MIN = 0.25        # below this likeness the picture is not found: the scene lost it, and it is mixed in where it was
PLACE = 0.5             # times the hold: share of the way back to where the picture was, per image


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
    image = _move_back(image, picture, PLACE * amount)
    placed, where = align(picture, image)
    held = Image.composite(placed, picture.convert('RGB').resize(image.size), Image.fromarray((where * 255).astype(np.uint8)))
    mixed = cv2.cvtColor(np.asarray(_mix(image, held, np.float32(amount))), cv2.COLOR_RGB2LAB).astype(np.float32)
    colors = cv2.cvtColor(np.asarray(picture.convert('RGB')), cv2.COLOR_RGB2LAB).astype(np.float32)
    whole = (0, 1)
    restored = (mixed - mixed.mean(whole)) * colors.std(whole) / np.maximum(mixed.std(whole), 1) + colors.mean(whole)
    share = min(HOLD_COLORS[0] * amount, HOLD_COLORS[1])
    mixed = np.clip(mixed * (1 - share) + restored * share, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(mixed, cv2.COLOR_LAB2RGB))


def _move_back(image: Image.Image, picture: Image.Image, share: float) -> Image.Image:
    """The image moved, scaled and turned this share of the way back to where its picture was."""
    found = _find(picture, image)
    if found is None or share <= 0:
        return image
    toward = (1 - share) * np.eye(3)[:2] + share * _to_full(found, image.size)
    # An image pulled back from a zoom does not reach the edges at first: the image model fills them in
    moved = cv2.warpAffine(np.asarray(image.convert('RGB')), toward, image.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return Image.fromarray(moved)


def _gray(image: Image.Image) -> np.ndarray:
    small = np.asarray(image.convert('L').resize((ALIGN_SIZE, ALIGN_SIZE), Image.Resampling.BILINEAR), np.float32) / 255
    return cv2.GaussianBlur(small, (0, 0), 1.5)


def _likeness(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    a, b = a[valid], b[valid]
    if a.size < valid.size / 4 or a.std() < 1e-3 or b.std() < 1e-3:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _find(picture: Image.Image, image: Image.Image) -> np.ndarray | None:
    """
    Where the image shows the picture now: the affine map from a spot of the image to the spot of the
    picture that belongs there, in ALIGN_SIZE pixels. None if the image no longer shows it.
    """
    target, source = _gray(image), _gray(picture)
    center = (ALIGN_SIZE / 2, ALIGN_SIZE / 2)
    ones = np.ones_like(source)
    warp = lambda m, a: cv2.warpAffine(a, m, (ALIGN_SIZE, ALIGN_SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def score(m: np.ndarray) -> float:
        return _likeness(warp(m, source), target, warp(m, ones) > 0.99)

    coarse = sorted(((score(m), m) for m in (cv2.getRotationMatrix2D(center, 0, 1 / s) for s in ALIGN_SCALES)), key=lambda x: -x[0])
    best = coarse[0]
    for _, m in coarse[:3]:
        try:
            _, m = cv2.findTransformECC(target, source, m.astype(np.float32), cv2.MOTION_AFFINE,
                                        (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4), None, 1)
        except cv2.error:
            continue
        found = score(m)
        if found > best[0]:
            best = (found, m)
    return np.asarray(best[1], np.float64) if best[0] >= ALIGN_MIN else None


def _to_full(m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """A map in ALIGN_SIZE pixels, for an image of this size."""
    sx, sy = size[0] / ALIGN_SIZE, size[1] / ALIGN_SIZE
    full = m.copy()
    full[0, 1] *= sx / sy
    full[1, 0] *= sy / sx
    full[0, 2] *= sx
    full[1, 2] *= sy
    return full


def align(picture: Image.Image, image: Image.Image) -> tuple[Image.Image, np.ndarray]:
    """
    The picture moved, scaled and turned to where the image shows it now, and how much of it to use at
    each pixel: less toward where it does not reach. If the image no longer shows it, it stays as it is.
    """
    pic = picture.convert('RGB').resize(image.size)
    found = _find(picture, image)
    if found is None:
        return pic, np.ones((image.height, image.width), np.float32)
    full = _to_full(found, image.size)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    placed = cv2.warpAffine(np.asarray(pic), full, image.size, flags=flags, borderMode=cv2.BORDER_REFLECT)
    where = cv2.warpAffine(np.ones((image.height, image.width), np.float32), full, image.size, flags=flags)
    # fade out toward the edge of what the picture covers, so no seam is drawn
    where = cv2.GaussianBlur(cv2.erode(where, np.ones((9, 9), np.uint8)), (0, 0), max(image.size) / 64)
    return Image.fromarray(placed), np.clip(where, 0, 1)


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
