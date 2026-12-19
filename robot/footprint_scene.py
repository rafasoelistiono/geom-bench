"""Two-block stability task on the same ALOHA table as Cube Stacking."""

import random

from . import stack_scene


# The documented benchmark footprints in metres. Exactly one ordered pair fits.
FOOTPRINTS = ((0.048, 0.100), (0.040, 0.070), (0.038, 0.130), (0.055, 0.030), (0.050, 0.060))


def layout(seed):
    """The base starts left and the top starts beyond the left arm's reach."""
    source = stack_scene.default_layout()
    choices = sorted(source, key=lambda row: row[2])
    places = [choices[i][2:4] for i in (0, -1, 1, 2, -2)]
    ids = [f"block_{color}" for color in ("red", "blue", "green", "purple", "yellow")]
    if seed is not None:
        random.Random(seed).shuffle(ids)
    colors = dict(zip(stack_scene.BLOCK_IDS, stack_scene.BLOCK_RGBA))
    rows = [(name, width, *xy, colors[name])
            for name, (width, _), xy in zip(ids, FOOTPRINTS, places)]
    return rows, {name: depth for name, (_, depth) in zip(ids, FOOTPRINTS)}
