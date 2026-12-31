"""
Text as flat shapes. The built-in text of the viewers always comes with a black box behind it.
"""

import functools

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

# Segoe UI on Windows, elsewhere the font that ships with matplotlib
FONT = FontProperties(family=["Segoe UI", "DejaVu Sans"], weight="semibold")


@functools.lru_cache(maxsize=256)
def _glyph(char):
    """
    Trapezoids that fill one character of size 1, (N, 4, 2) counter-clockwise, and its width.

    The outline is cut at the height of every corner. Between two cuts it has only straight edges, and the area
    between edge 1 and 2, 3 and 4 and so on is inside. That also gets the holes of letters right.
    """
    # The advance of a character is the distance it moves a following one by
    width = TextPath((0, 0), char + "|", size=1, prop=FONT).get_extents().x1 - _bar_right()
    if char.isspace():  # matplotlib cannot build an empty path
        return np.zeros((0, 4, 2)), width
    outline = TextPath((0, 0), char, size=1, prop=FONT)
    edges = [(a, b) for p in outline.to_polygons(closed_only=True) for a, b in zip(p[:-1], p[1:]) if a[1] != b[1]]
    if not edges:
        return np.zeros((0, 4, 2)), width
    edges = np.array(edges)
    cuts = np.unique(edges[:, :, 1])
    shapes = []
    for low, high in zip(cuts[:-1], cuts[1:]):
        if high - low < 1e-6:
            continue
        ends = np.sort(edges[:, :, 1], axis=1)
        across = edges[(ends[:, 0] < (low + high) / 2) & (ends[:, 1] > (low + high) / 2)]
        (x0, y0), (x1, y1) = across[:, 0].T, across[:, 1].T
        x_low = x0 + (low - y0) * (x1 - x0) / (y1 - y0)
        x_high = x0 + (high - y0) * (x1 - x0) / (y1 - y0)
        order = np.argsort(x_low + x_high)
        for i, j in zip(order[::2], order[1::2]):
            shapes.append([(x_low[i], low), (x_low[j], low), (x_high[j], high), (x_high[i], high)])
    return np.array(shapes), width


@functools.lru_cache(maxsize=1)
def _bar_right():
    return TextPath((0, 0), "|", size=1, prop=FONT).get_extents().x1


def text_quads(text, size, centered=False):
    """Quads (N, 4, 2) of a line of text on the baseline y = 0, x to the right."""
    x, parts = 0.0, []
    for char in text:
        shapes, width = _glyph(char)
        parts.append(shapes + [x, 0.0])
        x += width
    quads = np.concatenate(parts) if parts else np.zeros((0, 4, 2))
    return (quads - [x / 2.0 if centered else 0.0, 0.0]) * size
