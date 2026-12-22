"""Figure style shared by every figure of the paper.

One font (Latin Modern Roman, the face of the paper's body text) and one colour per
dimension. Import this module before drawing; call ``apply()`` again after anything
that resets Matplotlib's settings.
"""
from pathlib import Path

import matplotlib
from matplotlib import font_manager

FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT_FAMILY = "Latin Modern Roman"
_FONT_FILES = ("lmroman10-regular", "lmroman10-bold", "lmroman10-italic", "lmroman10-bolditalic")

# Four steps of viridis, dark to light. Colour-blind safe and distinguishable in
# greyscale; the yellow end is left out so that every line reads on white.
DIM_COLOURS = {2: "#440154", 3: "#31688e", 4: "#1f9e89", 5: "#5cb83f"}

# Axis letters: x is the direction of travel, the last axis of a body is up.
AXIS_LETTERS = "xyzwv"


def apply():
    """Register the font and set the Matplotlib defaults used in the paper."""
    wanted = {str(FONT_DIR / f"{name}.ttf") for name in _FONT_FILES}
    for path in sorted(wanted):
        font_manager.fontManager.addfont(path)
    # A system may hold other optical sizes under the same family name; keep the 10-pt cuts only.
    manager = font_manager.fontManager
    manager.ttflist[:] = [f for f in manager.ttflist if not (f.name == FONT_FAMILY and f.fname not in wanted)]
    manager._findfont_cached.cache_clear()
    matplotlib.rcParams.update({
        "font.family": "serif",
        "font.serif": [FONT_FAMILY],
        "font.sans-serif": [FONT_FAMILY],
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })
    return FONT_FAMILY


apply()
