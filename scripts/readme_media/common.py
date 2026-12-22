"""Shared helpers of the README animations: the paper's colours, the output folder, and GIF encoding.

The animations are written as GIF files to docs/media/ (plain git, not Git LFS; see .gitattributes).
Encoding needs ffmpeg on the PATH (palettegen and paletteuse: one optimised palette per animation).
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MEDIA = ROOT / "docs" / "media"

# The paper's colour per dimension (analysis/common/style.py, viewers/lihd/assets/js/lihd-viewer.js).
DIM_COLOURS = {2: "#440154", 3: "#31688e", 4: "#1f9e89", 5: "#5cb83f"}
PAPER = "#f8f7f2"   # the viewers' page colour, used as the background of every animation
INK = "#191a1b"


def encode_gif(frames, out: Path, fps: float, width: int | None = None, colours: int = 128,
               dither: str = "bayer:bayer_scale=4", loop: bool = True) -> Path:
    """Write PIL images (or PNG paths) as one looping GIF with a single optimised palette.

    frames: list of PIL.Image or paths; fps: frames per second; width: scale to this width (keeps
    the aspect ratio); colours: palette size (at most 256); dither: an ffmpeg paletteuse dither."""
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed to encode the animations (it was not found on the PATH)")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            dst = Path(tmp) / f"f{i:05d}.png"
            if isinstance(f, (str, Path)):
                shutil.copyfile(f, dst)
            else:
                f.convert("RGB").save(dst)
        scale = f"scale={width}:-2:flags=lanczos," if width else ""
        graph = (f"[0:v]{scale}split[a][b];[a]palettegen=max_colors={colours}:stats_mode=full[p];"
                 f"[b][p]paletteuse=dither={dither}:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(Path(tmp) / "f%05d.png"),
                        "-filter_complex", graph, "-loop", "0" if loop else "-1", str(out)], check=True)
    return out
