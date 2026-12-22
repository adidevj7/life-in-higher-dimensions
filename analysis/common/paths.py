"""Locations inside the repository, so that no script holds an absolute path."""
import sys
from pathlib import Path

if sys.version_info < (3, 13):
    sys.exit(f"Python 3.13 or later is needed (this is {sys.version.split()[0]}); see docs/reproduce.md")

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data"
CHAMPIONS = DATA / "champions"
RUNS = DATA / "runs"
FIGURE_DATA = DATA / "figures"
LARGE_DATA = REPO / "large_data"       # large files, tracked with Git LFS; see large_data/README.md
OUTPUTS = REPO / "outputs"             # figures and tables written by the scripts (not tracked by git)

DIMENSIONS = (2, 3, 4, 5)
MAIN_SEEDS = (42, 7, 123, 2026, 2718)
ROLLING_PENALISED_SEEDS = (42, 7, 123)
GRAVITY = 9.8                          # m s^-2, along the last axis
MOBILE_FROUDE = 0.16                   # a body is mobile if Fr_L >= 0.16


def output_path(name):
    """Path of an output file, creating the folder if needed."""
    OUTPUTS.mkdir(exist_ok=True)
    return OUTPUTS / name


# --------------------------------------------------------------------------------------
# Large files (Git LFS). A clone made without git-lfs, or with GIT_LFS_SKIP_SMUDGE=1, holds a pointer
# file of about 130 bytes in place of each large file. Every script that reads large_data/ checks its
# inputs with ``require_large`` and stops with one message (exit code 2) if a file is missing or still a
# pointer.

LFS_POINTER_PREFIX = b"version https://git-lfs"
# folder under large_data/ -> part of scripts/fetch_large_data.py
LARGE_PARTS = {"champion_brains": "champions", "dense_replays": "replays", "organisms": "organisms",
               "figure_replays": "figures", "figure_inputs": "figures"}


def large_status(path):
    """'ok', 'missing' or 'pointer' (a Git LFS pointer file that has not been fetched)."""
    path = Path(path)
    if not path.is_file():
        return "missing"
    with open(path, "rb") as fh:
        head = fh.read(len(LFS_POINTER_PREFIX))
    return "pointer" if head == LFS_POINTER_PREFIX else "ok"


def _shown(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(REPO).as_posix()
    except ValueError:
        return str(path)


def large_problems(paths_or_folder):
    """[(path, status)] of the files that are missing or pointers. A folder is checked file by file
    (an absent or empty folder counts as missing)."""
    items = [paths_or_folder] if isinstance(paths_or_folder, (str, Path)) else list(paths_or_folder)
    bad = []
    for item in items:
        item = Path(item)
        if item.is_dir():
            files = [p for p in sorted(item.rglob("*")) if p.is_file()]
            if not files:
                bad.append((item, "missing"))
            bad += [(p, s) for p in files if (s := large_status(p)) != "ok"]
        else:
            s = large_status(item)
            if s != "ok":
                bad.append((item, s))
    return bad


def large_data_message(bad, folder):
    """The message printed when large files are not available."""
    part = LARGE_PARTS.get(folder, "all")
    words = {"missing": "missing", "pointer": "a Git LFS pointer, not fetched"}
    lines = ["This step needs large files that are not available here:"]
    lines += [f"  {_shown(p)}: {words[s]}" for p, s in bad[:5]]
    if len(bad) > 5:
        lines.append(f"  ... and {len(bad) - 5} more")
    lines += [f"They are the part '{part}' of the large files (large_data/{folder}/, tracked with Git LFS; "
              "see large_data/README.md). Fetch them with",
              f"    python scripts/fetch_large_data.py {part}",
              "or, with git-lfs installed (https://git-lfs.com),",
              f"    git lfs pull --include \"large_data/{folder}/**\""]
    return "\n".join(lines)


def require_large(paths_or_folder, folder):
    """Return the argument if every file is present and fetched; otherwise print one message and exit
    with code 2. ``folder`` is the part's folder under large_data/ (e.g. "dense_replays")."""
    bad = large_problems(paths_or_folder)
    if bad:
        print(large_data_message(bad, folder), file=sys.stderr, flush=True)
        raise SystemExit(2)
    return paths_or_folder
