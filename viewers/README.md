# Interactive viewers of the champions

A static web page in which the champions of the 32 runs can be watched walking, turned, coloured and cut open. Each
body is drawn from a 10-s replay of the champion. The public copy is at <https://ajhun.com/life-in-higher-dims>.

![The interactive page in a browser: its landing page, then the 4D ralker tab and the 5D ralker tab playing](../docs/media/viewer_tabs.gif)

*The landing page, then the tabs "4D ralker" (the 4D champion of seed 7: a large view and three small views that each
leave out one axis) and "5D ralker" (the 5D champion of seed 42: a large view and four small views).*

## Open it locally

```
cd viewers
python3 -m http.server 8000 --bind 127.0.0.1
```

Then open <http://127.0.0.1:8000/>. The page needs a browser with WebGL2. It has no server code and no build step,
so the entry page and the `lihd/` folder can be copied to any static host.

## Tabs

| Tab | Body |
|---|---|
| 3D | the main 3D champion of seed 42, a walker (81.2 m in 10 s) |
| 4D walker | the main 4D champion of seed 123, which walks without rolling (68.8 m) |
| 4D *ralker* | the main 4D champion of seed 7, which rolls and walks at once (80.7 m, 11.4 turns) |
| 5D walker | the 5D champion of the rolling-penalised run of seed 7 (49.0 m, 0.06 turns) |
| 5D *ralker* | the main 5D champion of seed 42 (63.9 m, 10.7 turns) |
| Method | how bodies are built from cells, how a brain learns and how evolution selects, with two live 2D figures from illustration runs |
| Explore | all 32 champions: choose which axes to draw, colour by a hidden axis or by height, cut the body with a hyperplane, turn it through a hidden direction, scrub the 10 s |

Axis 0 (x) is the direction of travel and the last axis is up. The small panels under the main view show the same
body along other triples of axes. In the address, `#4d_ralker` opens a tab and `#explore/<id>` opens Explore on a
body; the ids are in `lihd/data/manifest_all32.json`.

## Files

```
life-in-higher-dims.html, index.html   the page (two copies)
lihd/site.config.js                    links, tab order, captions and default views
lihd/assets/                           the WebGL2 viewer, the page shell, the Explore and landing views
lihd/data/<id>.json, <id>.bin          one pack per champion, and manifest_all32.json
lihd/method/                           the Method tab
build_packs.py, champions_table.csv    rebuild the packs from the dense replays
```

## Building the packs

```
python scripts/fetch_large_data.py replays
python viewers/build_packs.py                      # all 32 packs, written into viewers/lihd/
python viewers/build_packs.py --only 3d_s42 --out packs_check
```

`build_packs.py` reads the dense replays in `large_data/dense_replays/` and the champion table. A pack is a JSON
header and a binary file: node positions as 16-bit integers at 30 frames per second, the elements, the boundary
triangles and the muscles. The docstring of `build_packs.py` gives the format.
