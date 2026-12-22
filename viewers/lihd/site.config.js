/* site.config.js: the one file to edit for "Life in Higher Dimensions".

   How to edit
   - Change a value between the quotes or after the colon, save, reload the page.
   - Keep the commas at the ends of lines and the brackets as they are.
   - Lines starting with // are notes and are ignored.

   File paths (pack, picture) are relative to the page life-in-higher-dims.html,
   which sits next to this lihd/ folder.

   Words used below
   - axes: numbers for the body's directions. 0 = x (the way it travels),
     1 = y, 2 = z, 3 = w, 4 = v. The LAST axis of each body is up (gravity):
     2 in 3D, 3 in 4D, 4 in 5D.
   - view.axes [right, depth, up]: the three directions drawn on screen.
     Leave out the up axis and you get a view from above with no floor.
   - view.colour.by: "plain" (the dimension colour), "axis" (colour by the
     axis number given in colour.axis, usually a hidden one), "height",
     or "cell" (every cell its own colour).
   - view.camera: az = turn round the body in degrees (positive = from the
     front-right, negative = from behind-left), el = height of the eye in degrees above the floor,
     dist = distance in body sizes (bigger = smaller body on screen).
   - view.surface: "solid", "see-through" or "struts".
   - view.turn: turn the body through a hidden direction before drawing,
     plane = the two axes that mix, angle in degrees (0 = no turn).
   - view.speed: 1 = real time, 0.5 = half speed. view.start: seconds.
   - view.slice (Explore only; the public tabs ignore it): null, or a list of
     cuts across hidden axes, e.g. [{ axis: 1, at: 0.2 }] = cut at y = +0.2 m
     from the centre of mass. One cut in 4D, one or two in 5D.
   - view.colour.by also "wheel" (colour: { by: "wheel", axes: [1, 2] }: a colour
     wheel of two hidden axes) and "drop" (each view coloured by what it drops:
     one dropped axis = that axis, two = the wheel of both).
   - view.markers (3D): null, or { style: "posts" | "trail" | "ghosts", ... }.
   - small: the small views under the main one, [{ axes: [...] }, ...]; each is the
     same body, synchronised, drawn along its own three axes.
   - options: { A: {...}, B: {...}, C: {...} } and option: "A". THE DEFAULT IS THE
     ONE LINE option: "A" in each body; change the letter to choose. Each option has
     a label, a title (the one-line tooltip on its chip) and a view block that is
     merged over the body's view; swap: true lets a tap on a small view show it large.
     ?opt=B in the address opens option B of that tab.
   - Explore with ?edit=1 in the address has a "copy this view" button that
     gives a ready view: { ... } block for the body on screen.
*/
window.LIHD_CONFIG = {
  title: "Life in Higher Dimensions",

  // the two links at the top right
  links: {
    arxiv: "https://arxiv.org/abs/2612.29177",
    video: "#"
  },

  // tab order. Creature tabs use the names in "creatures" below (any of them
  // can be added, e.g. "5d_walker"); "method" and "explore" are the two tabs
  // set apart on the right. Bodies without a tab still appear in Explore.
  // The word "ralker" is put in italics by the page wherever it shows.
  tabs: ["3d", "4d_walker", "4d_ralker", "5d_walker", "5d_ralker", "method", "explore"],

  // the name shown on the Explore tab
  exploreName: "Explore",
  methodName: "Method",

  // Explore: every champion of the paper's table (20 main + 12 rolling penalised), from
  // lihd/data/manifest_all32.json. gait "ralker" = a main champion that rolls (turns > 0.9).
  // view = the default view for that dimension (2D: flat body, side view).
  explore: {
    bodies: [
      { id: "2d_s42", dim: 2, seed: 42, campaign: "main", gait: "walker", pack: "lihd/data/2d_s42.json",
        label: "2D seed 42", caption: "79.0 m in 10 s, 8.89 m/s, 1.49 body lengths per second.",
        view: { axes: [0, -1, 1], colour: { by: "plain" }, camera: { az: 0, el: 4, dist: 3.0 } } },
      { id: "2d_s7", dim: 2, seed: 7, campaign: "main", gait: "walker", pack: "lihd/data/2d_s7.json",
        label: "2D seed 7", caption: "79.8 m in 10 s, 8.68 m/s, 0.93 body lengths per second.",
        view: { axes: [0, -1, 1], colour: { by: "plain" }, camera: { az: 0, el: 4, dist: 3.0 } } },
      { id: "2d_s123", dim: 2, seed: 123, campaign: "main", gait: "walker", pack: "lihd/data/2d_s123.json",
        label: "2D seed 123", caption: "78.4 m in 10 s, 8.40 m/s, 0.90 body lengths per second.",
        view: { axes: [0, -1, 1], colour: { by: "plain" }, camera: { az: 0, el: 4, dist: 3.0 } } },
      { id: "2d_s2026", dim: 2, seed: 2026, campaign: "main", gait: "walker", pack: "lihd/data/2d_s2026.json",
        label: "2D seed 2026", caption: "76.9 m in 10 s, 8.48 m/s, 1.14 body lengths per second.",
        view: { axes: [0, -1, 1], colour: { by: "plain" }, camera: { az: 0, el: 4, dist: 3.0 } } },
      { id: "2d_s2718", dim: 2, seed: 2718, campaign: "main", gait: "walker", pack: "lihd/data/2d_s2718.json",
        label: "2D seed 2718", caption: "75.8 m in 10 s, 8.28 m/s, 1.45 body lengths per second.",
        view: { axes: [0, -1, 1], colour: { by: "plain" }, camera: { az: 0, el: 4, dist: 3.0 } } },
      { id: "3d_s42", dim: 3, seed: 42, campaign: "main", gait: "walker", pack: "lihd/data/3d_s42.json",
        label: "3D seed 42", caption: "81.2 m in 10 s, 8.85 m/s, 2.29 body lengths per second, 0.05 turns.",
        view: { axes: [0, 1, 2], colour: { by: "plain" }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "3d_s7", dim: 3, seed: 7, campaign: "main", gait: "walker", pack: "lihd/data/3d_s7.json",
        label: "3D seed 7", caption: "77.0 m in 10 s, 8.21 m/s, 2.75 body lengths per second, 0.01 turns.",
        view: { axes: [0, 1, 2], colour: { by: "plain" }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "3d_s123", dim: 3, seed: 123, campaign: "main", gait: "walker", pack: "lihd/data/3d_s123.json",
        label: "3D seed 123", caption: "78.8 m in 10 s, 8.64 m/s, 2.61 body lengths per second, 0.10 turns.",
        view: { axes: [0, 1, 2], colour: { by: "plain" }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "3d_s2026", dim: 3, seed: 2026, campaign: "main", gait: "walker", pack: "lihd/data/3d_s2026.json",
        label: "3D seed 2026", caption: "76.0 m in 10 s, 8.33 m/s, 2.67 body lengths per second, 0.00 turns.",
        view: { axes: [0, 1, 2], colour: { by: "plain" }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "3d_s2718", dim: 3, seed: 2718, campaign: "main", gait: "walker", pack: "lihd/data/3d_s2718.json",
        label: "3D seed 2718", caption: "76.2 m in 10 s, 8.40 m/s, 2.22 body lengths per second, 0.18 turns.",
        view: { axes: [0, 1, 2], colour: { by: "plain" }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "4d_s42", dim: 4, seed: 42, campaign: "main", gait: "walker", pack: "lihd/data/4d_s42.json",
        label: "4D seed 42", caption: "63.5 m in 10 s, 6.84 m/s, 2.89 body lengths per second, 0.07 turns.",
        view: { axes: [0, 2, 3], colour: { by: "axis", axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "4d_ralker_s7", dim: 4, seed: 7, campaign: "main", gait: "ralker", pack: "lihd/data/4d_ralker_s7.json",
        label: "4D seed 7", caption: "80.7 m in 10 s, 8.86 m/s, 3.17 body lengths per second, 11.4 turns.",
        view: { axes: [0, 2, 3], colour: { by: "axis", axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "4d_walker_s123", dim: 4, seed: 123, campaign: "main", gait: "walker", pack: "lihd/data/4d_walker_s123.json",
        label: "4D seed 123", caption: "68.8 m in 10 s, 7.47 m/s, 3.18 body lengths per second, 0.11 turns.",
        view: { axes: [0, 2, 3], colour: { by: "axis", axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "4d_ralker_s2026", dim: 4, seed: 2026, campaign: "main", gait: "ralker", pack: "lihd/data/4d_ralker_s2026.json",
        label: "4D seed 2026", caption: "78.2 m in 10 s, 8.65 m/s, 3.25 body lengths per second, 9.8 turns.",
        view: { axes: [0, 2, 3], colour: { by: "axis", axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "4d_s2718", dim: 4, seed: 2718, campaign: "main", gait: "walker", pack: "lihd/data/4d_s2718.json",
        label: "4D seed 2718", caption: "70.4 m in 10 s, 7.79 m/s, 2.19 body lengths per second, 0.15 turns.",
        view: { axes: [0, 2, 3], colour: { by: "axis", axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "5d_ralker_s42", dim: 5, seed: 42, campaign: "main", gait: "ralker", pack: "lihd/data/5d_ralker_s42.json",
        label: "5D seed 42", caption: "63.9 m in 10 s, 7.09 m/s, 2.59 body lengths per second, 10.7 turns.",
        view: { axes: [0, 3, 4], colour: { by: "wheel", axes: [1, 2] }, camera: { az: 28, el: 16, dist: 3.6 } } },
      { id: "5d_s7", dim: 5, seed: 7, campaign: "main", gait: "ralker", pack: "lihd/data/5d_s7.json",
        label: "5D seed 7", caption: "57.8 m in 10 s, 6.52 m/s, 2.86 body lengths per second, 12.6 turns.",
        view: { axes: [0, 3, 4], colour: { by: "wheel", axes: [1, 2] }, camera: { az: 28, el: 16, dist: 3.6 } } },
      { id: "5d_ralker_s123", dim: 5, seed: 123, campaign: "main", gait: "ralker", pack: "lihd/data/5d_ralker_s123.json",
        label: "5D seed 123", caption: "56.6 m in 10 s, 6.59 m/s, 3.29 body lengths per second, 10.9 turns.",
        view: { axes: [0, 3, 4], colour: { by: "wheel", axes: [1, 2] }, camera: { az: 28, el: 16, dist: 3.6 } } },
      { id: "5d_s2026", dim: 5, seed: 2026, campaign: "main", gait: "ralker", pack: "lihd/data/5d_s2026.json",
        label: "5D seed 2026", caption: "59.2 m in 10 s, 6.72 m/s, 3.00 body lengths per second, 11.7 turns.",
        view: { axes: [0, 3, 4], colour: { by: "wheel", axes: [1, 2] }, camera: { az: 28, el: 16, dist: 3.6 } } },
      { id: "5d_s2718", dim: 5, seed: 2718, campaign: "main", gait: "ralker", pack: "lihd/data/5d_s2718.json",
        label: "5D seed 2718", caption: "54.6 m in 10 s, 6.22 m/s, 1.91 body lengths per second, 8.0 turns.",
        view: { axes: [0, 3, 4], colour: { by: "wheel", axes: [1, 2] }, camera: { az: 28, el: 16, dist: 3.6 } } },
      { id: "2d_pen_s42", dim: 2, seed: 42, campaign: "pen", gait: "walker", pack: "lihd/data/2d_pen_s42.json",
        label: "2D seed 42, rolling penalised", caption: "Rolling penalised: 74.3 m in 10 s, 8.07 m/s, 1.26 body lengths per second.",
        view: { axes: [0, -1, 1], colour: { by: "plain" }, camera: { az: 0, el: 4, dist: 3.0 } } },
      { id: "2d_pen_s7", dim: 2, seed: 7, campaign: "pen", gait: "walker", pack: "lihd/data/2d_pen_s7.json",
        label: "2D seed 7, rolling penalised", caption: "Rolling penalised: 81.1 m in 10 s, 8.73 m/s, 1.30 body lengths per second.",
        view: { axes: [0, -1, 1], colour: { by: "plain" }, camera: { az: 0, el: 4, dist: 3.0 } } },
      { id: "2d_pen_s123", dim: 2, seed: 123, campaign: "pen", gait: "walker", pack: "lihd/data/2d_pen_s123.json",
        label: "2D seed 123, rolling penalised", caption: "Rolling penalised: 86.7 m in 10 s, 9.51 m/s, 1.11 body lengths per second.",
        view: { axes: [0, -1, 1], colour: { by: "plain" }, camera: { az: 0, el: 4, dist: 3.0 } } },
      { id: "3d_pen_s42", dim: 3, seed: 42, campaign: "pen", gait: "walker", pack: "lihd/data/3d_pen_s42.json",
        label: "3D seed 42, rolling penalised", caption: "Rolling penalised: 77.9 m in 10 s, 8.34 m/s, 2.32 body lengths per second, 0.02 turns.",
        view: { axes: [0, 1, 2], colour: { by: "plain" }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "3d_pen_s7", dim: 3, seed: 7, campaign: "pen", gait: "walker", pack: "lihd/data/3d_pen_s7.json",
        label: "3D seed 7, rolling penalised", caption: "Rolling penalised: 76.6 m in 10 s, 8.25 m/s, 2.65 body lengths per second, 0.02 turns.",
        view: { axes: [0, 1, 2], colour: { by: "plain" }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "3d_pen_s123", dim: 3, seed: 123, campaign: "pen", gait: "walker", pack: "lihd/data/3d_pen_s123.json",
        label: "3D seed 123, rolling penalised", caption: "Rolling penalised: 75.8 m in 10 s, 8.25 m/s, 2.39 body lengths per second, 0.04 turns.",
        view: { axes: [0, 1, 2], colour: { by: "plain" }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "4d_pen_s42", dim: 4, seed: 42, campaign: "pen", gait: "walker", pack: "lihd/data/4d_pen_s42.json",
        label: "4D seed 42, rolling penalised", caption: "Rolling penalised: 69.5 m in 10 s, 7.56 m/s, 3.10 body lengths per second, 0.12 turns.",
        view: { axes: [0, 2, 3], colour: { by: "axis", axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "4d_pen_s7", dim: 4, seed: 7, campaign: "pen", gait: "walker", pack: "lihd/data/4d_pen_s7.json",
        label: "4D seed 7, rolling penalised", caption: "Rolling penalised: 70.8 m in 10 s, 7.75 m/s, 2.55 body lengths per second, 0.10 turns.",
        view: { axes: [0, 2, 3], colour: { by: "axis", axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "4d_pen_s123", dim: 4, seed: 123, campaign: "pen", gait: "walker", pack: "lihd/data/4d_pen_s123.json",
        label: "4D seed 123, rolling penalised", caption: "Rolling penalised: 71.0 m in 10 s, 7.68 m/s, 2.98 body lengths per second, 0.11 turns.",
        view: { axes: [0, 2, 3], colour: { by: "axis", axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 } } },
      { id: "5d_pen_s42", dim: 5, seed: 42, campaign: "pen", gait: "walker", pack: "lihd/data/5d_pen_s42.json",
        label: "5D seed 42, rolling penalised", caption: "Rolling penalised: 39.7 m in 10 s, 4.40 m/s, 1.44 body lengths per second, 0.09 turns.",
        view: { axes: [0, 3, 4], colour: { by: "wheel", axes: [1, 2] }, camera: { az: 28, el: 16, dist: 3.6 } } },
      { id: "5d_walker_pen_s7", dim: 5, seed: 7, campaign: "pen", gait: "walker", pack: "lihd/data/5d_walker_pen_s7.json",
        label: "5D seed 7, rolling penalised", caption: "Rolling penalised: 49.0 m in 10 s, 5.52 m/s, 2.48 body lengths per second, 0.06 turns.",
        view: { axes: [0, 3, 4], colour: { by: "wheel", axes: [1, 2] }, camera: { az: 28, el: 16, dist: 3.6 } } },
      { id: "5d_pen_s123", dim: 5, seed: 123, campaign: "pen", gait: "walker", pack: "lihd/data/5d_pen_s123.json",
        label: "5D seed 123, rolling penalised", caption: "Rolling penalised: 47.0 m in 10 s, 5.37 m/s, 2.06 body lengths per second, 0.06 turns.",
        view: { axes: [0, 3, 4], colour: { by: "wheel", axes: [1, 2] }, camera: { az: 28, el: 16, dist: 3.6 } } }
    ]
  },

  creatures: {
    "3d": {
      label: "3D",                       // tab text
      name: "3D walker",                 // longer name, for the Explore picker
      dim: 3,
      pack: "lihd/data/3d_s42.json",
      picture: "lihd/assets/img/thumb_3d_s42.png",
      short: "Walks in three dimensions.",                 // one line for the landing card
      caption: "Walks in three dimensions: 81.2 m in 10 s, 2.29 body lengths per second.",
      // 3D: three ways of showing how far it moves. Default: the line below.
      option: "A",
      options: {
        A: { label: "distance posts every 5 m", title: "Start line, floor marks every 5 m with labels and 1 m ticks",
             view: { markers: { style: "posts", every: 5, minor: 1 },
                     camera: { az: 20, el: 24, dist: 4.6 } } },   // pulled back so two or more posts show
        B: { label: "trail and distance", title: "Start line, the path of the centre of mass on the floor and a running distance",
             view: { markers: { style: "trail" } } },
        C: { label: "a copy every half second", title: "Start line and a faint copy of the body left every half second",
             view: { markers: { style: "ghosts", every: 0.5 },
                     camera: { az: 8, el: 30, dist: 8, pan: [-2.6, 0, 0] } } }
      },
      view: {
        axes: [0, 1, 2],                  // x, y, z (up)
        colour: { by: "plain" },
        camera: { az: 28, el: 16, dist: 3.2 },
        surface: "solid",
        turn: { plane: [0, 1], angle: 0 },
        speed: 1, start: 0, follow: true, slice: null
      }
    },

    "4d_walker": {
      label: "4D",
      name: "4D walker",
      dim: 4,
      pack: "lihd/data/4d_walker_s123.json",
      picture: "lihd/assets/img/thumb_4d_walker_s123.png",
      short: "Walks without rolling.",                 // one line for the landing card
      caption: "Walks without rolling: 68.8 m in 10 s, 3.18 body lengths per second.",
      // the small views (1:3 in 4D, 1:2:2 in 5D): same body, synchronised, each drops other axes
      small: [
        { axes: [1, 2, 3] },   // drop x: y, z, w
        { axes: [0, 1, 3] },   // drop z: x, y, w
        { axes: [0, 1, 2] }    // drop w (up): x, y, z, plan view, no floor
      ],
      // colour options. Default: the line below.
      option: "A",
      options: {
        A: { label: "colour by missing axis", title: "Each view is coloured by the axis it drops",
             view: { colour: { by: "drop" } } },
        B: { label: "same colour per cell", title: "Every cell keeps one colour in all four views, so the eye can follow it",
             view: { colour: { by: "cell" } } },
        C: { label: "tap a view to enlarge", title: "Coloured by the missing axis; tap a small view to show it large",
             view: { colour: { by: "drop" } }, swap: true }
      },
      view: {
        axes: [0, 2, 3],                  // x, z, w (up); y is hidden
        colour: { by: "axis", axis: 1 },  // colour = the hidden y
        camera: { az: 28, el: 16, dist: 2.85 },  // 2.85: less empty band above the body
        surface: "solid",
        turn: { plane: [1, 2], angle: 0 },
        speed: 1, start: 0, follow: true, slice: null
      }
    },

    "4d_ralker": {
      label: "4D ralker",
      name: "4D ralker",
      dim: 4,
      pack: "lihd/data/4d_ralker_s7.json",
      picture: "lihd/assets/img/thumb_4d_ralker_s7.png",
      short: "Walks and rolls at once.",                 // one line for the landing card
      caption: "Walks and rolls at once: 80.7 m in 10 s, 11.4 turns.",
      // the small views (1:3 in 4D, 1:2:2 in 5D): same body, synchronised, each drops other axes
      small: [
        { axes: [1, 2, 3] },   // drop x: y, z, w
        { axes: [0, 1, 3] },   // drop z: x, y, w
        { axes: [0, 1, 2] }    // drop w (up): x, y, z, plan view, no floor
      ],
      // colour options. Default: the line below.
      option: "A",
      options: {
        A: { label: "colour by missing axis", title: "Each view is coloured by the axis it drops",
             view: { colour: { by: "drop" } } },
        B: { label: "same colour per cell", title: "Every cell keeps one colour in all four views, so the eye can follow it",
             view: { colour: { by: "cell" } } },
        C: { label: "tap a view to enlarge", title: "Coloured by the missing axis; tap a small view to show it large",
             view: { colour: { by: "drop" } }, swap: true }
      },
      view: {
        axes: [0, 2, 3],
        colour: { by: "axis", axis: 1 },
        camera: { az: 28, el: 16, dist: 2.85 },  // 2.85: less empty band above the body
        surface: "solid",
        turn: { plane: [1, 2], angle: 0 },
        speed: 1, start: 0, follow: true, slice: null
      }
    },

    "5d_ralker": {
      label: "5D ralker",
      name: "5D ralker",
      dim: 5,
      pack: "lihd/data/5d_ralker_s42.json",
      picture: "lihd/assets/img/thumb_5d_ralker_s42.png",
      short: "Walks and rolls at once.",                 // one line for the landing card
      caption: "Walks and rolls at once in five dimensions: 63.9 m in 10 s, 10.7 turns.",
      // the small views (1:3 in 4D, 1:2:2 in 5D): same body, synchronised, each drops other axes
      small: [
        { axes: [0, 1, 4] },   // drop z, w: x, y, v
        { axes: [0, 2, 4] },   // drop y, w: x, z, v
        { axes: [2, 3, 4] },   // drop x, y: z, w, v
        { axes: [1, 2, 3] }    // drop x, v (up): y, z, w, plan view, no floor
      ],
      // colour options. Default: the line below.
      option: "A",
      options: {
        A: { label: "colour by missing axis", title: "Each view is coloured by the axis it drops",
             view: { colour: { by: "drop" } } },
        B: { label: "same colour per cell", title: "Every cell keeps one colour in all five views, so the eye can follow it",
             view: { colour: { by: "cell" } } },
        C: { label: "tap a view to enlarge", title: "Coloured by the missing axis; tap a small view to show it large",
             view: { colour: { by: "drop" } }, swap: true }
      },
      view: {
        axes: [0, 3, 4],                  // x, w, v (up); y and z are hidden
        colour: { by: "axis", axis: 2 },  // colour = the hidden z
        camera: { az: 28, el: 16, dist: 3.25 },  // 3.25 keeps the body inside the top edge at t = 0 on the full-width stage
        surface: "solid",
        turn: { plane: [1, 3], angle: 0 },
        speed: 1, start: 0, follow: true, slice: null
      }
    },

    "5d_walker": {
      label: "5D walker",
      name: "5D walker, rolling penalised",
      dim: 5,
      pack: "lihd/data/5d_walker_pen_s7.json",
      picture: "lihd/assets/img/thumb_5d_walker_pen_s7.png",
      short: "Rolling penalised, it walks.",                 // one line for the landing card
      caption: "Evolved with rolling penalised, it walks: 49.0 m in 10 s, 0.06 turns.",
      // the small views (1:3 in 4D, 1:2:2 in 5D): same body, synchronised, each drops other axes
      small: [
        { axes: [0, 1, 4] },   // drop z, w: x, y, v
        { axes: [0, 2, 4] },   // drop y, w: x, z, v
        { axes: [2, 3, 4] },   // drop x, y: z, w, v
        { axes: [1, 2, 3] }    // drop x, v (up): y, z, w, plan view, no floor
      ],
      // colour options. Default: the line below.
      option: "A",
      options: {
        A: { label: "colour by missing axis", title: "Each view is coloured by the axis it drops",
             view: { colour: { by: "drop" } } },
        B: { label: "same colour per cell", title: "Every cell keeps one colour in all five views, so the eye can follow it",
             view: { colour: { by: "cell" } } },
        C: { label: "tap a view to enlarge", title: "Coloured by the missing axis; tap a small view to show it large",
             view: { colour: { by: "drop" } }, swap: true }
      },
      view: {
        axes: [0, 3, 4],
        colour: { by: "axis", axis: 2 },
        camera: { az: 28, el: 16, dist: 3.25 },  // 3.25 keeps the body inside the top edge at t = 0 on the full-width stage
        surface: "solid",
        turn: { plane: [1, 3], angle: 0 },
        speed: 1, start: 0, follow: true, slice: null
      }
    },

    // the next two have no tab in the list above; they are offered in Explore only
    "4d_ralker_2026": {
      label: "4D ralker 2",
      name: "4D ralker, seed 2026",
      dim: 4,
      pack: "lihd/data/4d_ralker_s2026.json",
      picture: "lihd/assets/img/thumb_4d_ralker_s2026.png",
      caption: "Walks and rolls at once: 78.2 m in 10 s, 9.81 turns.",
      view: {
        axes: [0, 2, 3],
        colour: { by: "axis", axis: 1 },
        camera: { az: 28, el: 16, dist: 3.2 },
        surface: "solid",
        turn: { plane: [1, 2], angle: 0 },
        speed: 1, start: 0, follow: true, slice: null
      }
    },

    "5d_ralker_123": {
      label: "5D ralker 2",
      name: "5D ralker, seed 123",
      dim: 5,
      pack: "lihd/data/5d_ralker_s123.json",
      picture: "lihd/assets/img/thumb_5d_ralker_s123.png",
      caption: "Walks and rolls at once in five dimensions: 56.6 m in 10 s, 10.9 turns.",
      view: {
        axes: [0, 3, 4],
        colour: { by: "axis", axis: 2 },
        camera: { az: 28, el: 16, dist: 3.6 },  // 3.6: at t = 0 the tall starting pose touched the top of the stage at 3.2
        surface: "solid",
        turn: { plane: [1, 3], angle: 0 },
        speed: 1, start: 0, follow: true, slice: null
      }
    }
  }
};
