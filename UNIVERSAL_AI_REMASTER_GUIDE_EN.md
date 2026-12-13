# Universal Engineering Guide for AI Agents: Deterministic 4K/8K Remastering of Classic 2D & 2.5D Games
> **Game-Agnostic Architecture Playbook for Autonomous AI Coding & Vision Agents**  
> Scope: Any retro low-resolution 2D, isometric, pre-rendered 2.5D, point-and-click, arcade, or classic desktop game where physics, hitboxes, depth layers, and UI state must remain 100% faithful to the original engine.

---

## 1. Core Architectural Principle: Logic-Visual Decoupling at Integer Scale $S$

When an AI agent is tasked with upgrading a low-resolution game (e.g., $320\times200$, $640\times480$, $800\times600$) to modern `4K`/`8K` while preserving exact gameplay:

1. **Never alter the simulation coordinate space.** Collision polygons, tile grids, trigger zones, spawn coordinates, paths, and timing state machines remain locked in the original canonical `1x` coordinate system.
2. **Choose a clean integer visual multiplier $S \in \mathbb{N}$** (typically $S \in \{4, 8, 12\}$) so every canonical pixel `(x, y)` maps cleanly to `(S * x, S * y)` on the HD canvas with zero cumulative rounding drift.
3. **Never eyeball assets from screenshots.** Always start by writing an automated extractor that parses the original game's binary archives, resource packs, palettes, depth maps (`ZMap` / layer masks), bitmap origins `(rel_x, rel_y)`, and UI bounding rects into a machine-readable **ground-truth manifest** (`manifest.json`) and clean `1x` reference composites (especially a **clean resting / unlit background state** vs. **active states composite**).

---

## 2. The 3-Tier Asset Synthesis Matrix (Why One AI Tool Cannot Remaster Everything)

Naive remasters fail when agents send every extracted bitmap—big and small—into an image-generation diffusion model. Generative diffusion and procedural vector/PBR rendering solve completely different frequency regimes:

| Asset Tier | Typical Game Examples | Failure Mode if Sent to Generative AI | Mandatory Strategy |
| :--- | :--- | :--- | :--- |
| **Tier 1: Large Static Canvases** | Pre-rendered maps, level backgrounds, dashboards, backglass illustrations, skies | Global aspect distortion, subtle perspective curvature, "baking" resting moving objects into scenery | **Generative AI Image-to-Image (`Master -> Overlapping Tiles`)**, strictly prompted to omit lit effects/moving actors, followed by **Projective Rectification & Pinned TPS Warping** |
| **Tier 2: Tiny & Geometric Elements (`< ~48px` at `1x`)** | Indicator lights, UI buttons, LED/pixel fonts, arrows, icons, switches, crosshairs, thin rails/wires | Hallucinated blobs, wavy symmetry, uneven strokes, frame-to-frame temporal boiling, wrong colors | **Zero Generative AI.** Synthesize analytically at `2x–4x` supersampled HD (`2x-SSAA`) using **Signed Distance Fields (SDF)**, vector curves, and **3D PBR / backlit optical shaders** |
| **Tier 3: Multi-Frame Articulated Mechanics** | Rotating levers/flippers, sliding pistons/doors, spinners, bumpers, destructible props | Jumping pivot points across frames, inconsistent silhouette topology, clipped frame borders | **Parametric Procedural 2.5D/3D Rendering** locked to canonical pivot/kinematics (`manifest.json`), with **symmetric bounding-box padding** and exact shared occlusion silhouettes |

---

## 3. Solving Generative AI Spatial Drift & Multi-Tile Stitching Bugs

Even the best vision-conditioned generative models (`image-to-image`) deviate slightly from input pixel geometry. Left uncorrected, a `2px` drift at `1x` becomes `16px–24px` at `4K/8K`, causing entities to float off sockets, collide with empty air, or bend straight architecture.

### Stage A: Two-Step Master Pipeline (`Global Master` -> `Rectify` -> `Tile Amplification`)
1. **Step 1 — Unlit Static Global Master:** Feed the clean upscaled `1x` background (`4x` bilinear/LANCZOS) to the generative model with strict prompts: *all interactive lights/glows OFF, keep exterior/transparent margins pure solid black `#000000`, preserve straight walls/borders verbatim.*
2. **Step 2 — Multi-Stage Geometric Rectification:** Never stretch a generated master linearly. Lock it back onto the `1x` coordinate frame mathematically:
   - **Coarse Global Lock:** Extract boundary structural lines (e.g., cabinet walls, viewport frames, horizon lines) on both reference and AI output via edge regression, compute a **Hartley-normalized DLT `3x3` Projective Homography**, then refine `H` at medium scale (`2x`) using corner-filtered (`Harris eig_min`) gradient-edge matching while discarding the top `10–15%` error outliers.
   - **Dense Sub-Pixel Interior Registration:** Run dense **Zero-Mean Normalized Cross-Correlation (`ZNCC`)** over Sobel edge magnitude patches (`4x` scale) with parabolic sub-pixel peak interpolation and local median outlier rejection.
   - **Continuous Non-Rigid Warp with Hard Boundary Pins (`TPS RBF`):** Fit a Thin-Plate Spline `RBFInterpolator` over the dense interior matches (`dx, dy`), **and explicitly insert `[0, 0]` zero-displacement hard anchor pins along all straight architectural boundaries, outer cabinet/viewport frames, outer rails, and UI panel seams**. Without outer-frame boundary pins, unconstrained RBF warps curve straight lines and dent exterior bezels.
3. **Step 3 — Scrub Baked Moving Objects:** Before slicing or compositing, programmatically detect and inpaint any resting objects accidentally painted onto the background by AI (switches, springs, movable hatches, items) using neighboring clean textures.

### Stage B: Overlapping Tile Amplification Without Double-Exposure Ghosting
To achieve genuine `4K/8K` micro-detail beyond a `1024px` generator ceiling, slice the **already-rectified** master into large overlapping tiles (e.g., `25%–35%` overlap) and run enhancement on each tile.

> [!CAUTION]
> **Critical Anti-Pattern — Never Re-Warp Pre-Aligned Overlapping Tiles Individually to a Blurry Base!**
> - Always verify inter-tile and tile-to-input registration using **strictly locally normalized `ZNCC`** (dividing by local patch standard deviation over the sliding window!).
> - Unnormalized FFT correlation is systematically biased toward bright regions or dark/bright frame boundaries (`-3px` global offset bugs).
> - Worse, running independent local non-rigid warps with perimeter `(0, 0)` pinning on overlapping tiles pulls seam interiors differently from perimeters, ripping `0px`-aligned tiles `10–20px` apart and creating severe **double-exposure ghosting** across screws, lines, and trims in blend zones.
> - **Rule:** If `ZNCC` proves overlapping AI tiles already agree with their input crops at `(0.0, 0.0)`, apply **zero geometric warp** during stitching—only gentle low-frequency luminance matching over lit areas (`sigma ~ 64`, `0.3–0.4x` strength) and cosine feather blending. Keep uncovered fallback weight tiny (`~0.005`) so high-res tiles aren't diluted by blurred base art.

---

## 4. Analytical Synthesis of Dynamic Sprites, Lights & Decals (`Tier 2` & `Tier 3`)

### 4.1. Asset-Driven Fitting Inside the Real HD Master (Do Not Trust Only `1x` Blobs)
Generative background enhancement often rounds corners, thickens bezels, or shifts an painted socket by `0.5–1.5` `1x` pixels. If you center an active light glow purely on the `1x` bitmap centroid, it will bleed across the dark bezel in `8K`.
- **Decal Segmentation (`segment_decal_mask`):** Crop a padded region around the target from the **actual rectified HD master background** and isolate the painted receptacle using multiple complementary masks:
  1. Luminance/value thresholding inside dark decks.
  2. Topological dark-bezel enclosure (`binary_fill_holes(lum < th) & ~(lum < th)`) — **essential for bright or colored decks** where simple brightness thresholds flood the surrounding deck!
  3. Chromatic glass excess (`min(R,G)-B` for yellow, `R-max(G,B)` for red, `G-max(R,B)` for green) — **essential for 3D glass domes mounted on shiny metal pedestals** so dark pedestal shadows do not hijack the fit, and for bright split pads using bridged morphological closing (`dilation -> fill_holes -> erosion`).
- **Analytical `2x–4x` SSAA Rendering:** Fit parametric SDF primitives (`circle/ellipse`, `triangle`, `arrow`, `rounded_box`, `cross`) via grid-search + Nelder-Mead optimization against the target mask, render at `2x` supersampled resolution for glass-smooth anti-aliasing (`<= 1.5px` edge softness), disable noisy background modulation on pure glowing shapes (`arrows`, `triangles`), and downsample with `LANCZOS`.

### 4.2. Symmetric Bounding-Box Padding Contract (`PadL / PadT`)
When enhanced sprites have smooth bloom halos, thin rotating tips, tapered bases, or HD bezels slightly shifted toward/past original `1x` edges, clipping them to raw `1x` boxes creates square cut edges.
- Expand those sprite PNGs symmetrically in HD units (`Pad = K * S` on all four sides) and record exact `(rel_x_hd, rel_y_hd, w_hd, h_hd)` inside a runtime metadata manifest (`sprites_meta.json`).
- **Mandatory Runtime Symmetry Rule:** Your game engine's asset loader must compute `PadL = expected_1x_rel_x * S - meta.RelX` and apply it **uniformly across EVERY render pass** (static props, animated mechanics, **and** translucent flat overlays/lights!). Exempting a render pass (e.g., skipping padding calculation for flat lights) guarantees silent misalignment in the live executable even when offline Python composites look spotless!

---

## 5. Depth Maps (`ZMap`) & Anti-Aliased Foreground Occlusion

In 2.5D engines with painter's depth buffers (`16-bit ZMap` or multi-layer elevation masks):
1. **Separate Real Occlusion from Quantization Jitter:** Adjacent flush layers (`table` vs `light`) often contain `16-bit` depth rounding noise (`0 < sprite_z - bg_z <= threshold`). Always filter real occluders above a calibrated threshold, scrub single-pixel noise islands via connected-component area filtering, fill internal holes, and apply bicubic + Gaussian smoothing at `Nx` resolution—and scrub coplanar jitter from runtime `_z.npy` / `ZMap` uploads too.
2. **Refine Coarse `1x` Edges Against HD Foreground Art:** Where a `1x` depth pixel (`S x S` wide at HD scale) partially cuts a crisp foreground rail or mechanical lever, replace that coarse block inside the `ZMap` occlusion neighborhood with a sub-pixel mask extracted directly from the painted foreground element on the HD master texture (`~decal_glass & dilated_foreground_element`).

---

## 6. Hardware GPU Pipeline Standards (Zero-Halo & Multi-Resolution Safety)

Do not upscale frames on the CPU or blit un-filtered high-res sprites onto a tiny backbuffer:
1. **Native Multi-Threaded GPU Upload:** Decode `RGBA` textures in worker threads, **scrub `(R, G, B) = (0, 0, 0)` everywhere `alpha == 0`**, convert to **Premultiplied Alpha** (`RGB = round(RGB * A / 255)`), and upload with full **Hardware Mipmaps (`GL_LINEAR_MIPMAP_LINEAR`) + Anisotropic Filtering**. Blend using `glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)`. Skipping premultiplied alpha + transparent-RGB zeroing causes black/dirty fringes (`halos`) and pixel shimmer whenever an `8K` asset scales down onto `1080p`/`1440p` screens!
2. **Preserve `1x` Hitbox/Render Coordinates as Quad Anchors:** Compute each GPU quad directly from `logic_x * S - PadL, logic_y * S - PadT` so visual effects track live physics/nudge/camera shake seamlessly.
3. **Depth Buffer Integrity (`GL_R16` Shader):** Render the static HD scene depth map (`GL_ALWAYS`), blend pre-occluded flat lights (`depth write OFF`), render 3D dynamic parts (`GL_LEQUAL`) updating depth **strictly on opaque cores (`alpha > 0.55`)** so soft AA borders never punch holes in nearby rails, then draw moving actors/projectiles (`GL_LEQUAL`) so they duck behind elevated bridges cleanly.

---

## 7. Mandatory 3-Stage QA & Verification Loop (Anti-Hallucination Checklist)

An AI agent MUST NEVER declare a visual remaster complete based solely on exit codes or script math. Execute all three verification tiers after every change:

1. **Tier A — Programmatic Structural Audit (`0-Tolerance` Script):**
   - Assert every expected frame/depth file exists with matching `(w_hd, h_hd)` dimensions against `sprites_meta.json`.
   - Assert **`max(RGB[alpha == 0]) == 0`** across 100% of sprites (guarantees zero dirty halo pixels).
   - Verify quantitative seam consistency across overlapping background tiles (`max_MAE`, `ZNCC` peak check).
2. **Tier B — Visual Contact-Sheet Inspection:**
   - Generate automated `OFF | ON` side-by-side contact sheets and animation strips covering **100% of components**, especially the smallest `<15px` sprites, boundary-adjacent decals, and tile seams, and visually inspect them via image-reading tools.
3. **Tier C — Automated Live Engine GPU Framebuffer Capture (`-verify` Hook):**
   - Build deterministic verification flags directly into the compiled binary (e.g., an automated demo play capture flag + an "illuminate/activate all overlays" test switch) that capture the **actual live OpenGL/DirectX framebuffer** to disk.
   - Visually inspect zoomed crops of the live GPU screenshot—this is the only reliable way to catch runtime-only coordinate, padding, shader-pass, blending, or depth-test bugs before handoff.

---

## 8. Animated GPU Backdrops & Non-Intrusive Multi-Tier VFX (Zero Physics Coupling)

Many classic `2D`/`2.5D` games have pure static black (`#000000`) exterior cabinet margins, sky cutouts, or void borders. Enhancing those regions with live shaders and modern gameplay feedback requires strict GPU layer isolation:

1. **Back-Layer Procedural Shaders & Polar UV Seam Prevention:**
   - **Clean Exterior Alpha Cutouts:** Keep exterior borders and sky openings cleanly alpha-cut on the `8K` static master (zero opaque backing or gray fringe) so the GPU draws animated procedural/parallax backdrops **strictly underneath** the opaque playfield (`backdrop pass -> cut-out master pass`) without ever bleeding on top of game art or getting hidden behind opaque rects.
   - **Avoid `atan2` Branch-Cut Seams:** Passing raw polar angles `atan2(y, x)` directly into continuous noise/FBM functions produces a sharp vertical or horizontal seam at the `±π` discontinuity. Always sample angular coordinates via seamless trig projections `(cos θ, sin θ)` or wrapped 2D periodic noise, and shade spherical/volumetric backdrop elements with smooth analytic limb darkening and multi-octave glow instead of flat shaded circles.
2. **Pure-Observer Multi-Tier Gameplay VFX Engine:**
   - Offer an opt-in visual intensity ladder (`Tier 0` = pure authentic classic presentation; `Tier 1..N` = ambient breathing glow, motion trails, impact sparks, soft additive bloom bursts, and subtle visual-only camera impulse on major events).
   - Enforce a **strict read-only observer contract**: the VFX engine may read `1x` entity positions, velocities, and collision triggers, but must apply camera shake exclusively to the GPU view/projection transform (never mutating `1x` physics state) and clamp additive opacity/particle budgets so player sightlines and active trajectories remain unobstructed.
