# Engineering Playbook: Remastering Classic 3D Pinball Space Cadet to 8K (`7200x4992`)
> **Technical Reference & Architecture Guide for Engineers and AI Agents**  
> Target Platform: Windows x64 (`C++17 / OpenGL 3.3 Core / SDL2`) | Virtual Canvas: `7200x4992` (`12x` scale of original `600x416`) | Status: Compiled, Verified, Playable

---

## 1. Executive Summary: Why Naive AI Upscaling Fails on Retro 2D/2.5D Games

Directly feeding classic low-resolution game screenshots or sprites (such as 1995 *3D Pinball: Space Cadet*) into generative AI or generic upscalers almost always fails due to four structural bottlenecks:

1. **Perspective Drift & Curved Cabinet Edges:** Image-to-image generative models introduce subtle non-linear warp, barrel distortion, or sub-pixel drift across angled trapezoids. Because original pinball collision walls (`TLine`, `TCircle`, `TRamp`) remain anchored to `PINBALL.DAT` coordinates, even a `2px` drift at `1x` (`24px` at `12x`) causes the ball to visibly bounce off empty air or lights to illuminate outside their sockets.
2. **Tiny Sprite Hallucination (`3px`–`33px`):** In `PINBALL.DAT`, the smallest sprites are **`3x11` px** (`a_targ17`) and **`7x6` px** (`lite20`). Isolated upscaling of 10-pixel sprites without scene context causes generative models to hallucinate asymmetric blobs, halos, wrong orientations, or misaligned rings.
3. **Baked Dynamic Elements:** Generative table enhancers tend to paint resting springs (`TPlunger`) or kickbacks (`TKickback`) onto the static playfield, creating double-vision ghosts when the actual animated sprite moves in-game.
4. **16-Bit Depth Buffer (`ZMap`) Quantization & Stair-Stepping:** Original Space Cadet stores 16-bit depth maps (`Bitmap16bit`) for both the table and dynamic sprites so the ball rolls cleanly *under* the purple Space Ramp and rails. Naive upscaling produces `12px`-wide blocky jagged occlusion teeth.

### Our Hybrid Remaster Solution
Instead of forcing one tool to do everything, we split the problem into **5 strict engineering layers**:
1. **Full Binary Reverse-Engineering of `PINBALL.DAT`** (`198` components, `318` frames, `300` Z-maps, UI boxes, object mappings).
2. **AI Enhancement (`gemini-nano-banana-3` via `image-generator`) Restricted Strictly to Static Masters & Overlapping Tiles** with unlit lamps and pure black exterior margins.
3. **Sub-Pixel Geometric Rectification (Hartley DLT Homography + Harris-NCC + Thin-Plate Spline RBF + Hard Wall Pinning)** locking AI output onto exact `1x` geometry (`med_dx = 0.11px, med_dy = 0.11px` at `1x`).
4. **Analytical 2x-Supersampled SDF & 3D PBR Synthesis of ALL 316 Dynamic Sprites**, using direct **8K decal segmentation (`segment_8k_decal_mask`)** on the rectified 8K table to seat every light inside its exact 8K bezel.
5. **Custom GPU OpenGL 3.3 Core Renderer (`hd_renderer.h/.cpp`)** integrated cleanly into `k4zmu2a/SpaceCadetPinball`, preserving **100% identical physics, rules, missions, collisions, and scoring**.

---

## 2. Complete Tooling & Technology Stack

| Layer | Tools / Libraries | Role in Pipeline |
| :--- | :--- | :--- |
| **Game Engine & Assets** | `k4zmu2a/SpaceCadetPinball`, [PINBALL.DAT](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/PINBALL.DAT), [FONT.DAT](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/FONT.DAT) | Identical 3D collision physics, state machine, missions, and raw asset archive |
| **AI Image Synthesis** | `image-generator` subagent (`gemini-nano-banana-3`) | High-detail CGI/textured re-rendering of static playfield and sidebar backglass tiles |
| **Asset & Geometry Pipeline** | `Python`, `Pillow`, `NumPy`, `SciPy` (`ndimage`, `fftconvolve`, `RBFInterpolator`, `optimize.minimize`) | DAT extraction, homography, NCC registration, TPS RBF warps, Nelder-Mead SDF fitting, PBR shading |
| **C++ Compiler & Build** | `w64devkit` (`GCC 16.2.0`), `CMake 4.4.4`, `Ninja` | Standalone x64 Release build with static C++/libgcc linkage |
| **Runtime Graphics & UI** | `SDL2 2.30.11`, `SDL2_mixer 2.8.1`, `OpenGL 3.3 Core`, `stb_image.h`, `Dear ImGui` (`imgui_impl_sdl`, `imgui_impl_opengl3`) | Parallel PNG loading, premultiplied mipmapped GPU rendering, `GL_R16` depth occlusion shader, crisp TTF HUD |

---

## 3. Step-by-Step Pipeline Architecture

### Phase 1: Binary DAT Extraction & Ground-Truth Manifest ([tools/01_extract_dat.py](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/tools/01_extract_dat.py))
- Decoded `PINBALL.DAT` record groups: `ShortValue`, `ShortArray`, `FloatArray`, `Palette` (`256` BGRA entries where indices `0..9` are Windows system colors, `10..245` custom, `255` white), `Bitmap8bit` (bottom-up 4-byte stride-aligned indexed images), and `Bitmap16bit` (`ZMap` 16-bit depth arrays).
- Exported **198 components / 318 raw sprites** into `assets/raw/` plus **300 `_z.npy` depth maps**.
- Extracted exact virtual layout (`600x416` -> `7200x4992` at `SCALE=12`):
  - `table_origin`: `{x: 137, y: 2, w: 365, h: 470, visible_h: 416}`
  - `background_origin`: `{x: 386, y: 12, w: 203, h: 394}`
  - `ui_boxes`: `score1` (`433,197, 135x22`), `ballcount1` (`553,152, 15x22`), `player_number1` (`403,197, 15x22`), `info_text_box` (`405,239, 165x44`), `mission_text_box` (`405,303, 165x88`).
- Generated ground-truth `1x` composite references (`table_off_visible.png`, `table_all_lights_on.png`, `vscreen_600x416_rest.png`) and [sprites_manifest.json](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/assets/sprites_manifest.json).

---

### Phase 2: Master Generation, Projective Rectification & Overlapping Tile Stitching
Executed via [02_align_masters.py](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/tools/02_align_masters.py), [03_prepare_tiles.py](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/tools/03_prepare_tiles.py), and [04_stitch_8k_masters.py](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/tools/04_stitch_8k_masters.py).

1. **Global Master Prompts (`Playfield Texture Remasterer` & `Sidebar Art Remasterer`):**
   - Generated global CGI remasters (`1024x1024` table, `756x1344` sidebar) with explicit geometric constraints: *keep all lights unlit/off, keep exterior trapezoid background `#000000`, preserve exact positions of rails/ramps/sockets.*
2. **Two-Stage Projective Homography + Pinned TPS RBF (`02_align_masters.py`):**
   - Fitted linear trapezoid side-walls `(ml1, bl1, mr1, br1)` on the `1x` reference and `(mlg, blg, mrg, brg)` on the generated image -> computed initial **Hartley-normalized DLT `3x3` Homography `H`**.
   - **Stage 1 (`2x`, `730x832`):** Filtered points using Harris minimum eigenvalue (`eig_min`), matched Sobel edge patches with FFT NCC, dropped top `15%` error outliers, recomputed `H`.
   - **Stage 2 (`4x`, `1460x1664`):** Ran dense corner NCC (`ps=68, max_s=10`) with parabolic sub-pixel peak interpolation and neighborhood median outlier rejection -> **668 clean interior points, `residual med_dx=0.11px, med_dy=0.11px` (in `1x`)**.
   - Applied **Thin-Plate Spline `RBFInterpolator`** (`smoothing=0.00018`) **with hard `[0, 0]` zero-displacement pins along both outer left/right cabinet walls and top/bottom edges** so rails remain mathematically straight.
   - Auto-detected the rectified lower plunger cavity (`m_cav, b_mid, width, y_top, y_bot` saved to `plunger_window_geom.json`), extended clean copper rail texture over baked plunger artifacts, filled the dark cavity, and applied an exact analytical straight-edge `12x` alpha mask (`edge_dist`).
3. **Overlapping Tile Amplification & Blending (`03` & `04`):**
   - Sliced the rectified `4380x4992` table into `1680x1680` overlapping tiles (`3x4` grid downsampled to `1024x1024`) and the upper `2436x2436` sidebar into `2x2` `1368x1368` tiles.
   - Enhanced 8 upper/mid table tiles (`table_r0_c0..table_r2_c1`), 1 bottom-left pilot tile (`pilot_tile_botleft`), and all 4 sidebar tiles (`sidebar_r0_c0..sidebar_r1_c1`) using `gemini-nano-banana-3`.
   - **Handling Server Capacity Errors (`HTTP 503 / 429`) & Eliminating Seam Double-Exposure:** When bottom-right tile retries (`table_r2_c2`, `r3_c1`, `r3_c2`) hit `HTTP 503 UNAVAILABLE` limits, uncovered tiles fell back cleanly to dual-scale `UnsharpMask` (`r=3.5 / 135%`, `r=1.4 / 70%`) over the rectified base. Crucially, visual inspection of a double-exposed metal screw bracket near the purple satellite bumpers uncovered a major bug in the initial stitcher: unnormalized FFT border bias (`-3.28px`) plus perimeter-pinned `RBFInterpolator` warps had pulled overlapping raw tiles (`table_r1_c0 <-> table_r2_c0`) `9–20px` apart (spiking overlap MAE up to `17.11` / `28.68`), even though **full-res ZNCC verification proved all overlapping tiles were already registered at `(+0.0, +0.0)` with `corr = 0.93..0.996` and `raw_MAE = 1.99..4.55`**. Removing destructive warps from `align_and_match_tile()`, reducing fallback blend weight to `0.005`, and matching only low-frequency tone (`sigma=64`, `0.35x` over lit zones) dropped max error across all 17 tile overlaps to **`3.37` MAE (median `1.98`)** and eliminated seam ghosting.
   - Cleaned the baked `a_kick1` white ghost slot (`x=456..514, y=4530..4576`) via feathered horizontal gradient fill and clamped UI sidebar boxes back to pure `[0,0,0,255]`. Output: `table_visible_12x.png` (`4380x4992`) & `background_12x.png` (`2436x4728`).

---

### Phase 3: Challenges Encountered, Visual Bugs Caught & Exact Mathematical Fixes

| Challenge / Bug Observed | Root Cause | Exact Engineering Fix |
| :--- | :--- | :--- |
| **`-68px` right cabinet dent & wavy rails** | Unconstrained non-linear warping bent straight outer rails. | `4x` refined Homography + **Hard `[0,0]` wall pins** in RBF + straight-line `12x` alpha clipping (`02_align_masters.py`). |
| **Split/broken plunger overlapping `MAXIS` & `CINEMATRONICS`** | AI baked a distorted spring onto the table, while `TPlunger` misaligned with the rectified cavity. | Auto-measured cavity line `m_cav*y + b_mid` (`plunger_window_geom.json`), cleaned baked spring, and synthesized straight steel/crimson helical coils dynamically aligned to `cx_global_12x` (`06_remaster_mechanics.py`). |
| **Lit yellow/orange lights & ovals overhanging black sockets (`lite9`, etc.)** | Fitting solely to `1x` bitmap centroids misregistered slightly against the 8K AI-drawn sockets. | Implemented **`segment_8k_decal_mask()`** (`05_remaster_lights_ball_font.py`): segments the translucent lens inside its black trim directly on `table_visible_12x.png`, extracting independent `(rx, ry)` ellipse axes (`2*sqrt(var)*0.96`) or Nelder-Mead triangle/bar SDF bounds (`shrink=0.96`). |
| **Misaligned `'X'` decal (`lite77`)** | Center/angle drift vs background X decal. | Added `fit_x_params()` fitting symmetric crossed arms (`sdf_x`) via Nelder-Mead (`05_remaster_lights_ball_font.py`). |
| **Wavy / crooked directional arrows (`lite300..322`, esp. `lite307`) & dark texture bleed** | Tiny `~10px` sprites distorted when textured or fit loosely. | 72-angle grid search + Nelder-Mead **`sdf_arrow`** optimizer (`155 deg` for `lite307`), disabling background texture modulation (`facet_mod = 1.0`) for arrows/triangles/bars/X (`05_remaster_lights_ball_font.py`). |
| **Corrupted corners on `lite305`, `lite320` & lever notches on `lite169`/`lite170`/`a_roll110`** | Coplanar 16-bit `ZMap` rounding noise (`0 < rz - tz <= 800`) and coarse `12px`-wide `1x` occlusion blocks next to red 3D trigger levers clipped smooth curved lenses/pins. | Filtered real occluders strictly at **`rz - tz > 800`**, removed `< 5px` specks, filled holes, smoothed `bicubic + gaussian` at `12x`, scrubbed jitter via `clean_zmap_jitter()`, and replaced `1x` coarse trigger-lever clipping on `lite169`, `lite170`, and `a_roll110` with **sub-pixel 8K red-lever silhouette masks** from `table_visible_12x.png`. |
| **Offset/clipped purple-deck lights (`lite169`, `lite170`, `lite198`) & tilted rollovers (`a_roll110..112`)** | Bright lavender deck flooded dark-background thresholds; 8K sockets sat slightly rightward of `1x` bboxes; and **`hd_renderer.cpp` line 672 skipped `PadL12x/PadT12x` computation whenever `IsFlatLight == true`**, throwing padded lights `+48px` off-center in the live EXE despite clean Python previews! | Added `yg_exc = min(R,G)-B` + `red_exc` bezel hole-filling in `segment_8k_decal_mask()`; added `48px` symmetric padding (`LIGHT_PAD_1X=4` via `lights_8k_meta.json`, plus `a_roll110` pad) and PCA tilted cavity alignment for `TRollover` pins; and **removed `!it->second.IsFlatLight` from `EnsureGroupZMaps()` in `hd_renderer.cpp`** so padded flat lights align pixel-accurately at runtime. |
| **3D indicator domes overflowing silver pedestals (`lite5`, `lite6`, `lite7`) & split green starburst pad (`a_roll9`)** | `lite7` was misclassified in `TRIANGLE_NAMES`; dark pedestal shadow loops tricked `segment_8k_decal_mask()`; `a_roll9`'s white center star bisected the green disc. | Moved `lite7` to `CIRCLE_NAMES`; isolated glass domes (`BULB_DOME_NAMES`) strictly via chromatic channel excess (`red_exc / grn_exc / yg_exc`); and applied bridged hole-filling (`dilation -> binary_fill_holes -> erosion`) for `a_roll9`. |
| **Discolored resting bumpers & skirt "ears" / clipped flipper tips (`a_flip1/2`, `a_bump1..7`)** | Skirt radius equaled cap radius protruding into corners; `1x` bboxes clipped AA edges/bloom; mixed initial bumper states. | Standardized frame 0 bumpers to uniform unlit blue, tapered skirt under cap (`0.84*rx`), added symmetric safety padding (`PAD_FLIP = 6` -> `72px`, `PAD_BUMP = 2` -> `24px`) recorded in `sprites_8k_meta.json`, and locked linear-fit flipper angles across all 8 frames around a shared median pivot. |
| **Left kickback (`a_kick1`) leaking below apron** | Bottom plunger coils showed below cabinet cover boundary. | Enforced strict apron occlusion for `yy_1x >= 381` in `apply_smooth_table_occlusion` (`ctype == "TKickback"`). |
| **Cratered solo targets (`a_targ10..22`) & mottled/tilted popup targets (`a_targ1..9`)** | Guided `1x` upscaling created holes in solo targets and blurry uneven angles on popup banks. | Built 2x-SSAA analytical 3D renderers: ruby domes + spherical chrome center rivets (`render_solo_target`) and sheared 2.5D bank basis `(e1, e2)` uniform `#FCE224` paddles (`render_popup_target`). |
| **Deformed spinner flags (`a_flag1`, `a_flag2`, 16 frames)** | Tiny rotating `1x` frames broke thin hanger wires and dot grids. | Synthesized fixed 3D chrome wire brackets + beveled 2.5D enamel plate + sheared `(u, v)` **`3x3` orange polka-dot SDF grid** (`render_flag_spinner`). |
| **Empty or overexposed white-blob slingshot lightning (`lite84`, `lite85`)** | First mask failed to close triangle cavity; next low blue threshold (`(B - 0.3R - 24)/100`) clipped background plasma to solid white. | Sealed red border + screws via `binary_fill_holes`, then extracted **High-Pass Ridge (`Lum - gaussian(0.55B + 0.45G, 7.0)`) + bright cyan channel** so crisp electric cyan-white arcs crackle over deep violet plasma inside smooth neon-ruby rubber (`lite84_85_verify.png`). |

---

### Phase 4: Audit & Custom C++ OpenGL 3.3 Core Engine ([hd_renderer.cpp](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/src/SpaceCadetPinball/hd_renderer.cpp))

- **Zero-Defect Asset Validation ([07_validate_all_sprites.py](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/tools/07_validate_all_sprites.py)):** Verified **318 bitmaps** and **300 Z-maps** (`0` missing, `0` size mismatches, `0` non-zero RGB halo warnings inside `alpha == 0`).
- **GPU Architecture (`SpaceCadetPinballHD.exe`):**
  1. **Parallel Texture Upload:** Multi-threaded `stb_image.h` PNG decode -> CPU **Premultiplied Alpha** -> OpenGL 3.3 `GL_LINEAR_MIPMAP_LINEAR` + up to `8x` Anisotropic filtering + `GL_ONE, GL_ONE_MINUS_SRC_ALPHA` blending (eliminating dark fringe artifacts at every window size).
  2. **DAT-to-8K Mapping:** Added `GroupId` to `gdrv_bitmap8` ([gdrv.h](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/src/SpaceCadetPinball/gdrv.h), [GroupData.cpp](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/src/SpaceCadetPinball/GroupData.cpp)) while preserving `1x` `BmpRect` coordinates for physics parity.
  3. **4-Pass Z-Buffered Shader Pipeline:**
     - **Pass 1:** Draw `table_visible_12x.png` (`4380x4992`) and write `GL_R16` `table_zmap` depth (`v * 416.0/470.0`).
     - **Pass 2A:** Blend pre-occluded flat lights (`lite*`, `v_rebo*`) with depth write off, honoring `PadL12x / PadT12x` uniformly via `EnsureGroupZMaps()` without excluding `IsFlatLight`.
     - **Pass 2B:** Blend 3D mechanical parts with exact padding UV normalization (`PadL12x / PadT12x`), writing core Z-map depth (`alpha > 0.55`) without clobbering surrounding ramp depth.
     - **Pass 3:** Draw depth-sorted `TBall` sprites at `uBallDepth = Depth / 65535.0` using `GL_LEQUAL` so the ball naturally ducks beneath the purple ramp, rails, and bumper caps.
     - **Pass 4:** Render `background_12x.png`, 8K dot-matrix score/ball digits (`005..014_font1`), and vector `28px` `consolab.ttf` HUD text via `TTextBox::DrawImGui()`.
  4. **Audio Integration, Build & Live Runtime Verification:**
     - Integrated all **`60` `SOUND*.WAV`** effects and **[PINBALL.MID](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/PINBALL.MID)** beside the executable, directly verified loadable via [SDL2_mixer.dll](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/SDL2_mixer.dll) (`MIX_INIT_MID` `0x20`, `Mix_OpenAudio` `0`, valid `Mix_LoadMUS("PINBALL.MID")` pointer, `WAVs_loaded=60/60`; upstream default is `Sounds=1`, `Music=0` toggleable via `F6` or `Options -> Music`).
     - Bypassed GNU `windres.exe` space-quoting failure by customizing `CMAKE_RC_COMPILE_OBJECT` with `-I ../src/SpaceCadetPinball` in [CMakeLists.txt](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/src/CMakeLists.txt).
     - Added `-verifylights` test flag alongside `-verify <out>` in [winmain.cpp](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/src/SpaceCadetPinball/winmain.cpp); verified live GPU OpenGL captures in both active demo gameplay ([live_8k_demo.png](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/assets/qa/live_8k_demo.png)) and all-lights-on inspection ([live_8k_all_lights.png](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/assets/qa/live_8k_all_lights.png), [live_8k_purple_lights_zoom.png](file:///c:/Users/Meysam/Desktop/3D-Pinball%20Last%20Try/assets/qa/live_8k_purple_lights_zoom.png)) with `ExitCode=0` and clean GUI window launch/exit.

---

## 4. Universal Playbook Rules for Future AI Agents & Developers

1. **Always extract the binary engine manifest first.** Never eyeball coordinates from compressed screenshots when exact bounding boxes, origin offsets, and depth maps live in the data files.
2. **Never use generative AI on `<40px` dynamic/animated sprites.** Use AI *strictly* on static backgrounds/art tiles, and switch to **2x-SSAA SDF + PBR procedural synthesis** for tiny lights, digits, arrows, pins, bumpers, targets, spinners, and flippers.
3. **Never blindly re-warp pre-aligned overlapping tiles.** After global Homography + pinned RBF rectification, verify inter-tile shifts with **properly local-normalized ZNCC** before warping again; forcing per-tile warps onto a blurry reference tears `0px`-aligned seams into double-exposed ghosts.
4. **Fit translucent lights against the actual upscaled master decals**, isolate 3D bulbs by chromatic excess rather than surrounding shadow pockets, and honor symmetric bbox padding (`PadL / PadT`) **uniformly across ALL GPU render passes** without exempting flat overlays.
5. **Pad tight sprite bboxes (`PAD_FLIP`, `PAD_BUMP`, `LIGHT_PAD`), scrub `RGB=0` in transparent regions, and upload premultiplied mipmapped textures on GPU** to guarantee zero border clipping and zero dark halo fringes across all monitor resolutions.
6. **Verify visually end-to-end**, both via static composite sheets (`07_validate`) and a live GPU framebuffer capture from the compiled binary (`-verify` & all-states debug trigger), because runtime shader/padding bugs never show up in Python script previews.
