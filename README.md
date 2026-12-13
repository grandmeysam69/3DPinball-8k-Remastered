<div align="center">

# 3D Pinball: Space Cadet — 8K Remastered

**True 8K OpenGL 3.3 Core Visual Remaster of the Classic Windows Space Cadet 3D Pinball — featuring `Excite` GPU VFX Tiers, Procedural Space Worlds & 100% Authentic XP Physics.**

[![Platform](https://img.shields.io/badge/Platform-Windows%20x64-0078D6?style=for-the-badge&logo=windows)](https://github.com/grandmeysam69/3DPinball-8k-Remastered/releases/latest)
[![Renderer](https://img.shields.io/badge/Renderer-OpenGL%203.3%20Core%20(8K)-1E90FF?style=for-the-badge)](src/SpaceCadetPinball/hd_renderer.cpp)
[![Download Installer](https://img.shields.io/badge/Download-Windows%20Installer-2EA043?style=for-the-badge)](https://github.com/grandmeysam69/3DPinball-8k-Remastered/releases/latest)

<img src="PICS/A1.png" alt="3D Pinball: Space Cadet - 8K Remastered Preview" width="100%" />

</div>

---

## Overview

**3D Pinball: Space Cadet — 8K Remastered** elevates the timeless Windows classic with a ground-up **12x (`4380x4992` playfield) 8K OpenGL 3.3 Core** rendering pipeline, GPU-accelerated particle & shader effects, and animated procedural deep-space backdrops — while leaving the original gameplay logic, deterministic simulation, and ball physics **100% intact**.

---

## Download & Install (Windows x64)

1. Download **`SpaceCadetPinballHD_Setup.exe`** from the [**Latest Release**](https://github.com/grandmeysam69/3DPinball-8k-Remastered/releases/latest).
2. Run the English Setup Wizard and choose your installation folder and shortcuts.
3. Launch **3D Pinball Space Cadet 8K** from the Desktop or Start Menu and play immediately — all 8K assets, sounds, music, and SDL2 runtimes are included!

> **Requirements:** Windows 10/11 (64-bit) with OpenGL 3.3 Core capable graphics driver.

---

## Key Features

### 1. True 8K OpenGL 3.3 Core Remaster
- **316 Remastered 8K Sprites + 12x Playfield & Sidebar Masters** loaded with pre-multiplied alpha, mipmapping, and anisotropic filtering ([`hd_renderer.cpp`](src/SpaceCadetPinball/hd_renderer.cpp)).
- **Hardware Depth (`Z-Map`) Occlusion:** The metallic ball and its plasma wake pass smoothly underneath metal ramps, wireframes, and bumper caps just like the original 3D projection.
- **Crystal-Clear LED Score & Mission Display:** High-DPI scoreboard rendering paired with the classic sound effects and MIDI soundtrack (sound & music enabled by default at volume `60`).

### 2. `Excite` Visual FX Menu (`Level 0` to `Level 4`)
Tune visual intensity directly from the top menu bar (**`Excite`**) without altering physics, RNG, or ball visibility:

| Level | Mode | Highlights |
| :---: | :--- | :--- |
| **0** | **Default (Original 8K)** | Clean, faithful 8K classic visuals with zero extra FX |
| **1** | **Ignition** | Velocity-tapered ball plasma comet trail, plunger thruster flare, soft center glow & metallic rim sheen |
| **2** | **Charged** | Crackling lightning arcs between bumpers & ball, collision spark showers & flipper energy wakes |
| **3** | **Overdrive** | Rotating holographic center mission dial, expanding shockwaves, wormhole portal laser beams & damped playfield micro-tremor |
| **4** | **Cosmic Hyper** | Swirling galactic center vortex, aurora overdrive, ambient bumper arcs & **Supernova Celebrations** on Rank-Ups, Multiball, Jackpot, Replay & `#1` High Score breaks |

### 3. Procedural GPU Space Backdrops (`Options -> Background`)
Switch outer-space backdrops live with adjustable motion speed (`0.0x – 3.0x`):
- **Solid Black**
- **Deep Space Stars** *(multi-layer blackbody starfield & Milky Way dust band)*
- **Nebula** *(filamentary Carina/Orion cosmic gas & dark dust pillars)*
- **Planets & Moons** *(3D shaded Living Exo-Earth with clouds & ocean glint, Voronoi cratered Moon & tilted Ringed Saturnian Giant)*
- **Interstellar Black Hole** *(seamless Gargantua black hole & lensed accretion disk)*
- **Galactic Void & Asteroids** *(spiral galaxy & tumbling sunlit asteroids)*

### 4. Gameplay & Quality-of-Life Improvements
- **Reliable First-Try Plunger Launch:** Eliminates weak launch bounce misses so every spring release launches cleanly.
- **Overhauled High Scores (`5 / 10 / 20 / 50`):** Adjustable table capacity with live scrolling, case-insensitive duplicate player-name handling (promotes your rank when beaten without duplicate entries), persistent settings, and instant `Clear` reset.
- **Clean Menu & Descriptive Cheats:** Streamlined options bar and readable `Help -> Cheats` labels (`Mouse Drag Ball`, `Add Extra Ball`, `Unlimited Balls`, `Gravity Well`, `Promote Rank`, `Permanent Ball Saver`).

---

## Default Controls

| Action | Default Keys |
| :--- | :--- |
| **Left Flipper** | `Z` / `Left Mouse` / `Gamepad Left Shoulder` |
| **Right Flipper** | `/` / `Right Mouse` / `Gamepad Right Shoulder` |
| **Launch Plunger** | `Space` |
| **Table Nudge** | `X` (Left), `.` (Right), `Up Arrow` (Center) |
| **Pause / Resume** | `F3` |
| **New Game** | `F2` |
| **Toggle Menu Bar** | `F9` |

---

## Building from Source (Windows / MinGW-w64)

SDL2 and SDL2_mixer headers & MinGW import libraries are bundled inside `third_party/`.

```powershell
# Configure & Build SpaceCadetPinballHD.exe
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release src
cmake --build build

# (Optional) Build the English Windows Installer with NSIS
makensis installer\SpaceCadetPinballHD.nsi
```

---

## Documentation & Remaster Playbooks

This project includes detailed technical playbooks documenting the 8K sprite slicing, In-Context / procedural remastering pipeline, Z-map alignment, and universal AI remastering methodology:

- **English Playbook:** [`REMASTER_PLAYBOOK_EN.md`](REMASTER_PLAYBOOK_EN.md)
- **Persian Playbook (راهنمای کامل پروژه):** [`REMASTER_PLAYBOOK_FA.md`](REMASTER_PLAYBOOK_FA.md)
- **Universal AI Remaster Guide (EN):** [`UNIVERSAL_AI_REMASTER_GUIDE_EN.md`](UNIVERSAL_AI_REMASTER_GUIDE_EN.md)
- **Universal AI Remaster Guide (FA):** [`UNIVERSAL_AI_REMASTER_GUIDE_FA.md`](UNIVERSAL_AI_REMASTER_GUIDE_FA.md)

---

## Credits & Links

- **Remaster & Repository:** [`grandmeysam69/3DPinball-8k-Remastered`](https://github.com/grandmeysam69/3DPinball-8k-Remastered)
- **More Projects:** [`github.com/grandmeysam69`](https://github.com/grandmeysam69)
- **Base Engine:** Decompiled SDL2 port based on [`k4zmu2a/SpaceCadetPinball`](https://github.com/k4zmu2a/SpaceCadetPinball) (Original game by Cinematronics / Maxis / Microsoft).
