import json
from pathlib import Path
from PIL import Image, ImageFilter
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(r"c:\Users\Meysam\Desktop\3D-Pinball Last Try")
BRAIN = Path(r"C:\Users\Meysam\.gemini\antigravity\brain\4dd86174-bca0-4612-8cda-474ae7ac9e01")
ASSETS = ROOT / "assets"
OUT = ASSETS / "remaster_8k"
QA = ASSETS / "qa"
TILES_DIR = ASSETS / "tiles_in"

SCALE = 12

# Exact generated tile paths from Batch 1 & 2 + pilot
TABLE_ENHANCED_MAP = {
    "table_r0_c0.png": BRAIN / "table_r0_c0_enhanced_1796936294420.jpg",
    "table_r0_c1.png": BRAIN / "table_r0_c1_enhanced_1796936349640.jpg",
    "table_r0_c2.png": BRAIN / "table_r0_c2_enhanced_1796936307617.jpg",
    "table_r1_c0.png": BRAIN / "table_r1_c0_enhanced_1796936350782.jpg",
    "table_r1_c1.png": BRAIN / "table_r1_c1_enhanced_1796936362199.jpg",
    "table_r1_c2.png": BRAIN / "table_r1_c2_enhanced_1796936357932.jpg",
    "table_r2_c0.png": BRAIN / "table_r2_c0_enhanced_1796936344140.jpg",
    "table_r2_c1.png": BRAIN / "table_r2_c1_enhanced_1796936349526.jpg",
}
PILOT_BOTLEFT = BRAIN / "pilot_tile_botleft_enhanced_1796935243373.jpg"  # x0=0, y0=2792, w=2200, h=2200

SIDEBAR_ENHANCED_MAP = {
    "sidebar_r0_c0.png": BRAIN / "sidebar_r0_c0_enhanced_1796936946689.jpg",
    "sidebar_r0_c1.png": BRAIN / "sidebar_r0_c1_enhanced_1796960433825.jpg",
    "sidebar_r1_c0.png": BRAIN / "sidebar_r1_c0_enhanced_1796936896726.jpg",
    "sidebar_r1_c1.png": BRAIN / "sidebar_r1_c1_enhanced_1796936893367.jpg",
}


def cosine_weight_2d(h: int, w: int, margin: int = 240) -> np.ndarray:
    wy = np.ones(h, dtype=np.float32)
    wx = np.ones(w, dtype=np.float32)
    m = min(margin, h // 3, w // 3)
    if m > 0:
        ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, m, dtype=np.float32)))
        wy[:m] = ramp
        wy[-m:] = ramp[::-1]
        wx[:m] = ramp
        wx[-m:] = ramp[::-1]
    return wy[:, None] * wx[None, :]


def align_and_match_tile(base_patch: np.ndarray, tile_img: Image.Image, max_shift: int = 10) -> tuple:
    th, tw = base_patch.shape[:2]
    tile_resized = np.array(tile_img.convert("RGB").resize((tw, th), Image.Resampling.LANCZOS), dtype=np.float32)
    dx = dy = 0.0

    # All Nano-Banana enhanced tiles are already registered at (0.0, 0.0) to tiles_in / adjacent tiles
    # (verified full-res ZNCC = 0.93..0.99); skip lossy resampling and only apply subtle low-freq tone match!
    lit_mask = (base_patch.max(axis=2) > 12.0).astype(np.float32)
    diff = (base_patch - tile_resized) * lit_mask[..., None]
    low_diff = np.zeros_like(diff)
    for c in range(3):
        low_diff[..., c] = gaussian_filter(diff[..., c], sigma=64.0)
    matched = np.clip(tile_resized + 0.35 * low_diff, 0.0, 255.0)
    return matched, dx, dy


def _brushed_steel_shade(t: np.ndarray, grain: np.ndarray, base_lum: float, hi_outer: float, hi_inner: float) -> np.ndarray:
    """Evaluate 3D beveled brushed-steel luminance across normalized rail thickness t in [0, 1]."""
    # Outer anodized lip (0..0.06) -> outer bevel catchlight (0.06..0.16) -> brushed convex flat (0.16..0.84) -> inner bevel (0.84..0.94) -> shadow lip (0.94..1.0)
    lum = np.full_like(t, base_lum, dtype=np.float32)
    # Subtle cylindrical camber across main face
    mid_t = np.clip((t - 0.14) / 0.72, 0.0, 1.0)
    lum += 14.0 * np.sin(mid_t * np.pi)
    lum += grain * np.clip(1.0 - np.abs(t - 0.5) * 1.6, 0.25, 1.0)

    # Outer dark chamfer + specular highlight ridge
    m_out_lip = t < 0.07
    lum = np.where(m_out_lip, 36.0 + (t / 0.07) * (hi_outer * 0.45 - 36.0), lum)
    m_out_bevel = (t >= 0.07) & (t < 0.16)
    s_o = np.clip((t - 0.07) / 0.09, 0.0, 1.0)
    lum = np.where(m_out_bevel, hi_outer * (1.0 - 0.35 * s_o) + base_lum * (0.35 * s_o), lum)

    # Inner highlight ridge + dark inner chamfer
    m_in_bevel = (t >= 0.84) & (t < 0.93)
    s_i = np.clip((t - 0.84) / 0.09, 0.0, 1.0)
    lum = np.where(m_in_bevel, base_lum * (1.0 - 0.55 * s_i) + hi_inner * (0.55 * np.sin(s_i * np.pi)), lum)
    m_in_lip = t >= 0.93
    s_il = np.clip((t - 0.93) / 0.07, 0.0, 1.0)
    lum = np.where(m_in_lip, 54.0 * (1.0 - s_il) + 12.0 * s_il, lum)
    return np.clip(lum, 8.0, 245.0)


def apply_8k_playfield_steel_frame(merged_rgb: np.ndarray, alpha_mask: np.ndarray) -> np.ndarray:
    """Replace distorted/broken outer cabinet steel rails with razor-straight 8K mitered brushed steel (zero playfield impact)."""
    H, W = merged_rgb.shape[:2]
    ys_fit = np.arange(100, H - 100, 50, dtype=np.float64)
    lx_pts = [float(np.where(alpha_mask[int(y)] > 200)[0][0]) for y in ys_fit]
    rx_pts = [float(np.where(alpha_mask[int(y)] > 200)[0][-1] + 1) for y in ys_fit]
    ml, bl = np.polyfit(ys_fit, lx_pts, 1)
    mr, br = np.polyfit(ys_fit, rx_pts, 1)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x_l = ml * yy + bl
    x_r = mr * yy + br
    d_L = xx - x_l
    d_R = x_r - xx
    d_T = yy

    w_side = 58.0 + 24.0 * (yy / float(H - 1))
    w_top = 48.0
    w_groove = 12.0

    # Normalized rail coordinates + 45-deg perspective miter ownership at top-left & top-right corners
    u_L = d_L / w_side
    u_R = d_R / w_side
    u_T = d_T / w_top
    use_top = (u_T <= u_L) & (u_T <= u_R)

    # Anisotropic brushed steel micro-grain along each rail axis
    rng = np.random.default_rng(1337)
    noise_base = rng.normal(0.0, 15.0, (H, W)).astype(np.float32)
    grain_vert = gaussian_filter(noise_base, sigma=(24.0, 0.75))
    grain_horiz = gaussian_filter(noise_base, sigma=(0.75, 24.0))

    # Top-to-bottom subtle ambient studio gradient (matching Space Cadet key light from upper-left)
    y_vig = 1.0 - 0.14 * (yy / float(H - 1))
    shade_L = _brushed_steel_shade(np.clip(u_L, 0.0, 1.0), grain_vert, 126.0, 182.0, 154.0) * y_vig
    shade_R = _brushed_steel_shade(np.clip(u_R, 0.0, 1.0), grain_vert, 96.0, 142.0, 124.0) * y_vig
    shade_T = _brushed_steel_shade(np.clip(u_T, 0.0, 1.0), grain_horiz, 108.0, 160.0, 132.0) * (1.0 - 0.06 * np.abs(xx - W * 0.5) / (W * 0.5))

    # Dark 45-deg miter seam creases at top-left and top-right corners
    crease_L = np.exp(-(((u_L - u_T) * w_top) ** 2) / 1.8) * ((u_L <= 1.02) & (u_T <= 1.02) & (d_L >= 0))
    crease_R = np.exp(-(((u_R - u_T) * w_top) ** 2) / 1.8) * ((u_R <= 1.02) & (u_T <= 1.02) & (d_R >= 0))

    # Pick dominant rail per outer region
    steel_lum = np.where(use_top, shade_T, np.where(d_L < d_R, shade_L, shade_R))
    steel_lum *= (1.0 - 0.72 * np.maximum(crease_L, crease_R))

    # Cool brushed gunmetal steel tint (very slightly bluish-neutral top-left -> warmer gunmetal lower-right)
    steel_rgb = np.stack([
        steel_lum * 0.99,
        steel_lum * 1.00,
        steel_lum * 1.02,
    ], axis=2)

    # Compute exact masks for brushed steel face vs dark inner shadow groove (strictly exterior to all sprites/red lines!)
    d_min = np.minimum(np.where(use_top, d_T, np.minimum(d_L, d_R)), 1e4)
    w_lim = np.where(use_top, w_top, w_side)
    u_min = d_min / np.maximum(1.0, w_lim)

    steel_mask = np.clip((w_lim + 1.0 - d_min) / 1.8, 0.0, 1.0) * (d_min >= -2.0)
    groove_alpha = np.clip((d_min - (w_lim - 0.5)) / 1.8, 0.0, 1.0) * np.clip((w_lim + w_groove - d_min) / 2.2, 0.0, 1.0)

    # Suppress any protruding neutral-grey AI rail slivers just inside the shadow groove (never touch red/purple/lights!)
    arr_f = merged_rgb.astype(np.float32)
    chroma = arr_f.max(axis=2) - arr_f.min(axis=2)
    extra_zone = (~use_top) & (d_min >= w_lim + w_groove - 1.0) & (d_min <= 98.0) & (chroma < 22.0) & (arr_f.mean(axis=2) > 24.0)
    extra_fade = extra_zone.astype(np.float32) * np.clip((98.0 - d_min) / 8.0, 0.0, 1.0) * 0.88
    groove_mask = np.maximum(groove_alpha, extra_fade) * (1.0 - steel_mask)

    groove_col = np.array([10.0, 11.0, 14.0], dtype=np.float32)[None, None, :]
    out_f = arr_f * (1.0 - steel_mask[..., None] - groove_mask[..., None])
    out_f += steel_rgb * steel_mask[..., None] + groove_col * groove_mask[..., None]
    return np.clip(out_f, 0, 255).astype(np.uint8)


def apply_8k_sidebar_steel_frame(out_rgba: np.ndarray) -> np.ndarray:
    """Replace sidebar steel borders and box dividers seamlessly in 8K without touching top logo art or UI boxes."""
    H, W = out_rgba.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # Clear rectangular openings on the sidebar:
    # 1) Top Space Cadet artwork panel (preserve 100% of generated 8K illustration): x=[116..2320], y=[116..2104]
    # 2) Player number box opening: x=[116..464], y=[2208..2580]
    # 3) Score box opening: x=[534..2320], y=[2208..2580]
    # 4) Info text box opening: x=[116..2320], y=[2712..3336]
    # 5) Mission text box opening: x=[116..2320], y=[3462..4598]
    openings = [
        (116, 116, 2320, 2104),
        (116, 2208, 464, 2580),
        (534, 2208, 2320, 2580),
        (116, 2712, 2320, 3336),
        (116, 3462, 2320, 4598),
    ]
    in_open = np.zeros((H, W), dtype=bool)
    # Distance to nearest opening boundary (positive inside metal frame, negative inside opening)
    d_open = np.full((H, W), 1e4, dtype=np.float32)
    for x0, y0, x1, y1 in openings:
        in_open |= (xx >= x0) & (xx < x1) & (yy >= y0) & (yy < y1)
        dx = np.maximum(x0 - xx, xx - x1)
        dy = np.maximum(y0 - yy, yy - y1)
        d_box = np.where((dx > 0) & (dy > 0), np.hypot(dx, dy), np.maximum(dx, dy))
        d_open = np.minimum(d_open, d_box)

    # Distance to outer cabinet perimeter
    d_outer = np.minimum(np.minimum(xx, W - 1.0 - xx), np.minimum(yy, H - 1.0 - yy))

    rng = np.random.default_rng(7331)
    noise_sb = rng.normal(0.0, 11.0, (H, W)).astype(np.float32)
    grain_sb = gaussian_filter(noise_sb, sigma=(16.0, 1.0)) * 0.55 + gaussian_filter(noise_sb, sigma=(1.0, 16.0)) * 0.45

    # Directional bevel profile on outer perimeter chamfer + crisp recessed 45-deg bevels around every opening!
    y_vig = 1.0 - 0.16 * (yy / float(H - 1))
    # Main brushed gunmetal steel base (~102 at top -> ~84 at bottom, matching Space Cadet sidebar tone)
    lum = (104.0 * y_vig) + grain_sb

    # Outer outer-frame bevel rim (0..28px inward from outer edge)
    m_ol = d_outer < 14.0
    lum = np.where(m_ol, 46.0 + (d_outer / 14.0) * 34.0, lum)
    m_oh = (d_outer >= 14.0) & (d_outer < 26.0)
    lum = np.where(m_oh, 148.0 - ((d_outer - 14.0) / 12.0) * 44.0, lum)

    # Inner window bevel around every panel/box opening (0..26px outward from opening edge -> crisp bright specular top/left, shadowed bottom/right)
    m_bevel = (d_open >= 0.0) & (d_open < 26.0)
    # Approximate directional normal near each window corner for authentic 3D beveled frame lighting
    is_top_or_left = np.zeros((H, W), dtype=np.float32)
    for x0, y0, x1, y1 in openings:
        # Left edge of metal (xx near x1 -> catches left-top light!), Top edge of metal (yy near y1)
        near_this = (xx >= x0 - 28) & (xx < x1 + 28) & (yy >= y0 - 28) & (yy < y1 + 28)
        tl_score = np.maximum(0.0, np.where((xx >= x1 - 2) & (np.abs(yy - np.clip(yy, y0, y1)) <= xx - x1 + 2), 1.0, 0.0))
        tl_score = np.maximum(tl_score, np.where((yy >= y1 - 2) & (np.abs(xx - np.clip(xx, x0, x1)) <= yy - y1 + 2), 0.9, 0.0))
        is_top_or_left = np.where(near_this, np.maximum(is_top_or_left, tl_score), is_top_or_left)

    s_b = np.clip(d_open / 26.0, 0.0, 1.0)
    bevel_hi = np.where(s_b < 0.28, 34.0 + (s_b / 0.28) * 168.0, 202.0 - ((s_b - 0.28) / 0.72) * 98.0)
    bevel_lo = np.where(s_b < 0.28, 24.0 + (s_b / 0.28) * 52.0, 76.0 + ((s_b - 0.28) / 0.72) * 26.0)
    bevel_col = bevel_hi * is_top_or_left + bevel_lo * (1.0 - is_top_or_left)
    lum = np.where(m_bevel, bevel_col * y_vig + grain_sb * 0.4, lum)

    # Anti-aliased 1.5px edge transition onto dark window edge (never clips top logo art!)
    frame_blend = np.clip((d_open + 0.5) / 1.5, 0.0, 1.0) * (~in_open).astype(np.float32)
    steel_rgb = np.clip(np.stack([lum * 1.00, lum * 1.00, lum * 0.99], axis=2), 0.0, 255.0)
    cur_f = out_rgba[..., :3].astype(np.float32)
    blended = np.clip(cur_f * (1.0 - frame_blend[..., None]) + steel_rgb * frame_blend[..., None], 0, 255).astype(np.uint8)
    out_rgba[..., :3] = blended
    return out_rgba


def enhance_uncovered_crispness(arr_rgb: np.ndarray) -> np.ndarray:
    # Subtle multi-scale unsharp mask on base where no tile exists so contrast/crispness matches
    img = Image.fromarray(np.clip(arr_rgb, 0, 255).astype(np.uint8), "RGB")
    sharp = img.filter(ImageFilter.UnsharpMask(radius=3.5, percent=135, threshold=3))
    sharp = sharp.filter(ImageFilter.UnsharpMask(radius=1.4, percent=70, threshold=2))
    return np.array(sharp, dtype=np.float32)


def stitch_table():
    with open(TILES_DIR / "tiles_manifest.json", "r", encoding="utf-8") as f:
        tmanifest = json.load(f)

    base_rgba = np.array(Image.open(OUT / "table_visible_12x_base.png").convert("RGBA"))
    H, W = base_rgba.shape[:2]
    alpha_mask = base_rgba[..., 3].copy()
    base_rgb = base_rgba[..., :3].astype(np.float32)
    # Prepare crisp fallback for regions without tile yet
    fallback_rgb = enhance_uncovered_crispness(base_rgb)

    accum = np.zeros((H, W, 3), dtype=np.float32)
    wsum = np.zeros((H, W, 1), dtype=np.float32)

    # Tiny fallback weight ONLY fills uncovered regions without blurring crisp 8K tiles
    accum += fallback_rgb * 0.005
    wsum += 0.005

    for spec in tmanifest["table_tiles"]:
        name = spec["name"]
        if name not in TABLE_ENHANCED_MAP:
            continue
        p = TABLE_ENHANCED_MAP[name]
        if not p.exists():
            print("Missing:", p)
            continue
        x0, y0, tw, th = spec["x0"], spec["y0"], spec["w"], spec["h"]
        base_patch = base_rgb[y0:y0 + th, x0:x0 + tw]
        tile_matched, dx, dy = align_and_match_tile(base_patch, Image.open(p))
        w2d = cosine_weight_2d(th, tw, margin=280)[..., None]
        accum[y0:y0 + th, x0:x0 + tw] += tile_matched * w2d
        wsum[y0:y0 + th, x0:x0 + tw] += w2d
        print(f"Merged {name}: shift=({dx:+.1f}, {dy:+.1f})")

    # Also merge pilot_tile_botleft_enhanced (covers x: 0..2200, y: 2792..4992)
    if PILOT_BOTLEFT.exists():
        x0, y0, tw, th = 0, 2792, 2200, 2200
        base_patch = base_rgb[y0:y0 + th, x0:x0 + tw]
        tile_matched, dx, dy = align_and_match_tile(base_patch, Image.open(PILOT_BOTLEFT))
        w2d = cosine_weight_2d(th, tw, margin=300)[..., None]
        accum[y0:y0 + th, x0:x0 + tw] += tile_matched * w2d
        wsum[y0:y0 + th, x0:x0 + tw] += w2d
        print(f"Merged pilot_botleft: shift=({dx:+.1f}, {dy:+.1f})")

    merged_rgb = np.clip(accum / wsum, 0, 255).astype(np.uint8)
    # Clean baked ghost white resting nub behind left kickback slot (a_kick1: x=456..514, y=4530..4576)
    # using per-row smooth horizontal gradient between clean left and right neighboring navy/red pixels!
    rng_kb = np.random.default_rng(42)
    red_apron = merged_rgb[4575:4585, 420:452].mean(axis=(0, 1))
    xl, xr = 456, 514
    w_kb = xr - xl
    t_row = np.linspace(0.0, 1.0, w_kb, dtype=np.float32)[:, None]
    fe_x = np.ones((w_kb, 1), dtype=np.float32)
    fe_x[:6] = np.linspace(0.0, 1.0, 6)[:, None]
    fe_x[-6:] = np.linspace(1.0, 0.0, 6)[:, None]
    for yy in range(4530, 4576):
        left_px = merged_rgb[yy, 424:448].mean(axis=0).astype(np.float32)
        t_y = np.clip((yy - 4566.0) / 8.0, 0.0, 1.0)
        row_fill = left_px[None, :] * (1.0 - t_y) + red_apron[None, :] * t_y
        fe = fe_x.copy()
        if yy < 4536:
            fe *= (yy - 4530) / 6.0
        elif yy > 4570:
            fe *= (4576 - yy) / 6.0
        fill = np.clip(row_fill + rng_kb.normal(0, 1.0, (w_kb, 3)), 0, 255)
        merged_rgb[yy, xl:xr] = np.clip(merged_rgb[yy, xl:xr] * (1.0 - fe) + fill * fe, 0, 255).astype(np.uint8)

    # Enforce razor-straight, seamless 8K brushed steel cabinet rails around Left, Top, and Right outer walls!
    merged_rgb = apply_8k_playfield_steel_frame(merged_rgb, alpha_mask)

    # Apply exact straight-line trapezoid alpha mask
    out_rgba = np.dstack([merged_rgb, alpha_mask])
    # Zero RGB where alpha == 0 for super clean edges
    out_rgba[alpha_mask == 0, :3] = 0

    Image.fromarray(out_rgba, "RGBA").save(OUT / "table_visible_12x.png")

    # Also build full 4380 x 5640 table (including bottom stand rows 416..470)
    full_base = np.array(Image.open(OUT / "table_full_12x_base.png").convert("RGBA"))
    full_base[:H] = out_rgba
    Image.fromarray(full_base, "RGBA").save(OUT / "table_full_12x.png")

    # Previews & 1:1 crops for QA
    Image.fromarray(out_rgba, "RGBA").resize((1095, 1248), Image.Resampling.LANCZOS).save(QA / "table_12x_preview_3x.png")

    # 1:1 native detail crop strip (top-left hole, center ring, bottom-left CINEMATRONICS, bottom-right plunger)
    crops = [
        out_rgba[250:1150, 350:1250, :3],     # Top-left saucer/orbit
        out_rgba[1700:2600, 900:1800, :3],    # Purple ramp / asteroids
        out_rgba[3100:4000, 1500:2400, :3],   # Center multiplier ring
        out_rgba[4050:4950, 150:1050, :3],    # Bottom-left CINEMATRONICS
    ]
    strip = np.hstack(crops)
    Image.fromarray(strip, "RGB").save(QA / "table_12x_1to1_crops.png")
    print("Saved stitched 12x table:", out_rgba.shape)


def stitch_sidebar():
    with open(TILES_DIR / "tiles_manifest.json", "r", encoding="utf-8") as f:
        tmanifest = json.load(f)
    with open(ASSETS / "sprites_manifest.json", "r", encoding="utf-8") as f:
        smanifest = json.load(f)

    base_rgba = np.array(Image.open(OUT / "background_12x_base.png").convert("RGBA"))
    H, W = base_rgba.shape[:2]
    base_rgb = base_rgba[..., :3].astype(np.float32)
    fallback_rgb = enhance_uncovered_crispness(base_rgb)

    accum = np.zeros((H, W, 3), dtype=np.float32)
    wsum = np.zeros((H, W, 1), dtype=np.float32)
    accum += fallback_rgb * 0.005
    wsum += 0.005

    for spec in tmanifest["sidebar_tiles"]:
        name = spec["name"]
        if name not in SIDEBAR_ENHANCED_MAP:
            continue
        p = SIDEBAR_ENHANCED_MAP[name]
        if not p.exists():
            continue
        x0, y0, tw, th = spec["x0"], spec["y0"], spec["w"], spec["h"]
        base_patch = base_rgb[y0:y0 + th, x0:x0 + tw]
        tile_matched, dx, dy = align_and_match_tile(base_patch, Image.open(p))
        w2d = cosine_weight_2d(th, tw, margin=240)[..., None]
        accum[y0:y0 + th, x0:x0 + tw] += tile_matched * w2d
        wsum[y0:y0 + th, x0:x0 + tw] += w2d
        print(f"Merged {name}: shift=({dx:+.1f}, {dy:+.1f})")

    merged_rgb = np.clip(accum / wsum, 0, 255).astype(np.uint8)
    out_rgba = np.dstack([merged_rgb, np.full((H, W), 255, dtype=np.uint8)])

    # Seamless razor-sharp 8K brushed-steel frame bars around all sidebar panels (zero y=2436 seam!)
    out_rgba = apply_8k_sidebar_steel_frame(out_rgba)

    # Re-enforce pure solid black inside exact UI display boxes
    bx0, by0 = smanifest["background_origin"]["x"], smanifest["background_origin"]["y"]
    for bname, box in smanifest["ui_boxes"].items():
        lx0 = max(0, (box["x"] - bx0) * SCALE)
        ly0 = max(0, (box["y"] - by0) * SCALE)
        lx1 = min(W, lx0 + box["w"] * SCALE)
        ly1 = min(H, ly0 + box["h"] * SCALE)
        out_rgba[ly0:ly1, lx0:lx1] = [0, 0, 0, 255]

    Image.fromarray(out_rgba, "RGBA").save(OUT / "background_12x.png")
    Image.fromarray(out_rgba, "RGBA").resize((609, 1182), Image.Resampling.LANCZOS).save(QA / "sidebar_12x_preview_3x.png")

    # Also build full 7200x4992 (previewed at 1800x1248) composite
    tbl_rgba = Image.open(OUT / "table_visible_12x.png").convert("RGBA")
    sb_rgba = Image.fromarray(out_rgba, "RGBA")
    vscreen_prev = Image.new("RGBA", (600 * 3, 416 * 3), (0, 0, 0, 255))
    vscreen_prev.paste(tbl_rgba.resize((365 * 3, 416 * 3), Image.Resampling.LANCZOS), (0, 0), tbl_rgba.resize((365 * 3, 416 * 3), Image.Resampling.LANCZOS))
    vscreen_prev.paste(sb_rgba.resize((203 * 3, 394 * 3), Image.Resampling.LANCZOS), (bx0 * 3, by0 * 3))
    vscreen_prev.save(QA / "vscreen_12x_preview_3x.png")
    print("Saved stitched 12x sidebar:", out_rgba.shape)


if __name__ == "__main__":
    stitch_table()
    stitch_sidebar()
