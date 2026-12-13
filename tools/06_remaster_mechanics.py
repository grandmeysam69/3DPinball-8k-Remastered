import json
from pathlib import Path
from PIL import Image
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, label, binary_fill_holes

ROOT = Path(r"c:\Users\Meysam\Desktop\3D-Pinball Last Try")
ASSETS = ROOT / "assets"
OUT = ASSETS / "remaster_8k"
SPRITES_OUT = OUT / "sprites"
QA = ASSETS / "qa"
SPRITES_OUT.mkdir(parents=True, exist_ok=True)

SCALE = 12


def upscale_zmap(z: np.ndarray, w12: int, h12: int, pad_12x: int = 0) -> np.ndarray:
    z_12x = np.array(Image.fromarray(z.astype(np.int32), mode="I").resize((w12, h12), Image.Resampling.NEAREST), dtype=np.uint16)
    if pad_12x > 0:
        padded = np.full((h12 + 2 * pad_12x, w12 + 2 * pad_12x), 0xFFFF, dtype=np.uint16)
        padded[pad_12x:pad_12x + h12, pad_12x:pad_12x + w12] = z_12x
        return padded
    return z_12x


def load_plunger_geom() -> dict:
    p = OUT / "plunger_window_geom.json"
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"m_cav": 0.141, "b_mid": 3294.0, "width": 84.0, "y_top": 4620, "y_bot": 4890}


def clean_zmap_jitter(raw_z: np.ndarray, tbl_z_1x: np.ndarray, rel_x: int, rel_y: int) -> np.ndarray:
    """Zero out coplanar Z-rounding jitter (0 < rz - tz <= 800) so C++ GPU runtime Z-test matches crisp 8K shapes."""
    h, w = raw_z.shape
    tz = tbl_z_1x[rel_y:rel_y + h, rel_x:rel_x + w].astype(np.int32)
    rz = raw_z.astype(np.int32)
    bh, bw = min(h, tz.shape[0]), min(w, tz.shape[1])
    out = rz.copy()
    jitter = (rz[:bh, :bw] < 0xFFFF) & (rz[:bh, :bw] > tz[:bh, :bw]) & ((rz[:bh, :bw] - tz[:bh, :bw]) <= 800)
    out[:bh, :bw] = np.where(jitter, tz[:bh, :bw], rz[:bh, :bw])
    return out.astype(np.uint16)


def apply_smooth_table_occlusion(out_rgba: np.ndarray, raw_z: np.ndarray, tbl_z_1x: np.ndarray, rel_x: int, rel_y: int, pad_1x: int = 0, ctype: str = "") -> np.ndarray:
    """Clip portions behind REAL table_z ramps (>800 units), ignoring coplanar Z-rounding jitter."""
    h, w = raw_z.shape
    tz = tbl_z_1x[rel_y:rel_y + h, rel_x:rel_x + w].astype(np.int32)
    rz = raw_z.astype(np.int32)
    bh, bw = min(h, tz.shape[0]), min(w, tz.shape[1])
    occ_raw = np.zeros((h, w), dtype=bool)
    valid = rz[:bh, :bw] < 0xFFFF
    if ctype in ("TKickback", "TPlunger"):
        occ_raw[:bh, :bw] = valid & (tz[:bh, :bw] < rz[:bh, :bw])
    else:
        occ_raw[:bh, :bw] = valid & ((rz[:bh, :bw] - tz[:bh, :bw]) > 800)

    # Remove tiny isolated Z-specks (< 5px in 1x)
    if ctype not in ("TKickback", "TPlunger"):
        lbl, n_comp = label(occ_raw)
        occ_clean = np.zeros_like(occ_raw)
        for k in range(1, n_comp + 1):
            cm = (lbl == k)
            if np.sum(cm) >= 5:
                occ_clean |= cm
        occ_raw = occ_clean

    # Strict cabinet cover boundaries for kickbacks (hide below y=381) and plunger (window)
    if ctype == "TKickback":
        yy_1x = np.arange(h)[:, None] + rel_y
        occ_raw |= (yy_1x >= 381)
    elif ctype == "TPlunger":
        yy_1x = np.arange(h)[:, None] + rel_y
        occ_raw |= (yy_1x < 385) | (yy_1x > 409)

    if not np.any(occ_raw) and ctype != "TPlunger":
        return out_rgba
    vis_1x = (~occ_raw).astype(np.float32)
    if ctype not in ("TKickback", "TPlunger"):
        vis_1x = binary_fill_holes(vis_1x > 0.5).astype(np.float32)
    w12, h12 = w * SCALE, h * SCALE
    vis_hi = np.array(
        Image.fromarray((vis_1x * 255).astype(np.uint8)).resize((w12, h12), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    vis_hi = gaussian_filter(vis_hi, sigma=3.2 if ctype not in ("TKickback", "TPlunger") else 2.0)
    vis_hi = np.clip((vis_hi - 0.42) * 3.4 + 0.5, 0.0, 1.0)
    if pad_1x > 0:
        p12 = pad_1x * SCALE
        vis_full = np.ones((out_rgba.shape[0], out_rgba.shape[1]), dtype=np.float32)
        vis_full[p12:p12 + h12, p12:p12 + w12] = vis_hi
    else:
        vis_full = vis_hi
    if ctype == "TPlunger":
        pg = load_plunger_geom()
        y_global = np.arange(out_rgba.shape[0], dtype=np.float32)[:, None] + rel_y * SCALE
        win_mask = np.clip((y_global - float(pg["y_top"] - 2)) / 4.0, 0.0, 1.0) * np.clip((float(pg["y_bot"] + 2) - y_global) / 4.0, 0.0, 1.0)
        vis_full = vis_full * win_mask
    res = out_rgba.copy()
    res[..., 3] = np.clip(res[..., 3].astype(np.float32) * vis_full, 0, 255).astype(np.uint8)
    res[res[..., 3] == 0, :3] = 0
    return res


def extract_capsule_endpoints(alpha_1x: np.ndarray, scale_fit: int = 8):
    h, w = alpha_1x.shape
    a_hi_raw = np.array(
        Image.fromarray((alpha_1x > 0).astype(np.uint8) * 255).resize((w * scale_fit, h * scale_fit), Image.Resampling.BICUBIC)
    ) > 120
    # Zero-pad borders so distance_transform_edt measures true distance to exterior, never image boundary!
    pad_s = 32
    a_hi = np.pad(a_hi_raw, pad_s, mode="constant", constant_values=False)
    dist = distance_transform_edt(a_hi)
    iy0, ix0 = np.unravel_index(np.argmax(dist), dist.shape)
    r0 = float(dist[iy0, ix0]) / scale_fit
    p0 = np.array([(ix0 - pad_s) / scale_fit, (iy0 - pad_s) / scale_fit], dtype=np.float64)

    ys, xs = np.where(a_hi)
    pts = np.stack([(xs - pad_s) / scale_fit, (ys - pad_s) / scale_fit], axis=1)
    d_from_p0 = np.linalg.norm(pts - p0[None, :], axis=1)
    far_pt = pts[np.argmax(d_from_p0)]
    u_dir = p0 - far_pt
    u_len = np.linalg.norm(u_dir)
    if u_len > 1e-3:
        u_dir /= u_len
    r1 = max(1.85, r0 * 0.45)
    best_p1 = far_pt + u_dir * r1
    best_score = -1.0
    for step in np.linspace(r1 * 0.7, r1 * 1.6, 12):
        cand = far_pt + u_dir * step
        cy = int(np.clip(round(cand[1] * scale_fit) + pad_s, 0, dist.shape[0] - 1))
        cx = int(np.clip(round(cand[0] * scale_fit) + pad_s, 0, dist.shape[1] - 1))
        local_r = dist[cy, cx] / scale_fit
        score = local_r + 0.15 * np.linalg.norm(cand - p0)
        if score > best_score:
            best_score = score
            best_p1 = cand
            r1 = max(1.8, local_r)
    return p0, r0, best_p1, r1


def render_flipper_frame(w_out: int, h_out: int, pad_1x: int, p0_1x, r0_1x, p1_1x, r1_1x) -> np.ndarray:
    """Render 2x-supersampled 3D PBR pinball flipper inside padded canvas (ZERO border clipping!)."""
    ss = 2
    W, H = w_out * ss, h_out * ss
    S = SCALE * ss

    p0 = np.array([(p0_1x[0] + pad_1x) * S, (p0_1x[1] + pad_1x) * S], dtype=np.float32)
    p1 = np.array([(p1_1x[0] + pad_1x) * S, (p1_1x[1] + pad_1x) * S], dtype=np.float32)
    r0_top = float(r0_1x * 0.88 * S)
    r1_top = float(r1_1x * 0.86 * S)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def sdf_tapered_capsule(x, y, a, ra, b, rb):
        ab = b - a
        ab_len2 = float(np.dot(ab, ab)) + 1e-6
        t = np.clip(((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / ab_len2, 0.0, 1.0)
        cx = a[0] + t * ab[0]
        cy = a[1] + t * ab[1]
        rt = ra + t * (rb - ra)
        return np.hypot(x - cx, y - cy) - rt, t

    d_top, _ = sdf_tapered_capsule(xx, yy + 0.35 * S, p0, r0_top, p1, r1_top)
    d_skirt, _ = sdf_tapered_capsule(xx, yy - 1.15 * S, p0, r0_top * 0.99, p1, r1_top * 0.99)
    d_union = np.minimum(d_top, d_skirt)

    aa_w = 1.6 * ss
    alpha = np.clip((0.5 * aa_w - d_union) / aa_w, 0.0, 1.0)

    rubber_w = 1.85 * S
    d_inner = d_top + rubber_w

    ab = p1 - p0
    u_ax = ab / (np.linalg.norm(ab) + 1e-6)
    n_perp = np.array([-u_ax[1], u_ax[0]], dtype=np.float32)
    rel_x = (xx - p0[0]) / max(1.0, W)
    skirt_col = np.zeros((H, W, 3), dtype=np.float32)
    skirt_col[..., 0] = 95.0 + 40.0 * (1.0 - rel_x)
    skirt_col[..., 1] = 12.0 + 10.0 * (1.0 - rel_x)
    skirt_col[..., 2] = 16.0 + 12.0 * (1.0 - rel_x)

    s_rub = np.clip(-d_top / rubber_w, 0.0, 1.0)
    rub_profile = np.sin(s_rub * np.pi)
    rub_spec = np.clip(np.sin((s_rub - 0.12) * np.pi), 0.0, 1.0) ** 4.0
    light_grad = np.clip(0.85 - 0.35 * ((yy - p0[1]) / max(1.0, H)) - 0.2 * ((xx - p0[0]) / max(1.0, W)), 0.45, 1.25)

    rub_rgb = np.zeros((H, W, 3), dtype=np.float32)
    rub_rgb[..., 0] = np.clip((188.0 + 52.0 * rub_profile) * light_grad + 78.0 * rub_spec, 0, 255)
    rub_rgb[..., 1] = np.clip((26.0 + 22.0 * rub_profile) * light_grad + 62.0 * rub_spec, 0, 255)
    rub_rgb[..., 2] = np.clip((32.0 + 24.0 * rub_profile) * light_grad + 62.0 * rub_spec, 0, 255)

    plate_bevel = np.clip(-d_inner / (0.65 * S), 0.0, 1.0)
    u_coord = ((xx - p0[0]) * u_ax[0] + (yy - p0[1]) * u_ax[1]) / S
    v_coord = ((xx - p0[0]) * n_perp[0] + (yy - p0[1]) * n_perp[1]) / S
    dimple_spacing = 1.65
    du = ((u_coord / dimple_spacing + 0.5) % 1.0) - 0.5
    dv = ((v_coord / dimple_spacing + 0.5) % 1.0) - 0.5
    d_dimple = np.hypot(du, dv)
    in_dimple_zone = (d_inner < -0.55 * S) & (np.hypot(xx - p0[0], yy - p0[1]) > r0_top * 0.48)
    dimple_shade = np.where(in_dimple_zone, 1.0 - 0.20 * np.clip(1.0 - d_dimple / 0.24, 0.0, 1.0), 1.0)

    plate_base = np.array([196.0, 190.0, 182.0], dtype=np.float32)[None, None, :]
    plate_light = (0.78 + 0.26 * light_grad[..., None]) * (0.72 + 0.28 * plate_bevel[..., None]) * dimple_shade[..., None]
    plate_rgb = np.clip(plate_base * plate_light, 0, 255)

    dpiv = np.hypot(xx - p0[0], yy - p0[1])
    piv_r = r0_top * 0.42
    piv_mask = np.clip((piv_r + 1.0 - dpiv) / 2.0, 0.0, 1.0)
    piv_norm = dpiv / max(1.0, piv_r)
    piv_dome = np.sqrt(np.clip(1.0 - piv_norm ** 2, 0.0, 1.0))
    piv_spec = np.clip((-0.4 * (xx - p0[0]) / piv_r - 0.4 * (yy - p0[1]) / piv_r + 0.8 * piv_dome), 0.0, 1.0) ** 8.0
    piv_rgb = np.clip(125.0 + 95.0 * piv_dome[..., None] + 110.0 * piv_spec[..., None], 0, 255)
    piv_ring = np.exp(-((dpiv - piv_r) ** 2) / (0.14 * S) ** 2)
    plate_rgb *= (1.0 - 0.45 * piv_ring[..., None])

    top_mask = np.clip((aa_w * 0.5 - d_top) / aa_w, 0.0, 1.0)
    inner_mask = np.clip((aa_w * 0.5 - d_inner) / aa_w, 0.0, 1.0)

    rgb = skirt_col.copy()
    rgb = rgb * (1.0 - top_mask[..., None]) + rub_rgb * top_mask[..., None]
    rgb = rgb * (1.0 - inner_mask[..., None]) + plate_rgb * inner_mask[..., None]
    rgb = rgb * (1.0 - piv_mask[..., None]) + piv_rgb * piv_mask[..., None]

    rgba_ss = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    return np.array(Image.fromarray(rgba_ss, "RGBA").resize((w_out, h_out), Image.Resampling.LANCZOS))


def render_bumper_frame(w_out: int, h_out: int, pad_1x: int, raw_alpha: np.ndarray, is_satellite: bool, state_idx: int) -> np.ndarray:
    """Render 2x-supersampled 3D PBR saucer bumper with clean tapered skirt (ZERO flat corner ears!)."""
    ss = 2
    W, H = w_out * ss, h_out * ss
    S = SCALE * ss

    ys, xs = np.where(raw_alpha > 0)
    bx0, bx1 = xs.min(), xs.max() + 1
    by0, by1 = ys.min(), ys.max() + 1
    bw = bx1 - bx0
    cx = (((bx0 + bx1) * 0.5) + pad_1x) * S
    rx = (bw * 0.48) * S
    ry = rx * 0.80
    cy_cap = (by0 + pad_1x + bw * 0.40) * S
    cy_base = (by0 + pad_1x + bw * 0.65) * S

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    e_cap = np.hypot((xx - cx) / rx, (yy - cy_cap) / ry)
    # Tapered skirt tucked neatly under the saucer cap overhang (rx_s = 0.84*rx, starts at cy_cap + 0.30*ry)
    rx_s = rx * 0.84
    ry_s = ry * 0.84
    e_base = np.hypot((xx - cx) / rx_s, (yy - cy_base) / ry_s)
    d_cap = (e_cap - 1.0) * (rx * 0.88)
    d_base_ell = (e_base - 1.0) * (rx_s * 0.88)
    in_band = (yy >= cy_cap + 0.30 * ry) & (yy <= cy_base)
    d_wall = np.where(in_band, np.abs(xx - cx) - rx_s, 1e6)
    d_skirt = np.minimum(d_base_ell, d_wall)
    d_all = np.minimum(d_cap, d_skirt)

    aa = 1.6 * ss
    alpha = np.clip((0.5 * aa - d_all) / aa, 0.0, 1.0)

    # Fluted cylindrical skirt shading
    nx_cyl = np.clip((xx - cx) / rx_s, -1.0, 1.0)
    nz_cyl = np.sqrt(np.clip(1.0 - nx_cyl ** 2, 0.0, 1.0))
    flutes = 0.85 + 0.15 * np.cos(nx_cyl * 18.0)
    lit_cyl = np.clip(0.35 + 0.65 * (0.55 * (-nx_cyl) + 0.83 * nz_cyl), 0.15, 1.1) * flutes
    if is_satellite:
        skirt_rgb = np.stack([72 * lit_cyl, 76 * lit_cyl, 92 * lit_cyl], axis=2)
    else:
        skirt_rgb = np.stack([46 * lit_cyl + 18, 46 * lit_cyl + 16, 52 * lit_cyl + 20], axis=2)
    collar_band = np.exp(-((e_base - 0.92) ** 2) / 0.008) * (yy > cy_base - 0.1 * ry_s)
    skirt_rgb = np.clip(skirt_rgb + collar_band[..., None] * 110.0, 0, 255)

    # Top saucer cap + 8-pointed star
    angle = np.arctan2((yy - cy_cap) / ry, (xx - cx) / rx)
    star_wave = np.abs(((angle * 8.0 / (2.0 * np.pi)) % 1.0) - 0.5) * 2.0
    star_r = 0.54 + 0.36 * (1.0 - star_wave)
    star_mask = np.clip((star_r - e_cap) * 28.0, 0.0, 1.0)

    cap_light = np.clip(0.95 - 0.18 * (xx - cx) / rx - 0.22 * (yy - cy_cap) / ry, 0.65, 1.15)
    rim_bevel = np.clip((1.0 - e_cap) / 0.10, 0.0, 1.0)
    cap_shade = cap_light * (0.72 + 0.28 * rim_bevel)

    if is_satellite:
        cap_bg = np.array([210.0, 216.0, 228.0], dtype=np.float32) * cap_shade[..., None]
        star_col = np.array([58.0, 56.0, 118.0], dtype=np.float32) * cap_shade[..., None]
    else:
        cap_bg = np.array([242.0, 240.0, 236.0], dtype=np.float32) * cap_shade[..., None]
        star_col = np.array([218.0, 24.0, 26.0], dtype=np.float32) * cap_shade[..., None]

    cap_rgb = cap_bg * (1.0 - star_mask[..., None]) + star_col * star_mask[..., None]

    JEWEL_COLORS = [
        ((18, 42, 168), False),
        ((70, 185, 255), True),
        ((18, 118, 32), False),
        ((75, 245, 125), True),
        ((185, 165, 18), False),
        ((255, 248, 82), True),
        ((165, 18, 18), False),
        ((255, 105, 55), True),
    ]
    j_rgb, is_lit = JEWEL_COLORS[state_idx % 8]
    j_col = np.array(j_rgb, dtype=np.float32)

    jewel_r = 0.41
    bezel_outer = 0.49
    bezel_mask = np.clip((bezel_outer - e_cap) * 32.0, 0.0, 1.0) * (1.0 - np.clip((jewel_r - e_cap) * 32.0, 0.0, 1.0))
    jewel_mask = np.clip((jewel_r - e_cap) * 32.0, 0.0, 1.0)

    bezel_col = np.clip(165.0 + 75.0 * (-0.5 * (xx - cx) / rx - 0.5 * (yy - cy_cap) / ry), 60, 255)
    cap_rgb = cap_rgb * (1.0 - bezel_mask[..., None]) + bezel_col[..., None] * bezel_mask[..., None]

    jn = np.clip(e_cap / jewel_r, 0.0, 1.0)
    jdome = np.sqrt(np.clip(1.0 - jn ** 2, 0.0, 1.0))
    jspec = np.clip((-0.38 * (xx - cx) / (rx * jewel_r) - 0.42 * (yy - cy_cap) / (ry * jewel_r) + 0.82 * jdome), 0, 1) ** 14.0
    if is_lit:
        jewel_surf = j_col[None, None, :] * (0.75 + 0.65 * jdome[..., None]) + np.array([255, 255, 248], dtype=np.float32) * (0.58 * (jdome[..., None] ** 1.4))
        cap_glow = np.exp(-np.maximum(0.0, e_cap - jewel_r) ** 2 / 0.09) * 0.45
        cap_rgb = np.clip(cap_rgb + j_col[None, None, :] * cap_glow[..., None], 0, 255)
    else:
        jewel_surf = j_col[None, None, :] * (0.45 + 0.65 * jdome[..., None]) + 185.0 * jspec[..., None]

    cap_rgb = cap_rgb * (1.0 - jewel_mask[..., None]) + np.clip(jewel_surf, 0, 255) * jewel_mask[..., None]

    cap_mask = np.clip((0.5 * aa - d_cap) / aa, 0.0, 1.0)
    rgb = skirt_rgb * (1.0 - cap_mask[..., None]) + cap_rgb * cap_mask[..., None]

    rgba_ss = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    return np.array(Image.fromarray(rgba_ss, "RGBA").resize((w_out, h_out), Image.Resampling.LANCZOS))


def render_plunger_frame(w12: int, h12: int, raw_rgba: np.ndarray, frame_idx: int, rel_x: int, rel_y: int) -> np.ndarray:
    """Render straight 3D machined steel/crimson plunger centered cleanly inside the lower gauge window."""
    ss = 2
    W, H = w12 * ss, h12 * ss
    S = SCALE * ss

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    y_1x = yy / S
    x_1x = xx / S
    y_global_12x = (y_1x + rel_y) * SCALE

    # Exact lower gauge window centerline loaded dynamically from rectified table geometry
    pg = load_plunger_geom()
    cx_global_12x = float(pg["m_cav"]) * y_global_12x + float(pg["b_mid"])
    cx_row = cx_global_12x / float(SCALE) - float(rel_x)
    dx = (x_1x - cx_row) * S

    # Keep generous margin on both sides inside the cavity
    hw_scale = min(2.0, max(1.65, (float(pg.get("width", 82.0)) * 0.27) / SCALE))
    half_w_cap = (hw_scale + 0.08) * S
    half_w_spring = hw_scale * S
    # Cap sits at top of DAT frame bbox (hidden behind top lip at f00, sliding cleanly down f01..f07)
    cap_top_1x = 0.25
    cap_bot_1x = 3.85

    # Tight machined horizontal-helical spring coils (dark gunmetal core + gleaming brushed steel wire)
    coil_period = max(1.65, 2.55 - 0.12 * frame_idx)
    s_along = (y_1x - cap_bot_1x) - dx / S * 0.14
    coil_phase = s_along / coil_period * 2.0 * np.pi
    coil_profile = 0.5 + 0.5 * np.sin(coil_phase)
    coil_wire = np.clip((coil_profile - 0.34) / 0.52, 0.0, 1.0) ** 1.15
    spring_hw = half_w_spring * (0.94 + 0.06 * coil_wire)

    in_cap_y = (y_1x >= cap_top_1x) & (y_1x <= cap_bot_1x)
    hw_eff = np.where(in_cap_y, half_w_cap, spring_hw)

    d_x = np.abs(dx) - hw_eff
    d_y = (cap_top_1x - y_1x) * S
    d_total = np.maximum(d_x, d_y)

    aa = 1.6 * ss
    alpha = np.clip((0.5 * aa - d_total) / aa, 0.0, 1.0)

    nx = np.clip(dx / np.maximum(1.0, hw_eff), -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - nx ** 2, 0.0, 1.0))
    cyl = 0.34 + 0.66 * (0.42 * (-nx) + 0.90 * nz)
    spec = np.clip(-0.32 * nx + 0.94 * nz, 0.0, 1.0) ** 12.0

    # Deep recessed gunmetal-bronze shadow between steel coil turns + chrome wire specular highlight
    core_col = np.array([42.0, 18.0, 20.0], dtype=np.float32)[None, None, :] * (0.45 + 0.65 * nz[..., None])
    steel_col = np.clip(np.array([196.0, 202.0, 214.0], dtype=np.float32)[None, None, :] * cyl[..., None] + spec[..., None] * 95.0, 0, 255)
    body_rgb = core_col * (1.0 - coil_wire[..., None]) + steel_col * coil_wire[..., None]

    # Top anodized red plunger collar
    cap_rgb = np.clip(np.array([212.0, 28.0, 32.0], dtype=np.float32)[None, None, :] * (cyl[..., None] * 0.9 + 0.15) + spec[..., None] * 60.0, 0, 255)
    is_cap = np.clip((cap_bot_1x - y_1x) * 3.5, 0.0, 1.0) * np.clip((y_1x - cap_top_1x + 0.5) * 3.5, 0.0, 1.0)
    rgb = body_rgb * (1.0 - is_cap[..., None]) + cap_rgb * is_cap[..., None]

    rgba_ss = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    out = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out[out[..., 3] == 0, :3] = 0
    return out


def render_gate_wire(w12: int, h12: int, raw_rgba: np.ndarray) -> np.ndarray:
    """Render razor-straight 3D brushed chrome one-way gate wire rod (ZERO stair-steps!)."""
    ss = 2
    W, H = w12 * ss, h12 * ss
    S = SCALE * ss

    ys, xs = np.where(raw_rgba[..., 3] > 0)
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    mean_pt = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean_pt)
    axis = vt[0]
    proj = (pts - mean_pt) @ axis
    p0 = (mean_pt + proj.min() * axis + 0.5) * S
    p1 = (mean_pt + proj.max() * axis + 0.5) * S

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ab = (p1 - p0).astype(np.float32)
    t = np.clip(((xx - p0[0]) * ab[0] + (yy - p0[1]) * ab[1]) / (float(np.dot(ab, ab)) + 1e-6), 0.0, 1.0)
    cx = p0[0] + t * ab[0]
    cy = p0[1] + t * ab[1]
    d = np.hypot(xx - cx, yy - cy)

    r_wire = 0.56 * S
    aa = 1.5 * ss
    alpha = np.clip((r_wire + 0.5 * aa - d) / aa, 0.0, 1.0)
    nx = np.clip((xx - cx) / r_wire, -1.0, 1.0)
    ny = np.clip((yy - cy) / r_wire, -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - np.clip(nx ** 2 + ny ** 2, 0.0, 1.0), 0.0, 1.0))
    spec = np.clip(-0.4 * nx - 0.5 * ny + 0.75 * nz, 0.0, 1.0) ** 6.0
    gray = np.clip(52.0 + 48.0 * nz + 45.0 * spec, 0, 255)
    rgb = np.stack([gray * 0.96, gray * 0.94, gray * 0.98], axis=2)

    piv_mask = np.clip((0.18 - t) * 18.0, 0.0, 1.0)
    red_col = np.array([165.0, 28.0, 32.0], dtype=np.float32) * (0.65 + 0.4 * nz[..., None])
    rgb = rgb * (1.0 - piv_mask[..., None]) + np.clip(red_col, 0, 255) * piv_mask[..., None]

    rgba_ss = np.dstack([rgb.astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    out = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out[out[..., 3] == 0, :3] = 0
    return out


def render_kickback(w12: int, h12: int, raw_rgba: np.ndarray, frame_idx: int, rel_y: int) -> np.ndarray:
    """Render clean 3D chrome kickback plunger aligned ONLY to its visible aperture above y=381."""
    ss = 2
    W, H = w12 * ss, h12 * ss
    S = SCALE * ss

    h_raw = raw_rgba.shape[0]
    row_y1x = np.arange(h_raw)[:, None] + rel_y
    vis_mask = (raw_rgba[..., 3] > 0) & (row_y1x < 381)
    ys, xs = np.where(vis_mask)
    if len(ys) == 0:
        ys, xs = np.where(raw_rgba[..., 3] > 0)

    # Use weighted centroid along visible upper piston rather than occluded bottom coil
    lum = raw_rgba[..., :3].astype(np.float32).mean(axis=2)
    w_pts = np.maximum(0.1, lum[ys, xs])
    if ys.max() - ys.min() >= 5:
        m_axis, c_axis = np.polyfit(ys.astype(np.float64) + 0.5, xs.astype(np.float64) + 0.5, 1, w=w_pts)
    else:
        m_axis = 0.0
        c_axis = float((xs * w_pts).sum() / w_pts.sum() + 0.5)

    y0_1x = float(ys.min()) + 0.35
    y1_1x = float(ys.max()) + 0.9

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    y_1x = yy / S
    x_1x = xx / S
    cx_row = m_axis * y_1x + c_axis
    dx = (x_1x - cx_row) * S

    hw = 1.65 * S
    # Rounded capsule top tip + clean straight chrome cylindrical plunger barrel
    r_tip = hw
    dy_top = np.maximum(0.0, (y0_1x * S + r_tip) - yy)
    d_cap = np.hypot(dx, dy_top) - hw
    d_bot = yy - y1_1x * S
    d = np.maximum(d_cap, d_bot)

    aa = 1.5 * ss
    alpha = np.clip((0.5 * aa - d) / aa, 0.0, 1.0)

    nx = np.clip(dx / hw, -1.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - nx ** 2, 0.0, 1.0))
    cyl = 0.42 + 0.58 * (0.4 * (-nx) + 0.9 * nz)
    spec = np.clip(-0.3 * nx + 0.94 * nz, 0.0, 1.0) ** 10.0

    # Brushed steel piston + warm copper/dark collar ring near bottom edge (frame 1 rod)
    piston_col = np.clip(np.array([218.0, 222.0, 232.0], dtype=np.float32)[None, None, :] * cyl[..., None] + spec[..., None] * 65.0, 0, 255)
    collar_y = (y0_1x + 3.2) * S
    is_rod = np.clip((yy - collar_y) / (0.6 * S), 0.0, 1.0) if frame_idx == 1 else np.zeros_like(yy)
    rod_col = np.clip(np.array([152.0, 146.0, 154.0], dtype=np.float32)[None, None, :] * cyl[..., None] + spec[..., None] * 40.0, 0, 255)
    rgb = piston_col * (1.0 - is_rod[..., None]) + rod_col * is_rod[..., None]

    rgba_ss = np.dstack([rgb.astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    out = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out[out[..., 3] == 0, :3] = 0
    return out


def render_blocker_post(w12: int, h12: int) -> np.ndarray:
    """Render crisp 3D concentric machined chrome drain post (v_bloc1)."""
    ss = 2
    W, H = w12 * ss, h12 * ss
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = (W - 1) * 0.5, (H - 1) * 0.5
    r = min(W, H) * 0.42
    d = np.hypot(xx - cx, yy - cy)

    aa = 1.5 * ss
    alpha = np.clip((r + 0.5 * aa - d) / aa, 0.0, 1.0)

    rn = np.clip(d / r, 0.0, 1.0)
    nz = np.sqrt(np.clip(1.0 - rn ** 2, 0.0, 1.0))
    nx = (xx - cx) / r
    ny = (yy - cy) / r
    spec = np.clip(-0.4 * nx - 0.5 * ny + 0.75 * nz, 0.0, 1.0) ** 10.0
    # Concentric machined metal rings
    ring_groove = 1.0 - 0.28 * np.exp(-((rn - 0.58) ** 2) / 0.008)
    gray = np.clip((110.0 + 100.0 * nz) * ring_groove + 95.0 * spec, 0, 255)
    rgb = np.stack([gray * 0.97, gray * 0.99, gray * 1.03], axis=2)
    # Dark inner socket center
    center_dot = np.clip((0.28 - rn) * 18.0, 0.0, 1.0)
    rgb = rgb * (1.0 - 0.65 * center_dot[..., None])

    rgba_ss = np.dstack([rgb.astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    out = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out[out[..., 3] == 0, :3] = 0
    return out


def pca_box_from_mask(mask: np.ndarray):
    ys, xs = np.where(mask)
    pts = np.stack([xs.astype(np.float64) + 0.5, ys.astype(np.float64) + 0.5], axis=1)
    cx, cy = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - np.array([cx, cy]))
    u_dir, v_dir = vt[0], vt[1]
    proj_u = (pts - np.array([cx, cy])) @ u_dir
    proj_v = (pts - np.array([cx, cy])) @ v_dir
    ang = float(np.arctan2(u_dir[1], u_dir[0]))
    u_len = max(1.5, float(proj_u.max() - proj_u.min()) + 0.9)
    v_len = max(1.5, float(proj_v.max() - proj_v.min()) + 0.9)
    return float(cx), float(cy), ang, u_len, v_len


def render_solo_target(raw_rgba: np.ndarray, w12: int, h12: int) -> np.ndarray:
    """Render razor-crisp 3D ruby-crimson interactive solo target pad (zero craters or wavy blobs)."""
    ss = 2
    W, H = w12 * ss, h12 * ss
    S = SCALE * ss
    h1, w1 = raw_rgba.shape[:2]
    m = raw_rgba[..., 3] > 0
    cx, cy, ang, u_len, v_len = pca_box_from_mask(m)
    silv_px = int(((raw_rgba[..., 3] > 0) & (raw_rgba[..., 1] > 110) & (raw_rgba[..., 2] > 110)).sum())

    yy, xx = (np.mgrid[0:H, 0:W].astype(np.float32) + 0.5) / S
    dx, dy = xx - cx, yy - cy
    c, s = np.cos(ang), np.sin(ang)
    u = dx * c + dy * s
    v = -dx * s + dy * c

    is_round_pad = (v_len >= 5.2 and min(w1, h1) >= 8)
    aa = 1.6 * ss
    if is_round_pad:
        rx = min(w1 * 0.46, 0.43 * u_len)
        ry = min(h1 * 0.46, 0.43 * v_len)
        e = np.hypot(u / rx, v / ry)
        sdf_px = (e - 1.0) * min(rx, ry) * S
        alpha = np.clip((0.5 * aa - sdf_px) / aa, 0.0, 1.0)
        rn = np.clip(e, 0.0, 1.0)
        nx, ny = np.clip(u / rx, -1.0, 1.0), np.clip(v / ry, -1.0, 1.0)
        nz = np.sqrt(np.clip(1.0 - np.clip(nx * nx + ny * ny, 0.0, 1.0), 0.0, 1.0))
        spec = np.clip(-0.38 * nx - 0.48 * ny + 0.78 * nz, 0.0, 1.0) ** 9.0
        rim = np.exp(-((sdf_px + 0.8 * ss) ** 2) / (2.0 * (1.1 * ss) ** 2)) * 0.52
        rgb = np.array([232.0, 30.0, 38.0], dtype=np.float32)[None, None, :] * (0.48 + 0.56 * nz[..., None]) * (1.0 - rim[..., None]) + spec[..., None] * 95.0
        # Clean brushed-chrome spherical center rivet (zero cavity crater!)
        r_stud = 0.25 * min(rx, ry)
        d_stud_px = (np.hypot(u, v) - r_stud) * S
        stud_m = np.clip((0.5 * aa - d_stud_px) / aa, 0.0, 1.0)
        snz = np.sqrt(np.clip(1.0 - np.clip((u * u + v * v) / (r_stud * r_stud), 0.0, 1.0), 0.0, 1.0))
        sspec = np.clip(-0.4 * (u / r_stud) - 0.4 * (v / r_stud) + 0.82 * snz, 0.0, 1.0) ** 8.0
        stud_col = np.array([198.0, 204.0, 216.0], dtype=np.float32)[None, None, :] * (0.55 + 0.48 * snz[..., None]) + sspec[..., None] * 80.0
        rgb = rgb * (1.0 - stud_m[..., None]) + stud_col * stud_m[..., None]
    else:
        hw = float(np.clip(0.38 * v_len, 1.05, 1.95))
        hl = max(hw + 0.4, 0.44 * u_len)
        du = np.maximum(0.0, np.abs(u) - (hl - hw))
        d_1x = np.hypot(du, v) - hw
        sdf_px = d_1x * S
        alpha = np.clip((0.5 * aa - sdf_px) / aa, 0.0, 1.0)
        nx = np.clip(u / hl, -1.0, 1.0)
        ny = np.clip(v / hw, -1.0, 1.0)
        nz = np.sqrt(np.clip(1.0 - np.clip(0.35 * nx * nx + 0.65 * ny * ny, 0.0, 1.0), 0.0, 1.0))
        spec = np.clip(-0.32 * nx - 0.45 * ny + 0.82 * nz, 0.0, 1.0) ** 8.0
        rim = np.exp(-((sdf_px + 0.7 * ss) ** 2) / (2.0 * (0.95 * ss) ** 2)) * 0.55
        rgb = np.array([232.0, 28.0, 36.0], dtype=np.float32)[None, None, :] * (0.52 + 0.54 * nz[..., None]) * (1.0 - rim[..., None]) + spec[..., None] * 85.0
        if silv_px > 0:
            r_riv = min(0.75, hw * 0.48)
            d_riv_px = (np.hypot(u, v) - r_riv) * S
            riv_m = np.clip((0.5 * aa - d_riv_px) / aa, 0.0, 1.0)
            stud_col = np.array([218.0, 224.0, 234.0], dtype=np.float32)[None, None, :] * (0.65 + 0.35 * nz[..., None])
            rgb = rgb * (1.0 - riv_m[..., None]) + stud_col * riv_m[..., None]

    rgba_ss = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    out = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out[out[..., 3] == 0, :3] = 0
    return out


def render_popup_target(raw_rgba: np.ndarray, w12: int, h12: int, bank_ang: float, e2_vec: tuple, bank_hl: float, bank_hw: float) -> np.ndarray:
    """Render uniform bright-yellow, straight, symmetrical 3D beveled drop-target paddle aligned strictly to its bank."""
    ss = 2
    W, H = w12 * ss, h12 * ss
    S = SCALE * ss

    arr_f = raw_rgba.astype(np.float32)
    ysat = 0.5 * (arr_f[..., 0] + arr_f[..., 1]) - arr_f[..., 2]
    face_mask = (raw_rgba[..., 3] > 0) & (ysat > 90.0) & (arr_f[..., 1] > 140.0)
    if np.sum(face_mask) < 3:
        face_mask = (raw_rgba[..., 3] > 0) & (arr_f[..., 1] > 125.0)
    ys, xs = np.where(face_mask)
    cx, cy = float(xs.mean() + 0.5), float(ys.mean() + 0.5)

    yy, xx = (np.mgrid[0:H, 0:W].astype(np.float32) + 0.5) / S
    dx, dy = xx - cx, yy - cy

    # Oblique / sheared 2.5D pinball paddle coordinate basis (e1 along bank, e2 upright/normal)
    e1x, e1y = np.cos(bank_ang), np.sin(bank_ang)
    e2x, e2y = float(e2_vec[0]), float(e2_vec[1])
    det = e1x * e2y - e1y * e2x
    u = (dx * e2y - dy * e2x) / (det if abs(det) > 1e-4 else 1.0)
    v = (-dx * e1y + dy * e1x) / (det if abs(det) > 1e-4 else 1.0)

    r_c = 0.22
    qu = np.abs(u) - (bank_hl - r_c)
    qv = np.abs(v) - (bank_hw - r_c)
    d_face_1x = np.hypot(np.maximum(qu, 0.0), np.maximum(qv, 0.0)) + np.minimum(0.0, np.maximum(qu, qv)) - r_c
    # Thin crisp dark trim frame + subtle beige lower pedestal lip
    d_rim_1x = d_face_1x - 0.24
    # Lower mounting tab right behind the upright paddle (v in [bank_hw .. bank_hw + 0.85])
    d_ped_u = np.abs(u) - (bank_hl * 0.68)
    d_ped_v = np.maximum(-bank_hw - v, v - (bank_hw + 0.90))
    d_ped_1x = np.maximum(d_ped_u, d_ped_v)
    d_all_1x = np.minimum(d_rim_1x, d_ped_1x)

    aa = 1.5 * ss
    alpha = np.clip((0.5 * aa - d_all_1x * S) / aa, 0.0, 1.0)
    face_m = np.clip((0.5 * aa - d_face_1x * S) / aa, 0.0, 1.0)
    rim_m = np.clip((0.5 * aa - d_rim_1x * S) / aa, 0.0, 1.0)

    # Pure uniform vivid luminous yellow (#FCE224) with clean 3D top gleam (ZERO mottling!)
    t_spec = np.clip(0.55 - 0.30 * (v / max(0.5, bank_hw)) - 0.12 * (u / max(0.5, bank_hl)), 0.0, 1.0)
    yellow_top = np.clip(np.array([252.0, 224.0, 32.0], dtype=np.float32)[None, None, :] * (0.94 + 0.08 * t_spec[..., None]) + t_spec[..., None] * np.array([10.0, 16.0, 42.0]), 0, 255)
    dark_trim = np.array([32.0, 24.0, 18.0], dtype=np.float32)[None, None, :]
    beige_ped = np.array([186.0, 148.0, 108.0], dtype=np.float32)[None, None, :]
    rgb = beige_ped * (1.0 - rim_m[..., None]) + dark_trim * rim_m[..., None]
    rgb = rgb * (1.0 - face_m[..., None]) + yellow_top * face_m[..., None]

    rgba_ss = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    out = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out[out[..., 3] == 0, :3] = 0
    return out


def render_rollover(raw_rgba: np.ndarray, tbl_crop: np.ndarray, w12: int, h12: int, cname: str, pad_1x: int = 0) -> np.ndarray:
    """Render recessed dark groove + 3D cylindrical trigger wire locked directly to the 8K track angle/centerline."""
    ss = 2
    W, H = w12 * ss, h12 * ss
    S = SCALE * ss
    h1, w1 = raw_rgba.shape[:2]
    w_eff, h_eff = w12 / SCALE, h12 / SCALE
    red_px = int(((raw_rgba[..., 3] > 0) & (raw_rgba[..., 0].astype(int) - raw_rgba[..., 1].astype(int) > 35)).sum())
    is_red = (red_px >= 2) or cname in ("a_roll110", "a_roll111", "a_roll112")
    has_bevel_underneath = cname in ("a_roll4", "a_roll5", "a_roll6", "a_roll7", "a_roll8", "a_roll110", "a_roll111", "a_roll112")

    # Fit exact 8K black slot track inside table_visible_12x (vertical groove near center, never horizontal shadow!)
    cx, cy = w_eff * 0.5, h_eff * 0.5
    ang = float(np.pi * 0.5)  # Default vertical
    rx_slot = 0.85
    hl_slot = h1 * 0.34
    if has_bevel_underneath and tbl_crop is not None and tbl_crop.shape[:2] == (h12, w12):
        lum_t = tbl_crop[..., :3].mean(axis=2)
        best_sc = -1e9
        best_fit = None
        max_dc_frac = 0.42 if pad_1x > 0 else 0.30
        for d_th in (58.0, 74.0, 90.0, 106.0):
            # Restrict search away from outer border corners & bright red neighboring levers
            dark_m = (lum_t < d_th)
            lbl, nc = label(dark_m)
            for k in range(1, nc + 1):
                cm = (lbl == k)
                sz = int(cm.sum())
                if sz < 280 or sz > 3800:
                    continue
                cx_t, cy_t, ang_t, u_len, v_len = pca_box_from_mask(cm)
                if np.sin(ang_t) < 0:
                    ang_t += np.pi
                # Track groove must be predominantly vertical (within 22 deg of pi/2) and elongated
                if abs(ang_t - np.pi * 0.5) > np.deg2rad(22.0):
                    continue
                if u_len < v_len * 1.45:
                    continue
                dc = np.hypot(cx_t - w12 * 0.5, cy_t - h12 * 0.5)
                if dc > w12 * max_dc_frac:
                    continue
                touches = int(cm[0, :].sum() + cm[-1, :].sum() + cm[:, 0].sum() + cm[:, -1].sum())
                sc = sz - dc * 35.0 - touches * 30.0
                if sc > best_sc:
                    best_sc = sc
                    best_fit = (cx_t / SCALE, cy_t / SCALE, ang_t, u_len / SCALE, v_len / SCALE)
        if best_fit is not None:
            cx, cy, ang, u_l, v_l = best_fit
            hl_slot = float(np.clip(0.42 * u_l, 2.5, h1 * 0.39))
            rx_slot = float(np.clip(0.36 * v_l, 0.65, 1.05))

    yy, xx = (np.mgrid[0:H, 0:W].astype(np.float32) + 0.5) / S
    dx, dy = xx - cx, yy - cy
    c, s = np.cos(ang), np.sin(ang)
    # u = along track major axis, v = across track minor axis
    u = dx * c + dy * s
    v = -dx * s + dy * c

    aa = 1.5 * ss
    half_len_seg = max(0.3, hl_slot - rx_slot)
    du = np.maximum(0.0, np.abs(u) - half_len_seg)
    d_cav = np.hypot(du, v) - rx_slot
    cav_m = np.clip((0.5 * aa - d_cav * S) / aa, 0.0, 1.0)

    if not has_bevel_underneath:
        # Upper gray metal rollovers (a_roll1..3) don't have strong 8K white bevels underneath: draw clean slim bezel + dark well
        rx_out = min(w1 * 0.36, 2.0)
        d_out = np.hypot(du, v) - rx_out
        alpha = np.clip((0.5 * aa - d_out * S) / aa, 0.0, 1.0)
        nx_b = np.clip(v / max(0.5, rx_out), -1.0, 1.0)
        bezel_col = np.array([168.0, 175.0, 188.0], dtype=np.float32)[None, None, :] * (0.72 + 0.28 * (1.0 - nx_b[..., None] ** 2))
        cav_col = np.array([16.0, 18.0, 24.0], dtype=np.float32)[None, None, :]
        rgb = bezel_col * (1.0 - cav_m[..., None]) + cav_col * cav_m[..., None]
    else:
        # Table ALREADY has tilted 8K white housing bezel! Render ONLY deep black interior cavity + upright trigger blade!
        alpha = cav_m
        rgb = np.full((H, W, 3), 14.0, dtype=np.float32)
        rgb[..., 2] = 20.0

    # Razor-straight cylindrical trigger wire/blade centered inside and angled to track
    hw_pin = 0.44
    du_pin = np.maximum(0.0, np.abs(u) - max(0.4, hl_slot * 0.72))
    d_pin = np.hypot(du_pin, v) - hw_pin
    pin_m = np.clip((0.5 * aa - d_pin * S) / aa, 0.0, 1.0)
    alpha = np.maximum(alpha, pin_m)

    nx_p = np.clip(v / hw_pin, -1.0, 1.0)
    nz_p = np.sqrt(np.clip(1.0 - nx_p * nx_p, 0.0, 1.0))
    spec = np.clip(-0.35 * nx_p + 0.85 * nz_p, 0.0, 1.0) ** 8.0
    base_pin = np.array([232.0, 30.0, 36.0], dtype=np.float32) if is_red else np.array([212.0, 218.0, 228.0], dtype=np.float32)
    pin_col = np.clip(base_pin[None, None, :] * (0.45 + 0.65 * nz_p[..., None]) + spec[..., None] * 65.0, 0, 255)
    rgb = rgb * (1.0 - pin_m[..., None]) + pin_col * pin_m[..., None]

    rgba_ss = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    out = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out[out[..., 3] == 0, :3] = 0
    return out


def _draw_wire_segment(yy, xx, x0, y0, x1, y1, r_1x):
    vx, vy = x1 - x0, y1 - y0
    denom = vx * vx + vy * vy + 1e-6
    t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / denom, 0.0, 1.0)
    cx, cy = x0 + t * vx, y0 + t * vy
    d = np.hypot(xx - cx, yy - cy)
    # Signed normal coordinate across cylinder [-1, 1] for metallic shading
    nx = np.clip(((xx - cx) * (-vy) + (yy - cy) * vx) / (np.hypot(vx, vy) * r_1x + 1e-6), -1.0, 1.0)
    return d - r_1x, nx


def render_flag_spinner(raw_rgba: np.ndarray, w12: int, h12: int, cname: str, rel_x: int, rel_y: int, fidx: int) -> np.ndarray:
    """Render precision 3D chrome wire hanger + 2.5D bevel enamel spinner plate + crisp 3x3 orange polka dots."""
    ss = 2
    W, H = w12 * ss, h12 * ss
    S = SCALE * ss

    m_all = raw_rgba[..., 3] > 0
    lum = raw_rgba[..., :3].astype(np.float32).mean(axis=2)
    m_plate = m_all & (lum > 140)
    org_px = int(((m_all) & (raw_rgba[..., 0].astype(int) - raw_rgba[..., 2].astype(int) > 35)).sum())

    yy, xx = (np.mgrid[0:H, 0:W].astype(np.float32) + 0.5) / S
    aa = 1.5 * ss

    # 1) Exact fixed 3D cylindrical wire mounting hanger in unified table coords (NO zigzag pixel legs!)
    if cname == "a_flag1":
        # Horizontal axle at y=108.5 across x=68.5..82.0 with vertical mounting arms
        segs = [
            (68.2, 108.5, 69.2, 115.6),
            (82.0, 108.5, 83.4, 115.6),
            (68.2, 108.5, 82.0, 108.5),
        ]
        axle_ang = 0.0
        skew_vec = (-0.18, 0.98)
    else:
        # Tilted diagonal spinner a_flag2 (+28.6 deg axle)
        segs = [
            (246.8, 132.8, 244.8, 135.8),
            (244.8, 135.8, 246.5, 138.8),
            (246.8, 132.8, 262.0, 141.6),
            (262.0, 141.6, 265.2, 148.2),
        ]
        axle_ang = np.deg2rad(28.8)
        skew_vec = (-0.42, 0.91)

    d_wire = np.full_like(xx, 1e6)
    nx_wire = np.zeros_like(xx)
    for (ax, ay, bx, by) in segs:
        ds, nxs = _draw_wire_segment(yy, xx, ax - rel_x, ay - rel_y, bx - rel_x, by - rel_y, 0.42)
        closer = ds < d_wire
        d_wire = np.where(closer, ds, d_wire)
        nx_wire = np.where(closer, nxs, nx_wire)

    w_mask = np.clip((0.5 * aa - d_wire * S) / aa, 0.0, 1.0)
    nz_w = np.sqrt(np.clip(1.0 - nx_wire * nx_wire, 0.0, 1.0))
    w_cyl = 0.42 + 0.58 * (0.35 * (-nx_wire) + 0.92 * nz_w)
    wire_col = np.clip(np.array([155.0, 162.0, 178.0], dtype=np.float32)[None, None, :] * w_cyl[..., None], 0, 255)

    # 2) Crisp 2.5D rotating ivory/silver enamel spinner plate
    p_mask = np.zeros_like(w_mask)
    plate_col = np.zeros((H, W, 3), dtype=np.float32)
    if np.sum(m_plate) >= 6:
        ys_p, xs_p = np.where(m_plate)
        cx, cy = float(xs_p.mean() + 0.5), float(ys_p.mean() + 0.5)
        e1x, e1y = float(np.cos(axle_ang)), float(np.sin(axle_ang))
        e2x, e2y = float(skew_vec[0]), float(skew_vec[1])
        det = e1x * e2y - e1y * e2x
        u_p = ((xs_p + 0.5 - cx) * e2y - (ys_p + 0.5 - cy) * e2x) / det
        v_p = (-(xs_p + 0.5 - cx) * e1y + (ys_p + 0.5 - cy) * e1x) / det
        hl = max(4.2, float(u_p.max() - u_p.min() + 0.7) * 0.46)
        hw = float(np.clip((v_p.max() - v_p.min() + 0.6) * 0.46, 0.65, 6.2))
        if fidx in (1, 5):
            hw = 0.68

        dx, dy = xx - cx, yy - cy
        u = (dx * e2y - dy * e2x) / det
        v = (-dx * e1y + dy * e1x) / det

        r_c = min(0.32, hw * 0.45)
        qu = np.abs(u) - max(0.1, hl - r_c)
        qv = np.abs(v) - max(0.05, hw - r_c)
        d_p = np.hypot(np.maximum(qu, 0.0), np.maximum(qv, 0.0)) + np.minimum(0.0, np.maximum(qu, qv)) - r_c
        p_mask = np.clip((0.5 * aa - d_p * S) / aa, 0.0, 1.0)

        # Smooth satin metallic ivory sheen + crisp dark bevel rim
        rim = np.exp(-((d_p * S + 0.6 * ss) ** 2) / (2.0 * (0.9 * ss) ** 2)) * 0.34
        sheen = 0.90 + 0.12 * np.clip(0.5 - 0.35 * (v / max(0.5, hw)) - 0.20 * (u / max(0.5, hl)), 0.0, 1.0)
        base_ivory = np.array([248.0, 245.0, 238.0], dtype=np.float32) if fidx not in (1, 5) else np.array([218.0, 224.0, 234.0], dtype=np.float32)
        plate_col = base_ivory[None, None, :] * sheen[..., None] * (1.0 - rim[..., None])

        # Clean 3x3 regular grid of crisp orange polka dots projected accurately in plate (u, v) plane!
        if org_px >= 6 and hw > 1.8:
            dot_ru = hl * 0.145
            dot_rv = hw * 0.165
            dot_sdf = np.full_like(u, 1e6)
            for gu in (-0.54, 0.0, 0.54):
                for gv in (-0.52, 0.0, 0.52):
                    de = (np.hypot((u - gu * hl) / dot_ru, (v - gv * hw) / dot_rv) - 1.0) * min(dot_ru, dot_rv) * S
                    dot_sdf = np.minimum(dot_sdf, de)
            dot_m = np.clip((0.5 * aa - dot_sdf) / aa, 0.0, 1.0) * p_mask
            dot_col = np.array([242.0, 92.0, 28.0], dtype=np.float32)[None, None, :] * (0.88 + 0.16 * sheen[..., None])
            plate_col = plate_col * (1.0 - dot_m[..., None]) + dot_col * dot_m[..., None]

    # Plate sits cleanly over rear wire axle segments (edge-on bars fuse seamlessly into axle)
    alpha = np.maximum(w_mask, p_mask)
    rgb = wire_col * (1.0 - p_mask[..., None]) + plate_col * p_mask[..., None]
    rgba_ss = np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), np.clip(alpha * 255.0, 0, 255).astype(np.uint8)])
    rgba_ss[rgba_ss[..., 3] == 0, :3] = 0
    out = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out[out[..., 3] == 0, :3] = 0
    return out


def main():
    with open(ASSETS / "sprites_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    tbl_12x = np.array(Image.open(OUT / "table_visible_12x.png").convert("RGBA"))
    tbl_12x_rgb = tbl_12x[..., :3].astype(np.float32)
    tbl_z_1x = np.load(ASSETS / "references" / "table_zmap.npy")

    # Track optional padding offsets per sprite frame in sprites_8k_manifest.json
    sprite_8k_meta = {}

    # 1) Flippers (a_flip1, a_flip2): unified pivot + 4x12px safety padding so ZERO tip/edge clipping!
    PAD_FLIP = 6
    for flip_name in ("a_flip1", "a_flip2"):
        comp = next(c for c in manifest["components"] if c["name"] == flip_name)
        fitted, lengths, r0s, r1s, pivots_rel = [], [], [], [], []
        for fr in comp["frames"]:
            raw_rgba = np.array(Image.open(ASSETS / fr["raw_file"]).convert("RGBA"))
            p0, r0, p1, r1 = extract_capsule_endpoints(raw_rgba[..., 3])
            p0_table = p0 + np.array([fr["rel_x"], fr["rel_y"]], dtype=np.float64)
            p1_table = p1 + np.array([fr["rel_x"], fr["rel_y"]], dtype=np.float64)
            fitted.append((fr, raw_rgba, p0_table, p1_table))
            pivots_rel.append(p0_table)
            lengths.append(np.linalg.norm(p1_table - p0_table))
            r0s.append(r0)
            r1s.append(r1)

        pivot_mean = np.median(pivots_rel, axis=0)
        len_med = float(np.median(lengths))
        r0_med = float(np.median(r0s))
        r1_med = float(np.median(r1s))
        angles_unw = np.unwrap([np.arctan2(p1_t[1] - p0_t[1], p1_t[0] - p0_t[0]) for _, _, p0_t, p1_t in fitted])
        ang_fit = np.polyval(np.polyfit(np.arange(len(angles_unw)), angles_unw, 1), np.arange(len(angles_unw)))

        strip = []
        for idx, (fr, raw_rgba, _, _) in enumerate(fitted):
            w_out = (fr["w"] + 2 * PAD_FLIP) * SCALE
            h_out = (fr["h"] + 2 * PAD_FLIP) * SCALE
            ang = ang_fit[idx]
            p0_local = pivot_mean - np.array([fr["rel_x"], fr["rel_y"]], dtype=np.float64)
            p1_local = p0_local + len_med * np.array([np.cos(ang), np.sin(ang)], dtype=np.float64)
            out_rgba = render_flipper_frame(w_out, h_out, PAD_FLIP, p0_local, r0_med, p1_local, r1_med)
            stem = Path(fr["raw_file"]).stem
            Image.fromarray(out_rgba, "RGBA").save(SPRITES_OUT / f"{stem}.png")
            z_raw = np.load(ASSETS / fr["raw_file"].replace(".png", "_z.npy"))
            np.save(SPRITES_OUT / f"{stem}_z.npy", upscale_zmap(z_raw, fr["w"] * SCALE, fr["h"] * SCALE, PAD_FLIP * SCALE))
            sprite_8k_meta[stem] = {
                "rel_x_12x": (fr["rel_x"] - PAD_FLIP) * SCALE,
                "rel_y_12x": (fr["rel_y"] - PAD_FLIP) * SCALE,
                "w_12x": w_out,
                "h_12x": h_out,
            }
            if idx in (0, 3, 7):
                bg = Image.new("RGBA", (720, 560), (42, 46, 58, 255))
                im = Image.fromarray(out_rgba, "RGBA")
                bg.paste(im, ((720 - w_out) // 2, (560 - h_out) // 2), im)
                strip.append(bg)
        qa_flip = Image.new("RGBA", (720 * len(strip), 560))
        for k, im in enumerate(strip):
            qa_flip.paste(im, (k * 720, 0))
        qa_flip.save(QA / f"{flip_name}_8k_check.png")
    print("Generated 16 8K flipper frames (padded, zero clipping).")

    # 2) Bumpers (a_bump1..7 x 8 frames = 56 frames)
    PAD_BUMP = 2
    bump_strip = []
    for comp in manifest["components"]:
        if comp["type"] != "TBumper":
            continue
        is_sat = comp["name"] in ("a_bump5", "a_bump6", "a_bump7")
        raw0 = np.array(Image.open(ASSETS / comp["frames"][0]["raw_file"]).convert("RGBA"))
        for idx, fr in enumerate(comp["frames"]):
            w_out = (fr["w"] + 2 * PAD_BUMP) * SCALE
            h_out = (fr["h"] + 2 * PAD_BUMP) * SCALE
            out_rgba = render_bumper_frame(w_out, h_out, PAD_BUMP, raw0[..., 3], is_sat, idx)
            stem = Path(fr["raw_file"]).stem
            z_raw = clean_zmap_jitter(np.load(ASSETS / fr["raw_file"].replace(".png", "_z.npy")), tbl_z_1x, fr["rel_x"], fr["rel_y"])
            out_rgba = apply_smooth_table_occlusion(out_rgba, z_raw, tbl_z_1x, fr["rel_x"], fr["rel_y"], PAD_BUMP)
            Image.fromarray(out_rgba, "RGBA").save(SPRITES_OUT / f"{stem}.png")
            np.save(SPRITES_OUT / f"{stem}_z.npy", upscale_zmap(z_raw, fr["w"] * SCALE, fr["h"] * SCALE, PAD_BUMP * SCALE))
            sprite_8k_meta[stem] = {
                "rel_x_12x": (fr["rel_x"] - PAD_BUMP) * SCALE,
                "rel_y_12x": (fr["rel_y"] - PAD_BUMP) * SCALE,
                "w_12x": w_out,
                "h_12x": h_out,
            }
            if comp["name"] in ("a_bump1", "a_bump5") and idx in (0, 1, 3, 5, 7):
                bg = Image.new("RGBA", (360, 360), (42, 46, 58, 255))
                im = Image.fromarray(out_rgba, "RGBA")
                bg.paste(im, ((360 - w_out) // 2, (360 - h_out) // 2), im)
                bump_strip.append(bg)
    qa_bump = Image.new("RGBA", (360 * 5, 360 * 2))
    for k, im in enumerate(bump_strip):
        qa_bump.paste(im, ((k % 5) * 360, (k // 5) * 360))
    qa_bump.save(QA / "bumpers_8k_check.png")
    print("Generated 56 8K bumper frames (clean rounded skirts).")

    # 3) Plunger (8 frames)
    plunger_comp = next(c for c in manifest["components"] if c["type"] == "TPlunger")
    for idx, fr in enumerate(plunger_comp["frames"]):
        raw_rgba = np.array(Image.open(ASSETS / fr["raw_file"]).convert("RGBA"))
        w12, h12 = fr["w"] * SCALE, fr["h"] * SCALE
        out_rgba = render_plunger_frame(w12, h12, raw_rgba, idx, fr["rel_x"], fr["rel_y"])
        stem = Path(fr["raw_file"]).stem
        z_raw = np.load(ASSETS / fr["raw_file"].replace(".png", "_z.npy"))
        out_rgba = apply_smooth_table_occlusion(out_rgba, z_raw, tbl_z_1x, fr["rel_x"], fr["rel_y"], ctype="TPlunger")
        Image.fromarray(out_rgba, "RGBA").save(SPRITES_OUT / f"{stem}.png")
        np.save(SPRITES_OUT / f"{stem}_z.npy", upscale_zmap(z_raw, w12, h12))
        sprite_8k_meta[stem] = {"rel_x_12x": fr["rel_x"] * SCALE, "rel_y_12x": fr["rel_y"] * SCALE, "w_12x": w12, "h_12x": h12}
    print("Generated 8 8K plunger frames.")

    # Exact tangent vector & 2.5D upright axis per 3-bank computed directly from bank centers
    popup_bank_params = {}
    bank_specs = [
        (("a_targ1", "a_targ2", "a_targ3"), (1.0, -0.15), 4.85, 1.15),
        (("a_targ4", "a_targ5", "a_targ6"), (-0.12, 0.99), 3.65, 1.72),
        (("a_targ7", "a_targ8", "a_targ9"), (-0.28, 0.96), 3.65, 1.72),
    ]
    for bank_names, e2_vec, hl_val, hw_val in bank_specs:
        pts_c = []
        for bn in bank_names:
            bc = next(c for c in manifest["components"] if c["name"] == bn)
            fr = bc["frames"][0]
            bra = np.array(Image.open(ASSETS / fr["raw_file"]).convert("RGBA"), dtype=np.float32)
            ysat = 0.5 * (bra[..., 0] + bra[..., 1]) - bra[..., 2]
            fm = (bra[..., 3] > 0) & (ysat > 90.0) & (bra[..., 1] > 140.0)
            ys, xs = np.where(fm if np.sum(fm) >= 3 else bra[..., 3] > 0)
            pts_c.append((fr["rel_x"] + xs.mean() + 0.5, fr["rel_y"] + ys.mean() + 0.5))
        bang = float(np.arctan2(pts_c[-1][1] - pts_c[0][1], pts_c[-1][0] - pts_c[0][0]))
        for bn in bank_names:
            popup_bank_params[bn] = (bang, e2_vec, hl_val, hw_val)

    # 4) Gates, Blocker, Kickbacks, Flags, Targets, Rollovers
    other_cnt = 0
    for comp in manifest["components"]:
        ctype = comp["type"]
        if ctype not in ("TFlagSpinner", "TPopupTarget", "TSoloTarget", "TGate", "TBlocker", "TKickback", "TRollover"):
            continue
        for fr in comp["frames"]:
            raw_rgba = np.array(Image.open(ASSETS / fr["raw_file"]).convert("RGBA"))
            w12, h12 = fr["w"] * SCALE, fr["h"] * SCALE
            pad_out_1x = 4 if (ctype == "TRollover" and comp["name"] == "a_roll110") else 0
            pad_out12 = pad_out_1x * SCALE
            w_out12, h_out12 = w12 + 2 * pad_out12, h12 + 2 * pad_out12
            if ctype == "TGate":
                out_rgba = render_gate_wire(w12, h12, raw_rgba)
            elif ctype == "TBlocker":
                out_rgba = render_blocker_post(w12, h12)
            elif ctype == "TKickback":
                out_rgba = render_kickback(w12, h12, raw_rgba, fr["frame_index"], fr["rel_y"])
            elif ctype == "TFlagSpinner":
                out_rgba = render_flag_spinner(raw_rgba, w12, h12, comp["name"], fr["rel_x"], fr["rel_y"], fr["frame_index"])
            elif ctype == "TPopupTarget":
                bang, be2, bhl, bhw = popup_bank_params[comp["name"]]
                out_rgba = render_popup_target(raw_rgba, w12, h12, bang, be2, bhl, bhw)
            elif ctype == "TSoloTarget":
                out_rgba = render_solo_target(raw_rgba, w12, h12)
            else:
                x12, y12 = (fr["rel_x"] - pad_out_1x) * SCALE, (fr["rel_y"] - pad_out_1x) * SCALE
                tc = tbl_12x_rgb[y12:y12 + h_out12, x12:x12 + w_out12] if (y12 >= 0 and x12 >= 0 and y12 + h_out12 <= tbl_12x_rgb.shape[0] and x12 + w_out12 <= tbl_12x_rgb.shape[1]) else None
                out_rgba = render_rollover(raw_rgba, tc, w_out12, h_out12, comp["name"], pad_1x=pad_out_1x)

            stem = Path(fr["raw_file"]).stem
            z_raw = np.load(ASSETS / fr["raw_file"].replace(".png", "_z.npy"))
            if ctype not in ("TKickback", "TPlunger"):
                z_raw = clean_zmap_jitter(z_raw, tbl_z_1x, fr["rel_x"], fr["rel_y"])
            if comp["name"] == "a_roll110":
                # Keep tilted black cavity + red trigger pin free of coarse 1x Z-step bite; clip strictly against 8K red lever
                from scipy.ndimage import binary_dilation
                x12, y12 = (fr["rel_x"] - pad_out_1x) * SCALE, (fr["rel_y"] - pad_out_1x) * SCALE
                tc_occ = tbl_12x_rgb[y12:y12 + h_out12, x12:x12 + w_out12]
                red_lev = binary_dilation((tc_occ[..., 0] - np.maximum(tc_occ[..., 1], tc_occ[..., 2])) > 26.0, iterations=3)
                vis_roll = 1.0 - np.clip(gaussian_filter(red_lev.astype(np.float32), sigma=1.2) * 1.1, 0.0, 1.0)
                out_rgba[..., 3] = np.clip(out_rgba[..., 3].astype(np.float32) * vis_roll, 0, 255).astype(np.uint8)
                out_rgba[out_rgba[..., 3] == 0, :3] = 0
            else:
                out_rgba = apply_smooth_table_occlusion(out_rgba, z_raw, tbl_z_1x, fr["rel_x"], fr["rel_y"], ctype=ctype)
            Image.fromarray(out_rgba, "RGBA").save(SPRITES_OUT / f"{stem}.png")
            np.save(SPRITES_OUT / f"{stem}_z.npy", upscale_zmap(z_raw, w12, h12, pad_out12))
            sprite_8k_meta[stem] = {
                "rel_x_12x": (fr["rel_x"] - pad_out_1x) * SCALE,
                "rel_y_12x": (fr["rel_y"] - pad_out_1x) * SCALE,
                "w_12x": w_out12,
                "h_12x": h_out12,
            }
            other_cnt += 1
    print(f"Generated {other_cnt} 8K gates/blocker/kickbacks/flags/targets/rollovers.")

    # Save 8K sprite coordinate metadata (merging padded lights metadata from step 05!)
    lights_meta_p = OUT / "lights_8k_meta.json"
    if lights_meta_p.exists():
        with open(lights_meta_p, "r", encoding="utf-8") as lmf:
            for k_l, v_l in json.load(lmf).items():
                sprite_8k_meta[k_l] = v_l
    for comp in manifest["components"]:
        for fr in comp["frames"]:
            stem = Path(fr["raw_file"]).stem
            if stem not in sprite_8k_meta:
                sprite_8k_meta[stem] = {
                    "rel_x_12x": fr["rel_x"] * SCALE,
                    "rel_y_12x": fr["rel_y"] * SCALE,
                    "w_12x": fr["w"] * SCALE,
                    "h_12x": fr["h"] * SCALE,
                }
    with open(OUT / "sprites_8k_meta.json", "w", encoding="utf-8") as mf:
        json.dump(sprite_8k_meta, mf, indent=2)

    # Assemble full resting 8K table preview
    rest_12x = tbl_12x.copy()
    for comp in manifest["components"]:
        if comp["type"] in ("TFlipperL", "TFlipperR", "TBumper", "TPlunger", "TFlagSpinner", "TPopupTarget", "TSoloTarget", "TGate", "TBlocker", "TKickback"):
            fr = comp["frames"][0]
            stem = Path(fr["raw_file"]).stem
            meta = sprite_8k_meta[stem]
            sp = np.array(Image.open(SPRITES_OUT / f"{stem}.png").convert("RGBA"), dtype=np.float32)
            x12, y12 = meta["rel_x_12x"], meta["rel_y_12x"]
            h12, w12 = sp.shape[:2]
            cy0, cy1 = max(0, y12), min(rest_12x.shape[0], y12 + h12)
            cx0, cx1 = max(0, x12), min(rest_12x.shape[1], x12 + w12)
            if cy1 > cy0 and cx1 > cx0:
                sy0, sy1 = cy0 - y12, cy1 - y12
                sx0, sx1 = cx0 - x12, cx1 - x12
                src = sp[sy0:sy1, sx0:sx1]
                dst = rest_12x[cy0:cy1, cx0:cx1].astype(np.float32)
                a = src[..., 3:4] / 255.0
                dst[..., :3] = dst[..., :3] * (1.0 - a) + src[..., :3] * a
                rest_12x[cy0:cy1, cx0:cx1] = np.clip(dst, 0, 255).astype(np.uint8)

    Image.fromarray(rest_12x, "RGBA").resize((1095, 1248), Image.Resampling.LANCZOS).save(QA / "table_8k_rest_assembled_3x.png")
    mech_crops = np.hstack([
        rest_12x[4050:4950, 1400:2300, :3],
        rest_12x[4050:4950, 2250:3150, :3],
        rest_12x[800:1700, 1750:2650, :3],
        rest_12x[4092:4992, 3480:4380, :3],
    ])
    Image.fromarray(mech_crops, "RGB").save(QA / "mechanics_8k_1to1_crops.png")
    print("Saved refined 8K mechanical previews!")


if __name__ == "__main__":
    main()
