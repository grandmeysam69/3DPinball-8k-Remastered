import json
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, label, binary_fill_holes
from scipy.optimize import minimize

ROOT = Path(r"c:\Users\Meysam\Desktop\3D-Pinball Last Try")
ASSETS = ROOT / "assets"
REF = ASSETS / "references"
OUT = ASSETS / "remaster_8k"
SPRITES_OUT = OUT / "sprites"
QA = ASSETS / "qa"
SPRITES_OUT.mkdir(parents=True, exist_ok=True)

SCALE = 12

# Exact shape classification across all 139 lights from PINBALL.DAT
CIRCLE_NAMES = {
    "lite1", "lite5", "lite6", "lite7", "lite8", "lite9", "lite10", "lite11", "lite12", "lite13",
    "lite16", "lite17", "lite18", "lite19", "lite20", "lite27", "lite28",
    "lite38", "lite39", "lite40", "lite58", "lite59", "lite60", "lite61", "lite62",
    "lite63", "lite64", "lite65", "lite66", "lite70", "lite71", "lite72",
    "lite101", "lite102", "lite103", "lite104", "lite105", "lite106",
    "lite107", "lite108", "lite109", "lite110",
    "lite169", "lite170", "lite171", "lite198", "lite199", "lite200", "a_roll9",
}
for i in range(44, 53):
    CIRCLE_NAMES.add(f"lite{i}")
for i in range(144, 153):
    CIRCLE_NAMES.add(f"lite{i}")
for i in range(154, 163):
    CIRCLE_NAMES.add(f"lite{i}")

TRIANGLE_NAMES = {
    "lite2", "lite3", "lite4", "lite25", "lite26", "lite29", "lite30",
    "lite54", "lite55", "lite56", "lite130",
    "lite185", "lite186", "lite187", "lite188", "lite189", "lite190", "lite191", "lite193", "lite194",
    "lite195", "lite196",
}

ARROW_NAMES = {f"lite{i}" for i in range(300, 323)}

BAR_NAMES = {
    "lite21", "lite22", "lite23", "lite24",
    "lite67", "lite68", "lite69",
    "lite131", "lite132", "lite133",
    "literoll179", "literoll180", "literoll181", "literoll182", "literoll183", "literoll184",
}

# 3D glass indicator domes mounted on white metallic pedestals (do not match pedestal shadow loops)
BULB_DOME_NAMES = {"lite5", "lite6", "lite7"}

# Lights whose 8K deck bezel shifted slightly right of 1x bbox on unwarped tiles: expand canvas symmetrically in 12x
LIGHT_PAD_1X = {"lite169": 4, "lite170": 4, "lite198": 4}


def upscale_zmap(z: np.ndarray, w12: int, h12: int) -> np.ndarray:
    return np.array(Image.fromarray(z.astype(np.int32), mode="I").resize((w12, h12), Image.Resampling.NEAREST), dtype=np.uint16)


def compute_smooth_z_visibility(raw_z: np.ndarray, tbl_z_1x: np.ndarray, rel_x: int, rel_y: int, w12: int, h12: int) -> np.ndarray:
    """Compute smooth 12x visibility mask for REAL occluders (rz - tz > 800), ignoring coplanar Z-rounding jitter."""
    h, w = raw_z.shape
    tz = tbl_z_1x[rel_y:rel_y + h, rel_x:rel_x + w].astype(np.int32)
    rz = raw_z.astype(np.int32)
    valid = rz < 0xFFFF
    # Ignore 16-bit depth quantization noise (< 800 units) on flush playfield lights!
    occ_raw = valid & ((rz - tz) > 800)
    if not np.any(occ_raw):
        return np.ones((h12, w12), dtype=np.float32)

    lbl, n_comp = label(occ_raw)
    occ_clean = np.zeros_like(occ_raw)
    for k in range(1, n_comp + 1):
        comp_mask = (lbl == k)
        if np.sum(comp_mask) >= 5:
            occ_clean |= comp_mask
    if not np.any(occ_clean):
        return np.ones((h12, w12), dtype=np.float32)

    vis_1x = ~occ_clean
    vis_1x = binary_fill_holes(vis_1x).astype(np.float32)
    vis_hi = np.array(
        Image.fromarray((vis_1x * 255).astype(np.uint8)).resize((w12, h12), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    vis_hi = gaussian_filter(vis_hi, sigma=4.8)
    return np.clip((vis_hi - 0.45) * 3.0 + 0.5, 0.0, 1.0)


def extract_lit_mask_and_color(raw_rgba: np.ndarray, bg_1x: np.ndarray):
    opaque = raw_rgba[..., 3] > 0
    diff = np.linalg.norm(raw_rgba[..., :3].astype(np.float32) - bg_1x, axis=2)
    lum_lit = raw_rgba[..., :3].astype(np.float32).mean(axis=2)
    lum_bg = bg_1x.mean(axis=2)
    lum_gain = np.maximum(0.0, lum_lit - lum_bg)

    lit_score = np.where(opaque, np.clip((diff - 18.0) / 42.0, 0.0, 1.0) * 0.65 + np.clip(lum_gain / 55.0, 0.0, 1.0) * 0.35, 0.0)
    lit_bin = opaque & ((diff > 24.0) | (lum_gain > 24.0))
    if np.sum(lit_bin) < 4:
        lit_bin = opaque & (lum_lit > 30.0)
    if np.sum(lit_bin) < 2:
        lit_bin = opaque

    cand = raw_rgba[..., :3][lit_bin].astype(np.float32)
    if len(cand):
        sat = cand.max(axis=1) - cand.min(axis=1)
        # Prefer rich saturated chromatic glass pixels so white-hot centers (e.g. lite316/318) retain magenta/cyan/orange tint!
        if np.sum(sat > 22.0) >= max(3, len(cand) // 8):
            sat_thresh = np.percentile(sat, 45.0)
            rich = cand[sat >= sat_thresh]
            # Among chromatic pixels, take brighter half so outer dark bezel shadows don't darken lit lamp hue
            r_order = np.argsort(rich.mean(axis=1))
            rich_hi = rich[r_order[len(r_order) // 2:]] if len(r_order) >= 4 else rich
            lit_color = np.median(rich_hi, axis=0)
            mean_c = lit_color.mean()
            lit_color = np.clip(mean_c + (lit_color - mean_c) * 1.32, 0, 255)
            if lit_color.min() > 195.0:
                lit_color = np.clip(lit_color - (lit_color.min() - 165.0) * 0.7, 0, 255)
        else:
            order = np.argsort(cand.mean(axis=1))
            top_cand = cand[order[len(order) // 2:]]
            lit_color = np.median(top_cand, axis=0)
            mean_c = lit_color.mean()
            lit_color = np.clip(mean_c + (lit_color - mean_c) * 1.28, 0, 255)
        if lit_color.max() < 125.0 and lit_color.max() > 1.0:
            lit_color = np.clip(lit_color * (125.0 / lit_color.max()), 0, 255)
    else:
        lit_color = np.array([255.0, 220.0, 90.0], dtype=np.float32)

    return lit_bin, lit_score, lit_color


def sdf_triangle(xx, yy, cx, cy, theta, tip_len, tail_len, half_base):
    c, s = np.cos(theta), np.sin(theta)
    dx = xx - cx
    dy = yy - cy
    u = dx * c + dy * s
    v = -dx * s + dy * c
    # 3 vertices in local (u, v): Tip=(tip_len, 0), BaseL=(-tail_len, -half_base), BaseR=(-tail_len, +half_base)
    # Signed distance to isosceles triangle (exact half-planes + corner cap)
    d_back = -tail_len - u
    # Slanted side edges: line from (tip_len, 0) to (-tail_len, half_base)
    len_tri = max(0.5, tip_len + tail_len)
    nx = half_base
    nu = len_tri
    norm_e = np.hypot(nx, nu)
    nx /= norm_e
    nu /= norm_e
    d_side = (u - tip_len) * nx + np.abs(v) * nu
    return np.maximum(d_back, d_side)


def sdf_arrow(xx, yy, cx, cy, theta, tip_len, neck_x, tail_len, head_hw, shaft_hw):
    c, s = np.cos(theta), np.sin(theta)
    dx = xx - cx
    dy = yy - cy
    u = dx * c + dy * s
    v = -dx * s + dy * c
    # Head triangle: tip at (tip_len, 0), back edge at neck_x with half-width head_hw
    d_head_back = neck_x - u
    hlen = max(0.5, tip_len - neck_x)
    nx = head_hw
    nu = hlen
    ne = np.hypot(nx, nu)
    d_head_side = (u - tip_len) * (nx / ne) + np.abs(v) * (nu / ne)
    d_head = np.maximum(d_head_back, d_head_side)
    # Shaft rectangle: u in [-tail_len, neck_x + 0.5], |v| <= shaft_hw
    d_shaft_u = np.maximum(-tail_len - u, u - (neck_x + 0.4))
    d_shaft_v = np.abs(v) - shaft_hw
    d_shaft = np.maximum(d_shaft_u, d_shaft_v)
    return np.minimum(d_head, d_shaft)


def sdf_box(xx, yy, cx, cy, theta, half_len, half_w):
    c, s = np.cos(theta), np.sin(theta)
    dx = xx - cx
    dy = yy - cy
    u = dx * c + dy * s
    v = -dx * s + dy * c
    return np.maximum(np.abs(u) - half_len, np.abs(v) - half_w)


def sdf_x(xx, yy, cx, cy, theta, arm_u, arm_v, arm_hw, spread):
    c, s = np.cos(theta), np.sin(theta)
    dx = xx - cx
    dy = yy - cy
    u = dx * c + dy * s
    v = -dx * s + dy * c
    cs, ss = np.cos(spread), np.sin(spread)
    d1 = np.abs(u * ss - v * cs) - arm_hw
    d2 = np.abs(u * ss + v * cs) - arm_hw
    d_box = np.maximum(np.abs(u) - arm_u, np.abs(v) - arm_v)
    return np.maximum(np.minimum(d1, d2), d_box)


def fit_x_params(lit_bin: np.ndarray, lit_score: np.ndarray):
    h, w = lit_bin.shape
    ss = 4
    target = np.array(
        Image.fromarray((np.clip(lit_score, 0, 1) * 255).astype(np.uint8)).resize((w * ss, h * ss), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32) / ss
    weights = np.where(lit_bin, np.maximum(0.2, lit_score), 0.0)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    tot = max(1e-3, weights.sum())
    cx0 = float((xs * weights).sum() / tot)
    cy0 = float((ys * weights).sum() / tot)

    def obj(p):
        cx, cy, th, au, av, hw, sp = p
        if au < 2.0 or av < 2.0 or hw < 0.7 or hw > 2.4 or sp < 0.4 or sp > 1.2:
            return 10.0
        d = sdf_x(xx, yy, cx, cy, th, au, av, hw, sp)
        m = np.clip(0.5 - d * 2.5, 0.0, 1.0)
        return float(np.mean((m - target) ** 2))

    res = minimize(obj, [cx0, cy0, 0.0, 4.6, 5.0, 1.35, np.deg2rad(42.0)], method="Nelder-Mead", options={"maxiter": 180})
    return res.x


def segment_8k_decal_mask(tbl_crop_pad_rgb: np.ndarray, lit_bin: np.ndarray, lit_score: np.ndarray, pad12: int, cname: str = ""):
    """Segment the 8K painted translucent insert window enclosed by its black bezel on dark OR bright purple decks."""
    from scipy.ndimage import binary_dilation
    th_p, tw_p = tbl_crop_pad_rgb.shape[:2]
    h1, w1 = lit_bin.shape
    th, tw = h1 * SCALE, w1 * SCALE
    wts = np.where(lit_bin, np.maximum(0.2, lit_score), 0.0)
    yy1, xx1 = np.mgrid[0:h1, 0:w1] + 0.5
    cx0 = float((xx1 * wts).sum() / max(1e-3, wts.sum()))
    cy0 = float((yy1 * wts).sum() / max(1e-3, wts.sum()))
    sy_c = int(np.clip(cy0 * SCALE + pad12, 0, th_p - 1))
    sx_c = int(np.clip(cx0 * SCALE + pad12, 0, tw_p - 1))

    lum = tbl_crop_pad_rgb.mean(axis=2)
    val = np.maximum(lum, tbl_crop_pad_rgb.max(axis=2) * 0.72)
    # Yellow/green-gold & pure red/green excess strictly isolate colored glass from purple deck, red levers & silver pedestals
    yg_exc = np.minimum(tbl_crop_pad_rgb[..., 0], tbl_crop_pad_rgb[..., 1]) - tbl_crop_pad_rgb[..., 2]
    red_exc = tbl_crop_pad_rgb[..., 0] - np.maximum(tbl_crop_pad_rgb[..., 1], tbl_crop_pad_rgb[..., 2])
    grn_exc = tbl_crop_pad_rgb[..., 1] - np.maximum(tbl_crop_pad_rgb[..., 0], tbl_crop_pad_rgb[..., 2])
    area_exp = float(lit_bin.sum()) * (SCALE * SCALE)
    best_mask = None
    best_sc = -1e9

    if cname in BULB_DOME_NAMES:
        # 3D bulbous domes on white pedestals: isolate ONLY the colored upper glass dome near lit centroid!
        if cname == "lite5":
            dome_raw = red_exc > 30.0
        elif cname == "lite6":
            dome_raw = grn_exc > 22.0
        else:
            dome_raw = yg_exc > 26.0
        comp, _ = label(binary_fill_holes(dome_raw))
        best_dc = 1e9
        for cid in range(1, comp.max() + 1):
            cm = (comp == cid)
            ca = float(cm.sum())
            if ca < 250 or ca > max(th_p, tw_p) ** 2 * 0.65:
                continue
            ys_m, xs_m = np.where(cm)
            dc = float(np.hypot(xs_m.mean() - sx_c, ys_m.mean() - sy_c))
            if dc < 24.0 and dc < best_dc:
                best_dc = dc
                best_mask = cm
        return best_mask

    cand_masks = []
    for th_val in (25.0, 31.0, 38.0, 46.0):
        cand_masks.append(val > th_val)
    for d_th in (45.0, 62.0, 78.0, 94.0):
        dark_wall = lum < d_th
        filled = binary_fill_holes(dark_wall)
        pocket = filled & (~dark_wall)
        cand_masks.append(pocket)
    for y_th in (25.0, 38.0, 52.0):
        cand_masks.append((yg_exc > y_th) & (lum > 45.0))
    for r_th in (32.0, 45.0):
        cand_masks.append((red_exc > r_th) & (lum > 35.0))
    for g_th in (22.0, 32.0):
        cand_masks.append(binary_fill_holes((grn_exc > g_th) & (lum > 18.0)))
    if cname == "a_roll9":
        from scipy.ndimage import binary_erosion
        m_a9 = binary_erosion(
            binary_fill_holes(binary_dilation((grn_exc > 14.0) & (lum > 14.0), iterations=4)),
            iterations=4,
        )
        comp_a9, _ = label(m_a9)
        cid_a9 = int(comp_a9[sy_c, sx_c])
        if cid_a9 == 0:
            patch_a9 = comp_a9[max(0, sy_c - 24):sy_c + 25, max(0, sx_c - 24):sx_c + 25]
            vals_a9 = patch_a9[patch_a9 > 0]
            if len(vals_a9):
                cid_a9 = int(np.bincount(vals_a9).argmax())
        if cid_a9 > 0:
            return comp_a9 == cid_a9

    search_rad = 44 if cname in LIGHT_PAD_1X else 22
    max_dc_frac = 0.48 if cname in LIGHT_PAD_1X else 0.34
    for m in cand_masks:
        comp, _ = label(m)
        cid = int(comp[sy_c, sx_c])
        if cid == 0:
            # Search wider radius so shifted sockets like lite169 / lite198 are still found!
            patch = comp[max(0, sy_c - search_rad):sy_c + search_rad + 1, max(0, sx_c - search_rad):sx_c + search_rad + 1]
            vals = patch[patch > 0]
            if len(vals):
                cid = int(np.bincount(vals).argmax())
        if cid == 0:
            continue
        cm = (comp == cid)
        ca = float(cm.sum())
        touches = int(cm[0, :].sum() + cm[-1, :].sum() + cm[:, 0].sum() + cm[:, -1].sum())
        if touches > max(th_p, tw_p) * 0.28:
            continue
        if not (0.24 * area_exp <= ca <= 1.42 * area_exp):
            continue
        ys_m, xs_m = np.where(cm)
        dist_c = float(np.hypot(xs_m.mean() - sx_c, ys_m.mean() - sy_c))
        if dist_c > max(th, tw) * max_dc_frac:
            continue
        # Guard against elongated partial-crescent pockets on circular pads like a_roll9
        r_ratio = float(max(np.std(xs_m), np.std(ys_m)) / max(1e-3, min(np.std(xs_m), np.std(ys_m))))
        shell = binary_dilation(cm, iterations=5) & (~binary_dilation(cm, iterations=1))
        rim_darkness = float(lum[shell].mean()) if np.any(shell) else 80.0
        sc = -abs(ca - 0.72 * area_exp) - touches * 40.0 - rim_darkness * 26.0 - dist_c * 14.0 - max(0.0, r_ratio - 1.45) * 900.0
        if sc > best_sc:
            best_sc = sc
            best_mask = cm

    if best_mask is None:
        return None
    # Return full padded mask coordinates plus origin shift via (best_mask, pad12)
    return best_mask


def fit_circle_params(lit_bin: np.ndarray, lit_score: np.ndarray, tbl_crop_pad_rgb: np.ndarray, pad12: int, w: int, h: int, cname: str = ""):
    decal = segment_8k_decal_mask(tbl_crop_pad_rgb, lit_bin, lit_score, pad12, cname=cname)
    if decal is not None and decal.sum() >= 120:
        ys, xs = np.where(decal)
        cx = float((xs.mean() - pad12 + 0.5) / SCALE)
        cy = float((ys.mean() - pad12 + 0.5) / SCALE)
        vx = float(np.var((xs + 0.5) / SCALE))
        vy = float(np.var((ys + 0.5) / SCALE))
        scale_r = 0.98 if cname in BULB_DOME_NAMES else (0.92 if cname == "a_roll9" else 0.96)
        pad_1x = LIGHT_PAD_1X.get(cname, 0)
        rx = float(np.clip(2.0 * np.sqrt(max(0.2, vx)) * scale_r, 1.4, max(2.0, min(cx + pad_1x + 0.15, w + pad_1x + 0.15 - cx))))
        ry = float(np.clip(2.0 * np.sqrt(max(0.2, vy)) * scale_r, 1.4, max(2.0, min(cy + pad_1x + 0.15, h + pad_1x + 0.15 - cy))))
        return cx, cy, rx, ry

    weights = np.where(lit_bin, np.maximum(0.2, lit_score), 0.0)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    tot = weights.sum()
    if tot < 1e-3:
        return w * 0.5, h * 0.5, min(w, h) * 0.34, min(w, h) * 0.32
    cx = float((xs * weights).sum() / tot)
    cy = float((ys * weights).sum() / tot)
    vx = float(((xs - cx) ** 2 * weights).sum() / tot)
    vy = float(((ys - cy) ** 2 * weights).sum() / tot)
    rx = float(np.clip(2.0 * np.sqrt(max(0.2, vx)) * 0.86, 1.6, max(2.0, min(cx - 0.35, w - 0.35 - cx))))
    ry = float(np.clip(2.0 * np.sqrt(max(0.2, vy)) * 0.86, 1.6, max(2.0, min(cy - 0.35, h - 0.35 - cy))))
    return cx, cy, rx, ry


def fit_triangle_params(lit_bin: np.ndarray, lit_score: np.ndarray, tbl_crop_pad_rgb: np.ndarray, pad12: int):
    h, w = lit_bin.shape
    ss = 4
    decal_pad = segment_8k_decal_mask(tbl_crop_pad_rgb, lit_bin, lit_score, pad12)
    decal = decal_pad[pad12:pad12 + h * SCALE, pad12:pad12 + w * SCALE] if decal_pad is not None else None
    if decal is not None and decal.sum() >= 120:
        # Fit SDF triangle directly onto exact 8K black-bezel decal window (shrunk slightly inside black border!)
        target = np.array(
            Image.fromarray((decal.astype(np.uint8) * 255)).resize((w * ss, h * ss), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        ys_d, xs_d = np.where(decal)
        cx0 = float((xs_d.mean() + 0.5) / SCALE)
        cy0 = float((ys_d.mean() + 0.5) / SCALE)
        r_est = float(np.sqrt(decal.sum() / (SCALE * SCALE * np.pi)))
        shrink = 0.96
    else:
        target = np.array(
            Image.fromarray((np.clip(lit_score, 0, 1) * 255).astype(np.uint8)).resize((w * ss, h * ss), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        weights = np.where(lit_bin, np.maximum(0.2, lit_score), 0.0)
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
        tot = max(1e-3, weights.sum())
        cx0 = float((xs * weights).sum() / tot)
        cy0 = float((ys * weights).sum() / tot)
        r_est = float(np.sqrt(lit_bin.sum() / np.pi)) * 0.88
        shrink = 0.88

    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32) / ss
    best_p = [cx0, cy0, 0.0, r_est * 1.35, r_est * 0.95, r_est * 1.1]
    best_loss = 1e9
    tri_presets = [
        (r_est * 1.35, r_est * 0.95, r_est * 1.10),
        (r_est * 1.75, r_est * 1.10, r_est * 0.80),
        (r_est * 1.05, r_est * 0.80, r_est * 1.35),
    ]
    for ang in np.linspace(-np.pi, np.pi, 48, endpoint=False):
        for tp, tl, hb in tri_presets:
            d = sdf_triangle(xx, yy, cx0, cy0, ang, tp, tl, hb)
            m = np.clip(0.5 - d * 2.5, 0.0, 1.0)
            loss = float(np.mean((m - target) ** 2))
            if loss < best_loss:
                best_loss = loss
                best_p = [cx0, cy0, ang, tp, tl, hb]

    def obj(p):
        cx, cy, ang, tip_l, tail_l, hb = p
        if tip_l < 1.0 or tail_l < 0.8 or hb < 0.8:
            return 10.0
        d = sdf_triangle(xx, yy, cx, cy, ang, tip_l, tail_l, hb)
        m = np.clip(0.5 - d * 2.5, 0.0, 1.0)
        return float(np.mean((m - target) ** 2))

    res = minimize(obj, best_p, method="Nelder-Mead", options={"maxiter": 260, "xatol": 0.02, "fatol": 1e-4})
    cx, cy, ang, tip_l, tail_l, hb = res.x
    return np.array([cx, cy, ang, tip_l * shrink, tail_l * shrink, hb * shrink], dtype=np.float64)


def fit_arrow_params(lit_bin: np.ndarray, lit_score: np.ndarray):
    h, w = lit_bin.shape
    ss = 4
    target = np.array(
        Image.fromarray((np.clip(lit_score, 0, 1) * 255).astype(np.uint8)).resize((w * ss, h * ss), Image.Resampling.BICUBIC),
        dtype=np.float32,
    ) / 255.0
    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32) / ss
    weights = np.where(lit_bin, np.maximum(0.2, lit_score), 0.0)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64) + 0.5
    tot = max(1e-3, weights.sum())
    cx0 = float((xs * weights).sum() / tot)
    cy0 = float((ys * weights).sum() / tot)
    diag = float(np.hypot(w, h)) * 0.34
    min_dim = float(min(w, h))

    presets = [
        (diag * 1.15, -diag * 0.05, diag * 0.95, min(diag * 0.85, min_dim * 0.48), diag * 0.34),
        (max(w, h) * 0.44, -min_dim * 0.04, max(w, h) * 0.40, min_dim * 0.44, min_dim * 0.21),
        (diag * 1.22, 0.0, diag * 1.05, min(diag * 0.72, min_dim * 0.45), diag * 0.25),
    ]

    best_p = [cx0, cy0, 0.0, *presets[0]]
    best_loss = 1e9
    for ang in np.linspace(-np.pi, np.pi, 72, endpoint=False):
        perp_max = 0.49 * (abs(np.sin(ang)) * w + abs(np.cos(ang)) * h)
        for tip_i, neck_i, tail_i, hw_i, sw_i in presets:
            hw_c = min(hw_i, perp_max)
            sw_c = min(sw_i, hw_c * 0.55)
            d = sdf_arrow(xx, yy, cx0, cy0, ang, tip_i, neck_i, tail_i, hw_c, sw_c)
            m = np.clip(0.5 - d * 2.5, 0.0, 1.0)
            loss = float(np.mean((m - target) ** 2))
            if loss < best_loss:
                best_loss = loss
                best_p = [cx0, cy0, ang, tip_i, neck_i, tail_i, hw_c, sw_c]

    def obj(p):
        cx, cy, ang, tip_x, neck_x, tail_l, head_hw, shaft_hw = p
        perp_max = 0.50 * (abs(np.sin(ang)) * w + abs(np.cos(ang)) * h)
        if (
            abs(cx - cx0) > 1.8 or abs(cy - cy0) > 1.8
            or tip_x - neck_x < 1.8 or tail_l + neck_x < 1.2
            or head_hw < shaft_hw * 1.38 or shaft_hw < 0.85 or head_hw > min(5.6, perp_max + 0.35)
        ):
            return 10.0
        d = sdf_arrow(xx, yy, cx, cy, ang, tip_x, neck_x, tail_l, head_hw, shaft_hw)
        m = np.clip(0.5 - d * 2.5, 0.0, 1.0)
        return float(np.mean((m - target) ** 2))

    res = minimize(obj, best_p, method="Nelder-Mead", options={"maxiter": 220, "xatol": 0.02, "fatol": 1e-4})
    return res.x


def fit_bar_params(lit_bin: np.ndarray, lit_score: np.ndarray, tbl_crop_pad_rgb: np.ndarray, pad12: int):
    h, w = lit_bin.shape
    ss = 4
    decal_pad = segment_8k_decal_mask(tbl_crop_pad_rgb, lit_bin, lit_score, pad12)
    decal = decal_pad[pad12:pad12 + h * SCALE, pad12:pad12 + w * SCALE] if decal_pad is not None else None
    if decal is not None and decal.sum() >= 120:
        target = np.array(
            Image.fromarray((decal.astype(np.uint8) * 255)).resize((w * ss, h * ss), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        ys, xs = np.where(decal)
        pts = np.stack([(xs + 0.5) / SCALE, (ys + 0.5) / SCALE], axis=1)
        shrink = 0.96
    else:
        target = np.array(
            Image.fromarray((np.clip(lit_score, 0, 1) * 255).astype(np.uint8)).resize((w * ss, h * ss), Image.Resampling.BICUBIC),
            dtype=np.float32,
        ) / 255.0
        ys, xs = np.where(lit_bin)
        pts = np.stack([xs + 0.5, ys + 0.5], axis=1)
        shrink = 0.88

    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32) / ss
    cx0, cy0 = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - np.array([cx0, cy0]))
    ang0 = float(np.arctan2(vt[0, 1], vt[0, 0]))
    proj_u = (pts - np.array([cx0, cy0])) @ vt[0]
    proj_v = (pts - np.array([cx0, cy0])) @ vt[1]
    hl0 = max(1.4, float(proj_u.max() - proj_u.min()) * 0.48)
    hw0 = max(0.9, float(proj_v.max() - proj_v.min()) * 0.46)

    def obj(p):
        cx, cy, ang, hl, hw = p
        if hl < 1.0 or hw < 0.7:
            return 10.0
        d = sdf_box(xx, yy, cx, cy, ang, hl, hw)
        m = np.clip(0.5 - d * 2.5, 0.0, 1.0)
        return float(np.mean((m - target) ** 2))

    res = minimize(obj, [cx0, cy0, ang0, hl0, hw0], method="Nelder-Mead", options={"maxiter": 140})
    cx, cy, ang, hl, hw = res.x
    return np.array([cx, cy, ang, hl * shrink, hw * shrink], dtype=np.float64)


def render_rebound_flash_8k(cname: str, tbl_crop: np.ndarray, raw_rgba: np.ndarray, w12: int, h12: int) -> np.ndarray:
    """Render razor-crisp 8K glowing elastic rebound arc anchored directly to the 8K rubber rail (ZERO 1x blobs!)."""
    from scipy.ndimage import binary_dilation
    tc = tbl_crop.astype(np.float32)
    red_exc = tc[..., 0] - np.maximum(tc[..., 1], tc[..., 2])
    m_red8k = (red_exc > 40.0) & (tc[..., 0] > 95.0)
    if cname == "v_rebo3":
        # Keep strictly on the left concave face above bottom screw & right V-corner
        m_red8k[int(h12 * 0.78):, :] = False
    elif cname == "v_rebo4":
        # Exclude lower-left ramp border shadow sliver below y > 0.85*h12
        m_red8k[int(h12 * 0.85):, :] = False

    raw_m = (raw_rgba[..., 3] > 0) & (raw_rgba[..., :3].max(axis=2) > 95)
    if np.sum(raw_m) < 4:
        raw_m = raw_rgba[..., 3] > 0
    raw_12x = np.array(
        Image.fromarray((raw_m.astype(np.uint8) * 255)).resize((w12, h12), Image.Resampling.BILINEAR)
    ) > 80
    gate = binary_dilation(raw_12x, iterations=54)
    m_cand = m_red8k & gate
    if np.sum(m_cand) < 80:
        m_cand = m_red8k

    lbl, nc = label(m_cand)
    if nc > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        m_rail = (lbl == int(np.argmax(counts)))
    else:
        m_rail = raw_12x

    ys_r, xs_r = np.where(m_rail)
    pts_rail = np.stack([xs_r.astype(np.float64), ys_r.astype(np.float64)], axis=1)
    ys_raw, xs_raw = np.where(raw_12x)
    pts_raw = np.stack([xs_raw.astype(np.float64), ys_raw.astype(np.float64)], axis=1)

    origin = pts_rail.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_rail - origin)
    u_ax = vt[0]
    v_ax = vt[1]
    # Enforce exact outward ball-alley bow normal per table wall!
    if cname == "v_rebo1" and v_ax[0] < 0.0:
        v_ax = -v_ax
    elif cname in ("v_rebo2", "v_rebo3") and v_ax[0] > 0.0:
        v_ax = -v_ax
    elif cname == "v_rebo4" and v_ax[1] > 0.0:
        v_ax = -v_ax

    u_rail = (pts_rail - origin) @ u_ax
    v_rail = (pts_rail - origin) @ v_ax
    u_raw = (pts_raw - origin) @ u_ax if len(pts_raw) > 0 else u_rail

    u_min_r, u_max_r = float(np.percentile(u_rail, 1.5)), float(np.percentile(u_rail, 98.5))
    if cname in ("v_rebo1", "v_rebo2"):
        # Clean symmetric span centered along diagonal slingshot rubber inside alley
        u0 = max(u_min_r + 14.0, float(np.percentile(u_raw, 4.0)))
        u1 = min(u_max_r - 14.0, float(np.percentile(u_raw, 96.0)))
    elif cname == "v_rebo3":
        u0 = max(u_min_r + 10.0, float(np.percentile(u_raw, 3.0)))
        u1 = min(u_max_r - 8.0, float(np.percentile(u_raw, 94.0)))
    else:
        u0 = max(u_min_r + 12.0, float(np.percentile(u_raw, 3.0)))
        u1 = min(u_max_r - 16.0, float(np.percentile(u_raw, 95.0)))
    if u1 - u0 < 40.0:
        u0, u1 = u_min_r, u_max_r

    span_mask = (u_rail >= u0 - 12.0) & (u_rail <= u1 + 12.0)
    if np.sum(span_mask) >= 30:
        poly = np.polyfit(u_rail[span_mask], v_rail[span_mask], 2 if cname == "v_rebo4" else 1)
    else:
        poly = np.polyfit(u_rail, v_rail, 1)

    bow_amp = 26.0 if cname in ("v_rebo1", "v_rebo2") else (15.5 if cname == "v_rebo3" else 13.0)
    ss = 2
    W, H = w12 * ss, h12 * ss
    ts = np.linspace(0.0, 1.0, 96)
    us = u0 + ts * (u1 - u0)
    vs_rest = np.polyval(poly, us)
    margin = 16.0
    pts_curve = []
    for u_k, vr_k, t_k in zip(us, vs_rest, ts):
        b_k = bow_amp * (np.sin(np.pi * t_k) ** 1.1)
        p_k = origin + u_k * u_ax + (vr_k + b_k) * v_ax
        p_k[0] = np.clip(p_k[0], margin, w12 - margin)
        p_k[1] = np.clip(p_k[1], margin, h12 - margin)
        pts_curve.append(p_k * ss)
    pts_curve = np.array(pts_curve, dtype=np.float32)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    min_d2 = np.full((H, W), 1e12, dtype=np.float32)
    best_t = np.zeros((H, W), dtype=np.float32)
    for k in range(len(pts_curve) - 1):
        ax, ay = pts_curve[k]
        bx, by = pts_curve[k + 1]
        vx, vy = bx - ax, by - ay
        denom = vx * vx + vy * vy + 1e-6
        proj = np.clip(((xx - ax) * vx + (yy - ay) * vy) / denom, 0.0, 1.0)
        dx = xx - (ax + proj * vx)
        dy = yy - (ay + proj * vy)
        d2 = dx * dx + dy * dy
        closer = d2 < min_d2
        min_d2 = np.where(closer, d2, min_d2)
        best_t = np.where(closer, (k + proj) / float(len(pts_curve) - 1), best_t)

    # For slingshots (v_rebo1/2), also add a crisp diagonal energy kick spur toward interior rubber frame
    if cname in ("v_rebo1", "v_rebo2"):
        u_mid = 0.5 * (u0 + u1)
        vr_mid = float(np.polyval(poly, u_mid))
        p_arc_mid = (origin + u_mid * u_ax + (vr_mid + bow_amp) * v_ax) * ss
        p_spur_tip = (origin + (u_mid + 12.0 * (u1 - u0) / abs(u1 - u0)) * u_ax + (vr_mid - 46.0) * v_ax) * ss
        p_spur_tip[0] = np.clip(p_spur_tip[0], margin * ss, (w12 - margin) * ss)
        p_spur_tip[1] = np.clip(p_spur_tip[1], margin * ss, (h12 - margin) * ss)
        sx, sy = p_spur_tip - p_arc_mid
        s_den = float(sx * sx + sy * sy + 1e-6)
        sp_proj = np.clip(((xx - p_arc_mid[0]) * sx + (yy - p_arc_mid[1]) * sy) / s_den, 0.0, 1.0)
        sd2 = (xx - (p_arc_mid[0] + sp_proj * sx)) ** 2 + (yy - (p_arc_mid[1] + sp_proj * sy)) ** 2
        spur_taper = np.clip(1.0 - sp_proj * 0.55, 0.35, 1.0)
        closer_s = sd2 < min_d2
        min_d2 = np.where(closer_s, sd2, min_d2)
        best_t = np.where(closer_s, 0.5 * spur_taper, best_t)

    d = np.sqrt(min_d2) / float(ss)
    end_taper = np.clip(np.sin(np.pi * best_t), 0.0, 1.0) ** 0.30
    # Bold high-intensity 8K shockwave energy band (clearly visible even at 1200x832 during 100ms hit flash)
    r_core = 9.5 * (0.45 + 0.55 * end_taper)
    r_sheath = 19.5 * (0.50 + 0.50 * end_taper)
    core = np.clip((r_core + 2.0 - d) / 4.0, 0.0, 1.0)
    sheath = np.clip((r_sheath + 2.8 - d) / 5.6, 0.0, 1.0)
    halo = np.exp(-((np.maximum(0.0, d - r_sheath * 0.55)) ** 2) / (2.0 * 14.0 ** 2)) * 0.85 * (0.35 + 0.65 * end_taper)

    core_col = np.array([255.0, 252.0, 240.0], dtype=np.float32)[None, None, :]
    mid_col = np.array([255.0, 44.0, 24.0], dtype=np.float32)[None, None, :]
    halo_col = np.array([255.0, 24.0, 14.0], dtype=np.float32)[None, None, :]

    alpha_ss = np.clip(np.maximum(sheath, halo) * np.maximum(end_taper, 0.22), 0.0, 1.0)
    rgb_ss = halo_col * (1.0 - sheath[..., None]) + mid_col * sheath[..., None]
    rgb_ss = rgb_ss * (1.0 - core[..., None]) + core_col * core[..., None]

    # Guard inward boundary ONLY against bleed far inside purple ramp of v_rebo4 (let slingshots & v_rebo3 shine bold!)
    if cname == "v_rebo4":
        u_px = ((xx / ss) - origin[0]) * u_ax[0] + ((yy / ss) - origin[1]) * u_ax[1]
        v_px = ((xx / ss) - origin[0]) * v_ax[0] + ((yy / ss) - origin[1]) * v_ax[1]
        v_rail_px = np.polyval(poly, u_px)
        out_guard = np.clip((v_px - (v_rail_px - 3.5)) / 6.0, 0.0, 1.0)
        alpha_ss *= out_guard

    bp = 6
    edge_fade = np.ones((H, W), dtype=np.float32)
    edge_fade[:bp, :] *= np.linspace(0.0, 1.0, bp)[:, None]
    edge_fade[-bp:, :] *= np.linspace(1.0, 0.0, bp)[:, None]
    edge_fade[:, :bp] *= np.linspace(0.0, 1.0, bp)[None, :]
    edge_fade[:, -bp:] *= np.linspace(1.0, 0.0, bp)[None, :]
    alpha_ss *= edge_fade

    rgba_ss = np.dstack([np.clip(rgb_ss, 0, 255).astype(np.uint8), np.clip(alpha_ss * 255.0, 0, 255).astype(np.uint8)])
    out_rgba = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w12, h12), Image.Resampling.LANCZOS))
    out_rgba[out_rgba[..., 3] == 0, :3] = 0
    return out_rgba


def render_vector_light_sprite(
    cname: str,
    tbl_12x_rgb: np.ndarray,
    tbl_off_1x_rgb: np.ndarray,
    tbl_z_1x: np.ndarray,
    raw_rgba: np.ndarray,
    raw_z: np.ndarray,
    rel_x: int,
    rel_y: int,
):
    h, w = raw_rgba.shape[:2]
    pad_out_1x = LIGHT_PAD_1X.get(cname, 0)
    pad_out12 = pad_out_1x * SCALE
    w_out12, h_out12 = w * SCALE + 2 * pad_out12, h * SCALE + 2 * pad_out12
    w12, h12 = w * SCALE, h * SCALE
    x12, y12 = rel_x * SCALE, rel_y * SCALE

    th, tw = tbl_12x_rgb.shape[:2]
    tbl_crop = np.zeros((h_out12, w_out12, 3), dtype=np.float32)
    cy0, cy1 = max(0, y12 - pad_out12), min(th, y12 + h12 + pad_out12)
    cx0, cx1 = max(0, x12 - pad_out12), min(tw, x12 + w12 + pad_out12)
    if cy1 > cy0 and cx1 > cx0:
        tbl_crop[cy0 - (y12 - pad_out12):cy1 - (y12 - pad_out12), cx0 - (x12 - pad_out12):cx1 - (x12 - pad_out12)] = tbl_12x_rgb[cy0:cy1, cx0:cx1]

    pad12 = max(24, pad_out12 + 12)
    tbl_crop_pad = np.zeros((h12 + 2 * pad12, w12 + 2 * pad12, 3), dtype=np.float32)
    py0, py1 = max(0, y12 - pad12), min(th, y12 + h12 + pad12)
    px0, px1 = max(0, x12 - pad12), min(tw, x12 + w12 + pad12)
    if py1 > py0 and px1 > px0:
        tbl_crop_pad[py0 - (y12 - pad12):py1 - (y12 - pad12), px0 - (x12 - pad12):px1 - (x12 - pad12)] = tbl_12x_rgb[py0:py1, px0:px1]

    bg_1x = np.zeros((h, w, 3), dtype=np.float32)
    by0, by1 = max(0, rel_y), min(tbl_off_1x_rgb.shape[0], rel_y + h)
    bx0, bx1 = max(0, rel_x), min(tbl_off_1x_rgb.shape[1], rel_x + w)
    if by1 > by0 and bx1 > bx0:
        bg_1x[by0 - rel_y:by1 - rel_y, bx0 - rel_x:bx1 - rel_x] = tbl_off_1x_rgb[by0:by1, bx0:bx1]

    lit_bin, lit_score, lit_color = extract_lit_mask_and_color(raw_rgba, bg_1x)

    # Smooth visibility mask from table_z (clips occluded portions behind ramps/walls cleanly!)
    vis_unpad = compute_smooth_z_visibility(raw_z, tbl_z_1x, rel_x, rel_y, w12, h12) if raw_z is not None else np.ones((h12, w12), dtype=np.float32)
    if pad_out12 > 0:
        vis_12x = np.ones((h_out12, w_out12), dtype=np.float32)
        vis_12x[pad_out12:pad_out12 + h12, pad_out12:pad_out12 + w12] = vis_unpad
    else:
        vis_12x = vis_unpad
    if cname in ("lite169", "lite170") and np.any(vis_12x < 0.99):
        from scipy.ndimage import binary_dilation
        red_lever = (tbl_crop[..., 0] - np.maximum(tbl_crop[..., 1], tbl_crop[..., 2])) > 26.0
        yg_glass = (np.minimum(tbl_crop[..., 0], tbl_crop[..., 1]) - tbl_crop[..., 2]) > 18.0
        near_occ = binary_dilation(vis_12x < 0.85, iterations=24)
        lever_mask = binary_dilation(red_lever, iterations=4) & (~yg_glass) & near_occ
        vis_12x = 1.0 - np.clip(gaussian_filter(lever_mask.astype(np.float32), sigma=1.4) * 1.15, 0.0, 1.0)
    if raw_z is not None:
        h0, w0 = raw_z.shape
        tz0 = tbl_z_1x[rel_y:rel_y + h0, rel_x:rel_x + w0].astype(np.int32)
        rz0 = raw_z.astype(np.int32)
        bh, bw = min(h0, tz0.shape[0]), min(w0, tz0.shape[1])
        rz_fixed = rz0.copy()
        jitter = (rz0[:bh, :bw] < 0xFFFF) & (rz0[:bh, :bw] > tz0[:bh, :bw]) & ((rz0[:bh, :bw] - tz0[:bh, :bw]) <= 800)
        rz_fixed[:bh, :bw] = np.where(jitter, tz0[:bh, :bw], rz0[:bh, :bw])
        z_unpad = upscale_zmap(rz_fixed.astype(np.uint16), w12, h12)
        if pad_out12 > 0:
            z_12x = np.full((h_out12, w_out12), 0xFFFF, dtype=np.uint16)
            z_12x[pad_out12:pad_out12 + h12, pad_out12:pad_out12 + w12] = z_unpad
        else:
            z_12x = z_unpad
    else:
        z_12x = np.zeros((h_out12, w_out12), dtype=np.uint16)

    # Special cases: Slingshot lightning (lite84/85) or TWall rebound flashes (v_rebo1..4)
    if cname in ("lite84", "lite85"):
        # Render native-8K razor-sharp branching electric lightning arcs + smooth glowing ruby slingshot rubber!
        tc = tbl_crop.astype(np.float32)
        lum_tc = tc.mean(axis=2)
        rg_tc = tc[..., 0] - tc[..., 1]

        # 1) Smooth red slingshot rubber frame strictly on native 8K tbl_crop (ZERO 1x stairsteps!)
        is_red = ((rg_tc > 48.0) & (tc[..., 0] > 90.0)).astype(np.float32)
        red_smooth = gaussian_filter(is_red, sigma=1.6)
        rubber_m = np.clip((red_smooth - 0.32) * 3.0, 0.0, 1.0)

        # Keep chrome Phillips screws clean & sharp (bright low-saturation pixels)
        is_screw = ((tc.min(axis=2) > 95.0) & ((tc.max(axis=2) - tc.min(axis=2)) < 48.0)).astype(np.float32)
        screw_excl = 1.0 - np.clip(gaussian_filter(is_screw, sigma=2.0) * 2.5, 0.0, 1.0)
        rubber_m *= screw_excl

        # 2) Seal closed red border + chrome screw heads so triangle interior cavity fills 100% airtight!
        closed_wall = (gaussian_filter(is_red, sigma=2.5) > 0.22) | (gaussian_filter(is_screw, sigma=2.5) > 0.22)
        solid_tri = binary_fill_holes(closed_wall)
        cavity = np.clip(gaussian_filter((solid_tri & (~closed_wall)).astype(np.float32), sigma=2.5) * 1.4, 0.0, 1.0)
        cavity *= screw_excl

        # 3) High-res 8K branched blue/cyan lightning filaments from tbl_crop!
        lum_bg = gaussian_filter(0.55 * tc[..., 2] + 0.45 * tc[..., 1], sigma=7.0)
        ridge = np.maximum(0.0, (0.55 * tc[..., 2] + 0.45 * tc[..., 1]) - lum_bg)
        ridge_spine = np.clip((ridge - 6.0) / 36.0, 0.0, 1.0) * cavity
        cyan_arc = np.clip((tc[..., 1] - 88.0) / 115.0, 0.0, 1.0) * cavity

        bolt_glow = gaussian_filter(np.maximum(cyan_arc, ridge_spine * 0.75), sigma=14.0) * cavity
        bolt_mid = gaussian_filter(np.maximum(cyan_arc * 0.85, ridge_spine), sigma=2.8) * cavity
        bolt_sharp = np.clip((cyan_arc * 0.50 + ridge_spine * 0.90) ** 1.35, 0.0, 1.0) * cavity

        # Electric violet plasma haze + sharp cyan arc + blazing white-hot filament core
        violet_col = np.array([118.0, 68.0, 255.0], dtype=np.float32)[None, None, :]
        cyan_col = np.array([48.0, 212.0, 255.0], dtype=np.float32)[None, None, :]
        core_col = np.array([250.0, 253.0, 255.0], dtype=np.float32)[None, None, :]
        ruby_col = np.array([255.0, 38.0, 38.0], dtype=np.float32)[None, None, :]

        # Composite layered glow cleanly in weighted premultiplied-like space so interior stays electric violet-dark except crisp bolts
        w_glow = bolt_glow * 0.42
        w_mid = np.clip(bolt_mid * 0.85, 0.0, 1.0)
        w_core = np.clip(bolt_sharp * 1.0, 0.0, 1.0)
        plasma_alpha = np.clip(w_glow + w_mid * (1.0 - w_glow) + w_core * 0.55, 0.0, 1.0)
        plasma_rgb = (
            violet_col * w_glow[..., None] * (1.0 - w_mid[..., None])
            + cyan_col * w_mid[..., None] * (1.0 - w_core[..., None])
            + core_col * w_core[..., None]
        ) / np.maximum(plasma_alpha[..., None], 1e-4)
        plasma_rgb = np.clip(plasma_rgb, 0.0, 255.0)
        rubber_alpha = np.clip(rubber_m * 0.72, 0.0, 1.0)

        total_alpha = np.maximum(plasma_alpha, rubber_alpha)
        illum = np.clip(plasma_rgb * (1.0 - rubber_m[..., None]) + ruby_col * rubber_m[..., None], 0.0, 255.0)
        alpha = np.clip(total_alpha * 255.0, 0, 255).astype(np.uint8)
        illum[alpha == 0] = 0
        return np.dstack([illum.astype(np.uint8), alpha]), z_12x

    if cname.startswith("v_rebo"):
        return render_rebound_flash_8k(cname, tbl_crop, raw_rgba, w12, h12), z_12x

    # Analytical vector SDF rendering at 2x supersampled 12x space!
    ss = 2
    W, H = w_out12 * ss, h_out12 * ss
    S = SCALE * ss
    yy, xx = (np.mgrid[0:H, 0:W].astype(np.float32) + 0.5) / S - pad_out_1x  # in 1x units!

    if cname in CIRCLE_NAMES:
        cx, cy, rx, ry = fit_circle_params(lit_bin, lit_score, tbl_crop_pad, pad12, w, h, cname=cname)
        # Circle/ellipse SDF in 1x pixel units (converted to ss pixels via * S)
        e = np.hypot((xx - cx) / rx, (yy - cy) / ry)
        sdf_px = (e - 1.0) * min(rx, ry) * S
        r_norm = np.clip(e, 0.0, 1.5)
        has_bezel = (cname not in BULB_DOME_NAMES)
    elif cname in TRIANGLE_NAMES:
        cx, cy, ang, tip_l, tail_l, hb = fit_triangle_params(lit_bin, lit_score, tbl_crop_pad, pad12)
        d_1x = sdf_triangle(xx, yy, cx, cy, ang, tip_l, tail_l, hb)
        # Subtle 0.14*1x smooth corner rounding
        sdf_px = d_1x * S
        r_norm = np.clip(1.0 + d_1x / max(1.0, min(tip_l, hb) * 0.65), 0.0, 1.5)
        has_bezel = True
    elif cname in ARROW_NAMES:
        cx, cy, ang, tip_x, neck_x, tail_l, head_hw, shaft_hw = fit_arrow_params(lit_bin, lit_score)
        d_1x = sdf_arrow(xx, yy, cx, cy, ang, tip_x, neck_x, tail_l, head_hw, shaft_hw)
        sdf_px = d_1x * S
        r_norm = np.clip(1.0 + d_1x / max(0.8, shaft_hw * 1.15), 0.0, 1.5)
        has_bezel = False
    elif cname in BAR_NAMES:
        cx, cy, ang, hl, hw = fit_bar_params(lit_bin, lit_score, tbl_crop_pad, pad12)
        d_1x = sdf_box(xx, yy, cx, cy, ang, hl, hw)
        sdf_px = d_1x * S
        r_norm = np.clip(1.0 + d_1x / max(0.8, hw), 0.0, 1.5)
        has_bezel = True
    elif cname == "lite77":
        # Fitted symmetric 'X' cross aligned to DAT lit centroid & angle (fixes offset vs table X decal!)
        cx, cy, th_x, au, av, hw_x, sp_x = fit_x_params(lit_bin, lit_score)
        d_1x = sdf_x(xx, yy, cx, cy, th_x, au, av, hw_x, sp_x)
        sdf_px = d_1x * S
        r_norm = np.clip(1.0 + d_1x / max(0.8, hw_x), 0.0, 1.5)
        has_bezel = False
    else:
        # Fallback smooth circle
        cx, cy, rx, ry = fit_circle_params(lit_bin, lit_score, tbl_crop_pad, pad12, w, h, cname=cname)
        e = np.hypot((xx - cx) / rx, (yy - cy) / ry)
        sdf_px = (e - 1.0) * min(rx, ry) * S
        r_norm = np.clip(e, 0.0, 1.5)
        has_bezel = True

    # Smooth translucent jewel / backlit LED lens shader!
    aa = 1.8 * ss
    shape_mask = np.clip((0.5 * aa - sdf_px) / aa, 0.0, 1.0)
    # Soft outer glow halo extending slightly past shape edge (clipped neatly inside box)
    bloom = np.exp(-(np.maximum(0.0, sdf_px) ** 2) / (2.0 * (2.6 * ss) ** 2)) * 0.42

    # Inner radial core hotspot (0 at rim -> 1 at center)
    inner_core = np.clip(1.0 - r_norm, 0.0, 1.0) ** 0.75
    core_white = np.array([255.0, 253.0, 242.0], dtype=np.float32)[None, None, :]

    # Crisp dark jewel bezel ring right at the edge (inside 0.88..1.05) for recessed sockets
    rim_dark = np.exp(-((sdf_px + 0.6 * ss) ** 2) / (2.0 * (0.9 * ss) ** 2)) * (0.48 if has_bezel else 0.15)

    # Clean backlit translucent jewel gradient without background table-art rings/scratches bleeding through arrows/shapes
    if cname in ARROW_NAMES or cname in TRIANGLE_NAMES or cname in BAR_NAMES or cname == "lite77":
        facet_mod = 1.0
    else:
        tbl_ss = np.array(Image.fromarray(tbl_crop.astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)
        facet_mod = np.clip(0.88 + 0.16 * (tbl_ss.mean(axis=2, keepdims=True) / 255.0), 0.86, 1.08)

    jewel_rgb = lit_color[None, None, :] * facet_mod * 1.25
    jewel_rgb = jewel_rgb * (1.0 - 0.55 * inner_core[..., None]) + core_white * (0.55 * inner_core[..., None])
    jewel_rgb *= (1.0 - rim_dark[..., None])

    # Outer bloom color
    bloom_rgb = lit_color[None, None, :] * 1.15
    final_rgb = jewel_rgb * shape_mask[..., None] + bloom_rgb * (1.0 - shape_mask[..., None])
    final_alpha = np.clip(np.maximum(shape_mask, bloom), 0.0, 1.0)

    # Softly fade outer 3px of box ONLY where bloom reaches image boundary (never cuts inner bezel!)
    edge_fade = np.ones((H, W), dtype=np.float32)
    bp = 4
    edge_fade[:bp, :] *= np.linspace(0.0, 1.0, bp)[:, None]
    edge_fade[-bp:, :] *= np.linspace(1.0, 0.0, bp)[:, None]
    edge_fade[:, :bp] *= np.linspace(0.0, 1.0, bp)[None, :]
    edge_fade[:, -bp:] *= np.linspace(1.0, 0.0, bp)[None, :]
    final_alpha *= edge_fade

    rgba_ss = np.dstack([np.clip(final_rgb, 0, 255).astype(np.uint8), np.clip(final_alpha * 255.0, 0, 255).astype(np.uint8)])
    out_rgba = np.array(Image.fromarray(rgba_ss, "RGBA").resize((w_out12, h_out12), Image.Resampling.LANCZOS))
    # Apply smooth table_z occlusion!
    out_rgba[..., 3] = np.clip(out_rgba[..., 3].astype(np.float32) * vis_12x, 0, 255).astype(np.uint8)
    out_rgba[out_rgba[..., 3] == 0, :3] = 0
    return out_rgba, z_12x


def render_chrome_ball_master(size: int = 720) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = (size - 1) * 0.5
    r = size * 0.465
    dx = (x - cx) / r
    dy = (y - cy) / r
    r2 = dx * dx + dy * dy
    dist_px = np.hypot(x - cx, y - cy)

    inside = r2 < 1.0
    nz = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    nx = np.where(inside, dx, 0.0)
    ny = np.where(inside, dy, 0.0)

    rx = 2.0 * nz * nx
    ry = 2.0 * nz * ny
    rz = 2.0 * nz * nz - 1.0

    sky_col = np.array([185.0, 205.0, 238.0])
    horizon_col = np.array([62.0, 74.0, 112.0])
    ground_col = np.array([26.0, 30.0, 46.0])

    t_sky = 0.5 - 0.5 * np.tanh(ry * 2.2)
    horizon_mask = np.exp(-((ry - 0.05) ** 2) / 0.14)
    env = (
        sky_col * (t_sky[..., None] ** 0.85)
        + ground_col * ((1.0 - t_sky[..., None]) ** 0.85)
        + horizon_col * horizon_mask[..., None] * 0.45
    )

    purple_bounce = np.exp(-(((rx + 0.55) ** 2) / 0.18 + ((ry - 0.25) ** 2) / 0.22))
    env += np.array([105.0, 65.0, 145.0]) * purple_bounce[..., None]

    red_bounce = np.exp(-(((rx - 0.65) ** 2) / 0.16 + ((ry - 0.18) ** 2) / 0.22))
    env += np.array([120.0, 52.0, 42.0]) * red_bounce[..., None]

    lx, ly, lz = -0.42, -0.48, 0.77
    spec_dot = np.clip(rx * lx + ry * ly + rz * lz, 0.0, 1.0)
    spec_main = (spec_dot ** 18.0) * 235.0 + (spec_dot ** 3.5) * 65.0

    lx2, ly2, lz2 = 0.45, 0.55, 0.70
    spec_dot2 = np.clip(rx * lx2 + ry * ly2 + rz * lz2, 0.0, 1.0)
    spec_rim = (spec_dot2 ** 12.0) * 85.0

    fresnel = (1.0 - nz) ** 2.6
    env += np.array([135.0, 155.0, 195.0]) * fresnel[..., None] * 0.45
    ao = 0.55 + 0.45 * (nz ** 0.4)
    final_rgb = np.clip(env * ao[..., None] + spec_main[..., None] + spec_rim[..., None], 0.0, 255.0)

    alpha = np.clip((r + 0.75 - dist_px) / 1.5, 0.0, 1.0) * 255.0
    final_rgb[alpha == 0] = 0
    return np.dstack([final_rgb.astype(np.uint8), alpha.astype(np.uint8)])


def render_led_digit(raw_rgba: np.ndarray) -> np.ndarray:
    h, w = raw_rgba.shape[:2]
    w12, h12 = w * SCALE, h * SCALE
    lit = raw_rgba[..., :3].max(axis=2) > 100

    canvas = np.zeros((h12, w12, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:h12, 0:w12].astype(np.float32)
    dot_r = SCALE * 0.42

    for py in range(2, h - 1):
        for px in range(1, w - 1):
            if (px + py) % 2 == 0 and not lit[py, px]:
                cx, cy = (px + 0.5) * SCALE, (py + 0.5) * SCALE
                x0, x1 = max(0, int(cx - dot_r - 2)), min(w12, int(cx + dot_r + 3))
                y0, y1 = max(0, int(cy - dot_r - 2)), min(h12, int(cy + dot_r + 3))
                d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy)
                dim = np.clip((dot_r * 0.75 + 0.8 - d) / 1.6, 0.0, 1.0)
                sub = canvas[y0:y1, x0:x1]
                sub[..., :3] = np.maximum(sub[..., :3], dim[..., None] * np.array([12.0, 24.0, 42.0]))
                sub[..., 3] = np.maximum(sub[..., 3], dim * 200.0)

    ys, xs = np.where(lit)
    for py, px in zip(ys, xs):
        cx = (px + 0.5) * SCALE
        cy = (py + 0.5) * SCALE
        x0, x1 = max(0, int(cx - SCALE * 1.4)), min(w12, int(cx + SCALE * 1.4) + 1)
        y0, y1 = max(0, int(cy - SCALE * 1.4)), min(h12, int(cy + SCALE * 1.4) + 1)
        d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy)

        body = np.clip((dot_r + 0.8 - d) / 1.6, 0.0, 1.0)
        core = np.clip(1.0 - d / (dot_r * 0.78), 0.0, 1.0) ** 1.4
        bloom = np.exp(-(d * d) / (2.0 * (SCALE * 0.44) ** 2)) * 0.52

        col_dot = np.array([75.0, 195.0, 255.0], dtype=np.float32)
        col_core = np.array([235.0, 250.0, 255.0], dtype=np.float32)
        col_bloom = np.array([45.0, 145.0, 255.0], dtype=np.float32)

        sub = canvas[y0:y1, x0:x1]
        dot_rgb = col_dot[None, None, :] * body[..., None] + col_core[None, None, :] * core[..., None] * body[..., None]
        sub[..., :3] = np.maximum(sub[..., :3], np.clip(dot_rgb + col_bloom[None, None, :] * bloom[..., None], 0, 255))
        sub[..., 3] = np.maximum(sub[..., 3], np.clip(np.maximum(body, bloom * 0.78) * 255.0, 0, 255))

    return np.clip(canvas, 0, 255).astype(np.uint8)


def main():
    with open(ASSETS / "sprites_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    tbl_12x = np.array(Image.open(OUT / "table_visible_12x.png").convert("RGBA"))
    tbl_12x_rgb = tbl_12x[..., :3].astype(np.float32)
    tbl_off_1x = np.array(Image.open(REF / "table_off_full.png").convert("RGBA"))[..., :3].astype(np.float32)
    tbl_z_1x = np.load(REF / "table_zmap.npy")

    all_lights_12x = tbl_12x.copy()
    light_count = 0
    arrow_pairs = []
    lights_meta = {}

    for comp in manifest["components"]:
        ctype = comp["type"]
        if ctype not in ("TLight", "TWall", "TLightRollover"):
            continue
        pad_out_1x = LIGHT_PAD_1X.get(comp["name"], 0)
        for fr in comp["frames"]:
            raw_rgba = np.array(Image.open(ASSETS / fr["raw_file"]).convert("RGBA"))
            z_path = ASSETS / (fr["raw_file"].replace(".png", "_z.npy"))
            raw_z = np.load(z_path) if z_path.exists() else None

            out_rgba, out_z = render_vector_light_sprite(
                comp["name"], tbl_12x_rgb, tbl_off_1x, tbl_z_1x, raw_rgba, raw_z, fr["rel_x"], fr["rel_y"]
            )
            stem = Path(fr["raw_file"]).stem
            Image.fromarray(out_rgba, "RGBA").save(SPRITES_OUT / f"{stem}.png")
            if raw_z is not None:
                np.save(SPRITES_OUT / f"{stem}_z.npy", out_z)
            if pad_out_1x > 0:
                lights_meta[stem] = {
                    "rel_x_12x": (fr["rel_x"] - pad_out_1x) * SCALE,
                    "rel_y_12x": (fr["rel_y"] - pad_out_1x) * SCALE,
                    "w_12x": int(out_rgba.shape[1]),
                    "h_12x": int(out_rgba.shape[0]),
                }
            light_count += 1

            if comp["name"] in ARROW_NAMES and fr["frame_index"] == 0:
                arrow_pairs.append((comp["name"], raw_rgba, out_rgba))

            if ctype in ("TLight", "TLightRollover") and fr["frame_index"] == 0:
                x12, y12 = (fr["rel_x"] - pad_out_1x) * SCALE, (fr["rel_y"] - pad_out_1x) * SCALE
                h12, w12 = out_rgba.shape[:2]
                cy0, cy1 = max(0, y12), min(all_lights_12x.shape[0], y12 + h12)
                cx0, cx1 = max(0, x12), min(all_lights_12x.shape[1], x12 + w12)
                if cy1 > cy0 and cx1 > cx0:
                    sy0, sy1 = cy0 - y12, cy1 - y12
                    sx0, sx1 = cx0 - x12, cx1 - x12
                    src = out_rgba[sy0:sy1, sx0:sx1].astype(np.float32)
                    dst = all_lights_12x[cy0:cy1, cx0:cx1].astype(np.float32)
                    a = src[..., 3:4] / 255.0
                    dst[..., :3] = dst[..., :3] * (1.0 - a) + src[..., :3] * a
                    all_lights_12x[cy0:cy1, cx0:cx1] = np.clip(dst, 0, 255).astype(np.uint8)

    with open(OUT / "lights_8k_meta.json", "w", encoding="utf-8") as lmf:
        json.dump(lights_meta, lmf, indent=2)

    print(f"Generated {light_count} 8K vector-fitted lights/walls/vortex.")
    Image.fromarray(all_lights_12x, "RGBA").resize((1095, 1248), Image.Resampling.LANCZOS).save(QA / "table_8k_all_lights_on_3x.png")
    lit_crops = np.hstack([
        all_lights_12x[3050:3950, 1450:2350, :3],  # lit multiplier circle
        all_lights_12x[3250:4150, 900:1800, :3],   # lit left slingshot + arrows
        all_lights_12x[2800:3700, 1500:2400, :3],  # center arrows + upper circles
    ])
    Image.fromarray(lit_crops, "RGB").save(QA / "lights_8k_1to1_crops.png")

    # Save dedicated QA comparison for all 23 arrows (lite300..322)
    cols = 6
    rows = (len(arrow_pairs) + cols - 1) // cols
    cell_w, cell_h = 220, 115
    asheet = Image.new("RGBA", (cols * cell_w, rows * cell_h), (24, 28, 38, 255))
    adraw = ImageDraw.Draw(asheet)
    for idx, (aname, raw_a, vec_a) in enumerate(arrow_pairs):
        r, c = divmod(idx, cols)
        x0, y0 = c * cell_w + 8, r * cell_h + 18
        adraw.text((x0, y0 - 14), aname, fill=(220, 230, 250, 255))
        rim = Image.fromarray(raw_a, "RGBA").resize((raw_a.shape[1] * 5, raw_a.shape[0] * 5), Image.Resampling.NEAREST)
        vim = Image.fromarray(vec_a, "RGBA").resize((raw_a.shape[1] * 5, raw_a.shape[0] * 5), Image.Resampling.LANCZOS)
        asheet.paste(rim, (x0, y0), rim)
        asheet.paste(vim, (x0 + rim.width + 10, y0), vim)
    asheet.save(QA / "arrows_23_vector_check.png")

    # 2) TBall
    ball_master = Image.fromarray(render_chrome_ball_master(720), "RGBA")
    ball_comp = next(c for c in manifest["components"] if c["type"] == "TBall")
    for fr in ball_comp["frames"]:
        w12, h12 = fr["w"] * SCALE, fr["h"] * SCALE
        b_img = ball_master.resize((w12, h12), Image.Resampling.LANCZOS)
        stem = Path(fr["raw_file"]).stem
        b_img.save(SPRITES_OUT / f"{stem}.png")

    # 3) font1
    font_comp = next(c for c in manifest["components"] if c["type"] == "ScoreDigitsFont")
    for fr in font_comp["frames"]:
        raw_rgba = np.array(Image.open(ASSETS / fr["raw_file"]).convert("RGBA"))
        digit_rgba = render_led_digit(raw_rgba)
        stem = Path(fr["raw_file"]).stem
        Image.fromarray(digit_rgba, "RGBA").save(SPRITES_OUT / f"{stem}.png")
    print("Completed 8K vector lights, chrome ball, and LED font.")


if __name__ == "__main__":
    main()
