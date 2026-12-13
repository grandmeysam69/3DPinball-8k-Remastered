import json
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from scipy.ndimage import gaussian_filter, sobel, map_coordinates
from scipy.signal import fftconvolve
from scipy.interpolate import RBFInterpolator

ROOT = Path(r"c:\Users\Meysam\Desktop\3D-Pinball Last Try")
ASSETS = ROOT / "assets"
REF = ASSETS / "references"
OUT = ASSETS / "remaster_8k"
QA = ASSETS / "qa"
OUT.mkdir(parents=True, exist_ok=True)
QA.mkdir(parents=True, exist_ok=True)

SCALE = 12  # 600x416 -> 7200x4992

TABLE_GEN = Path(r"C:\Users\Meysam\.gemini\antigravity\brain\4dd86174-bca0-4612-8cda-474ae7ac9e01\pinball_table_remaster_v1_1796934068415.jpg")
SIDEBAR_GEN = Path(r"C:\Users\Meysam\.gemini\antigravity\brain\4dd86174-bca0-4612-8cda-474ae7ac9e01\space_cadet_sidebar_remaster_1796933965572.jpg")


def edge_mag(gray: np.ndarray, sigma: float = 1.4) -> np.ndarray:
    gx = sobel(gray, axis=1)
    gy = sobel(gray, axis=0)
    return gaussian_filter(np.hypot(gx, gy), sigma)


def compute_homography(dst_pts: np.ndarray, src_pts: np.ndarray) -> np.ndarray:
    """Hartley-normalized DLT 3x3 Projective Homography mapping dst -> src."""
    dm = dst_pts.mean(axis=0)
    ds = float(dst_pts.std()) + 1e-6
    sm = src_pts.mean(axis=0)
    ss = float(src_pts.std()) + 1e-6
    Td = np.array([[1.0 / ds, 0.0, -dm[0] / ds], [0.0, 1.0 / ds, -dm[1] / ds], [0.0, 0.0, 1.0]])
    Ts = np.array([[1.0 / ss, 0.0, -sm[0] / ss], [0.0, 1.0 / ss, -sm[1] / ss], [0.0, 0.0, 1.0]])
    dn = (dst_pts - dm) / ds
    sn = (src_pts - sm) / ss
    A = []
    for (x, y), (u, v) in zip(dn, sn):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, x * u, y * u, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, x * v, y * v, v])
    _, _, vt = np.linalg.svd(np.array(A, dtype=np.float64))
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Ts) @ Hn @ Td
    return H / H[2, 2]


def fit_trapezoid_walls(mask: np.ndarray, y0: int, y1: int):
    ys = np.arange(y0, y1, dtype=np.float64)
    lx, rx, valid_y = [], [], []
    for y in ys:
        xs = np.where(mask[int(y)])[0]
        if len(xs) > 50:
            valid_y.append(y)
            lx.append(float(xs[0]))
            rx.append(float(xs[-1] + 1))
    ml, bl = np.polyfit(valid_y, lx, 1)
    mr, br = np.polyfit(valid_y, rx, 1)
    return ml, bl, mr, br


def ncc_corner_matches(ref_img_s: np.ndarray, gen_img_s: np.ndarray, alpha_s: np.ndarray, ml1, bl1, mr1, br1, S_mult: int, ps: int, stride: int, max_s: int, min_corr: float, edge_margin: float):
    H_s, W_s = ref_img_s.shape[:2]
    gray_r = ref_img_s.mean(axis=2)
    gray_g = gen_img_s.mean(axis=2)
    re = edge_mag(gray_r, 1.2)
    ge = edge_mag(gray_g, 1.2)

    Ix = sobel(gray_r, axis=1)
    Iy = sobel(gray_r, axis=0)
    Ixx = gaussian_filter(Ix * Ix, 3.5)
    Iyy = gaussian_filter(Iy * Iy, 3.5)
    Ixy = gaussian_filter(Ix * Iy, 3.5)
    tr = Ixx + Iyy
    det = Ixx * Iyy - Ixy * Ixy
    eig_min = 0.5 * (tr - np.sqrt(np.maximum(0.0, tr * tr - 4.0 * det)))
    eig_thresh = float(np.percentile(eig_min[alpha_s], 45)) if np.any(alpha_s) else 30.0

    pad = ps // 2 + max_s + 2
    raw_matches = []
    for py in range(pad, H_s - pad, stride):
        lx_here = (ml1 * (py / S_mult) + bl1) * S_mult
        rx_here = (mr1 * (py / S_mult) + br1) * S_mult
        for px in range(pad, W_s - pad, stride):
            if not alpha_s[py, px] or eig_min[py, px] < max(25.0, eig_thresh):
                continue
            if px < lx_here + edge_margin or px > rx_here - edge_margin:
                continue
            p_r = re[py - ps // 2:py + ps // 2, px - ps // 2:px + ps // 2]
            p_g = ge[py - ps // 2 - max_s:py + ps // 2 + max_s, px - ps // 2 - max_s:px + ps // 2 + max_s]
            if p_r.std() < 1e-3 or p_g.std() < 1e-3:
                continue
            p_rn = (p_r - p_r.mean()) / (p_r.std() + 1e-6)
            corr = fftconvolve(p_g - p_g.mean(), p_rn[::-1, ::-1], mode="valid") / (ps * ps * (p_g.std() + 1e-6))
            if corr.size == 0:
                continue
            iy, ix = np.unravel_index(np.argmax(corr), corr.shape)
            peak = float(corr[iy, ix])
            if peak < min_corr:
                continue
            # Subpixel parabolic refinement around peak
            dx_sub, dy_sub = float(ix - max_s), float(iy - max_s)
            if 0 < ix < corr.shape[1] - 1:
                c0, c1, c2 = corr[iy, ix - 1], corr[iy, ix], corr[iy, ix + 1]
                denom = 2.0 * (c0 - 2.0 * c1 + c2)
                if abs(denom) > 1e-5:
                    dx_sub += np.clip((c0 - c2) / denom, -0.5, 0.5)
            if 0 < iy < corr.shape[0] - 1:
                c0, c1, c2 = corr[iy - 1, ix], corr[iy, ix], corr[iy + 1, ix]
                denom = 2.0 * (c0 - 2.0 * c1 + c2)
                if abs(denom) > 1e-5:
                    dy_sub += np.clip((c0 - c2) / denom, -0.5, 0.5)
            raw_matches.append((px, py, dx_sub, dy_sub, peak))
    return raw_matches


def spatial_outlier_filter(matches, radius: float, max_dev: float):
    if len(matches) < 5:
        return matches
    pts = np.array([[m[0], m[1]] for m in matches], dtype=np.float64)
    dvec = np.array([[m[2], m[3]] for m in matches], dtype=np.float64)
    kept = []
    for i in range(len(matches)):
        dists = np.linalg.norm(pts - pts[i], axis=1)
        nbrs = (dists > 0) & (dists <= radius)
        if np.sum(nbrs) < 3:
            kept.append(matches[i])
            continue
        med_d = np.median(dvec[nbrs], axis=0)
        if np.linalg.norm(dvec[i] - med_d) <= max_dev:
            kept.append(matches[i])
    return kept


def align_table():
    ref_img = Image.open(REF / "table_off_visible.png").convert("RGBA")
    gen_img = Image.open(TABLE_GEN).convert("RGBA")

    r_arr = np.array(ref_img)
    off_a = r_arr[..., 3] > 0
    rys_all = np.where(off_a.any(axis=1))[0]
    ry_top, ry_bot = float(rys_all[0]), float(rys_all[-1] + 1)
    ml1, bl1, mr1, br1 = fit_trapezoid_walls(off_a, 10, 410)

    g_arr = np.array(gen_img)[..., :3].astype(np.float32)
    # Use frame brightness threshold to fit clean straight outer walls of TABLE_GEN
    ys_nb = np.where((g_arr.max(axis=2) > 42).sum(axis=1) > 150)[0]
    gy_top, gy_bot = float(ys_nb[0]), float(ys_nb[-1] + 1)
    g_nb = g_arr.max(axis=2) > 25
    mlg, blg, mrg, brg = fit_trapezoid_walls(g_nb, int(gy_top + 15), int(gy_bot - 15))

    dst_4 = np.array([
        [ml1 * ry_top + bl1, ry_top],
        [mr1 * ry_top + br1, ry_top],
        [mr1 * ry_bot + br1, ry_bot],
        [ml1 * ry_bot + bl1, ry_bot],
    ], dtype=np.float64)
    src_4 = np.array([
        [mlg * gy_top + blg, gy_top],
        [mrg * gy_top + brg, gy_top],
        [mrg * gy_bot + brg, gy_bot],
        [mlg * gy_bot + blg, gy_bot],
    ], dtype=np.float64)
    H = compute_homography(dst_4, src_4)

    # Stage 1: Refine global 3x3 Projective Homography at 2x (730 x 832)
    W2, H2 = 365 * 2, 416 * 2
    ref_2x = np.array(ref_img.resize((W2, H2), Image.Resampling.BILINEAR), dtype=np.float32)
    alpha_2x = ref_2x[..., 3] > 128
    yy2, xx2 = np.mgrid[0:H2, 0:W2].astype(np.float64)
    x1_2, y1_2 = (xx2 + 0.5) * 0.5, (yy2 + 0.5) * 0.5
    wh = H[2, 0] * x1_2 + H[2, 1] * y1_2 + H[2, 2]
    uh = (H[0, 0] * x1_2 + H[0, 1] * y1_2 + H[0, 2]) / wh
    vh = (H[1, 0] * x1_2 + H[1, 1] * y1_2 + H[1, 2]) / wh
    hom_2x = np.stack([map_coordinates(g_arr[..., c], [vh, uh], order=1, mode="nearest") for c in range(3)], axis=2)

    m2 = ncc_corner_matches(ref_2x[..., :3], hom_2x, alpha_2x, ml1, bl1, mr1, br1, 2, ps=48, stride=28, max_s=16, min_corr=0.32, edge_margin=18.0)
    pts_d, pts_s = [], []
    for px, py, dx, dy, _ in m2:
        x_1, y_1 = (px + 0.5) * 0.5, (py + 0.5) * 0.5
        xg, yg = x_1 + dx * 0.5, y_1 + dy * 0.5
        w_ = H[2, 0] * xg + H[2, 1] * yg + H[2, 2]
        pts_d.append([x_1, y_1])
        pts_s.append([(H[0, 0] * xg + H[0, 1] * yg + H[0, 2]) / w_, (H[1, 0] * xg + H[1, 1] * yg + H[1, 2]) / w_])
    pts_d_a, pts_s_a = np.array(pts_d), np.array(pts_s)
    H_cand = compute_homography(pts_d_a, pts_s_a)
    w_c = H_cand[2, 0] * pts_d_a[:, 0] + H_cand[2, 1] * pts_d_a[:, 1] + H_cand[2, 2]
    err_c = np.hypot(
        (H_cand[0, 0] * pts_d_a[:, 0] + H_cand[0, 1] * pts_d_a[:, 1] + H_cand[0, 2]) / w_c - pts_s_a[:, 0],
        (H_cand[1, 0] * pts_d_a[:, 0] + H_cand[1, 1] * pts_d_a[:, 1] + H_cand[1, 2]) / w_c - pts_s_a[:, 1],
    )
    keep = err_c < np.percentile(err_c, 85)
    H = compute_homography(pts_d_a[keep], pts_s_a[keep])

    # Stage 2: High-precision local refinement at 4x (1460 x 1664) with strict wall pinning (zero curved edges!)
    W4, H4 = 365 * 4, 416 * 4
    ref_4x = np.array(ref_img.resize((W4, H4), Image.Resampling.BILINEAR), dtype=np.float32)
    alpha_4x = ref_4x[..., 3] > 128
    yy4, xx4 = np.mgrid[0:H4, 0:W4].astype(np.float64)
    x1_4, y1_4 = (xx4 + 0.5) * 0.25, (yy4 + 0.5) * 0.25
    wh4 = H[2, 0] * x1_4 + H[2, 1] * y1_4 + H[2, 2]
    uh4 = (H[0, 0] * x1_4 + H[0, 1] * y1_4 + H[0, 2]) / wh4
    vh4 = (H[1, 0] * x1_4 + H[1, 1] * y1_4 + H[1, 2]) / wh4
    hom_4x = np.stack([map_coordinates(g_arr[..., c], [vh4, uh4], order=3, mode="nearest") for c in range(3)], axis=2)

    m4_raw = ncc_corner_matches(ref_4x[..., :3], hom_4x, alpha_4x, ml1, bl1, mr1, br1, 4, ps=68, stride=36, max_s=10, min_corr=0.40, edge_margin=55.0)
    m4 = spatial_outlier_filter(m4_raw, radius=96.0, max_dev=3.0)
    res_x = [abs(x[2]) / 4.0 for x in m4]
    res_y = [abs(x[3]) / 4.0 for x in m4]
    print(f"Homography + 4x NCC matched {len(m4)} clean interior pts (filtered from {len(m4_raw)}); residual med_dx={np.median(res_x):.2f}px, med_dy={np.median(res_y):.2f}px (in 1x)")

    pts_rbf, vec_rbf = [], []
    for px, py, dx, dy, _ in m4:
        # Clamp individual shift to +-1.5 1x px around homography
        dx_c = float(np.clip(dx / 4.0, -1.5, 1.5))
        dy_c = float(np.clip(dy / 4.0, -1.5, 1.5))
        pts_rbf.append([(px + 0.5) / W4, (py + 0.5) / H4])
        vec_rbf.append([dx_c / 365.0, dy_c / 416.0])

    # Hard-lock (dx=0, dy=0) pins along BOTH left & right cabinet walls + top & bottom edges
    # so outer cabinet rails and right plunger lane NEVER curve!
    for py_1x in np.linspace(4.0, 412.0, 44):
        lx_1 = ml1 * py_1x + bl1
        rx_1 = mr1 * py_1x + br1
        for off_x in (2.0, 10.0):
            pts_rbf.append([(lx_1 + off_x) / 365.0, py_1x / 416.0])
            vec_rbf.append([0.0, 0.0])
        for off_x in (2.0, 12.0, 22.0):
            pts_rbf.append([(rx_1 - off_x) / 365.0, py_1x / 416.0])
            vec_rbf.append([0.0, 0.0])
    for px_1x in np.linspace(ml1 * 4 + bl1 + 10, mr1 * 4 + br1 - 10, 12):
        pts_rbf.append([px_1x / 365.0, 2.0 / 416.0]); vec_rbf.append([0.0, 0.0])
        pts_rbf.append([px_1x / 365.0, 414.0 / 416.0]); vec_rbf.append([0.0, 0.0])

    rbf = RBFInterpolator(np.array(pts_rbf), np.array(vec_rbf), kernel="thin_plate_spline", smoothing=0.00018)

    TW, TH = 365 * SCALE, 416 * SCALE
    # Evaluate disp at 2x (730 x 832) and upsample smoothly, then project through exact H!
    gy_norm, gx_norm = np.mgrid[0:H2, 0:W2]
    q_pts = np.stack([(gx_norm.ravel() + 0.5) / W2, (gy_norm.ravel() + 0.5) / H2], axis=1)
    disp_2x = rbf(q_pts).reshape((H2, W2, 2))
    dx_hi = np.array(Image.fromarray((disp_2x[..., 0] * 365.0).astype(np.float32)).resize((TW, TH), Image.Resampling.BILINEAR))
    dy_hi = np.array(Image.fromarray((disp_2x[..., 1] * 416.0).astype(np.float32)).resize((TW, TH), Image.Resampling.BILINEAR))

    yy_12, xx_12 = np.mgrid[0:TH, 0:TW].astype(np.float64)
    x1_hi = (xx_12 + 0.5) / SCALE + dx_hi
    y1_hi = (yy_12 + 0.5) / SCALE + dy_hi
    wh_hi = H[2, 0] * x1_hi + H[2, 1] * y1_hi + H[2, 2]
    u_hi = (H[0, 0] * x1_hi + H[0, 1] * y1_hi + H[0, 2]) / wh_hi
    v_hi = (H[1, 0] * x1_hi + H[1, 1] * y1_hi + H[1, 2]) / wh_hi

    warped = np.zeros((TH, TW, 4), dtype=np.uint8)
    for c in range(3):
        warped[..., c] = np.clip(map_coordinates(g_arr[..., c], [v_hi, u_hi], order=3, mode="nearest"), 0, 255).astype(np.uint8)
    warped[..., 3] = 255

    # Auto-detect lower plunger red-bordered cavity & upper copper plunger lane on THIS rectified warped master!
    warped_f = warped[..., :3].astype(np.float32)
    rg_w = warped_f[..., 0] - warped_f[..., 1]
    # Locate bottom-right cavity center region around (x=3950, y=4620..4900)
    cav_ys, cav_lx, cav_rx = [], [], []
    for yy in range(4635, 4885, 5):
        row_rg = rg_w[yy, 3860:4080]
        # Strictly left border (< 3942 => idx < 82) and right border (> 3985 => idx > 125) to avoid spring inside!
        l_pts = np.where((np.arange(220) < 82) & (row_rg > 45))[0] + 3860
        r_pts = np.where((np.arange(220) > 125) & (row_rg > 45))[0] + 3860
        if len(l_pts) and len(r_pts):
            cav_ys.append(float(yy))
            cav_lx.append(float(l_pts.max()) + 1.0)
            cav_rx.append(float(r_pts.min()) - 1.0)
    m_cl, b_cl = np.polyfit(cav_ys, cav_lx, 1)
    m_cr, b_cr = np.polyfit(cav_ys, cav_rx, 1)
    m_cav = 0.5 * (m_cl + m_cr)
    b_mid = 0.5 * (b_cl + b_cr)
    cav_w = float(np.median(np.array(cav_rx) - np.array(cav_lx)))
    # Detect top/bottom inner edges of red cavity
    col_mid = [warped_f[yy, int(round(m_cav * yy + b_mid))] for yy in range(4580, 4930)]
    col_rg = np.array([p[0] - p[1] for p in col_mid])
    top_red = np.where(col_rg[:60] > 60)[0]
    bot_red = np.where(col_rg[290:] > 60)[0]
    y_cav_top = int(4580 + top_red.max() + 2) if len(top_red) else 4614
    y_cav_bot = int(4580 + 290 + bot_red.min() - 2) if len(bot_red) else 4904
    print(f"Auto-detected lower plunger cavity: x_mid(y)={m_cav:.5f}*y+{b_mid:.2f}, w={cav_w:.1f}, y=[{y_cav_top}..{y_cav_bot}]")

    with open(OUT / "plunger_window_geom.json", "w", encoding="utf-8") as jf:
        json.dump({
            "m_cav": float(m_cav), "b_mid": float(b_mid),
            "width": float(cav_w), "y_top": y_cav_top, "y_bot": y_cav_bot,
        }, jf, indent=2)

    # Auto-measure exact straight copper ridge slope on y=[3960..4320]
    lum_w = warped_f.mean(axis=2)
    ref_row = lum_w[4100, 3810:3990] - lum_w[4100, 3810:3990].mean()
    ys_s, dxs_s = [], []
    for yy in range(3980, 4340, 15):
        row = lum_w[yy, 3750:4040]
        best_dx, best_c = 0, -1e9
        for off in range(0, 110):
            seg = row[off:off + 180]
            c = float(np.dot(seg - seg.mean(), ref_row) / (np.linalg.norm(seg - seg.mean()) + 1e-6))
            if c > best_c:
                best_c = c
                best_dx = 3750 + off - 3810
        ys_s.append(float(yy)); dxs_s.append(float(best_dx))
    slope_lane, _ = np.polyfit(ys_s, dxs_s, 1)

    # Locate baked red plunger cap in upper lane y=[4320..4460] along lane center
    y_cap_candidates = []
    for yy in range(4330, 4470, 4):
        cx_est = m_cav * yy + b_mid - 26.0
        sub = rg_w[yy, int(cx_est - 65):int(cx_est + 55)]
        if np.sum(sub > 55) > 15:
            y_cap_candidates.append(yy)
    y_lane_top = max(4340, min(y_cap_candidates) - 10) if y_cap_candidates else 4370
    y_lane_bot = max(4560, y_cav_top - 32)

    # Extend clean textured copper slab right above y_lane_top downward along exact slope_lane!
    sy_min, sy_max = float(y_lane_top - 165), float(y_lane_top - 3)
    span_src = sy_max - sy_min
    cx_at_top = m_cav * y_lane_top + b_mid - 24.0
    print(f"Auto copper clean: slope={slope_lane:.5f}, y=[{y_lane_top}..{y_lane_bot}], cx_top={cx_at_top:.1f}")
    for yy in range(y_lane_top, y_lane_bot):
        cx_here = cx_at_top + (yy - y_lane_top) * slope_lane
        xl = int(np.floor(cx_here - 82.0))
        xr = int(np.ceil(cx_here + 66.0))
        w_p = xr - xl
        dist_top = float(yy - y_lane_top)
        mod = (dist_top / span_src) % 2.0
        sy = sy_max - (mod * span_src if mod <= 1.0 else (2.0 - mod) * span_src)
        xs_dst = np.arange(xl, xr, dtype=np.float64)
        xs_src = xs_dst - (float(yy) - sy) * slope_lane
        sy_arr = np.full_like(xs_src, sy)
        row_fill = np.stack([map_coordinates(warped_f[..., c], [sy_arr, xs_src], order=1, mode="nearest") for c in range(3)], axis=1)
        feath = np.ones((w_p, 1), dtype=np.float32)
        fw = 16
        feath[:fw] = np.linspace(0.0, 1.0, fw)[:, None]
        feath[-fw:] = np.linspace(1.0, 0.0, fw)[:, None]
        if yy - y_lane_top < 18:
            feath *= (yy - y_lane_top) / 18.0
        if y_lane_bot - yy < 8:
            feath *= (y_lane_bot - yy) / 8.0
        warped[yy, xl:xr, :3] = np.clip(warped_f[yy, xl:xr] * (1.0 - feath) + row_fill * feath, 0, 255).astype(np.uint8)

    # Clean lower rectangular cavity strictly inside auto-detected cavity edges
    rng = np.random.default_rng(17)
    cav_base = np.array([42.0, 24.0, 19.0], dtype=np.float32)
    half_cw = 0.5 * cav_w - 1.2
    for yy in range(y_cav_top, y_cav_bot):
        mid_f = m_cav * yy + b_mid
        xl_f = mid_f - half_cw
        xr_f = mid_f + half_cw
        xl, xr = int(np.floor(xl_f)), int(np.ceil(xr_f))
        w_p = xr - xl
        x_coords = np.arange(xl, xr, dtype=np.float32)
        t_x = ((x_coords - mid_f) / max(1.0, half_cw))[:, None]
        shade = 1.08 - 0.34 * (t_x ** 2)
        v_top = 0.78 + 0.22 * np.clip((yy - y_cav_top) / 28.0, 0.0, 1.0)
        fill = np.clip(cav_base[None, :] * shade * v_top + rng.normal(0, 1.6, (w_p, 3)), 0, 255)
        feath = np.minimum(np.clip((x_coords - xl_f) / 3.5, 0.0, 1.0), np.clip((xr_f - x_coords) / 3.5, 0.0, 1.0))[:, None]
        if yy - y_cav_top < 5:
            feath *= (yy - y_cav_top) / 5.0
        if y_cav_bot - yy < 5:
            feath *= (y_cav_bot - yy) / 5.0
        warped[yy, xl:xr, :3] = np.clip(warped[yy, xl:xr, :3] * (1.0 - feath) + fill * feath, 0, 255).astype(np.uint8)

    # Apply EXACT straight-line trapezoid alpha matching 1x DAT walls (zero wavy cut!)
    y_hi = np.arange(TH, dtype=np.float64) + 0.5
    x_left_hi = (ml1 * (y_hi / SCALE) + bl1) * SCALE
    x_right_hi = (mr1 * (y_hi / SCALE) + br1) * SCALE
    x_grid = np.arange(TW, dtype=np.float64)[None, :] + 0.5
    edge_dist = np.minimum(x_grid - x_left_hi[:, None], x_right_hi[:, None] - x_grid)
    warped[..., 3] = (np.clip((edge_dist + 0.75) / 1.5, 0.0, 1.0) * 255.0).astype(np.uint8)
    warped[warped[..., 3] == 0, :3] = 0

    # Also build full 365*12 x 470*12 (extending rows 416..470 with solid black stand as in DAT)
    full_h = 470 * SCALE
    warped_full = np.zeros((full_h, TW, 4), dtype=np.uint8)
    warped_full[:TH] = warped
    # Keep bottom stand opaque black matching DAT mask
    full_z = np.load(REF / "table_zmap.npy")
    bottom_alpha = Image.fromarray(((full_z[416:] < 0xFFFF).astype(np.uint8) * 255)).resize((TW, (470 - 416) * SCALE), Image.Resampling.NEAREST)
    warped_full[TH:, :, 3] = np.array(bottom_alpha)

    Image.fromarray(warped, "RGBA").save(OUT / "table_visible_12x_base.png")
    Image.fromarray(warped_full, "RGBA").save(OUT / "table_full_12x_base.png")

    # QA overlay at 2x (730 x 832)
    qa_w, qa_h = 730, 832
    qa_gen = Image.fromarray(warped, "RGBA").resize((qa_w, qa_h), Image.Resampling.LANCZOS)
    qa_bg = Image.new("RGBA", (qa_w, qa_h), (0, 0, 0, 255))
    qa_bg.paste(qa_gen, (0, 0), qa_gen)
    qa_ref = ref_img.resize((qa_w, qa_h), Image.Resampling.BILINEAR)
    Image.blend(qa_ref, qa_bg, 0.5).save(QA / "table_aligned_overlay_2x.png")
    qa_bg.save(QA / "table_aligned_preview_2x.png")
    print("Saved aligned table base:", warped.shape)


def align_sidebar():
    with open(ASSETS / "sprites_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    bg_orig_info = manifest["background_origin"]
    ui_boxes = manifest["ui_boxes"]

    ref_img = Image.open(REF / "background_clean.png").convert("RGBA")
    gen_img = Image.open(SIDEBAR_GEN).convert("RGBA")

    SW, SH = bg_orig_info["w"] * SCALE, bg_orig_info["h"] * SCALE  # 2436 x 4728
    # Resize generated sidebar directly to 2436 x 4728 (correcting 9:16 -> 203:394 stretch!)
    sb_12x = np.array(gen_img.resize((SW, SH), Image.Resampling.LANCZOS), dtype=np.uint8)

    # Enforce pure solid black inside the exact UI dynamic box coordinates (with clean interior padding)
    bx0, by0 = bg_orig_info["x"], bg_orig_info["y"]
    for name, box in ui_boxes.items():
        lx0 = max(0, (box["x"] - bx0) * SCALE)
        ly0 = max(0, (box["y"] - by0) * SCALE)
        lx1 = min(SW, lx0 + box["w"] * SCALE)
        ly1 = min(SH, ly0 + box["h"] * SCALE)
        sb_12x[ly0:ly1, lx0:lx1] = [0, 0, 0, 255]

    Image.fromarray(sb_12x, "RGBA").save(OUT / "background_12x_base.png")

    qa_w, qa_h = bg_orig_info["w"] * 3, bg_orig_info["h"] * 3
    qa_gen = Image.fromarray(sb_12x, "RGBA").resize((qa_w, qa_h), Image.Resampling.LANCZOS)
    qa_ref = ref_img.resize((qa_w, qa_h), Image.Resampling.BILINEAR)
    Image.blend(qa_ref, qa_gen, 0.5).save(QA / "sidebar_aligned_overlay_3x.png")
    qa_gen.save(QA / "sidebar_aligned_preview_3x.png")
    print("Saved aligned sidebar base:", sb_12x.shape)


if __name__ == "__main__":
    align_table()
    align_sidebar()
