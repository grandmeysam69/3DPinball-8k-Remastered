import json
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(r"c:\Users\Meysam\Desktop\3D-Pinball Last Try")
ASSETS = ROOT / "assets"
OUT = ASSETS / "remaster_8k"
SPRITES = OUT / "sprites"
QA = ASSETS / "qa"

SCALE = 12


def main():
    with open(ASSETS / "sprites_manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(OUT / "sprites_8k_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    missing = []
    halo_warnings = []
    size_mismatches = []
    checked_bmps = 0
    checked_zmaps = 0

    for name, expected in [
        ("table_visible_12x.png", (4380, 4992)),
        ("table_full_12x.png", (4380, 5640)),
        ("background_12x.png", (2436, 4728)),
    ]:
        p = OUT / name
        if not p.exists():
            missing.append(name)
        else:
            im = Image.open(p)
            if im.size != expected:
                size_mismatches.append((name, im.size, expected))

    for comp in manifest["components"]:
        ctype = comp["type"]
        if ctype in ("TablePlayfield", "SidebarBackground"):
            checked_bmps += 1
            if ctype == "TablePlayfield":
                checked_zmaps += 1
            continue

        for fr in comp["frames"]:
            stem = Path(fr["raw_file"]).stem
            sp_path = SPRITES / f"{stem}.png"
            if not sp_path.exists():
                missing.append(str(sp_path))
                continue
            checked_bmps += 1
            arr = np.array(Image.open(sp_path).convert("RGBA"))
            exp_m = meta.get(stem)
            if exp_m and (arr.shape[1], arr.shape[0]) != (exp_m["w_12x"], exp_m["h_12x"]):
                size_mismatches.append((stem, (arr.shape[1], arr.shape[0]), (exp_m["w_12x"], exp_m["h_12x"])))

            zero_a = arr[..., 3] == 0
            if np.any(zero_a):
                max_rgb_in_transp = int(arr[..., :3][zero_a].max())
                if max_rgb_in_transp > 5:
                    halo_warnings.append((stem, f"non-zero RGB in alpha==0: {max_rgb_in_transp}"))

            z_raw = ASSETS / fr["raw_file"].replace(".png", "_z.npy")
            if z_raw.exists():
                z_out = SPRITES / f"{stem}_z.npy"
                if not z_out.exists():
                    missing.append(str(z_out))
                else:
                    z_arr = np.load(z_out)
                    if z_arr.shape != (arr.shape[0], arr.shape[1]):
                        size_mismatches.append((f"{stem}_z", z_arr.shape, (arr.shape[0], arr.shape[1])))
                    checked_zmaps += 1

    print(f"Audit complete: {checked_bmps} bitmaps checked, {checked_zmaps} zmaps checked")
    print(f"Missing files: {len(missing)} -> {missing[:10]}")
    print(f"Size mismatches: {len(size_mismatches)} -> {size_mismatches[:10]}")
    print(f"Corner/halo warnings: {len(halo_warnings)} -> {halo_warnings[:10]}")

    def blit_sprite(canvas, stem, rel_x_12x=None, rel_y_12x=None):
        sp = np.array(Image.open(SPRITES / f"{stem}.png").convert("RGBA"), dtype=np.float32)
        if rel_x_12x is None:
            rel_x_12x = meta[stem]["rel_x_12x"]
            rel_y_12x = meta[stem]["rel_y_12x"]
        h, w = sp.shape[:2]
        cy0, cy1 = max(0, rel_y_12x), min(canvas.shape[0], rel_y_12x + h)
        cx0, cx1 = max(0, rel_x_12x), min(canvas.shape[1], rel_x_12x + w)
        if cy1 > cy0 and cx1 > cx0:
            src = sp[cy0 - rel_y_12x:cy1 - rel_y_12x, cx0 - rel_x_12x:cx1 - rel_x_12x]
            dst = canvas[cy0:cy1, cx0:cx1]
            a = src[..., 3:4] / 255.0
            dst[..., :3] = dst[..., :3] * (1.0 - a) + src[..., :3] * a

    # Prepare sidebar with LED score digits
    sb = np.array(Image.open(OUT / "background_12x.png").convert("RGBA"), dtype=np.float32)
    bx0, by0 = manifest["background_origin"]["x"], manifest["background_origin"]["y"]
    font_comp = next(c for c in manifest["components"] if c["type"] == "ScoreDigitsFont")
    digit_imgs = [np.array(Image.open(SPRITES / f"{Path(fr['raw_file']).stem}.png").convert("RGBA"), dtype=np.float32) for fr in font_comp["frames"]]

    def blit_digit(box_name, text_str):
        box = manifest["ui_boxes"][box_name]
        x_cursor = (box["x"] - bx0 + box["w"]) * SCALE
        y_top = (box["y"] - by0) * SCALE
        for ch in reversed(text_str):
            d = digit_imgs[int(ch)]
            dh, dw = d.shape[:2]
            x_cursor -= dw
            dst = sb[y_top:y_top + dh, x_cursor:x_cursor + dw]
            a = d[..., 3:4] / 255.0
            dst[..., :3] = dst[..., :3] * (1.0 - a) + d[..., :3] * a

    blit_digit("score1", "1250800")
    blit_digit("ballcount1", "1")
    blit_digit("player_number1", "1")
    sb_im = Image.fromarray(np.clip(sb, 0, 255).astype(np.uint8), "RGBA").resize((203 * 3, 394 * 3), Image.Resampling.LANCZOS)

    def save_full_preview(tbl_arr, out_name):
        vs = Image.new("RGBA", (600 * 3, 416 * 3), (0, 0, 0, 255))
        t_im = Image.fromarray(np.clip(tbl_arr, 0, 255).astype(np.uint8), "RGBA").resize((365 * 3, 416 * 3), Image.Resampling.LANCZOS)
        vs.paste(t_im, (0, 0), t_im)
        vs.paste(sb_im, (bx0 * 3, by0 * 3))
        vs.save(QA / out_name)

    # 1) Clean True Resting State (ALL bumpers uniform blue frame 0, ALL lights OFF, kickbacks Z-occluded!)
    tbl_rest = np.array(Image.open(OUT / "table_visible_12x.png").convert("RGBA"), dtype=np.float32)
    for comp in manifest["components"]:
        if comp["type"] in ("TFlipperL", "TFlipperR", "TBumper", "TPlunger", "TFlagSpinner", "TPopupTarget", "TSoloTarget", "TGate", "TBlocker", "TKickback"):
            stem = Path(comp["frames"][0]["raw_file"]).stem
            blit_sprite(tbl_rest, stem)
    ball_comp = next(c for c in manifest["components"] if c["type"] == "TBall")
    blit_sprite(tbl_rest, Path(ball_comp["frames"][5]["raw_file"]).stem, 174 * SCALE, 336 * SCALE)
    save_full_preview(tbl_rest, "showcase_8k_resting.png")

    # 2) ALL 139 Lights ON + Resting Mechanics (so every circle, triangle, arrow, louver can be audited!)
    tbl_lit = np.array(Image.open(OUT / "table_visible_12x.png").convert("RGBA"), dtype=np.float32)
    for comp in manifest["components"]:
        if comp["type"] in ("TLight", "TLightRollover"):
            stem = Path(comp["frames"][0]["raw_file"]).stem
            blit_sprite(tbl_lit, stem)
    for comp in manifest["components"]:
        if comp["type"] in ("TFlipperL", "TFlipperR", "TBumper", "TPlunger", "TFlagSpinner", "TPopupTarget", "TSoloTarget", "TGate", "TBlocker", "TKickback"):
            stem = Path(comp["frames"][0]["raw_file"]).stem
            blit_sprite(tbl_lit, stem)
    blit_sprite(tbl_lit, Path(ball_comp["frames"][5]["raw_file"]).stem, 174 * SCALE, 336 * SCALE)
    save_full_preview(tbl_lit, "showcase_8k_all_lights_on.png")

    # 3) Updated bottom-right plunger + kickback 1:1 crop check!
    Image.fromarray(np.clip(tbl_rest[4092:4992, 3480:4380, :3], 0, 255).astype(np.uint8), "RGB").save(QA / "plunger_8k_1to1_fixed.png")
    Image.fromarray(np.clip(tbl_rest[4092:4992, 100:1100, :3], 0, 255).astype(np.uint8), "RGB").save(QA / "kickback_left_1to1_fixed.png")
    print("Saved showcase_8k_resting.png, showcase_8k_all_lights_on.png, and 1:1 plunger/kickback checks!")


if __name__ == "__main__":
    main()
