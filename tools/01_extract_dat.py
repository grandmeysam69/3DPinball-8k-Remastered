import json
import struct
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

ROOT = Path(r"c:\Users\Meysam\Desktop\3D-Pinball Last Try")
DAT_PATH = ROOT / "PINBALL.DAT"
ASSETS_DIR = ROOT / "assets"
RAW_DIR = ASSETS_DIR / "raw"
UNIFIED_DIR = ASSETS_DIR / "unified"
REF_DIR = ASSETS_DIR / "references"

for d in (RAW_DIR, UNIFIED_DIR, REF_DIR):
    d.mkdir(parents=True, exist_ok=True)

FIELD_SIZE = {0: 2, 1: -1, 2: 2, 3: -1, 4: -1, 5: -1, 6: -1, 7: -1, 8: -1, 9: -1, 10: -1, 11: -1, 12: -1, 13: 0}

TYPE_MAP = {
    1000: "TWall", 1010: "TWall", 1001: "TPlunger", 1002: "TLight",
    1003: "TFlipperL", 1004: "TFlipperR", 1005: "TBumper", 1006: "TPopupTarget",
    1007: "TDrain", 1011: "TBlocker", 1012: "TKickout", 1013: "TGate",
    1014: "TKickback", 1015: "TRollover", 1016: "TOneway", 1017: "TSink",
    1018: "TFlagSpinner", 1019: "TSoloTarget", 1020: "TLightRollover",
    1021: "TRamp", 1022: "THole", 1023: "TDemo", 1024: "TTripwire",
    1026: "TLightGroup", 1028: "TComponentGroup", 1029: "TKickout",
    1030: "TLightBargraph", 1031: "TSound", 1032: "TTimer", 1033: "TTextBox",
}


def load_dat(path: Path):
    with open(path, "rb") as f:
        sig, app, desc, fsize, num_groups, body_size, unk = struct.unpack("<21s50s100sIHih", f.read(183))
        if unk:
            f.read(unk)
        groups = []
        for g_idx in range(num_groups):
            ec = struct.unpack("<B", f.read(1))[0]
            g_name = ""
            sval = None
            short_arrays = []
            float_arrays = []
            bmp = None
            zmap = None
            plt = None
            for _ in range(ec):
                et = struct.unpack("<B", f.read(1))[0]
                fs = FIELD_SIZE.get(et, -1)
                fs = fs if fs >= 0 else struct.unpack("<I", f.read(4))[0]
                data = f.read(fs)
                if et == 3:
                    g_name = data.split(b"\x00")[0].decode("latin1", errors="replace")
                elif et == 0:
                    sval = struct.unpack("<h", data)[0]
                elif et == 10:
                    short_arrays.append(struct.unpack(f"<{fs // 2}h", data))
                elif et == 11:
                    float_arrays.append(struct.unpack(f"<{fs // 4}f", data))
                elif et == 5:
                    plt = data
                elif et == 1:
                    bmp = data
                elif et == 12:
                    zmap = data
            groups.append({
                "index": g_idx,
                "name": g_name,
                "short_val": sval,
                "short_arrays": short_arrays,
                "float_arrays": float_arrays,
                "bmp_raw": bmp,
                "zmap_raw": zmap,
                "palette_raw": plt,
            })
        return groups


def build_palette(plt_bytes: bytes):
    sys_palette = [
        (0, 0, 0, 0),
        (0x80, 0, 0, 255), (0, 0x80, 0, 255), (0x80, 0x80, 0, 255),
        (0, 0, 0x80, 255), (0x80, 0, 0x80, 255), (0, 0x80, 0x80, 255),
        (0xC0, 0xC0, 0xC0, 255), (0xC0, 0xDC, 0xC0, 255), (0xA6, 0xCA, 0xF0, 255),
    ]
    pal = [(0, 0, 0, 0)] * 256
    for i, c in enumerate(sys_palette):
        pal[i] = c
    pal[255] = (255, 255, 255, 255)
    for idx in range(10, 246):
        b, g, r, _ = struct.unpack("<BBBB", plt_bytes[idx * 4:(idx + 1) * 4])
        pal[idx] = (r, g, b, 255)
    return pal


def decode_bmp(bmp_data: bytes, pal):
    res, w, h, x, y, sz, fl = struct.unpack("<BhhhhIB", bmp_data[:14])
    pixels = bmp_data[14:]
    stride = w if (w % 4 == 0) else (w - (w % 4) + 4)
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    idx_map = np.zeros((h, w), dtype=np.uint8)
    for dst_y, src_y in enumerate(range(h - 1, -1, -1)):
        row = pixels[src_y * stride:src_y * stride + w]
        for dst_x in range(w):
            cidx = row[dst_x]
            idx_map[dst_y, dst_x] = cidx
            rgba[dst_y, dst_x] = pal[cidx]
    return {"w": w, "h": h, "x": x, "y": y, "flags": fl, "rgba": rgba, "idx_map": idx_map}


def decode_zmap(zdata: bytes):
    zw, zh, zs, *_ = struct.unpack("<hhhihh", zdata[:14])
    if zs * zh * 2 != len(zdata) - 14 or zw == 0 or zh == 0:
        return None
    zraw = np.frombuffer(zdata[14:], dtype=np.uint16).reshape((zh, zs))[:, :zw].copy()
    return np.flipud(zraw)


def zdrv_paint(dst_rgba: np.ndarray, dst_z: np.ndarray, src_rgba: np.ndarray, src_z: np.ndarray, x: int, y: int):
    h, w = src_rgba.shape[:2]
    dh, dw = dst_rgba.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(dw, x + w), min(dh, y + h)
    if x0 >= x1 or y0 >= y1:
        return
    sx0, sy0 = x0 - x, y0 - y
    sx1, sy1 = sx0 + (x1 - x0), sy0 + (y1 - y0)
    sub_sz = src_z[sy0:sy1, sx0:sx1]
    sub_dz = dst_z[y0:y1, x0:x1]
    mask = sub_dz >= sub_sz
    dst_rgba[y0:y1, x0:x1][mask] = src_rgba[sy0:sy1, sx0:sx1][mask]
    sub_dz[mask] = sub_sz[mask]


def main():
    groups = load_dat(DAT_PATH)
    bg_grp = next(g for g in groups if g["name"] == "background")
    tbl_grp = next(g for g in groups if g["name"] == "table")
    pal = build_palette(bg_grp["palette_raw"])

    tbl_dec = decode_bmp(tbl_grp["bmp_raw"], pal)
    tbl_z = decode_zmap(tbl_grp["zmap_raw"])
    tbl_xoff, tbl_yoff = tbl_dec["x"], tbl_dec["y"]

    # Map group -> component type from table_objects
    tobj = next(g for g in groups if g["name"] == "table_objects")["short_arrays"][0]
    obj_type_by_group = {}
    if tobj and tobj[0] == 1025:
        for i in range(1, len(tobj), 2):
            if i + 1 < len(tobj):
                obj_type_by_group[tobj[i + 1]] = TYPE_MAP.get(tobj[i], f"Type_{tobj[i]}")

    # Extract all UI box coordinates for clean background masking
    ui_boxes = {}
    for name in ("score1", "ballcount1", "player_number1"):
        arr = next(g for g in groups if g["name"] == name)["short_arrays"][0]
        ui_boxes[name] = {"x": arr[1], "y": arr[2], "w": arr[3], "h": arr[4]}
    for name in ("info_text_box", "mission_text_box"):
        sarrs = next(g for g in groups if g["name"] == name)["short_arrays"]
        for arr in sarrs:
            if arr[0] == 1500:
                ui_boxes[name] = {"x": arr[1], "y": arr[2], "w": arr[3], "h": arr[4]}

    # Save raw and clean background (idx==0 is black on vscreen since copy_bitmap ignores transparency)
    bg_dec = decode_bmp(bg_grp["bmp_raw"], pal)
    bg_img = Image.fromarray(bg_dec["rgba"], "RGBA")
    bg_img.save(REF_DIR / "background_raw.png")

    bg_clean = bg_dec["rgba"].copy()
    bg_zero_mask = (bg_dec["idx_map"] == 0)
    bg_clean[bg_zero_mask] = [0, 0, 0, 255]
    Image.fromarray(bg_clean, "RGBA").save(REF_DIR / "background_clean.png")

    # Save clean table & visible 365x416 table + zmap
    Image.fromarray(tbl_dec["rgba"], "RGBA").save(REF_DIR / "table_off_full.png")
    Image.fromarray(tbl_dec["rgba"][:416, :], "RGBA").save(REF_DIR / "table_off_visible.png")
    np.save(REF_DIR / "table_zmap.npy", tbl_z)
    z_vis = np.clip((0xFFFF - tbl_z) / 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(z_vis, "L").save(REF_DIR / "table_zmap_preview.png")

    # Extract all components & frames
    manifest = {
        "virtual_screen": {"width": 600, "height": 416},
        "target_scale": 12,
        "target_screen": {"width": 7200, "height": 4992},
        "table_origin": {"x": tbl_xoff, "y": tbl_yoff, "w": tbl_dec["w"], "h": tbl_dec["h"], "visible_h": 416},
        "background_origin": {"x": bg_dec["x"], "y": bg_dec["y"], "w": bg_dec["w"], "h": bg_dec["h"]},
        "ui_boxes": ui_boxes,
        "components": [],
    }

    # Buffers for full-table composite views
    all_lights_rgba = tbl_dec["rgba"].copy()
    all_lights_z = tbl_z.copy()
    full_rest_rgba = tbl_dec["rgba"].copy()
    full_rest_z = tbl_z.copy()
    full_active_rgba = tbl_dec["rgba"].copy()
    full_active_z = tbl_z.copy()

    i = 0
    while i < len(groups):
        g = groups[i]
        if not g["bmp_raw"]:
            i += 1
            continue

        sarr = g["short_arrays"][0] if g["short_arrays"] else None
        states = sarr[1] if (sarr and sarr[0] == 100 and len(sarr) > 1) else (10 if g["name"] == "font1" else 1)

        if g["name"] == "background":
            ctype = "SidebarBackground"
        elif g["name"] == "table":
            ctype = "TablePlayfield"
        elif g["name"] == "ball":
            ctype = "TBall"
        elif g["name"] == "font1":
            ctype = "ScoreDigitsFont"
        else:
            ctype = obj_type_by_group.get(g["index"], "Other")

        frames_data = []
        for f_idx in range(states):
            fg = groups[i + f_idx]
            if not fg["bmp_raw"]:
                continue
            dec = decode_bmp(fg["bmp_raw"], pal)
            z = decode_zmap(fg["zmap_raw"]) if fg["zmap_raw"] else None

            raw_stem = f"{fg['index']:03d}_{g['name'] or 'frame'}_f{f_idx:02d}"
            Image.fromarray(dec["rgba"], "RGBA").save(RAW_DIR / f"{raw_stem}.png")
            if z is not None:
                np.save(RAW_DIR / f"{raw_stem}_z.npy", z)

            rel_x = dec["x"] - tbl_xoff if ctype not in ("SidebarBackground", "ScoreDigitsFont", "TBall") else dec["x"]
            rel_y = dec["y"] - tbl_yoff if ctype not in ("SidebarBackground", "ScoreDigitsFont", "TBall") else dec["y"]

            frames_data.append({
                "group_index": fg["index"],
                "frame_index": f_idx,
                "raw_file": f"raw/{raw_stem}.png",
                "w": dec["w"],
                "h": dec["h"],
                "dat_x": dec["x"],
                "dat_y": dec["y"],
                "rel_x": rel_x,
                "rel_y": rel_y,
                "dec": dec,
                "z": z,
            })

        # Compute unified bounding box across all frames of this component
        if frames_data:
            ux0 = min(fd["rel_x"] for fd in frames_data)
            uy0 = min(fd["rel_y"] for fd in frames_data)
            ux1 = max(fd["rel_x"] + fd["w"] for fd in frames_data)
            uy1 = max(fd["rel_y"] + fd["h"] for fd in frames_data)
            uw, uh = ux1 - ux0, uy1 - uy0

            # Save unified-pivot PNGs for multi-frame / table-positioned components
            comp_slug = f"{g['index']:03d}_{g['name']}_{ctype}"
            unified_frames_meta = []
            if len(frames_data) > 1 and ctype not in ("TBall", "ScoreDigitsFont"):
                cdir = UNIFIED_DIR / comp_slug
                cdir.mkdir(parents=True, exist_ok=True)
                for fd in frames_data:
                    canvas = np.zeros((uh, uw, 4), dtype=np.uint8)
                    ox = fd["rel_x"] - ux0
                    oy = fd["rel_y"] - uy0
                    canvas[oy:oy + fd["h"], ox:ox + fd["w"]] = fd["dec"]["rgba"]
                    uf_path = cdir / f"f{fd['frame_index']:02d}.png"
                    Image.fromarray(canvas, "RGBA").save(uf_path)

                    if fd["z"] is not None:
                        zcanvas = np.full((uh, uw), 0xFFFF, dtype=np.uint16)
                        zcanvas[oy:oy + fd["h"], ox:ox + fd["w"]] = fd["z"]
                        np.save(cdir / f"f{fd['frame_index']:02d}_z.npy", zcanvas)
                    unified_frames_meta.append({
                        "frame_index": fd["frame_index"],
                        "unified_file": f"unified/{comp_slug}/f{fd['frame_index']:02d}.png",
                        "ox": ox,
                        "oy": oy,
                    })

            # Composite onto reference full-table views
            if ctype == "TLight":
                fd = frames_data[0]
                if fd["z"] is not None:
                    zdrv_paint(all_lights_rgba, all_lights_z, fd["dec"]["rgba"], fd["z"], fd["rel_x"], fd["rel_y"])
                    zdrv_paint(full_active_rgba, full_active_z, fd["dec"]["rgba"], fd["z"], fd["rel_x"], fd["rel_y"])
            elif ctype in ("TFlipperL", "TFlipperR", "TBumper", "TPlunger", "TFlagSpinner", "TGate", "TBlocker", "TPopupTarget", "TSoloTarget"):
                fd0 = frames_data[0]
                if fd0["z"] is not None:
                    zdrv_paint(full_rest_rgba, full_rest_z, fd0["dec"]["rgba"], fd0["z"], fd0["rel_x"], fd0["rel_y"])
                    # Active state: pick brightest/last frame for active preview
                    fda = frames_data[1] if ctype == "TBumper" and len(frames_data) > 1 else fd0
                    zdrv_paint(full_active_rgba, full_active_z, fda["dec"]["rgba"], fda["z"], fda["rel_x"], fda["rel_y"])

            manifest["components"].append({
                "group_index": g["index"],
                "name": g["name"],
                "type": ctype,
                "frame_count": len(frames_data),
                "unified_bbox": {"x": ux0, "y": uy0, "w": uw, "h": uh},
                "frames": [
                    {
                        k: v for k, v in fd.items() if k not in ("dec", "z")
                    } for fd in frames_data
                ],
                "unified_frames": unified_frames_meta,
            })

        i += states

    Image.fromarray(all_lights_rgba, "RGBA").save(REF_DIR / "table_all_lights_on.png")
    Image.fromarray(all_lights_rgba[:416, :], "RGBA").save(REF_DIR / "table_all_lights_on_visible.png")
    Image.fromarray(full_rest_rgba[:416, :], "RGBA").save(REF_DIR / "table_rest_assembled.png")
    Image.fromarray(full_active_rgba[:416, :], "RGBA").save(REF_DIR / "table_active_assembled.png")

    # Full 600x416 composite (rest + clean sidebar)
    vscreen_clean = np.zeros((416, 600, 4), dtype=np.uint8)
    vscreen_clean[:, :, 3] = 255
    vscreen_clean[:, :365] = full_rest_rgba[:416, :]
    vscreen_clean[bg_dec["y"]:bg_dec["y"] + bg_dec["h"], bg_dec["x"]:bg_dec["x"] + bg_dec["w"]] = bg_clean
    Image.fromarray(vscreen_clean, "RGBA").save(REF_DIR / "vscreen_600x416_rest.png")

    with open(ASSETS_DIR / "sprites_manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print(f"Extracted {len(manifest['components'])} components successfully!")
    print("References saved in:", REF_DIR)


if __name__ == "__main__":
    main()
