import json
from pathlib import Path
from PIL import Image

ROOT = Path(r"c:\Users\Meysam\Desktop\3D-Pinball Last Try")
OUT = ROOT / "assets" / "remaster_8k"
TILES_DIR = ROOT / "assets" / "tiles_in"
TILES_DIR.mkdir(parents=True, exist_ok=True)


def main():
    tbl = Image.open(OUT / "table_visible_12x_base.png").convert("RGBA")
    # Composite on pure black background for clean tile generation
    tbl_black = Image.new("RGBA", tbl.size, (0, 0, 0, 255))
    tbl_black.paste(tbl, (0, 0), tbl)
    tbl_rgb = tbl_black.convert("RGB")

    # 3 cols x 4 rows covering 4380 x 4992 with 1680 x 1680 tiles
    xs = [0, 1350, 2700]
    ys = [0, 1104, 2208, 3312]
    tw = th = 1680

    tile_specs = []
    for r, y0 in enumerate(ys):
        for c, x0 in enumerate(xs):
            crop = tbl_rgb.crop((x0, y0, x0 + tw, y0 + th))
            fname = f"table_r{r}_c{c}.png"
            crop.resize((1024, 1024), Image.Resampling.LANCZOS).save(TILES_DIR / fname)
            tile_specs.append({"name": fname, "x0": x0, "y0": y0, "w": tw, "h": th})

    # Sidebar upper artwork (2436 x 2436) -> 2x2 tiles of 1368 x 1368
    sb = Image.open(OUT / "background_12x_base.png").convert("RGB")
    sb_xs = [0, 1068]
    sb_ys = [0, 1068]
    sb_tw = 1368
    sb_specs = []
    for r, y0 in enumerate(sb_ys):
        for c, x0 in enumerate(sb_xs):
            crop = sb.crop((x0, y0, x0 + sb_tw, y0 + sb_tw))
            fname = f"sidebar_r{r}_c{c}.png"
            crop.resize((1024, 1024), Image.Resampling.LANCZOS).save(TILES_DIR / fname)
            sb_specs.append({"name": fname, "x0": x0, "y0": y0, "w": sb_tw, "h": sb_tw})

    with open(TILES_DIR / "tiles_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"table_tiles": tile_specs, "sidebar_tiles": sb_specs}, f, indent=2)
    print(f"Prepared {len(tile_specs)} table tiles and {len(sb_specs)} sidebar tiles.")


if __name__ == "__main__":
    main()
