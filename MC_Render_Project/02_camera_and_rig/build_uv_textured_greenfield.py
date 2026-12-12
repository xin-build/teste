import argparse
import json
import os
import struct
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
from mca_to_obj_exporter import NBTReader, classify_mc_block_material

TEX_DIR = PROJ_DIR / "01_inputs" / "mc_pixel_textures"
REG_DIR = PROJ_DIR / "01_inputs" / "saves_and_schems" / "Greenfield" / "region"
OUT_OBJ_DIR = PROJ_DIR / "01_inputs" / "saves_and_schems"


# ==============================================================================
# 1. Crisp 16x16 Architectural & PBR-Ready Minecraft Block Textures + Emit Masks
# ==============================================================================
def make_mc_pixel_texture(name, pattern_fn, size_blocks=4):
    px_w = 16 * size_blocks
    grid = np.zeros((px_w, px_w, 3), dtype=np.uint8)
    np.random.seed(abs(hash(name)) % 10000)
    for y in range(px_w):
        for x in range(px_w):
            bx, by = x // 16, y // 16
            lx, ly = x % 16, y % 16
            grid[y, x] = pattern_fn(bx, by, lx, ly)  # BGR
    crisp = cv2.resize(grid, (px_w * 4, px_w * 4), interpolation=cv2.INTER_NEAREST)
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    out_p = TEX_DIR / f"{name}.png"
    cv2.imwrite(str(out_p), crisp)
    return out_p


def pat_skyscraper_white(bx, by, lx, ly):
    n = np.random.randint(-4, 5)
    if lx == 0 or ly == 0:
        base = (158, 162, 166)
    elif lx == 15 or ly == 15:
        base = (210, 214, 218)
    elif lx == 8 or ly == 8:
        base = (186, 190, 194)
    else:
        base = (198, 202, 206)
    return tuple(int(np.clip(c + n, 0, 255)) for c in base)


def pat_dark_steel(bx, by, lx, ly):
    n = np.random.randint(-3, 4)
    if lx == 0 or ly == 0:
        base = (20, 18, 17)
    elif lx == 15 or ly == 15:
        base = (44, 41, 38)
    else:
        base = (30, 28, 26)
    return tuple(int(np.clip(c + n, 0, 255)) for c in base)


def pat_cyber_steel(bx, by, lx, ly):
    n = np.random.randint(-4, 5)
    if lx in (0, 15) or ly in (0, 15):
        base = (34, 26, 20)
    elif lx == 8 or ly == 8:
        base = (58, 46, 36)
    else:
        base = (72, 56, 42)  # cool dark blue-slate cladding (BGR)
    return tuple(int(np.clip(c + n, 0, 255)) for c in base)


def _glass_window_color(bx, by, seed_off=0):
    # Deterministic ~32% office window lighting pattern (crisp dark curtain-wall sky contrast!)
    h = (bx * 43 + by * 97 + seed_off * 13 + (bx // 2) * 19) % 31
    if h < 5:
        return (110, 195, 255)  # warm 3200K golden-amber lit office (BGR)
    elif h < 9:
        return (255, 225, 130)  # cool cyan-white lit office (BGR)
    elif h == 9:
        return (235, 240, 248)  # neutral daylight office
    return None


def pat_dark_glass(bx, by, lx, ly):
    if lx in (0, 15) or ly in (0, 15):
        return (14, 13, 12)
    if lx in (1, 14) or ly in (1, 14):
        return (24, 21, 19)
    win = _glass_window_color(bx, by, 0)
    if win is not None and (3 <= lx <= 12) and (3 <= ly <= 12):
        return win
    if (lx + ly) in (6, 7) and 3 <= lx <= 9:
        return (62, 48, 34)
    return (34, 25, 18)


def pat_dark_glass_emit(bx, by, lx, ly):
    if lx in (0, 1, 14, 15) or ly in (0, 1, 14, 15):
        return (0, 0, 0)
    win = _glass_window_color(bx, by, 0)
    if win is not None and (3 <= lx <= 12) and (3 <= ly <= 12):
        edge = (lx in (3, 12) or ly in (3, 12))
        return tuple(int(c * (0.68 if edge else 1.0)) for c in win)
    return (0, 0, 0)


def pat_glass_facade(bx, by, lx, ly):
    if lx in (0, 15) or ly in (0, 15):
        return (38, 36, 35)
    win = _glass_window_color(bx, by, 5)
    if win is not None and (3 <= lx <= 12) and (3 <= ly <= 12):
        return win
    if (lx + ly) in (6, 7) and lx > 2 and ly > 2:
        return (130, 112, 90)
    return (78, 60, 44)


def pat_glass_facade_emit(bx, by, lx, ly):
    if lx in (0, 1, 14, 15) or ly in (0, 1, 14, 15):
        return (0, 0, 0)
    win = _glass_window_color(bx, by, 5)
    if win is not None and (3 <= lx <= 12) and (3 <= ly <= 12):
        return win
    return (0, 0, 0)


def pat_neon_stained(bx, by, lx, ly):
    if lx in (0, 15) or ly in (0, 15):
        return (26, 20, 34)
    if (bx + by) % 2 == 0:
        return (72, 165, 235)
    return (88, 68, 215)


def pat_emissive_warm(bx, by, lx, ly):
    if lx in (0, 15) or ly in (0, 15):
        return (95, 145, 200)
    elif (3 <= lx <= 12) and (3 <= ly <= 12):
        return (180, 228, 255)
    return (135, 195, 248)


def pat_emissive_cyan(bx, by, lx, ly):
    if lx in (0, 15) or ly in (0, 15):
        return (180, 140, 75)
    elif (3 <= lx <= 12) and (3 <= ly <= 12):
        return (255, 245, 200)
    return (242, 205, 125)


def pat_warm_brick(bx, by, lx, ly):
    # Subtle refined architectural masonry (not garish bright-orange stripes!)
    n = np.random.randint(-5, 6)
    row = ly // 4
    mortar_y = (ly % 4 == 0)
    offset_x = (row % 2) * 4
    mortar_x = ((lx + offset_x) % 8 == 0)
    if mortar_y or mortar_x:
        base = (82, 80, 84)
    else:
        brick_var = ((row * 3 + (lx + offset_x) // 8) % 3) * 7 - 7
        base = (52 + brick_var, 62 + brick_var, 108 + brick_var)
    return tuple(int(np.clip(c + n, 0, 255)) for c in base)


def pat_wood_timber(bx, by, lx, ly):
    n = np.random.randint(-5, 6)
    row = ly // 4
    if ly % 4 == 0 or ((lx + row * 7) % 16 == 0):
        base = (38, 56, 80)
    else:
        base = (56, 80, 112)
    return tuple(int(np.clip(c + n, 0, 255)) for c in base)


def pat_foliage(bx, by, lx, ly):
    n = np.random.randint(-10, 11)
    base = (42, 88, 44) if ((lx * 3 + ly * 5) % 4 != 0) else (28, 60, 30)
    return tuple(int(np.clip(c + n, 0, 255)) for c in base)


def pat_water(bx, by, lx, ly):
    wave = 14 if ((lx + ly // 2) % 6 in (0, 1)) else 0
    return (148 + wave, 82 + wave, 22)


def pat_snow_accent(bx, by, lx, ly):
    n = np.random.randint(-4, 5)
    base = (242, 236, 230)
    return tuple(int(np.clip(c + n, 0, 255)) for c in base)


def pat_stone_bricks(bx, by, lx, ly):
    n = np.random.randint(-5, 6)
    row = ly // 8
    if ly % 8 == 0 or ((lx + row * 8) % 16 == 0):
        base = (64, 63, 62)
    elif ly % 8 == 1 or ((lx + row * 8) % 16 == 1):
        base = (118, 116, 114)
    else:
        base = (94, 93, 91)
    return tuple(int(np.clip(c + n, 0, 255)) for c in base)


SKIP_SUBSTRINGS = (
    "air", "barrier", "light", "button", "rail", "redstone_wire", "lever",
    "pressure_plate", "sign", "banner", "head", "skull", "carpet", "string",
    "tripwire", "ladder", "scaffolding", "flower", "tulip", "dandelion",
    "poppy", "orchid", "allium", "cornflower", "lily", "sapling", "dead_bush",
    "seagrass", "kelp", "repeater", "comparator", "flower_pot", "door", "tall_grass",
    "fern", "vine", "web",
)


def classify_clean_block_material(block_name: str):
    name = block_name.replace("minecraft:", "").lower()
    if any(k in name for k in SKIP_SUBSTRINGS):
        if not any(e in name for e in ("lantern", "redstone_lamp", "torch")):
            return None
    if any(k in name for k in ("sea_lantern", "end_rod", "beacon", "verdant_froglight", "pearlescent_froglight")):
        return "MAT_EMISSIVE_CYAN"
    if any(k in name for k in ("glowstone", "lantern", "torch", "redstone_lamp", "shroomlight", "ochre_froglight", "jack_o_lantern", "lava")):
        return "MAT_EMISSIVE_WARM"
    if "water" in name:
        return "MAT_WATER"
    if any(k in name for k in ("snow", "packed_ice", "blue_ice")):
        return "MAT_SNOW_ACCENT"
    if any(k in name for k in ("red_stained_glass", "orange_stained_glass", "yellow_stained_glass", "magenta_stained_glass", "pink_stained_glass", "redstone_block")):
        return "MAT_NEON_STAINED_GLASS"
    if any(k in name for k in ("black_stained_glass", "gray_stained_glass", "blue_stained_glass", "cyan_stained_glass", "light_blue_stained_glass", "purple_stained_glass", "tinted_glass")):
        return "MAT_DARK_GLASS"
    if "glass" in name or "ice" in name:
        return "MAT_GLASS_FACADE"
    if any(k in name for k in (
        "black_concrete", "gray_concrete", "black_terracotta", "gray_terracotta",
        "cyan_terracotta", "black_wool", "obsidian", "netherite", "deepslate",
        "basalt", "blackstone", "anvil", "coal_block",
    )):
        return "MAT_DARK_ASPHALT_STEEL"
    if any(k in name for k in (
        "light_gray_concrete", "white_concrete", "white_terracotta", "light_gray_terracotta",
        "quartz", "white_wool", "light_gray_wool", "smooth_sandstone", "sandstone",
        "bone_block", "iron_block", "end_stone", "diorite",
    )):
        return "MAT_SKYSCRAPER_WHITE"
    if any(k in name for k in ("blue_terracotta", "blue_concrete", "light_blue_concrete", "cyan_concrete", "prismarine", "purpur")):
        return "MAT_CYBER_STEEL"
    if any(k in name for k in ("stone_brick", "smooth_stone", "cobblestone", "andesite", "gray_wool", "gravel")):
        return "MAT_STONE_NEUTRAL"
    if any(k in name for k in ("grass_block", "podzol", "leaves", "moss", "azalea")):
        return "MAT_FOLIAGE"
    if any(k in name for k in ("brick", "granite", "terracotta", "copper", "red_sandstone")):
        return "MAT_WARM_BRICK"
    if any(k in name for k in ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "planks", "log", "wood")):
        return "MAT_WOOD_TIMBER"
    return "MAT_STONE_NEUTRAL"


MAT_NAMES = [
    "AIR",
    "MAT_SKYSCRAPER_WHITE",
    "MAT_DARK_ASPHALT_STEEL",
    "MAT_CYBER_STEEL",
    "MAT_DARK_GLASS",
    "MAT_GLASS_FACADE",
    "MAT_NEON_STAINED_GLASS",
    "MAT_EMISSIVE_WARM",
    "MAT_EMISSIVE_CYAN",
    "MAT_WARM_BRICK",
    "MAT_WOOD_TIMBER",
    "MAT_FOLIAGE",
    "MAT_WATER",
    "MAT_SNOW_ACCENT",
    "MAT_STONE_NEUTRAL",
]
MAT_TO_ID = {name: i for i, name in enumerate(MAT_NAMES)}


def decode_section_1_17(sec):
    palette = sec.get("Palette")
    block_states = sec.get("BlockStates")
    if not palette or block_states is None:
        return None
    pal_ids = []
    for entry in palette:
        bname = entry.get("Name", "minecraft:air")
        mname = classify_clean_block_material(bname)
        pal_ids.append(MAT_TO_ID[mname] if mname else 0)
    if len(pal_ids) == 1:
        if pal_ids[0] == 0:
            return None
        return np.full((16, 16, 16), pal_ids[0], dtype=np.uint8)

    bits = max(4, (len(pal_ids) - 1).bit_length())
    entries_per_long = 64 // bits
    mask = (1 << bits) - 1
    indices = np.zeros(4096, dtype=np.int32)
    idx = 0
    for lval in block_states:
        uval = lval & 0xFFFFFFFFFFFFFFFF
        for _ in range(entries_per_long):
            if idx >= 4096:
                break
            indices[idx] = uval & mask
            uval >>= bits
            idx += 1
    pal_arr = np.array(pal_ids, dtype=np.uint8)
    indices = np.clip(indices, 0, len(pal_arr) - 1)
    sec_yvzx = pal_arr[indices].reshape((16, 16, 16))
    return np.transpose(sec_yvzx, (2, 0, 1))


def greedy_mesh_2d(slice_2d):
    if not np.any(slice_2d):
        return []
    h, w = slice_2d.shape
    visited = np.zeros((h, w), dtype=bool)
    rects = []
    ys, xs = np.nonzero(slice_2d)
    for y, x in zip(ys.tolist(), xs.tolist()):
        if visited[y, x]:
            continue
        mat = int(slice_2d[y, x])
        w_len = 1
        while x + w_len < w and slice_2d[y, x + w_len] == mat and not visited[y, x + w_len]:
            w_len += 1
        h_len = 1
        while y + h_len < h:
            row_slice = slice_2d[y + h_len, x : x + w_len]
            vis_slice = visited[y + h_len, x : x + w_len]
            if np.any(row_slice != mat) or np.any(vis_slice):
                break
            h_len += 1
        visited[y : y + h_len, x : x + w_len] = True
        rects.append((x, y, w_len, h_len, mat))
    return rects


def main():
    parser = argparse.ArgumentParser(description="Export Expanded Multi-District UV-Textured Greenfield City OBJ")
    parser.add_argument("--preset", type=str, default="local", choices=["local", "colab_max", "custom"])
    parser.add_argument("--cx-min", type=int, default=-22)
    parser.add_argument("--cx-max", type=int, default=48)
    parser.add_argument("--cz-min", type=int, default=-60)
    parser.add_argument("--cz-max", type=int, default=12)
    parser.add_argument("--y-min", type=int, default=45)
    parser.add_argument("--y-max", type=int, default=255)
    parser.add_argument("--out-name", type=str, default="Greenfield_Downtown_Expanded_Textured")
    args = parser.parse_args()

    if args.preset == "colab_max":
        # Full 9-region megacity footprint (1536 x 1536 blocks!)
        CX_MIN, CX_MAX, CZ_MIN, CZ_MAX = -32, 63, -64, 31
    else:
        # Local multi-district footprint (1136 x 1168 blocks: Suburban Village, North Bay/Bridges, Downtown Canyon, Eaglepoint, OldGeorgetown, Stadium edge)
        CX_MIN, CX_MAX = args.cx_min, args.cx_max
        CZ_MIN, CZ_MAX = args.cz_min, args.cz_max

    t0 = time.time()
    print("1. Generating 16 crisp 16x16 PBR Minecraft block textures & emissive masks...")
    make_mc_pixel_texture("MAT_SKYSCRAPER_WHITE", pat_skyscraper_white)
    make_mc_pixel_texture("MAT_DARK_ASPHALT_STEEL", pat_dark_steel)
    make_mc_pixel_texture("MAT_CYBER_STEEL", pat_cyber_steel)
    make_mc_pixel_texture("MAT_DARK_GLASS", pat_dark_glass)
    make_mc_pixel_texture("MAT_DARK_GLASS_EMIT", pat_dark_glass_emit)
    make_mc_pixel_texture("MAT_GLASS_FACADE", pat_glass_facade)
    make_mc_pixel_texture("MAT_GLASS_FACADE_EMIT", pat_glass_facade_emit)
    make_mc_pixel_texture("MAT_NEON_STAINED_GLASS", pat_neon_stained)
    make_mc_pixel_texture("MAT_EMISSIVE_WARM", pat_emissive_warm)
    make_mc_pixel_texture("MAT_EMISSIVE_CYAN", pat_emissive_cyan)
    make_mc_pixel_texture("MAT_WARM_BRICK", pat_warm_brick)
    make_mc_pixel_texture("MAT_WOOD_TIMBER", pat_wood_timber)
    make_mc_pixel_texture("MAT_FOLIAGE", pat_foliage)
    make_mc_pixel_texture("MAT_WATER", pat_water)
    make_mc_pixel_texture("MAT_SNOW_ACCENT", pat_snow_accent)
    make_mc_pixel_texture("MAT_STONE_NEUTRAL", pat_stone_bricks)
    make_mc_pixel_texture("MAT_EMISSIVE_LIGHT", pat_emissive_warm)

    Y_MIN, Y_MAX = args.y_min, args.y_max
    NX = (CX_MAX - CX_MIN + 1) * 16
    NZ = (CZ_MAX - CZ_MIN + 1) * 16
    NY = Y_MAX - Y_MIN + 1
    print(f"2. Decoding chunks CX={CX_MIN}..{CX_MAX}, CZ={CZ_MIN}..{CZ_MAX}, Y={Y_MIN}..{Y_MAX} -> Grid {NX}x{NY}x{NZ} ({(CX_MAX-CX_MIN+1)*(CZ_MAX-CZ_MIN+1)} chunks)...")

    grid = np.zeros((NX, NY, NZ), dtype=np.uint8)
    mca_cache = {}
    loaded_chunks = 0

    for cx in range(CX_MIN, CX_MAX + 1):
        for cz in range(CZ_MIN, CZ_MAX + 1):
            rx, rz = cx >> 5, cz >> 5
            rkey = (rx, rz)
            if rkey not in mca_cache:
                rp = REG_DIR / f"r.{rx}.{rz}.mca"
                mca_cache[rkey] = rp.read_bytes() if rp.exists() else None
            mca_bytes = mca_cache[rkey]
            if not mca_bytes:
                continue
            header_idx = 4 * ((cx & 31) + (cz & 31) * 32)
            loc = struct.unpack_from(">I", mca_bytes, header_idx)[0]
            offset_sectors = loc >> 8
            if offset_sectors == 0:
                continue
            byte_offset = offset_sectors * 4096
            length, _ = struct.unpack_from(">IB", mca_bytes, byte_offset)
            comp_data = mca_bytes[byte_offset + 5 : byte_offset + 4 + length]
            raw_nbt = zlib.decompress(comp_data)
            root = NBTReader(raw_nbt).parse_root()
            level = root.get("Level", root)
            loaded_chunks += 1
            gx0 = (cx - CX_MIN) * 16
            gz0 = (cz - CZ_MIN) * 16
            for sec in level.get("Sections", []):
                sy = sec.get("Y", -1)
                y_base = sy * 16
                if y_base + 15 < Y_MIN or y_base > Y_MAX:
                    continue
                arr_xyz = decode_section_1_17(sec)
                if arr_xyz is None:
                    continue
                y0_local = max(0, Y_MIN - y_base)
                y1_local = min(15, Y_MAX - y_base)
                grid[gx0 : gx0 + 16, (y_base + y0_local - Y_MIN) : (y_base + y1_local + 1 - Y_MIN), gz0 : gz0 + 16] = arr_xyz[:, y0_local : y1_local + 1, :]

    # Optimization: Seal subsurface air pockets (subways/basements below street Y=61) EXCEPT open river/bay water columns!
    # Also make water semi-transparent boundary (only render water top/bottom/air-exposed faces, NOT internal stone-water interfaces except riverbed!)
    water_id = MAT_TO_ID["MAT_WATER"]
    stone_id = MAT_TO_ID["MAT_DARK_ASPHALT_STEEL"]
    y_street = 61 - Y_MIN
    if y_street > 2:
        has_water_above = np.any(grid[:, y_street:, :] == water_id, axis=1)
        sub_slice = grid[:, :y_street, :]
        mask_fill = (sub_slice == 0) & (~has_water_above[:, None, :])
        sub_slice[mask_fill] = stone_id
        # Also remove invisible lower ground strata under dry land (seal Y=0..14 under Y_MIN..59 -> saves millions of buried quads)
        dry_fill = ~has_water_above[:, None, :]
        y_seal = max(0, 58 - Y_MIN)
        if y_seal > 1:
            sub_low = grid[:, :y_seal, :]
            sub_low[(sub_low != 0) & dry_fill] = stone_id

    # Embed authentic glowing underwater sea-lantern stepped grid patterns on the riverbed of North Bay Canal
    # (Deep open channel WX=92..154, WZ=-936..-776 & WX=330..430, WZ=-830..-710 -> Shot 10A!)
    wx0_abs = CX_MIN * 16
    wz0_abs = CZ_MIN * 16
    cyan_id = MAT_TO_ID["MAT_EMISSIVE_CYAN"]
    steel_id = MAT_TO_ID["MAT_DARK_ASPHALT_STEEL"]
    for rx0, rx1, rz0, rz1 in [(92, 154, -936, -776), (330, 430, -830, -710)]:
        u_x0 = max(0, rx0 - wx0_abs)
        u_x1 = min(NX, rx1 - wx0_abs)
        u_z0 = max(0, rz0 - wz0_abs)
        u_z1 = min(NZ, rz1 - wz0_abs)
        if u_x1 > u_x0 and u_z1 > u_z0:
            for gx in range(u_x0, u_x1):
                for gz in range(u_z0, u_z1):
                    col = grid[gx, :, gz]
                    water_ys = np.nonzero(col == water_id)[0]
                    if len(water_ys) >= 5:
                        bed_y = max(0, int(water_ys[0]) - 1)
                        # Stepped glowing underwater sea-lantern strips like AE reference Shot 10A!
                        if ((gx % 6 in (0, 1)) and (gz % 4 in (0, 1))) or ((gx + gz) % 7 == 0):
                            grid[gx, bed_y, gz] = cyan_id
                        elif (gx % 3 == 0) and (gz % 3 == 0):
                            grid[gx, min(bed_y + 1, int(water_ys[-1]) - 3), gz] = cyan_id
                        else:
                            grid[gx, bed_y, gz] = steel_id

    print(f"   Decoded {loaded_chunks} chunks in {time.time()-t0:.1f}s! Non-air voxels: {int(np.count_nonzero(grid)):,}")

    print("3. Running Vectorized 3D Greedy Mesher (preserving exposed faces only)...")
    t_mesh = time.time()
    padded = np.pad(grid, 1, mode="constant", constant_values=0)
    core = padded[1:-1, 1:-1, 1:-1]
    # Note: Treat water-to-solid interfaces cleanly: water faces adjacent to water are culled; solid faces only rendered vs AIR or WATER!
    is_air_or_water = (padded == 0) | (padded == water_id)
    faces_by_mat = {i: [] for i in range(1, len(MAT_NAMES))}
    s_uv = 0.25

    def add_slice_faces(mask_2d, fn_quad_uv):
        for a, b, da, db, mat in greedy_mesh_2d(mask_2d):
            faces_by_mat[mat].append(fn_quad_uv(a, b, da, db))

    for x in range(NX):
        cur = core[x, :, :]
        # +X neighbor
        nb_px = padded[x + 2, 1:-1, 1:-1]
        vis_px = (cur != 0) & (((cur != water_id) & is_air_or_water[x + 2, 1:-1, 1:-1] & (cur != nb_px)) | ((cur == water_id) & (nb_px == 0)))
        if np.any(vis_px):
            m = np.where(vis_px, cur, 0)
            for z0, y0, dz, dy, mat in greedy_mesh_2d(m):
                faces_by_mat[mat].append((
                    [(x+1, y0, z0), (x+1, y0+dy, z0), (x+1, y0+dy, z0+dz), (x+1, y0, z0+dz)],
                    [(z0*s_uv, y0*s_uv), (z0*s_uv, (y0+dy)*s_uv), ((z0+dz)*s_uv, (y0+dy)*s_uv), ((z0+dz)*s_uv, y0*s_uv)]
                ))
        nb_nx = padded[x, 1:-1, 1:-1]
        vis_nx = (cur != 0) & (((cur != water_id) & is_air_or_water[x, 1:-1, 1:-1] & (cur != nb_nx)) | ((cur == water_id) & (nb_nx == 0)))
        if np.any(vis_nx):
            m = np.where(vis_nx, cur, 0)
            for z0, y0, dz, dy, mat in greedy_mesh_2d(m):
                faces_by_mat[mat].append((
                    [(x, y0, z0+dz), (x, y0+dy, z0+dz), (x, y0+dy, z0), (x, y0, z0)],
                    [((z0+dz)*s_uv, y0*s_uv), ((z0+dz)*s_uv, (y0+dy)*s_uv), (z0*s_uv, (y0+dy)*s_uv), (z0*s_uv, y0*s_uv)]
                ))

    for y in range(NY):
        cur = core[:, y, :]
        nb_py = padded[1:-1, y + 2, 1:-1]
        vis_py = (cur != 0) & (((cur != water_id) & is_air_or_water[1:-1, y + 2, 1:-1] & (cur != nb_py)) | ((cur == water_id) & (nb_py == 0)))
        if np.any(vis_py):
            m = np.where(vis_py, cur, 0)
            for z0, x0, dz, dx, mat in greedy_mesh_2d(m):
                faces_by_mat[mat].append((
                    [(x0, y+1, z0+dz), (x0+dx, y+1, z0+dz), (x0+dx, y+1, z0), (x0, y+1, z0)],
                    [(x0*s_uv, (z0+dz)*s_uv), ((x0+dx)*s_uv, (z0+dz)*s_uv), ((x0+dx)*s_uv, z0*s_uv), (x0*s_uv, z0*s_uv)]
                ))
        nb_ny = padded[1:-1, y, 1:-1]
        # Skip y==0 downward baseplate faces to save pointless ground bottom quads
        if y > 0:
            vis_ny = (cur != 0) & (((cur != water_id) & is_air_or_water[1:-1, y, 1:-1] & (cur != nb_ny)) | ((cur == water_id) & (nb_ny == 0)))
            if np.any(vis_ny):
                m = np.where(vis_ny, cur, 0)
                for z0, x0, dz, dx, mat in greedy_mesh_2d(m):
                    faces_by_mat[mat].append((
                        [(x0, y, z0), (x0+dx, y, z0), (x0+dx, y, z0+dz), (x0, y, z0+dz)],
                        [(x0*s_uv, z0*s_uv), ((x0+dx)*s_uv, z0*s_uv), ((x0+dx)*s_uv, (z0+dz)*s_uv), (x0*s_uv, (z0+dz)*s_uv)]
                    ))

    for z in range(NZ):
        cur = core[:, :, z]
        nb_pz = padded[1:-1, 1:-1, z + 2]
        vis_pz = (cur != 0) & (((cur != water_id) & is_air_or_water[1:-1, 1:-1, z + 2] & (cur != nb_pz)) | ((cur == water_id) & (nb_pz == 0)))
        if np.any(vis_pz):
            m = np.where(vis_pz, cur, 0)
            for y0, x0, dy, dx, mat in greedy_mesh_2d(m):
                faces_by_mat[mat].append((
                    [(x0, y0, z+1), (x0+dx, y0, z+1), (x0+dx, y0+dy, z+1), (x0, y0+dy, z+1)],
                    [(x0*s_uv, y0*s_uv), ((x0+dx)*s_uv, y0*s_uv), ((x0+dx)*s_uv, (y0+dy)*s_uv), (x0*s_uv, (y0+dy)*s_uv)]
                ))
        nb_nz = padded[1:-1, 1:-1, z]
        vis_nz = (cur != 0) & (((cur != water_id) & is_air_or_water[1:-1, 1:-1, z] & (cur != nb_nz)) | ((cur == water_id) & (nb_nz == 0)))
        if np.any(vis_nz):
            m = np.where(vis_nz, cur, 0)
            for y0, x0, dy, dx, mat in greedy_mesh_2d(m):
                faces_by_mat[mat].append((
                    [(x0+dx, y0, z), (x0, y0, z), (x0, y0+dy, z), (x0+dx, y0+dy, z)],
                    [((x0+dx)*s_uv, y0*s_uv), (x0*s_uv, y0*s_uv), (x0*s_uv, (y0+dy)*s_uv), ((x0+dx)*s_uv, (y0+dy)*s_uv)]
                ))

    total_quads = sum(len(q) for q in faces_by_mat.values())
    print(f"   Greedy meshed {total_quads:,} quads in {time.time()-t_mesh:.1f}s")

    OUT_OBJ_DIR.mkdir(parents=True, exist_ok=True)
    mtl_path = OUT_OBJ_DIR / f"{args.out_name}.mtl"
    with open(mtl_path, "w", encoding="utf-8") as mf:
        for mname in MAT_NAMES[1:]:
            mf.write(f"newmtl {mname}\n")
            mf.write("Kd 1.000 1.000 1.000\nKs 0.150 0.150 0.150\nNs 40.0\n")
            if "EMISSIVE" in mname:
                mf.write("Ke 0.900 0.950 1.000\n")
            mf.write(f"map_Kd ../mc_pixel_textures/{mname}.png\n\n")

    cx_mid, cz_mid = NX / 2.0, NZ / 2.0
    obj_path = OUT_OBJ_DIR / f"{args.out_name}.obj"
    with open(obj_path, "w", encoding="utf-8") as of:
        of.write(f"mtllib {args.out_name}.mtl\n")
        v_count = 1
        for mid, q_list in faces_by_mat.items():
            if not q_list:
                continue
            mname = MAT_NAMES[mid]
            of.write(f"o {mname}\nusemtl {mname}\n")
            v_lines, vt_lines, f_lines = [], [], []
            for quad, uvs in q_list:
                for (qx, qy, qz), (u, v) in zip(quad, uvs):
                    v_lines.append(f"v {qx - cx_mid:.1f} {qz - cz_mid:.1f} {qy:.1f}\n")
                    vt_lines.append(f"vt {u:.3f} {v:.3f}\n")
                f_lines.append(f"f {v_count}/{v_count} {v_count+1}/{v_count+1} {v_count+2}/{v_count+2} {v_count+3}/{v_count+3}\n")
                v_count += 4
            of.writelines(v_lines)
            of.writelines(vt_lines)
            of.writelines(f_lines)

    meta = {
        "preset": args.preset,
        "obj_file": str(obj_path),
        "mtl_file": str(mtl_path),
        "chunks_x": [CX_MIN, CX_MAX],
        "chunks_z": [CZ_MIN, CZ_MAX],
        "blocks_y": [Y_MIN, Y_MAX],
        "grid_size": [NX, NY, NZ],
        "loaded_chunks": loaded_chunks,
        "total_quads": total_quads,
        "obj_bounds_bl": {
            "x": [-cx_mid, cx_mid],
            "y": [-cz_mid, cz_mid],
            "z": [0.0, float(NY)],
        },
        "world_center_mc": [CX_MIN * 16 + cx_mid, Y_MIN, CZ_MIN * 16 + cz_mid],
    }
    meta_path = OUT_OBJ_DIR / f"{args.out_name}.meta.json"
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump(meta, mf, indent=2)

    print(f"4. Exported {obj_path.name} ({obj_path.stat().st_size / 1024 / 1024:.2f} MB) in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
