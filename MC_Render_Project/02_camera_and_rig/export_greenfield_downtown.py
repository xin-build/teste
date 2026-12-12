import os
import zlib
import struct
import math
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/02_camera_and_rig")
from mca_to_obj_exporter import NBTReader, classify_mc_block_material

mca_path = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/saves_and_schems/Greenfield/region/r.0.-1.mca")
out_obj_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/saves_and_schems")

# Downtown warp is at X=141, Y=69, Z=-473 -> Chunk X = 141 // 16 = 8, Chunk Z = -473 // 16 = -30
# In region r.0.-1.mca, local chunk cx in 0..31 (world chunk 0..31), local cz in 0..31 (world chunk -32..-1)
# So world chunk (8, -30) is local (cx=8, cz=2) in r.0.-1.mca!
# Let's extract a 10x10 chunk downtown grid: cx in [4..13] (X: 64..223), cz in [0..9] (Z: -512..-353), Y in [62..220]

CX_MIN, CX_MAX = 4, 13
CZ_MIN, CZ_MAX = 0, 9
Y_MIN, Y_MAX = 62, 210

NX = (CX_MAX - CX_MIN + 1) * 16
NZ = (CZ_MAX - CZ_MIN + 1) * 16
NY = Y_MAX - Y_MIN + 1

# Material ID mapping
MAT_NAMES = [
    "AIR",
    "MAT_SKYSCRAPER_WHITE",
    "MAT_DARK_ASPHALT_STEEL",
    "MAT_GLASS_FACADE",
    "MAT_EMISSIVE_LIGHT",
    "MAT_WARM_BRICK",
    "MAT_WOOD_TIMBER",
    "MAT_FOLIAGE",
    "MAT_WATER",
    "MAT_STONE_NEUTRAL",
]
MAT_TO_ID = {name: i for i, name in enumerate(MAT_NAMES)}

grid = np.zeros((NX, NY, NZ), dtype=np.uint8)

with open(mca_path, "rb") as f:
    mca_bytes = f.read()


def decode_section_1_17(sec):
    palette = sec.get("Palette")
    block_states = sec.get("BlockStates")
    if not palette or block_states is None:
        return None
    pal_ids = []
    for entry in palette:
        bname = entry.get("Name", "minecraft:air")
        mname = classify_mc_block_material(bname)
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
        # unsigned 64-bit value
        uval = lval & 0xFFFFFFFFFFFFFFFF
        for _ in range(entries_per_long):
            if idx >= 4096:
                break
            indices[idx] = uval & mask
            uval >>= bits
            idx += 1
    pal_arr = np.array(pal_ids, dtype=np.uint8)
    indices = np.clip(indices, 0, len(pal_arr) - 1)
    # Minecraft section order is Y, Z, X (idx = y*256 + z*16 + x)
    sec_yvzx = pal_arr[indices].reshape((16, 16, 16))
    # Transpose from (Y, Z, X) to (X, Y, Z)
    return np.transpose(sec_yvzx, (2, 0, 1))


loaded_chunks = 0
for cx in range(CX_MIN, CX_MAX + 1):
    for cz in range(CZ_MIN, CZ_MAX + 1):
        header_idx = 4 * ((cx & 31) + (cz & 31) * 32)
        loc = struct.unpack_from(">I", mca_bytes, header_idx)[0]
        offset_sectors = loc >> 8
        if offset_sectors == 0:
            continue
        byte_offset = offset_sectors * 4096
        length, comp_type = struct.unpack_from(">IB", mca_bytes, byte_offset)
        comp_data = mca_bytes[byte_offset + 5 : byte_offset + 4 + length]
        raw_nbt = zlib.decompress(comp_data)
        root = NBTReader(raw_nbt).parse_root()
        level = root.get("Level", root)
        sections = level.get("Sections", [])
        loaded_chunks += 1
        for sec in sections:
            sy = sec.get("Y", -1)
            y_base = sy * 16
            if y_base + 15 < Y_MIN or y_base > Y_MAX:
                continue
            arr_xyz = decode_section_1_17(sec)
            if arr_xyz is None:
                continue
            gx0 = (cx - CX_MIN) * 16
            gz0 = (cz - CZ_MIN) * 16
            for ly in range(16):
                wy = y_base + ly
                if Y_MIN <= wy <= Y_MAX:
                    grid[gx0 : gx0 + 16, wy - Y_MIN, gz0 : gz0 + 16] = arr_xyz[:, ly, :]

print(f"Decoded {loaded_chunks} Greenfield Downtown chunks! Non-air blocks: {int(np.count_nonzero(grid)):,}")

# Vectorized face culling to emit only exposed surface quads
# Pad grid with 0 on all 6 sides
padded = np.pad(grid, 1, mode="constant", constant_values=0)
core = padded[1:-1, 1:-1, 1:-1]

# Directions: +X, -X, +Y, -Y, +Z, -Z
dirs = [
    ("px", padded[2:, 1:-1, 1:-1], [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
    ("nx", padded[:-2, 1:-1, 1:-1], [(0, 0, 1), (0, 1, 1), (0, 1, 0), (0, 0, 0)]),
    ("py", padded[1:-1, 2:, 1:-1], [(0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)]),
    ("ny", padded[1:-1, :-2, 1:-1], [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
    ("pz", padded[1:-1, 1:-1, 2:], [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
    ("nz", padded[1:-1, 1:-1, :-2], [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)]),
]

obj_path = out_obj_dir / "Greenfield_Downtown.obj"
mtl_path = out_obj_dir / "Greenfield_Downtown.mtl"

mtl_colors = {
    "MAT_SKYSCRAPER_WHITE": (0.88, 0.89, 0.91, 0.0),
    "MAT_DARK_ASPHALT_STEEL": (0.18, 0.20, 0.23, 0.0),
    "MAT_GLASS_FACADE": (0.28, 0.48, 0.68, 0.0),
    "MAT_EMISSIVE_LIGHT": (1.00, 0.92, 0.70, 10.0),
    "MAT_WARM_BRICK": (0.65, 0.34, 0.26, 0.0),
    "MAT_WOOD_TIMBER": (0.55, 0.40, 0.24, 0.0),
    "MAT_FOLIAGE": (0.24, 0.52, 0.22, 0.0),
    "MAT_WATER": (0.12, 0.35, 0.65, 0.0),
    "MAT_STONE_NEUTRAL": (0.52, 0.53, 0.55, 0.0),
}

with open(mtl_path, "w") as mf:
    for mname, (r, g, b, em) in mtl_colors.items():
        mf.write(f"newmtl {mname}\n")
        mf.write(f"Kd {r:.3f} {g:.3f} {b:.3f}\n")
        if em > 0:
            mf.write(f"Ke {r*em:.3f} {g*em:.3f} {b*em:.3f}\n")
        mf.write("Ks 0.200 0.200 0.200\nNs 50.0\n\n")

# Subsample or extract full exposed faces around core downtown
# To keep OBJ fast and clean in Blender, group faces by material
faces_by_mat = {i: [] for i in range(1, len(MAT_NAMES))}
for dname, neighbor, corners in dirs:
    exposed_mask = (core != 0) & (neighbor == 0)
    xs, ys, zs = np.nonzero(exposed_mask)
    m_ids = core[xs, ys, zs]
    for x, y, z, mid in zip(xs, ys, zs, m_ids):
        faces_by_mat[int(mid)].append((int(x), int(y), int(z), corners))

total_quads = sum(len(v) for v in faces_by_mat.values())
print(f"Total exposed surface quads after face culling: {total_quads:,}")

# Center coordinates around (NX/2, 0, NZ/2) and swap Y/Z for Blender (X, -Z, Y)
cx_mid = NX / 2.0
cz_mid = NZ / 2.0

with open(obj_path, "w") as of:
    of.write("mtllib Greenfield_Downtown.mtl\n")
    v_count = 1
    for mid, f_list in faces_by_mat.items():
        if not f_list:
            continue
        mname = MAT_NAMES[mid]
        of.write(f"o {mname}\nusemtl {mname}\n")
        v_lines = []
        f_lines = []
        for x, y, z, corners in f_list:
            for dx, dy, dz in corners:
                bx = (x + dx) - cx_mid
                by = (z + dz) - cz_mid
                bz = (y + dy)
                v_lines.append(f"v {bx:.1f} {by:.1f} {bz:.1f}\n")
            f_lines.append(f"f {v_count} {v_count+1} {v_count+2} {v_count+3}\n")
            v_count += 4
        of.writelines(v_lines)
        of.writelines(f_lines)

print(f"Exported Greenfield Downtown 3D mesh to {obj_path} ({obj_path.stat().st_size / 1024 / 1024:.2f} MB)")
