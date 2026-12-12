"""
Minecraft 1.16 - 1.20+ Anvil (.mca) Region Parser & Greedy-Culled OBJ Mesh Exporter
专为 Greenfield v0.5.4 现代城市地图设计的无头区块提取器：
- 直接解析 region/r.X.Z.mca 二进制区块与 NBT Palette (支持 1.18+ sections block_states)
- 自动剔除被完全遮挡的内部/地下实心方块面（Face Culling），将千万级方块压缩为轻量级建筑外壳网格
- 自动按方块类别（玻璃幕墙、发光海晶灯/萤石/灯火、道路沥青、石英/混凝土摩天楼立面、水体）分配材质组 (.mtl)
"""
import os
import zlib
import gzip
import struct
from pathlib import Path

# TAG definitions
TAG_End = 0
TAG_Byte = 1
TAG_Short = 2
TAG_Int = 3
TAG_Long = 4
TAG_Float = 5
TAG_Double = 6
TAG_Byte_Array = 7
TAG_String = 8
TAG_List = 9
TAG_Compound = 10
TAG_Int_Array = 11
TAG_Long_Array = 12


class NBTReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def read_byte(self):
        v = struct.unpack_from(">b", self.data, self.pos)[0]
        self.pos += 1
        return v

    def read_ubyte(self):
        v = struct.unpack_from(">B", self.data, self.pos)[0]
        self.pos += 1
        return v

    def read_short(self):
        v = struct.unpack_from(">h", self.data, self.pos)[0]
        self.pos += 2
        return v

    def read_ushort(self):
        v = struct.unpack_from(">H", self.data, self.pos)[0]
        self.pos += 2
        return v

    def read_int(self):
        v = struct.unpack_from(">i", self.data, self.pos)[0]
        self.pos += 4
        return v

    def read_long(self):
        v = struct.unpack_from(">q", self.data, self.pos)[0]
        self.pos += 8
        return v

    def read_ulong(self):
        v = struct.unpack_from(">Q", self.data, self.pos)[0]
        self.pos += 8
        return v

    def read_float(self):
        v = struct.unpack_from(">f", self.data, self.pos)[0]
        self.pos += 4
        return v

    def read_double(self):
        v = struct.unpack_from(">d", self.data, self.pos)[0]
        self.pos += 8
        return v

    def read_string(self):
        length = self.read_ushort()
        s = self.data[self.pos : self.pos + length].decode("utf-8", errors="replace")
        self.pos += length
        return s

    def read_payload(self, tag_type):
        if tag_type == TAG_Byte:
            return self.read_byte()
        elif tag_type == TAG_Short:
            return self.read_short()
        elif tag_type == TAG_Int:
            return self.read_int()
        elif tag_type == TAG_Long:
            return self.read_long()
        elif tag_type == TAG_Float:
            return self.read_float()
        elif tag_type == TAG_Double:
            return self.read_double()
        elif tag_type == TAG_Byte_Array:
            length = self.read_int()
            arr = self.data[self.pos : self.pos + length]
            self.pos += length
            return arr
        elif tag_type == TAG_String:
            return self.read_string()
        elif tag_type == TAG_List:
            elem_type = self.read_ubyte()
            length = self.read_int()
            return [self.read_payload(elem_type) for _ in range(max(0, length))]
        elif tag_type == TAG_Compound:
            comp = {}
            while True:
                t = self.read_ubyte()
                if t == TAG_End:
                    break
                name = self.read_string()
                comp[name] = self.read_payload(t)
            return comp
        elif tag_type == TAG_Int_Array:
            length = self.read_int()
            arr = struct.unpack_from(f">{length}i", self.data, self.pos)
            self.pos += 4 * length
            return arr
        elif tag_type == TAG_Long_Array:
            length = self.read_int()
            arr = struct.unpack_from(f">{length}Q", self.data, self.pos)
            self.pos += 8 * length
            return arr
        else:
            raise ValueError(f"Unknown NBT tag type: {tag_type}")

    def parse_root(self):
        t = self.read_ubyte()
        if t == TAG_End:
            return {}
        _ = self.read_string()
        return self.read_payload(t)


def classify_mc_block_material(block_name: str):
    """根据方块 ID 映射为原版色彩与 PBR 材质组"""
    name = block_name.replace("minecraft:", "").lower()
    if name in {"air", "cave_air", "void_air", "barrier", "light"}:
        return None
    if any(k in name for k in ("glowstone", "sea_lantern", "shroomlight", "lantern", "torch", "redstone_lamp", "end_rod", "ochre_froglight", "pearlescent_froglight", "verdant_froglight", "beacon", "lava")):
        return "MAT_EMISSIVE_LIGHT"
    if "water" in name:
        return "MAT_WATER"
    if "glass" in name or "ice" in name:
        return "MAT_GLASS_FACADE"
    if any(k in name for k in ("leaves", "grass", "vine", "fern", "azalea", "moss")):
        return "MAT_FOLIAGE"
    if any(k in name for k in ("black_concrete", "gray_concrete", "cyan_terracotta", "deepslate", "basalt", "coal_block", "blackstone")):
        return "MAT_DARK_ASPHALT_STEEL"
    if any(k in name for k in ("quartz", "white_concrete", "iron_block", "calcite", "smooth_stone", "diorite", "white_terracotta")):
        return "MAT_SKYSCRAPER_WHITE"
    if any(k in name for k in ("brick", "granite", "terracotta", "copper", "red_sandstone", "mud_bricks")):
        return "MAT_WARM_BRICK"
    if any(k in name for k in ("oak", "spruce", "birch", "jungle", "acacia", "dark_oak", "mangrove", "planks", "log", "wood")):
        return "MAT_WOOD_TIMBER"
    return "MAT_STONE_NEUTRAL"
