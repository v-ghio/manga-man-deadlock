"""Source 2 Resource2 + Binary KV3 (v4/v5) reader, editor, and serializer."""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from typing import Any, Callable
import lz4.block

# KV3 Binary Node Types (matching ValveResourceFormat BinaryKV3.NodeType.cs)
NODE_NULL = 1
NODE_BOOLEAN = 2
NODE_INT64 = 3
NODE_UINT64 = 4
NODE_DOUBLE = 5
NODE_STRING = 6
NODE_BINARY_BLOB = 7
NODE_ARRAY = 8
NODE_OBJECT = 9
NODE_ARRAY_TYPED = 10
NODE_INT32 = 11
NODE_UINT32 = 12
NODE_BOOLEAN_TRUE = 13
NODE_BOOLEAN_FALSE = 14
NODE_INT64_ZERO = 15
NODE_INT64_ONE = 16
NODE_DOUBLE_ZERO = 17
NODE_DOUBLE_ONE = 18
NODE_FLOAT = 19
NODE_INT16 = 20
NODE_UINT16 = 21
NODE_INT8 = 22
NODE_UINT8 = 23
NODE_ARRAY_TYPE_BYTE_LENGTH = 24
NODE_ARRAY_TYPE_AUXILIARY_BUFFER = 25
NODE_UINT32_ZERO = 26
NODE_UINT32_ONE = 27

MAGIC_KV3_4 = 0x4B563304
MAGIC_KV3_5 = 0x4B563305
COMP_UNCOMPRESSED = 0
COMP_LZ4 = 1
COMPRESSION_FRAME_SIZE = 16384


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


@dataclass
class KVValue:
    """Wrapper preserving exact KV3 primitive type and optional KVFlag."""

    vtype: str  # 'null','bool','int64','uint64','double','float','int32','uint32','int16','uint16','str','blob','array','object'
    value: Any
    flag: int = 0


def murmurhash64b(key: bytes, seed: int = 0xEDABCDEF) -> int:
    """Exact Valve Source 2 ResourceId MurmurHash64B (seed=0xEDABCDEF)."""
    m = 0x5BD1E995
    r = 24
    length = len(key)
    h1 = (seed ^ length) & 0xFFFFFFFF
    h2 = 0
    pos = 0
    while length >= 8:
        k1, k2 = struct.unpack_from("<II", key, pos)
        pos += 8
        length -= 8
        k1 = (k1 * m) & 0xFFFFFFFF
        k1 ^= k1 >> r
        k1 = (k1 * m) & 0xFFFFFFFF
        h1 = (h1 * m) & 0xFFFFFFFF
        h1 ^= k1
        k2 = (k2 * m) & 0xFFFFFFFF
        k2 ^= k2 >> r
        k2 = (k2 * m) & 0xFFFFFFFF
        h2 = (h2 * m) & 0xFFFFFFFF
        h2 ^= k2
    if length >= 4:
        k1 = struct.unpack_from("<I", key, pos)[0]
        pos += 4
        length -= 4
        k1 = (k1 * m) & 0xFFFFFFFF
        k1 ^= k1 >> r
        k1 = (k1 * m) & 0xFFFFFFFF
        h1 = (h1 * m) & 0xFFFFFFFF
        h1 ^= k1
    if length == 3:
        h2 ^= key[pos + 2] << 16
    if length >= 2:
        h2 ^= key[pos + 1] << 8
    if length >= 1:
        h2 ^= key[pos]
        h2 = (h2 * m) & 0xFFFFFFFF
    h1 ^= h2 >> 18
    h1 = (h1 * m) & 0xFFFFFFFF
    h2 ^= h1 >> 22
    h2 = (h2 * m) & 0xFFFFFFFF
    h1 ^= h2 >> 17
    h1 = (h1 * m) & 0xFFFFFFFF
    h2 ^= h1 >> 19
    h2 = (h2 * m) & 0xFFFFFFFF
    return ((h1 << 32) | h2) & 0xFFFFFFFFFFFFFFFF


# ---------------- Resource2 Container ----------------

def parse_resource(data: bytes) -> tuple[int, int, list[tuple[str, bytes]]]:
    """Parse Resource2 file into (header_ver, resource_ver, [(block_type, block_bytes), ...])."""
    file_size, hdr_ver, res_ver, blk_off, blk_cnt = struct.unpack_from("<IHHII", data, 0)
    pos = 8 + blk_off
    blocks = []
    for _ in range(blk_cnt):
        btype = data[pos : pos + 4].decode("ascii", "replace")
        brel, bsize = struct.unpack_from("<II", data, pos + 4)
        babs = pos + 4 + brel
        blocks.append((btype, data[babs : babs + bsize]))
        pos += 12
    return hdr_ver, res_ver, blocks


def build_resource(hdr_ver: int, res_ver: int, blocks: list[tuple[str, bytes]]) -> bytes:
    """Serialize Resource2 file with proper 16-byte block alignment."""
    bcnt = len(blocks)
    hdr_len = 16 + bcnt * 12
    # Pad block directory to 16 bytes? Original puts RERL directly at 16 + bcnt*12, aligns subsequent blocks to 16
    out = bytearray(hdr_len)
    cursor = hdr_len
    meta = []
    for idx, (btype, bdata) in enumerate(blocks):
        if idx > 0:
            pad = align_up(cursor, 16) - cursor
            if pad:
                out.extend(b"\x00" * pad)
                cursor += pad
        meta.append((btype, cursor, len(bdata)))
        out.extend(bdata)
        cursor += len(bdata)

    struct.pack_into("<IHHII", out, 0, len(out), hdr_ver, res_ver, 8, bcnt)
    for idx, (btype, babs, bsize) in enumerate(meta):
        pos = 16 + idx * 12
        rel = babs - (pos + 4)
        out[pos : pos + 4] = btype.encode("ascii")[:4].ljust(4, b"\x00")
        struct.pack_into("<II", out, pos + 4, rel, bsize)
    return bytes(out)


def parse_rerl(bdata: bytes) -> list[tuple[int, str]]:
    """Parse RERL block into list of (resource_id, path)."""
    arr_off_rel, arr_cnt = struct.unpack_from("<II", bdata, 0)
    arr_off = arr_off_rel
    refs = []
    for i in range(arr_cnt):
        ep = arr_off + i * 16
        rid, srel = struct.unpack_from("<QI", bdata, ep)
        sp = ep + 8 + srel
        end = bdata.index(b"\x00", sp)
        refs.append((rid, bdata[sp:end].decode("utf-8", "replace")))
    return refs


def build_rerl(refs: list[tuple[int, str]]) -> bytes:
    """Build RERL block from [(resource_id, path), ...]."""
    cnt = len(refs)
    hdr = 8
    entries_size = cnt * 16
    out = bytearray(hdr + entries_size)
    struct.pack_into("<II", out, 0, hdr, cnt)
    for i, (rid, path) in enumerate(refs):
        ep = hdr + i * 16
        str_off = len(out)
        srel = str_off - (ep + 8)
        struct.pack_into("<QI", out, ep, rid, srel)
        out.extend(path.encode("utf-8") + b"\x00")
    return bytes(out)


# ---------------- Binary KV3 Reader ----------------

class _Lane:
    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def read(self, fmt: str):
        sz = struct.calcsize(fmt)
        vals = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += sz
        return vals[0] if len(vals) == 1 else vals

    def read_bytes(self, n: int) -> bytes:
        res = self.buf[self.pos : self.pos + n]
        self.pos += n
        return res

    @property
    def remaining(self) -> int:
        return len(self.buf) - self.pos


class _BufferGroup:
    def __init__(self):
        self.b1 = _Lane(b"")
        self.b2 = _Lane(b"")
        self.b4 = _Lane(b"")
        self.b8 = _Lane(b"")


def _decompress_lz4(raw: bytes, uncompressed_size: int) -> bytes:
    return lz4.block.decompress(raw, uncompressed_size=uncompressed_size)


def decode_kv3(data: bytes) -> tuple[bytes, int, int, KVValue]:
    """Decode Binary KV3 (v4 or v5) into (format_guid_bytes, version, comp_method, root_KVValue)."""
    magic = struct.unpack_from("<I", data, 0)[0]
    ver = magic & 0xFF
    if (magic & 0xFFFFFF00) != 0x4B563300 or ver not in (4, 5):
        raise ValueError(f"Unsupported KV3 magic: {magic:#x}")

    fmt_guid = data[4:20]
    comp_method, comp_dict, comp_frame = struct.unpack_from("<IHH", data, 20)
    if comp_dict != 0 or comp_method not in (0, 1):
        raise ValueError(f"Unsupported KV3 compression method={comp_method} dict={comp_dict}")

    cnt1, cnt4, cnt8, cnt_types, cnt_objs, cnt_arrs, sz_uncomp_total, sz_comp_total, cnt_blocks, sz_blobs = struct.unpack_from(
        "<IIIIHHIIII", data, 28
    )
    cnt2, sz_blk_comp_bytes = struct.unpack_from("<II", data, 64)
    pos = 72

    if ver >= 5:
        sz_u1, sz_c1, sz_u2, sz_c2, c1_b2, c2_b2, c4_b2, c8_b2, _cn, cnt_objs_b2, _ca, _cae = struct.unpack_from(
            "<12I", data, pos
        )
        pos += 48
    else:
        sz_u1 = sz_uncomp_total
        sz_c1 = sz_comp_total
        sz_u2 = sz_c2 = c1_b2 = c2_b2 = c4_b2 = c8_b2 = cnt_objs_b2 = 0

    def read_buf(u_sz: int, c_sz: int) -> bytes:
        nonlocal pos
        if comp_method == COMP_UNCOMPRESSED:
            chunk = data[pos : pos + u_sz]
            pos += u_sz
            return chunk
        chunk = data[pos : pos + c_sz]
        pos += c_sz
        return _decompress_lz4(chunk, u_sz)

    buf1_raw = read_buf(sz_u1, sz_c1)
    buf1 = _BufferGroup()
    off = 0
    if cnt1 > 0:
        buf1.b1 = _Lane(buf1_raw[off : off + cnt1])
        off += cnt1
    if cnt2 > 0:
        off = align_up(off, 2)
        buf1.b2 = _Lane(buf1_raw[off : off + cnt2 * 2])
        off += cnt2 * 2
    if cnt4 > 0:
        off = align_up(off, 4)
        buf1.b4 = _Lane(buf1_raw[off : off + cnt4 * 4])
        off += cnt4 * 4
    if cnt8 > 0:
        off = align_up(off, 8)
        buf1.b8 = _Lane(buf1_raw[off : off + cnt8 * 8])
        off += cnt8 * 8
    elif ver < 5:
        off = align_up(off, 8)

    str_cnt = buf1.b4.read("<i")
    strings = []

    if ver >= 5:
        sraw = buf1.b1.buf
        sp = 0
        for _ in range(str_cnt):
            end = sraw.index(b"\x00", sp)
            strings.append(sraw[sp:end].decode("utf-8", "replace"))
            sp = end + 1

        buf2_raw = read_buf(sz_u2, sz_c2)
        obj_lens_end = cnt_objs_b2 * 4
        obj_lens = _Lane(buf2_raw[:obj_lens_end])
        off2 = obj_lens_end
        main_buf = _BufferGroup()
        if c1_b2 > 0:
            main_buf.b1 = _Lane(buf2_raw[off2 : off2 + c1_b2])
            off2 += c1_b2
        if c2_b2 > 0:
            off2 = align_up(off2, 2)
            main_buf.b2 = _Lane(buf2_raw[off2 : off2 + c2_b2 * 2])
            off2 += c2_b2 * 2
        if c4_b2 > 0:
            off2 = align_up(off2, 4)
            main_buf.b4 = _Lane(buf2_raw[off2 : off2 + c4_b2 * 4])
            off2 += c4_b2 * 4
        if c8_b2 > 0:
            off2 = align_up(off2, 8)
            main_buf.b8 = _Lane(buf2_raw[off2 : off2 + c8_b2 * 8])
            off2 += c8_b2 * 8

        types_lane = _Lane(buf2_raw[off2 : off2 + cnt_types])
        off2 += cnt_types
        blob_meta_raw = buf2_raw[off2:]
        aux_buf = buf1
    else:
        s_start = off
        sp = off
        for _ in range(str_cnt):
            end = buf1_raw.index(b"\x00", sp)
            strings.append(buf1_raw[sp:end].decode("utf-8", "replace"))
            sp = end + 1
        off = sp
        tlen = cnt_types - off + s_start
        types_lane = _Lane(buf1_raw[off : off + tlen])
        off += tlen
        blob_meta_raw = buf1_raw[off:]
        main_buf = buf1
        aux_buf = buf1
        obj_lens = None

    blobs: list[bytes] = []
    if cnt_blocks > 0:
        blob_lens = struct.unpack_from(f"<{cnt_blocks}i", blob_meta_raw, 0)
        trailer = struct.unpack_from("<I", blob_meta_raw, cnt_blocks * 4)[0]
        assert trailer == 0xFFEEDD00, f"Bad blob meta trailer: {trailer:#x}"
        if comp_method == COMP_UNCOMPRESSED:
            for bl in blob_lens:
                blobs.append(data[pos : pos + bl])
                pos += bl
        else:
            # LZ4 chained binary blobs (note: fallback to raw decompression if needed)
            b_comp_sizes_raw = blob_meta_raw[cnt_blocks * 4 + 4 :]
            cs_idx = 0
            dict_tail = b""
            for bl in blob_lens:
                b_out = bytearray()
                while len(b_out) < bl:
                    csz = struct.unpack_from("<H", b_comp_sizes_raw, cs_idx * 2)[0]
                    cs_idx += 1
                    c_chunk = data[pos : pos + csz]
                    pos += csz
                    need = min(COMPRESSION_FRAME_SIZE, bl - len(b_out))
                    dec = lz4.block.decompress(c_chunk, uncompressed_size=need, dict=dict_tail) if dict_tail else lz4.block.decompress(c_chunk, uncompressed_size=need)
                    b_out.extend(dec)
                    dict_tail = (dict_tail + dec)[-65536:]
                blobs.append(bytes(b_out))
    blob_idx = 0

    def read_type() -> tuple[int, int]:
        db = types_lane.read("<B")
        flag = 0
        if db & 0x80:
            flag = types_lane.read("<B")
        if db & 0x40:
            types_lane.read("<B")
        return db & 0x3F, flag

    def get_str(sid: int) -> str:
        return strings[sid] if 0 <= sid < len(strings) else ""

    def read_packed_elem(sub_t: int, sub_f: int, lane: _BufferGroup) -> KVValue:
        if sub_t == NODE_BOOLEAN:
            return KVValue("bool", lane.b1.read("<B") != 0, sub_f)
        if sub_t == NODE_INT8:
            return KVValue("int32", int(lane.b1.read("<b")), sub_f)
        if sub_t == NODE_UINT8:
            return KVValue("uint32", int(lane.b1.read("<B")), sub_f)
        if sub_t == NODE_INT16:
            return KVValue("int16", lane.b2.read("<h"), sub_f)
        if sub_t == NODE_UINT16:
            return KVValue("uint16", lane.b2.read("<H"), sub_f)
        if sub_t == NODE_INT32:
            return KVValue("int32", lane.b4.read("<i"), sub_f)
        if sub_t == NODE_UINT32:
            return KVValue("uint32", lane.b4.read("<I"), sub_f)
        if sub_t == NODE_FLOAT:
            return KVValue("float", lane.b4.read("<f"), sub_f)
        if sub_t == NODE_INT64:
            return KVValue("int64", lane.b8.read("<q"), sub_f)
        if sub_t == NODE_UINT64:
            return KVValue("uint64", lane.b8.read("<Q"), sub_f)
        if sub_t == NODE_DOUBLE:
            return KVValue("double", lane.b8.read("<d"), sub_f)
        return read_value(sub_t, sub_f, lane)

    def read_value(dt: int, flag: int, lane: _BufferGroup) -> KVValue:
        nonlocal blob_idx
        if dt == NODE_NULL:
            return KVValue("null", None, flag)
        if dt == NODE_BOOLEAN_TRUE:
            return KVValue("bool", True, flag)
        if dt == NODE_BOOLEAN_FALSE:
            return KVValue("bool", False, flag)
        if dt == NODE_INT64_ZERO:
            return KVValue("int64", 0, flag)
        if dt == NODE_INT64_ONE:
            return KVValue("int64", 1, flag)
        if dt == NODE_DOUBLE_ZERO:
            return KVValue("double", 0.0, flag)
        if dt == NODE_DOUBLE_ONE:
            return KVValue("double", 1.0, flag)
        if dt == NODE_UINT32_ZERO:
            return KVValue("uint32", 0, flag)
        if dt == NODE_UINT32_ONE:
            return KVValue("uint32", 1, flag)
        if dt == NODE_BOOLEAN:
            return KVValue("bool", lane.b1.read("<B") != 0, flag)
        if dt == NODE_INT8:
            return KVValue("int32", int(lane.b1.read("<b")), flag)
        if dt == NODE_UINT8:
            return KVValue("uint32", int(lane.b1.read("<B")), flag)
        if dt == NODE_INT16:
            return KVValue("int16", lane.b2.read("<h"), flag)
        if dt == NODE_UINT16:
            return KVValue("uint16", lane.b2.read("<H"), flag)
        if dt == NODE_INT32:
            return KVValue("int32", lane.b4.read("<i"), flag)
        if dt == NODE_UINT32:
            return KVValue("uint32", lane.b4.read("<I"), flag)
        if dt == NODE_FLOAT:
            return KVValue("float", lane.b4.read("<f"), flag)
        if dt == NODE_INT64:
            return KVValue("int64", lane.b8.read("<q"), flag)
        if dt == NODE_UINT64:
            return KVValue("uint64", lane.b8.read("<Q"), flag)
        if dt == NODE_DOUBLE:
            return KVValue("double", lane.b8.read("<d"), flag)
        if dt == NODE_STRING:
            return KVValue("str", get_str(main_buf.b4.read("<i")), flag)
        if dt == NODE_BINARY_BLOB:
            b = blobs[blob_idx]
            blob_idx += 1
            return KVValue("blob", b, flag)
        if dt == NODE_ARRAY:
            alen = main_buf.b4.read("<i")
            items = []
            for _ in range(alen):
                et, ef = read_type()
                items.append(read_value(et, ef, main_buf))
            return KVValue("array", items, flag)
        if dt in (NODE_ARRAY_TYPED, NODE_ARRAY_TYPE_BYTE_LENGTH, NODE_ARRAY_TYPE_AUXILIARY_BUFFER):
            alen = main_buf.b4.read("<i") if dt == NODE_ARRAY_TYPED else main_buf.b1.read("<B")
            sub_t, sub_f = read_type()
            el_lane = aux_buf if dt == NODE_ARRAY_TYPE_AUXILIARY_BUFFER else main_buf
            items = [read_packed_elem(sub_t, sub_f, el_lane) for _ in range(alen)]
            return KVValue("array", items, flag)
        if dt == NODE_OBJECT:
            olen = obj_lens.read("<i") if ver >= 5 else main_buf.b4.read("<i")
            obj: dict[str, KVValue] = {}
            for _ in range(olen):
                k = get_str(main_buf.b4.read("<i"))
                vt, vf = read_type()
                obj[k] = read_value(vt, vf, main_buf)
            return KVValue("object", obj, flag)
        raise ValueError(f"Unknown KV3 node type: {dt}")

    rt, rf = read_type()
    root = read_value(rt, rf, main_buf)
    return fmt_guid, ver, comp_method, root


# ---------------- Binary KV3 v5 Serializer ----------------

def encode_kv3_v5(fmt_guid: bytes, root: KVValue, compress: bool = True) -> bytes:
    """Serialize KVValue tree into Binary KV3 v5 bytes (matching BinaryKV3.Serialization.cs)."""
    string_map: dict[str, int] = {}
    b1 = bytearray()
    b2 = bytearray()
    b4 = bytearray()
    b8 = bytearray()
    types = bytearray()
    obj_lens = bytearray()
    blobs = bytearray()
    blob_lens: list[int] = []
    cnt_objs = 0
    cnt_arrs = 0
    cnt_arr_elems = 0
    cnt_nodes = 0

    def get_sid(s: str) -> int:
        if not s:
            return -1
        if s not in string_map:
            string_map[s] = len(string_map)
        return string_map[s]

    def write_type(ntype: int, flag: int = 0) -> None:
        if flag != 0:
            types.append(ntype | 0x80)
            types.append(flag)
        else:
            types.append(ntype)

    def write_val(kv: KVValue) -> None:
        nonlocal cnt_objs, cnt_arrs, cnt_arr_elems, cnt_nodes
        cnt_nodes += 1
        t, v, fl = kv.vtype, kv.value, kv.flag

        if t == "bool":
            write_type(NODE_BOOLEAN_TRUE if v else NODE_BOOLEAN_FALSE, fl)
            return
        if t == "int64":
            if v == 0:
                write_type(NODE_INT64_ZERO, fl)
            elif v == 1:
                write_type(NODE_INT64_ONE, fl)
            else:
                write_type(NODE_INT64, fl)
                b8.extend(struct.pack("<q", v))
            return
        if t == "double":
            bits = struct.unpack("<q", struct.pack("<d", v))[0]
            if bits == 0:
                write_type(NODE_DOUBLE_ZERO, fl)
            elif v == 1.0:
                write_type(NODE_DOUBLE_ONE, fl)
            else:
                write_type(NODE_DOUBLE, fl)
                b8.extend(struct.pack("<d", v))
            return
        if t == "null":
            write_type(NODE_NULL, fl)
            return
        if t == "int16":
            write_type(NODE_INT16, fl)
            b2.extend(struct.pack("<h", v))
            return
        if t == "uint16":
            write_type(NODE_UINT16, fl)
            b2.extend(struct.pack("<H", v))
            return
        if t == "int32":
            write_type(NODE_INT32, fl)
            b4.extend(struct.pack("<i", v))
            return
        if t == "uint32":
            write_type(NODE_UINT32, fl)
            b4.extend(struct.pack("<I", v))
            return
        if t == "uint64":
            write_type(NODE_UINT64, fl)
            b8.extend(struct.pack("<Q", v))
            return
        if t == "float":
            write_type(NODE_FLOAT, fl)
            b4.extend(struct.pack("<f", v))
            return
        if t == "str":
            write_type(NODE_STRING, fl)
            b4.extend(struct.pack("<i", get_sid(v)))
            return
        if t == "blob":
            write_type(NODE_BINARY_BLOB, fl)
            blob_lens.append(len(v))
            blobs.extend(v)
            return
        if t == "object":
            write_type(NODE_OBJECT, fl)
            cnt_objs += 1
            obj_lens.extend(struct.pack("<i", len(v)))
            for k, val in v.items():
                b4.extend(struct.pack("<i", get_sid(k)))
                write_val(val)
            return
        if t == "array":
            write_type(NODE_ARRAY, fl)
            cnt_arrs += 1
            cnt_arr_elems += max(len(v), 1)
            b4.extend(struct.pack("<i", len(v)))
            for item in v:
                write_val(item)
            return
        raise ValueError(f"Unsupported KVValue type: {t}")

    write_val(root)

    # Buffer 1: strings + align(4) + string_count
    buf1 = bytearray()
    for s in string_map:
        buf1.extend(s.encode("utf-8") + b"\x00")
    str_bytes_len = len(buf1)
    pad = align_up(str_bytes_len, 4) - str_bytes_len
    buf1.extend(b"\x00" * pad)
    buf1.extend(struct.pack("<i", len(string_map)))

    # Buffer 2: obj_lens + lanes + types + blob_lengths + 0xFFEEDD00 + blockCompressedSizes
    # Note: if binary blobs exist and compress=True, encode blobs uncompressed? No, match comp_method!
    # For safety with chained LZ4 blobs, use Uncompressed when blobs exist, otherwise LZ4!
    use_lz4 = compress and len(blob_lens) == 0

    buf2 = bytearray()
    buf2.extend(obj_lens)
    if len(b1) > 0:
        buf2.extend(b1)
    if len(b2) > 0:
        buf2.extend(b"\x00" * (align_up(len(buf2), 2) - len(buf2)))
        buf2.extend(b2)
    if len(b4) > 0:
        buf2.extend(b"\x00" * (align_up(len(buf2), 4) - len(buf2)))
        buf2.extend(b4)
    if len(b8) > 0:
        buf2.extend(b"\x00" * (align_up(len(buf2), 8) - len(buf2)))
        buf2.extend(b8)
    buf2.extend(types)
    for bl in blob_lens:
        buf2.extend(struct.pack("<i", bl))
    buf2.extend(struct.pack("<I", 0xFFEEDD00))

    if use_lz4:
        comp_method = COMP_LZ4
        comp_frame = COMPRESSION_FRAME_SIZE
        cbuf1 = lz4.block.compress(bytes(buf1), store_size=False)
        cbuf2 = lz4.block.compress(bytes(buf2), store_size=False)
        sz_comp_total = len(cbuf1) + len(cbuf2)
        sz_c1 = len(cbuf1)
        sz_c2 = len(cbuf2)
    else:
        comp_method = COMP_UNCOMPRESSED
        comp_frame = 0
        cbuf1 = bytes(buf1)
        cbuf2 = bytes(buf2)
        sz_comp_total = len(cbuf1) + len(cbuf2)
        sz_c1 = 0
        sz_c2 = 0

    out = bytearray()
    out.extend(struct.pack("<I", MAGIC_KV3_5))
    out.extend(fmt_guid[:16])
    out.extend(struct.pack("<IHH", comp_method, 0, comp_frame))
    out.extend(
        struct.pack(
            "<IIIIHHIIIIII",
            str_bytes_len,
            1,  # countBytes4 in buffer 1
            0,  # countBytes8 in buffer 1
            len(types),
            min(cnt_objs, 65535),
            min(cnt_arrs, 65535),
            len(buf1) + len(buf2),
            sz_comp_total,
            len(blob_lens),
            len(blobs),
            0,  # countBytes2 in buffer 1
            0,  # sizeBlockCompressedSizesBytes
        )
    )
    out.extend(
        struct.pack(
            "<12I",
            len(buf1),
            sz_c1,
            len(buf2),
            sz_c2,
            len(b1),
            len(b2) // 2,
            len(b4) // 4,
            len(b8) // 8,
            cnt_nodes,
            cnt_objs,
            cnt_arrs,
            cnt_arr_elems,
        )
    )
    out.extend(cbuf1)
    out.extend(cbuf2)
    if blob_lens:
        out.extend(blobs)
        out.extend(struct.pack("<I", 0xFFEEDD00))
    return bytes(out)


# ---------------- High-Level Editing Helpers ----------------

def _is_num(kv: KVValue) -> bool:
    return kv.vtype in ("int16", "uint16", "int32", "uint32", "int64", "uint64", "float", "double")


def _set_num(kv: KVValue, val: float, int_range: bool) -> KVValue:
    if int_range or kv.vtype in ("int16", "uint16", "int32", "uint32", "int64", "uint64"):
        iv = max(0, min(255, int(round(val))))
        return KVValue(kv.vtype, iv, kv.flag)
    return KVValue(kv.vtype, float(val), kv.flag)


def _replace_strings_recursive(kv: KVValue, swaps: dict[str, str]) -> None:
    if kv.vtype == "str":
        s_low = kv.value.lower().replace("\\", "/")
        for old, new in swaps.items():
            if s_low == old.lower().replace("\\", "/"):
                kv.value = new
                break
    elif kv.vtype == "array":
        for item in kv.value:
            _replace_strings_recursive(item, swaps)
    elif kv.vtype == "object":
        for v in kv.value.values():
            _replace_strings_recursive(v, swaps)


def _recolor_kv3_recursive(kv: KVValue, transform_rgb: Callable, parent_key: str = "") -> None:
    """Walk KV3 tree and recolor color arrays/vectors under color-related keys."""
    if kv.vtype == "object":
        for k, v in kv.value.items():
            _recolor_kv3_recursive(v, transform_rgb, k)
    elif kv.vtype == "array":
        kl = parent_key.lower()
        items = kv.value
        # Check if this array is a 3- or 4-element numeric color vector
        if len(items) in (3, 4) and all(_is_num(x) for x in items) and (
            "color" in kl or "tint" in kl or "rgb" in kl or "specular" in kl
        ):
            vals = [float(x.value) for x in items]
            is_255 = any(x.vtype in ("int32", "uint32", "int16", "uint16", "int64", "uint64") for x in items) or max(vals[:3]) > 1.5
            if is_255:
                r, g, b = vals[0] / 255.0, vals[1] / 255.0, vals[2] / 255.0
                nr, ng, nb = transform_rgb(r, g, b)
                items[0] = _set_num(items[0], nr * 255.0, True)
                items[1] = _set_num(items[1], ng * 255.0, True)
                items[2] = _set_num(items[2], nb * 255.0, True)
            else:
                nr, ng, nb = transform_rgb(vals[0], vals[1], vals[2])
                items[0] = _set_num(items[0], nr, False)
                items[1] = _set_num(items[1], ng, False)
                items[2] = _set_num(items[2], nb, False)
        else:
            for item in items:
                _recolor_kv3_recursive(item, transform_rgb, parent_key)


def recolor_vpcf(
    in_bytes: bytes,
    transform_rgb: Callable[[float, float, float], tuple[float, float, float]],
    ref_swaps: dict[str, str] | None = None,
) -> bytes:
    """Recolor a compiled .vpcf_c particle system and optionally swap texture/material/model refs."""
    hdr_ver, res_ver, blocks = parse_resource(in_bytes)
    swaps = ref_swaps or {}
    new_blocks = []
    for btype, bdata in blocks:
        if btype == "RERL" and swaps:
            refs = parse_rerl(bdata)
            new_refs = []
            for rid, path in refs:
                pl = path.lower().replace("\\", "/")
                matched = None
                for old, new in swaps.items():
                    if pl == old.lower().replace("\\", "/"):
                        matched = new
                        break
                if matched is not None:
                    new_rid = murmurhash64b(matched.lower().encode("utf-8"), 0xEDABCDEF)
                    new_refs.append((new_rid, matched))
                else:
                    new_refs.append((rid, path))
            new_blocks.append(("RERL", build_rerl(new_refs)))
        elif btype == "DATA":
            fmt_guid, _ver, _cm, root = decode_kv3(bdata)
            _recolor_kv3_recursive(root, transform_rgb)
            if swaps:
                _replace_strings_recursive(root, swaps)
            new_blocks.append(("DATA", encode_kv3_v5(fmt_guid, root, compress=True)))
        else:
            new_blocks.append((btype, bdata))
    return build_resource(hdr_ver, res_ver, new_blocks)


def edit_vmat(
    in_bytes: bytes,
    texture_swaps: dict[str, str] | None = None,
    vector_overrides: dict[str, list[float]] | None = None,
    scalar_overrides: dict[str, float] | None = None,
    int_overrides: dict[str, int] | None = None,
    searchable_overrides: dict[str, int] | None = None,
) -> bytes:
    """Edit a compiled .vmat_c material: swap texture paths and/or override vector/scalar/int params.

    int_overrides sets m_intParams (the shader's F_ switches among them); searchable_overrides sets numbers in the
    RED2 block's m_SearchableUserData (the compiler's notes about the material, e.g. renderbackfaces)."""
    hdr_ver, res_ver, blocks = parse_resource(in_bytes)
    swaps = texture_swaps or {}
    vec_ov = vector_overrides or {}
    scl_ov = scalar_overrides or {}
    int_ov = int_overrides or {}
    srch_ov = searchable_overrides or {}
    new_blocks = []

    for btype, bdata in blocks:
        if btype == "RERL" and swaps:
            refs = parse_rerl(bdata)
            new_refs = []
            for rid, path in refs:
                pl = path.lower().replace("\\", "/")
                matched = None
                for old, new in swaps.items():
                    if pl == old.lower().replace("\\", "/"):
                        matched = new
                        break
                if matched is not None:
                    new_rid = murmurhash64b(matched.lower().encode("utf-8"), 0xEDABCDEF)
                    new_refs.append((new_rid, matched))
                else:
                    new_refs.append((rid, path))
            new_blocks.append(("RERL", build_rerl(new_refs)))
        elif btype == "DATA":
            fmt_guid, _ver, _cm, root = decode_kv3(bdata)
            if swaps:
                _replace_strings_recursive(root, swaps)
            # Update m_textureParams / m_vectorParams / m_floatParams in Material KV3
            if root.vtype == "object":
                if swaps and "m_textureParams" in root.value:
                    tp = root.value["m_textureParams"]
                    if tp.vtype == "array":
                        for entry in tp.value:
                            if entry.vtype == "object" and "m_pValue" in entry.value:
                                _replace_strings_recursive(entry.value["m_pValue"], swaps)
                if vec_ov and "m_vectorParams" in root.value:
                    vp = root.value["m_vectorParams"]
                    if vp.vtype == "array":
                        for entry in vp.value:
                            if entry.vtype == "object" and "m_name" in entry.value and "m_value" in entry.value:
                                pname = entry.value["m_name"].value
                                if pname in vec_ov:
                                    arr = entry.value["m_value"].value
                                    for i, nv in enumerate(vec_ov[pname][: len(arr)]):
                                        arr[i] = KVValue(arr[i].vtype, float(nv), arr[i].flag)
                if scl_ov and "m_floatParams" in root.value:
                    fp = root.value["m_floatParams"]
                    if fp.vtype == "array":
                        for entry in fp.value:
                            if entry.vtype == "object" and "m_name" in entry.value:
                                pname = entry.value["m_name"].value
                                val_key = "m_flValue" if "m_flValue" in entry.value else "m_value"
                                if pname in scl_ov and val_key in entry.value:
                                    entry.value[val_key] = KVValue(entry.value[val_key].vtype, float(scl_ov[pname]), entry.value[val_key].flag)
                if int_ov and "m_intParams" in root.value:
                    ip = root.value["m_intParams"]
                    if ip.vtype == "array":
                        for entry in ip.value:
                            if entry.vtype == "object" and "m_name" in entry.value and "m_nValue" in entry.value:
                                pname = entry.value["m_name"].value
                                if pname in int_ov:
                                    old = entry.value["m_nValue"]
                                    entry.value["m_nValue"] = KVValue(old.vtype, int(int_ov[pname]), old.flag)
            new_blocks.append(("DATA", encode_kv3_v5(fmt_guid, root, compress=True)))
        elif btype == "RED2" and srch_ov:
            fmt_guid, _ver, _cm, root = decode_kv3(bdata)
            sud = root.value.get("m_SearchableUserData") if root.vtype == "object" else None
            if sud is not None and sud.vtype == "object":
                for key, val in srch_ov.items():
                    old = sud.value.get(key)
                    if old is not None and isinstance(old.value, int) and not isinstance(old.value, bool):
                        sud.value[key] = KVValue(old.vtype, int(val), old.flag)
            new_blocks.append(("RED2", encode_kv3_v5(fmt_guid, root, compress=True)))
        else:
            new_blocks.append((btype, bdata))
    return build_resource(hdr_ver, res_ver, new_blocks)
