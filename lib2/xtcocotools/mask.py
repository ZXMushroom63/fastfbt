from __future__ import annotations

import math
from typing import Any

import numpy as np

__author__ = "tsungyi"


def _normalize_rle(rle: dict[str, Any]) -> dict[str, Any]:
    """Ensure RLE has 'size' = [h, w] and 'counts' as a list of non-negative ints or str."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    raw_counts = rle["counts"]
    if isinstance(raw_counts, (bytes, bytearray)):
        raw_counts = raw_counts.decode("ascii")
    if isinstance(raw_counts, str):
        cnts = _rle_fr_string(raw_counts, h, w)
        return {"size": [h, w], "counts": cnts, "_was_string": True, "_raw_str": raw_counts}
    cnts = [int(c) for c in raw_counts]
    return {"size": [h, w], "counts": cnts, "_was_string": False}


def _format_rle_output(h: int, w: int, cnts: list[int], as_string: bool) -> dict[str, Any]:
    if as_string:
        return {"size": [h, w], "counts": _rle_to_string(cnts)}
    return {"size": [h, w], "counts": [int(c) for c in cnts]}


def _rle_to_string(cnts: list[int]) -> str:
    """Encode RLE counts using the COCO 6-bit LEB128-like ASCII string encoding (chars 48..111)."""
    out: list[str] = []
    m = len(cnts)
    for i in range(m):
        x = int(cnts[i])
        if i > 2:
            x -= int(cnts[i - 2])
        more = True
        while more:
            c = x & 0x1F
            
            x = int(math.floor(x / 32.0))
            if c & 0x10:
                more = x != -1
            else:
                more = x != 0
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return "".join(out)


def _rle_fr_string(s: str, h: int, w: int) -> list[int]:
    """Decode a COCO RLE string back into a list of run-length counts."""
    cnts: list[int] = []
    p = 0
    n = len(s)
    while p < n:
        x = 0
        k = 0
        more = 1
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        m = len(cnts)
        if m > 2:
            x += cnts[m - 2]
        cnts.append(int(x))
    return cnts


def _rle_encode_single(col_major_mask: np.ndarray, h: int, w: int) -> list[int]:
    """Encode a 1D column-major uint8 mask of length h*w into RLE counts."""
    flat = np.ascontiguousarray(col_major_mask, dtype=np.uint8).ravel()
    cnts: list[int] = []
    p = 0
    c = 0
    for val in flat:
        v = 1 if val != 0 else 0
        if v != p:
            cnts.append(c)
            c = 0
            p = v
        c += 1
    cnts.append(c)
    return cnts


def _rle_decode_single(cnts: list[int], h: int, w: int) -> np.ndarray:
    """Decode RLE counts into a column-major uint8 array of shape (h, w)."""
    total = h * w
    out = np.zeros(total, dtype=np.uint8)
    idx = 0
    v = 0
    for run in cnts:
        run_len = int(run)
        if run_len > 0 and idx < total:
            end = min(idx + run_len, total)
            if v:
                out[idx:end] = 1
            idx = end
        v = 1 - v
    return out.reshape((h, w), order="F")


def _rle_merge_pair(a_cnts: list[int], b_cnts: list[int], h: int, w: int, intersect: bool) -> list[int]:
    """Merge two RLE count lists of identical (h, w) via union (intersect=False) or intersection."""
    na = len(a_cnts)
    nb = len(b_cnts)
    if na == 0 and nb == 0:
        return []
    if na == 0:
        return list(b_cnts) if not intersect else []
    if nb == 0:
        return list(a_cnts) if not intersect else []

    ia = 1
    ib = 1
    ca = int(a_cnts[0])
    cb = int(b_cnts[0])
    va = 0
    vb = 0
    v = 0
    cc = 0
    ct = 1
    merged: list[int] = []

    while ct > 0:
        c = ca if ca < cb else cb
        cc += c
        ct = 0
        ca -= c
        if ca == 0 and ia < na:
            ca = int(a_cnts[ia])
            ia += 1
            va = 1 - va
        ct += ca

        cb -= c
        if cb == 0 and ib < nb:
            cb = int(b_cnts[ib])
            ib += 1
            vb = 1 - vb
        ct += cb

        vp = v
        v = (va and vb) if intersect else (va or vb)
        if v != vp or ct == 0:
            merged.append(cc)
            cc = 0

    return merged


def _rle_area_single(cnts: list[int]) -> int:
    """Sum odd-indexed runs (foreground pixels = 1)."""
    return sum(int(cnts[j]) for j in range(1, len(cnts), 2))


def _rle_to_bbox_single(cnts: list[int], h: int, w: int) -> list[float]:
    """Compute [x, y, width, height] (0-indexed) bounding box for one RLE mask."""
    m = (len(cnts) // 2) * 2
    if m == 0 or h == 0 or w == 0:
        return [0.0, 0.0, 0.0, 0.0]

    xs = w
    ys = h
    xe = 0
    ye = 0
    xp = 0
    cc = 0

    for j in range(m):
        cc += int(cnts[j])
        t = cc - (j % 2)
        y = t % h
        x = (t - y) // h
        if j % 2 == 0:
            xp = x
        elif xp < x:
            ys = 0
            ye = h - 1
        if x < xs:
            xs = x
        if x > xe:
            xe = x
        if y < ys:
            ys = y
        if y > ye:
            ye = y

    return [float(xs), float(ys), float(xe - xs + 1), float(ye - ys + 1)]


def _rle_fr_poly_single(poly: list[float] | tuple[float, ...], h: int, w: int) -> list[int]:
    """Rasterize a closed polygon [x1, y1, x2, y2, ...] into column-major RLE counts."""
    k_pts = len(poly) // 2
    if k_pts == 0 or h <= 0 or w <= 0:
        return [h * w]

    scale = 5.0
    xs = [int(math.floor(scale * float(poly[2 * j]) + 0.5)) for j in range(k_pts)]
    ys = [int(math.floor(scale * float(poly[2 * j + 1]) + 0.5)) for j in range(k_pts)]
    xs.append(xs[0])
    ys.append(ys[0])

    u: list[int] = []
    v: list[int] = []
    for j in range(k_pts):
        x0, x1 = xs[j], xs[j + 1]
        y0, y1 = ys[j], ys[j + 1]
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        if dx >= dy:
            flip = x0 > x1
            sx0, sx1, sy0, sy1 = (x1, x0, y1, y0) if flip else (x0, x1, y0, y1)
            s = float(sy1 - sy0) / float(dx) if dx != 0 else 0.0
            for d in range(dx + 1):
                t = (dx - d) if flip else d
                u.append(t + sx0)
                v.append(int(math.floor(sy0 + s * t + 0.5)))
        else:
            flip = y0 > y1
            sx0, sx1, sy0, sy1 = (x1, x0, y1, y0) if flip else (x0, x1, y0, y1)
            s = float(sx1 - sx0) / float(dy) if dy != 0 else 0.0
            for d in range(dy + 1):
                t = (dy - d) if flip else d
                v.append(t + sy0)
                u.append(int(math.floor(sx0 + s * t + 0.5)))

    boundary_indices: list[int] = []
    for idx in range(1, len(u)):
        if u[idx] != u[idx - 1]:
            u_edge = u[idx] if u[idx] < u[idx - 1] else (u[idx] - 1)
            xd = (float(u_edge) + 0.5) / scale - 0.5
            if math.floor(xd) != xd or xd < 0.0 or xd > (w - 1):
                continue
            v_edge = v[idx] if v[idx] < v[idx - 1] else v[idx - 1]
            yd = (float(v_edge) + 0.5) / scale - 0.5
            if yd < 0.0:
                yd = 0.0
            elif yd > h:
                yd = float(h)
            yd_ceil = int(math.ceil(yd))
            boundary_indices.append(int(xd) * h + yd_ceil)

    boundary_indices.append(h * w)
    boundary_indices.sort()

    diffs: list[int] = []
    prev = 0
    for val in boundary_indices:
        diffs.append(val - prev)
        prev = val

    cnts: list[int] = []
    for d in diffs:
        if not cnts:
            cnts.append(d)
        elif d > 0:
            cnts.append(d)
        else:
            cnts[-1] += d

    return cnts


def _bb_iou(dt_bbs: np.ndarray, gt_bbs: np.ndarray, iscrowd: list[int] | np.ndarray | None) -> np.ndarray:
    """Compute IoU matrix of shape (m, n) for dt [m, 4] and gt [n, 4] boxes in [x, y, w, h]."""
    m = dt_bbs.shape[0]
    n = gt_bbs.shape[0]
    o = np.zeros((m, n), dtype=np.float64)
    if m == 0 or n == 0:
        return o

    for g in range(n):
        gx, gy, gw, gh = gt_bbs[g]
        ga = gw * gh
        crowd = bool(iscrowd is not None and iscrowd[g])
        for d in range(m):
            dx, dy, dw, dh = dt_bbs[d]
            da = dw * dh
            iw = min(dx + dw, gx + gw) - max(dx, gx)
            if iw <= 0.0:
                continue
            ih = min(dy + dh, gy + gh) - max(dy, gy)
            if ih <= 0.0:
                continue
            inter = iw * ih
            union = da if crowd else (da + ga - inter)
            o[d, g] = inter / union if union > 0.0 else 0.0

    return o


def _rle_pair_iou(dt_cnts: list[int], gt_cnts: list[int], crowd: bool) -> float:
    """Compute exact mask IoU between two single RLE count lists of equal (h, w)."""
    na = len(dt_cnts)
    nb = len(gt_cnts)
    if na == 0 or nb == 0:
        return 0.0

    ia = 1
    ib = 1
    ca = int(dt_cnts[0])
    cb = int(gt_cnts[0])
    va = 0
    vb = 0
    inter = 0
    union = 0
    ct = 1

    while ct > 0:
        c = ca if ca < cb else cb
        if va or vb:
            union += c
            if va and vb:
                inter += c
        ct = 0
        ca -= c
        if ca == 0 and ia < na:
            ca = int(dt_cnts[ia])
            ia += 1
            va = 1 - va
        ct += ca

        cb -= c
        if cb == 0 and ib < nb:
            cb = int(gt_cnts[ib])
            ib += 1
            vb = 1 - vb
        ct += cb

    if inter == 0:
        union = 1
    elif crowd:
        union = _rle_area_single(dt_cnts)

    return float(inter) / float(union) if union > 0 else 0.0


def encode(bimask: np.ndarray) -> dict[str, Any] | list[dict[str, Any]]:
    """Encode binary uint8 mask(s) (shape [h, w] or [h, w, n], Fortran/column-major) to COCO RLE."""
    arr = np.asarray(bimask, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        col_major = np.ravel(arr, order="F")
        cnts = _rle_encode_single(col_major, h, w)
        return {"size": [h, w], "counts": _rle_to_string(cnts)}
    if arr.ndim == 3:
        h, w, n = arr.shape
        out: list[dict[str, Any]] = []
        for i in range(n):
            col_major = np.ravel(arr[:, :, i], order="F")
            cnts = _rle_encode_single(col_major, h, w)
            out.append({"size": [h, w], "counts": _rle_to_string(cnts)})
        return out
    raise ValueError(f"Expected 2D or 3D binary mask array, got shape {arr.shape}")


def decode(rleObjs: dict[str, Any] | list[dict[str, Any]]) -> np.ndarray:
    """Decode one RLE dict or a list of RLE dicts into uint8 mask(s) in column-major order."""
    if isinstance(rleObjs, list):
        if len(rleObjs) == 0:
            return np.zeros((0, 0, 0), dtype=np.uint8)
        normed = [_normalize_rle(r) for r in rleObjs]
        h, w = normed[0]["size"]
        out = np.empty((h, w, len(normed)), dtype=np.uint8, order="F")
        for idx, r in enumerate(normed):
            out[:, :, idx] = _rle_decode_single(r["counts"], h, w)
        return out

    norm = _normalize_rle(rleObjs)
    h, w = norm["size"]
    return _rle_decode_single(norm["counts"], h, w)


def merge(rleObjs: list[dict[str, Any]], intersect: bool = False) -> dict[str, Any]:
    """Compute union (intersect=False) or intersection (intersect=True) of a list of RLE objects."""
    if not rleObjs:
        return {"size": [0, 0], "counts": []}

    normed = [_normalize_rle(r) for r in rleObjs]
    h, w = normed[0]["size"]
    want_str = any(r["_was_string"] for r in normed)

    if len(normed) == 1:
        cnts = list(normed[0]["counts"])
        return _format_rle_output(h, w, cnts, want_str)

    cur_cnts = list(normed[0]["counts"])
    for r in normed[1:]:
        rh, rw = r["size"]
        if rh != h or rw != w:
            return _format_rle_output(0, 0, [], want_str)
        cur_cnts = _rle_merge_pair(cur_cnts, r["counts"], h, w, intersect)

    return _format_rle_output(h, w, cur_cnts, want_str)


def area(rleObjs: dict[str, Any] | list[dict[str, Any]]) -> int | np.ndarray:
    """Compute foreground pixel area of a single RLE dict or a list of RLE dicts."""
    if isinstance(rleObjs, list):
        areas = np.zeros(len(rleObjs), dtype=np.uint32)
        for i, r in enumerate(rleObjs):
            norm = _normalize_rle(r)
            areas[i] = _rle_area_single(norm["counts"])
        return areas

    norm = _normalize_rle(rleObjs)
    return _rle_area_single(norm["counts"])


def toBbox(rleObjs: dict[str, Any] | list[dict[str, Any]]) -> list[float] | np.ndarray:
    """Return bounding box(es) as [x, y, width, height] (0-indexed)."""
    if isinstance(rleObjs, list):
        bbs = np.zeros((len(rleObjs), 4), dtype=np.float64)
        for i, r in enumerate(rleObjs):
            norm = _normalize_rle(r)
            h, w = norm["size"]
            bbs[i] = _rle_to_bbox_single(norm["counts"], h, w)
        return bbs

    norm = _normalize_rle(rleObjs)
    h, w = norm["size"]
    return _rle_to_bbox_single(norm["counts"], h, w)


def iou(
    dt: list[dict[str, Any]] | np.ndarray | list[list[float]],
    gt: list[dict[str, Any]] | np.ndarray | list[list[float]],
    iscrowd: list[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Compute IoU matrix of shape (len(dt), len(gt)) between RLE masks or [x, y, w, h] boxes."""
    dt_is_rle = isinstance(dt, list) and (len(dt) == 0 or isinstance(dt[0], dict))
    gt_is_rle = isinstance(gt, list) and (len(gt) == 0 or isinstance(gt[0], dict))

    if dt_is_rle != gt_is_rle:
        raise ValueError("dt and gt must both be RLE dicts or both be bounding boxes.")

    if not dt_is_rle:
        dt_arr = np.asarray(dt, dtype=np.float64).reshape(-1, 4)
        gt_arr = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
        return _bb_iou(dt_arr, gt_arr, iscrowd)

    dt_norm = [_normalize_rle(r) for r in dt]  
    gt_norm = [_normalize_rle(r) for r in gt]  
    m = len(dt_norm)
    n = len(gt_norm)
    o = np.zeros((m, n), dtype=np.float64)
    if m == 0 or n == 0:
        return o

    dt_bbs = np.array(
        [_rle_to_bbox_single(r["counts"], r["size"][0], r["size"][1]) for r in dt_norm],
        dtype=np.float64,
    ).reshape(-1, 4)
    gt_bbs = np.array(
        [_rle_to_bbox_single(r["counts"], r["size"][0], r["size"][1]) for r in gt_norm],
        dtype=np.float64,
    ).reshape(-1, 4)

    bb_matrix = _bb_iou(dt_bbs, gt_bbs, iscrowd)

    for g in range(n):
        crowd = bool(iscrowd is not None and iscrowd[g])
        gh, gw = gt_norm[g]["size"]
        for d in range(m):
            if bb_matrix[d, g] <= 0.0:
                continue
            dh, dw = dt_norm[d]["size"]
            if dh != gh or dw != gw:
                o[d, g] = -1.0
                continue
            o[d, g] = _rle_pair_iou(dt_norm[d]["counts"], gt_norm[g]["counts"], crowd)

    return o


def frPyObjects(pyObjects: Any, h: int, w: int) -> list[dict[str, Any]]:
    """Convert polygon lists, [x, y, w, h] boxes, or uncompressed RLE dicts to encoded RLE list."""
    if isinstance(pyObjects, dict):
        if "counts" in pyObjects:
            norm = _normalize_rle(pyObjects)
            return [{"size": [h, w], "counts": _rle_to_string(norm["counts"])}]
        raise ValueError("Unsupported dict format in frPyObjects")

    if not isinstance(pyObjects, (list, tuple, np.ndarray)):
        raise ValueError("pyObjects must be a list, tuple, numpy array, or RLE dict")

    if len(pyObjects) == 0:
        return []

    rles: list[dict[str, Any]] = []

    
    arr = np.asarray(pyObjects, dtype=np.float64) if not isinstance(pyObjects[0], (list, tuple, dict)) else None
    if arr is not None:
        boxes = arr.reshape(-1, 4)
        for bx, by, bw, bh in boxes:
            xy = [bx, by, bx, by + bh, bx + bw, by + bh, bx + bw, by]
            cnts = _rle_fr_poly_single(xy, h, w)
            rles.append({"size": [h, w], "counts": _rle_to_string(cnts)})
        return rles

    
    first = pyObjects[0]
    if isinstance(first, dict):
        for obj in pyObjects:
            norm = _normalize_rle(obj)
            rles.append({"size": [h, w], "counts": _rle_to_string(norm["counts"])})
        return rles

    
    
    if isinstance(first, (list, tuple)) and len(first) > 0 and isinstance(first[0], (list, tuple)):
        
        for obj_polys in pyObjects:
            part_rles = [
                {"size": [h, w], "counts": _rle_fr_poly_single(poly, h, w)}
                for poly in obj_polys
                if len(poly) > 0
            ]
            merged = merge(part_rles, intersect=False) if part_rles else {"size": [h, w], "counts": []}
            cnts = merged["counts"] if isinstance(merged["counts"], list) else _rle_fr_string(merged["counts"], h, w)
            rles.append({"size": [h, w], "counts": _rle_to_string(cnts)})
        return rles

    
    for poly in pyObjects:
        cnts = _rle_fr_poly_single(poly, h, w)
        rles.append({"size": [h, w], "counts": _rle_to_string(cnts)})
    return rles