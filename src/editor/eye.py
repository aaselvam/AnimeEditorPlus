"""Look at join frames and score whether two shots share motion, color, and framing."""
import math
import subprocess
from operator import sub as _sub
from pathlib import Path

from .media import ffmpeg_run, inspect_mp4

W, H = 32, 18
SCALE_W, SCALE_H = 64, 36


def grab(ffmpeg, path, when, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_run(
        [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-ss", f"{max(0, when):.3f}",
         "-i", str(path), "-frames:v", "1", "-vf", f"scale={W}:{H}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", str(dest)],
        check=True, timeout=30)
    raw = dest.read_bytes()
    if len(raw) < W * H * 3:
        return bytes(W * H * 3)
    return raw[:W * H * 3]


def luma(raw):
    return [0.3 * raw[i] + 0.6 * raw[i + 1] + 0.1 * raw[i + 2] for i in range(0, len(raw), 3)]


def luma_bytes(raw):
    """Compact integer luma (0..255) for C-accelerated SAD and hold checks."""
    return bytes(
        (r * 77 + g * 150 + b * 29) >> 8
        for r, g, b in zip(raw[0::3], raw[1::3], raw[2::3])
    )


def downsample_rgb_2x(raw, width=W * 2, height=H * 2):
    """Box-average a 2x frame down to (width//2, height//2) RGB24 in Python."""
    out_w, out_h = width // 2, height // 2
    stride = width * 3
    out = bytearray(out_w * out_h * 3)
    dst = 0
    for y in range(out_h):
        r0 = (y * 2) * stride
        r1 = r0 + stride
        for x in range(out_w):
            p0 = r0 + x * 6
            p1 = r1 + x * 6
            out[dst] = (raw[p0] + raw[p0 + 3] + raw[p1] + raw[p1 + 3]) >> 2
            out[dst + 1] = (raw[p0 + 1] + raw[p0 + 4] + raw[p1 + 1] + raw[p1 + 4]) >> 2
            out[dst + 2] = (raw[p0 + 2] + raw[p0 + 5] + raw[p1 + 2] + raw[p1 + 5]) >> 2
            dst += 3
    return bytes(out)


def downsample_luma_2x(lum, width, height):
    """Box-average a luma byte buffer by 2x for coarse block matching."""
    out_w, out_h = width // 2, height // 2
    out = bytearray(out_w * out_h)
    dst = 0
    for y in range(out_h):
        r0 = (y * 2) * width
        r1 = r0 + width
        for x in range(out_w):
            p0 = r0 + x * 2
            p1 = r1 + x * 2
            out[dst] = (lum[p0] + lum[p0 + 1] + lum[p1] + lum[p1 + 1]) >> 2
            dst += 1
    return bytes(out)


def subject_fill(raw):
    """How much of the frame the subject occupies. A close-up fills more than a distant figure."""
    ys = luma(raw)
    mid = sorted(ys)[len(ys) // 2]
    return sum(1 for value in ys if abs(value - mid) > 16) / len(ys)


def foreground(raw, width=W, height=H, return_mask=False):
    """Subject position from pixels that differ from the border, not from the background."""
    margin = 3 if width > W else 2
    rs, gs, bs = [], [], []
    right_edge = width - margin
    bottom_edge = height - margin
    for y in range(height):
        row = y * width * 3
        if y < margin or y >= bottom_edge:
            for x in range(width):
                i = row + x * 3
                rs.append(raw[i])
                gs.append(raw[i + 1])
                bs.append(raw[i + 2])
        else:
            for x in range(margin):
                i = row + x * 3
                rs.append(raw[i])
                gs.append(raw[i + 1])
                bs.append(raw[i + 2])
            for x in range(right_edge, width):
                i = row + x * 3
                rs.append(raw[i])
                gs.append(raw[i + 1])
                bs.append(raw[i + 2])
    if not rs:
        return (None, None, None) if return_mask else None
    mid = len(rs) // 2
    bg0 = sorted(rs)[mid]
    bg1 = sorted(gs)[mid]
    bg2 = sorted(bs)[mid]
    bg = (bg0, bg1, bg2)
    total = width * height
    mask = bytearray(total)
    mass = sx = sy = 0.0
    hit = 0
    idx = 0
    for y in range(height):
        row = y * width * 3
        for x in range(width):
            i = row + x * 3
            dist = abs(raw[i] - bg0) + abs(raw[i + 1] - bg1) + abs(raw[i + 2] - bg2)
            if dist >= 48:
                mask[idx] = 1
                mass += dist
                sx += x * dist
                sy += y * dist
                hit += 1
            idx += 1
    if mass < 1 or hit < 4:
        return (None, mask, bg) if return_mask else None
    info = {
        "fg_cx": sx / mass / width, "fg_cy": sy / mass / height, "fg_fill": hit / total,
        "bg_r": bg0, "bg_g": bg1, "bg_b": bg2,
        "blob": _largest_blob(raw, bg, width, height, mask=mask),
    }
    return (info, mask, bg) if return_mask else info


def _compute_fg_mask(raw, width, height, bg=None):
    """Build foreground binary mask from RGB24 frame using border-median background."""
    if bg is None:
        margin = 3 if width > W else 2
        rs, gs, bs = [], [], []
        right_edge = width - margin
        bottom_edge = height - margin
        for y in range(height):
            row = y * width * 3
            if y < margin or y >= bottom_edge:
                for x in range(width):
                    i = row + x * 3
                    rs.append(raw[i])
                    gs.append(raw[i + 1])
                    bs.append(raw[i + 2])
            else:
                for x in range(margin):
                    i = row + x * 3
                    rs.append(raw[i])
                    gs.append(raw[i + 1])
                    bs.append(raw[i + 2])
                for x in range(right_edge, width):
                    i = row + x * 3
                    rs.append(raw[i])
                    gs.append(raw[i + 1])
                    bs.append(raw[i + 2])
        if not rs:
            return bytearray(width * height), (0, 0, 0)
        mid = len(rs) // 2
        bg = (sorted(rs)[mid], sorted(gs)[mid], sorted(bs)[mid])
    bg0, bg1, bg2 = bg
    total = width * height
    mask = bytearray(total)
    for idx in range(total):
        i = idx * 3
        if abs(raw[i] - bg0) + abs(raw[i + 1] - bg1) + abs(raw[i + 2] - bg2) >= 48:
            mask[idx] = 1
    return mask, bg


def _rgb_to_hsv_bins(r, g, b):
    """Quantize mean RGB (0..255) into (hue_bin 0..11, sat_bin 0..3, luma_bin 0..7)."""
    ri = int(r)
    gi = int(g)
    bi = int(b)
    mx = r if r >= g and r >= b else (g if g >= b else b)
    mn = r if r <= g and r <= b else (g if g <= b else b)
    d = mx - mn
    luma_val = (ri * 77 + gi * 150 + bi * 29) >> 8
    luma_bin = luma_val >> 5
    if luma_bin > 7:
        luma_bin = 7
    elif luma_bin < 0:
        luma_bin = 0
    if mx <= 1e-6 or d <= 1e-6:
        return 0, 0, luma_bin
    sat = d / mx
    sat_bin = int(sat * 4.0)
    if sat_bin > 3:
        sat_bin = 3
    if mx == r:
        h = ((g - b) / d) % 6.0
    elif mx == g:
        h = (b - r) / d + 2.0
    else:
        h = (r - g) / d + 4.0
    hue_bin = int(h * 2.0) % 12
    return hue_bin, sat_bin, luma_bin


def fg_grid(raw, mask=None, bg=None, width=SCALE_W, height=SCALE_H, cols=4, rows=3):
    """Compact cols x rows foreground occupancy & quantized color grid.

    Returns 12 elements of [occ, hue_bin, sat_bin, luma_bin] ints:
    occ in 0..100 (%), hue_bin in 0..11, sat_bin in 0..3, luma_bin in 0..7.
    """
    n_cells = cols * rows
    total = width * height
    if not raw or len(raw) < total * 3:
        return [[0, 0, 0, 0] for _ in range(n_cells)]
    if mask is None:
        mask, _bg = _compute_fg_mask(raw, width, height, bg=bg)
    col_lut = [min(cols - 1, (x * cols) // width) for x in range(width)]
    tot = [0] * n_cells
    hit = [0] * n_cells
    sr = [0] * n_cells
    sg = [0] * n_cells
    sb = [0] * n_cells
    idx = 0
    for y in range(height):
        r_off = min(rows - 1, (y * rows) // height) * cols
        p = y * width * 3
        for x in range(width):
            cell = r_off + col_lut[x]
            tot[cell] += 1
            if mask[idx]:
                hit[cell] += 1
                sr[cell] += raw[p]
                sg[cell] += raw[p + 1]
                sb[cell] += raw[p + 2]
            idx += 1
            p += 3
    out = []
    for c in range(n_cells):
        cnt = hit[c]
        if cnt == 0 or tot[c] == 0:
            out.append([0, 0, 0, 0])
            continue
        occ = int(round(100.0 * cnt / tot[c]))
        if occ > 100:
            occ = 100
        hb, sat_b, lum_b = _rgb_to_hsv_bins(sr[c] / cnt, sg[c] / cnt, sb[c] / cnt)
        out.append([occ, hb, sat_b, lum_b])
    return out


def edge_orientation_hist(luma_buf, mask=None, width=SCALE_W, height=SCALE_H, bins=8):
    """8-bin L1-normalized Sobel edge orientation histogram on foreground pixels."""
    total = width * height
    if not luma_buf or len(luma_buf) < total or width < 3 or height < 3:
        return [0.0] * bins
    hist = [0.0] * bins
    scale = bins / math.pi
    has_mask = mask is not None and len(mask) >= total
    for y in range(1, height - 1):
        row = y * width
        row_u = row - width
        row_d = row + width
        for x in range(1, width - 1):
            idx = row + x
            if has_mask and not mask[idx]:
                continue
            tl = luma_buf[row_u + x - 1]
            t = luma_buf[row_u + x]
            tr = luma_buf[row_u + x + 1]
            l = luma_buf[row + x - 1]
            r = luma_buf[row + x + 1]
            bl = luma_buf[row_d + x - 1]
            b = luma_buf[row_d + x]
            br = luma_buf[row_d + x + 1]
            gx = -tl + tr - 2 * l + 2 * r - bl + br
            gy = -tl - 2 * t - tr + bl + 2 * b + br
            g2 = gx * gx + gy * gy
            if g2 < 400:
                continue
            mag = g2 ** 0.5
            angle = math.atan2(gy, gx) % math.pi
            b_idx = int(angle * scale) % bins
            hist[b_idx] += mag
    norm = sum(hist)
    if norm <= 1e-9:
        return [0.0] * bins
    return [round(v / norm, 3) for v in hist]


def cosine_vec(a, b):
    """Cosine similarity between two equal-length numeric vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    val = dot / ((na * nb) ** 0.5)
    return max(-1.0, min(1.0, val))


def fg_grid_cost(grid_a, grid_b):
    """Spatial IoU mismatch + foreground color-zone distance (0.0=identical, 1.0=disjoint)."""
    if not grid_a or not grid_b or len(grid_a) != len(grid_b):
        return 0.5
    inter = union = 0.0
    color_num = color_den = 0.0
    for cell_a, cell_b in zip(grid_a, grid_b):
        if len(cell_a) < 4 or len(cell_b) < 4:
            continue
        fa = max(0.0, min(1.0, cell_a[0] / 100.0))
        fb = max(0.0, min(1.0, cell_b[0] / 100.0))
        lo = fa if fa < fb else fb
        hi = fa if fa > fb else fb
        inter += lo
        union += hi
        if lo > 0.0:
            dh = abs(cell_a[1] - cell_b[1])
            if dh > 6:
                dh = 12 - dh
            dh_norm = dh / 6.0
            sat_factor = min(1.0, (cell_a[2] + cell_b[2]) / 3.0)
            ds_norm = abs(cell_a[2] - cell_b[2]) / 3.0
            dl_norm = abs(cell_a[3] - cell_b[3]) / 7.0
            cdist = 0.55 * (dh_norm * sat_factor) + 0.20 * ds_norm + 0.25 * dl_norm
            color_num += lo * cdist
            color_den += lo
    if union <= 1e-6:
        return 0.5
    iou_cost = 1.0 - (inter / union)
    color_cost = (color_num / color_den) if color_den > 1e-6 else 1.0
    return round(max(0.0, min(1.0, 0.55 * iou_cost + 0.45 * color_cost)), 4)


def eoh_cost(eoh_a, eoh_b):
    """Edge orientation histogram distance (0.0=aligned, 1.0=orthogonal; 0.5=missing)."""
    if not eoh_a or not eoh_b or len(eoh_a) != len(eoh_b):
        return 0.5
    if sum(abs(v) for v in eoh_a) <= 1e-9 or sum(abs(v) for v in eoh_b) <= 1e-9:
        return 0.5
    return round(max(0.0, min(1.0, 1.0 - cosine_vec(eoh_a, eoh_b))), 4)


def _largest_blob(raw, bg, width, height, mask=None):
    """How much of the frame the biggest foreground shape occupies. A close-up is a large shape."""
    total = width * height
    if mask is None:
        bg0, bg1, bg2 = bg
        mask = bytearray(total)
        for idx in range(total):
            i = idx * 3
            if abs(raw[i] - bg0) + abs(raw[i + 1] - bg1) + abs(raw[i + 2] - bg2) >= 48:
                mask[idx] = 1
    seen = bytearray(total)
    best = 0
    for start in range(total):
        if not mask[start] or seen[start]:
            continue
        stack = [start]
        seen[start] = 1
        size = 0
        while stack:
            index = stack.pop()
            size += 1
            x = index % width
            if x + 1 < width:
                nxt = index + 1
                if mask[nxt] and not seen[nxt]:
                    seen[nxt] = 1
                    stack.append(nxt)
            if x > 0:
                nxt = index - 1
                if mask[nxt] and not seen[nxt]:
                    seen[nxt] = 1
                    stack.append(nxt)
            nxt = index + width
            if nxt < total and mask[nxt] and not seen[nxt]:
                seen[nxt] = 1
                stack.append(nxt)
            nxt = index - width
            if nxt >= 0 and mask[nxt] and not seen[nxt]:
                seen[nxt] = 1
                stack.append(nxt)
        if size > best:
            best = size
    return best / total


def describe(raw, include_fg=True):
    ys = luma(raw)
    n = len(ys)
    r = sum(raw[0::3]) / n
    g = sum(raw[1::3]) / n
    b = sum(raw[2::3]) / n
    y = sum(ys) / n
    mass = sum(abs(v - y) for v in ys) or 1
    cx = sum((i % W) * abs(ys[i] - y) for i in range(n)) / mass / W
    cy = sum((i // W) * abs(ys[i] - y) for i in range(n)) / mass / H
    contrast = (sum((v - y) ** 2 for v in ys) / n) ** 0.5
    look = {"r": r, "g": g, "b": b, "y": y, "cx": cx, "cy": cy, "contrast": contrast}
    if include_fg:
        found = foreground(raw)
        if found:
            look.update(found)
        else:
            look.update({"fg_cx": cx, "fg_cy": cy, "fg_fill": 0.0, "bg_r": r, "bg_g": g, "bg_b": b, "blob": 0.0})
    else:
        look.update({"fg_cx": cx, "fg_cy": cy, "fg_fill": 0.0, "bg_r": r, "bg_g": g, "bg_b": b, "blob": 0.0})
    return look


def motion(prev, curr):
    move, _camera, _subject = split_motion(prev, curr, search=3)
    return move


def held_luma(a, b, limit=2.0):
    """True when two luma buffers represent the same cel."""
    if not a or not b or len(a) != len(b):
        return False
    return sum(map(abs, map(_sub, a, b))) / len(a) < limit


def held(prev, curr, limit=2.0):
    """True when two frames are the same cel, so they must not count as stopped motion."""
    if not prev or not curr or len(prev) != len(curr):
        return False
    return held_luma(luma_bytes(prev), luma_bytes(curr), limit)


def _block_shift_window(a, b, x0, y0, x1, y1, cx, cy, radius, width, height):
    """SAD block match over [cx-radius, cx+radius] x [cy-radius, cy+radius] with row-level early exit."""
    best, dx, dy = 1e9, cx, cy
    min_n = max(4, (x1 - x0) * (y1 - y0) // 4)
    for oy in range(cy - radius, cy + radius + 1):
        sy0 = y0 if y0 + oy >= 0 else -oy
        sy1 = y1 if y1 + oy <= height else height - oy
        rows = sy1 - sy0
        if rows <= 0:
            continue
        for ox in range(cx - radius, cx + radius + 1):
            sx0 = x0 if x0 + ox >= 0 else -ox
            sx1 = x1 if x1 + ox <= width else width - ox
            span = sx1 - sx0
            if span <= 0:
                continue
            n = span * rows
            if n < min_n:
                continue
            limit = best * n
            sad = 0
            for y in range(sy0, sy1):
                ay = y * width + sx0
                by = (y + oy) * width + sx0 + ox
                sad += sum(map(abs, map(_sub, a[ay:ay + span], b[by:by + span])))
                if sad >= limit:
                    break
            else:
                score = sad / n
                if score < best:
                    best, dx, dy = score, ox, oy
    return dx, dy, best


def split_motion(prev, curr, search=6, width=W, height=H,
                 prev_luma=None, curr_luma=None, prev_small=None, curr_small=None):
    """Separate a camera shift from the subject. Held cels are handled by the caller."""
    a = prev_luma if prev_luma is not None else luma_bytes(prev)
    b = curr_luma if curr_luma is not None else luma_bytes(curr)
    bw, bh = max(1, width // 3), max(1, height // 3)
    coarse = search >= 4 and width >= 48 and height >= 24
    if coarse:
        a_small = prev_small if prev_small is not None else downsample_luma_2x(a, width, height)
        b_small = curr_small if curr_small is not None else downsample_luma_2x(b, width, height)
        sw, sh = width // 2, height // 2
        sbw, sbh = max(1, sw // 3), max(1, sh // 3)
        coarse_r = max(1, (search + 1) // 2)
    blocks = []
    for by in range(3):
        y0, y1 = by * bh, min(height, (by + 1) * bh)
        for bx in range(3):
            x0, x1 = bx * bw, min(width, (bx + 1) * bw)
            if coarse:
                cdx0, cdy0, _ = _block_shift_window(
                    a_small, b_small,
                    bx * sbw, by * sbh, min(sw, (bx + 1) * sbw), min(sh, (by + 1) * sbh),
                    0, 0, coarse_r, sw, sh,
                )
                dx, dy, sad = _block_shift_window(
                    a, b, x0, y0, x1, y1, cdx0 * 2, cdy0 * 2, 1, width, height,
                )
            else:
                dx, dy, sad = _block_shift_window(a, b, x0, y0, x1, y1, 0, 0, search, width, height)
            blocks.append((bx, by, dx, dy, sad))
    edge = [block for block in blocks if block[0] in (0, 2) or block[1] in (0, 2)] or blocks

    def median(values):
        ordered = sorted(values)
        return ordered[len(ordered) // 2]

    cdx, cdy = median(block[2] for block in edge), median(block[3] for block in edge)
    outer = [block for block in blocks if block[0] != 1 or block[1] != 1]
    if outer:
        zoom = round(sum((block[0] - 1) * block[2] + (block[1] - 1) * block[3] for block in outer) / len(outer), 3)
        roll = round(sum((block[0] - 1) * block[3] - (block[1] - 1) * block[2] for block in outer) / len(outer), 3)
    else:
        zoom = 0.0
        roll = 0.0
    center = next(block for block in blocks if block[0] == 1 and block[1] == 1)
    sdx, sdy = center[2] - cdx, center[3] - cdy
    mag = sum(map(abs, map(_sub, a, b))) / len(a)
    move = {"dx": int(center[2]), "dy": int(center[3]), "mag": round(mag, 2), "sad": round(center[4], 2)}
    camera = {
        "dx": int(cdx), "dy": int(cdy), "mag": round((cdx * cdx + cdy * cdy) ** 0.5, 2),
        "zoom": zoom, "roll": roll,
    }
    subject = {"dx": int(sdx), "dy": int(sdy), "mag": round((sdx * sdx + sdy * sdy) ** 0.5, 2)}
    return move, camera, subject


def action_motion(prev, curr, camera, width=W, height=H, search=3, prev_luma=None, curr_luma=None):
    """Foreground action: pixels that move differently from the camera and the background."""
    a = prev_luma if prev_luma is not None else luma_bytes(prev)
    b = curr_luma if curr_luma is not None else luma_bytes(curr)
    cdx, cdy = int(camera.get("dx") or 0), int(camera.get("dy") or 0)
    sx = sy = mass = 0.0
    hit = 0
    cx = cy = 0.0
    for y in range(height):
        row = y * width
        py = y - cdy
        py_valid = 0 <= py < height
        py_row = py * width
        for x in range(width):
            bval = b[row + x]
            px = x - cdx
            if py_valid and 0 <= px < width:
                residual = abs(bval - a[py_row + px])
            else:
                residual = 40
            if residual < 14:
                continue
            best, bdx, bdy = 19, cdx, cdy
            for oy in range(-search, search + 1):
                qy = y - oy
                if qy < 0 or qy >= height:
                    continue
                qrow = qy * width
                for ox in range(-search, search + 1):
                    qx = x - ox
                    if qx < 0 or qx >= width:
                        continue
                    dist = abs(bval - a[qrow + qx])
                    if dist < best:
                        best, bdx, bdy = dist, ox, oy
                        if best <= 1:
                            break
                if best <= 1:
                    break
            if best > 18 or (bdx == cdx and bdy == cdy):
                continue
            weight = float(residual)
            sx += (bdx - cdx) * weight
            sy += (bdy - cdy) * weight
            mass += weight
            cx += x * weight
            cy += y * weight
            hit += 1
    if hit < 3 or mass < 1:
        return {"dx": 0, "dy": 0, "mag": 0.0}, 0.0, 0.5, 0.5
    dx, dy = sx / mass, sy / mass
    return (
        {"dx": int(round(dx)), "dy": int(round(dy)), "mag": round((dx * dx + dy * dy) ** 0.5, 2)},
        hit / (width * height),
        cx / mass / width,
        cy / mass / height,
    )


def cosine(a, b):
    denom = ((a["dx"] ** 2 + a["dy"] ** 2) * (b["dx"] ** 2 + b["dy"] ** 2)) ** 0.5
    if denom < 0.5:
        return 0.0
    return (a["dx"] * b["dx"] + a["dy"] * b["dy"]) / denom


def rel_motion(mag, mean_luma):
    """Luminance-normalized motion magnitude so dark scenes are not penalized."""
    return float(mag or 0.0) / max(24.0, 0.55 * float(mean_luma or 0.0) + 18.0)


def _vec_cons(cur_vec, prev_vec, min_norm=0.4):
    cur_n = sum(v * v for v in cur_vec) ** 0.5
    prev_n = sum(v * v for v in prev_vec) ** 0.5
    if cur_n < min_norm or prev_n < min_norm:
        return None
    cos_v = sum(a * b for a, b in zip(cur_vec, prev_vec)) / (cur_n * prev_n)
    return max(0.0, min(1.0, (cos_v + 0.25) / 1.25))


def motion_coherence(move, camera, subject, prev_camera=None, prev_subject=None):
    """Score [0..1] structured motion coherence vs unexplained flicker/jitter."""
    move = move or {}
    camera = camera or {}
    subject = subject or {}
    mag = float(move.get("mag") or 0.0)
    sad = float(move.get("sad") or 0.0)
    if mag < 1.5:
        return 0.0

    cam_dx = float(camera.get("dx") or 0.0)
    cam_dy = float(camera.get("dy") or 0.0)
    cam_zoom = float(camera.get("zoom") or 0.0)
    cam_roll = float(camera.get("roll") or 0.0)
    cam_mag = float(camera.get("mag") or (cam_dx * cam_dx + cam_dy * cam_dy) ** 0.5)

    subj_dx = float(subject.get("dx") or 0.0)
    subj_dy = float(subject.get("dy") or 0.0)
    subj_mag = float(subject.get("mag") or (subj_dx * subj_dx + subj_dy * subj_dy) ** 0.5)

    raw_exp = max(0.0, min(1.0, 1.0 - sad / max(2.0, mag)))
    sad_clean = max(0.0, min(1.0, 1.0 - max(0.0, sad - 10.0) / 36.0))
    disp_ok = min(1.0, (cam_mag + subj_mag) / 2.5) if (mag >= 25.0 and (camera or subject)) else 1.0
    spatial_exp = (0.65 * raw_exp + 0.35 * sad_clean) * (0.45 + 0.55 * disp_ok)

    cons_scores = []
    if prev_camera is not None:
        c_cur = (cam_dx, cam_dy, cam_zoom * 1.5, cam_roll * 1.5)
        c_prev = (
            float(prev_camera.get("dx") or 0.0),
            float(prev_camera.get("dy") or 0.0),
            float(prev_camera.get("zoom") or 0.0) * 1.5,
            float(prev_camera.get("roll") or 0.0) * 1.5,
        )
        c_cons = _vec_cons(c_cur, c_prev)
        if c_cons is not None:
            cons_scores.append(c_cons)
    if prev_subject is not None:
        s_cur = (subj_dx, subj_dy)
        s_prev = (float(prev_subject.get("dx") or 0.0), float(prev_subject.get("dy") or 0.0))
        s_cons = _vec_cons(s_cur, s_prev)
        if s_cons is not None:
            cons_scores.append(s_cons)

    if cons_scores:
        temp_cons = sum(cons_scores) / len(cons_scores)
    elif prev_camera is None and prev_subject is None:
        temp_cons = spatial_exp
    elif (cam_mag + subj_mag) < 0.8 and (abs(float(move.get("dx") or 0.0)) + abs(float(move.get("dy") or 0.0))) < 0.8:
        temp_cons = 0.25
    else:
        temp_cons = spatial_exp

    return round(min(1.0, max(0.0, 0.45 * spatial_exp + 0.55 * temp_cons)), 3)


def glow_metrics(raw, luma_buf=None, width=SCALE_W, height=SCALE_H, mean_luma=None):
    """Track centroid, area fraction, and dominant hue of high-luma focal pixels."""
    total = width * height
    if not raw or total <= 0 or len(raw) < total * 3:
        return {"br_cx": 0.5, "br_cy": 0.5, "br_area": 0.0, "br_hue": 0}
    lum = luma_buf if (luma_buf is not None and len(luma_buf) >= total) else luma_bytes(raw)
    if mean_luma is None:
        mean_luma = sum(lum[:total]) / total
    hist = [0] * 256
    for i in range(total):
        hist[lum[i]] += 1
    target = int(total * 0.95)
    acc = 0
    p95 = 255
    for level, cnt in enumerate(hist):
        acc += cnt
        if acc >= target:
            p95 = level
            break
    rel_thresh = max(95, int(mean_luma + 40.0), p95)

    hits = 0
    sx = sy = 0
    sr = sg = sb = 0
    hue_votes = [0.0] * 12
    idx = 0
    for y in range(height):
        for x in range(width):
            v = lum[idx]
            if v > 205 or v >= rel_thresh:
                p = idx * 3
                r, g, b = raw[p], raw[p + 1], raw[p + 2]
                hits += 1
                sx += x
                sy += y
                sr += r
                sg += g
                sb += b
                h_bin, s_bin, _ = _rgb_to_hsv_bins(r, g, b)
                if s_bin > 0:
                    hue_votes[h_bin] += float(s_bin)
            idx += 1
    if hits <= 0:
        return {"br_cx": 0.5, "br_cy": 0.5, "br_area": 0.0, "br_hue": 0}
    if max(hue_votes) > 0.0:
        br_hue = max(range(12), key=lambda k: hue_votes[k])
    else:
        br_hue = _rgb_to_hsv_bins(sr / hits, sg / hits, sb / hits)[0]
    return {
        "br_cx": round(sx / hits / width, 3),
        "br_cy": round(sy / hits / height, 3),
        "br_area": round(hits / total, 3),
        "br_hue": int(br_hue),
    }


def _clip_seconds(path):
    try:
        clip = inspect_mp4(path)
        if clip.fps:
            return clip.frames / clip.fps
    except (OSError, ValueError, TypeError, ZeroDivisionError):
        return None
    return None


def _still_ready(dest):
    dest = Path(dest)
    try:
        return dest.is_file() and dest.stat().st_size > 0
    except OSError:
        return False


def still(ffmpeg, path, when, dest):
    """Grab one JPEG. Fast input seeks near EOF can exit 0 without writing a file."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    when = max(0.0, float(when or 0))
    seconds = _clip_seconds(path)
    if seconds:
        when = min(when, max(0.0, seconds - 0.05))
    attempts = (
        (when, False),
        (when, True),
        (max(0.0, when - 0.08), True),
        (max(0.0, when - 0.20), True),
        (0.0, True),
    )
    last_error = None
    seen = set()
    for stamp, accurate in attempts:
        key = (round(stamp, 3), accurate)
        if key in seen:
            continue
        seen.add(key)
        dest.unlink(missing_ok=True)
        args = [str(ffmpeg), "-nostdin", "-y", "-v", "error"]
        if accurate:
            args += ["-i", str(path), "-ss", f"{stamp:.3f}"]
        else:
            args += ["-ss", f"{stamp:.3f}", "-i", str(path)]
        args += ["-frames:v", "1", "-update", "1", str(dest)]
        try:
            ffmpeg_run(args, check=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            last_error = exc
            continue
        if _still_ready(dest):
            return dest
    dest.unlink(missing_ok=True)
    raise ValueError(f"Could not grab a still from {Path(path).name}.") from last_error
