"""Look at join frames and score whether two shots share motion, color, and framing."""
from operator import sub as _sub
from pathlib import Path

from .media import ffmpeg_run

W, H = 32, 18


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


def foreground(raw, width=W, height=H):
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
        return None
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
        return None
    return {
        "fg_cx": sx / mass / width, "fg_cy": sy / mass / height, "fg_fill": hit / total,
        "bg_r": bg0, "bg_g": bg1, "bg_b": bg2,
        "blob": _largest_blob(raw, bg, width, height, mask=mask),
    }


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


def _block_shift(a, b, x0, y0, x1, y1, search, width=W, height=H):
    return _block_shift_window(a, b, x0, y0, x1, y1, 0, 0, search, width, height)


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
    center = next(block for block in blocks if block[0] == 1 and block[1] == 1)
    sdx, sdy = center[2] - cdx, center[3] - cdy
    mag = sum(map(abs, map(_sub, a, b))) / len(a)
    move = {"dx": int(center[2]), "dy": int(center[3]), "mag": round(mag, 2), "sad": round(center[4], 2)}
    camera = {"dx": int(cdx), "dy": int(cdy), "mag": round((cdx * cdx + cdy * cdy) ** 0.5, 2)}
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


def join_score(left, right):
    color = abs(left["tail"]["y"] - right["head"]["y"]) + 0.25 * abs(left["tail"]["r"] - right["head"]["r"])
    framing = 40 * (abs(left["tail"]["cx"] - right["head"]["cx"]) + abs(left["tail"]["cy"] - right["head"]["cy"]))
    scale = abs(left["tail"]["contrast"] - right["head"]["contrast"])
    direction = 18 * (1 - cosine(left["exit"], right["enter"]))
    energy = abs(left["exit"]["mag"] - right["enter"]["mag"])
    return color + framing + scale + direction + energy


def still(ffmpeg, path, when, dest):
    ffmpeg_run(
        [str(ffmpeg), "-nostdin", "-y", "-v", "error", "-ss", f"{max(0, when):.3f}",
         "-i", str(path), "-frames:v", "1", "-update", "1", str(dest)],
        check=True, timeout=30)
