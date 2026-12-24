"""Phase 5 Core — Multi-layer V2 compositor for bounded overlap VFX windows.

Composites ONLY the short overlap window (typically 0.4-1.5 s) from two encoded
shot slices using native FFmpeg 7.0.1 filter graphs (zero `geq`, pure stdlib).
"""
import math
from pathlib import Path

COMPOSITE_KINDS = (
    "luma_portal_dark",
    "luma_portal_bright",
    "double_exposure",
    "silhouette_wipe",
    "echo_burst",
    "fg_carry_wipe",
    "split_sync",
)

_DIRECTIONS = ("left", "right", "up", "down")
_BLEND_MODES = ("normal", "screen", "addition")
_BORDER_GRID_CELLS = (0, 1, 2, 3, 4, 7, 8, 9, 10, 11)

_DEFAULT_OVERLAP_S = {
    "luma_portal_dark": 1.05,
    "luma_portal_bright": 0.95,
    "double_exposure": 0.90,
    "silhouette_wipe": 0.55,
    "echo_burst": 0.25,
    "fg_carry_wipe": 0.21,
    "split_sync": 0.70,
}
_MIN_OVERLAP_S = {
    "luma_portal_dark": 0.40,
    "luma_portal_bright": 0.40,
    "double_exposure": 0.40,
    "silhouette_wipe": 0.25,
    "echo_burst": 0.17,
    "fg_carry_wipe": 0.12,
    "split_sync": 0.50,
}

_LUMA_MIXER = (
    "colorchannelmixer="
    "rr=0.299:rg=0.587:rb=0.114:"
    "gr=0.299:gg=0.587:gb=0.114:"
    "br=0.299:bg=0.587:bb=0.114"
)


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _clamp(value, low, high):
    return max(low, min(high, float(value)))


def _matte_dims(width, height):
    """Quarter-to-third working resolution for fast, silky-feathered luma mattes."""
    mw = max(64, min(width, (int(width) // 3) & ~1))
    mh = max(36, min(height, (int(height) // 3) & ~1))
    return mw, mh


def _border_ratio_from_grid(grid):
    if not isinstance(grid, (list, tuple)) or len(grid) != 12:
        return None
    total = 0.0
    for idx in _BORDER_GRID_CELLS:
        cell = grid[idx]
        if isinstance(cell, (list, tuple)) and cell and _is_finite_number(cell[0]):
            total += max(0.0, min(1.0, float(cell[0]) / 100.0))
        else:
            return None
    return round(total / len(_BORDER_GRID_CELLS), 3)


def can_fg_carry_wipe(feat_or_unit):
    """Strictly gate fg_carry_wipe by border_fg_ratio < 0.15 so edge-clipped subjects are never masked."""
    if not isinstance(feat_or_unit, dict):
        return False

    containers = [feat_or_unit]
    for sub_key in ("enter_sig", "head", "look"):
        sub = feat_or_unit.get(sub_key)
        if isinstance(sub, dict):
            containers.append(sub)

    ratio = None
    for c in containers:
        val = c.get("border_fg_ratio")
        if _is_finite_number(val):
            ratio = float(val)
            break
    if ratio is None:
        for c in containers:
            computed = _border_ratio_from_grid(c.get("fg_grid"))
            if computed is not None:
                ratio = computed
                break
    if ratio is None or ratio < 0.0 or ratio >= 0.15:
        return False

    contrast = None
    blob = None
    for c in containers:
        if contrast is None and _is_finite_number(c.get("contrast")):
            contrast = float(c["contrast"])
        if blob is None and _is_finite_number(c.get("blob")):
            blob = float(c["blob"])
        fg = c.get("fg")
        if blob is None and isinstance(fg, dict) and _is_finite_number(fg.get("blob")):
            blob = float(fg["blob"])

    if contrast is not None and contrast < 16.0:
        return False
    if blob is not None and (blob < 0.05 or blob > 0.78):
        return False
    return True


def is_valid_composite(spec):
    """Validate composite dict schema, kind, overlap_s, and anchor_xy."""
    if not isinstance(spec, dict):
        return False
    kind = spec.get("kind")
    if not isinstance(kind, str) or kind not in COMPOSITE_KINDS:
        return False

    if "overlap_s" in spec and spec["overlap_s"] is not None:
        overlap_s = spec["overlap_s"]
        if not _is_finite_number(overlap_s) or not (0.10 <= float(overlap_s) <= 2.5):
            return False

    if "anchor_xy" in spec and spec["anchor_xy"] is not None:
        anchor = spec["anchor_xy"]
        if not isinstance(anchor, (list, tuple)) or len(anchor) != 2:
            return False
        cx, cy = anchor
        if not (_is_finite_number(cx) and _is_finite_number(cy)):
            return False
        if not (0.0 <= float(cx) <= 1.0 and 0.0 <= float(cy) <= 1.0):
            return False

    for key in ("threshold_start", "threshold_end", "softness",
                "zoom_out_end", "zoom_in_start", "opacity"):
        if key in spec and spec[key] is not None and not _is_finite_number(spec[key]):
            return False

    if "blend_mode" in spec and spec["blend_mode"] is not None:
        if spec["blend_mode"] not in _BLEND_MODES:
            return False

    if "direction" in spec and spec["direction"] is not None:
        if spec["direction"] not in _DIRECTIONS:
            return False

    return True


def normalize_composite(spec, max_overlap_s=1.5):
    """Return a canonical composite dict with safe clamped defaults."""
    if not isinstance(spec, dict):
        raise ValueError("Composite spec must be a dict.")
    kind = spec.get("kind")
    if kind not in COMPOSITE_KINDS:
        raise ValueError(f"Unsupported composite kind: {kind!r}")

    if kind == "split_sync":
        max_ov = min(0.90, max(0.50, float(max_overlap_s)))
    else:
        max_ov = max(0.20, float(max_overlap_s))
    min_ov = min(_MIN_OVERLAP_S[kind], max_ov)
    raw_ov = spec.get("overlap_s")
    overlap_s = _DEFAULT_OVERLAP_S[kind] if not _is_finite_number(raw_ov) else float(raw_ov)
    overlap_s = _clamp(overlap_s, min_ov, max_ov)

    raw_anchor = spec.get("anchor_xy")
    if (isinstance(raw_anchor, (list, tuple)) and len(raw_anchor) == 2
            and _is_finite_number(raw_anchor[0]) and _is_finite_number(raw_anchor[1])):
        anchor_xy = [_clamp(raw_anchor[0], 0.0, 1.0), _clamp(raw_anchor[1], 0.0, 1.0)]
    else:
        anchor_xy = [0.5, 0.5]

    raw_ts = spec.get("threshold_start")
    default_ts = 0.08 if kind == "fg_carry_wipe" else 0.06
    thr_start = _clamp(default_ts if not _is_finite_number(raw_ts) else raw_ts, 0.01, 0.50)

    raw_te = spec.get("threshold_end")
    default_te = 0.36 if kind == "fg_carry_wipe" else 0.42
    thr_end = _clamp(default_te if not _is_finite_number(raw_te) else raw_te,
                     min(0.90, thr_start + 0.05), 0.90)

    raw_soft = spec.get("softness")
    softness = _clamp(0.14 if not _is_finite_number(raw_soft) else raw_soft, 0.03, 0.45)

    is_portal = kind in ("luma_portal_dark", "luma_portal_bright")
    default_zout = 2.45 if is_portal else (1.03 if kind == "double_exposure" else 1.0)
    raw_zout = spec.get("zoom_out_end")
    zoom_out_end = _clamp(default_zout if not _is_finite_number(raw_zout) else raw_zout, 1.0, 3.5)

    default_zin = (1.14 if is_portal else
                   1.03 if kind == "double_exposure" else
                   1.06 if kind == "silhouette_wipe" else 1.0)
    raw_zin = spec.get("zoom_in_start")
    zoom_in_start = _clamp(default_zin if not _is_finite_number(raw_zin) else raw_zin, 1.0, 1.6)

    default_blend = "screen" if kind == "double_exposure" else "normal"
    blend_mode = spec.get("blend_mode")
    if blend_mode not in _BLEND_MODES:
        blend_mode = default_blend
    if kind == "double_exposure" and blend_mode == "normal":
        blend_mode = "screen"

    direction = spec.get("direction")
    if direction not in _DIRECTIONS:
        direction = "right"

    raw_op = spec.get("opacity")
    opacity = _clamp(1.0 if not _is_finite_number(raw_op) else raw_op, 0.10, 1.0)

    reason = str(spec.get("reason") or "")
    return {
        "kind": kind,
        "overlap_s": round(overlap_s, 4),
        "anchor_xy": [round(anchor_xy[0], 4), round(anchor_xy[1], 4)],
        "threshold_start": round(thr_start, 4),
        "threshold_end": round(thr_end, 4),
        "softness": round(softness, 4),
        "zoom_out_end": round(zoom_out_end, 4),
        "zoom_in_start": round(zoom_in_start, 4),
        "blend_mode": blend_mode,
        "direction": direction,
        "opacity": round(opacity, 4),
        "reason": reason,
    }


def validate_frame_conservation(shot_a_frames, shot_b_frames, overlap_frames):
    """Assert zero timeline drift: pre_a + overlap + post_b == a + b - overlap."""
    a_f = int(shot_a_frames)
    b_f = int(shot_b_frames)
    ov = int(overlap_frames)
    if a_f < 1 or b_f < 1:
        raise ValueError("Shot frame counts must be positive integers.")
    if ov < 1 or ov > a_f or ov > b_f:
        raise ValueError(
            f"overlap_frames ({ov}) must be in [1, min({a_f}, {b_f})]."
        )
    pre_a = a_f - ov
    post_b = b_f - ov
    expected = a_f + b_f - ov
    actual = pre_a + ov + post_b
    assert actual == expected, f"Frame conservation violated: {actual} != {expected}"
    assert pre_a >= 0 and post_b >= 0, "Negative body frame count."
    return {"pre_a": pre_a, "overlap": ov, "post_b": post_b, "total": actual}


def _prep_chain(width, height, fps):
    return (
        f"scale={width}:{height}:flags=lanczos:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},setsar=1,fps={fps},settb=1/{fps},setpts=PTS-STARTPTS,"
        f"format=yuv420p"
    )


def _portal_graph(norm, n, fps, width, height, invert):
    """Luma-key portal (Clip A on V2 over Clip B on V1) using full-range gbrp matte math."""
    denom = max(1, n - 1)
    dur = n / fps
    end_t = max(1, n - 2) / fps
    ramp_d = max(1.0 / fps, end_t * 0.72)
    rim_st = ramp_d if n >= 4 else 0.0
    rim_d = max(1.0 / fps, end_t - rim_st)
    ramp_src_d = dur + 0.5

    cx, cy = norm["anchor_xy"]
    zout_d = max(0.0, norm["zoom_out_end"] - 1.0)
    zin_d = max(0.0, norm["zoom_in_start"] - 1.0)
    thr_s = norm["threshold_start"]
    thr_e = norm["threshold_end"]
    soft = norm["softness"]
    mw, mh = _matte_dims(width, height)
    rimax = _clamp(0.02 + max(soft, 0.24), 0.14, 0.65)
    sigma = _clamp(max(soft * 48.0, 6.5), 4.5, 14.0)

    if zout_d > 0.001:
        # Fixed-anchor Expo ease-in keeps the portal cavity pinned on screen while zooming.
        a_motion = (
            f"zoompan=z='1+{zout_d:.4f}*pow(min(1,on/{denom}),2.2)':"
            f"x='max(0,min(iw-iw/zoom,{cx:.4f}*iw*(1-1/zoom)))':"
            f"y='max(0,min(ih-ih/zoom,{cy:.4f}*ih*(1-1/zoom)))':"
            f"d=1:s={width}x{height}:fps={fps},format=yuv420p,setsar=1,settb=1/{fps}"
        )
    else:
        a_motion = "null"

    if zin_d > 0.001:
        b_motion = (
            f"zoompan=z='1+{zin_d:.4f}*pow(max(0,1-min(1,on/{denom})),2.2)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
            f"d=1:s={width}x{height}:fps={fps},format=yuv420p,setsar=1,settb=1/{fps}"
        )
    else:
        b_motion = "null"

    neg = ",negate" if invert else ""
    prep = _prep_chain(width, height, fps)
    return ";".join([
        f"[0:v]{prep},{a_motion},split[a_main][a_mraw]",
        f"[1:v]{prep},{b_motion},format=rgba[b_rgba]",
        f"[a_main]format=rgba[a_rgba]",
        f"[a_mraw]scale={mw}:{mh}:flags=bilinear,format=gbrp,{_LUMA_MIXER}{neg}[m_luma]",
        (
            f"color=c=white:s={mw}x{mh}:r={fps}:d={ramp_src_d:.4f},"
            f"format=gbrp,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"fade=t=in:st=0:d={ramp_d:.4f}:color=black,"
            f"colorlevels=romin={thr_s:.4f}:gomin={thr_s:.4f}:bomin={thr_s:.4f}:"
            f"romax={thr_e:.4f}:gomax={thr_e:.4f}:bomax={thr_e:.4f},"
            f"trim=end_frame={n},setpts=PTS-STARTPTS[m_ramp]"
        ),
        (
            f"[m_luma][m_ramp]blend=all_mode=subtract:shortest=1,"
            f"colorlevels=rimin=0.0200:gimin=0.0200:bimin=0.0200:"
            f"rimax={rimax:.4f}:gimax={rimax:.4f}:bimax={rimax:.4f},"
            f"gblur=sigma={sigma:.2f},"
            f"fade=t=out:st={rim_st:.4f}:d={rim_d:.4f}:color=black,"
            f"scale={width}:{height}:flags=bilinear,"
            f"format=gbrp,extractplanes=r,format=gray[m_alpha]"
        ),
        "[a_rgba][m_alpha]alphamerge,format=rgba[a_keyed]",
        f"[b_rgba][a_keyed]overlay=0:0:format=rgb:shortest=1,format=yuv420p,setsar=1,settb=1/{fps}[out]",
    ])


def _double_exposure_graph(norm, n, fps, width, height):
    """Cross-fade A -> blend(A, B, screen/addition) -> B with opposing parallax drift."""
    denom = max(1, n - 1)
    mid = max(1, n // 2)
    half_d = max(1.0 / fps, mid / fps)
    end_idx = max(mid + 1, n - 2) if n >= 5 else n - 1
    second_d = max(1.0 / fps, (end_idx - mid) / fps)

    zout_d = max(0.0, norm["zoom_out_end"] - 1.0)
    zin_d = max(0.0, norm["zoom_in_start"] - 1.0)
    mode = "addition" if norm["blend_mode"] == "addition" else "screen"
    opacity = norm["opacity"]
    blend_op = min(opacity, 0.88) if mode == "addition" else opacity

    if zout_d > 0.001:
        a_motion = (
            f"zoompan=z='1+{zout_d:.4f}*min(1,on/{denom})':"
            f"x='(iw-iw/zoom)*(0.5+0.4*min(1,on/{denom}))':"
            f"y='ih/2-ih/zoom/2':"
            f"d=1:s={width}x{height}:fps={fps},format=yuv420p,setsar=1,settb=1/{fps}"
        )
    else:
        a_motion = "null"

    if zin_d > 0.001:
        b_motion = (
            f"zoompan=z='{1.0 + zin_d:.4f}-{zin_d:.4f}*min(1,on/{denom})':"
            f"x='(iw-iw/zoom)*(0.5-0.4*min(1,on/{denom}))':"
            f"y='ih/2-ih/zoom/2':"
            f"d=1:s={width}x{height}:fps={fps},format=yuv420p,setsar=1,settb=1/{fps}"
        )
    else:
        b_motion = "null"

    prep = _prep_chain(width, height, fps)
    return ";".join([
        f"[0:v]{prep},{a_motion},format=gbrp,split[a_bg][a_bl]",
        f"[1:v]{prep},{b_motion},format=gbrp,split[b_bl][b_fg]",
        (
            f"[a_bl][b_bl]blend=all_mode={mode}:all_opacity={blend_op:.3f}:shortest=1,"
            f"format=rgba,fade=t=in:st=0:d={half_d:.4f}:alpha=1[scr]"
        ),
        "[a_bg]format=rgba[a_rgba]",
        f"[a_rgba][scr]overlay=0:0:format=rgb:shortest=1[ab_mid]",
        f"[b_fg]format=rgba,fade=t=in:st={half_d:.4f}:d={second_d:.4f}:alpha=1[b_rgba]",
        f"[ab_mid][b_rgba]overlay=0:0:format=rgb:shortest=1,format=yuv420p,setsar=1,settb=1/{fps}[out]",
    ])


def _silhouette_wipe_graph(norm, n, fps, width, height):
    """Directional feathered occlusion wipe moving across Clip A to reveal Clip B."""
    denom = max(1, n - 1)
    end_t = max(1, n - 2) / fps
    wipe_d = max(1.0 / fps, end_t)
    src_d = (n / fps) + 0.5
    mw, mh = _matte_dims(width, height)
    sigma = _clamp(norm["softness"] * 50.0, 2.5, 16.0)
    zin_d = max(0.0, norm["zoom_in_start"] - 1.0)
    direction = norm["direction"]
    ease = f"0.5*(1-cos(PI*min(1,t/{wipe_d:.4f})))"

    if direction == "right":
        ox, oy = f"-W+W*{ease}", "0"
    elif direction == "left":
        ox, oy = f"W-W*{ease}", "0"
    elif direction == "down":
        ox, oy = "0", f"-H+H*{ease}"
    else:  # "up"
        ox, oy = "0", f"H-H*{ease}"

    if zin_d > 0.001:
        b_motion = (
            f"zoompan=z='1+{zin_d:.4f}*pow(max(0,1-min(1,on/{denom})),2)':"
            f"x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':"
            f"d=1:s={width}x{height}:fps={fps},format=yuv420p,setsar=1,settb=1/{fps}"
        )
    else:
        b_motion = "null"

    prep = _prep_chain(width, height, fps)
    return ";".join([
        f"[0:v]{prep},format=rgba[a_rgba]",
        f"[1:v]{prep},{b_motion},format=rgba[b_rgba]",
        (
            f"color=c=white:s={mw}x{mh}:r={fps}:d={src_d:.4f},"
            f"format=gbrp,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"trim=end_frame={n},setpts=PTS-STARTPTS[w_base]"
        ),
        (
            f"color=c=black:s={mw}x{mh}:r={fps}:d={src_d:.4f},"
            f"format=gbrp,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"trim=end_frame={n},setpts=PTS-STARTPTS[k_bar]"
        ),
        (
            f"[w_base][k_bar]overlay=x='{ox}':y='{oy}':eval=frame:format=rgb:shortest=1,"
            f"gblur=sigma={sigma:.2f},"
            f"scale={width}:{height}:flags=bilinear,"
            f"format=gbrp,extractplanes=r,format=gray[m_alpha]"
        ),
        "[a_rgba][m_alpha]alphamerge,format=rgba[a_keyed]",
        f"[b_rgba][a_keyed]overlay=0:0:format=rgb:shortest=1,format=yuv420p,setsar=1,settb=1/{fps}[out]",
    ])


def _echo_burst_graph(norm, n, fps, width, height):
    """Brief ghosted tmix motion echo with an exposure snap centered on the cut."""
    mid = max(1, n // 2)
    win_lo = max(0, mid - 2)
    win_hi = min(n - 1, mid + 3)
    pop_hi = min(n - 1, mid + 1)
    dec_lo = min(n - 1, mid + 2)
    dec_hi = min(n - 1, mid + 3)
    prep = _prep_chain(width, height, fps)
    return ";".join([
        f"[0:v]{prep},trim=start_frame=0:end_frame={mid},setpts=PTS-STARTPTS[a_seg]",
        f"[1:v]{prep},trim=start_frame={mid}:end_frame={n},setpts=PTS-STARTPTS[b_seg]",
        f"[a_seg][b_seg]concat=n=2:v=1:a=0,settb=1/{fps},split[sharp][echo_in]",
        "[echo_in]tmix=frames=4:weights='1 2 3 4'[echo_trail]",
        (
            f"[sharp][echo_trail]overlay=0:0:enable='between(n,{win_lo},{win_hi})':shortest=1,"
            f"eq=brightness=0.08:contrast=1.10:enable='between(n,{mid},{pop_hi})',"
            f"eq=brightness=0.03:contrast=1.04:enable='between(n,{dec_lo},{dec_hi})',"
            f"format=yuv420p,setsar=1,settb=1/{fps}[out]"
        ),
    ])


def _fg_carry_wipe_graph(norm, n, fps, width, height):
    """V2 luma/chroma difference matte bringing incoming Clip B's subject early over Clip A."""
    mw, mh = _matte_dims(width, height)
    thr_s = norm["threshold_start"]
    thr_e = norm["threshold_end"]
    sigma = _clamp(norm["softness"] * 34.0, 2.5, 9.0)
    in_d = max(1.0 / float(fps), min(2.0 / float(fps), (n - 1) / float(fps)))
    cut_st = max(0.0, (n - 2.0) / float(fps))
    cut_d = max(0.5 / float(fps), 1.0 / float(fps))
    prep = _prep_chain(width, height, fps)
    return ";".join([
        f"[0:v]{prep},format=rgba[a_rgba]",
        f"[1:v]{prep},split=3[b_fg][b_full][b_mraw]",
        f"[b_mraw]scale={mw}:{mh}:flags=bilinear,format=gbrp,split=2[bm_sharp][bm_blur_in]",
        "[bm_blur_in]gblur=sigma=14.0[bm_bg]",
        (
            f"[bm_sharp][bm_bg]blend=all_mode=difference:shortest=1,{_LUMA_MIXER},"
            f"colorlevels=rimin={thr_s:.4f}:gimin={thr_s:.4f}:bimin={thr_s:.4f}:"
            f"rimax={thr_e:.4f}:gimax={thr_e:.4f}:bimax={thr_e:.4f},"
            f"gblur=sigma={sigma:.2f},"
            f"fade=t=in:st=0:d={in_d:.4f}:color=black,"
            f"scale={width}:{height}:flags=bilinear,"
            "format=gbrp,extractplanes=r,format=gray[m_alpha]"
        ),
        "[b_fg]format=rgba[b_fg_rgba]",
        "[b_fg_rgba][m_alpha]alphamerge,format=rgba[b_keyed]",
        "[a_rgba][b_keyed]overlay=0:0:format=rgb:shortest=1[carry]",
        f"[b_full]format=rgba,fade=t=in:st={cut_st:.4f}:d={cut_d:.4f}:alpha=1[b_bg_cut]",
        f"[carry][b_bg_cut]overlay=0:0:format=rgb:shortest=1,format=yuv420p,setsar=1,settb=1/{fps}[out]",
    ])


def _split_sync_graph(norm, n, fps, width, height):
    """Dual-momentum horizontal/vertical split-screen sliding into full-frame Clip B."""
    direction = norm["direction"]
    hw = max(2, (width // 2) & ~1)
    hh = max(2, (height // 2) & ~1)
    slide_st = max(1.0 / float(fps), round(n * 0.58) / float(fps))
    slide_dur = max(1.0 / float(fps), max(1, n - 1) / float(fps) - slide_st)
    src_d = (n / float(fps)) + 0.5
    ease = f"pow(min(1,max(0,(t-{slide_st:.4f})/{slide_dur:.4f})),2.2)"

    if direction == "right":
        ox, oy = f"{hw}*(1-{ease})", "0"
        sx, sy = f"{hw}*(1-{ease})-2", "0"
        seam_w, seam_h = 4, height
    elif direction == "left":
        ox, oy = f"-{hw}*(1-{ease})", "0"
        sx, sy = f"{hw}+{hw}*{ease}-2", "0"
        seam_w, seam_h = 4, height
    elif direction == "down":
        ox, oy = "0", f"{hh}*(1-{ease})"
        sx, sy = "0", f"{hh}*(1-{ease})-2"
        seam_w, seam_h = width, 4
    else:
        ox, oy = "0", f"-{hh}*(1-{ease})"
        sx, sy = "0", f"{hh}+{hh}*{ease}-2"
        seam_w, seam_h = width, 4

    prep = _prep_chain(width, height, fps)
    return ";".join([
        f"[0:v]{prep}[a_base]",
        f"[1:v]{prep}[b_fg]",
        (
            f"color=c=white:s={seam_w}x{seam_h}:r={fps}:d={src_d:.4f},"
            f"format=rgba,settb=1/{fps},setpts=PTS-STARTPTS,"
            f"fade=t=out:st={slide_st:.4f}:d={slide_dur:.4f}:alpha=1,"
            f"trim=end_frame={n},setpts=PTS-STARTPTS[seam]"
        ),
        f"[a_base][b_fg]overlay=x='{ox}':y='{oy}':eval=frame:shortest=1[split_ab]",
        f"[split_ab][seam]overlay=x='{sx}':y='{sy}':eval=frame:shortest=1,format=yuv420p,setsar=1,settb=1/{fps}[out]",
    ])


def build_composite_graph(spec, overlap_frames, fps=24, width=1920, height=1080):
    """Build FFmpeg filter_complex consuming [0:v] & [1:v] and producing [out]."""
    norm = normalize_composite(spec)
    n = int(overlap_frames)
    if n < 2:
        raise ValueError(f"overlap_frames must be >= 2, got {overlap_frames}")
    fps_i = int(fps)
    if fps_i < 1:
        raise ValueError(f"fps must be >= 1, got {fps}")
    w = max(16, int(width) & ~1)
    h = max(16, int(height) & ~1)

    kind = norm["kind"]
    if kind == "luma_portal_dark":
        return _portal_graph(norm, n, fps_i, w, h, invert=False)
    if kind == "luma_portal_bright":
        return _portal_graph(norm, n, fps_i, w, h, invert=True)
    if kind == "double_exposure":
        return _double_exposure_graph(norm, n, fps_i, w, h)
    if kind == "silhouette_wipe":
        return _silhouette_wipe_graph(norm, n, fps_i, w, h)
    if kind == "fg_carry_wipe":
        return _fg_carry_wipe_graph(norm, n, fps_i, w, h)
    if kind == "split_sync":
        return _split_sync_graph(norm, n, fps_i, w, h)
    return _echo_burst_graph(norm, n, fps_i, w, h)


def render_composite(run_fn, shot_a_path, shot_b_path, spec, a_start_frame, b_start_frame,
                     overlap_frames, dest, enc_args, fps=24, width=1920, height=1080):
    """Render only the overlap window from two shot slices into dest via run_fn."""
    n = int(overlap_frames)
    a0 = int(a_start_frame)
    b0 = int(b_start_frame)
    fps_i = int(fps)
    if n < 2:
        raise ValueError(f"overlap_frames must be >= 2, got {overlap_frames}")
    if a0 < 0 or b0 < 0:
        raise ValueError("Start frames must be non-negative.")

    norm = normalize_composite(spec)
    body_graph = build_composite_graph(norm, n, fps=fps_i, width=width, height=height)
    prefix = (
        f"[0:v]trim=start_frame={a0}:end_frame={a0 + n},"
        f"setpts=PTS-STARTPTS,fps={fps_i},settb=1/{fps_i}[_c0];"
        f"[1:v]trim=start_frame={b0}:end_frame={b0 + n},"
        f"setpts=PTS-STARTPTS,fps={fps_i},settb=1/{fps_i}[_c1];"
    )
    full_graph = prefix + body_graph.replace("[0:v]", "[_c0]").replace("[1:v]", "[_c1]")
    out_path = Path(dest)
    run_fn([
        "-i", str(shot_a_path),
        "-i", str(shot_b_path),
        "-filter_complex", full_graph,
        "-map", "[out]",
        "-frames:v", str(n),
        *enc_args,
        str(out_path),
    ])
    return out_path
