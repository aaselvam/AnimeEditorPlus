"""Continuous C1-smooth velocity engine for beat-locked AMV time remapping.

Replaces coarse piecewise-constant speed presets with strictly monotonic C1 cubic
Hermite time-remapping splines S(t): [0, slot_dur] -> [0, src_dur] whose
instantaneous speed v(t) = S'(t) stays strictly within [min_rate, max_rate].

Pure Python standard library only (runs under ``python -B -S``).

Canonical curve dictionary format::

    {
        "preset": "whip_u_curve",          # curve name
        "kind": "spline",                  # "spline" or "constant"
        "rate": 1.15,                      # exact integral average src_dur / slot_dur
        "easing": "cubic_hermite",
        "slot_dur": 2.4,
        "src_dur": 2.76,
        "min_rate": 0.55,
        "max_rate": 2.60,
        "points": [(t_tl, t_src), ...],    # strictly increasing (0,0) .. (slot_dur, src_dur)
        "segments": ((frac_end, speed), ...),  # compatible with looks.speed_spec
        "apex_tl": None,                   # optional locked timeline apex seconds
        "apex_src": None,                  # optional locked source apex seconds
    }
"""

from bisect import bisect_right
import math


DEFAULT_MIN_RATE = 0.40
DEFAULT_MAX_RATE = 3.50
_QUAD_STEPS = 256
_EPS = 1e-9
# Piecewise-linear setpts / XML keyframes sample the C1 Hermite curve every
# timeline frame at 24 fps so in-between drift stays under ~0.5 frame.
_HERMITE_SAMPLE_FPS = 24.0
_HERMITE_SAMPLE_FRAMES = 1


def _clamp(value, lo, hi):
    return lo if value < lo else (hi if value > hi else value)


def _smootherstep(u):
    u = _clamp(u, 0.0, 1.0)
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _normalize_rate_bounds(min_rate, max_rate):
    lo = max(0.10, float(min_rate))
    hi = max(lo + 1e-4, float(max_rate))
    return lo, hi


def _normalize_duration(slot_dur):
    return max(0.02, float(slot_dur))


def _integrate_profile(weights, target_avg, min_rate, max_rate):
    """Water-fill scale positive ``weights`` into [min_rate, max_rate] with exact mean.

    Uses bisection on I(alpha) = mean(clip(alpha * w, min_rate, max_rate)).
    Because I(alpha) is continuous and monotonically non-decreasing in alpha,
    exact integral conservation is guaranteed whenever min_rate <= target_avg <= max_rate.
    """
    n = len(weights)
    if n == 0:
        return []
    target = _clamp(float(target_avg), min_rate, max_rate)
    if target <= min_rate + _EPS:
        return [min_rate] * n
    if target >= max_rate - _EPS:
        return [max_rate] * n

    safe_w = [max(1e-4, float(w)) for w in weights]
    w_min = min(safe_w)
    w_max = max(safe_w)
    if abs(w_max - w_min) < 1e-12:
        return [target] * n

    lo = min_rate / w_max
    hi = max_rate / w_min
    inv_n = 1.0 / n
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        avg = 0.0
        for w in safe_w:
            v = mid * w
            if v < min_rate:
                v = min_rate
            elif v > max_rate:
                v = max_rate
            avg += v
        avg *= inv_n
        if avg < target:
            lo = mid
        else:
            hi = mid
        if abs(avg - target) < 1e-12:
            break

    alpha = 0.5 * (lo + hi)
    speeds = [_clamp(alpha * w, min_rate, max_rate) for w in safe_w]
    return speeds


def _cumulative_from_speeds(speeds, duration):
    """Return dense (t_grid, s_grid) from piecewise-constant midpoint speeds."""
    n = len(speeds)
    dt = duration / n
    t_grid = [0.0] * (n + 1)
    s_grid = [0.0] * (n + 1)
    s = 0.0
    for i in range(n):
        t_grid[i + 1] = (i + 1) * dt
        s += speeds[i] * dt
        s_grid[i + 1] = s
    t_grid[-1] = duration
    return t_grid, s_grid


def _resample_adaptive(t_grid, s_grid, v_grid, samples, mandatory_t=()):
    """Select strictly increasing knot times denser where speed curvature is high."""
    n = len(v_grid)
    duration = t_grid[-1]
    target_k = max(6, min(28, int(samples)))

    # Build curvature/slope-change weight per subinterval.
    dt = duration / n
    dv_weights = [0.0] * n
    total_dv = 0.0
    for i in range(n):
        prev_v = v_grid[i - 1] if i > 0 else v_grid[i]
        next_v = v_grid[i + 1] if i + 1 < n else v_grid[i]
        dv = abs(v_grid[i] - prev_v) + abs(next_v - v_grid[i])
        dv_weights[i] = dv
        total_dv += dv

    # Blend uniform density (35%) with curvature density (65%) for balanced breakpoints.
    cum = [0.0] * (n + 1)
    base_w = 0.35 / n
    curv_scale = (0.65 / total_dv) if total_dv > 1e-9 else (0.65 / n)
    for i in range(n):
        w = base_w + (dv_weights[i] * curv_scale if total_dv > 1e-9 else curv_scale)
        cum[i + 1] = cum[i] + w
    cum[-1] = 1.0

    # Invert cumulative weight density at target_k - 1 knots.
    knot_times = [0.0]
    for k in range(1, target_k - 1):
        goal = k / (target_k - 1)
        idx = bisect_right(cum, goal) - 1
        idx = max(0, min(n - 1, idx))
        c0, c1 = cum[idx], cum[idx + 1]
        frac = (goal - c0) / (c1 - c0) if c1 > c0 + 1e-12 else 0.0
        t = (idx + frac) * dt
        knot_times.append(t)
    knot_times.append(duration)

    # Merge mandatory interior timestamps (e.g. locked apex).
    for mt in mandatory_t:
        if 1e-4 < mt < duration - 1e-4:
            # Drop any auto-knot too close to the mandatory knot to avoid micro-slivers.
            min_sep = max(0.008, duration * 0.018)
            knot_times = [
                t for t in knot_times
                if t <= 1e-12 or t >= duration - 1e-12 or abs(t - mt) >= min_sep
            ]
            knot_times.append(float(mt))

    knot_times.sort()

    # Deduplicate any nearly identical knots while preserving endpoints.
    cleaned = [0.0]
    for t in knot_times[1:-1]:
        if t - cleaned[-1] > 1e-4 and duration - t > 1e-4:
            cleaned.append(t)
    cleaned.append(duration)

    # Interpolate exact source values on dense grid.
    points = []
    for t in cleaned:
        if t <= 0.0:
            points.append((0.0, 0.0))
        elif t >= duration:
            points.append((duration, s_grid[-1]))
        else:
            idx = min(n - 1, max(0, int(t / dt)))
            t0, t1 = t_grid[idx], t_grid[idx + 1]
            frac = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            s = s_grid[idx] + frac * (s_grid[idx + 1] - s_grid[idx])
            points.append((t, s))
    return points


def _build_curve(
    preset,
    slot_dur,
    points,
    min_rate,
    max_rate,
    kind="spline",
    easing="cubic_hermite",
    apex_tl=None,
    apex_src=None,
):
    """Build a canonical curve dict from strictly increasing (t_tl, t_src) points."""
    slot_dur = _normalize_duration(slot_dur)
    min_rate, max_rate = _normalize_rate_bounds(min_rate, max_rate)

    # Ensure strictly increasing endpoints and clean numeric precision.
    clean_pts = [(0.0, 0.0)]
    for t, s in points[1:-1]:
        t = _clamp(float(t), 0.0, slot_dur)
        if t <= clean_pts[-1][0] + 1e-5 or slot_dur - t <= 1e-5:
            continue
        # Guard strict monotonicity inside [min_rate, max_rate].
        dt = t - clean_pts[-1][0]
        s_lo = clean_pts[-1][1] + dt * min_rate
        s_hi = clean_pts[-1][1] + dt * max_rate
        s = _clamp(float(s), s_lo, s_hi)
        clean_pts.append((t, s))

    last_t, last_s = clean_pts[-1]
    end_s = float(points[-1][1])
    rem_dt = slot_dur - last_t
    if rem_dt > 1e-9:
        end_s = _clamp(end_s, last_s + rem_dt * min_rate, last_s + rem_dt * max_rate)
    clean_pts.append((slot_dur, end_s))

    # Build segments compatible with looks.speed_spec / looks.speed_average_rate.
    segments = []
    for i in range(1, len(clean_pts)):
        t0, s0 = clean_pts[i - 1]
        t1, s1 = clean_pts[i]
        dt = t1 - t0
        speed = (s1 - s0) / dt if dt > 1e-12 else 1.0
        frac_end = 1.0 if i == len(clean_pts) - 1 else (t1 / slot_dur)
        segments.append((round(frac_end, 6), round(speed, 6)))

    src_dur = clean_pts[-1][1]
    rate = src_dur / slot_dur if slot_dur > 0 else 1.0

    # Round stored points gently without breaking monotonicity or apex accuracy.
    out_pts = [(round(t, 6), round(s, 6)) for t, s in clean_pts]
    out_pts[0] = (0.0, 0.0)
    out_pts[-1] = (round(slot_dur, 6), round(src_dur, 6))

    return {
        "preset": str(preset),
        "kind": str(kind),
        "rate": round(rate, 6),
        "easing": str(easing),
        "slot_dur": round(slot_dur, 6),
        "src_dur": round(src_dur, 6),
        "min_rate": round(min_rate, 6),
        "max_rate": round(max_rate, 6),
        "points": out_pts,
        "segments": tuple(segments),
        "apex_tl": round(float(apex_tl), 6) if apex_tl is not None else None,
        "apex_src": round(float(apex_src), 6) if apex_src is not None else None,
    }


def constant_curve(slot_dur, rate=1.0, preset=None, min_rate=DEFAULT_MIN_RATE, max_rate=DEFAULT_MAX_RATE):
    """Build a canonical constant-speed curve dict."""
    slot_dur = _normalize_duration(slot_dur)
    min_rate, max_rate = _normalize_rate_bounds(min_rate, max_rate)
    r = _clamp(float(rate), min_rate, max_rate)
    if preset is None:
        preset = "normal" if abs(r - 1.0) < 0.01 else f"scale_{round(r * 100)}"
    return _build_curve(
        preset=preset,
        slot_dur=slot_dur,
        points=[(0.0, 0.0), (slot_dur, slot_dur * r)],
        min_rate=min_rate,
        max_rate=max_rate,
        kind="constant",
        easing="constant",
    )


def _hermite_slopes(points, min_rate, max_rate):
    """Compute C1 Fritsch-Carlson monotonic slopes bounded in [min_rate, max_rate].

    Guarantees both exact C1 continuity at every knot and that the quadratic
    derivative S'_k(u) on every interval [t_k, t_{k+1}] stays strictly within
    [min_rate, max_rate].
    """
    n = len(points)
    if n < 2:
        return [1.0] * n
    h = [points[i + 1][0] - points[i][0] for i in range(n - 1)]
    d = [
        (points[i + 1][1] - points[i][1]) / h[i] if h[i] > 1e-12 else 1.0
        for i in range(n - 1)
    ]
    if n == 2:
        return [d[0], d[0]]

    m = [0.0] * n
    # Fritsch-Butland weighted harmonic mean at interior knots (always inside [d_{i-1}, d_i]).
    for i in range(1, n - 1):
        d0, d1 = d[i - 1], d[i]
        if d0 <= 0.0 or d1 <= 0.0:
            m[i] = min_rate
        else:
            w1 = 2.0 * h[i] + h[i - 1]
            w2 = h[i] + 2.0 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d0 + w2 / d1)

    # Shape-preserving one-sided endpoint slopes.
    m0 = ((2.0 * h[0] + h[1]) * d[0] - h[0] * d[1]) / (h[0] + h[1])
    if m0 < 0.0:
        m0 = 0.0
    elif m0 > 3.0 * d[0]:
        m0 = 3.0 * d[0]
    m[0] = _clamp(m0, min_rate, max_rate)

    mn = ((2.0 * h[-1] + h[-2]) * d[-1] - h[-1] * d[-2]) / (h[-1] + h[-2])
    if mn < 0.0:
        mn = 0.0
    elif mn > 3.0 * d[-1]:
        mn = 3.0 * d[-1]
    m[-1] = _clamp(mn, min_rate, max_rate)

    # Clamp endpoint slopes slightly inward if needed so interior quadratic derivative
    # stays strictly inside [min_rate, max_rate]. Since S'_k(u) - d_k scales linearly
    # when (m_k, m_{k+1}) are shrunk toward d_k, scaling by alpha fixes any overshoot.
    lo_bound = max(1e-6, float(min_rate))
    hi_bound = float(max_rate)
    for _ in range(6):
        adjusted = False
        for i in range(n - 1):
            di = d[i]
            m0_i = m[i]
            m1_i = m[i + 1]
            # Derivative S'(u) = a*u^2 + b*u + c on u in [0, 1].
            a = 3.0 * (m0_i + m1_i - 2.0 * di)
            b = -2.0 * (2.0 * m0_i + m1_i - 3.0 * di)
            c = m0_i
            extrema = [m0_i, m1_i]
            if abs(a) > 1e-12:
                u_star = -b / (2.0 * a)
                if 0.0 < u_star < 1.0:
                    extrema.append(a * u_star * u_star + b * u_star + c)
            v_lo = min(extrema)
            v_hi = max(extrema)
            alpha = 1.0
            if v_lo < lo_bound - 1e-9 and v_lo < di:
                alpha = min(alpha, max(0.0, (di - lo_bound) / (di - v_lo)))
            if v_hi > hi_bound + 1e-9 and v_hi > di:
                alpha = min(alpha, max(0.0, (hi_bound - di) / (v_hi - di)))
            if alpha < 1.0 - 1e-9:
                m[i] = di + alpha * (m0_i - di)
                m[i + 1] = di + alpha * (m1_i - di)
                adjusted = True
        if not adjusted:
            break
    return m


def _curve_bounds(curve):
    min_r = float(curve.get("min_rate", DEFAULT_MIN_RATE))
    max_r = float(curve.get("max_rate", DEFAULT_MAX_RATE))
    return _normalize_rate_bounds(min_r, max_r)


def _curve_points(curve):
    pts = curve.get("points")
    if pts and len(pts) >= 2:
        return pts
    slot_dur = _normalize_duration(curve.get("slot_dur", 1.0))
    rate = float(curve.get("rate", 1.0))
    return [(0.0, 0.0), (slot_dur, slot_dur * rate)]


def _solve_bounded_span(duration, src_span, v_boundary, boundary_at_end, bloom_frac, min_rate, max_rate, steps=128):
    """Solve a single smooth monotonic span matching exact integral and boundary speed.

    When ``boundary_at_end`` is True, speed smoothly decelerates/glides into
    ``v_boundary`` at u = 1 with zero slope (C1 flat slow-mo arrival).
    When False, speed holds near ``v_boundary`` from u = 0 across ``bloom_frac``
    before ramping out smoothly.
    """
    duration = max(1e-5, float(duration))
    avg = _clamp(float(src_span) / duration, min_rate, max_rate)
    v_b = _clamp(float(v_boundary), min_rate, max_rate)

    if abs(avg - v_b) < 1e-6:
        speeds = [avg] * steps
        return _cumulative_from_speeds(speeds, duration)[0], _cumulative_from_speeds(speeds, duration)[1], speeds

    def make_phi(u_norm, plateau):
        if boundary_at_end:
            # 1 at u=0, flat 0 at u=1; increasing plateau widens fast lead-in.
            denom = max(1e-4, 1.0 - plateau)
            return 1.0 - _smootherstep((u_norm - plateau) / denom)
        # Flat 0 on [0, plateau], rising smoothly to 1 at u=1.
        denom = max(1e-4, 1.0 - plateau)
        return _smootherstep((u_norm - plateau) / denom)

    u_mids = [(i + 0.5) / steps for i in range(steps)]
    direction = 1.0 if avg > v_b else -1.0

    # Try preferred bloom/plateau first, reducing only if integral needs room to avoid harsh clip.
    if avg > v_b:
        plateaus = (bloom_frac, bloom_frac * 0.5, 0.0) if not boundary_at_end else (0.0, 0.25, 0.50, 0.72)
    else:
        plateaus = (0.0,)

    chosen_speeds = None
    for p in plateaus:
        phi = [make_phi(u, p) for u in u_mids]
        # Bisect amplitude c >= 0 on v(u) = clip(v_b + direction * c * phi(u), min_rate, max_rate).
        max_c = (max_rate - min_rate) * 6.0
        lo, hi = 0.0, max_c
        # Check if max_c reaches avg.
        def eval_mean(amp):
            total = 0.0
            for ph in phi:
                v = _clamp(v_b + direction * amp * ph, min_rate, max_rate)
                total += v
            return total / steps

        m_hi = eval_mean(hi)
        if (direction > 0 and m_hi < avg - 1e-4) or (direction < 0 and m_hi > avg + 1e-4):
            continue

        for _ in range(48):
            mid = 0.5 * (lo + hi)
            m_mid = eval_mean(mid)
            if (direction > 0 and m_mid < avg) or (direction < 0 and m_mid > avg):
                lo = mid
            else:
                hi = mid
            if abs(m_mid - avg) < 1e-11:
                break
        amp = 0.5 * (lo + hi)
        chosen_speeds = [_clamp(v_b + direction * amp * ph, min_rate, max_rate) for ph in phi]
        break

    if chosen_speeds is None:
        # Extreme fallback: water-fill gentle ramp toward avg while staying in bounds.
        phi = [make_phi(u, 0.0) for u in u_mids]
        weights = [v_b + direction * (max_rate - min_rate) * 0.5 * ph for ph in phi]
        chosen_speeds = _integrate_profile(weights, avg, min_rate, max_rate)

    # Exact tiny residual correction if quadrature drifted due to clamping near u=0 or u=1.
    actual_avg = sum(chosen_speeds) / steps
    if abs(actual_avg - avg) > 1e-8:
        err = avg - actual_avg
        # Distribute correction proportionally to headroom so boundary stays smooth.
        room = [(max_rate - v) if err > 0 else (v - min_rate) for v in chosen_speeds]
        total_room = sum(room)
        if total_room > 1e-12:
            scale = min(1.0, abs(err) * steps / total_room)
            sign = 1.0 if err > 0 else -1.0
            chosen_speeds = [
                _clamp(v + sign * scale * r, min_rate, max_rate)
                for v, r in zip(chosen_speeds, room)
            ]

    t_grid, s_grid = _cumulative_from_speeds(chosen_speeds, duration)
    # Snap final endpoint strictly to src_span (within float epsilon).
    if s_grid[-1] > 1e-12 and abs(s_grid[-1] - avg * duration) > 1e-9:
        scale = (avg * duration) / s_grid[-1]
        s_grid = [s * scale for s in s_grid]
    return t_grid, s_grid, chosen_speeds


# ---------------------------------------------------------------------------
# Public Curve Generators
# ---------------------------------------------------------------------------

def whip_u_curve(
    slot_dur,
    target_avg=1.0,
    depth=0.45,
    min_rate=0.42,
    max_rate=3.40,
    samples=16,
):
    """Classic AMV U-curve: fast whip-in -> silky slow-mo trough -> explosive whip-out.

    First ~16% whips in briskly, middle ~56% holds a smooth slow-mo trough, and
    final ~16% whips out explosively. Analytically normalized so
    ``|S(slot_dur) - slot_dur * target_avg| < 1e-4`` inside ``[min_rate, max_rate]``.
    """
    slot_dur = _normalize_duration(slot_dur)
    min_rate, max_rate = _normalize_rate_bounds(min_rate, max_rate)
    depth = _clamp(float(depth), 0.0, 0.95)
    target = _clamp(float(target_avg), min_rate, max_rate)

    if depth < 1e-4:
        return constant_curve(slot_dur, rate=target, preset="whip_u_curve", min_rate=min_rate, max_rate=max_rate)

    mid_w = max(0.28, 1.0 - 0.88 * depth)
    edge_amp = 4.20 * depth

    weights = []
    for i in range(_QUAD_STEPS):
        u = (i + 0.5) / _QUAD_STEPS
        in_wing = 1.0 - _smootherstep(u / 0.22)
        out_wing = _smootherstep((u - 0.78) / 0.22)
        weights.append(mid_w + edge_amp * (in_wing + out_wing))

    speeds = _integrate_profile(weights, target, min_rate, max_rate)
    t_grid, s_grid = _cumulative_from_speeds(speeds, slot_dur)
    points = _resample_adaptive(t_grid, s_grid, speeds, samples=samples)
    return _build_curve(
        preset="whip_u_curve",
        slot_dur=slot_dur,
        points=points,
        min_rate=min_rate,
        max_rate=max_rate,
        kind="spline",
        easing="cubic_hermite",
    )


def apex_lock_ramp(
    slot_dur,
    src_dur,
    src_apex,
    tl_apex,
    hold_speed=0.58,
    min_rate=0.40,
    max_rate=3.50,
    samples=18,
):
    """The 'Kiss on the Beat' solver: locks an interior source apex to a timeline beat.

    Joins two C1-smooth monotonic spans at ``(tl_apex, src_apex)``:
      - Span 1: ``[0 -> tl_apex]`` maps ``[0 -> src_apex]``
      - Span 2: ``[tl_apex -> slot_dur]`` maps ``[src_apex -> src_dur]``

    Guarantees ``|eval_src(curve, tl_apex) - src_apex| <= 0.02`` s and drops smoothly
    into slow-mo (``<= max(0.75, hold_speed + 0.15)``) right around ``tl_apex``
    whenever geometrically feasible inside ``[min_rate, max_rate]``.
    """
    slot_dur = _normalize_duration(slot_dur)
    min_rate, max_rate = _normalize_rate_bounds(min_rate, max_rate)
    src_dur = _clamp(float(src_dur), slot_dur * min_rate, slot_dur * max_rate)
    tl_apex = _clamp(float(tl_apex), 0.0, slot_dur)
    src_apex = _clamp(float(src_apex), 0.0, src_dur)

    has_span1 = tl_apex > 1e-4
    has_span2 = (slot_dur - tl_apex) > 1e-4

    # Clamp feasible src_apex so neither span violates [min_rate, max_rate].
    if has_span1 and has_span2:
        lo_a = max(tl_apex * min_rate, src_dur - (slot_dur - tl_apex) * max_rate)
        hi_a = min(tl_apex * max_rate, src_dur - (slot_dur - tl_apex) * min_rate)
        if lo_a <= hi_a:
            src_apex = _clamp(src_apex, lo_a, hi_a)
        avg1 = src_apex / tl_apex
        avg2 = (src_dur - src_apex) / (slot_dur - tl_apex)
    elif has_span1:
        src_apex = src_dur
        avg1 = src_dur / slot_dur
        avg2 = avg1
    else:
        src_apex = 0.0
        avg2 = src_dur / slot_dur
        avg1 = avg2

    # Choose a shared C1 apex speed that respects both spans' average budgets.
    v_apex = _clamp(float(hold_speed), min_rate, max_rate)
    if has_span1:
        v_apex = min(v_apex, max(min_rate, avg1))
    if has_span2:
        v_apex = min(v_apex, max(min_rate, avg2))

    # Build combined dense timeline/source grid with exact apex boundary.
    all_points = [(0.0, 0.0)]
    if has_span1 and has_span2:
        k1 = max(4, round(samples * tl_apex / slot_dur))
        k2 = max(4, samples - k1 + 1)
        t1, s1, v1 = _solve_bounded_span(
            tl_apex, src_apex, v_apex, boundary_at_end=True, bloom_frac=0.0,
            min_rate=min_rate, max_rate=max_rate, steps=128,
        )
        t2, s2, v2 = _solve_bounded_span(
            slot_dur - tl_apex, src_dur - src_apex, v_apex, boundary_at_end=False, bloom_frac=0.25,
            min_rate=min_rate, max_rate=max_rate, steps=128,
        )
        pts1 = _resample_adaptive(t1, s1, v1, samples=k1)
        pts2 = _resample_adaptive(t2, s2, v2, samples=k2)
        all_points.extend(pts1[1:-1])
        all_points.append((tl_apex, src_apex))
        for dt_p, ds_p in pts2[1:-1]:
            all_points.append((tl_apex + dt_p, src_apex + ds_p))
        all_points.append((slot_dur, src_dur))
    elif has_span1:
        t1, s1, v1 = _solve_bounded_span(
            slot_dur, src_dur, v_apex, boundary_at_end=True, bloom_frac=0.0,
            min_rate=min_rate, max_rate=max_rate, steps=_QUAD_STEPS,
        )
        all_points = _resample_adaptive(t1, s1, v1, samples=samples)
    else:
        t2, s2, v2 = _solve_bounded_span(
            slot_dur, src_dur, v_apex, boundary_at_end=False, bloom_frac=0.25,
            min_rate=min_rate, max_rate=max_rate, steps=_QUAD_STEPS,
        )
        all_points = _resample_adaptive(t2, s2, v2, samples=samples)

    return _build_curve(
        preset="apex_lock_ramp",
        slot_dur=slot_dur,
        points=all_points,
        min_rate=min_rate,
        max_rate=max_rate,
        kind="spline",
        easing="cubic_hermite",
        apex_tl=tl_apex,
        apex_src=src_apex,
    )


def beat_pulse_ramp(
    slot_dur,
    target_avg=1.0,
    beat_offsets=(),
    min_rate=0.50,
    max_rate=2.80,
    samples=18,
):
    """Modulate speed with crisp surges on internal beat/kick offsets and smooth hang between hits."""
    slot_dur = _normalize_duration(slot_dur)
    min_rate, max_rate = _normalize_rate_bounds(min_rate, max_rate)
    target = _clamp(float(target_avg), min_rate, max_rate)

    offsets = sorted(
        float(b) for b in (beat_offsets or ())
        if 0.04 < float(b) < slot_dur - 0.04
    )
    if not offsets:
        count = max(2, min(4, round(slot_dur / 0.55)))
        offsets = [slot_dur * (k + 1) / (count + 1) for k in range(count)]

    # Determine adaptive pulse width from beat spacing.
    if len(offsets) >= 2:
        gaps = sorted(offsets[i] - offsets[i - 1] for i in range(1, len(offsets)))
        med_gap = gaps[len(gaps) // 2]
        sigma = _clamp(0.20 * med_gap, 0.055, 0.14)
    else:
        sigma = _clamp(0.14 * slot_dur, 0.06, 0.14)

    inv_2s2 = 0.5 / (sigma * sigma)
    weights = []
    for i in range(_QUAD_STEPS):
        t = (i + 0.5) / _QUAD_STEPS * slot_dur
        pulse = 0.0
        for b in offsets:
            dt = t - b
            pulse += math.exp(-(dt * dt) * inv_2s2)
        weights.append(0.72 + 1.15 * min(1.5, pulse))

    speeds = _integrate_profile(weights, target, min_rate, max_rate)
    t_grid, s_grid = _cumulative_from_speeds(speeds, slot_dur)
    points = _resample_adaptive(t_grid, s_grid, speeds, samples=samples, mandatory_t=offsets[:4])
    return _build_curve(
        preset="beat_pulse_ramp",
        slot_dur=slot_dur,
        points=points,
        min_rate=min_rate,
        max_rate=max_rate,
        kind="spline",
        easing="cubic_hermite",
    )


def riser_accel(
    slot_dur,
    target_avg=1.25,
    min_rate=0.55,
    max_rate=3.30,
    samples=14,
):
    """Exponential smooth acceleration riding a pre-drop riser straight into the cut."""
    slot_dur = _normalize_duration(slot_dur)
    min_rate, max_rate = _normalize_rate_bounds(min_rate, max_rate)
    target = _clamp(float(target_avg), min_rate, max_rate)

    k = 1.65
    weights = [math.exp(k * ((i + 0.5) / _QUAD_STEPS)) for i in range(_QUAD_STEPS)]
    speeds = _integrate_profile(weights, target, min_rate, max_rate)
    t_grid, s_grid = _cumulative_from_speeds(speeds, slot_dur)
    points = _resample_adaptive(t_grid, s_grid, speeds, samples=samples)
    return _build_curve(
        preset="riser_accel",
        slot_dur=slot_dur,
        points=points,
        min_rate=min_rate,
        max_rate=max_rate,
        kind="spline",
        easing="cubic_hermite",
    )


def dramatic_slowmo_drop(
    slot_dur,
    target_avg=1.0,
    drop_offset=None,
    min_rate=0.42,
    max_rate=3.20,
    samples=16,
):
    """Brisk entry decelerating into lush slow-mo bloom right at ``drop_offset``."""
    slot_dur = _normalize_duration(slot_dur)
    min_rate, max_rate = _normalize_rate_bounds(min_rate, max_rate)
    target = _clamp(float(target_avg), min_rate, max_rate)

    if drop_offset is None:
        drop_t = 0.38 * slot_dur
    else:
        drop_t = _clamp(float(drop_offset), 0.08 * slot_dur, 0.85 * slot_dur)
    d = drop_t / slot_dur
    bloom_end = d + 0.36 * (1.0 - d)

    weights = []
    for i in range(_QUAD_STEPS):
        u = (i + 0.5) / _QUAD_STEPS
        if u <= d:
            # Smooth brisk entry decelerating straight into lush slow-mo at u = d.
            w = 0.50 + 1.35 * (1.0 - _smootherstep(u / d))
        elif u <= bloom_end:
            w = 0.50
        else:
            # Gentle exit recovery so follow-through connects smoothly to the next shot.
            tail_u = (u - bloom_end) / max(1e-4, 1.0 - bloom_end)
            w = 0.50 + 0.65 * _smootherstep(tail_u)
        weights.append(w)

    speeds = _integrate_profile(weights, target, min_rate, max_rate)
    t_grid, s_grid = _cumulative_from_speeds(speeds, slot_dur)
    points = _resample_adaptive(t_grid, s_grid, speeds, samples=samples, mandatory_t=(drop_t,))
    return _build_curve(
        preset="dramatic_slowmo_drop",
        slot_dur=slot_dur,
        points=points,
        min_rate=min_rate,
        max_rate=max_rate,
        kind="spline",
        easing="cubic_hermite",
    )


def _eval_bounce_tail(t_tl, slot_dur, split_t, bounce_s, forward_span, reverse_tail_span):
    t = _clamp(float(t_tl), 0.0, slot_dur)
    if t <= split_t + 1e-12:
        u = _clamp(t / max(1e-9, split_t), 0.0, 1.0)
        return forward_span * math.sin(u * (math.pi * 0.5))
    v = _clamp((t - split_t) / max(1e-9, bounce_s), 0.0, 1.0)
    return forward_span - reverse_tail_span * (1.0 - math.cos(v * (math.pi * 0.5)))


def _eval_bounce_tail_speed(t_tl, slot_dur, split_t, bounce_s, forward_span, reverse_tail_span):
    t = _clamp(float(t_tl), 0.0, slot_dur)
    if t <= split_t + 1e-12:
        u = _clamp(t / max(1e-9, split_t), 0.0, 1.0)
        return (forward_span / max(1e-9, split_t)) * (math.pi * 0.5) * math.cos(u * (math.pi * 0.5))
    v = _clamp((t - split_t) / max(1e-9, bounce_s), 0.0, 1.0)
    return -(reverse_tail_span / max(1e-9, bounce_s)) * (math.pi * 0.5) * math.sin(v * (math.pi * 0.5))


def bounce_tail_curve(slot_dur, src_dur, bounce_s=0.35, fps=24.0):
    """Build a ping-pong bounce-back curve: forward ease to 0 velocity at apex, then reverse whip tail."""
    slot_dur = max(0.20, float(slot_dur))
    fps = max(1.0, float(fps or 24.0))
    bounce_s = _clamp(float(bounce_s or 0.35), 0.12, min(0.45, slot_dur * 0.48))
    split_t = max(0.08, slot_dur - bounce_s)
    avail_src = max(0.15, float(src_dur or slot_dur))
    forward_span = min(avail_src, split_t)
    reverse_tail_span = min(forward_span * 0.85, bounce_s * 1.15)

    slot_frames = max(3, int(round(slot_dur * fps)))
    apex_frame = max(1, min(slot_frames - 1, int(round(split_t * fps))))
    frame_indices = sorted(set(list(range(0, slot_frames + 1, 2)) + [apex_frame, slot_frames]))

    points = []
    kfs = []
    for f in frame_indices:
        t_tl = (f / float(slot_frames)) * slot_dur
        if f == apex_frame:
            t_tl = split_t
        t_src = _eval_bounce_tail(t_tl, slot_dur, split_t, bounce_s, forward_span, reverse_tail_span)
        points.append((round(t_tl, 6), round(t_src, 6)))
        kfs.append((int(f), round(t_src * fps, 3)))

    return {
        "preset": "bounce_tail",
        "kind": "bounce_tail",
        "easing": "sinusoidal_bounce_tail",
        "rate": round(forward_span / slot_dur, 6),
        "slot_dur": round(slot_dur, 6),
        "src_dur": round(forward_span, 6),
        "forward_span": round(forward_span, 6),
        "reverse_tail_span": round(reverse_tail_span, 6),
        "bounce_s": round(bounce_s, 6),
        "split_t": round(split_t, 6),
        "fps": round(fps, 3),
        "apex_tl": round(split_t, 6),
        "apex_src": round(forward_span, 6),
        "points": points,
        "segments": ((round(split_t / slot_dur, 6), round(forward_span / split_t, 6)),
                     (1.0, round(-reverse_tail_span / bounce_s, 6))),
        "resolve_keyframes": tuple(kfs),
    }


# ---------------------------------------------------------------------------
# Evaluation, Inversion, Diagnostics & Export Helpers
# ---------------------------------------------------------------------------

def source_to_timeline_time(curve, src_offset_s, slot_dur=None):
    """Invert ``eval_src(curve, t_tl) == src_offset_s`` to exact timeline seconds (<0.1 ms)."""
    s_target = max(0.0, float(src_offset_s or 0.0))
    if not isinstance(curve, dict):
        return float(s_target if slot_dur is None else min(max(0.0, float(slot_dur)), s_target))
    pts = _curve_points(curve)
    if not pts:
        rate = max(0.05, float(curve.get("rate", 1.0)))
        val = s_target / rate
        return val if slot_dur is None else _clamp(val, 0.0, max(0.0, float(slot_dur)))
    t_end = float(curve.get("slot_dur", pts[-1][0]))
    s_end = float(curve.get("src_dur", pts[-1][1]))
    if s_end <= 1e-9 or t_end <= 1e-9:
        return 0.0
    if curve.get("kind") == "constant" or len(pts) == 2:
        t_val = (s_target / s_end) * t_end
        if slot_dur is not None and float(slot_dur) > 0:
            t_val = _clamp(t_val, 0.0, float(slot_dur))
        return _clamp(t_val, 0.0, t_end)
    if s_target <= 0.0:
        return 0.0
    if s_target >= s_end:
        return float(slot_dur) if (slot_dur is not None and float(slot_dur) > 0) else t_end
    lo, hi = 0.0, t_end
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if eval_src(curve, mid) < s_target:
            lo = mid
        else:
            hi = mid
    res = 0.5 * (lo + hi)
    if slot_dur is not None and float(slot_dur) > 0:
        res = _clamp(res, 0.0, float(slot_dur))
    return res


def eval_src(curve, t_tl):
    """Evaluate monotonic C1 spline (or bounce_tail) source timestamp S(t_tl)."""
    if curve.get("kind") == "bounce_tail":
        slot_dur = max(0.02, float(curve.get("slot_dur", 1.0)))
        split_t = float(curve.get("split_t", slot_dur * 0.7))
        bounce_s = float(curve.get("bounce_s", max(0.02, slot_dur - split_t)))
        fwd = float(curve.get("forward_span", curve.get("src_dur", split_t)))
        rev = float(curve.get("reverse_tail_span", min(fwd * 0.85, bounce_s)))
        return _eval_bounce_tail(t_tl, slot_dur, split_t, bounce_s, fwd, rev)

    pts = _curve_points(curve)
    t_end = pts[-1][0]
    s_end = pts[-1][1]
    t = float(t_tl)
    if t <= 0.0:
        return 0.0
    if t >= t_end:
        return float(s_end)
    if curve.get("kind") == "constant" or len(pts) == 2:
        return (t / t_end) * s_end if t_end > 0 else 0.0

    min_rate, max_rate = _curve_bounds(curve)
    slopes = _hermite_slopes(pts, min_rate, max_rate)
    times = [p[0] for p in pts]
    idx = min(len(pts) - 2, max(0, bisect_right(times, t) - 1))
    t0, s0 = pts[idx]
    t1, s1 = pts[idx + 1]
    h = t1 - t0
    if h <= 1e-12:
        return float(s0)
    u = (t - t0) / h
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    return h00 * s0 + h10 * h * slopes[idx] + h01 * s1 + h11 * h * slopes[idx + 1]


def eval_speed(curve, t_tl):
    """Evaluate instantaneous playback speed v(t_tl) = S'(t_tl)."""
    if curve.get("kind") == "bounce_tail":
        slot_dur = max(0.02, float(curve.get("slot_dur", 1.0)))
        split_t = float(curve.get("split_t", slot_dur * 0.7))
        bounce_s = float(curve.get("bounce_s", max(0.02, slot_dur - split_t)))
        fwd = float(curve.get("forward_span", curve.get("src_dur", split_t)))
        rev = float(curve.get("reverse_tail_span", min(fwd * 0.85, bounce_s)))
        return _eval_bounce_tail_speed(t_tl, slot_dur, split_t, bounce_s, fwd, rev)

    pts = _curve_points(curve)
    t_end = pts[-1][0]
    s_end = pts[-1][1]
    if curve.get("kind") == "constant" or len(pts) == 2:
        return float(s_end / t_end) if t_end > 0 else float(curve.get("rate", 1.0))

    min_rate, max_rate = _curve_bounds(curve)
    slopes = _hermite_slopes(pts, min_rate, max_rate)
    t = _clamp(float(t_tl), 0.0, t_end)
    times = [p[0] for p in pts]
    idx = min(len(pts) - 2, max(0, bisect_right(times, t) - 1))
    t0, s0 = pts[idx]
    t1, s1 = pts[idx + 1]
    h = t1 - t0
    if h <= 1e-12:
        return float(slopes[idx])
    u = (t - t0) / h
    u2 = u * u
    dh00 = 6.0 * u2 - 6.0 * u
    dh10 = 3.0 * u2 - 4.0 * u + 1.0
    dh01 = -6.0 * u2 + 6.0 * u
    dh11 = 3.0 * u2 - 2.0 * u
    v = (dh00 * s0 + dh01 * s1) / h + dh10 * slopes[idx] + dh11 * slopes[idx + 1]
    return _clamp(v, min_rate, max_rate)


def source_seconds(curve, slot_seconds=None):
    """Exact source seconds consumed by playing the curve (or scaled ``slot_seconds``)."""
    if slot_seconds is None:
        return float(curve.get("src_dur", _curve_points(curve)[-1][1]))
    slot_s = max(0.0, float(slot_seconds))
    base_dur = float(curve.get("slot_dur", _curve_points(curve)[-1][0]))
    if base_dur > 0 and abs(slot_s - base_dur) < 1e-6:
        return float(curve.get("src_dur", _curve_points(curve)[-1][1]))
    rate = float(curve.get("rate", 1.0))
    return max(0.0, slot_s * rate)


def _uses_hermite(curve, pts=None):
    pts = _curve_points(curve) if pts is None else pts
    return curve.get("kind") != "constant" and len(pts) > 2


def _dense_hermite_points(curve, slot_seconds=None, sample_dt=None):
    """Sample the C1 Hermite path at a fixed interval, keeping original knots.

    Returns strictly increasing ``(t_tl, t_src)`` pairs in the output slot's
    timebase. Both axes are uniformly scaled when ``slot_seconds`` differs from
    ``curve['slot_dur']``, matching the historical ``compile_setpts`` convention.
    """
    pts = _curve_points(curve)
    base_dur = float(curve.get("slot_dur", pts[-1][0]))
    slot_s = _normalize_duration(base_dur if slot_seconds is None else slot_seconds)
    scale_t = slot_s / base_dur if base_dur > 1e-9 else 1.0
    inv_scale = (base_dur / slot_s) if slot_s > 1e-9 else 1.0
    if sample_dt is None:
        sample_dt = float(_HERMITE_SAMPLE_FRAMES) / float(_HERMITE_SAMPLE_FPS)
    sample_dt = max(1e-4, float(sample_dt))

    knot_times = [0.0]
    for t_tl, _s in pts:
        knot_times.append(_clamp(float(t_tl) * scale_t, 0.0, slot_s))
    knot_times.append(slot_s)
    knot_times.sort()

    cleaned_knots = [0.0]
    min_sep = 1e-5
    for t_tl in knot_times[1:]:
        if t_tl - cleaned_knots[-1] > min_sep and slot_s - t_tl > min_sep:
            cleaned_knots.append(t_tl)
    cleaned_knots.append(slot_s)

    times = list(cleaned_knots)
    t = sample_dt
    while t < slot_s - 1e-9:
        if all(abs(t - kt) > min_sep for kt in cleaned_knots):
            times.append(t)
        t += sample_dt
    times.sort()

    cleaned = [0.0]
    for t_tl in times[1:]:
        t_tl = _clamp(float(t_tl), 0.0, slot_s)
        if t_tl - cleaned[-1] > min_sep and slot_s - t_tl > min_sep:
            cleaned.append(t_tl)
    cleaned.append(slot_s)

    dense = []
    last_s = -1.0
    for t_tl in cleaned:
        t_src = eval_src(curve, t_tl * inv_scale) * scale_t
        if dense and t_src <= last_s:
            t_src = last_s + 1e-6
        dense.append((t_tl, t_src))
        last_s = t_src
    dense[0] = (0.0, 0.0)
    end_src = float(curve.get("src_dur", pts[-1][1])) * scale_t
    if end_src <= dense[-2][1]:
        end_src = dense[-2][1] + 1e-6
    dense[-1] = (slot_s, end_src)
    return dense


def compile_setpts(curve, slot_seconds=None, lead_seconds=0.0):
    """Compile adaptive piecewise breakpoints into a single-pass FFmpeg ``setpts`` filter.

    Writes exclusive piecewise terms as a flat sum, continuing at 1.0x past
    ``slot_seconds`` so overlap handles remain crisp. Spline curves are densified
    by sampling ``eval_src`` every frame at 24 fps so the piecewise-linear remap
    tracks the C1 Hermite path. Nested ``if()`` is not used: FFmpeg rejects that
    form at 97 levels, and a 4 s spline needs about 120 pieces.
    """
    pts = _curve_points(curve)
    base_dur = float(curve.get("slot_dur", pts[-1][0]))
    slot_s = _normalize_duration(base_dur if slot_seconds is None else slot_seconds)
    lead_s = max(0.0, float(lead_seconds))
    rate = float(curve.get("rate", 1.0))
    kind = curve.get("kind", "spline")

    is_active = kind == "spline" or abs(rate - 1.0) >= 0.005
    if not is_active and lead_s <= 1e-4:
        return ""
    if (kind == "constant" or len(pts) <= 2) and lead_s <= 1e-4:
        return f"setpts=(PTS-STARTPTS)/{rate:.5f}"

    if _uses_hermite(curve, pts):
        work_pts = _dense_hermite_points(curve, slot_seconds=slot_s)
    else:
        scale_t = slot_s / base_dur if base_dur > 1e-9 else 1.0
        work_pts = [(float(t) * scale_t, float(s) * scale_t) for t, s in pts]

    # Build continuous (src_start, src_end, tl_start, piece_rate) pieces.
    pieces = []
    s_cur = 0.0
    t_cur = 0.0
    if lead_s > 1e-4:
        pieces.append((0.0, lead_s, 0.0, 1.0))
        s_cur = lead_s
        t_cur = lead_s

    for i in range(1, len(work_pts)):
        t0, s0 = work_pts[i - 1]
        t1, s1 = work_pts[i]
        dt = max(0.0, t1 - t0)
        ds = max(0.0, s1 - s0)
        if dt <= 1e-6 or ds <= 1e-6:
            continue
        piece_rate = ds / dt
        pieces.append((s_cur, s_cur + ds, t_cur, piece_rate))
        s_cur += ds
        t_cur += dt

    if not pieces:
        return ""

    # Flat sum of exclusive pieces. Nested if() fails FFmpeg's expression parser
    # at 97 levels; a 4 s spline sampled every frame needs about 120 pieces.
    # X = (PTS-STARTPTS)*TB is zero-based source seconds.
    x = "(PTS-STARTPTS)*TB"
    last_s_end = pieces[-1][1]
    last_t_end = t_cur
    terms = []
    for s_start, s_end, t_start, p_rate in pieces:
        branch = f"{t_start:.5f}+({x}-{s_start:.5f})/{p_rate:.5f}"
        terms.append(f"if(gte({x},{s_start:.5f})*lt({x},{s_end:.5f}),{branch},0)")
    # Tail handle frames past slot end continue at 1.0x so overlap handles stay crisp.
    terms.append(f"if(gte({x},{last_s_end:.5f}),{last_t_end:.5f}+({x}-{last_s_end:.5f}),0)")
    return f"setpts='(({'+'.join(terms)})/TB)'"


def resolve_keyframes(curve, slot_frames, source_in, clip_fps, timeline_fps=24):
    """Return ``((tl_frame, src_frame), ...)`` tuples for FCP7 XML timeremap."""
    if curve.get("kind") == "bounce_tail":
        slot_frames = max(2, int(round(slot_frames)))
        tl_fps = max(1.0, float(timeline_fps))
        c_fps = float(clip_fps or tl_fps)
        slot_dur = max(0.02, float(curve.get("slot_dur", slot_frames / tl_fps)))
        split_t = float(curve.get("split_t", slot_dur * 0.7))
        apex_frame = max(1, min(slot_frames - 1, int(round((split_t / slot_dur) * slot_frames))))
        sample_frames = sorted(set(list(range(0, slot_frames + 1, 2)) + [apex_frame, slot_frames]))
        src_in = float(source_in)
        out = []
        for tl_frame in sample_frames:
            t_tl = split_t if tl_frame == apex_frame else (tl_frame / float(slot_frames)) * slot_dur
            t_src = eval_src(curve, t_tl)
            src_frame = round(src_in + t_src * c_fps, 3)
            out.append((int(tl_frame), src_frame))
        return tuple(out)

    rate = float(curve.get("rate", 1.0))
    if curve.get("kind") == "constant" and abs(rate - 1.0) < 0.005:
        return ()

    slot_frames = max(1, int(round(slot_frames)))
    tl_fps = max(1.0, float(timeline_fps))
    fps_ratio = float(clip_fps or tl_fps) / tl_fps
    pts = _curve_points(curve)
    base_dur = max(1e-9, float(curve.get("slot_dur", pts[-1][0])))
    src_in = float(source_in)

    sample_frames = []
    if _uses_hermite(curve, pts):
        step = max(1, int(_HERMITE_SAMPLE_FRAMES))
        sample_frames.extend(range(0, slot_frames + 1, step))
        if sample_frames[-1] != slot_frames:
            sample_frames.append(slot_frames)
        for t_tl, _t_src in pts:
            sample_frames.append(int(round((float(t_tl) / base_dur) * slot_frames)))
    else:
        sample_frames.append(0)
        for t_tl, _t_src in pts[1:]:
            sample_frames.append(int(round((float(t_tl) / base_dur) * slot_frames)))
        sample_frames.append(slot_frames)

    frames = []
    for tl_frame in sorted(sample_frames):
        tl_frame = max(0, min(slot_frames, int(tl_frame)))
        if not frames or tl_frame > frames[-1]:
            frames.append(tl_frame)
    if frames[0] != 0:
        frames.insert(0, 0)
    if frames[-1] != slot_frames:
        frames.append(slot_frames)

    out = []
    for tl_frame in frames:
        t_tl = (tl_frame / float(slot_frames)) * base_dur
        t_src = eval_src(curve, t_tl)
        src_frame = round(src_in + (t_src / base_dur) * slot_frames * fps_ratio, 3)
        if not out:
            out.append((tl_frame, round(src_in, 3)))
            continue
        if src_frame <= out[-1][1]:
            src_frame = round(out[-1][1] + 0.001, 3)
        out.append((tl_frame, src_frame))
    return tuple(out)


def has_slowmo(curve, threshold=0.82, min_dur=0.22):
    """Return True if the curve spends at least ``min_dur`` seconds below ``threshold``."""
    slot_dur = _normalize_duration(curve.get("slot_dur", _curve_points(curve)[-1][0]))
    if slot_dur < float(min_dur):
        return False
    steps = max(48, int(round(slot_dur * 60)))
    dt = slot_dur / steps
    below = 0.0
    thr = float(threshold)
    for i in range(steps):
        if eval_speed(curve, (i + 0.5) * dt) < thr:
            below += dt
    return below >= float(min_dur) - 1e-9


def fast_frame_ranges(curve, slot_frames, fps=24, threshold=1.60):
    """Return merged inclusive ``[(start_frame, end_frame), ...]`` where speed >= ``threshold``.

    Suitable for velocity-coupled shutter motion blur (``tmix``) on fast ramp frames.
    """
    slot_frames = max(0, int(round(slot_frames)))
    if slot_frames <= 0:
        return []
    slot_dur = _normalize_duration(curve.get("slot_dur", _curve_points(curve)[-1][0]))
    thr = float(threshold)
    ranges = []
    start = None
    for i in range(slot_frames):
        t = (i + 0.5) / slot_frames * slot_dur
        if eval_speed(curve, t) >= thr:
            if start is None:
                start = i
        elif start is not None:
            ranges.append((start, i - 1))
            start = None
    if start is not None:
        ranges.append((start, slot_frames - 1))
    return ranges


def edge_to_mid_ratio(curve):
    """Analytical ratio of mean speed in first + last 25% vs middle 50%."""
    pts = _curve_points(curve)
    slot_dur = pts[-1][0]
    src_dur = pts[-1][1]
    if slot_dur <= 1e-9:
        return 1.0
    s25 = eval_src(curve, 0.25 * slot_dur)
    s75 = eval_src(curve, 0.75 * slot_dur)
    edge_src = s25 + (src_dur - s75)
    mid_src = s75 - s25
    if mid_src <= 1e-9:
        return 1.0
    return edge_src / mid_src


def min_speed(curve, window_s=0.15):
    """Minimum sustained playback speed over any ``window_s`` timeline span."""
    pts = _curve_points(curve)
    slot_dur = float(curve.get("slot_dur", pts[-1][0]))
    if slot_dur <= 1e-6:
        return float(curve.get("rate", 1.0))
    if curve.get("kind") == "constant" or len(pts) <= 2:
        return float(curve.get("rate", pts[-1][1] / slot_dur))
    win = min(slot_dur, max(0.04, float(window_s)))
    steps = max(24, int(round(slot_dur * 48)))
    dt = slot_dur / steps
    best = float("inf")
    t = 0.0
    while t <= slot_dur - win + 1e-6:
        s0 = eval_src(curve, t)
        s1 = eval_src(curve, min(slot_dur, t + win))
        avg = (s1 - s0) / max(1e-6, min(slot_dur, t + win) - t)
        if avg < best:
            best = avg
        t += dt
    if best == float("inf"):
        return float(curve.get("rate", 1.0))
    return round(best, 4)


def recommended_interp_factor(curve, max_factor=2, slow_threshold=0.80, deep_threshold=0.48):
    """Return recommended Flowframes interpolation factor (1, 2, or 4) for a velocity curve.

    Every U-curve / spline slow-mo trough with ``min_speed <= 0.80`` recommends 48 fps
    (factor 2). Deeper troughs may request 4x when ``max_factor`` allows.
    """
    if not isinstance(curve, dict):
        return 1
    low = min_speed(curve)
    if low > float(slow_threshold) + 1e-9:
        return 1
    cap = 4 if int(max_factor or 2) >= 4 else 2
    if low < float(deep_threshold) and cap >= 4:
        return 4
    return 2


COUPLE_EDGE_SPEED = 2.40
_KINETIC_COUPLE_TRANSITIONS = frozenset({
    "whip_left", "whip_right", "whip_up", "whip_down",
    "whip_zoom_in", "whip_zoom_out", "zoom_through", "zoom",
    "spin_cw", "spin_ccw", "fisheye_punch", "lens_zoom", "displace_warp",
    "cam_shake_hard", "cam_shake_hit",
})


def _is_spline_curve(curve):
    return isinstance(curve, dict) and curve.get("kind") == "spline" and bool(curve.get("points"))


def lock_boundary_speed(curve, head_speed=None, tail_speed=None):
    """Rebuild a spline so entry/exit speeds meet ``head_speed`` / ``tail_speed``.

    Integral ``src_dur`` is conserved by redistributing the interior trough.
    """
    if not _is_spline_curve(curve):
        return curve
    slot_dur = _normalize_duration(curve.get("slot_dur", 1.0))
    min_rate, max_rate = _curve_bounds(curve)
    src_dur = float(curve.get("src_dur", slot_dur))
    target_avg = _clamp(src_dur / slot_dur, min_rate, max_rate)
    head = None if head_speed is None else _clamp(float(head_speed), min_rate, max_rate)
    tail = None if tail_speed is None else _clamp(float(tail_speed), min_rate, max_rate)
    if head is None and tail is None:
        return curve

    steps = _QUAD_STEPS
    speeds = [eval_speed(curve, (i + 0.5) / steps * slot_dur) for i in range(steps)]
    wing = max(2, int(round(steps * 0.16)))
    if head is not None:
        for i in range(wing):
            w = 1.0 - (i / float(wing))
            speeds[i] = speeds[i] * (1.0 - w) + head * w
    if tail is not None:
        for i in range(wing):
            w = 1.0 - (i / float(wing))
            speeds[steps - 1 - i] = speeds[steps - 1 - i] * (1.0 - w) + tail * w
    speeds = [_clamp(v, min_rate, max_rate) for v in speeds]
    speeds = _integrate_profile(speeds, target_avg, min_rate, max_rate)
    # Re-assert boundary targets after water-fill if headroom remains.
    if head is not None:
        speeds[0] = _clamp(head, min_rate, max_rate)
    if tail is not None:
        speeds[-1] = _clamp(tail, min_rate, max_rate)
    actual = sum(speeds) / float(steps)
    if abs(actual - target_avg) > 1e-6:
        err = target_avg - actual
        interior = list(range(wing, max(wing, steps - wing)))
        if not interior:
            interior = list(range(steps))
        room = [(max_rate - speeds[i]) if err > 0 else (speeds[i] - min_rate) for i in interior]
        total_room = sum(room)
        if total_room > 1e-12:
            scale = min(1.0, abs(err) * len(interior) / total_room)
            sign = 1.0 if err > 0 else -1.0
            for idx, r in zip(interior, room):
                speeds[idx] = _clamp(speeds[idx] + sign * scale * r, min_rate, max_rate)

    t_grid, s_grid = _cumulative_from_speeds(speeds, slot_dur)
    if s_grid[-1] > 1e-12:
        scale = src_dur / s_grid[-1]
        s_grid = [s * scale for s in s_grid]
    points = _resample_adaptive(t_grid, s_grid, speeds, samples=max(12, len(curve.get("points") or ())))
    rebuilt = _build_curve(
        preset=str(curve.get("preset") or "whip_u_curve"),
        slot_dur=slot_dur,
        points=points,
        min_rate=min_rate,
        max_rate=max_rate,
        kind="spline",
        easing=str(curve.get("easing") or "cubic_hermite"),
        apex_tl=curve.get("apex_tl"),
        apex_src=curve.get("apex_src"),
    )
    prev_head = curve.get("coupled_head")
    prev_tail = curve.get("coupled_tail")
    rebuilt["coupled_head"] = round(head, 4) if head is not None else prev_head
    rebuilt["coupled_tail"] = round(tail, 4) if tail is not None else prev_tail
    blur_head = head if head is not None else (prev_head if prev_head is not None else 1.0)
    blur_tail = tail if tail is not None else (prev_tail if prev_tail is not None else 1.0)
    rebuilt["peak_blur"] = round(
        min(32.0, 10.0 + 9.0 * max(float(blur_head), float(blur_tail)) / COUPLE_EDGE_SPEED),
        2,
    )
    return rebuilt


def _should_couple_join(transition, join_type=None):
    name = str(transition or "")
    jt = str(join_type or "")
    if name in _KINETIC_COUPLE_TRANSITIONS:
        return True
    if jt == "dry_flow" and name in ("", "cut", "match"):
        return True
    return False


def couple_join_velocity(out_curve, in_curve, transition, target=COUPLE_EDGE_SPEED, join_type=None):
    """Match outgoing tail speed to incoming head speed across a kinetic cut.

    Couples both explicit kinetic transitions and ``dry_flow`` hard cuts
    (``transition`` in ``{"cut", "match"}`` when ``join_type == "dry_flow"``).
    """
    if not _should_couple_join(transition, join_type=join_type):
        return out_curve, in_curve
    tgt = float(target)
    out2 = lock_boundary_speed(out_curve, tail_speed=tgt) if _is_spline_curve(out_curve) else out_curve
    in2 = lock_boundary_speed(in_curve, head_speed=tgt) if _is_spline_curve(in_curve) else in_curve
    return out2, in2


def couple_plan_velocity(plan, target=COUPLE_EDGE_SPEED):
    """Walk a dressed plan and couple whip-u tails/heads across kinetic & dry_flow joins."""
    if not plan or len(plan) < 2:
        return plan
    for i in range(1, len(plan)):
        prev, cur = plan[i - 1], plan[i]
        tr = str(cur.get("transition") or "")
        jt = cur.get("join_type")
        out_c, in_c = couple_join_velocity(
            prev.get("speed"), cur.get("speed"), tr, target=target, join_type=jt,
        )
        if out_c is not prev.get("speed"):
            prev["speed"] = out_c
            prev["velocity_curve"] = out_c
        if in_c is not cur.get("speed"):
            cur["speed"] = in_c
            cur["velocity_curve"] = in_c
        if _should_couple_join(tr, join_type=jt):
            peak = 32.0
            if isinstance(out_c, dict) and out_c.get("peak_blur"):
                peak = float(out_c["peak_blur"])
            elif isinstance(in_c, dict) and in_c.get("peak_blur"):
                peak = float(in_c["peak_blur"])
            cur["transition_peak_blur"] = round(peak, 2)
    return plan


def slowmo_source_spans(curve, threshold=0.92, pad_s=0.08):
    """Return merged source-time intervals ``[(s0, s1), ...]`` where speed < ``threshold``."""
    pts = _curve_points(curve)
    slot_dur = float(curve.get("slot_dur", pts[-1][0]))
    src_dur = float(curve.get("src_dur", pts[-1][1]))
    if slot_dur <= 1e-6 or src_dur <= 1e-6:
        return []
    if curve.get("kind") == "constant" or len(pts) <= 2:
        rate = float(curve.get("rate", src_dur / slot_dur))
        return [(0.0, round(src_dur, 6))] if rate < float(threshold) else []

    steps = max(48, int(round(slot_dur * 60)))
    dt = slot_dur / steps
    thr = float(threshold)
    pad = max(0.0, float(pad_s))
    raw = []
    start_t = None
    for i in range(steps):
        t_mid = (i + 0.5) * dt
        if eval_speed(curve, t_mid) < thr:
            if start_t is None:
                start_t = i * dt
        elif start_t is not None:
            raw.append((eval_src(curve, start_t), eval_src(curve, i * dt)))
            start_t = None
    if start_t is not None:
        raw.append((eval_src(curve, start_t), src_dur))

    if not raw:
        return []
    merged = []
    for s0, s1 in raw:
        a = max(0.0, s0 - pad)
        b = min(src_dur, s1 + pad)
        if merged and a <= merged[-1][1] + 0.04:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return [(round(a, 6), round(b, 6)) for a, b in merged if b - a > 0.02]
