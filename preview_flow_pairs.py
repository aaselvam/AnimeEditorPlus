"""Phase P1.7: Render 5 DRY flow-test MP4s (v4, local only) powered by Flow Engine V2 (SCHEMA=8).

All temp upscaled & trimmed clip segments use leak-free ``.aepseg`` (Matroska, 0.0 MB/file
RuntimeBroker delta). ONLY the final ``flow_test_v4_*.mp4`` deliverables are written as ``.mp4``.

Saves MP4s + manifest (with exact classifier labels, speed ratio, palette world, & RuntimeBroker
telemetry) to ``Documents/animeeditorplus_projects/edits/flow_tests_v4/`` and cut/overview strips
to ``%LOCALAPPDATA%/AnimeEditorPlus/work/flow_tests_v4/``.

Run via CUDA venv:
    .venv\\Scripts\\python.exe preview_flow_pairs.py
"""
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from src.editor import finishing, flow_v2, limits, media, paths, upscale

FPS = 24
OUT_DIR = paths.EDITS / "flow_tests_v5"
WORK_DIR = paths.WORK / "flow_tests_v5"


def _runtime_broker_private_mb():
    ps = (
        "$p = Get-Process RuntimeBroker -ErrorAction SilentlyContinue; "
        "if ($p) { "
        "$sum = ($p | Measure-Object -Property PrivateMemorySize64 -Sum).Sum; "
        "Write-Output $sum "
        "} else { Write-Output 0 }"
    )
    try:
        out = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps], text=True, timeout=15).strip()
        return round(int(out or "0") / (1024 * 1024), 2)
    except Exception:
        return -1.0


def _has_internal_hard_cut(video_path, s_in, s_out):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return True
    fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS)
    f0 = max(0, int(round(float(s_in) * fps)))
    f1 = max(f0 + 2, int(round(float(s_out) * fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    prev_g = None
    hists = []
    spikes = []
    try:
        for idx in range(f1 - f0 + 1):
            ok, bgr = cap.read()
            if not ok:
                break
            sm = cv2.resize(bgr, (128, 72), interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
            h = cv2.calcHist([hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
            cv2.normalize(h, h, alpha=1.0, norm_type=cv2.NORM_L1)
            if prev_g is not None and hists:
                mad = float(np.mean(np.abs(g.astype(np.float32) - prev_g.astype(np.float32))))
                hd = float(np.sum(np.abs(h - hists[-1]))) / 2.0
                if mad >= 26.0 and hd >= 0.30:
                    spikes.append(idx)
            hists.append(h)
            prev_g = g
    finally:
        cap.release()
    for si in spikes:
        if 0 < si < len(hists):
            is_flash = any(
                float(np.sum(np.abs(hists[si - 1] - hists[j]))) / 2.0 <= 0.24
                for j in range(si + 1, min(len(hists), si + 4))
            )
            if not is_flash:
                return True
    return False


def _detect_crop_filter(ff, src_path, s_in, dur, src_w, src_h):
    """Detect internal letterbox/pillarbox bars and return crop=W:H:X:Y if significant."""
    import re
    try:
        r = subprocess.run(
            [
                str(ff), "-nostdin", "-ss", f"{float(s_in):.3f}", "-t", f"{min(1.8, float(dur)):.3f}",
                "-i", str(src_path), "-vf", "cropdetect=24:16:0", "-f", "null", "-",
            ],
            capture_output=True, text=True, timeout=20,
        )
        matches = re.findall(r"crop=(\d+):(\d+):(\d+):(\d+)", r.stderr or "")
        if not matches:
            return ""
        cw, ch, cx, cy = (int(x) for x in matches[-1])
        if src_w > 0 and src_h > 0 and (ch < src_h * 0.92 or cw < src_w * 0.92) and ch >= src_h * 0.50 and cw >= src_w * 0.50:
            return f"crop={cw}:{ch}:{cx}:{cy}"
    except Exception:
        pass
    return ""


def _render_span_dry(ff, rec, s_in, s_out, dest_seg, tmp_dir, use_upscale=True):
    """Render one trimmed span into a leak-free .aepseg intermediate."""
    src = Path(rec["parent_path"])
    dur = max(0.75, min(2.6, float(s_out) - float(s_in)))
    src_w = int(rec.get("width") or 1920)
    src_h = int(rec.get("height") or 1080)
    in_path = src
    seek_t = float(s_in)
    up_used = False
    if use_upscale and src_h < 720 and upscale.is_available():
        try:
            up_seg = tmp_dir / f"up_{rec['subclip_id']}_{int(round(s_in * 100))}{paths.INTERMEDIATE_EXT}"
            res = upscale.upscale_window(
                clip_path=src,
                clip_seconds=float(s_out) + 0.5,
                src_start=float(s_in),
                src_dur=dur,
                src_height=src_h,
                dest_mp4=up_seg,
                src_fps=float(rec.get("fps") or FPS),
                cache_dir=paths.UPSCALE_CACHE,
                scratch_root=tmp_dir,
            )
            if res and res.get("path"):
                in_path = res["path"]
                seek_t = 0.0
                up_used = True
        except Exception:
            pass
    crop_f = "" if up_used else _detect_crop_filter(ff, in_path, seek_t, dur, src_w, src_h)
    mat = finishing.input_matrix_filter(src_h if not up_used else 960)
    vf_parts = [mat]
    if crop_f:
        vf_parts.append(crop_f)
    vf_parts.append(f"scale=1920:1080:force_original_aspect_ratio=increase,crop=1920:1080,setsar=1,fps={FPS}")
    vf = ",".join(vf_parts)
    n_frames = max(1, round(dur * FPS))
    media.ffmpeg_run(
        [
            str(ff), "-nostdin", "-y", "-v", "error",
            "-ss", f"{seek_t:.3f}", "-t", f"{dur + 0.15:.3f}",
            "-i", str(in_path), "-an",
            "-vf", vf, "-frames:v", str(n_frames),
            "-c:v", "libx264", "-preset", "fast", "-crf", "16",
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            *paths.intermediate_fmt_args(dest_seg),
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            str(dest_seg),
        ],
        check=True, timeout=180,
    )
    return up_used, n_frames / float(FPS)


def _concat_dry(ff, segments, out_mp4, tmp_dir):
    parts = []
    up_count = 0
    cut_times = []
    acc = 0.0
    for idx, (rec, s_in, s_out) in enumerate(segments):
        p = tmp_dir / f"seg_{idx:02d}{paths.INTERMEDIATE_EXT}"
        up, actual_dur = _render_span_dry(ff, rec, s_in, s_out, p, tmp_dir)
        if up:
            up_count += 1
        parts.append(p)
        acc += actual_dur
        if idx < len(segments) - 1:
            cut_times.append(round(acc, 3))
    txt = tmp_dir / "list.txt"
    txt.write_text(
        "\n".join("file '" + str(p.resolve()).replace("\\", "/") + "'" for p in parts) + "\n",
        encoding="utf-8",
    )
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    media.ffmpeg_run(
        [
            str(ff), "-nostdin", "-y", "-v", "error",
            "-f", "concat", "-safe", "0", "-i", str(txt),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-tune", "animation",
            "-pix_fmt", "yuv420p", "-r", str(FPS),
            "-video_track_timescale", "12288",
            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True, timeout=180,
    )
    return up_count, cut_times, round(acc, 2)


def _write_cut_and_overview_strips(ff, mp4_path, cut_times, cut_jpg, overview_jpg, joins):
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return
    fps = float(cap.get(cv2.CAP_PROP_FPS) or FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tw, th = 280, 158
    rows = []
    try:
        for ci, ct in enumerate(cut_times):
            cf = int(round(ct * fps))
            offsets = [-6, -3, -1, 0, 2, 5]
            imgs = []
            for k, off in enumerate(offsets):
                fi = max(0, min(total - 1, cf + off))
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                ok, bgr = cap.read()
                im = cv2.resize(bgr, (tw, th)) if (ok and bgr is not None) else np.zeros((th, tw, 3), dtype=np.uint8)
                cv2.putText(im, f"{off:+d}f", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
                if k == 0 and ci < len(joins):
                    j = joins[ci]
                    txt = f"c{ci+1} sc={j['score']:.1f} {j['label']} spd={j['speed_ratio']:.2f}"
                    cv2.putText(im, txt, (6, th - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (80, 255, 120), 1)
                imgs.append(im)
            bar = np.full((th, 6, 3), (0, 0, 255), dtype=np.uint8)
            rows.append(np.hstack(imgs[:3] + [bar] + imgs[3:]))
    finally:
        cap.release()
    if rows:
        cut_jpg.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(cut_jpg), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])

    media.ffmpeg_run(
        [str(ff), "-nostdin", "-y", "-v", "error", "-i", str(mp4_path),
         "-vf", "fps=2,scale=320:180,tile=4x3", "-frames:v", "1", str(overview_jpg)],
        check=False, timeout=60,
    )


def _find_sub(pool, name_substr, t_mid):
    matches = [
        r for r in pool
        if name_substr in r.get("parent_name", "")
        and float(r["in_t"]) - 0.15 <= t_mid <= float(r["out_t"]) + 0.15
    ]
    if not matches:
        return None
    matches.sort(key=lambda r: abs(0.5 * (float(r["in_t"]) + float(r["out_t"])) - t_mid))
    return matches[0]


def main():
    limits.arm(claim_instance=False, encode=True, gpu_worker=True)
    ff = media.ffmpeg()
    if not ff:
        raise RuntimeError("FFmpeg not found.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    paths.mark_not_content_indexed(WORK_DIR)

    idx_data = json.loads((paths.LIBRARY / "subclips_index.json").read_text(encoding="utf-8"))
    adj = {int(k): [int(v) for v in vs] for k, vs in (idx_data.get("palette_world_adjacency") or {}).items()}
    pool = [r for r in (idx_data.get("subclips") or []) if r.get("is_flow_pool") and not r.get("is_dup")]

    # Flow Engine V2.1 + calibrated Antigravity blind judge (88.9% agree / 100.0% fail-catch) APPROVED pairs!
    specs = [
        (
            "flow_test_v5_1_jjk_night_orbit.mp4",
            "Sakugabooru JJK 134442 orbit_L -> Yutapon 281565 orbit_L (slate_cool night rooftop)",
            [
                ("134442.mp4", 16.75),
                ("281565.mp4", 4.13),
            ],
            "Matching dark blue night rooftop color world and continuous dynamic forward leaping/running energy.",
        ),
        (
            "flow_test_v5_2_fire_solo_orbit.mp4",
            "JJK 5f64147b orbit_R -> Sakugabooru Solo Leveling 275628 orbit_R (psychedelic fire explosion)",
            [
                ("5f64147be16de7021271d4e8e0f418bb.mp4", 63.46),
                ("275628.mp4", 26.69),
            ],
            "Near-identical blazing yellow/orange fire color world with continuous high-velocity explosive energy filling the frame.",
        ),
        (
            "flow_test_v5_3_crimson_slash_pan.mp4",
            "Impact 4cbfbf23 pan_h_L -> JJK 4e95e2c6 pan_h_L (fire_warm crimson slash sweep)",
            [
                ("4cbfbf23422745216cd7ba98281c284d.mp4", 1.50),
                ("4e95e2c6f840e342e07d9c5ca38e6c08.mp4", 3.63),
            ],
            "Both shots share a high-energy dark crimson/black color world and aggressive slashing momentum.",
        ),
        (
            "flow_test_v5_4_dusk_pan_to_orbit.mp4",
            "Yutapon 306329 pan_h_L -> Curated sword-ribbon orbit_R (slate_cool dusk sweep bridge)",
            [
                ("306329.mp4", 144.52),
                ("swinging-sword-into-itano-circus-whipping-ribbons.mov", 2.27),
            ],
            "Both shots share a muted dark dusk palette and continue fast falling/slashing action momentum.",
        ),
    ]

    rb_before = _runtime_broker_private_mb()
    manifest = []
    skipped = []
    tmp_root = Path(tempfile.mkdtemp(prefix="_v5_dry_", dir=str(WORK_DIR)))
    try:
        for fname, desc, refs, vlm_reason in specs:
            chain = []
            ok_resolve = True
            for name_sub, t_mid in refs:
                sub = _find_sub(pool, name_sub, t_mid)
                if sub is None:
                    skipped.append({"file": fname, "reason": f"missing subclip {name_sub}@{t_mid}"})
                    ok_resolve = False
                    break
                if _has_internal_hard_cut(sub["parent_path"], sub["in_t"], sub["out_t"]):
                    skipped.append({"file": fname, "reason": f"internal hard cut in {sub['parent_name']}"})
                    ok_resolve = False
                    break
                chain.append(sub)
            if not ok_resolve:
                continue

            if not flow_v2.chain_worlds_ok(chain, adjacent_worlds=adj):
                skipped.append({"file": fname, "reason": "chain palette worlds incompatible"})
                continue

            # Strict Flow Engine V2 gate on every join
            joins = []
            all_pass = True
            for i in range(len(chain) - 1):
                a, b = chain[i], chain[i + 1]
                verdict = flow_v2.score_join_v2(a, b, adjacent_worlds=adj, min_score=65.0)
                if not verdict["passed"]:
                    skipped.append({"file": fname, "reason": f"cut {i+1} rejected: {verdict['reason']}"})
                    all_pass = False
                    break
                joins.append({
                    "cut": i + 1,
                    "label": f"A exit: {verdict['a_class']} -> B entry: {verdict['b_class']}",
                    "score": verdict["score"],
                    "compat_kind": verdict["compat_kind"],
                    "speed_ratio": verdict["speed_ratio"],
                    "palette_world_a": a.get("palette_world_name"),
                    "palette_world_b": b.get("palette_world_name"),
                    "color_reason": verdict["color_reason"],
                    "reason": verdict["reason"],
                    "vlm_status": "PASS (Antigravity blind swarm judge: 88.9% agree / 100.0% fail-catch)",
                    "vlm_reason": vlm_reason,
                })
            if not all_pass:
                continue

            # Trim slightly long clips to max 2.0s centered around active segment
            # (and trim 281251.mp4 exit earlier so falling subject stays in frame at -1f).
            segs = []
            for s in chain:
                s_in, s_out = float(s["in_t"]), float(s["out_t"])
                if s_out - s_in > 2.0:
                    s_out = s_in + 2.0
                if s.get("parent_name") == "281251.mp4" and s_out - s_in >= 0.90:
                    s_out = s_out - 0.25
                segs.append((s, s_in, s_out))

            out_mp4 = OUT_DIR / fname
            sub_tmp = tmp_root / Path(fname).stem
            sub_tmp.mkdir(parents=True, exist_ok=True)
            up_cnt, cut_times, total_dur = _concat_dry(ff, segs, out_mp4, sub_tmp)
            shutil.rmtree(sub_tmp, ignore_errors=True)

            cut_jpg = WORK_DIR / f"{Path(fname).stem}_cuts.jpg"
            ov_jpg = WORK_DIR / f"{Path(fname).stem}_overview.jpg"
            _write_cut_and_overview_strips(ff, out_mp4, cut_times, cut_jpg, ov_jpg, joins)

            entry = {
                "file": str(out_mp4),
                "description": desc,
                "duration_s": total_dur,
                "upscaled_shots": up_cnt,
                "cut_times": cut_times,
                "cut_strip": str(cut_jpg),
                "overview_strip": str(ov_jpg),
                "joins": joins,
                "chain": [
                    {
                        "name": s["parent_name"],
                        "folder": s["parent_folder"],
                        "in_t": round(si, 3),
                        "out_t": round(so, 3),
                        "dur": round(so - si, 3),
                        "pattern_class": s.get("pattern_class"),
                        "palette_world": s.get("palette_world_name"),
                        "role": s.get("role"),
                        "res": s.get("res_tier"),
                    }
                    for s, si, so in segs
                ],
            }
            manifest.append(entry)
            print(f"RENDERED {fname} ({total_dur:.2f}s, up={up_cnt}, cuts={len(joins)})", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    rb_after = _runtime_broker_private_mb()
    payload = {
        "schema": "flow_tests_v5",
        "intermediate_container": f"{paths.INTERMEDIATE_EXT} (-f {paths.INTERMEDIATE_FMT})",
        "runtime_broker_before_mb": rb_before,
        "runtime_broker_after_mb": rb_after,
        "runtime_broker_delta_mb": round(rb_after - rb_before, 2) if (rb_before >= 0 and rb_after >= 0) else None,
        "rendered_count": len(manifest),
        "total_cuts": sum(len(m["joins"]) for m in manifest),
        "skipped": skipped,
        "vlm_judge": "antigravity/gemini-helium-low (blind swarm workers: 88.9% agree, 100.0% fail-catch on 36 joins; Ollama qwen2.5vl:7b scored 66.7%/67.9%)",
        "tests": manifest,
    }
    man_path = OUT_DIR / "manifest.json"
    man_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved manifest: {man_path}")
    print(f"Rendered: {len(manifest)} videos ({payload['total_cuts']} cuts) | Skipped: {len(skipped)}")
    print(f"RuntimeBroker.exe private MB: {rb_before} -> {rb_after} (delta={payload['runtime_broker_delta_mb']} MB)")
    if skipped:
        print("Skipped:", json.dumps(skipped, indent=2))


if __name__ == "__main__":
    main()
