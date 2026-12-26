"""Build a versioned cut from a song and a footage folder.

python -B -S build_project.py "Polaris (Instrumental).m4a" swords --seconds 20 --low --name POLARIS_SWORDS

The song is read from Documents/animeeditorplus_projects/audio/.
Clips are read from footage/<name>/. Clips that already have a description and
embeddings are reused. Finished cuts are written to edits/.
"""
import argparse
import json
import shutil
from array import array
from pathlib import Path

from src.editor import features, finishing, interpolate, library, limits, lyrics as lyrics_mod, media, paths, sentences as sentences_mod, siglip_retrieval
from src.editor.audio import RATE, align_beat_phase_and_tempo, analyze, suggest
from src.editor.director import direct, release_track_samples
from src.editor.edit import Clip
from src.editor.judge import review
from src.editor.embed import read_sidecar_tags
from src.editor.looks import STYLE_LOOK, STYLES
from src.editor.render import render


def next_cut(folder, stem):
    version = 1
    while (folder / f"{stem}_{version}.mp4").exists():
        version += 1
    return folder / f"{stem}_{version}.mp4"


def resolve_song(name):
    path = Path(name)
    if path.is_file():
        return path
    found = paths.AUDIO / name
    if found.is_file():
        return found
    raise SystemExit(f"Put the song in {paths.AUDIO}")


def resolve_clips(name):
    path = Path(name)
    if path.is_dir():
        return path
    found = paths.FOOTAGE / name
    if found.is_dir():
        return found
    raise SystemExit(f"Put the clip folder in {paths.FOOTAGE}")


def song_stamp(song):
    info = song.stat()
    return {"name": song.name, "size": info.st_size, "mtime": round(info.st_mtime, 3)}


def decode(tool, song, work):
    raw = work / "song-12k.f32"
    stamp_path = work / "song-stamp.json"
    mark = song_stamp(song)
    current = {}
    if stamp_path.is_file():
        try:
            current = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current = {}
    if not raw.is_file() or current != mark:
        media.ffmpeg_run([str(tool), "-nostdin", "-y", "-v", "error", "-i", str(song), "-ac", "1",
                          "-ar", str(RATE), "-f", "f32le", str(raw)], check=True, timeout=300)
        stamp_path.write_text(json.dumps(mark), encoding="utf-8")
    samples = array("f")
    samples.frombytes(raw.read_bytes())
    return samples


def section(tool, song, start, seconds, work):
    dest = work / "song.wav"
    media.ffmpeg_run([str(tool), "-nostdin", "-y", "-v", "error", "-ss", f"{start:.3f}", "-t", str(seconds),
                      "-i", str(song), "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(dest)],
                     check=True, timeout=300)
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("song")
    parser.add_argument("clips")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--start", type=float, help="Song start in seconds; defaults to the highlight.")
    parser.add_argument("--low", action="store_true", help="Allow new clips under 720p.")
    parser.add_argument("--style", default="flow", choices=STYLES,
                        help="flow, ink, leak, zoom, whip, or mix.")
    parser.add_argument("--look", default="auto", choices=("auto", *finishing.ADJUSTMENT_LOOKS),
                        help="Adjustment look grade (default: auto from mood/style).")
    parser.add_argument("--framing", default="auto", choices=("auto", "full", "cinema_235", "dynamic"),
                        help="Letterbox framing mode (default: auto).")
    parser.add_argument("--fx-intensity", default="balanced", choices=("subtle", "balanced", "bold"),
                        help="Finishing FX intensity (default: balanced).")
    parser.add_argument("--note", default="", help="The cut to make. Flow follows this, it does not replace it.")
    parser.add_argument("--name", default="edit")
    parser.add_argument("--no-director", action="store_true",
                        help="Skip the model and keep the ranked sequence.")
    parser.add_argument("--review-joins", action="store_true",
                        help="Write full-resolution outgoing/incoming join stills to work/<name>/joins/.")
    parser.add_argument("--interp", default="off", choices=interpolate.INTERP_MODES,
                        help="Flowframes RIFE slow-mo interpolation: off, auto, or on (default: off).")
    parser.add_argument("--interp-model", default="auto",
                        help="Flowframes RIFE-NCNN model name (default: auto -> rife-v4.6, then rife-anime).")
    parser.add_argument("--interp-device", default="auto", choices=interpolate.INTERP_DEVICES,
                        help="Flowframes device: auto (Vulkan GPU -> CPU), gpu, or cpu.")
    parser.add_argument("--interp-max-factor", type=int, default=2, choices=(2, 4),
                        help="Maximum interpolation multiplier: 2 (48fps, default) or 4 (96fps, short clips only).")
    parser.add_argument("--hwaccel", default="cpu", choices=("auto", "nvenc", "cpu"),
                        help="Video encoder mode: cpu (default, lossless intermediates + final libx264 slow), nvenc (fast preview), or auto.")
    parser.add_argument("--sfx", default="auto", choices=("auto", "subtle", "bold", "off"),
                        help="SFX mix density: auto, subtle, bold, or off (default: auto).")
    parser.add_argument("--flow-v2", dest="flow_engine_v2", action=argparse.BooleanOptionalAction, default=True,
                        help="Use Flow Engine V2.2 sub-clip beam search (default: on).")
    parser.add_argument("--motion-compositor", dest="motion_compositor", action=argparse.BooleanOptionalAction, default=True,
                        help="Use cv2.warpAffine sub-step motion-blur camera-carry bridges (default: on).")
    parser.add_argument("--bridged-transitions", dest="bridged_transitions", action=argparse.BooleanOptionalAction, default=True,
                        help="Apply direction-matched bridges & panned whooshes on bridged joins (default: on).")
    parser.add_argument("--lut-3d", dest="lut_3d", action=argparse.BooleanOptionalAction, default=True,
                        help="Use single-stage 33x33x33 3D .cube LUT grading (default: on).")
    parser.add_argument("--no-upscale", dest="upscale_sd", action="store_false", default=True,
                        help="Disable lazy Real-ESRGAN 480p->1080p upscaling.")
    parser.add_argument("--on-screen-lyrics", dest="on_screen_lyrics", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable on-screen kinetic lyrics via Pillow (default: off).")
    parser.add_argument("--lyric-style", default="auto", choices=("auto", "love_me", "dracula"),
                        help="Kinetic lyric visual style: auto, love_me, or dracula (default: auto).")
    parser.add_argument("--lyric-density", default="drop_only", choices=("drop_only", "occasionally", "scene_blended", "every_line", "always"),
                        help="Kinetic lyric density: drop_only (default), occasionally (hooks/breathing room), scene_blended/every_line (Dracula blended), or always.")
    parser.add_argument("--lyric-font", default="auto",
                        help="Lyric font family/id (e.g. 'Moonscape Demo') or 'auto' to pick by vibes.")
    parser.add_argument("--lyric-composite", default="auto",
                        choices=("auto", "difference", "exclusion", "overlay", "soft_light", "screen"),
                        help="Composite blend mode for on-screen lyric typography (default: auto).")
    parser.add_argument("--sfx-variety", dest="sfx_variety", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable SFX anti-spam, pitch variation, and semantic action SFX (default: on).")
    parser.add_argument("--resolve-baked", dest="resolve_baked_export", action=argparse.BooleanOptionalAction, default=True,
                        help="Export baked Resolve 18.6 Free shot clips + FCPXML 1.10 (default: on).")
    parser.add_argument("--lyrics", default="", help="Path to existing .srt/.lrc/.json lyric file.")
    parser.add_argument("--auto-lyrics", action="store_true",
                        help="Fetch synced lyrics via LRCLIB or align locally with faster-whisper.")
    parser.add_argument("--hero-breathing", dest="hero_breathing_shots", action=argparse.BooleanOptionalAction, default=True,
                        help="Weave 2-3 longer hero showcase slots (2.0-3.8s) so camera work breathes (default: on).")
    parser.add_argument("--lyric-beat-mapping", dest="lyric_beat_mapping", action=argparse.BooleanOptionalAction, default=True,
                        help="Align cuts to lyric sentence/clause boundaries when lyrics are available (default: on).")
    parser.add_argument("--non-indexed-output", dest="non_indexed_output", action=argparse.BooleanOptionalAction, default=False,
                        help="Write finished MP4s to %%LOCALAPPDATA%%\\AnimeEditorPlus\\edits to avoid RuntimeBroker leaks.")
    parser.add_argument("--auto-reset-broker", dest="auto_reset_runtime_broker", action=argparse.BooleanOptionalAction, default=True,
                        help="Restart bloated RuntimeBroker.exe (>= 4096 MB) before and after rendering (default: on; pass --no-auto-reset-broker to opt out).")
    parser.add_argument("--hollywood-presets", dest="hollywood_presets", action="store_true", default=True,
                        help="Hollywood V7–V10 context-aware flow presets + letterbox auto-crop (default: on).")
    parser.add_argument("--no-hollywood-presets", dest="hollywood_presets", action="store_false",
                        help="Disable Hollywood context-aware flow presets.")
    args = parser.parse_args()
    active_features = features.normalize_features({
        "flow_engine_v2": args.flow_engine_v2,
        "motion_compositor": args.motion_compositor,
        "bridged_transitions": args.bridged_transitions,
        "lut_3d": args.lut_3d,
        "upscale_sd": args.upscale_sd,
        "on_screen_lyrics": args.on_screen_lyrics,
        "non_indexed_output": args.non_indexed_output,
        "auto_reset_runtime_broker": args.auto_reset_runtime_broker,
        "hero_breathing_shots": args.hero_breathing_shots,
        "lyric_beat_mapping": args.lyric_beat_mapping,
        "sfx_variety": args.sfx_variety,
        "resolve_baked_export": args.resolve_baked_export,
    })
    edits_dir = features.resolve_edits_dir(active_features)
    tool = media.ffmpeg()
    if not tool:
        raise SystemExit("FFmpeg was not found.")
    hwaccel = "cpu" if args.hwaccel == "auto" else args.hwaccel
    try:
        limits.arm(hwaccel=hwaccel)
    except (ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    print(limits.banner(), flush=True)
    song = resolve_song(args.song)
    edits_dir.mkdir(parents=True, exist_ok=True)
    work = paths.WORK / args.name
    work.mkdir(parents=True, exist_ok=True)
    clips, skipped, seen = [], [], set()
    if str(args.clips).strip().lower() == "flow_pool":
        v3_meta_path = paths.LIBRARY / "shots_v3" / "shots_v3_meta.json"
        if v3_meta_path.is_file():
            v3_data = json.loads(v3_meta_path.read_text(encoding="utf-8"))
            by_parent = {}
            for s in (v3_data.get("shots") or ()):
                pp = str(s.get("parent_path") or "")
                if not pp or s.get("is_empty_bg"):
                    continue
                rec = by_parent.get(pp)
                out_t = float(s.get("out_t") or 0.0)
                fps_val = float(s.get("fps") or 24.0)
                if rec is None:
                    by_parent[pp] = {
                        "path": Path(pp),
                        "width": int(s.get("width") or 1920),
                        "height": int(s.get("height") or 1080),
                        "fps": fps_val if fps_val > 1.0 else 24.0,
                        "max_out_t": out_t,
                    }
                elif out_t > rec["max_out_t"]:
                    rec["max_out_t"] = out_t
            for pp in sorted(by_parent.keys(), key=lambda k: Path(k).name.lower()):
                rec = by_parent[pp]
                p = rec["path"]
                if not p.is_file():
                    skipped.append(f"{p.name}: missing file")
                    continue
                frames = max(24, int(round(rec["max_out_t"] * rec["fps"])) + 48)
                clips.append(Clip(path=p, width=rec["width"], height=rec["height"], frames=frames, fps=rec["fps"]))
        else:
            idx_path = paths.LIBRARY / "subclips_index.json"
            if not idx_path.is_file():
                raise SystemExit(f"flow_pool requires {idx_path}")
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            by_parent = {}
            for s in (idx_data.get("subclips") or ()):
                if not s.get("is_flow_pool") or s.get("is_dup") or not s.get("parent_path"):
                    continue
                pp = str(s["parent_path"])
                rec = by_parent.get(pp)
                out_t = float(s.get("out_t") or 0.0)
                fps_val = float(s.get("fps") or 24.0)
                if rec is None:
                    by_parent[pp] = {
                        "path": Path(pp),
                        "width": int(s.get("width") or 1920),
                        "height": int(s.get("height") or 1080),
                        "fps": fps_val if fps_val > 1.0 else 24.0,
                        "max_out_t": out_t,
                    }
                elif out_t > rec["max_out_t"]:
                    rec["max_out_t"] = out_t
            for pp in sorted(by_parent.keys(), key=lambda k: Path(k).name.lower()):
                rec = by_parent[pp]
                p = rec["path"]
                if not p.is_file():
                    skipped.append(f"{p.name}: missing file")
                    continue
                frames = max(24, int(round(rec["max_out_t"] * rec["fps"])) + 48)
                clips.append(Clip(path=p, width=rec["width"], height=rec["height"], frames=frames, fps=rec["fps"]))
    else:
        clip_dir = resolve_clips(args.clips)
        for path in sorted(clip_dir.iterdir()):
            if path.suffix.lower() not in media.VIDEO:
                continue
            if library.unfinished(read_sidecar_tags(path)):
                skipped.append(f"{path.name}: unfinished production material")
                continue
            mark = library.fingerprint(path)
            if mark in seen:
                skipped.append(f"{path.name}: same footage already in the pool")
                continue
            try:
                clips.append(library.take(path, args.low, paths.LIBRARY)[0])
                seen.add(mark)
            except ValueError as exc:
                skipped.append(f"{path.name}: {exc}")
    if not clips:
        raise SystemExit("No usable clips.\n" + "\n".join(skipped))
    samples = decode(tool, song, work)
    heard = analyze(samples)
    beats = heard["beats"]
    length = len(samples) / RATE
    start = args.start if args.start is not None else suggest(beats, length, args.seconds)
    # Unified beat map: optimize beat phase/tempo against kicks & snares and share with QA!
    beats, beat_phase_info = align_beat_phase_and_tempo(
        beats, heard.get("kicks"), heard.get("snares"), start=start, duration=args.seconds,
    )
    def _local_times(seq):
        out = []
        for it in (seq or ()):
            tv = float(it[0] if isinstance(it, (list, tuple)) else (it.get("t", 0.0) if isinstance(it, dict) else it)) - float(start)
            if -0.25 <= tv <= float(args.seconds) + 0.25:
                out.append(round(tv, 4))
        return sorted(set(out))
    beats_local_shared = _local_times(beats)
    onsets_local_shared = sorted(set(beats_local_shared) | set(_local_times(heard.get("kicks"))) | set(_local_times(heard.get("snares"))))
    (work / "beat_map.json").write_text(
        json.dumps({
            "start": float(start),
            "duration": float(args.seconds),
            "phase_info": beat_phase_info,
            "beats_local": beats_local_shared,
            "onsets_local": onsets_local_shared,
        }, indent=2),
        encoding="utf-8",
    )
    # Phase P3: load or extract lyrics -> SentenceGraph -> optional SigLIP clause retrieval
    lyric_pack = None
    if args.lyrics:
        lyric_pack = lyrics_mod.parse_lyrics(args.lyrics)
        lyrics_mod.write_lyric_sidecars(lyric_pack, work, stem="lyrics")
    elif args.auto_lyrics:
        try:
            lyric_pack = lyrics_mod.resolve_lyrics(
                work=work, song_path=song, duration_s=length, allow_web=True,
            )
        except Exception as exc:
            print(f"Note: web lyric lookup skipped ({exc}).", flush=True)
            lyric_pack = None
        if not lyric_pack or not lyric_pack.get("lines"):
            try:
                import extract_lyrics as _el
                gt_file = work / "ground_truth.txt"
                gt_text = gt_file.read_text(encoding="utf-8") if gt_file.is_file() else None
                try:
                    lyric_pack = _el.run(audio=str(song), out=str(work), faster_whisper=True, ground_truth_text=gt_text)
                except TypeError:
                    lyric_pack = _el.run(audio=str(song), out=str(work), faster_whisper=True)
            except Exception as exc:
                print(f"Note: auto-lyrics unavailable ({exc}); continuing without lyrics.", flush=True)
    else:
        lyric_pack = lyrics_mod.load_lyrics_from_work(work)
    sentence_graph = sentences_mod.build_sentence_graph(lyric_pack, heard, start=start, duration=args.seconds) if lyric_pack else None
    clause_matches = None
    if (sentence_graph and sentence_graph.get("has_lyrics")
            and active_features.get("lyric_beat_mapping")
            and (paths.LIBRARY / "subclips_siglip256.fp16.npy").is_file()):
        try:
            clause_matches = siglip_retrieval.retrieve_for_clauses(
                paths.LIBRARY / "subclips_index.json", sentence_graph["clauses"], top_k=8,
            )
        except Exception:
            clause_matches = None
    interp_enabled = args.interp == "on" or (args.interp == "auto" and interpolate.is_available())
    plan, report = direct(tool, clips, beats, args.seconds, start, work,
                          heard.get("kicks"), heard.get("downbeats"), heard.get("bpm"),
                          style=args.style, note=args.note, use_model=not args.no_director,
                          save_joins=args.review_joins, drops=heard.get("drops"),
                          snares=heard.get("snares"), risers=heard.get("risers"),
                          sub_beats=heard.get("sub_beats"), look=args.look,
                          framing=args.framing, fx_intensity=args.fx_intensity,
                          interp_enabled=interp_enabled, features=active_features,
                          sentence_graph=sentence_graph, clause_matches=clause_matches)
    resolved_look = report.get("adjustment_look") or finishing.resolve_look(
        args.look, style=args.style, brief=report.get("brief"), treatment=report.get("treatment"))
    resolved_framing = report.get("framing") or args.framing
    music = section(tool, song, start, args.seconds, work)
    interp_report = {}
    rb_resets = []
    rb_pre_reset_mb, rb_pre_reset_pids = limits.runtime_broker_commit_mb()
    if active_features.get("auto_reset_runtime_broker"):
        pre_reset = limits.reset_bloated_runtime_broker(threshold_mb=4096.0)
        rb_resets.append({"phase": "pre_render", **pre_reset})
        if pre_reset["reset"]:
            print(
                f"Auto-reset RuntimeBroker.exe before render: "
                f"{pre_reset['before_mb']:.1f} MB -> {pre_reset['after_mb']} MB "
                f"(reclaimed {pre_reset['reclaimed_mb']:.1f} MB).",
                flush=True,
            )
    rb_before_mb, rb_before_pids = limits.runtime_broker_commit_mb()
    commit_mon = limits.CommitMonitor(interval_s=1.0).start()
    verdict = None
    active_plan = plan
    active_interp = args.interp
    skip_interp_shots = set()
    try:
        from src.editor import director as _dir_mod
        marks = _dir_mod.phrase_marks(
            beats, start, args.seconds,
            heard.get("kicks"), heard.get("downbeats"), heard.get("drops"),
            snares=heard.get("snares"), risers=heard.get("risers"),
        )
        for attempt in range(3):
            timeline, video, _ = render(work, clips, active_plan, music, args.seconds,
                                        f"{args.name} • {args.seconds}s", resolved_look,
                                        framing=resolved_framing, phrases=report.get("phrases"),
                                        drops=heard.get("drops"), climax=report.get("climax"),
                                        fx_intensity=args.fx_intensity, tracks=report.get("tracks"),
                                        start=start, interp_mode=active_interp,
                                        interp_model=args.interp_model, interp_device=args.interp_device,
                                        interp_max_factor=args.interp_max_factor,
                                        interp_cache_dir=paths.INTERP_CACHE,
                                        interp_report=interp_report,
                                        sfx_mode=args.sfx, risers=heard.get("risers"),
                                        skip_interp_shots=skip_interp_shots,
                                        enable_upscale=active_features["upscale_sd"],
                                        upscale_cache_dir=paths.UPSCALE_CACHE,
                                        use_lut_3d=active_features["lut_3d"],
                                        motion_compositor_enabled=active_features["motion_compositor"],
                                        bridged_transitions=active_features["bridged_transitions"],
                                        sentence_graph=sentence_graph,
                                        on_screen_lyrics=active_features["on_screen_lyrics"],
                                        lyric_style=args.lyric_style,
                                        lyric_density=args.lyric_density,
                                        lyric_font=args.lyric_font,
                                        lyric_composite=args.lyric_composite,
                                        sfx_variety=active_features["sfx_variety"],
                                        export_resolve_baked=active_features["resolve_baked_export"],
                                        hollywood_presets=args.hollywood_presets)
            verdict = review(tool, video, active_plan, clips, report.get("tracks") or [], args.seconds, work,
                             brief=report.get("brief"), marks=marks, phrases=report.get("phrases"),
                             treatment=report.get("treatment"), climax=report.get("climax"),
                             look=resolved_look, interp_report=interp_report,
                             intro_s=0.75, outro_s=0.60)
            if verdict.get("ok"):
                break
            if attempt >= 2:
                break
            pqa = verdict.get("pixel_qa") or {}
            bad_shots = (pqa.get("interp_qa") or {}).get("bad_shots") or []
            if bad_shots:
                # Per-shot RIFE fallback — keep clean slow-mo shots interpolated!
                for bs in bad_shots:
                    if bs.get("shot") is not None:
                        skip_interp_shots.add(int(bs["shot"]))
            if verdict.get("plan") and verdict["plan"] is not active_plan:
                active_plan = verdict["plan"]
    finally:
        commit_telemetry = commit_mon.stop()
        rb_after_mb, rb_after_list = limits.runtime_broker_commit_mb()
        if active_features.get("auto_reset_runtime_broker"):
            post_reset = limits.reset_bloated_runtime_broker(threshold_mb=4096.0)
            rb_resets.append({"phase": "post_render", **post_reset})
            if post_reset["reset"]:
                print(
                    f"Auto-reset RuntimeBroker.exe after render: "
                    f"{post_reset['before_mb']:.1f} MB -> {post_reset['after_mb']} MB "
                    f"(reclaimed {post_reset['reclaimed_mb']:.1f} MB).",
                    flush=True,
                )
        elif rb_after_mb is not None and rb_after_mb >= 2048.0:
            print(
                f"WARNING: RuntimeBroker.exe commit is {rb_after_mb:.1f} MB "
                f"(Windows 11 Build 26300 Client.CBS/dxcore GPU leak). "
                f"Run .\\fix_runtimebroker.ps1 -ResetBrokerOnly, pass --auto-reset-broker, "
                f"or disable NVIDIA In-Game Overlay.",
                flush=True,
            )
        commit_telemetry["runtime_broker_present"] = bool(rb_before_pids or rb_after_list or rb_pre_reset_pids)
        commit_telemetry["runtime_broker_pre_reset_mb"] = rb_pre_reset_mb
        commit_telemetry["runtime_broker_before_mb"] = rb_before_mb
        commit_telemetry["runtime_broker_after_mb"] = rb_after_mb
        commit_telemetry["runtime_broker_delta_mb"] = (
            round(rb_after_mb - rb_before_mb, 1)
            if (rb_before_mb is not None and rb_after_mb is not None)
            else None
        )
        commit_telemetry["runtime_broker_before_pids"] = rb_before_pids[:5]
        commit_telemetry["runtime_broker_after_pids"] = rb_after_list[:5]
        commit_telemetry["runtime_broker_pids"] = rb_after_list[:5]
        commit_telemetry["runtime_broker_resets"] = rb_resets
        commit_telemetry["gpu_process_launches"] = dict((interp_report or {}).get("gpu_process_launches") or {})
        release_track_samples(report.get("tracks"))
    plan = active_plan
    base_out = next_cut(edits_dir, args.name)
    if verdict and not verdict.get("ok"):
        final = base_out.with_name(f"{base_out.stem}_REJECTED.mp4")
        shutil.copy2(video, final)
    else:
        final = base_out
        shutil.copy2(video, final)
    sequence = []
    for item in plan:
        entry = {"at": item["start"], "in": item["excerpt"]["start"],
                 "clip": clips[item["excerpt"]["clip"] - 1].path.name[:60],
                 "transition": item["transition"], "effect": item["effect"],
                 "speed": (item.get("speed") or {}).get("preset", "normal")}
        if item.get("composite") is not None:
            entry["composite"] = item["composite"]
        if item.get("apex_error_ms") is not None:
            entry["apex_error_ms"] = item["apex_error_ms"]
        if item.get("interp") is not None:
            entry["interp"] = item["interp"]
        sequence.append(entry)
    notes = {
        "song": song.name, "start": start, "duration": args.seconds, "clips": len(clips),
        "style": args.style, "look": resolved_look, "adjustment_look": resolved_look,
        "framing": resolved_framing, "fx_intensity": args.fx_intensity,
        "sfx": args.sfx,
        "features": active_features,
        "flow_v2_meta": report.get("flow_v2_meta"),
        "sentence_graph": (
            {
                "has_lyrics": bool(sentence_graph.get("has_lyrics")),
                "clause_count": len(sentence_graph.get("clauses") or []),
                "instrumental_gaps": sentence_graph.get("instrumental_gaps") or [],
                "sections": sentence_graph.get("sections") or [],
                "lyric_style": args.lyric_style,
                "lyric_density": args.lyric_density,
                "lyric_font": args.lyric_font,
                "lyric_composite": args.lyric_composite,
                "on_screen_lyrics": bool(active_features["on_screen_lyrics"]),
                "siglip_matched_clauses": len(clause_matches or {}),
            }
            if sentence_graph else None
        ),
        "interp": interp_report,
        "note": args.note,
        "climax": report.get("climax"),
        "brief": report.get("brief"),
        "set_pieces": report.get("set_pieces") or [],
        "aesthetic_scorecard": report.get("aesthetic_scorecard"),
        "embeddings": report.get("embeddings", 0),
        "skipped": skipped, "shots": len(plan), "director": report["source"], "error": report["error"],
        "arc": report.get("arc", []),
        "sequence": sequence,
        "output": str(final), "xml": str(timeline),
        "judge": {
            "ok": bool(verdict.get("ok")) if verdict else False,
            "issues": (verdict.get("issues") or [])[:20] if verdict else [],
            "pixel_qa": (verdict.get("pixel_qa") if verdict else None),
            "aesthetic": (verdict.get("aesthetic") if verdict else None),
        },
        "commit_telemetry": commit_telemetry,
    }
    (work / "edit-notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    if verdict and not verdict.get("ok"):
        (work / "report.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in notes.items() if k != "sequence"}, indent=2))
    for item in notes["sequence"]:
        extras = []
        if "composite" in item:
            comp = item["composite"]
            label = (comp.get("kind") or comp.get("type") or comp.get("name") or "composite") if isinstance(comp, dict) else str(comp)
            extras.append(f"comp={label}")
        if "apex_error_ms" in item:
            err = item["apex_error_ms"]
            extras.append(f"apex={err:+.1f}ms" if isinstance(err, (int, float)) else f"apex={err}ms")
        if isinstance(item.get("interp"), dict) and item["interp"].get("fps"):
            extras.append(f"interp={round(float(item['interp']['fps']))}fps")
        suffix = ("  " + " ".join(extras)) if extras else ""
        print(f"{item['at']:6.2f}s  in {item['in']:5.2f}  {item['transition']:<14} {item['effect']:<12} {item['speed']:<13} {item['clip']}{suffix}")


if __name__ == "__main__":
    main()
