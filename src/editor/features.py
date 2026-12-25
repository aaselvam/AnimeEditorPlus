"""Canonical toggleable feature flags for AnimeEditorPlus (pure Python stdlib)."""
from __future__ import annotations

from pathlib import Path

from . import paths

DEFAULT_FEATURES: dict[str, bool] = {
    "flow_engine_v2": True,
    "motion_compositor": True,
    "bridged_transitions": True,
    "lut_3d": True,
    "upscale_sd": True,
    "on_screen_lyrics": False,
    "non_indexed_output": False,
    "auto_reset_runtime_broker": True,
    "hero_breathing_shots": True,
    "lyric_beat_mapping": True,
    "sfx_variety": True,
    "resolve_baked_export": True,
}

# Accepted aliases when normalizing options dicts from CLI / companion API.
_ALIASES: dict[str, tuple[str, ...]] = {
    "flow_engine_v2": ("flow_v2", "flow_engine_v2"),
    "motion_compositor": ("motion_compositor", "motion_compositor_enabled"),
    "bridged_transitions": ("bridged_transitions", "bridged"),
    "lut_3d": ("lut_3d", "use_lut_3d"),
    "upscale_sd": ("upscale_sd", "enable_upscale"),
    "on_screen_lyrics": ("on_screen_lyrics", "lyrics_on_screen"),
    "non_indexed_output": ("non_indexed_output",),
    "auto_reset_runtime_broker": ("auto_reset_runtime_broker", "auto_reset_broker"),
    "hero_breathing_shots": ("hero_breathing_shots", "hero_breathing"),
    "lyric_beat_mapping": ("lyric_beat_mapping", "lyric_beats"),
    "sfx_variety": ("sfx_variety", "anti_spam_sfx"),
    "resolve_baked_export": ("resolve_baked_export", "baked_resolve"),
}


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    return default


def normalize_features(raw: dict | None = None) -> dict[str, bool]:
    """Return a clean canonical dict of feature booleans merged over defaults."""
    out = dict(DEFAULT_FEATURES)
    if not isinstance(raw, dict):
        return out
    nested = raw.get("features") if isinstance(raw.get("features"), dict) else None
    for key, default in DEFAULT_FEATURES.items():
        val = None
        found = False
        for src in (raw, nested):
            if not src:
                continue
            for alias in _ALIASES.get(key, (key,)):
                if alias in src and src[alias] is not None:
                    val = src[alias]
                    found = True
                    break
            if found:
                break
        if found:
            out[key] = _as_bool(val, default)
    return out


def resolve_edits_dir(features: dict | None = None) -> Path:
    """Resolve the output directory for finished MP4 deliverables.

    Honors ``AEP_EDITS_DIR`` environment override first, then the
    ``non_indexed_output`` feature toggle (which routes finished MP4s into
    ``%LOCALAPPDATA%\\AnimeEditorPlus\\edits`` to avoid Windows Search /
    RuntimeBroker thumbnailer commit leaks in ``Documents\\``).
    """
    env_override = paths.os.environ.get("AEP_EDITS_DIR") if hasattr(paths, "os") else None
    if env_override:
        return Path(env_override)
    feats = normalize_features(features)
    if feats.get("non_indexed_output"):
        return paths.LOCAL_EDITS
    return paths.EDITS
