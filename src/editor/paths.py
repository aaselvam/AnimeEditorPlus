"""Where songs, footage, derived clip data, finished cuts, and scratch live."""
import os
from pathlib import Path

ROOT = Path.home() / "Documents" / "animeeditorplus_projects"
AUDIO = ROOT / "audio"
FOOTAGE = ROOT / "footage"
UPLOADS = ROOT / "uploads"
LIBRARY = ROOT / "library"
EDITS = (
    Path(os.environ["AEP_EDITS_DIR"])
    if os.environ.get("AEP_EDITS_DIR")
    else (ROOT / "edits")
)

# Keep scratch work & frame caches outside Windows-Search-indexed Documents
# so Windows Search / RuntimeBroker do not leak commit on ephemeral MP4/PNG writes.
LOCAL_DATA = (
    Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    / "AnimeEditorPlus"
)
LOCAL_EDITS = LOCAL_DATA / "edits"
WORK = (
    Path(os.environ["AEP_WORK_DIR"])
    if os.environ.get("AEP_WORK_DIR")
    else (LOCAL_DATA / "work")
)
INTERP_CACHE = WORK / "_interp_cache"
UPSCALE_CACHE = WORK / "_upscale_cache"
FLOWFRAMES = Path.home() / "Documents" / "Flowframes"

# Leak-free intermediate video container: Windows Media Foundation / RuntimeBroker
# leaks private bytes per newly written .mp4 (~6.4 MB/file in synthetic test,
# ~64 MB/file on real edits). Unregistered .aepseg (Matroska) leaks 0.0 MB/file
# and supports lossless H.264 + concat -c copy. Final deliverables stay .mp4.
INTERMEDIATE_EXT = ".aepseg"
INTERMEDIATE_FMT = "matroska"


def intermediate_fmt_args(path):
    """Return FFmpeg muxer args appropriate for an intermediate video path."""
    suf = Path(path).suffix.lower() if path else INTERMEDIATE_EXT
    if suf in (".mp4", ".m4v", ".mov"):
        return ("-movflags", "+faststart")
    if suf == INTERMEDIATE_EXT:
        return ("-f", INTERMEDIATE_FMT)
    if suf == ".nut":
        return ("-f", "nut")
    return ()


def mark_not_content_indexed(path):
    """Best-effort set NTFS FILE_ATTRIBUTE_NOT_CONTENT_INDEXED (0x2000) on Windows."""
    if os.name != "nt" or not path:
        return False
    try:
        import ctypes
        FILE_ATTRIBUTE_NOT_CONTENT_INDEXED = 0x2000
        INVALID_FILE_ATTRIBUTES = 0xFFFFFFFF
        p = str(path)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetFileAttributesW.argtypes = [ctypes.c_wchar_p]
        kernel32.GetFileAttributesW.restype = ctypes.c_uint32
        kernel32.SetFileAttributesW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32]
        kernel32.SetFileAttributesW.restype = ctypes.c_int
        attrs = kernel32.GetFileAttributesW(p)
        if attrs == INVALID_FILE_ATTRIBUTES:
            return False
        if attrs & FILE_ATTRIBUTE_NOT_CONTENT_INDEXED:
            return True
        return bool(kernel32.SetFileAttributesW(p, attrs | FILE_ATTRIBUTE_NOT_CONTENT_INDEXED))
    except Exception:
        return False
