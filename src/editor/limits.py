"""Hard caps for RAM, CPU, and GPU memory.

The editor, FFmpeg children, and CLIP encoding share one job. Windows kills a
process that tries to grow past the job limit, so a runaway encode cannot take
the rest of the machine with it.
"""
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

# Companion, preview, and project builds. CLIP encoding gets a little more room.
JOB_MEMORY = 2 * 1024 ** 3
ENCODE_MEMORY = 3 * 1024 ** 3
PROCESS_MEMORY = 1536 * 1024 ** 2
ENCODE_PROCESS_MEMORY = 2560 * 1024 ** 2
CPU_PERCENT = 25
THREADS = 2
MAX_PROCESSES = 12
MIN_FREE_RAM = 1536 * 1024 ** 2
MIN_FREE_COMMIT = 2 * 1024 ** 3
MAX_CAPTURE = 64 * 1024 ** 2
VRAM_BYTES = 0
HEADROOM_RECHECK_SECONDS = 2.0
TOP_COMMIT_COUNT = 5
MUTEX_NAME = "Local\\AnimeEditorPlus.Instance"

_armed = False
_job = None
_job_note = ""
_mutex = None
_lock = threading.Lock()
_run_lock = threading.Lock()
_encode = False
_hwaccel = "cpu"
_nvenc_cache = {}


def _normalize_hwaccel(value):
    return "nvenc" if str(value or "cpu").strip().lower() == "nvenc" else "cpu"


def hwaccel_mode():
    return _hwaccel


def probe_nvenc(ffmpeg_path):
    """Return True when the given FFmpeg binary advertises h264_nvenc."""
    if not ffmpeg_path:
        return False
    key = str(ffmpeg_path)
    with _lock:
        if key in _nvenc_cache:
            return _nvenc_cache[key]
    available = False
    try:
        done = subprocess.run(
            [key, "-hide_banner", "-encoders"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        )
        output = f"{done.stdout or ''}\n{done.stderr or ''}"
        available = done.returncode == 0 and "h264_nvenc" in output
    except (OSError, subprocess.SubprocessError, ValueError):
        available = False
    with _lock:
        _nvenc_cache[key] = available
    return available


def _exe_name(value):
    text = str(value).replace("\\", "/").rsplit("/", 1)[-1]
    return text.lower()


def banner():
    memory = ENCODE_MEMORY if _encode else JOB_MEMORY
    note = f" ({_job_note})" if _job_note else ""
    free, commit = available_ram(), available_commit()
    snapshot = (
        f" Headroom: {free // (1024 ** 2)} MB RAM free, "
        f"{commit // (1024 ** 2)} MB commit free."
        f"{_commit_consumer_note()}"
    )
    gpu_note = "NVENC GPU" if _hwaccel == "nvenc" else f"{VRAM_BYTES} bytes of GPU memory"
    return (f"Resource caps: {memory // (1024 ** 3)} GB RAM, {CPU_PERCENT}% CPU, "
            f"{THREADS} threads, {gpu_note}, one job at a time.{note}"
            f"{snapshot}")


def available_ram():
    if sys.platform == "win32":
        return _windows_memory()[0]
    try:
        pages = os.sysconf("SC_AVPHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
        return int(pages) * int(size)
    except (AttributeError, OSError, ValueError):
        return MIN_FREE_RAM


def available_commit():
    if sys.platform == "win32":
        return _windows_memory()[1]
    return available_ram()


def top_commit_processes(limit=TOP_COMMIT_COUNT):
    """Return the largest Windows commit consumers as (name, pid, commit_bytes)."""
    if sys.platform != "win32" or limit <= 0:
        return []
    try:
        return _windows_top_commit(int(limit))
    except (AttributeError, OSError, ValueError, TypeError):
        return []


def ensure_headroom():
    free, commit = available_ram(), available_commit()
    if free < MIN_FREE_RAM or commit < MIN_FREE_COMMIT:
        time.sleep(HEADROOM_RECHECK_SECONDS)
        free, commit = available_ram(), available_commit()
    job = ENCODE_MEMORY if _encode else JOB_MEMORY
    detail = (
        f" Free RAM is {free // (1024 ** 2)} MB; free commit is {commit // (1024 ** 2)} MB. "
        f"AnimeEditor+ job cap is {job // (1024 ** 3)} GB."
        f"{_commit_consumer_note()}"
    )
    if free < MIN_FREE_RAM:
        raise ValueError(
            f"Only {free // (1024 ** 2)} MB of RAM is free. "
            f"AnimeEditor+ needs {MIN_FREE_RAM // (1024 ** 2)} MB free before it starts FFmpeg."
            f"{detail}")
    if commit < MIN_FREE_COMMIT:
        raise ValueError(
            f"Only {commit // (1024 ** 2)} MB of commit is free. "
            f"AnimeEditor+ needs {MIN_FREE_COMMIT // (1024 ** 2)} MB of commit before it starts FFmpeg."
            f"{detail}")


def _commit_consumer_note():
    rows = top_commit_processes()
    if not rows:
        return ""
    listed = "; ".join(
        f"{name} (PID {pid}) {commit // (1024 ** 2)} MB" for name, pid, commit in rows)
    return f" Top commit: {listed}."


def ffmpeg_args(argv, hwaccel=None):
    """Force software decode on CPU, cap filter threads, and bound x264 or translate to NVENC."""
    args = [str(part) for part in argv]
    if not args:
        return args
    if "ffprobe" in _exe_name(args[0]):
        return args
    mode = _normalize_hwaccel(_hwaccel if hwaccel is None else hwaccel)
    use_nvenc = mode == "nvenc"
    has_libx264_codec = any(
        args[idx] == "libx264" and idx > 0 and args[idx - 1] in ("-c:v", "-vcodec", "-codec:v")
        for idx in range(len(args))
    )
    translate_nvenc = use_nvenc and has_libx264_codec

    out = [args[0]]
    if "-nostdin" not in args:
        out.append("-nostdin")
    if "-filter_threads" not in args:
        out += ["-filter_threads", "1"]
    if "-filter_complex_threads" not in args:
        out += ["-filter_complex_threads", "1"]

    last_input = max((idx for idx, token in enumerate(args) if token == "-i"), default=-1)
    has_out_threads = any(token == "-threads" for token in args[last_input + 1:]) if last_input >= 0 else ("-threads" in args)
    has_x264_params = "-x264-params" in args
    x264_added = False

    i = 1
    prev_was_hwaccel = False
    prev_was_threads = False
    while i < len(args):
        token = args[i]
        if token == "-i":
            # Apply software decode (CPU mode) and input thread cap to every -i input.
            if not use_nvenc and not prev_was_hwaccel:
                out += ["-hwaccel", "none"]
            if not prev_was_threads:
                out += ["-threads", str(THREADS)]
            out.append(token)
            if i + 1 < len(args):
                out.append(args[i + 1])
                i += 2
            else:
                i += 1
            prev_was_hwaccel = False
            prev_was_threads = False
            continue
        if token == "-hwaccel" and i + 1 < len(args):
            out += [token, args[i + 1]]
            prev_was_hwaccel = True
            i += 2
            continue
        if token == "-threads" and i + 1 < len(args):
            out += [token, args[i + 1]]
            prev_was_threads = True
            i += 2
            continue
        if translate_nvenc and token == "-crf" and i + 1 < len(args):
            out += ["-cq", args[i + 1], "-rc", "vbr", "-b:v", "0"]
            prev_was_hwaccel = False
            prev_was_threads = False
            i += 2
            continue
        if translate_nvenc and token == "-preset" and i + 1 < len(args):
            out += ["-preset", "p4"]
            prev_was_hwaccel = False
            prev_was_threads = False
            i += 2
            continue
        if translate_nvenc and token == "-x264-params" and i + 1 < len(args):
            prev_was_hwaccel = False
            prev_was_threads = False
            i += 2
            continue
        if token == "libx264" and i > 0 and args[i - 1] in ("-c:v", "-vcodec", "-codec:v"):
            if use_nvenc:
                out.append("h264_nvenc")
            else:
                out.append(token)
                if not has_out_threads:
                    out += ["-threads", str(THREADS)]
                    has_out_threads = True
                if not has_x264_params and not x264_added:
                    out += ["-x264-params", f"threads={THREADS}:lookahead-threads=1:sliced-threads=0:rc-lookahead=20"]
                    x264_added = True
            prev_was_hwaccel = False
            prev_was_threads = False
            i += 1
            continue
        out.append(token)
        if token not in ("-safe",):
            prev_was_hwaccel = False
            prev_was_threads = False
        i += 1

    # Fallback if libx264 appeared without a standard -c:v/-vcodec flag.
    if not use_nvenc and not has_x264_params and not x264_added and "libx264" in args:
        insert_at = max(1, len(out) - 1)
        extra = []
        if not has_out_threads:
            extra += ["-threads", str(THREADS)]
        extra += ["-x264-params", f"threads={THREADS}:lookahead-threads=1:sliced-threads=0:rc-lookahead=20"]
        out[insert_at:insert_at] = extra
    return out


def arm(encode=False, claim_instance=True, hwaccel="cpu"):
    """Apply the process, job, CPU, and GPU caps once."""
    global _armed, _encode, _hwaccel
    mode = _normalize_hwaccel(hwaccel)
    with _lock:
        if _armed:
            if mode == "nvenc" and _hwaccel != "nvenc":
                _hwaccel = "nvenc"
                _unhide_nvidia()
            return
        _encode = bool(encode)
        _hwaccel = mode
        if mode == "nvenc":
            _unhide_nvidia()
        else:
            _hide_gpu()
        _limit_threads()
        if sys.platform == "win32":
            if claim_instance:
                _claim_instance()
            _arm_windows(encode)
        _armed = True


def attach(pid):
    """Put a child process in the same job when the parent could not join it."""
    if sys.platform != "win32" or not _job or not pid:
        return
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001
    PROCESS_SET_INFORMATION = 0x0200
    handle = kernel32.OpenProcess(
        PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_SET_INFORMATION, False, int(pid))
    if not handle:
        return
    kernel32.AssignProcessToJobObject(_job, handle)
    kernel32.CloseHandle(handle)


@contextmanager
def exclusive():
    """One FFmpeg or encode step on this machine at a time."""
    arm(_encode)
    ensure_headroom()
    if not _run_lock.acquire(blocking=False):
        raise ValueError("AnimeEditor+ is already running a capped job. Wait for it to finish.")
    try:
        yield
    finally:
        _run_lock.release()


def _hide_gpu():
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HIP_VISIBLE_DEVICES"] = "-1"
    os.environ["NVIDIA_VISIBLE_DEVICES"] = ""
    os.environ["GPU_DEVICE_ORDINAL"] = "-1"
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"


def _unhide_nvidia():
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1":
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    if os.environ.get("NVIDIA_VISIBLE_DEVICES") == "":
        os.environ.pop("NVIDIA_VISIBLE_DEVICES", None)


def _limit_threads():
    value = str(THREADS)
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = value


def _windows_memory():
    import ctypes
    from ctypes import wintypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx(ctypes.byref(status)):
        return MIN_FREE_RAM, MIN_FREE_COMMIT
    return int(status.ullAvailPhys), int(status.ullAvailPageFile)


def _windows_top_commit(limit):
    import ctypes
    from ctypes import wintypes

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32FirstW.restype = wintypes.BOOL
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    kernel32.Process32NextW.restype = wintypes.BOOL
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    TH32CS_SNAPPROCESS = 0x00000002
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snapshot or snapshot == wintypes.HANDLE(-1).value:
        return []
    rows = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if not kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            return []
        while True:
            pid = int(entry.th32ProcessID)
            name = str(entry.szExeFile or "")
            if pid > 0 and name:
                handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
                if handle:
                    counters = PROCESS_MEMORY_COUNTERS()
                    counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
                    if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                        rows.append((name, pid, int(counters.PagefileUsage)))
                    kernel32.CloseHandle(handle)
            if not kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                break
    finally:
        kernel32.CloseHandle(snapshot)
    rows.sort(key=lambda item: item[2], reverse=True)
    return rows[:limit]


def _arm_windows(encode):
    global _job, _job_note
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel32.SetInformationJobObject.restype = wintypes.BOOL
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = wintypes.BOOL

    BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
    process = kernel32.GetCurrentProcess()
    kernel32.SetPriorityClass(process, BELOW_NORMAL_PRIORITY_CLASS)

    job = kernel32.CreateJobObjectW(None, None)
    if job:
        memory = ENCODE_MEMORY if encode else JOB_MEMORY
        process_memory = ENCODE_PROCESS_MEMORY if encode else PROCESS_MEMORY
        if _set_job_memory(kernel32, job, memory, process_memory):
            cpu_ok = _set_job_cpu(kernel32, job)
            if kernel32.AssignProcessToJobObject(job, process):
                _job = job
                if not cpu_ok:
                    _job_note = "warning: CPU rate cap unavailable; RAM cap active"
                return
        kernel32.CloseHandle(job)
    # Nested jobs or missing rights: pin the process to two logical CPUs.
    kernel32.SetProcessAffinityMask(process, (1 << THREADS) - 1)
    _job_note = "warning: Windows Job Object unavailable; pinned to CPU affinity only"


def _set_job_memory(kernel32, job, job_memory, process_memory):
    import ctypes
    from ctypes import wintypes

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    JobObjectExtendedLimitInformation = 9
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    JOB_OBJECT_LIMIT_PRIORITY_CLASS = 0x00000020
    JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY
        | JOB_OBJECT_LIMIT_ACTIVE_PROCESS | JOB_OBJECT_LIMIT_PRIORITY_CLASS
        | JOB_OBJECT_LIMIT_BREAKAWAY_OK
        | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
    info.BasicLimitInformation.ActiveProcessLimit = MAX_PROCESSES
    info.BasicLimitInformation.PriorityClass = BELOW_NORMAL_PRIORITY_CLASS
    info.ProcessMemoryLimit = process_memory
    info.JobMemoryLimit = job_memory
    return bool(kernel32.SetInformationJobObject(
        job, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)))


def _set_job_cpu(kernel32, job):
    import ctypes
    from ctypes import wintypes

    class JOBOBJECT_CPU_RATE_CONTROL_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("ControlFlags", wintypes.DWORD),
            ("CpuRate", wintypes.DWORD),
        ]

    JobObjectCpuRateControlInformation = 15
    JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1
    JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4
    info = JOBOBJECT_CPU_RATE_CONTROL_INFORMATION()
    info.ControlFlags = JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
    info.CpuRate = CPU_PERCENT * 100
    kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    return bool(kernel32.SetInformationJobObject(
        job, JobObjectCpuRateControlInformation, ctypes.byref(info), ctypes.sizeof(info)))


def _claim_instance():
    """Only one AnimeEditor+ process may hold the machine caps at a time."""
    global _mutex
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    handle = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle:
        raise ValueError("Could not create the AnimeEditor+ resource lock.")
    WAIT_OBJECT_0 = 0
    WAIT_ABANDONED = 0x00000080
    result = kernel32.WaitForSingleObject(handle, 0)
    if result not in (WAIT_OBJECT_0, WAIT_ABANDONED):
        kernel32.CloseHandle(handle)
        raise ValueError("AnimeEditor+ is already running. Close the other copy first.")
    _mutex = handle
