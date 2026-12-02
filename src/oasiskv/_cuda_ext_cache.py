"""Private, locked, atomic CUDA JIT extension cache shared by BasinKV native loaders."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import threading
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

try:
    import grp
    import pwd
except ImportError:  # pragma: no cover - non-POSIX fallback
    grp = None  # type: ignore[assignment]
    pwd = None  # type: ignore[assignment]

_FALLBACK_LOCK = threading.Lock()
_FALLBACK_CACHE_ROOT: Path | None = None
_PINNED_CDLL_LOCK = threading.Lock()
_PINNED_CDLL_FDS: dict[tuple[int, int], int] = {}


def require_nvidia_cuda(component: str) -> None:
    """Raise a clear error on ROCm/HIP PyTorch: OasisKV JIT extensions are NVIDIA CUDA (nvcc) only.

    HIP builds report `device.type == "cuda"` and an NVIDIA-looking capability (gfx90a -> (9, 0)),
    so without this guard a host that also has nvcc would build an sm_XX `.so` and launch it on HIP.
    """
    import torch

    hip = getattr(torch.version, "hip", None)
    if hip:
        raise RuntimeError(
            f"{component} requires NVIDIA CUDA (nvcc-built kernels); ROCm/HIP PyTorch "
            f"(torch.version.hip={hip}) is not supported. OasisKV Mode 2 / SphereIndex CUDA "
            "paths are NVIDIA-only; on ROCm use the vLLM Mode 1 OasisKVConnector (PyTorch fallbacks)."
        )


def _current_uid() -> int | None:
    return os.getuid() if hasattr(os, "getuid") else None


def _is_user_private_group(uid: int, gid: int) -> bool:
    """Return True iff `gid` is the current user's own single-user private group (Linux UPG `0775`)."""
    if grp is None or pwd is None or not hasattr(os, "getgid"):
        return False
    if gid != os.getgid():
        return False
    try:
        pw = pwd.getpwuid(uid)
        gr = grp.getgrgid(gid)
    except KeyError:
        return False
    return gr.gr_name == pw.pw_name and all(m == pw.pw_name for m in gr.gr_mem)


def _verify_safe_ancestors(path: Path, *, allow_root_symlink_ancestors: bool = True) -> None:
    """Verify every existing ancestor directory of `path` cannot be hijacked by another user.

    Rejects:
    - symlinks at `path` itself (and any non-root-owned symlink along its ancestors),
    - any ancestor owned by a user other than root (uid 0) or the current user,
    - any world-writable ancestor (unless it is a root-owned sticky directory such as `/tmp`
      strictly above the user-owned cache root),
    - any group-writable ancestor unless it is owned by the current user's single-user private
      group (standard Linux UPG `0775` under `$HOME`).
    """
    uid = _current_uid()
    abs_path = Path(os.path.abspath(str(path)))
    parts = abs_path.parts
    if not parts:
        raise PermissionError(f"Invalid empty CUDA extension cache path: {path}")

    cur = Path(parts[0])
    for idx in range(len(parts)):
        if idx > 0:
            cur = cur / parts[idx]
        is_leaf = idx == len(parts) - 1
        try:
            lst = os.lstat(cur)
        except FileNotFoundError:
            # Remaining suffix components will be created below with mode 0o700.
            break

        if stat.S_ISLNK(lst.st_mode):
            if is_leaf or not allow_root_symlink_ancestors or (uid is not None and lst.st_uid != 0):
                raise PermissionError(f"Refusing symlink in CUDA extension cache path: {cur}")
            st = os.stat(cur)
        else:
            st = lst

        if not stat.S_ISDIR(st.st_mode):
            raise PermissionError(f"CUDA extension cache ancestor is not a directory: {cur}")
        if uid is not None and st.st_uid not in (0, uid):
            raise PermissionError(
                f"CUDA extension cache ancestor {cur} is owned by uid {st.st_uid}, expected 0 or {uid}"
            )
        if (st.st_mode & 0o022) != 0:
            is_root_sticky = (uid is None or st.st_uid == 0) and bool(st.st_mode & stat.S_ISVTX)
            is_user_upg = (
                not is_leaf
                and uid is not None
                and st.st_uid == uid
                and (st.st_mode & 0o002) == 0
                and _is_user_private_group(uid, st.st_gid)
            )
            if is_leaf or (not is_root_sticky and not is_user_upg):
                raise PermissionError(
                    f"CUDA extension cache ancestor {cur} is writable by group/others (mode {oct(st.st_mode & 0o7777)})"
                )


def _verify_private_dir(path: Path) -> None:
    """Refuse symlinks, wrong owners, or group/world-writable cache directories."""
    st = os.lstat(path)
    uid = _current_uid()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"CUDA extension cache path is not a private directory: {path}")
    if uid is not None and st.st_uid != uid:
        raise PermissionError(f"CUDA extension cache directory {path} is owned by uid {st.st_uid}, expected {uid}")
    if (st.st_mode & 0o022) != 0:
        os.chmod(path, 0o700)
        st = os.lstat(path)
        if (st.st_mode & 0o022) != 0:
            raise PermissionError(f"CUDA extension cache directory {path} is writable by group/others")


def _verify_private_file_stat(st: os.stat_result, path: Path) -> None:
    uid = _current_uid()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"Cached CUDA extension is not a regular file: {path}")
    if uid is not None and st.st_uid != uid:
        raise PermissionError(f"Cached CUDA extension {path} is owned by uid {st.st_uid}, expected {uid}")
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(f"Cached CUDA extension {path} is writable by group/others")


def _verify_private_file(path: Path) -> None:
    """Verify a cached shared library is a regular file owned by the current user and not writable by others."""
    _verify_private_file_stat(os.lstat(path), path)


def _mkdir_private_chain(root_dir: Path, leaf_dir: Path) -> None:
    """Create `root_dir`..`leaf_dir` component-by-component with `0700` without following symlinks."""
    _verify_safe_ancestors(root_dir)
    abs_root = Path(os.path.abspath(str(root_dir)))
    abs_leaf = Path(os.path.abspath(str(leaf_dir)))
    rel = abs_leaf.relative_to(abs_root)

    cur = abs_root
    # Create any missing components up to abs_root (all existing ancestors already verified safe).
    missing: list[Path] = []
    probe = cur
    while not probe.exists() and not probe.is_symlink():
        missing.append(probe)
        if probe.parent == probe:
            break
        probe = probe.parent
    for d in reversed(missing):
        d.mkdir(mode=0o700, exist_ok=True)
        _verify_private_dir(d)
    _verify_private_dir(abs_root)

    for part in rel.parts:
        cur = cur / part
        if cur.is_symlink():
            raise PermissionError(f"Refusing symlink in CUDA extension cache path: {cur}")
        cur.mkdir(mode=0o700, exist_ok=True)
        _verify_private_dir(cur)


def _get_fallback_private_root() -> Path:
    global _FALLBACK_CACHE_ROOT
    with _FALLBACK_LOCK:
        if _FALLBACK_CACHE_ROOT is not None and _FALLBACK_CACHE_ROOT.is_dir():
            _verify_safe_ancestors(_FALLBACK_CACHE_ROOT)
            _verify_private_dir(_FALLBACK_CACHE_ROOT)
            return _FALLBACK_CACHE_ROOT
        uid = _current_uid() or 0
        tmp_parent = Path(os.path.abspath(tempfile.gettempdir()))
        _verify_safe_ancestors(tmp_parent / "probe")
        created = Path(tempfile.mkdtemp(prefix=f"oasiskv_cuda_ext_{uid}_", dir=str(tmp_parent)))
        os.chmod(created, 0o700)
        _verify_safe_ancestors(created)
        _verify_private_dir(created)
        _FALLBACK_CACHE_ROOT = created
        return created


def resolve_private_cuda_cache_dir(subdir: str) -> Path:
    """Resolve and verify a user-private (`0700`) cache directory for compiled CUDA `.so` extensions."""
    if not subdir or "/" in subdir or "\\" in subdir or subdir in (".", ".."):
        raise ValueError(f"Invalid CUDA extension cache subdir: {subdir!r}")

    override = os.environ.get("OASISKV_CACHE_DIR", "").strip()
    if override:
        base = Path(os.path.abspath(os.path.expanduser(override)))
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        if xdg:
            base = Path(os.path.abspath(os.path.expanduser(xdg))) / "oasiskv" / "cuda_ext"
        else:
            home = Path(os.path.abspath(str(Path.home())))
            if home.is_dir() and os.access(home, os.W_OK | os.X_OK):
                base = home / ".cache" / "oasiskv" / "cuda_ext"
            else:
                base = _get_fallback_private_root()

    target = base / subdir
    _mkdir_private_chain(base, target)
    _verify_safe_ancestors(target)
    _verify_private_dir(target)
    return target


@contextmanager
def _exclusive_build_lock(lock_path: Path) -> Iterator[None]:
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        st = os.fstat(fd)
        _verify_private_file_stat(st, lock_path)
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def load_verified_cuda_cdll(so_path: Path) -> ctypes.CDLL:
    """Open and verify `so_path` via a file descriptor before loading with `ctypes.CDLL`.

    On Linux, pins the verified descriptor for the lifetime of the loaded library and passes
    `/proc/self/fd/<fd>` to `dlopen` so the exact verified inode is loaded without risking
    descriptor-number reuse in glibc's loaded-object cache.
    """
    abs_so = Path(os.path.abspath(str(so_path)))
    _verify_safe_ancestors(abs_so.parent)
    _verify_private_dir(abs_so.parent)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(abs_so, flags)
    keep_fd = False
    try:
        st = os.fstat(fd)
        _verify_private_file_stat(st, abs_so)
        proc_fd = Path(f"/proc/self/fd/{fd}")
        if proc_fd.exists():
            inode_key = (int(st.st_dev), int(st.st_ino))
            with _PINNED_CDLL_LOCK:
                existing_fd = _PINNED_CDLL_FDS.get(inode_key)
                if existing_fd is not None:
                    load_fd = existing_fd
                else:
                    _PINNED_CDLL_FDS[inode_key] = fd
                    keep_fd = True
                    load_fd = fd
            try:
                return ctypes.CDLL(f"/proc/self/fd/{load_fd}")
            except Exception:
                if keep_fd:
                    with _PINNED_CDLL_LOCK:
                        if _PINNED_CDLL_FDS.get(inode_key) == fd:
                            _PINNED_CDLL_FDS.pop(inode_key, None)
                    keep_fd = False
                raise
        return ctypes.CDLL(str(abs_so))
    finally:
        if not keep_fd:
            os.close(fd)


def build_or_load_cuda_so(
    *,
    subdir: str,
    stem: str,
    cuda_src: str,
    arch: str,
    nvcc: str = "nvcc",
) -> Path:
    """Compile `cuda_src` into a verified private cache under an exclusive lock and atomically publish `.so`."""
    cache_dir = resolve_private_cuda_cache_dir(subdir)
    so_path = cache_dir / f"{stem}.so"
    cu_path = cache_dir / f"{stem}.cu"
    lock_path = cache_dir / f".{stem}.lock"

    if so_path.exists() or so_path.is_symlink():
        _verify_private_file(so_path)
        return so_path

    with _exclusive_build_lock(lock_path):
        if so_path.exists() or so_path.is_symlink():
            _verify_private_file(so_path)
            return so_path
        nonce = f"{os.getpid()}.{threading.get_ident()}"
        tmp_cu = cache_dir / f".{stem}.{nonce}.cu"
        tmp_so = cache_dir / f".{stem}.{nonce}.so"
        try:
            fd = os.open(tmp_cu, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            try:
                os.write(fd, cuda_src.encode("utf-8"))
            finally:
                os.close(fd)
            os.replace(tmp_cu, cu_path)
            cmd = [
                nvcc, "-O3", "-std=c++17", f"-arch={arch}", "--shared",
                "-Xcompiler", "-fPIC",
                str(cu_path), "-o", str(tmp_so),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"nvcc build failed:\n{res.stderr}\n{res.stdout}")
            os.chmod(tmp_so, 0o700)
            os.replace(tmp_so, so_path)
        finally:
            for p in (tmp_cu, tmp_so):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
    _verify_private_file(so_path)
    return so_path
