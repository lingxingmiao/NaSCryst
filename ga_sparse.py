"""给 Assembler 增加「稀疏预分配 + 原位编辑」模式。

原理：
  1. 预分配时把每个张量按 BF16 大小留位（offset 固定，永不变）
  2. 文件设为 NTFS 稀疏，未写入区不占磁盘
  3. 量化时只写该张量那一段（seek + write），其余不动
  4. 更小的类型写入后，尾部留空（读时按 tensor_info 的 type 解析，不受影响）

好处：
  * 改一层 = 只写几十 KB~几 MB，不再重写 1.2 GB
  * 实际磁盘占用 = 各层真实量化大小之和（不是 BF16 的和）
  * offset 固定 -> tensor_info 只写一次
"""
import ctypes
from pathlib import Path
from ctypes import wintypes as wt

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
FSCTL_SET_SPARSE = 0x000900C4
GENERIC_READ = 0x80000000
GENERIC_WRITE = 0x40000000
OPEN_EXISTING = 3
OPEN_ALWAYS = 4
FILE_ATTRIBUTE_NORMAL = 0x80
INVALID_HANDLE = ctypes.c_void_p(-1).value


def make_sparse(path) -> bool:
    """把已存在的文件标记为 NTFS 稀疏文件。"""
    h = _k32.CreateFileW(str(path), GENERIC_READ | GENERIC_WRITE, 0, None,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if h == INVALID_HANDLE:
        return False
    try:
        ret = ctypes.c_ulong(0)
        ok = _k32.DeviceIoControl(h, FSCTL_SET_SPARSE, None, 0, None, 0,
                                  ctypes.byref(ret), None)
        return bool(ok)
    finally:
        _k32.CloseHandle(h)


def set_size(path, size: int) -> bool:
    """设置文件逻辑大小（配合稀疏 -> 不占实际空间）。"""
    h = _k32.CreateFileW(str(path), GENERIC_READ | GENERIC_WRITE, 0, None,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None)
    if h == INVALID_HANDLE:
        return False
    try:
        _k32.SetFilePointerEx(h, ctypes.c_longlong(size), None, 0)
        return bool(_k32.SetEndOfFile(h))
    finally:
        _k32.CloseHandle(h)


def write_at(path, offset: int, data: bytes, retries: int = 30,
             delay: float = 0.2) -> int:
    """在指定偏移写入（不改文件长度）。

    文件可能被 llama-perplexity 等子进程短暂占用，遇到 PermissionError
    时重试（默认最多 6 秒），避免直接崩掉。
    """
    import time as _t
    last = None
    for i in range(retries):
        try:
            with open(path, "r+b") as f:
                f.seek(offset)
                f.write(data)
            return len(data)
        except PermissionError as e:
            last = e
            if i == retries - 1:
                break
            _t.sleep(delay)
    raise last


def real_size(path) -> int:
    """文件的实际磁盘占用（稀疏文件会远小于逻辑大小）。"""
    hi = ctypes.c_ulong(0)
    lo = _k32.GetCompressedFileSizeW(str(path), ctypes.byref(hi))
    return (hi.value << 32) | lo

def free_bytes(path) -> int:
    """该路径所在磁盘的可用字节数。"""
    import shutil
    pp = Path(path)
    # Windows: anchor 形如 "I:\\"；Linux: "/"
    if pp.anchor:
        root = pp.anchor
    elif pp.drive:
        root = pp.drive + "\\"
    else:
        root = str(pp.resolve().anchor) or "."
    try:
        return shutil.disk_usage(root).free
    except Exception:
        try:
            return shutil.disk_usage(str(pp.parent)).free
        except Exception:
            return -1        # 未知，视为充足（不阻止写入）


def ensure_free(path, need: int, what: str = "") -> None:
    """确保有 need 字节可用，否则抛 OSError 并说明情况。"""
    f = free_bytes(path)
    if f < need:
        raise OSError(
            f"磁盘空间不足{'（' + what + '）' if what else ''}："
            f"可用 {f/1048576:.1f} MiB，需要 {need/1048576:.1f} MiB，"
            f"路径 {path}")
