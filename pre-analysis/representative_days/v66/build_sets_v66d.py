"""Build the day files of several sets one after the other, each only when enough commit memory is free.

    python build_sets_v66d.py --tags c0 c1 c2 [--min-free-gb 5]

Each tag runs build_columns_v66d.build_tag in its own process (prices, demand one and two zone Romania, wind and
solar), so a failure of one set (for instance the price method refusing its days) does not stop the others. Before
each set the script waits until the commit memory left (GlobalMemoryStatusEx, ullAvailPageFile) reaches the floor:
on this laptop a process that cannot commit memory dies without a message. One log per set in Data/repdays_v66.
"""
import argparse
import ctypes
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
LOGS = HERE.parents[3].parent / "Data" / "repdays_v66"


class _Mem(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def commit_free_gb():
    m = _Mem()
    m.dwLength = ctypes.sizeof(_Mem)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPageFile / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--min-free-gb", type=float, default=5.0)
    a = ap.parse_args()
    status = {}
    for tag in a.tags:
        while commit_free_gb() < a.min_free_gb:
            print("%s: waiting, commit memory free %.1f GB < %.1f" % (tag, commit_free_gb(), a.min_free_gb), flush=True)
            time.sleep(60)
        log = LOGS / ("build_%s.log" % tag)
        cmd = [sys.executable, "-B", "-X", "utf8", "-c",
               "import sys; sys.path.insert(0, r'%s'); import build_columns_v66d as b; b.build_tag('%s')"
               % (HERE.parent, tag)]
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=str(HERE.parent))
        status[tag] = "built" if r.returncode == 0 else "FAILED (exit %d, see %s)" % (r.returncode, log.name)
        print("%s: %s in %.1f min (commit free %.1f GB)" % (tag, status[tag], (time.time() - t0) / 60, commit_free_gb()),
              flush=True)
    print("summary:", status)
    return 0 if all(v == "built" for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
