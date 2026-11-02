#!/usr/bin/env python3
"""Run a sweep at IDLE priority so it never makes the machine feel slow.

Worker COUNT alone is not enough: 38 saturated workers at normal priority
still starved interactive work on a 48-core box, to the point of blocking a
login. Windows gives IDLE_PRIORITY_CLASS processes only cycles that nothing
else wants, so the sweep yields the instant you touch the machine.

Priority is set on this process BEFORE the script spawns anything, because a
child created without an explicit priority flag inherits the parent's class
when that class is IDLE or BELOW_NORMAL. So the joblib workers come up idle too.

    python run_nice.py degenerate_positions.py --writer 178 --jobs 12 ...
"""
import ctypes
import runpy
import sys

IDLE_PRIORITY_CLASS = 0x00000040
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000

if len(sys.argv) < 2:
    raise SystemExit(__doc__)

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
# GetCurrentProcess returns the pseudo-handle (HANDLE)-1. Without an explicit
# restype ctypes truncates it to a 32-bit int, and SetPriorityClass then fails
# with ERROR_INVALID_HANDLE (6) while the sweep silently runs at full priority.
k32.GetCurrentProcess.restype = ctypes.c_void_p
k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
k32.GetPriorityClass.argtypes = [ctypes.c_void_p]

cls = (BELOW_NORMAL_PRIORITY_CLASS if "--below-normal" in sys.argv
       else IDLE_PRIORITY_CLASS)
sys.argv = [v for v in sys.argv if v != "--below-normal"]

if not k32.SetPriorityClass(k32.GetCurrentProcess(), cls):
    print(f"WARNING: could not lower priority "
          f"(error {ctypes.get_last_error()}); running at normal priority",
          file=sys.stderr)
else:
    got = k32.GetPriorityClass(k32.GetCurrentProcess())
    name = {IDLE_PRIORITY_CLASS: "IDLE",
            BELOW_NORMAL_PRIORITY_CLASS: "BELOW_NORMAL"}.get(got, hex(got))
    if got != cls:
        print(f"WARNING: asked for {hex(cls)}, got {name}", file=sys.stderr)
    else:
        print(f"priority verified as {name}; workers inherit it", flush=True)

target, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(target, run_name="__main__")
