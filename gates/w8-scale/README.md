# W8 activation scale gates

From the repository root, run `python3 -B gates/w8-scale/check_cpu.py` with
a C++17 compiler to check the launcher, including both overlap directions.
It does not launch device code.

After the [build](../../ops/w8-scale/), on one idle 310P3 with torch_npu
and CANN 9.2.1, run in an empty output directory:

```bash
TASK_QUEUE_ENABLE=0 python3 -B "$REPO/gates/w8-scale/check.py" "$BUILD/lib/libw8_scale.so"
```

Require exit 0 and a complete `gate.json` (31,744 magnitudes and 76 shapes).
The device check compares float bits, tests padding and guard lanes,
replays each graph five times with changed data, and times a subset of
shapes. Replay times include host launch and are not model throughput.
