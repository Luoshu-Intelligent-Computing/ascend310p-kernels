# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def main():
    folder = Path(__file__).resolve().parents[2] / "ops/moe-route"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        (root / "aclrtlaunch_moe_route.h").write_text("""
inline int aclrtlaunch_moe_route(unsigned blocks, void *, void *, void *, void *, void *, uint32_t n) {
    return blocks == 1 ? n : 999;
}
""")
        exe = root / "cpu"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-I", temp,
                        "-I", str(folder), str(folder / "launch.cpp"),
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()
