"""Build script for jmeans native C++/OpenMP/SIMD shared library."""

from __future__ import annotations

import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class CTypesSharedLibExtension(Extension):
    """Marker extension compiled as a standalone ctypes shared library (libjmeans.so/.dylib)."""

    def __init__(self, name: str, source: str):
        super().__init__(name, sources=[source])
        self.source = source


class BuildCTypesSharedLib(build_ext):
    def build_extension(self, ext):
        if not isinstance(ext, CTypesSharedLibExtension):
            super().build_extension(ext)
            return

        ext_suffix = ".dylib" if sys.platform == "darwin" else ".so"
        build_dir = Path(self.build_lib) / "jmeans" / "_csrc"
        build_dir.mkdir(parents=True, exist_ok=True)
        out_path = build_dir / f"libjmeans{ext_suffix}"

        src_path = Path(ext.source).resolve()
        cxx = os.environ.get("CXX", "g++")

        arch_flags = []
        if os.environ.get("JMEANS_PORTABLE", "0") != "1":
            if platform.machine() in ("x86_64", "AMD64", "aarch64", "arm64"):
                arch_flags = ["-march=native"]
        elif platform.machine() in ("x86_64", "AMD64"):
            arch_flags = ["-mavx2", "-mfma"]

        inc_dirs = [
            "/usr/include/x86_64-linux-gnu",
            "/usr/include/openblas",
            "/usr/local/include",
            "/opt/homebrew/include",
        ]
        inc_flags = [f"-I{d}" for d in inc_dirs if os.path.isdir(d)]

        if sys.platform == "darwin":
            link_flags = ["-framework", "Accelerate", "-lm"]
            omp_flags = ["-Xpreprocessor", "-fopenmp", "-lomp"]
        else:
            link_flags = ["-lopenblas", "-lm"]
            omp_flags = ["-fopenmp"]

        cmd = [
            cxx,
            "-O3",
            *arch_flags,
            *omp_flags,
            "-shared",
            "-fPIC",
            "-std=c++17",
            *inc_flags,
            str(src_path),
            "-o",
            str(out_path),
            *link_flags,
        ]
        print("Building jmeans native library:", " ".join(cmd))
        subprocess.check_call(cmd)

        # Also copy to source tree for editable installs (`pip install -e .`)
        if self.inplace:
            inplace_dst = Path("jmeans") / "_csrc" / f"libjmeans{ext_suffix}"
            shutil.copy2(out_path, inplace_dst)


setup(
    ext_modules=[
        CTypesSharedLibExtension("jmeans._csrc.libjmeans", "jmeans/_csrc/jmeans_kernels.cpp")
    ],
    cmdclass={"build_ext": BuildCTypesSharedLib},
)
