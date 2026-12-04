# coding: utf-8

"""
A Python module for Bayesian inferences with continuous gravitational wave
sources.
"""

import sys
from setuptools import Extension, setup

extra_compile_args = [
    "-Wall",
    "-Wextra",
    "-O3",
    "-ffast-math",
    "-funroll-loops",
]

if sys.platform == "darwin":
    # Avoid Clang -Wnan-infinity-disabled warnings on macOS (no glibc libmvec)
    extra_compile_args.append("-fno-finite-math-only")

ext_modules = [
    Extension(
        "cwinpy.heterodyne.fastheterodyne",
        sources=[
            "cwinpy/heterodyne/fastheterodyne.pyx",
        ],
        include_dirs=[
            "cwinpy/heterodyne",
        ],
        libraries=["m"],
        extra_compile_args=extra_compile_args,
        cython_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "cdivision": True,
        },
    )
]

setup(ext_modules=ext_modules)
