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

cython_directives = {
    "language_level": "3",
    "boundscheck": False,
    "wraparound": False,
    "cdivision": True,
}

ext_modules = [
    Extension(
        "cwinpy.heterodyne.fastheterodyne",
        sources=["src/cwinpy/heterodyne/fastheterodyne.pyx"],
        include_dirs=["src/cwinpy/heterodyne"],
        libraries=["m"],
        extra_compile_args=extra_compile_args,
        cython_directives=cython_directives,
    ),
    Extension(
        "cwinpy.pe.fastlikelihood",
        sources=["src/cwinpy/pe/fastlikelihood.pyx"],
        include_dirs=["src/cwinpy/pe"],
        libraries=["m"],
        extra_compile_args=extra_compile_args,
        cython_directives=cython_directives,
    ),
    Extension(
        "cwinpy._cutils",
        sources=["src/cwinpy/_cutils.pyx"],
        include_dirs=["src/cwinpy"],
        libraries=["m"],
        extra_compile_args=extra_compile_args,
        cython_directives=cython_directives,
    ),
]

setup(ext_modules=ext_modules)
