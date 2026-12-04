# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True

cimport cython
from libc.math cimport M_PI, cos, sin

import numpy as np
from gwpy.timeseries import TimeSeries

ctypedef fused input_t:
    float
    double
    float complex
    double complex


def fast_heterodyne(timeseries, phase, out=None):
    """
    Given a GWPy TimeSeries and an array of phase values return a heterodyned
    version of the time series.

    Parameters
    ----------
    timeseries: TimeSeries, array_like
        A :class:`gwpy.timeseries.TimeSeries` object or complex array.
    phase: array_like
        An array of phase values in cycles.
    out: array_like
        If given, the heterodyned output will be store in-place in this
        array.

    Returns
    -------
    het: TimeSeries
        A new time series containing the complex heterodyned data.
    """

    cdef Py_ssize_t n = len(timeseries)

    # create new complex time series
    if type(timeseries) is np.ndarray:
        inp = timeseries
        het = np.empty(n, dtype=np.complex128) if out is None else out
        output = het
    if isinstance(timeseries, TimeSeries):
        het = TimeSeries(np.empty(n, dtype=np.complex128)) if out is None else out
        if out is None:
            het.__array_finalize__(timeseries)
            het.sample_rate = timeseries.sample_rate
        inp = timeseries.value
        output = het.value
    else:
        inp = np.asarray(timeseries)
        het = np.empty(n, dtype=np.complex128) if out is None else out
        output = het

    # make sure arrays are contiguous in memory
    inp_c = np.ascontiguousarray(inp)
    phase_c = np.ascontiguousarray(phase, dtype=np.float64)

    # do the heterodyning
    if inp_c.shape[0] != phase_c.shape[0] or output.shape[0] != phase_c.shape[0]:
        raise AssertionError("Time series input, output, and phase must be the same length")

    if inp_c.dtype == np.float64:
        _do_heterodyne[double](output, inp_c, phase_c)
    elif inp_c.dtype == np.complex128:
        _do_heterodyne[double complex](output, inp_c, phase_c)
    elif inp_c.dtype == np.float32:
        _do_heterodyne[float](output, inp_c, phase_c)
    elif inp_c.dtype == np.complex64:
        _do_heterodyne[float complex](output, inp_c, phase_c)
    else:
        _do_heterodyne[double complex](
            output, np.ascontiguousarray(inp_c, dtype=np.complex128), phase_c
        )

    return het


cdef void _do_heterodyne(
    double complex[::1] output,
    const input_t[::1] inp,
    const double[::1] phase,
) noexcept nogil:
    cdef Py_ssize_t i
    cdef Py_ssize_t n = phase.shape[0]
    cdef double twopi = 2.0 * M_PI
    cdef double angle, c, s
    cdef double vr, vi

    for i in range(n):
        angle = twopi * phase[i]
        c = cos(angle)
        s = sin(angle)
        if input_t is float or input_t is double:
            vr = inp[i]
            output[i] = (vr * c) - 1j * (vr * s)
        else:
            vr = inp[i].real
            vi = inp[i].imag
            output[i] = (vr * c + vi * s) + 1j * (vi * c - vr * s)
