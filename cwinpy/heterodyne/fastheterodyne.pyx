cimport cython
from libc.math cimport M_PI, cos, sin
from libc.stdlib cimport free, malloc

import numpy as np
from gwpy.timeseries import TimeSeries

ctypedef float complex complex64_t
ctypedef double complex complex128_t

ctypedef fused input_t:
    float
    double
    complex64_t
    complex128_t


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
    elif isinstance(timeseries, TimeSeries):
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
        _do_heterodyne[complex128_t](output, inp_c, phase_c)
    elif inp_c.dtype == np.float32:
        _do_heterodyne[float](output, inp_c, phase_c)
    elif inp_c.dtype == np.complex64:
        _do_heterodyne[complex64_t](output, inp_c, phase_c)
    else:
        _do_heterodyne[complex128_t](
            output, np.ascontiguousarray(inp_c, dtype=np.complex128), phase_c
        )

    return het


cdef void _do_heterodyne(
    complex128_t[::1] output,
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


def fast_filter_and_downsample(
    data,
    sos,
    history=None,
    zi_base=None,
    Py_ssize_t stride=0,
):
    """
    Apply a forward-backward SOS filter to complex128 data, optionally fusing
    boxcar downsampling into the backward pass.

    Parameters
    ----------
    data: TimeSeries, ndarray
        Complex heterodyned time series (modified in-place by the forward pass,
        and also by the backward pass when ``stride <= 0``).
    sos: array_like
        Second-order sections array of shape ``(n_sections, 6)``.
    history: list or ndarray, optional
        Initial forward filter state ``[zi_re, zi_im]``, each of shape
        ``(n_sections, 2)``. If ``None``, steady-state step response scaled by
        ``data[0]`` is used.
    zi_base: ndarray, optional
        Precomputed ``sosfilt_zi(sos)`` of shape ``(n_sections, 2)`` used when
        ``history is None``.
    stride: int, optional
        Boxcar downsampling stride in samples. If ``<= 0``, full-rate backward
        filtered data are written back to ``data`` in-place.

    Returns
    -------
    means: ndarray or None
        Downsampled complex128 array of length ``len(data) // stride`` when
        ``stride > 0``, otherwise ``None``.
    new_history: list
        End-of-forward-pass filter state ``[zf_re, zf_im]``.
    """

    cdef Py_ssize_t n, nsec, nsteps, s, c_idx, z_idx
    cdef double a0, inv_a0, x0r, x0i
    cdef double *buf = NULL
    cdef double *coeffs = NULL
    cdef double *state = NULL
    cdef complex128_t[::1] arr_view
    cdef complex128_t[::1] means_view
    cdef const double[:, ::1] sos_view
    cdef const double[:, ::1] zi_re_view
    cdef const double[:, ::1] zi_im_view
    cdef const double[:, ::1] zi_b_view
    cdef double[:, ::1] zf_re_view
    cdef double[:, ::1] zf_im_view

    # Extract underlying numpy array if given a GWPy TimeSeries
    if isinstance(data, TimeSeries):
        arr = data.value
    else:
        arr = np.asarray(data)

    if arr.ndim != 1:
        raise ValueError("Input data must be a 1D array")

    # Ensure contiguous complex128 data and validate SOS matrix shape
    if arr.dtype == np.complex128 and arr.flags.c_contiguous:
        arr_c = arr
    else:
        arr_c = np.ascontiguousarray(arr, dtype=np.complex128)

    sos_c = np.ascontiguousarray(sos, dtype=np.float64)
    if sos_c.ndim != 2 or sos_c.shape[1] != 6 or sos_c.shape[0] < 1:
        raise ValueError("sos must have shape (n_sections, 6)")

    n = arr_c.shape[0]
    nsec = sos_c.shape[0]

    # Handle empty input without indexing zero-length memoryviews
    if n == 0:
        if history is not None:
            zf_re = np.array(history[0], dtype=np.float64, copy=True)
            zf_im = np.array(history[1], dtype=np.float64, copy=True)
        else:
            zf_re = np.zeros((nsec, 2), dtype=np.float64)
            zf_im = np.zeros((nsec, 2), dtype=np.float64)
        means = np.empty(0, dtype=np.complex128) if stride > 0 else None
        return means, [zf_re, zf_im]

    if history is not None:
        zi_re_c = np.ascontiguousarray(history[0], dtype=np.float64)
        zi_im_c = np.ascontiguousarray(history[1], dtype=np.float64)
        if (
            zi_re_c.ndim != 2
            or zi_re_c.shape[0] != nsec
            or zi_re_c.shape[1] != 2
            or zi_im_c.ndim != 2
            or zi_im_c.shape[0] != nsec
            or zi_im_c.shape[1] != 2
        ):
            raise ValueError("Filter history entries must have shape (n_sections, 2)")
        zi_re_view = zi_re_c
        zi_im_view = zi_im_c
    else:
        if zi_base is None:
            from scipy.signal import sosfilt_zi

            zi_b_c = np.ascontiguousarray(sosfilt_zi(sos_c), dtype=np.float64)
        else:
            zi_b_c = np.ascontiguousarray(zi_base, dtype=np.float64)
        if zi_b_c.ndim != 2 or zi_b_c.shape[0] != nsec or zi_b_c.shape[1] != 2:
            raise ValueError("zi_base must have shape (n_sections, 2)")
        zi_b_view = zi_b_c

    zf_re = np.empty((nsec, 2), dtype=np.float64)
    zf_im = np.empty((nsec, 2), dtype=np.float64)
    zf_re_view = zf_re
    zf_im_view = zf_im

    arr_view = arr_c
    sos_view = sos_c

    if stride > 0:
        nsteps = n // stride
        means = np.empty(nsteps, dtype=np.complex128)
        if nsteps > 0:
            means_view = means
    else:
        nsteps = 0
        means = None

    # Allocate normalized biquad coefficients (5*nsec) and state (4*nsec)
    buf = <double *>malloc(<size_t>(9 * nsec) * sizeof(double))
    if buf == NULL:
        raise MemoryError("Failed to allocate SOS filter state buffer")

    coeffs = buf
    state = buf + 5 * nsec

    try:
        # Normalize SOS sections by a0 when needed
        for s in range(nsec):
            c_idx = 5 * s
            a0 = sos_view[s, 3]
            if a0 == 1.0:
                coeffs[c_idx] = sos_view[s, 0]
                coeffs[c_idx + 1] = sos_view[s, 1]
                coeffs[c_idx + 2] = sos_view[s, 2]
                coeffs[c_idx + 3] = sos_view[s, 4]
                coeffs[c_idx + 4] = sos_view[s, 5]
            else:
                inv_a0 = 1.0 / a0
                coeffs[c_idx] = sos_view[s, 0] * inv_a0
                coeffs[c_idx + 1] = sos_view[s, 1] * inv_a0
                coeffs[c_idx + 2] = sos_view[s, 2] * inv_a0
                coeffs[c_idx + 3] = sos_view[s, 4] * inv_a0
                coeffs[c_idx + 4] = sos_view[s, 5] * inv_a0

        # Initialise interleaved real/imag filter states from history or step zi
        if history is not None:
            for s in range(nsec):
                z_idx = 4 * s
                state[z_idx] = zi_re_view[s, 0]
                state[z_idx + 1] = zi_im_view[s, 0]
                state[z_idx + 2] = zi_re_view[s, 1]
                state[z_idx + 3] = zi_im_view[s, 1]
        else:
            x0r = arr_view[0].real
            x0i = arr_view[0].imag
            for s in range(nsec):
                z_idx = 4 * s
                state[z_idx] = zi_b_view[s, 0] * x0r
                state[z_idx + 1] = zi_b_view[s, 0] * x0i
                state[z_idx + 2] = zi_b_view[s, 1] * x0r
                state[z_idx + 3] = zi_b_view[s, 1] * x0i

        # Run forward pass in-place and record final forward filter state
        _sosfilt_forward(arr_view, coeffs, state, nsec)

        for s in range(nsec):
            z_idx = 4 * s
            zf_re_view[s, 0] = state[z_idx]
            zf_im_view[s, 0] = state[z_idx + 1]
            zf_re_view[s, 1] = state[z_idx + 2]
            zf_im_view[s, 1] = state[z_idx + 3]

        # Filter backward with fused boxcar averaging or in-place reversal
        if stride > 0:
            if nsteps > 0:
                _sosfilt_backward_downsample(
                    arr_view, means_view, coeffs, state, nsec, stride
                )
        else:
            _sosfilt_backward_inplace(arr_view, coeffs, state, nsec)
    finally:
        free(buf)

    # Copy back if in-place filtering required a temporary contiguous buffer
    if stride <= 0 and arr_c is not arr:
        data[:] = arr_c

    return means, [zf_re, zf_im]


cdef void _sosfilt_forward(
    complex128_t[::1] data,
    const double *coeffs,
    double *state,
    Py_ssize_t nsec,
) noexcept nogil:
    # Apply Direct Form II Transposed SOS filter forward in-place
    cdef Py_ssize_t k, s, c_idx, z_idx
    cdef Py_ssize_t n = data.shape[0]
    cdef double xr, xi, yr, yi, b0, b1, b2, a1, a2

    for k in range(n):
        xr = data[k].real
        xi = data[k].imag
        for s in range(nsec):
            c_idx = 5 * s
            z_idx = 4 * s
            b0 = coeffs[c_idx]
            b1 = coeffs[c_idx + 1]
            b2 = coeffs[c_idx + 2]
            a1 = coeffs[c_idx + 3]
            a2 = coeffs[c_idx + 4]

            yr = b0 * xr + state[z_idx]
            yi = b0 * xi + state[z_idx + 1]
            state[z_idx] = b1 * xr - a1 * yr + state[z_idx + 2]
            state[z_idx + 1] = b1 * xi - a1 * yi + state[z_idx + 3]
            state[z_idx + 2] = b2 * xr - a2 * yr
            state[z_idx + 3] = b2 * xi - a2 * yi
            xr = yr
            xi = yi

        data[k] = xr + 1j * xi


cdef void _sosfilt_backward_inplace(
    complex128_t[::1] data,
    const double *coeffs,
    double *state,
    Py_ssize_t nsec,
) noexcept nogil:
    # Apply SOS filter backward in-place when not downsampling
    cdef Py_ssize_t k, s, c_idx, z_idx
    cdef Py_ssize_t n = data.shape[0]
    cdef double xr, xi, yr, yi, b0, b1, b2, a1, a2

    for k in range(n - 1, -1, -1):
        xr = data[k].real
        xi = data[k].imag
        for s in range(nsec):
            c_idx = 5 * s
            z_idx = 4 * s
            b0 = coeffs[c_idx]
            b1 = coeffs[c_idx + 1]
            b2 = coeffs[c_idx + 2]
            a1 = coeffs[c_idx + 3]
            a2 = coeffs[c_idx + 4]

            yr = b0 * xr + state[z_idx]
            yi = b0 * xi + state[z_idx + 1]
            state[z_idx] = b1 * xr - a1 * yr + state[z_idx + 2]
            state[z_idx + 1] = b1 * xi - a1 * yi + state[z_idx + 3]
            state[z_idx + 2] = b2 * xr - a2 * yr
            state[z_idx + 3] = b2 * xi - a2 * yi
            xr = yr
            xi = yi

        data[k] = xr + 1j * xi


cdef void _sosfilt_backward_downsample(
    const complex128_t[::1] data,
    complex128_t[::1] means,
    const double *coeffs,
    double *state,
    Py_ssize_t nsec,
    Py_ssize_t stride,
) noexcept nogil:
    # Apply SOS filter backward and accumulate boxcar window means
    cdef Py_ssize_t n = data.shape[0]
    cdef Py_ssize_t nsteps = means.shape[0]
    cdef Py_ssize_t rem_start = nsteps * stride
    cdef Py_ssize_t k, m, s, c_idx, z_idx
    cdef Py_ssize_t win_start, blk_end, blk_start
    cdef double xr, xi, yr, yi, b0, b1, b2, a1, a2
    cdef double sum_r, sum_i, sub_r, sub_i
    cdef double stride_d = <double>stride

    # Advance backward filter state over trailing remainder samples
    for k in range(n - 1, rem_start - 1, -1):
        xr = data[k].real
        xi = data[k].imag
        for s in range(nsec):
            c_idx = 5 * s
            z_idx = 4 * s
            b0 = coeffs[c_idx]
            b1 = coeffs[c_idx + 1]
            b2 = coeffs[c_idx + 2]
            a1 = coeffs[c_idx + 3]
            a2 = coeffs[c_idx + 4]

            yr = b0 * xr + state[z_idx]
            yi = b0 * xi + state[z_idx + 1]
            state[z_idx] = b1 * xr - a1 * yr + state[z_idx + 2]
            state[z_idx + 1] = b1 * xi - a1 * yi + state[z_idx + 3]
            state[z_idx + 2] = b2 * xr - a2 * yr
            state[z_idx + 3] = b2 * xi - a2 * yi
            xr = yr
            xi = yi

    # Average each stride window in 1024-sample blocks for precision
    for m in range(nsteps - 1, -1, -1):
        win_start = m * stride
        blk_end = win_start + stride
        sum_r = 0.0
        sum_i = 0.0
        while blk_end > win_start:
            blk_start = blk_end - 1024
            if blk_start < win_start:
                blk_start = win_start
            sub_r = 0.0
            sub_i = 0.0
            for k in range(blk_end - 1, blk_start - 1, -1):
                xr = data[k].real
                xi = data[k].imag
                for s in range(nsec):
                    c_idx = 5 * s
                    z_idx = 4 * s
                    b0 = coeffs[c_idx]
                    b1 = coeffs[c_idx + 1]
                    b2 = coeffs[c_idx + 2]
                    a1 = coeffs[c_idx + 3]
                    a2 = coeffs[c_idx + 4]

                    yr = b0 * xr + state[z_idx]
                    yi = b0 * xi + state[z_idx + 1]
                    state[z_idx] = b1 * xr - a1 * yr + state[z_idx + 2]
                    state[z_idx + 1] = b1 * xi - a1 * yi + state[z_idx + 3]
                    state[z_idx + 2] = b2 * xr - a2 * yr
                    state[z_idx + 3] = b2 * xi - a2 * yi
                    xr = yr
                    xi = yi

                sub_r += xr
                sub_i += xi

            sum_r += sub_r
            sum_i += sub_i
            blk_end = blk_start

        means[m] = (sum_r / stride_d) + 1j * (sum_i / stride_d)
