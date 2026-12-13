from libc.math cimport INFINITY, M_LN2, exp, lgamma, log
from libc.stdint cimport int32_t, int64_t, uint32_t, uintptr_t
from libc.stdlib cimport free, malloc


cdef extern from "<math.h>" nogil:
    double floor(double x)
    long long llround(double x)
    long double floorl(long double x)
    long long llroundl(long double x)

import lal
import lalpulsar
import numpy as np

ctypedef double complex complex128_t

# Mirror LAL C layout for LIGOTimeGPS and LIGOTimeGPSVector
cdef struct _LIGOTimeGPS:
    int32_t gpsSeconds
    int32_t gpsNanoSeconds


cdef struct _LIGOTimeGPSVector:
    uint32_t length
    _LIGOTimeGPS *data


cdef inline double _logfactorial_c(double n) noexcept nogil:
    cdef Py_ssize_t k
    cdef Py_ssize_t ni = <Py_ssize_t>n
    cdef double prod = 1.0

    if 0.0 <= n <= 18.0 and n == <double>ni:
        for k in range(2, ni + 1):
            prod *= <double>k
        return log(prod)

    return lgamma(n + 1.0)


def logfactorial(double n):
    """
    The natural logarithm of the factorial of n, ln(n!) = ln(Gamma(n + 1)).
    """
    return _logfactorial_c(n)


cdef bint _allzero_f64(const double[::1] x) noexcept nogil:
    cdef Py_ssize_t i
    cdef Py_ssize_t n = x.shape[0]
    for i in range(n):
        if x[i] != 0.0:
            return False
    return True


cdef bint _allzero_f32(const float[::1] x) noexcept nogil:
    cdef Py_ssize_t i
    cdef Py_ssize_t n = x.shape[0]
    for i in range(n):
        if x[i] != 0.0:
            return False
    return True


def allzero(array):
    """
    Check if an array is all zeros, short-circuiting on the first non-zero element.
    """
    arr = np.asarray(array)
    if arr.size == 0:
        return True

    if arr.flags.c_contiguous or arr.flags.f_contiguous:
        flat = arr.reshape(-1, order="K")
        if flat.dtype == np.complex128:
            return bool(_allzero_f64(flat.view(np.float64)))
        elif flat.dtype == np.float64:
            return bool(_allzero_f64(flat))
        elif flat.dtype == np.complex64:
            return bool(_allzero_f32(flat.view(np.float32)))
        elif flat.dtype == np.float32:
            return bool(_allzero_f32(flat))

    return not bool(np.any(arr))


def find_change_point(subdata, minlength):
    """
    Find the change point in the data, i.e., the "most likely" point at
    which the data could be split to be described by two independent
    zero mean Gaussian distributions. This also finds the evidence ratio
    for the data being described by any two independent zero mean Gaussian
    distributions compared to being described by only a single zero mean
    Gaussian.

    Parameters
    ----------
    subdata: array_like
        A complex array containing a chunk of data.
    minlength: int, float
        The minimum length of a chunk.

    Returns
    -------
    tuple:
        A tuple containing the log evidence ratio (Bayes factor), the index of
        the change point (the best split point), and the number of candidate
        split points tested.
    """

    cdef Py_ssize_t dlen = len(subdata)
    # Cannot split into two chunks of at least `minlength` samples each
    # (checking `minlength > dlen` first also safely handles `minlength = np.inf`)
    if minlength > dlen or dlen < 2 * (<Py_ssize_t>minlength):
        return (-INFINITY, 0, 1)

    cdef Py_ssize_t minlen = <Py_ssize_t>minlength
    # Number of candidate split positions: split in [minlen, dlen - minlen]
    cdef Py_ssize_t lsum = dlen - 2 * minlen + 1
    cdef const complex128_t[::1] arr = np.ascontiguousarray(
        subdata, dtype=np.complex128
    )

    # Allocate a single contiguous scratch buffer for:
    # - fsum (length dlen + 1): forward prefix sums of |subdata|^2
    # - bsum (length dlen + 1): backward suffix sums of |subdata|^2
    # - logdouble (length lsum): unnormalised log-evidence for each candidate split
    cdef double *buf = <double *>malloc((2 * (dlen + 1) + lsum) * sizeof(double))
    if buf == NULL:
        raise MemoryError("Failed to allocate scratch buffer in find_change_point")

    cdef double *fsum = buf
    cdef double *bsum = buf + (dlen + 1)
    cdef double *logdouble = buf + 2 * (dlen + 1)

    cdef Py_ssize_t k, i, split
    cdef Py_ssize_t first_nz = dlen
    cdef Py_ssize_t last_nz = -1
    cdef Py_ssize_t best_i = 0
    cdef double re, im, datasum, sf, sb, df, db, val
    cdef double best_val = -INFINITY
    cdef double sum_exp = 0.0
    cdef double logsingle_core, logratio

    try:
        with nogil:
            # Build forward prefix sums: fsum[s] = sum_{k=0}^{s-1} |arr[k]|^2,
            # and record the first and last non-zero sample indices so we can
            # detect all-zero left/right sub-chunks in O(1) inside the loop.
            fsum[0] = 0.0
            for k in range(dlen):
                re = arr[k].real
                im = arr[k].imag
                if re != 0.0 or im != 0.0:
                    if first_nz == dlen:
                        first_nz = k
                    last_nz = k
                fsum[k + 1] = fsum[k] + (re * re + im * im)

            if last_nz == -1:
                # Entire chunk is zero -> no valid split
                logratio = -INFINITY
            else:
                # Build backward suffix sums: bsum[s] = sum_{k=s}^{dlen-1} |arr[k]|^2.
                # Summing backwards avoids catastrophic cancellation that can occur
                # with incremental subtraction (sumbackwards -= |arr[k]|^2) after
                # large glitches.
                bsum[dlen] = 0.0
                for k in range(dlen - 1, -1, -1):
                    re = arr[k].real
                    im = arr[k].imag
                    bsum[k] = bsum[k + 1] + (re * re + im * im)

                datasum = fsum[dlen]

                # Evaluate the two-chunk marginal log-evidence at each candidate
                # split index `split = minlen + i` (splitting into lengths
                # df = split and db = dlen - split, with df + db = dlen).
                #
                # A single Student's-t chunk of length N and squared sum S has
                # marginal log-evidence:
                #    log Z(N, S) = -ln(2) - N*ln(pi) + ln((N - 1)!) - N*ln(S)
                #
                # For a split into (df, sf) and (db, sb):
                #    log Z_2 = log Z(df, sf) + log Z(db, sb)
                #            = -2*ln(2) - dlen*ln(pi) + val_i
                # where the split-dependent core `val_i` omits the split-invariant
                # offset (-2*ln(2) - dlen*ln(pi)).
                for i in range(lsum):
                    split = minlen + i
                    if split <= first_nz or split > last_nz:
                        # Either subdata[:split] or subdata[split:] is all zeros
                        logdouble[i] = -INFINITY
                    else:
                        sf = fsum[split]
                        sb = bsum[split]
                        if sf <= 0.0 or sb <= 0.0:
                            logdouble[i] = -INFINITY
                        else:
                            df = <double>split
                            db = <double>(dlen - split)
                            val = (
                                _logfactorial_c(df - 1.0)
                                + _logfactorial_c(db - 1.0)
                                - df * log(sf)
                                - db * log(sb)
                            )
                            logdouble[i] = val
                            if val > best_val:
                                best_val = val
                                best_i = i

                if best_val == -INFINITY:
                    logratio = -INFINITY
                else:
                    # Sum the compound two-chunk evidence across all splits via
                    # log-sum-exp centred on `best_val` to prevent overflow/underflow:
                    #     logtot = -2*ln(2) - dlen*ln(pi) + best_val + ln(sum_exp)
                    for i in range(lsum):
                        if logdouble[i] > -INFINITY:
                            sum_exp += exp(logdouble[i] - best_val)

                    # Subtract the single-chunk marginal log-evidence:
                    #     logsingle = -ln(2) - dlen*ln(pi) + logsingle_core
                    # Note that `-dlen*ln(pi)` cancels out analytically in
                    # `logtot - logsingle`, leaving a single `-ln(2)` offset.
                    logsingle_core = (
                        _logfactorial_c(<double>(dlen - 1))
                        - (<double>dlen) * log(datasum)
                    )
                    logratio = -M_LN2 + best_val + log(sum_exp) - logsingle_core
    finally:
        free(buf)

    return (logratio, best_i + minlen, lsum)


cdef void _fill_gps_f64(
    const double[::1] times,
    _LIGOTimeGPS *out,
) noexcept nogil:
    cdef Py_ssize_t i
    cdef Py_ssize_t n = times.shape[0]
    cdef double t, sec_d
    cdef int64_t sec, ns

    # Split each float64 GPS time into integer seconds and rounded nanoseconds
    for i in range(n):
        t = times[i]
        sec_d = floor(t)
        sec = <int64_t>sec_d
        ns = <int64_t>llround((t - sec_d) * 1e9)
        if ns >= 1000000000:
            sec += 1
            ns -= 1000000000
        elif ns < 0:
            sec -= 1
            ns += 1000000000
        out[i].gpsSeconds = <int32_t>sec
        out[i].gpsNanoSeconds = <int32_t>ns


cdef void _fill_gps_ld(
    const long double[::1] times,
    _LIGOTimeGPS *out,
) noexcept nogil:
    cdef Py_ssize_t i
    cdef Py_ssize_t n = times.shape[0]
    cdef long double t, sec_ld
    cdef long double ns_scale = <long double>1000000000
    cdef int64_t sec, ns

    # Use long double math functions to preserve sub-100ns precision
    for i in range(n):
        t = times[i]
        sec_ld = floorl(t)
        sec = <int64_t>sec_ld
        ns = <int64_t>llroundl((t - sec_ld) * ns_scale)
        if ns >= 1000000000:
            sec += 1
            ns -= 1000000000
        elif ns < 0:
            sec -= 1
            ns += 1000000000
        out[i].gpsSeconds = <int32_t>sec
        out[i].gpsNanoSeconds = <int32_t>ns


def times_to_gps_vector(times):
    """
    Create and populate a lalpulsar.LIGOTimeGPSVector from an array of GPS
    times.
    """

    # Ensure a contiguous 1D input array
    arr = np.ascontiguousarray(times)
    if arr.ndim != 1:
        arr = np.ascontiguousarray(arr.ravel())

    cdef Py_ssize_t n = arr.shape[0]
    gpstimes = lalpulsar.CreateTimestampVector(n)
    if n == 0:
        return gpstimes

    # Set a sentinel at index 0 via SWIG to verify the raw C struct pointer
    cdef int32_t s_sec = 123456789
    cdef int32_t s_ns = 987654321
    gpstimes.data[0] = lal.LIGOTimeGPS(s_sec, s_ns)

    cdef uintptr_t ptr_val = 0
    cdef _LIGOTimeGPSVector *vec = NULL
    cdef bint direct_ok = False

    # Validate length and sentinel through the SWIG pointer
    if hasattr(gpstimes, "this"):
        ptr_val = <uintptr_t>int(gpstimes.this)
        vec = <_LIGOTimeGPSVector *>ptr_val
        if (
            vec != NULL
            and vec.length == <uint32_t>n
            and vec.data != NULL
            and vec.data[0].gpsSeconds == s_sec
            and vec.data[0].gpsNanoSeconds == s_ns
        ):
            direct_ok = True

    # Populate the underlying C array directly without per-sample SWIG calls
    if direct_ok:
        if arr.dtype == np.float64:
            _fill_gps_f64(arr, vec.data)
        elif arr.dtype == np.longdouble:
            _fill_gps_ld(arr, vec.data)
        else:
            _fill_gps_f64(
                np.ascontiguousarray(arr, dtype=np.float64), vec.data
            )
        return gpstimes

    # Fallback to SWIG assignment if the struct layout ever differs
    cdef Py_ssize_t i
    for i in range(n):
        t = arr[i]
        sec = int(np.floor(t))
        ns = int(round(float(t - sec) * 1e9))
        if ns >= 1000000000:
            sec += 1
            ns -= 1000000000
        gpstimes.data[i] = lal.LIGOTimeGPS(sec, ns)

    return gpstimes


def gps_vector_to_times(gpstimes):
    """
    Convert a lalpulsar.LIGOTimeGPSVector into a longdouble NumPy array.
    """

    cdef Py_ssize_t n = len(gpstimes.data)
    out = np.empty(n, dtype=np.longdouble)
    if n == 0:
        return out

    # Read endpoints via SWIG to validate the raw C struct pointer
    first = gpstimes.data[0]
    last = gpstimes.data[n - 1]
    cdef int32_t f_sec = first.gpsSeconds
    cdef int32_t f_ns = first.gpsNanoSeconds
    cdef int32_t l_sec = last.gpsSeconds
    cdef int32_t l_ns = last.gpsNanoSeconds

    cdef uintptr_t ptr_val = 0
    cdef _LIGOTimeGPSVector *vec = NULL
    cdef bint direct_ok = False

    if hasattr(gpstimes, "this"):
        ptr_val = <uintptr_t>int(gpstimes.this)
        vec = <_LIGOTimeGPSVector *>ptr_val
        if (
            vec != NULL
            and vec.length == <uint32_t>n
            and vec.data != NULL
            and vec.data[0].gpsSeconds == f_sec
            and vec.data[0].gpsNanoSeconds == f_ns
            and vec.data[n - 1].gpsSeconds == l_sec
            and vec.data[n - 1].gpsNanoSeconds == l_ns
        ):
            direct_ok = True

    cdef long double[::1] out_view = out
    cdef Py_ssize_t i
    cdef long double inv_ns = (<long double>1) / (<long double>1000000000)

    # Copy timestamps out of the C buffer without per-element SWIG calls
    if direct_ok:
        with nogil:
            for i in range(n):
                out_view[i] = (
                    (<long double>vec.data[i].gpsSeconds)
                    + (<long double>vec.data[i].gpsNanoSeconds) * inv_ns
                )
        return out

    for i in range(n):
        elem = gpstimes.data[i]
        out[i] = elem.gpsSeconds + 1e-9 * elem.gpsNanoSeconds

    return out
