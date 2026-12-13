from libc.math cimport INFINITY, M_LN2, exp, lgamma, log
from libc.stdlib cimport free, malloc

import numpy as np

ctypedef double complex complex128_t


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