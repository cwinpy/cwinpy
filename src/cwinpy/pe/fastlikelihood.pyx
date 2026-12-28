from cpython.dict cimport PyDict_GetItem
from cpython.ref cimport PyObject
from libc.math cimport cos, log, sin, sqrt
from libc.string cimport memcpy

ctypedef double complex complex128_t

cpdef enum:
    SLOT_H0 = 0
    SLOT_C22 = 1
    SLOT_C21 = 2
    SLOT_Q22 = 3
    SLOT_DIST = 4
    SLOT_F0 = 5
    SLOT_PHI0 = 6
    SLOT_PHI22 = 7
    SLOT_PHI21 = 8
    SLOT_PSI = 9
    SLOT_COSIOTA = 10
    SLOT_IOTA = 11

    MODE_ZERO = 0
    MODE_C21 = 1
    MODE_H0 = 2
    MODE_C22_PHI0 = 3
    MODE_C22_PHI22 = 4
    MODE_Q22 = 5


cdef inline void _gr_amp_coeffs(
    const double *v,
    int mode,
    int use_cosiota,
    double q22_factor,
    double *mp_r,
    double *mp_i,
    double *mc_r,
    double *mc_i,
) noexcept nogil:
    cdef double ci, si, onemci2, iota
    cdef double two_psi, c2psi, s2psi
    cdef double c22, c21, f0, h0, phi, cphi, sphi
    cdef double ap, ac, xr, xi, yr, yi

    if mode == MODE_ZERO:
        mp_r[0] = 0.0
        mp_i[0] = 0.0
        mc_r[0] = 0.0
        mc_i[0] = 0.0
        return

    if use_cosiota:
        ci = v[SLOT_COSIOTA]
        if mode == MODE_C21:
            onemci2 = 1.0 - ci * ci
            si = sqrt(onemci2) if onemci2 > 0.0 else 0.0
        else:
            si = 0.0
    else:
        iota = v[SLOT_IOTA]
        ci = cos(iota)
        si = sin(iota) if mode == MODE_C21 else 0.0

    two_psi = 2.0 * v[SLOT_PSI]
    c2psi = cos(two_psi)
    s2psi = sin(two_psi)

    if mode == MODE_H0:
        c22 = -0.5 * v[SLOT_H0]
        phi = 2.0 * v[SLOT_PHI0]
        ap = -0.5 * c22 * (1.0 + ci * ci)
        ac = -c22 * ci
    elif mode == MODE_C22_PHI22:
        c22 = v[SLOT_C22]
        phi = v[SLOT_PHI22]
        ap = -0.5 * c22 * (1.0 + ci * ci)
        ac = -c22 * ci
    elif mode == MODE_C22_PHI0:
        c22 = v[SLOT_C22]
        phi = 2.0 * v[SLOT_PHI0]
        ap = -0.5 * c22 * (1.0 + ci * ci)
        ac = -c22 * ci
    elif mode == MODE_Q22:
        f0 = v[SLOT_F0]
        h0 = q22_factor * v[SLOT_Q22] * (f0 * f0) / v[SLOT_DIST]
        c22 = -0.5 * h0
        phi = 2.0 * v[SLOT_PHI0]
        ap = -0.5 * c22 * (1.0 + ci * ci)
        ac = -c22 * ci
    else:  # MODE_C21
        c21 = v[SLOT_C21]
        phi = v[SLOT_PHI21]
        ap = -0.25 * c21 * si * ci
        ac = -0.25 * c21 * si

    cphi = cos(phi)
    sphi = sin(phi)
    xr = ap * c2psi
    xi = ac * s2psi
    yr = ap * s2psi
    yi = -ac * c2psi

    mp_r[0] = xr * cphi - xi * sphi
    mp_i[0] = xr * sphi + xi * cphi
    mc_r[0] = yr * cphi - yi * sphi
    mc_i[0] = yr * sphi + yi * cphi


cdef inline double _eval_gr_prods(
    const double[:, ::1] prods,
    int is_gaussian,
    double mp_r,
    double mp_i,
    double mc_r,
    double mc_i,
) noexcept nogil:
    cdef Py_ssize_t n_rows = prods.shape[0]
    if n_rows == 0:
        return 0.0

    cdef const double *p = &prods[0, 0]
    cdef const double *r
    cdef double mp2 = mp_r * mp_r + mp_i * mp_i
    cdef double mc2 = mc_r * mc_r + mc_i * mc_i
    cdef double mpmc = mp_r * mc_r + mp_i * mc_i
    cdef double logl = 0.0
    cdef double chisq
    cdef Py_ssize_t k

    if is_gaussian:
        for k in range(n_rows):
            r = p + k * 9
            chisq = (
                r[1]
                + r[2] * mp2
                + r[3] * mc2
                + r[4] * mpmc
                - (r[5] * mp_r + r[6] * mp_i + r[7] * mc_r + r[8] * mc_i)
            )
            logl -= 0.5 * chisq
    else:
        for k in range(n_rows):
            r = p + k * 9
            chisq = (
                r[1]
                + r[2] * mp2
                + r[3] * mc2
                + r[4] * mpmc
                - (r[5] * mp_r + r[6] * mp_i + r[7] * mc_r + r[8] * mc_i)
            )
            logl -= r[0] * log(chisq)

    return logl


def fast_gr_log_likelihood(
    dict parameters,
    tuple groups,
    tuple param_keys,
    const Py_ssize_t[::1] param_slots,
    const double[::1] param_scales,
    int is_gaussian,
    double logl_norm,
    double q22_factor,
):
    """
    Single-call GR amplitude-only log-likelihood across all detectors and
    harmonics.
    """

    cdef Py_ssize_t n_params = param_slots.shape[0]
    cdef Py_ssize_t n_groups = len(groups)
    cdef double[12] sampled_vals
    cdef int[12] has_sampled
    cdef double[12] v
    cdef Py_ssize_t j, g, slot
    cdef PyObject *item

    for j in range(12):
        has_sampled[j] = 0

    for j in range(n_params):
        item = PyDict_GetItem(parameters, param_keys[j])
        if item != NULL:
            slot = param_slots[j]
            sampled_vals[slot] = (<double>(<object>item)) * param_scales[j]
            has_sampled[slot] = 1

    cdef tuple grp
    cdef const double[::1] base_vals
    cdef const double[:, ::1] prods
    cdef int mode, use_cosiota
    cdef double mp_r, mp_i, mc_r, mc_i
    cdef double logl = logl_norm

    for g in range(n_groups):
        grp = <tuple>groups[g]
        base_vals = grp[0]
        mode = <int>grp[1]
        use_cosiota = <int>grp[2]
        prods = grp[3]

        memcpy(&v[0], &base_vals[0], 12 * sizeof(double))
        for j in range(12):
            if has_sampled[j]:
                v[j] = sampled_vals[j]

        with nogil:
            _gr_amp_coeffs(
                &v[0], mode, use_cosiota, q22_factor, &mp_r, &mp_i, &mc_r, &mc_i
            )
            logl += _eval_gr_prods(prods, is_gaussian, mp_r, mp_i, mc_r, mc_i)

    return logl


def amp_only_log_likelihood(
    const complex128_t[::1] m,
    const double[:, ::1] prods,
    int is_gaussian,
    int non_gr,
):
    """
    Pre-summed amplitude-only log-likelihood contribution for a precomputed
    2-element (GR) or 6-element (non-GR) complex amplitude vector `m`.
    """
    cdef Py_ssize_t n_rows = prods.shape[0]
    if n_rows == 0:
        return 0.0

    cdef double mp_r, mp_i, mc_r, mc_i
    cdef double logl = 0.0
    if not non_gr:
        mp_r = m[0].real
        mp_i = m[0].imag
        mc_r = m[1].real
        mc_i = m[1].imag
        with nogil:
            logl = _eval_gr_prods(prods, is_gaussian, mp_r, mp_i, mc_r, mc_i)
        return logl

    cdef double[6] mr
    cdef double[6] mi
    cdef double[33] w
    cdef Py_ssize_t a, b, idx, k
    cdef const double *p = &prods[0, 0]
    cdef const double *r
    cdef double chisq

    with nogil:
        for a in range(6):
            mr[a] = m[a].real
            mi[a] = m[a].imag
            w[a] = mr[a] * mr[a] + mi[a] * mi[a]

        idx = 6
        for a in range(6):
            for b in range(a + 1, 6):
                w[idx] = mr[a] * mr[b] + mi[a] * mi[b]
                idx += 1

        for a in range(6):
            w[21 + 2 * a] = -mr[a]
            w[21 + 2 * a + 1] = -mi[a]

        for k in range(n_rows):
            r = p + k * 35
            chisq = r[1]
            for idx in range(33):
                chisq += r[idx + 2] * w[idx]
            if is_gaussian:
                logl -= 0.5 * chisq
            else:
                logl -= r[0] * log(chisq)

    return logl


def phase_log_likelihood(
    const complex128_t[::1] data,
    const complex128_t[::1] model,
    const Py_ssize_t[::1] cps,
    const Py_ssize_t[::1] chls,
    const double[::1] ddotd,
    const double[::1] inv_vars,
    int is_gaussian,
):
    """
    Phase-varying log-likelihood contribution for a single detector time
    series.
    """

    cdef Py_ssize_t n_chunks = cps.shape[0]
    if n_chunks == 0 or data.shape[0] == 0:
        return 0.0

    cdef const complex128_t *d_ptr = &data[0]
    cdef const complex128_t *m_ptr = &model[0]
    cdef const double *iv_ptr = &inv_vars[0] if is_gaussian else NULL
    cdef Py_ssize_t i, k, cpidx, cplen, end
    cdef double dr, di, mr, mi, iv, sum_mm, sum_dm, chisq
    cdef double logl = 0.0

    with nogil:
        if is_gaussian:
            for i in range(n_chunks):
                cpidx = cps[i]
                cplen = chls[i]
                end = cpidx + cplen
                sum_mm = 0.0
                sum_dm = 0.0
                for k in range(cpidx, end):
                    dr = d_ptr[k].real
                    di = d_ptr[k].imag
                    mr = m_ptr[k].real
                    mi = m_ptr[k].imag
                    iv = iv_ptr[k]
                    sum_mm += (mr * mr + mi * mi) * iv
                    sum_dm += (dr * mr + di * mi) * iv
                chisq = ddotd[i] - 2.0 * sum_dm + sum_mm
                logl -= 0.5 * chisq
        else:
            for i in range(n_chunks):
                cpidx = cps[i]
                cplen = chls[i]
                end = cpidx + cplen
                sum_mm = 0.0
                sum_dm = 0.0
                for k in range(cpidx, end):
                    dr = d_ptr[k].real
                    di = d_ptr[k].imag
                    mr = m_ptr[k].real
                    mi = m_ptr[k].imag
                    sum_mm += mr * mr + mi * mi
                    sum_dm += dr * mr + di * mi
                chisq = ddotd[i] - 2.0 * sum_dm + sum_mm
                logl -= (<double>cplen) * log(chisq)

    return logl
