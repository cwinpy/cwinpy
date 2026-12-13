"""
Classes providing likelihood functions.
"""

import math
import re
from copy import deepcopy

import bilby
import lal
import numpy as np
from astropy.time import Time
from packaging.version import Version
from scipy.linalg import lu_solve
from scipy.special import gammaln

from ..data import HeterodynedData, MultiHeterodynedData
from ..parfile import (
    EPOCHPARS,
    PPUNITS,
    TEMPOUNITS,
    get_real_param_from_alias,
    is_alias_param,
)
from ..signal import HeterodynedCWSimulator
from .fastlikelihood import (
    MODE_C21,
    MODE_C22_PHI0,
    MODE_C22_PHI22,
    MODE_H0,
    MODE_Q22,
    MODE_ZERO,
    SLOT_C21,
    SLOT_C22,
    SLOT_COSIOTA,
    SLOT_DIST,
    SLOT_F0,
    SLOT_H0,
    SLOT_IOTA,
    SLOT_PHI0,
    SLOT_PHI21,
    SLOT_PHI22,
    SLOT_PSI,
    SLOT_Q22,
    amp_only_log_likelihood,
    fast_gr_log_likelihood,
    phase_log_likelihood,
)

# from bilby 2.7.0 log_likelihood could be passed parameters directly
BILBY_OLD_LIKELIHOOD_BEHAVIOUR = Version(bilby.__version__) < Version("2.7.0")

_INT_RE = re.compile(r"\d+")
_UNDERSCORE_RE = re.compile(r"_")


Q22_TO_H0_FACTOR = (
    16.0 * (math.pi**2) * lal.G_SI / (lal.C_SI**4) * math.sqrt(8.0 * math.pi / 15.0)
)

_GR_KEY_TO_SLOT = {
    "H0": SLOT_H0,
    "C22": SLOT_C22,
    "C21": SLOT_C21,
    "Q22": SLOT_Q22,
    "DIST": SLOT_DIST,
    "F0": SLOT_F0,
    "PHI0": SLOT_PHI0,
    "PHI22": SLOT_PHI22,
    "PHI21": SLOT_PHI21,
    "PSI": SLOT_PSI,
    "COSIOTA": SLOT_COSIOTA,
    "IOTA": SLOT_IOTA,
}


class TargetedPulsarLikelihood(bilby.core.likelihood.Likelihood):
    """
    A likelihood, based on the :class:`bilby.core.likelihood.Likelihood`, for
    use in source parameter estimation for continuous wave signals, with
    particular focus on emission from known pulsars. As a default, this class
    will assume a Student's t-likelihood function, as defined in Equation
    12 of [1]_. This likelihood function assumes that the noise process in each
    dataset can be broken down into multiple chunks of zero mean stationary
    Gaussian noise, each with unknown, and independent, values of the standard
    deviation (see :meth:`~cwinpy.data.HeterodynedData.bayesian_blocks` and
    Appendix B of [1]_). The Gaussian likelihood for each chunk is analytically
    marginalised over the standard deviation, using a Jeffreys prior, and the
    product of the likelihoods for each gives the overall likelihood function.
    A Gaussian likelihood function can also be used (Equation 13 of [1]_), if
    estimates of the noise standard deviation for each chunk are available.

    Parameters
    ----------
    data: str, HeterodynedData, MultiHeterodynedData
        A :class:`~cwinpy.data.HeterodynedData` or
        :class:`~cwinpy.data.MultiHeterodynedData` object containing all
        required data.
    priors: :class:`bilby.core.prior.PriorDict`
        A :class:`bilby.core.prior.PriorDict` containing the parameters that
        are to be sampled. This is required to be set before this class is
        initialised.
    likelihood: str
        A string setting which likelihood function to use. This can either be
        `"studentst"` (the default), or `"gaussian"`.
    roq: bool
        Set to True if wanting to use reduced order quadrature for generating
        the likelihood. Defaults to False.
    """

    # a set of parameters that define the "amplitude" of the signal (i.e.,
    # they do not effect the phase evolution of the signal)
    AMPLITUDE_PARAMS = [
        "H0",
        "PHI0",
        "PSI",
        "IOTA",
        "COSIOTA",
        "C21",
        "C22",
        "PHI21",
        "PHI22",
        "I21",
        "I31",
        "LAMBDA",
        "COSTHETA",
        "THETA",
        "Q22",
        "DIST",
    ]

    # amplitude parameters for the "source" model
    SOURCE_AMPLITUDE_PARAMETERS = [
        "H0",
        "I21",
        "I31",
        "LAMBDA",
        "COSTHETA",
        "THETA",
        "Q22",
        "DIST",
    ]

    # the set of potential non-GR "amplitude" parameters
    NONGR_AMPLITUDE_PARAM = [
        "PHI0TENSOR",
        "PHI0TENSOR_F",
        "PHI0VECTOR",
        "PHI0VECTOR_F",
        "PHI0SCALAR",
        "PHI0SCALAR_F",
        "PSITENSOR",
        "PSITENSOR_F",
        "PSIVECTOR",
        "PSIVECTOR_F",
        "PSISCALAR",
        "PSISCALAR_F",
        "HPLUS",
        "HPLUS_F",
        "HCROSS",
        "HCROSS_F",
        "HVECTORX",
        "HVECTORX_F",
        "HVECTORY",
        "HVECTORY_F",
        "HSCALARB",
        "HSCALARB_F",
        "HSCALARL",
        "HSCALARL_F",
    ]

    # the set of positional parameters
    POSITIONAL_PARAMETERS = ["RAJ", "DECJ", "RA", "DEC", "PMRA", "PMDEC", "POSEPOCH"]

    # the set of potential binary parameters
    BINARY_PARAMS = [
        "PB",
        "ECC",
        "EPS1",
        "EPS2",
        "T0",
        "TASC",
        "A1",
        "OM",
        "PB_2",
        "ECC_2",
        "T0_2",
        "A1_2",
        "OM_2",
        "PB_3",
        "ECC_3",
        "T0_3",
        "A1_3",
        "OM_3",
        "XPBDOT",
        "EPS1DOT",
        "EPS2DOT",
        "OMDOT",
        "GAMMA",
        "PBDOT",
        "XDOT",
        "EDOT",
        "SINI",
        "DR",
        "DTHETA",
        "A0",
        "B0",
        "MTOT",
        "M2",
        "FB",
    ]

    _FAST_GR_KEYS = (
        "H0",
        "C22",
        "C21",
        "Q22",
        "DIST",
        "F0",
        "PHI0",
        "PHI22",
        "PHI21",
        "PSI",
        "COSIOTA",
        "IOTA",
    )

    _TRIAXIAL_OR_TRANSIENT_KEYS = (
        "I21",
        "I31",
        "LAMBDA",
        "COSTHETA",
        "THETA",
        "TRANSIENTSTARTTIME",
        "TRANSIENTTAU",
    )

    # the set of transient source parameters
    TRANSIENT_PARAMS = ["TRANSIENTSTARTTIME", "TRANSIENTTAU"]

    # the parameters that are held as vectors
    VECTOR_PARAMS = ["F", "GLEP", "GLPH", "GLF0", "GLF1", "GLF2", "GLF0D", "GLTD", "FB"]

    def __init__(self, data, priors, likelihood="studentst", roq=False, **kwargs):

        # initialise likelihood class
        if BILBY_OLD_LIKELIHOOD_BEHAVIOUR:
            super().__init__(dict())
        else:
            super().__init__()

        # set the data
        if isinstance(data, HeterodynedData):
            # convert HeterodynedData to MultiHeterodynedData object
            if data.detector is None:
                raise ValueError("'data' must contain a named detector.")

            if data.par is None:
                raise ValueError("'data' must contain a heterodyne parameter file.")

            self.data = MultiHeterodynedData(data)
        elif isinstance(data, MultiHeterodynedData):
            if None in data.pars:
                raise ValueError(
                    "A data set does not have an associated "
                    "heterodyned parameter set."
                )

            self.data = data
        else:
            raise TypeError(
                "'data' must be a HeterodynedData or MultiHeterodynedData object."
            )

        if not isinstance(priors, bilby.core.prior.PriorDict):
            raise TypeError("Prior must be a bilby PriorDict")
        else:
            self.priors = priors

        self.kwargs = kwargs.copy()

        # set the likelihood function
        self.likelihood = likelihood
        self.roq = roq
        self._noise_log_likelihood = -np.inf  # initialise noise log likelihood

        # check if prior includes (non-DeltaFunction) non-amplitude parameters,
        # i.e., will the phase evolution have to be included in the search,
        # or binary parameters
        self.include_phase = False
        self.include_binary = False
        self.include_glitch = False
        self.update_ssb = False
        for key in self.priors:
            if isinstance(self.priors[key], bilby.core.prior.Constraint):
                continue
            if (
                (
                    key.upper()
                    not in self.AMPLITUDE_PARAMS
                    + self.BINARY_PARAMS
                    + self.POSITIONAL_PARAMETERS
                    + self.NONGR_AMPLITUDE_PARAM
                    + self.TRANSIENT_PARAMS
                )
                and not self._is_vector_param(key.upper())
                and not is_alias_param(key.upper())
            ):
                raise ValueError("Unknown parameter '{}' being used!".format(key))

            if key.upper() not in self.AMPLITUDE_PARAMS:
                if not is_alias_param(key.upper()) and self.priors[key].is_fixed:
                    # check if it's the same value as the par files
                    for het in self.data:
                        if self._is_vector_param(key.upper()):
                            name, idx = self._vector_param_name_index(key.upper())
                            checkval = het.par[name][idx]
                        else:
                            checkval = het.par[key.upper()]

                        if checkval != self.priors[key].peak:
                            self.include_phase = True
                            if key.upper() in self.BINARY_PARAMS:
                                self.include_binary = True
                            elif key.upper() in self.POSITIONAL_PARAMETERS:
                                self.update_ssb = True
                            elif len(key) > 2:
                                if key.upper()[0:2] == "GL":
                                    self.include_glitch = True
                            break
                else:
                    self.include_phase = True
                    key = get_real_param_from_alias(key.upper())
                    if key.upper() in self.BINARY_PARAMS:
                        self.include_binary = True
                    elif key.upper() in self.POSITIONAL_PARAMETERS:
                        self.update_ssb = True
                    elif len(key) > 2:
                        if key.upper()[0:2] == "GL":
                            self.include_glitch = True

        # check if any non-GR "amplitude" parameters are set
        self.nonGR = False
        for key in self.priors:
            key = get_real_param_from_alias(key.upper())
            if key.upper() in self.NONGR_AMPLITUDE_PARAM:
                self.nonGR = True

        # set up signal model classes
        self.models = []
        self.basepars = []
        for i, het in enumerate(self.data):
            times = het.times if not self.roq else self._roq_all_nodes[i]
            dt = het.times.value[1] - het.times.value[0]
            self.models.append(
                HeterodynedCWSimulator(
                    par=het.par,
                    det=het.detector,
                    times=times,
                    dt=dt,
                    earth_ephem=self.kwargs.get("earthephemeris", het.ephemearth),
                    sun_ephem=self.kwargs.get("sunephemeris", het.ephemsun),
                    usetempo2=self.kwargs.get("usetempo2", False),
                )
            )
            # copy of heterodyned parameters
            newpar = deepcopy(het.par)
            self.basepars.append(newpar)

        # pre-setup caching
        self._setup_model_evaluation()

        # set the pre-summed products of the data and antenna patterns
        self.dot_products()

    def _setup_model_evaluation(self):
        self._param_specs = []
        has_alias = False
        sampled_unames = set()

        sorted_keys = sorted(
            self.priors.keys(),
            key=lambda k: (is_alias_param(k.upper()), k.upper()),
        )
        for pname in sorted_keys:
            if isinstance(self.priors[pname], bilby.core.prior.Constraint):
                continue

            uname = pname.upper()
            is_alias = is_alias_param(uname)
            has_alias = has_alias or is_alias
            sampled_unames.add(get_real_param_from_alias(uname))

            if not is_alias and self._is_vector_param(uname):
                vname, vpos = self._vector_param_name_index(uname)
                self._param_specs.append(
                    (pname, uname, True, vname, vpos, "none", 1.0, False)
                )
            else:
                conv = "none"
                scale = 1.0
                if (
                    uname in TEMPOUNITS
                    and str(TEMPOUNITS[uname]) == self.priors[pname].unit
                ):
                    if uname in EPOCHPARS:
                        conv = "epoch"
                    else:
                        conv = "scale"
                        scale = float(
                            (1.0 * TEMPOUNITS[uname]).to(PPUNITS[uname]).value
                        )
                self._param_specs.append(
                    (pname, uname, False, None, 0, conv, scale, is_alias)
                )

        self._last_par_vals = [dict() for _ in self.basepars]

        # Pre-build fast-GR parameter lookup arrays (for slots 0..11)
        gr_pnames, gr_pslots, gr_pscales = [], [], []
        for pname, uname, _, _, _, conv, scale, is_alias in self._param_specs:
            if not is_alias and conv != "epoch" and uname in _GR_KEY_TO_SLOT:
                gr_pnames.append(pname)
                gr_pslots.append(_GR_KEY_TO_SLOT[uname])
                gr_pscales.append(scale)
        self._fast_gr_pnames = tuple(gr_pnames)
        self._fast_gr_pslots = np.array(gr_pslots, dtype=np.intp)
        self._fast_gr_pscales = np.array(gr_pscales, dtype=np.float64)

        all_amp_keys = (
            ("F0",) + tuple(self.AMPLITUDE_PARAMS) + tuple(self.NONGR_AMPLITUDE_PARAM)
        )
        group_map = {}
        self._dataset_amp_group = []
        self._amp_groups = []
        self._dataset_nongr = []

        for idx, (het, model) in enumerate(zip(self.data, self.models)):
            is_nongr = self.nonGR or bool(model._check_nonGR(het.par))
            self._dataset_nongr.append(is_nongr)
            ff = float(het.freq_factor)

            fixed_sig = tuple(
                (k, het.par[k])
                for k in all_amp_keys
                if k not in sampled_unames and het.par[k] is not None
            )
            sig = (ff, is_nongr, fixed_sig)

            if sig not in group_map:
                gid = len(self._amp_groups)
                group_map[sig] = gid

                present_keys = sampled_unames | {
                    k for k in all_amp_keys if het.par[k] is not None
                }
                can_fast_gr = (
                    not is_nongr
                    and not has_alias
                    and ff in (1.0, 2.0)
                    and not any(
                        k in present_keys for k in self._TRIAXIAL_OR_TRANSIENT_KEYS
                    )
                    and not ({"COSIOTA", "IOTA"} <= present_keys)
                    and not (
                        "H0" in sampled_unames
                        and ("C22" in present_keys or "Q22" in present_keys)
                    )
                )

                base_arr = np.zeros(12, dtype=np.float64)
                for k, slot in _GR_KEY_TO_SLOT.items():
                    if het.par[k] is not None:
                        base_arr[slot] = float(het.par[k])

                use_cosiota = int("COSIOTA" in present_keys)
                if ff == 1.0:
                    mode = MODE_C21 if "C21" in present_keys else MODE_ZERO
                else:
                    if "C22" in present_keys:
                        mode = (
                            MODE_C22_PHI22 if "PHI22" in present_keys else MODE_C22_PHI0
                        )
                    elif {"Q22", "DIST", "F0"} <= present_keys:
                        mode = MODE_Q22
                    else:
                        mode = MODE_H0

                self._amp_groups.append(
                    {
                        "rep_idx": idx,
                        "dataset_indices": [],
                        "freq_factor": ff,
                        "is_nongr": is_nongr,
                        "can_fast_gr": can_fast_gr,
                        "base_arr": base_arr,
                        "mode": mode,
                        "use_cosiota": use_cosiota,
                        "packed_prods": None,
                    }
                )

            gid = group_map[sig]
            self._amp_groups[gid]["dataset_indices"].append(idx)
            self._dataset_amp_group.append(gid)

        self._all_fast_gr = all(g["can_fast_gr"] for g in self._amp_groups)

    @property
    def likelihood(self):
        """
        The the string containing the 'type' of likelihood function to use:
        'studentst' or 'gaussian'.
        """

        return self.__likelihood

    @likelihood.setter
    def likelihood(self, likelihood):
        # make sure the likelihood is of the allowed type
        if likelihood.lower() not in [
            "studentst",
            "students-t",
            "studentt",
            "gaussian",
            "normal",
        ]:
            raise ValueError("Likelihood must be 'studentst' or 'gaussian'.")

        if likelihood.lower() in ["studentst", "students-t", "studentt"]:
            self.__likelihood = "studentst"
        else:
            self.__likelihood = "gaussian"

        self._is_gaussian = int(self.__likelihood == "gaussian")

    @property
    def roq(self):
        """
        A boolean defining whether to use ROQ for likelihood calculations.
        """

        return self.__roq

    @roq.setter
    def roq(self, roq):
        if not isinstance(roq, bool):
            raise TypeError("roq must be a boolean")

        self.__roq = roq
        if not self.__roq:
            return

        self._roq_all_nodes = []
        self._roq_all_real_node_indices = []
        self._roq_all_Bmat_lu_real = []
        self._roq_all_Dvec_real = []
        self._roq_all_imag_node_indices = []
        self._roq_all_Bmat_lu_imag = []
        self._roq_all_Dvec_imag = []
        self._roq_all_model2_node_indices = []
        self._roq_all_B2mat_lu = []
        self._roq_all_Bvec = []

        roqkwargs = self.kwargs.copy()
        roqkwargs["likelihood"] = self.likelihood

        for data in self.data:
            roqkwargs["freq_factor"] = data.freq_factor
            roqkwargs["earth_ephem"] = data.ephemearth
            roqkwargs["sun_ephem"] = data.ephemsun

            roqchunks = data.generate_roq(self.priors, **roqkwargs)

            self._roq_all_nodes.append(np.concatenate([r._x_nodes for r in roqchunks]))

            # set node indices
            real_node_indices = []
            imag_node_indices = []
            model2_node_indices = []
            Bmat_lu_real = []
            Dvec_real = []
            Bmat_lu_imag = []
            Dvec_imag = []
            B2mat_lu = []
            Bvec = []
            step = 0
            for r in roqchunks:
                real_node_indices.append(r._x_node_indices_real + step)
                imag_node_indices.append(r._x_node_indices_imag + step)
                model2_node_indices.append(r._x2_node_indices + step)
                step += len(r._x_nodes)

                Bmat_lu_real.append(r._Bmat_lu_real)
                Bmat_lu_imag.append(r._Bmat_lu_imag)
                B2mat_lu.append(r._B2mat_lu)
                Dvec_real.append(r._Dvec_real)
                Dvec_imag.append(r._Dvec_imag)
                Bvec.append(r._Bvec)

            self._roq_all_real_node_indices.append(real_node_indices)
            self._roq_all_imag_node_indices.append(imag_node_indices)
            self._roq_all_model2_node_indices.append(model2_node_indices)
            self._roq_all_Bmat_lu_real.append(Bmat_lu_real)
            self._roq_all_Bmat_lu_imag.append(Bmat_lu_imag)
            self._roq_all_Dvec_real.append(Dvec_real)
            self._roq_all_Dvec_imag.append(Dvec_imag)
            self._roq_all_B2mat_lu.append(B2mat_lu)
            self._roq_all_Bvec.append(Bvec)

    def dot_products(self):
        """
        Calculate the (noise-weighted) dot products of the data and the
        antenna pattern functions (see Appendix C of [1]_). E.g., for the data this is
        the real value

        .. math::

           (d/\\sigma) \\cdot (d^*/\\sigma) = \\sum_i \\frac{d_id_i^*}{\\sigma_i^2}
           \\equiv \\sum_i \\frac{\\Re{(d)}^2 + \\Im{(d)}^2}{\\sigma_i^2}.

        For the antenna patterns, for example :math:`F_+` and
        :math:`F_{\\times}`, we would have

        .. math::

           (F_+/\\sigma) \\cdot (F_+/\\sigma) = \\sum_i \\frac{{F_+}_i^2}{\\sigma_i^2},

           (F_\\times/\\sigma) \\cdot (F_\\times/\\sigma) = \\sum_i \\frac{{F_\\times}_i^2}{\\sigma_i^2},

           (F_+/\\sigma) \\cdot (F_{\\times}/\\sigma) = \\sum_i \\frac{{F_+}_i{F_\\times}_i}{\\sigma_i^2},

           (d/\\sigma) \\cdot (F_+/\\sigma) = \\sum_i \\frac{d_i{F_+}_i}{\\sigma_i^2},

           (d/\\sigma) \\cdot (F_\\times/\\sigma) = \\sum_i \\frac{d_i{F_\\times}_i}{\\sigma_i^2},

        For non-GR signals, also involving the vector and scalar modes, there
        are similar products.
        """

        self.products = []
        self._cached_data = []
        self._noise_log_likelihood = -np.inf
        self._logl_norm = 0.0

        for didx, (data, model) in enumerate(zip(self.data, self.models)):
            is_nongr = (
                self._dataset_nongr[didx]
                if hasattr(self, "_dataset_nongr")
                else (self.nonGR or bool(model._check_nonGR(data.par)))
            )
            prods = {}
            self.products.append(prods)

            knames = (
                ["d", "Tp", "Tc", "Vx", "Vy", "Sb", "Sl"]
                if is_nongr
                else ["d", "Tp", "Tc"]
            )
            for i, a in enumerate(knames):
                for b in knames[::-1][: len(knames) - i]:
                    kname = a + "dot" + b
                    dtype = np.complex128 if ("d" in (a, b) and a != b) else np.float64
                    prods[kname] = np.zeros(data.num_chunks, dtype=dtype)

            t0 = float(model.resp.t0)
            ftimes = np.arange(0.0, lal.DAYSID_SI, lal.DAYSID_SI / model.resp.ntimebins)

            d_arr = np.ascontiguousarray(data.data, dtype=np.complex128)
            cps = np.ascontiguousarray(data.change_point_indices, dtype=np.intp)
            chls = np.ascontiguousarray(data.chunk_lengths, dtype=np.intp)
            stds_arr = np.ascontiguousarray(data.stds, dtype=np.float64)
            times_arr = data.times.value

            for i, (cpidx, cplen) in enumerate(zip(cps, chls)):
                stdstrue = stds_arr[cpidx : cpidx + cplen]
                stds = stdstrue if self._is_gaussian else 1.0
                inttimes = times_arr[cpidx : cpidx + cplen] - t0

                rs = {
                    "d": d_arr[cpidx : cpidx + cplen],
                    "Tp": np.interp(
                        inttimes, ftimes, model.resp.fplus.data, period=lal.DAYSID_SI
                    ),
                    "Tc": np.interp(
                        inttimes, ftimes, model.resp.fcross.data, period=lal.DAYSID_SI
                    ),
                }
                if is_nongr:
                    rs["Vx"] = np.interp(
                        inttimes, ftimes, model.resp.fx.data, period=lal.DAYSID_SI
                    )
                    rs["Vy"] = np.interp(
                        inttimes, ftimes, model.resp.fy.data, period=lal.DAYSID_SI
                    )
                    rs["Sb"] = np.interp(
                        inttimes, ftimes, model.resp.fb.data, period=lal.DAYSID_SI
                    )
                    rs["Sl"] = np.interp(
                        inttimes, ftimes, model.resp.fl.data, period=lal.DAYSID_SI
                    )

                for j, a in enumerate(knames):
                    ra = rs[a] / stds
                    for b in knames[::-1][: len(knames) - j]:
                        kname = a + "dot" + b
                        rb = rs[b] / stds
                        if kname == "ddotd":
                            prods[kname][i] = np.vdot(ra, rb).real
                        else:
                            prods[kname][i] = np.dot(ra, rb)

                # Accumulate constant log-likelihood normalisation
                if self._is_gaussian:
                    self._logl_norm -= int(cplen) * math.log(
                        lal.TWOPI * (float(stdstrue[0]) ** 2)
                    )
                else:
                    self._logl_norm += (
                        float(gammaln(int(cplen))) - lal.LN2 - int(cplen) * lal.LNPI
                    )

            inv_vars = (
                np.ascontiguousarray(1.0 / data.vars, dtype=np.float64)
                if self._is_gaussian
                else np.empty(0, dtype=np.float64)
            )
            self._cached_data.append(
                (
                    d_arr,
                    data.num_chunks,
                    cps,
                    chls,
                    stds_arr,
                    inv_vars,
                    prods["ddotd"],
                    data.freq_factor,
                )
            )

        if hasattr(self, "_amp_groups"):
            self._pack_amp_group_products()

    def _pack_amp_group_products(self):
        modes = ("Tp", "Tc", "Vx", "Vy", "Sb", "Sl")
        fast_tuples = []

        for group in self._amp_groups:
            blocks = []
            is_nongr = group["is_nongr"]
            ncols = 35 if is_nongr else 9

            for didx in group["dataset_indices"]:
                prods = self.products[didx]
                chls = self._cached_data[didx][3]
                n_chunks = len(chls)
                blk = np.empty((n_chunks, ncols), dtype=np.float64)
                blk[:, 0] = chls
                blk[:, 1] = prods["ddotd"]

                if not is_nongr:
                    blk[:, 2] = prods["TpdotTp"]
                    blk[:, 3] = prods["TcdotTc"]
                    blk[:, 4] = 2.0 * prods["TpdotTc"]
                    blk[:, 5] = 2.0 * prods["ddotTp"].real
                    blk[:, 6] = 2.0 * prods["ddotTp"].imag
                    blk[:, 7] = 2.0 * prods["ddotTc"].real
                    blk[:, 8] = 2.0 * prods["ddotTc"].imag
                else:
                    for a in range(6):
                        blk[:, 2 + a] = prods[f"{modes[a]}dot{modes[a]}"]
                    col = 8
                    for a in range(6):
                        for b in range(a + 1, 6):
                            blk[:, col] = 2.0 * prods[f"{modes[a]}dot{modes[b]}"]
                            col += 1
                    for a in range(6):
                        dp = prods[f"ddot{modes[a]}"]
                        blk[:, 23 + 2 * a] = 2.0 * dp.real
                        blk[:, 23 + 2 * a + 1] = 2.0 * dp.imag

                blocks.append(blk)

            mat = np.ascontiguousarray(np.vstack(blocks), dtype=np.float64)
            if self._is_gaussian:
                # Gaussian chi-squared is linear in dot products -> collapse to 1 row
                mat = np.ascontiguousarray(
                    mat.sum(axis=0, keepdims=True), dtype=np.float64
                )

            group["packed_prods"] = mat
            if group["can_fast_gr"]:
                fast_tuples.append(
                    (group["base_arr"], group["mode"], group["use_cosiota"], mat)
                )

        self._fast_gr_groups = tuple(fast_tuples)

    def log_likelihood(self, parameters: dict = None):
        """
        The log-likelihood function.

        Parameters
        ----------
        parameters: dict
            A dictionary of the model parameters for which the likelihood should be
            calculated. For bilby versions prior to 2.7.0, the parameters should be
            directly set using the `parameters` attribute and this argument can be
            `None`, but for later versions the parameters should always be passed
            directly.
        """

        loglikelihood = 0.0  # the log likelihood value

        if not BILBY_OLD_LIKELIHOOD_BEHAVIOUR and parameters is None:
            raise ValueError(
                "Parameters must be supplied to the log_likelihood function"
            )
        elif BILBY_OLD_LIKELIHOOD_BEHAVIOUR:
            parameters = self.parameters

        # Fast single-call Cython path for standard GR amplitude-only searches
        if not self.include_phase and not self.roq:
            if self._all_fast_gr:
                return fast_gr_log_likelihood(
                    parameters,
                    self._fast_gr_groups,
                    self._fast_gr_pnames,
                    self._fast_gr_pslots,
                    self._fast_gr_pscales,
                    self._is_gaussian,
                    self._logl_norm,
                    Q22_TO_H0_FACTOR,
                )

            # Fallback amplitude-only path (non-GR, triaxial I21/I31, or aliases)
            converted = self._convert_parameters(parameters)
            loglikelihood = self._logl_norm
            for group in self._amp_groups:
                rep_idx = group["rep_idx"]
                par = self._update_par(rep_idx, parameters, converted)
                m = self.models[rep_idx].model(
                    par,
                    outputampcoeffs=True,
                    freqfactor=group["freq_factor"],
                    nonGR=group["is_nongr"],
                )
                m_c = np.ascontiguousarray(m, dtype=np.complex128)
                loglikelihood += amp_only_log_likelihood(
                    m_c,
                    group["packed_prods"],
                    self._is_gaussian,
                    int(group["is_nongr"]),
                )
            return loglikelihood

        # Phase-varying or ROQ path
        converted = self._convert_parameters(parameters)
        loglikelihood = self._logl_norm

        for didx, (data, model) in enumerate(zip(self._cached_data, self.models)):
            d_arr, n_chunks, cps, chls, stds_arr, inv_vars, ddotd, freq_factor = data
            is_nongr = self._dataset_nongr[didx]
            par = self._update_par(didx, parameters, converted)
            m = model.model(
                par,
                outputampcoeffs=False,
                updateSSB=self.update_ssb,
                updateBSB=self.include_binary,
                updateglphase=self.include_glitch,
                freqfactor=freq_factor,
                nonGR=is_nongr,
            )

            if not self.roq:
                m_c = np.ascontiguousarray(m, dtype=np.complex128)
                loglikelihood += phase_log_likelihood(
                    d_arr, m_c, cps, chls, ddotd, inv_vars, self._is_gaussian
                )
            else:
                for i, (cpidx, cplen) in enumerate(zip(cps, chls)):
                    var0 = (stds_arr[cpidx] ** 2) if self._is_gaussian else 1.0

                    m2nodes = self._roq_all_model2_node_indices[didx][i]
                    m2 = (m[m2nodes] * np.conj(m[m2nodes])).real
                    summodel = (
                        np.vdot(
                            lu_solve(self._roq_all_B2mat_lu[didx][i], m2),
                            self._roq_all_Bvec[didx][i],
                        ).real
                        / var0
                    )

                    mr = m[self._roq_all_real_node_indices[didx][i]].real
                    mi = m[self._roq_all_imag_node_indices[didx][i]].imag
                    sumdatamodel = (
                        np.vdot(
                            lu_solve(self._roq_all_Bmat_lu_real[didx][i], mr),
                            self._roq_all_Dvec_real[didx][i],
                        ).real
                        + np.vdot(
                            lu_solve(self._roq_all_Bmat_lu_imag[didx][i], mi),
                            self._roq_all_Dvec_imag[didx][i],
                        ).real
                    ) / var0

                    chisquare = ddotd[i] - 2.0 * sumdatamodel + summodel
                    if self._is_gaussian:
                        loglikelihood -= 0.5 * chisquare
                    else:
                        loglikelihood -= cplen * math.log(chisquare)

        return loglikelihood

    def noise_log_likelihood(self):
        """
        The log-likelihood for the data being consistent with the noise model,
        i.e., when the signal is zero. See Equations 14 and 15 of [1]_.

        Returns
        -------
        float:
            The noise-only log-likelihood
        """

        if np.isfinite(self._noise_log_likelihood):
            return self._noise_log_likelihood

        logl = self._logl_norm
        for data in self._cached_data:
            _, _, _, chls, _, _, ddotd, _ = data
            if self._is_gaussian:
                logl -= 0.5 * float(np.sum(ddotd))
            else:
                logl -= float(np.dot(chls, np.log(ddotd)))

        self._noise_log_likelihood = logl
        return self._noise_log_likelihood

    def _convert_parameters(self, parameters):
        """
        Helper function to convert parameters.
        """

        converted = {}
        for pname, uname, _, _, _, conv, scale, _ in self._param_specs:
            if pname not in parameters:
                continue
            pval = parameters[pname]
            if conv == "scale":
                converted[uname] = float(pval) * scale
            elif conv == "epoch":
                converted[uname] = Time(pval, format="mjd", scale="tt").gps
            else:
                converted[uname] = float(pval)
        return converted

    def _update_par(self, idx, parameters, converted):
        """
        Helper function to update par values.
        """

        par = self.basepars[idx]
        last_vals = self._last_par_vals[idx]
        for pname, uname, is_vec, vname, vpos, _, _, is_alias in self._param_specs:
            if pname not in parameters:
                continue
            val = converted[uname]
            if is_vec:
                vec = np.array(par[vname])
                if vpos + 1 > len(vec):
                    vec = np.pad(vec, (0, vpos + 1 - len(vec)))
                vec[vpos] = val
                par[vname] = vec
            elif is_alias:
                par[uname] = val
                last_vals.pop(get_real_param_from_alias(uname), None)
            else:
                if last_vals.get(uname) != val:
                    par[uname] = val
                    last_vals[uname] = val
        return par

    @staticmethod
    def _is_vector_param(name):
        """
        Check if a parameter is a vector parameter.
        """

        # check for integers in name
        intvals = re.findall(_INT_RE, name)
        if len(intvals) == 0:
            return False

        # strip out any underscores from name and remove trailing index
        noscores = re.sub(_UNDERSCORE_RE, "", name)[: -len(intvals[-1])]

        if noscores in TargetedPulsarLikelihood.VECTOR_PARAMS:
            return True
        else:
            return False

    @staticmethod
    def _vector_param_name_index(name):
        """
        Get the vector parameter name (stripped of the position)
        """

        intvals = re.findall(_INT_RE, name)
        intval = int(intvals[-1])

        # strip out any underscores from name and remove trailing index
        noscores = re.sub(_UNDERSCORE_RE, "", name)[: -len(intvals[-1])]

        # glitch values start from 1 so subtract 1 from pos
        if name[:2] == "GL":
            intval -= 1

        return (noscores, intval)

    @staticmethod
    def _parse_vector_param(par, name, value):
        """
        Set a vector parameter with the given single value at the place
        specified in the `name`. If the current vector parameter isn't
        long enough for the given place value it will be zero padded to
        the required length.
        """

        vname, vpos = TargetedPulsarLikelihood._vector_param_name_index(name)
        vec = np.array(par[vname])

        if vpos + 1 > len(vec):
            # pad with zeros to required length if necessary
            vec = np.pad(vec, (0, vpos + 1 - len(vec)))

        vec[vpos] = value

        return vec
