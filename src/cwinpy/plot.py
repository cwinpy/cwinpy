from pathlib import Path

import corner
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from astropy.time import Time
from bilby.core.grid import Grid
from bilby.core.result import Result, read_in_result
from gwpy.plot.colors import GW_OBSERVATORY_COLORS
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon, Rectangle
from matplotlib.ticker import ScalarFormatter
from scipy.stats import gaussian_kde

from .parfile import EPOCHPARS, TEMPOUNITS, PulsarParameters
from .utils import lalinference_to_bilby_result

#: default colour cycle for non-detector result labels
DEFAULT_COLORS = sns.color_palette("deep").as_hex()

#: dictionary of common parameters and equivalent LaTeX format strings
LATEX_LABELS = {
    "h0": r"$h_0$",
    "c21": r"$C_{21}$",
    "c22": r"$C_{22}$",
    "cosiota": r"$\cos{\iota}$",
    "siniota": r"$\sin{\iota}$",
    "iota": r"$\iota$ (rad)",
    "psi": r"$\psi$ (rad)",
    "phi0": r"$\phi_0$ (rad)",
    "phi21": r"$\Phi_{21}$ (rad)",
    "phi22": r"$\Phi_{22}$ (rad)",
    "q22": r"$Q_{22}$ ($\rm{kg}\,\rm{m}^2$)",
    "hplus": r"$h_+^{\rm{t}}$",
    "hcross": r"$h_{\times}^{\rm{t}}$",
    "hvectorx": r"$h_x^{\rm{v}}$",
    "hvectory": r"$h_y^{\rm{v}}$",
    "hscalarl": r"$h_l^{\rm{s}}$",
    "hscalarb": r"$h_b^{\rm{s}}$",
    "phi0tensor": r"$\phi_0^{\rm{t}}$ (rad)",
    "phi0vector": r"$\phi_0^{\rm{v}}$ (rad)",
    "phi0scalar": r"$\phi_0^{\rm{s}}$ (rad)",
    "psitensor": r"$\psi^{\rm{t}}$ (rad)",
    "psivector": r"$\psi^{\rm{v}}$ (rad)",
    "psiscalar": r"$\psi^{\rm{s}}$ (rad)",
    "glph_1": r"$\phi^{\rm gl}_1$",
    "glph_2": r"$\phi^{\rm gl}_2$",
    "glph_3": r"$\phi^{\rm gl}_3$",
    "transienttau": r"$\tau_{\rm{trans}}$",
    "transientstarttime": r"$T_0^{\rm{trans}}$",
    "f0": r"$f$ (Hz)",
    "f1": r"$\dot{f}$ (Hz/s)",
    "f2": r"$\ddot{f}$ (Hz/s$^2$)",
}

#: dictionary of default parameter bounds
DEFAULT_BOUNDS = {
    "h0": {"low": 0.0},
    "c21": {"low": 0.0},
    "c22": {"low": 0.0},
    "cosiota": {"low": -1.0, "high": 1.0},
    "siniota": {"low": 0.0, "high": 1.0},
    "psi": {"low": 0.0, "high": np.pi / 2},
    "iota": {"low": 0.0, "high": np.pi, "method": "Transform"},
    "phi0": {"low": 0.0, "high": np.pi},
    "phi21": {"low": 0.0, "high": 2 * np.pi},
    "phi22": {"low": 0.0, "high": 2 * np.pi},
    "q22": {"low": 0.0},
    "hplus": {"low": 0.0},
    "hcross": {"low": 0.0},
    "hvectorx": {"low": 0.0},
    "hvectory": {"low": 0.0},
    "hscalarl": {"low": 0.0},
    "hscalarb": {"low": 0.0},
    "phi0tensor": {"low": 0.0, "high": 2 * np.pi},
    "phi0vector": {"low": 0.0, "high": 2 * np.pi},
    "phi0scalar": {"low": 0.0, "high": 2 * np.pi},
    "psitensor": {"low": 0.0, "high": 2 * np.pi},
    "psivector": {"low": 0.0, "high": 2 * np.pi},
    "psiscalar": {"low": 0.0, "high": 2 * np.pi},
}

#: dictionary mapping colors to color map names
COLOR_MAP = {
    "b": "Blues",
    "r": "Reds",
    "g": "Greens",
    "k": "Greys",
    "m": "Purples",
    "c": "BuGn",
    "#222222": "Greys",
    "#ffb200": "YlOrBr",
    "#ee0000": "Reds",
    "#b0dd8b": "YlGn",
    "#4ba6ff": "Blues",
    "#9b59b6": "PuRd",
    "#4c72b0": "Blues",
    "#dd8452": "Oranges",
    "#55a868": "Greens",
    "#c44e52": "Reds",
    "#8172b3": "Purples",
    "#937860": "YlOrBr",
    "#da8bc3": "PuRd",
    "#8c8c8c": "Greys",
    "#ccb974": "YlOrBr",
    "#64b5cd": "BuGn",
}

#: list of allowed 1d plot types
ONED_PLOT_TYPES = ["hist", "kde"]

#: list of allowed 2d plot types
TWOD_PLOT_TYPES = ["contour", "triangle", "reverse_triangle", "corner"]

#: list of allowed nd plot types
MULTID_PLOT_TYPES = ["corner"]


def _make_closeable(fig):
    """
    Attach a convenience close() method to a Matplotlib Figure if absent.
    """

    if not hasattr(fig, "close"):
        fig.close = lambda: plt.close(fig)
    return fig


class _LaTeXScalarFormatter(ScalarFormatter):
    """
    ScalarFormatter that renders tick numbers and scientific offsets using
    Computer Modern LaTeX mathtext without requiring an external TeX install.
    """

    def __init__(self, useOffset=True, useLocale=None):
        super().__init__(useOffset=useOffset, useMathText=True, useLocale=useLocale)

    def __call__(self, x, pos=None):
        s = super().__call__(x, pos=pos)
        if not s:
            return s
        s = s.replace(r"\mathdefault", "")
        if not (s.startswith("$") and s.endswith("$")):
            s = f"${s}$"
        return s

    def get_offset(self):
        s = super().get_offset()
        return s.replace(r"\mathdefault", "") if s else s


def _apply_latex_math_styling(fig):
    """
    Configure Computer Modern LaTeX math styling for math labels and numeric
    axis tick labels on ``fig``.
    """

    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["axes.formatter.use_mathtext"] = True

    if fig is None:
        return

    for ax in fig.axes:
        if not ax.get_visible() or not getattr(ax, "axison", True):
            continue
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, ScalarFormatter) and not isinstance(
                fmt, _LaTeXScalarFormatter
            ):
                new_fmt = _LaTeXScalarFormatter(
                    useOffset=fmt.get_useOffset(),
                    useLocale=fmt.get_useLocale(),
                )
                if hasattr(fmt, "_scientific"):
                    new_fmt._scientific = fmt._scientific
                if hasattr(fmt, "_powerlimits"):
                    new_fmt._powerlimits = fmt._powerlimits
                axis.set_major_formatter(new_fmt)


def _alpha_cmap(color, cmap_name=None, max_alpha=0.85):
    """
    Build a colormap whose opacity ramps smoothly from transparent at zero
    density to ``max_alpha`` at peak density.
    """

    n = 256
    if cmap_name is None and isinstance(color, str) and color in COLOR_MAP:
        cmap_name = COLOR_MAP[color]

    if cmap_name is not None:
        base = plt.get_cmap(cmap_name)
        rgba = base(np.linspace(0.0, 1.0, n))
    else:
        r, g, b, _ = to_rgba(color)
        rgba = np.ones((n, 4), dtype=float)
        rgba[:, 0] = np.linspace(1.0, r, n)
        rgba[:, 1] = np.linspace(1.0, g, n)
        rgba[:, 2] = np.linspace(1.0, b, n)

    rgba[:, 3] = np.linspace(0.0, max_alpha, n)
    rgba[0, 3] = 0.0
    return ListedColormap(rgba)


class Bounded1DKDE(gaussian_kde):
    """
    One-dimensional Gaussian KDE supporting hard lower and/or upper bounds
    using boundary reflection or a logit/logarithmic coordinate transform.

    Parameters
    ----------
    pts: array_like
        1D array of sample points.
    xlow: float, optional
        Lower bound of the parameter domain.
    xhigh: float, optional
        Upper bound of the parameter domain.
    method: str, optional
        Boundary handling method: ``"Reflection"`` (default) or ``"Transform"``.
    bw_method: str, scalar, or callable, optional
        Bandwidth estimation method passed to :class:`scipy.stats.gaussian_kde`.
    weights: array_like, optional
        Optional sample weights passed to :class:`scipy.stats.gaussian_kde`.
    """

    def __init__(
        self,
        pts,
        xlow=None,
        xhigh=None,
        method="Reflection",
        bw_method=None,
        weights=None,
    ):
        pts = np.atleast_1d(np.asarray(pts, dtype=float)).ravel()
        self.xlow = float(xlow) if xlow is not None and np.isfinite(xlow) else None
        self.xhigh = float(xhigh) if xhigh is not None and np.isfinite(xhigh) else None

        if not isinstance(method, str) or method.lower() not in (
            "reflection",
            "transform",
        ):
            raise ValueError(f"Unknown bounded KDE method '{method}'")
        self.method = method.lower()

        if self.method == "transform" and (
            self.xlow is not None or self.xhigh is not None
        ):
            if self.xlow is not None and self.xhigh is not None:
                # map bounded interval (xlow, xhigh) to (-inf, inf) via logit
                span = self.xhigh - self.xlow
                u = np.clip((pts - self.xlow) / span, 1e-12, 1.0 - 1e-12)
                y = np.log(u / (1.0 - u))
            elif self.xlow is not None:
                # map (xlow, inf) to (-inf, inf) via log
                y = np.log(np.maximum(pts - self.xlow, 1e-300))
            else:
                # map (-inf, xhigh) to (-inf, inf) via log
                y = np.log(np.maximum(self.xhigh - pts, 1e-300))
            super().__init__(y, bw_method=bw_method, weights=weights)
        else:
            super().__init__(pts, bw_method=bw_method, weights=weights)

    def evaluate(self, pts):
        x_arr = np.atleast_1d(np.asarray(pts, dtype=float))
        orig_shape = x_arr.shape
        xf = x_arr.ravel()

        if self.method == "transform" and (
            self.xlow is not None or self.xhigh is not None
        ):
            pdf = np.zeros_like(xf, dtype=float)
            if self.xlow is not None and self.xhigh is not None:
                span = self.xhigh - self.xlow
                inside = (xf > self.xlow) & (xf < self.xhigh)
                if np.any(inside):
                    u = (xf[inside] - self.xlow) / span
                    y = np.log(u / (1.0 - u))
                    pdf[inside] = super().evaluate(y) / (span * u * (1.0 - u))
            elif self.xlow is not None:
                inside = xf > self.xlow
                if np.any(inside):
                    dx = xf[inside] - self.xlow
                    pdf[inside] = super().evaluate(np.log(dx)) / dx
            else:
                inside = xf < self.xhigh
                if np.any(inside):
                    dx = self.xhigh - xf[inside]
                    pdf[inside] = super().evaluate(np.log(dx)) / dx
            return pdf.reshape(orig_shape)

        # evaluate standard KDE plus any reflected boundary images
        pdf = super().evaluate(xf)
        if self.xlow is not None:
            pdf = pdf + super().evaluate(2.0 * self.xlow - xf)
        if self.xhigh is not None:
            pdf = pdf + super().evaluate(2.0 * self.xhigh - xf)

        if self.xlow is not None:
            pdf = np.where(xf >= self.xlow, pdf, 0.0)
        if self.xhigh is not None:
            pdf = np.where(xf <= self.xhigh, pdf, 0.0)

        return pdf.reshape(orig_shape)

    __call__ = evaluate


class Bounded2DKDE(gaussian_kde):
    """
    Two-dimensional Gaussian KDE supporting rectangular parameter bounds via
    boundary reflection.

    Parameters
    ----------
    pts: array_like
        Array of shape ``(2, N)`` (or ``(N, 2)``) containing 2D samples.
    xlow, xhigh, ylow, yhigh: float, optional
        Lower and upper bounds along the x and y axes.
    bw_method: str, scalar, or callable, optional
        Bandwidth estimation method passed to :class:`scipy.stats.gaussian_kde`.
    weights: array_like, optional
        Optional sample weights passed to :class:`scipy.stats.gaussian_kde`.
    """

    def __init__(
        self,
        pts,
        xlow=None,
        xhigh=None,
        ylow=None,
        yhigh=None,
        bw_method=None,
        weights=None,
    ):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim != 2:
            raise ValueError("pts must be a 2D array")
        if pts.shape[0] != 2 and pts.shape[1] == 2:
            pts = pts.T

        self.xlow = float(xlow) if xlow is not None and np.isfinite(xlow) else None
        self.xhigh = float(xhigh) if xhigh is not None and np.isfinite(xhigh) else None
        self.ylow = float(ylow) if ylow is not None and np.isfinite(ylow) else None
        self.yhigh = float(yhigh) if yhigh is not None and np.isfinite(yhigh) else None

        super().__init__(pts, bw_method=bw_method, weights=weights)

        # determine which boundaries lie within 6 bandwidths of the samples
        hx = float(np.sqrt(self.covariance[0, 0]))
        hy = float(np.sqrt(self.covariance[1, 1]))
        xmin, xmax = float(np.min(pts[0])), float(np.max(pts[0]))
        ymin, ymax = float(np.min(pts[1])), float(np.max(pts[1]))

        self._refl_xlow = self.xlow is not None and (xmin - self.xlow) <= 6.0 * hx
        self._refl_xhigh = self.xhigh is not None and (self.xhigh - xmax) <= 6.0 * hx
        self._refl_ylow = self.ylow is not None and (ymin - self.ylow) <= 6.0 * hy
        self._refl_yhigh = self.yhigh is not None and (self.yhigh - ymax) <= 6.0 * hy

    def evaluate(self, pts):
        pts = np.asarray(pts, dtype=float)
        if pts.ndim == 1:
            pts = pts[:, None]
        elif pts.shape[0] != 2 and pts.shape[1] == 2:
            pts = pts.T

        px, py = pts[0], pts[1]
        in_bounds = np.ones(px.shape, dtype=bool)
        if self.xlow is not None:
            in_bounds &= px >= self.xlow
        if self.xhigh is not None:
            in_bounds &= px <= self.xhigh
        if self.ylow is not None:
            in_bounds &= py >= self.ylow
        if self.yhigh is not None:
            in_bounds &= py <= self.yhigh

        pdf = np.zeros(px.shape, dtype=float)
        if not np.any(in_bounds):
            return pdf

        px_in = px[in_bounds]
        py_in = py[in_bounds]

        xs = [px_in]
        if self._refl_xlow:
            xs.append(2.0 * self.xlow - px_in)
        if self._refl_xhigh:
            xs.append(2.0 * self.xhigh - px_in)

        ys = [py_in]
        if self._refl_ylow:
            ys.append(2.0 * self.ylow - py_in)
        if self._refl_yhigh:
            ys.append(2.0 * self.yhigh - py_in)

        val = np.zeros(px_in.shape, dtype=float)
        for rx in xs:
            for ry in ys:
                val += super().evaluate(np.vstack((rx, ry)))

        pdf[in_bounds] = val
        return pdf

    __call__ = evaluate


def _weighted_credible_interval(values, weights, quantiles):
    """
    Compute weighted quantiles (in [0, 1]) for a 1D grid of values and weights.
    """

    x = np.asarray(values, dtype=float).ravel()
    w = np.asarray(weights, dtype=float).ravel()
    q = np.atleast_1d(np.asarray(quantiles, dtype=float))

    order = np.argsort(x)
    x = x[order]
    w = np.maximum(w[order], 0.0)

    total = float(np.sum(w))
    if total <= 0.0:
        return [float(v) for v in np.quantile(x, q)]

    # use midpoint cumulative weights so endpoints span (0, 1) smoothly
    cdf = (np.cumsum(w) - 0.5 * w) / total
    res = np.interp(q, cdf, x)
    return [float(v) for v in res]


def _credible_contour_levels(density, levels):
    """
    Convert target credible probability fractions (e.g. ``[0.9]``) into
    strictly increasing 2D density thresholds for ``matplotlib.axes.Axes.contour``.
    """

    flat = np.sort(np.asarray(density, dtype=float).ravel())[::-1]
    total = float(np.sum(flat))
    if total <= 0.0 or not np.isfinite(total):
        return []

    cdf = np.cumsum(flat) / total
    probs = [lv / 100.0 if lv > 1.0 else float(lv) for lv in levels]
    raw = [float(np.interp(p, cdf, flat)) for p in probs if 0.0 < p < 1.0]
    unique_sorted = sorted(set(v for v in raw if 0.0 < v < flat[0]))
    return unique_sorted


class Plot:
    def __init__(
        self,
        results,
        parameters=None,
        plottype="corner",
        latex_labels=None,
        kde=False,
        pulsar=None,
        untrig=None,
        include_log_likelihood=False,
        include_log_prior=False,
    ):
        """
        A class to plot individual or joint posterior distributions using a
        variety of plotting functions.

        .. note::

           In the case of a "corner" plot, the :class:`~bilby.core.grid.Grid`
           results can only be plotted together with samples from a
           :class:`~bilby.core.result.Result` object. If plotting
           :class:`~bilby.core.grid.Grid` results on their own, only single or
           pairs of parameters can be specified.

        Parameters
        ----------
        results: str, dict
            Pass the results to be plotted. This can either be in the form of
            a string giving the path to the results file(s), or directly
            passing bilby :class:`~bilby.core.result.Result` or
            :class:`~bilby.core.grid.Grid` objects. If passing a dictionary,
            the values can be file paths, :class:`~bilby.core.result.Result` or
            :class:`~bilby.core.grid.Grid` objects, while the keys may be, for
            example, detector names if wanting to overplot parameters estimated
            for different detectors. The keys will be used a legend labels for
            the plots.
        parameters: list, str
            A list of the parameters that you want to plot. If requesting a
            single parameter this can be a string with the parameter name. If
            this value is ``None`` (the default) then all parameters (except
            the log likelihood and log prior) will be plotted.
        plottype: str
            The type of plot to produce. For 1d plots, this can be: "hist" -
            produce a histogram of the posterior or "kde" - produce a KDE plot of
            the posterior. For 2d plots, this can be: "contour", "triangle",
            "reverse_triangle", or "corner". For higher dimensional plots
            only "corner" can be used.
        latex_labels: dict
            A dictionary of LaTeX labels to be used for axes for the given
            parameters.
        kde: bool
            If plotting a histogram using ``"hist"``, set this to True to also
            plot the KDE. Use the ``"kde"`` `plottype` to only plot the KDE.
        pulsar: str, PulsarParameters
            A Tempo(2)-style pulsar parameter file containing the source
            parameters. If the requested `parameters` are in the parameter
            file, e.g., for a simulated signal, then if supplied these will be
            plotted with the posteriors.
        untrig: str, list
            A string, or list, of parameters that are defined as the
            trigonometric function of another parameters. If given in the list
            then those parameters will be inverted, e.g., if ``"cosiota"`` is
            present it will be changed to be "iota". This only works for result
            samples and not grid values. Default is None.
        include_log_likelihood: bool
            If ``parameters`` are not specified, and you want to include the
            log likelihood in the plot then set this flag to True. Default is
            False.
        include_log_prior: bool
            If ``parameters`` are not specified, and you want to include the
            log prior in the plot then set this flag to True. Default is
            False.
        """

        self.include_log_likelihood = include_log_likelihood
        self.include_log_prior = include_log_prior
        self.untrig = untrig
        self.results = results
        self.parameters = parameters
        self.plottype = plottype
        self.latex_labels = latex_labels
        self.kde = kde
        self.pulsar = pulsar

    @property
    def results(self):
        """
        A dictionary of results objects, where these can be either a
        :class:`~bilby.core.result.Result` or :class:`~bilby.core.grid.Grid`
        object. If a single result is present it will be stored in a dictionary
        with the default key ``"result"``.
        """

        return self._results

    @results.setter
    def results(self, results):
        self._results = {}

        if isinstance(results, dict):
            for key, value in results.items():
                if isinstance(value, (Grid, Result, str, Path)):
                    self._results[key] = Plot._parse_result(value)
                else:
                    raise TypeError(f"result in '{key}' is not the correct type")
        elif isinstance(results, (Grid, Result, str, Path)):
            self._results["result"] = Plot._parse_result(results)
        else:
            raise TypeError("results is not the correct type")

        # invert trigonometric parameters if given
        if isinstance(self.untrig, (str, list)):
            untrig = (
                [self.untrig] if isinstance(self.untrig, str) else list(self.untrig)
            )
            for key in self._results:
                if isinstance(self._results[key], Result):
                    for p in untrig:
                        if p in self._results[key].posterior.columns.values:
                            if p[0:3] == "cos":
                                tf = np.arccos
                            elif p[0:3] == "sin":
                                tf = np.arcsin

                            self._results[key].posterior[p[3:]] = tf(
                                self._results[key].posterior[p]
                            )
                            self._results[key].posterior.drop(columns=p, inplace=True)
                elif isinstance(self._results[key], Grid):
                    raise TypeError("Cannot invert trigonometric parameter in Grid")

        # store the available parameters for each result object
        self._results_parameters = {}
        for key in self._results:
            if isinstance(self._results[key], Grid):
                self._results_parameters[key] = sorted(self._results[key].priors.keys())
            else:
                self._results_parameters[key] = sorted(
                    self._results[key].posterior.columns.values
                )

            if (
                not self.include_log_likelihood
                and "log_likelihood" in self._results_parameters[key]
            ):
                self._results_parameters[key].remove("log_likelihood")

            if (
                not self.include_log_prior
                and "log_prior" in self._results_parameters[key]
            ):
                self._results_parameters[key].remove("log_prior")

    @staticmethod
    def _parse_result(result):
        # try reading as a bilby Result, bilby Grid, or LALInference file
        if isinstance(result, (Grid, Result)):
            return result

        success = False
        for iofunc in [read_in_result, Grid.read, lalinference_to_bilby_result]:
            try:
                res = iofunc(result)
                success = True
                break
            except Exception:
                pass

        if not success:
            raise IOError(f"result file '{result}' is not a recognised format")

        return res

    @property
    def parameters(self):
        """
        The list of parameters to be plotted.
        """

        return self._parameters

    @parameters.setter
    def parameters(self, parameters):
        # if None then plot all parameters in the results files
        if parameters is None:
            checkparams = list(self._results_parameters.values())[0]

            for params in self._results_parameters.values():
                if params != checkparams:
                    raise ValueError(
                        "results have inconsistent parameters, so all parameters cannot be plotted together"
                    )
        else:
            if isinstance(parameters, (str, list)):
                checkparams = (
                    [parameters] if isinstance(parameters, str) else list(parameters)
                )
            else:
                raise TypeError("parameters must be a string or list")

            checkparams = [param.lower() for param in checkparams]

            # check that requested parameters are available for all results
            for params in self._results_parameters.values():
                intersection = set(params) & set(checkparams)
                if intersection != set(checkparams):
                    badparams = list(intersection ^ set(checkparams))
                    raise ValueError(
                        f"Parameters '{badparams}' are not available in the results"
                    )

        self._parameters = checkparams
        self._num_parameters = len(checkparams)

    @property
    def plottype(self):
        """
        The plotting function type being used.
        """

        return self._plottype

    @plottype.setter
    def plottype(self, plottype):
        self._plottype = plottype
        if self._num_parameters == 1:
            if plottype not in ONED_PLOT_TYPES:
                raise TypeError(
                    f"Plot type '{plottype}' is not allowed for one parameter"
                )
        elif self._num_parameters == 2:
            if plottype not in TWOD_PLOT_TYPES:
                raise TypeError(
                    f"Plot type '{plottype}' is not allowed for two parameters"
                )
        else:
            if plottype not in MULTID_PLOT_TYPES:
                raise TypeError(
                    f"Plot type '{plottype}' is not allowed for multiple parameters"
                )

    @property
    def latex_labels(self):
        """
        Dictionary of LaTeX labels for each parameter.
        """

        return self._latex_labels

    @latex_labels.setter
    def latex_labels(self, labels):  # pragma: no cover
        self._latex_labels = {}
        for param in self.parameters:
            try:
                label = labels[param]
            except (TypeError, KeyError):
                if param in LATEX_LABELS:
                    label = LATEX_LABELS[param]
                else:
                    label = param.replace("_", " ")

            self._latex_labels[param] = label

    @property
    def pulsar(self):
        """
        The :class:`~cwinpy.parfile.PulsarParameters` object containing the
        source parameters.
        """

        return self._pulsar

    @pulsar.setter
    def pulsar(self, pulsar):
        if pulsar is None:
            self._pulsar = None
            self._injection_parameters = None
        else:
            try:
                self._pulsar = PulsarParameters(pulsar)
            except ValueError:
                raise IOError(f"Could not parse pulsar parameter file '{pulsar}'")

            untrig = None
            if isinstance(self.untrig, (str, list)):
                untrig = (
                    [self.untrig] if isinstance(self.untrig, str) else list(self.untrig)
                )

            self._injection_parameters = {}
            for param in self.parameters:
                # invert trigonometric parameter value if required
                if untrig is not None:
                    for p in untrig:
                        if param == p[3:] and self._pulsar[param] is None:
                            if p[0:3] == "cos":
                                self._pulsar[param] = np.arccos(self._pulsar[p])
                            elif p[0:3] == "sin":
                                self._pulsar[param] = np.arcsin(self._pulsar[p])
                            break

                # convert parameters if required based on prior information
                self._injection_parameters[param] = self._pulsar[param]
                try:
                    priors = list(self._results.values())[0].priors
                    if param.upper() in TEMPOUNITS.keys():
                        if str(TEMPOUNITS[param.upper()]) == priors[param].unit:
                            if param.upper() in EPOCHPARS:
                                self._injection_parameters[param] = Time(
                                    self._pulsar[param], format="gps", scale="tt"
                                ).mjd
                            else:
                                self._injection_parameters[param] = (
                                    PulsarParameters.convert_to_units(
                                        param, self._pulsar[param]
                                    )
                                    .to(TEMPOUNITS[param.upper()])
                                    .value
                                )
                except ValueError:
                    pass

    @property
    def injection_parameters(self):
        """
        A dictionary of simulated/true source parameters.
        """

        return self._injection_parameters

    @property
    def fig(self):
        """
        The :class:`matplotlib.figure.Figure` object created for the plot.
        """

        if hasattr(self, "_fig"):
            return self._fig
        return None

    @fig.setter
    def fig(self, fig):
        raw_fig = fig[0] if isinstance(fig, tuple) else fig
        self._fig = _make_closeable(raw_fig) if raw_fig is not None else None

    def savefig(self, fname, **kwargs):
        """
        An alias to run :meth:`matplotlib.figure.Figure.savefig` on the produced figure.
        """

        self.fig.savefig(fname, **kwargs)

    # alias savefig to save
    save = savefig

    def _get_param_bounds(self, param):
        """
        Return ``(low, high, method)`` for a parameter, ignoring default bounds
        if samples extend outside them.
        """

        bounds = DEFAULT_BOUNDS.get(param, {})
        outside = self._outside_bounds.get(param, False)
        low = bounds.get("low") if not outside else None
        high = bounds.get("high") if not outside else None
        method = bounds.get("method", "Reflection")
        return low, high, method

    def _get_truth_value(self, param):
        """
        Return the offset-adjusted truth/injection value for ``param``, or ``None``.
        """

        if self.injection_parameters is None:
            return None
        val = self.injection_parameters.get(param)
        if val is None:
            return None
        if param in self.remove_injected_value:
            return 0.0
        return float(val - self.parameter_offsets.get(param, 0.0))

    @staticmethod
    def _eval_1d_kde(samples, low=None, high=None, method="Reflection", **kde_kwargs):
        """
        Evaluate a bounded 1D KDE over a padded grid clamped to parameter bounds.
        """

        ngrid = int(kde_kwargs.get("gridsize", 500))
        bw_method = kde_kwargs.get("bw_method", None)
        smin = float(np.min(samples))
        smax = float(np.max(samples))
        span = smax - smin if smax > smin else 1.0
        pad = 0.1 * span

        xmin = max(low, smin - pad) if low is not None else smin - pad
        xmax = min(high, smax + pad) if high is not None else smax + pad
        x_eval = np.linspace(xmin, xmax, ngrid)

        kde = Bounded1DKDE(
            samples, xlow=low, xhigh=high, method=method, bw_method=bw_method
        )
        return x_eval, kde(x_eval)

    @staticmethod
    def _eval_2d_kde(x, y, xlow=None, xhigh=None, ylow=None, yhigh=None, **kde_kwargs):
        """
        Evaluate a bounded 2D KDE on a regular meshgrid clamped to bounds.
        """

        ngrid = int(kde_kwargs.get("gridsize", 100))
        bw_method = kde_kwargs.get("bw_method", None)

        xmin, xmax = float(np.min(x)), float(np.max(x))
        ymin, ymax = float(np.min(y)), float(np.max(y))
        xpad = 0.1 * (xmax - xmin if xmax > xmin else 1.0)
        ypad = 0.1 * (ymax - ymin if ymax > ymin else 1.0)

        gx0 = max(xlow, xmin - xpad) if xlow is not None else xmin - xpad
        gx1 = min(xhigh, xmax + xpad) if xhigh is not None else xmax + xpad
        gy0 = max(ylow, ymin - ypad) if ylow is not None else ymin - ypad
        gy1 = min(yhigh, ymax + ypad) if yhigh is not None else ymax + ypad

        xg = np.linspace(gx0, gx1, ngrid)
        yg = np.linspace(gy0, gy1, ngrid)
        xm, ym = np.meshgrid(xg, yg, indexing="xy")

        kde = Bounded2DKDE(
            np.vstack((x, y)),
            xlow=xlow,
            xhigh=xhigh,
            ylow=ylow,
            yhigh=yhigh,
            bw_method=bw_method,
        )
        density = kde(np.vstack((xm.ravel(), ym.ravel()))).reshape(xm.shape)
        return xg, yg, density

    def _create_2d_axes(self, figsize=None, constrained_layout=True):
        """
        Create axes layout for 2D ``contour``, ``triangle``, or ``reverse_triangle`` plots.
        """

        layout = "constrained" if constrained_layout else None

        if self.plottype == "contour":
            fig, _ = plt.subplots(figsize=figsize or (8, 6), layout=layout)
            return _make_closeable(fig)

        if self.plottype == "triangle":
            gs_kw = {"width_ratios": [4, 1], "height_ratios": [1, 4]}
            if not constrained_layout:
                gs_kw.update({"wspace": 0.0, "hspace": 0.0})
            fig, axes = plt.subplots(
                2,
                2,
                figsize=figsize or (8, 8),
                gridspec_kw=gs_kw,
                layout=layout,
            )
            _make_closeable(fig)
            if constrained_layout and fig.get_layout_engine() is not None:
                fig.get_layout_engine().set(
                    w_pad=0.02, h_pad=0.02, wspace=0.0, hspace=0.0
                )
            ax_top, ax_blank = axes[0, 0], axes[0, 1]
            ax_2d, ax_right = axes[1, 0], axes[1, 1]
            ax_blank.axis("off")
            ax_top.tick_params(labelbottom=False)
            ax_right.tick_params(labelleft=False)
            return (fig, ax_top, ax_2d, ax_right)

        # reverse_triangle layout: 1D marginals to the left and below the 2D panel
        gs_kw = {"width_ratios": [1, 4], "height_ratios": [4, 1]}
        if not constrained_layout:
            gs_kw.update({"wspace": 0.06, "hspace": 0.06})
        fig, axes = plt.subplots(
            2,
            2,
            figsize=figsize or (8, 8),
            gridspec_kw=gs_kw,
            layout=layout,
        )
        _make_closeable(fig)
        ax_left, ax_2d = axes[0, 0], axes[0, 1]
        ax_blank, ax_bottom = axes[1, 0], axes[1, 1]
        ax_blank.axis("off")

        sns.despine(ax=ax_left, top=True, right=True, bottom=True, left=False)
        ax_left.tick_params(bottom=False, labelbottom=False)

        sns.despine(ax=ax_bottom, top=True, right=True, left=True, bottom=False)
        ax_bottom.tick_params(left=False, labelleft=False)

        sns.despine(ax=ax_2d, top=True, right=True, left=True, bottom=True)
        ax_2d.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)

        return (fig, ax_left, ax_2d, ax_bottom)

    def _draw_2d_truths(self, fig_or_tuple, truth_color="k"):
        """
        Draw simulated/true parameter crosshairs on a 2D contour or triangle figure.
        """

        tx = self._get_truth_value(self.parameters[0])
        ty = self._get_truth_value(self.parameters[1])
        if tx is None and ty is None:
            return

        if self.plottype == "contour":
            ax_2d = fig_or_tuple.gca()
            ax_x = None
            ax_y = None
        elif self.plottype == "triangle":
            _, ax_x, ax_2d, ax_y = fig_or_tuple
        else:
            _, ax_y, ax_2d, ax_x = fig_or_tuple

        if tx is not None:
            ax_2d.axvline(tx, color=truth_color, lw=0.9)
            if ax_x is not None:
                ax_x.axvline(tx, color=truth_color, lw=0.9)
        if ty is not None:
            ax_2d.axhline(ty, color=truth_color, lw=0.9)
            if ax_y is not None:
                ax_y.axhline(ty, color=truth_color, lw=0.9)
        if tx is not None and ty is not None:
            ax_2d.plot(tx, ty, "o", color=truth_color, markersize=6)

    @staticmethod
    def _rescale_marginal_lim(ax, axis="y"):
        """
        Rescale a 1D marginal axis upper density limit to 110% of its artists.
        """

        idx = 1 if axis == "y" else 0
        vmax = 0.0
        for child in ax.get_children():
            if isinstance(child, Polygon):
                xy = child.get_xy()
                if xy.size > 0:
                    vmax = max(vmax, float(np.nanmax(xy[:, idx])))
            elif isinstance(child, Patch) and not isinstance(child, Rectangle):
                verts = child.get_path().vertices
                if verts.size > 0:
                    vmax = max(vmax, float(np.nanmax(verts[:, idx])))
            elif isinstance(child, Line2D) and child.get_transform() == ax.transData:
                data = np.asarray(
                    child.get_ydata() if axis == "y" else child.get_xdata(),
                    dtype=float,
                )
                if data.size > 0 and np.any(np.isfinite(data)):
                    vmax = max(vmax, float(np.nanmax(data)))

        if vmax > 0.0:
            if axis == "y":
                ax.set_ylim(0.0, 1.1 * vmax)
            else:
                ax.set_xlim(0.0, 1.1 * vmax)

    def plot(self, **kwargs):
        """
        Create the plot of the data. Different keyword arguments can be passed
        for the different plot options as described below. By default, a
        particular colour scheme will be used, which if passed results for
        different detectors will use the
        `GWPy colour scheme <https://gwpy.github.io/docs/latest/plotter/colors.html>`_
        to differentiate them.

        For 1D plots using the "hist" option, keyword arguments to the
        :func:`matplotlib.pyplot.hist` function can be passed using a
        ``hist_kwargs`` dictionary keyword argument (by default the ``density``
        options, to plot the probability density, rather than bin counts will
        be ``True``). For 1D plots using the "kde" option, arguments for the
        KDE can be passed using a ``kde_kwargs`` dictionary keyword argument.

        When using the "contour" option, credible contour levels (default
        ``[0.9]``) and ``plot_datapoints`` (default ``False``) can be passed.

        For "corner" plots the keyword options for :func:`corner.corner` can be
        used.

        For "corner" plots, lines showing credible probability intervals can be
        set using the ``quantiles`` keyword. For other plots, lines showing the
        90% credible bounds (between the 5% and 95% percentiles) will be
        included if the ``plot_percentile`` keyword is set to ``True``.

        Parameters
        ----------
        colors: dict
            A dictionary of colour codes keyed to the keys of the ``results``.
            By default the GWpy colour scheme will be used for results keyed by
            GW detector prefixes. If keys are not known detector prefixes then
            the default seaborn deep colour cycle will be used.
        grid2d: bool
            If plotting a `corner` plot, and overplotting Grid-based
            posteriors, set this to True to show the 2D Grid-based posterior
            densities rather than just the 1D posteriors. Default is False.
        remove_injected_value: list, bool
            If the ``pulsar`` was passed when generating the
            :class:`cwinpy.plot.Plot` object, this can be set with whether
            to remove the true/injected value of a parameter from the
            posterior, i.e., set the true/injected value to zero and show the
            difference. This defaults to False. If True, then the true/injected
            value will be removed from all parameters for which it is given,
            and if it is a list then the true/injected value will only be
            removed from listed parameters. The removed value will be shown in
            the axes label. This only applies when plotting from posterior
            samples and not grids.
        use_latex: bool
            Use Computer Modern LaTeX math styling for math expressions in
            labels and numeric axis tick labels. Default is True.
        constrained_layout: bool
            Use Matplotlib's constrained layout engine for the figure. Default
            is True.

        Returns
        -------
        fig: Figure
            The :class:`matplotlib.figure.Figure` object.
        """

        colors = kwargs.get("colors", GW_OBSERVATORY_COLORS)
        use_latex = kwargs.pop("use_latex", True)
        if use_latex:
            plt.rcParams["mathtext.fontset"] = "cm"
            plt.rcParams["axes.formatter.use_mathtext"] = True

        self.remove_injected_value = kwargs.pop("remove_injected_value", [])
        if (
            not isinstance(self.remove_injected_value, (list, tuple))
            and self.remove_injected_value
        ):
            self.remove_injected_value = self.parameters

        # get Result samples
        self._samples = {
            label: value.posterior
            for label, value in self.results.items()
            if isinstance(value, Result)
        }

        # check for samples outside the default bounds
        self._outside_bounds = {
            param: (
                any(
                    np.min(self._samples[det][param])
                    < DEFAULT_BOUNDS.get(param, {}).get("low", -np.inf)
                    or np.max(self._samples[det][param])
                    > DEFAULT_BOUNDS.get(param, {}).get("high", np.inf)
                    for det in self._samples
                )
                if len(self._samples) > 0
                else False
            )
            for param in self.parameters
        }

        # get Grid posteriors
        self._grids = {
            label: [value, value.ln_evidence]
            for label, value in self.results.items()
            if isinstance(value, Grid)
        }

        if (
            len(self._grids) == 0
            and len(self._samples) > 1
            and self.remove_injected_value
            and self.injection_parameters
        ):
            for i, label in enumerate(self._samples):
                for parameter in self.parameters:
                    if (
                        parameter in self.remove_injected_value
                        and self.injection_parameters.get(parameter, None) is not None
                    ):
                        self._samples[label][parameter] -= self.injection_parameters[
                            parameter
                        ]

                        if i == 0:
                            offsetstr = f"{self.injection_parameters[parameter]:.4e}"
                            a, b = offsetstr.split("e")

                            if np.abs(int(b)) < 3:
                                offsetstr = (
                                    f"{self.injection_parameters[parameter]:.4f}"
                                )
                            else:
                                offsetstr = a + rf"\!\times\!10^{{{int(b)}}}"

                            label_suffix = rf" [${{\scriptstyle {offsetstr}}}$]"
                            self.latex_labels[parameter] += label_suffix

        # apply offsets for slightly nicer plot axes
        self.parameter_offsets = {parameter: 0.0 for parameter in self.parameters}
        if len(self._grids) == 0 and len(self._samples) == 1:
            for label in self._samples:
                for parameter in self.parameters:
                    srange = [
                        np.min(self._samples[label][parameter]),
                        np.max(self._samples[label][parameter]),
                    ]
                    label_suffix = ""

                    median = np.median(self._samples[label][parameter])
                    relwidth = (
                        np.abs((srange[1] - srange[0]) / median)
                        if median != 0.0
                        else np.inf
                    )

                    if relwidth < 1e-4:
                        offsetstr = f"{median:.4e}"
                        a, b = offsetstr.split("e")

                        if np.abs(int(b)) < 3:
                            offsetstr = f"{median:.4f}"
                            offset = float(offsetstr)
                        else:
                            offset = float(offsetstr)
                            offsetstr = a + rf"\!\times\!10^{{{int(b)}}}"

                        self.parameter_offsets[parameter] = offset
                        self._samples[label][parameter] -= offset
                        label_suffix = rf" [${{\scriptstyle {offsetstr}}}$]"

                    self.latex_labels[parameter] += label_suffix

        colordicts = []
        for j, res in enumerate([self._samples, self._grids]):
            colordicts.append({})

            if len(res) > 0:
                keys = list(res.keys())
                mlk = np.argmax([len(k) for k in keys])
                sk = [k for k in keys if len(k) < len(keys[mlk])]
                jointk = all(k in keys[mlk] for k in sk)

            for i, key in enumerate(res):
                if key in colors:
                    colordicts[-1][key] = colors[key]
                elif key.lower() == "joint" or (
                    len(keys) > 2 and jointk and key == keys[mlk]
                ):
                    colordicts[-1][key] = "k"
                else:
                    colordicts[-1][key] = DEFAULT_COLORS[
                        (j * 2 + i) % len(DEFAULT_COLORS)
                    ]

        self._sample_colors = colordicts[0]
        self._grid_colors = colordicts[1]

        origkwargs = kwargs.copy()

        # plot samples
        fig = None
        if len(self._samples) > 0:
            kwargs["colors"] = list(self._sample_colors.values())
            if self._num_parameters == 1:
                fig = self._1d_plot_samples(**kwargs)
            elif self._num_parameters == 2 and self.plottype != "corner":
                fig = self._2d_plot_samples(**kwargs)
            else:
                if "truths" not in kwargs and self.injection_parameters:
                    truths = [self._get_truth_value(p) for p in self.parameters]
                    if any(t is not None for t in truths):
                        kwargs["truths"] = truths

                fig = self._nd_plot_samples(**kwargs)

        kwargs = origkwargs.copy()

        # plot grids
        if len(self._grids) > 0:
            kwargs["colors"] = list(self._grid_colors.values())
            if fig is not None and "fig" not in kwargs:
                kwargs["fig"] = fig
            if self._num_parameters == 1:
                fig = self._1d_plot_grid(**kwargs)
            elif self._num_parameters == 2 and self.plottype != "corner":
                fig = self._2d_plot_grid(**kwargs)
            else:
                fig = self._nd_plot_grid(**kwargs)

        # finalise axis limits and 1D injection lines
        if self._num_parameters == 1:
            ax = fig.gca()

            if self.parameters[0] in DEFAULT_BOUNDS:
                _set_axes_limits(
                    ax,
                    self.parameters[0],
                    axis="x",
                    no_default=self._outside_bounds[self.parameters[0]],
                )

            truth_val = self._get_truth_value(self.parameters[0])
            if truth_val is not None:
                ax.axvline(
                    truth_val,
                    color=origkwargs.get("injection_color", "k"),
                    linewidth=1,
                )
        elif self._num_parameters == 2:
            if "triangle" in self.plottype:
                a1, a2, a3 = fig[1:]
                order = ["x", "y"] if self.plottype == "triangle" else ["y", "x"]
                params = (
                    self.parameters[:2]
                    if self.plottype == "triangle"
                    else self.parameters[1::-1]
                )

                for param, axes, axis in zip(params, [[a1, a2], [a2, a3]], order):
                    for ax in axes:
                        _set_axes_limits(
                            ax,
                            param,
                            axis=axis,
                            no_default=self._outside_bounds[param],
                        )
            elif self.plottype == "contour":
                ax = fig.gca()
                for param, axis in zip(self.parameters[:2], ["x", "y"]):
                    if param in DEFAULT_BOUNDS:
                        _set_axes_limits(
                            ax,
                            param,
                            axis=axis,
                            no_default=self._outside_bounds[param],
                        )

        self.fig = fig
        if use_latex:
            _apply_latex_math_styling(self.fig)
        return self.fig

    def _1d_plot_samples(self, **kwargs):
        """
        Create 1D plots from posterior samples.
        """

        param = self.parameters[0]
        colors = kwargs.get("colors", list(self._sample_colors.values()))
        plot_percentile = kwargs.get("plot_percentile", False)
        kde_kwargs = kwargs.get("kde_kwargs", {}).copy()
        hist_kwargs = kwargs.get("hist_kwargs", {}).copy()

        show_hist = self.plottype == "hist"
        show_kde = self.plottype == "kde" or (self.plottype == "hist" and self.kde)

        bins = hist_kwargs.pop("bins", kwargs.get("bins", 50))
        density = hist_kwargs.pop("density", True)
        histtype = hist_kwargs.pop("histtype", "step")
        lw = hist_kwargs.pop("linewidth", hist_kwargs.pop("lw", 1.5))

        low, high, method = self._get_param_bounds(param)
        low = kde_kwargs.pop("xlow", low)
        high = kde_kwargs.pop("xhigh", high)
        method = kde_kwargs.pop("method", method)
        kde_lw = kde_kwargs.pop("linewidth", kde_kwargs.pop("lw", 0.5))
        shade_alpha = kde_kwargs.pop("alpha", 0.2 if show_hist else 0.25)

        layout = "constrained" if kwargs.get("constrained_layout", True) else None
        fig, ax = plt.subplots(figsize=kwargs.get("figsize", (8, 6)), layout=layout)
        _make_closeable(fig)

        for (label, df), color in zip(self._samples.items(), colors):
            vals = np.asarray(df[param], dtype=float)

            if show_hist:
                ax.hist(
                    vals,
                    bins=bins,
                    density=density,
                    histtype=histtype,
                    color=color,
                    linewidth=lw,
                    label=label,
                    **hist_kwargs,
                )

            if show_kde:
                xk, yk = self._eval_1d_kde(
                    vals, low=low, high=high, method=method, **kde_kwargs
                )
                ax.plot(
                    xk, yk, color=color, lw=kde_lw, label=None if show_hist else label
                )
                ax.fill_between(xk, 0.0, yk, color=color, alpha=shade_alpha)

            if plot_percentile:
                ql, qh = np.quantile(vals, [0.05, 0.95])
                ax.axvline(ql, color=color, ls="--", lw=1.0)
                ax.axvline(qh, color=color, ls="--", lw=1.0)

        ax.set_xlabel(kwargs.get("xlabel", self.latex_labels[param]))
        ax.set_ylabel(kwargs.get("ylabel", "Probability Density"))
        ax.set_ylim(bottom=0.0)
        if kwargs.get("grid", show_hist):
            ax.grid(True, alpha=0.35)

        if len(self._samples) > 1 and len(self._grids) == 0:
            handles = [
                Line2D([], [], color=c, lw=1.5, label=lbl)
                for lbl, c in self._sample_colors.items()
            ]
            ax.legend(handles=handles, frameon=False, loc="best")

        return fig

    def _1d_plot_grid(self, **kwargs):
        """
        Create 1D plots from posterior grids.
        """

        param = self.parameters[0]
        colors = kwargs.get("colors", list(self._grid_colors.values()))
        plot_percentile = kwargs.get("plot_percentile", False)

        if "fig" in kwargs and kwargs["fig"] is not None:
            fig = _make_closeable(kwargs["fig"])
            ax = fig.gca()
        else:
            layout = "constrained" if kwargs.get("constrained_layout", True) else None
            fig, ax = plt.subplots(figsize=kwargs.get("figsize", (8, 6)), layout=layout)
            _make_closeable(fig)

        for (label, grid), color in zip(self._grids.items(), colors):
            x = grid[0].sample_points[param]
            pdf = np.exp(
                grid[0].marginalize_ln_posterior(not_parameters=param) - grid[1]
            )
            ax.plot(x, pdf, color=color, lw=1.5, label=label)

            if plot_percentile:
                ql, qh = self._credible_interval_grid(grid[0], param, [0.05, 0.95])
                ax.axvline(ql, color=color, ls="--", lw=1.0)
                ax.axvline(qh, color=color, ls="--", lw=1.0)

        ax.set_xlabel(kwargs.get("xlabel", self.latex_labels[param]))
        ax.set_ylabel(kwargs.get("ylabel", "Probability Density"))
        ax.set_ylim(bottom=0.0)
        Plot._rescale_marginal_lim(ax, axis="y")

        if len(self.results) > 1:
            all_colors = {**self._sample_colors, **self._grid_colors}
            handles = [
                Line2D([], [], color=c, lw=1.5, label=lbl)
                for lbl, c in all_colors.items()
            ]
            ax.legend(handles=handles, frameon=False, loc="best")

        return fig

    def _2d_plot_samples(self, **kwargs):
        """
        Create 2D plots (``contour``, ``triangle``, or ``reverse_triangle``)
        from posterior samples.
        """

        p0, p1 = self.parameters[0], self.parameters[1]
        colors = kwargs.get("colors", list(self._sample_colors.values()))
        levels = kwargs.get("levels", [0.9])
        if levels is None:
            levels = [0.9]
        fill_2d = kwargs.get("fill", "triangle" in self.plottype)
        fill_contours = kwargs.get("fill_contours", False)
        plot_datapoints = kwargs.get("plot_datapoints", False)
        plot_percentile = kwargs.get("plot_percentile", False)
        kde_kwargs = kwargs.get("kde_kwargs", {})
        kde_2d_kwargs = kwargs.get("kde_2d_kwargs", kde_kwargs)
        kde_lw = (
            kde_kwargs.get("linewidth", kde_kwargs.get("lw", 0.5))
            if isinstance(kde_kwargs, dict)
            else 0.5
        )
        constrained_layout = kwargs.get("constrained_layout", True)

        xlow, xhigh, xmethod = self._get_param_bounds(p0)
        ylow, yhigh, ymethod = self._get_param_bounds(p1)

        out = self._create_2d_axes(
            figsize=kwargs.get("figsize"),
            constrained_layout=constrained_layout,
        )
        if self.plottype == "contour":
            ax_2d = out.gca()
            ax_x = None
            ax_y = None
        elif self.plottype == "triangle":
            _, ax_x, ax_2d, ax_y = out
        else:
            _, ax_y, ax_2d, ax_x = out

        for (label, df), color in zip(self._samples.items(), colors):
            x = np.asarray(df[p0], dtype=float)
            y = np.asarray(df[p1], dtype=float)

            if plot_datapoints:
                ax_2d.plot(x, y, "o", color=color, alpha=0.15, markersize=2, zorder=-5)

            xg, yg, density = self._eval_2d_kde(
                x,
                y,
                xlow=xlow,
                xhigh=xhigh,
                ylow=ylow,
                yhigh=yhigh,
                **(kde_2d_kwargs if isinstance(kde_2d_kwargs, dict) else {}),
            )

            if fill_2d:
                ax_2d.pcolormesh(
                    xg,
                    yg,
                    density,
                    cmap=_alpha_cmap(color),
                    shading="gouraud",
                    zorder=-2,
                )

            c_levels = _credible_contour_levels(density, levels)
            if c_levels:
                if fill_contours:
                    ax_2d.contourf(
                        xg,
                        yg,
                        density,
                        levels=c_levels + [float(np.max(density))],
                        cmap=_alpha_cmap(color, max_alpha=0.5),
                    )
                ax_2d.contour(
                    xg, yg, density, levels=c_levels, colors=[color], linewidths=1.5
                )

            if ax_x is not None and ax_y is not None:
                xk, px_kde = self._eval_1d_kde(x, low=xlow, high=xhigh, method=xmethod)
                yk, py_kde = self._eval_1d_kde(y, low=ylow, high=yhigh, method=ymethod)

                ax_x.plot(xk, px_kde, color=color, lw=kde_lw)
                ax_x.fill_between(xk, 0.0, px_kde, color=color, alpha=0.25)

                ax_y.plot(py_kde, yk, color=color, lw=kde_lw)
                ax_y.fill_betweenx(yk, 0.0, py_kde, color=color, alpha=0.25)

                if plot_percentile:
                    for qv in np.quantile(x, [0.05, 0.95]):
                        ax_x.axvline(qv, color=color, ls="--", lw=1.0)
                    for qv in np.quantile(y, [0.05, 0.95]):
                        ax_y.axhline(qv, color=color, ls="--", lw=1.0)

        xlabel = kwargs.get("xlabel", self.latex_labels[p0])
        ylabel = kwargs.get("ylabel", self.latex_labels[p1])

        if self.plottype == "contour":
            ax_2d.set_xlabel(xlabel)
            ax_2d.set_ylabel(ylabel)
        elif self.plottype == "triangle":
            ax_2d.set_xlabel(xlabel)
            ax_2d.set_ylabel(ylabel)
            ax_x.set_xlim(ax_2d.get_xlim())
            ax_y.set_ylim(ax_2d.get_ylim())
            ax_x.set_ylim(bottom=0.0)
            ax_y.set_xlim(left=0.0)
        else:
            ax_x.set_xlabel(xlabel)
            ax_y.set_ylabel(ylabel)
            ax_x.set_xlim(ax_2d.get_xlim())
            ax_y.set_ylim(ax_2d.get_ylim())
            ax_x.set_ylim(bottom=0.0)
            ax_y.set_xlim(left=0.0)

        if kwargs.get("grid", False):
            ax_2d.grid(True, alpha=0.35)

        self._draw_2d_truths(out, truth_color=kwargs.get("injection_color", "k"))

        if len(self._samples) > 1 and len(self._grids) == 0:
            handles = [
                Line2D([], [], color=c, lw=1.5, label=lbl)
                for lbl, c in self._sample_colors.items()
            ]
            ax_2d.legend(handles=handles, frameon=False, loc="best")

        return out

    def _2d_plot_grid(self, **kwargs):
        """
        Create 2D plots (``contour``, ``triangle``, or ``reverse_triangle``)
        from posterior grids.
        """

        p0, p1 = self.parameters[0], self.parameters[1]
        colors = kwargs.get("colors", list(self._grid_colors.values()))
        shading = kwargs.get("shading", "gouraud")
        levels = kwargs.get("levels", None)
        zorder = kwargs.get("zorder", -10)
        user_cmap = kwargs.get("cmap", None)

        existing = kwargs.get("fig", None)
        existingfig = existing is not None
        out = (
            existing
            if existingfig
            else self._create_2d_axes(
                kwargs.get("figsize"),
                constrained_layout=kwargs.get("constrained_layout", True),
            )
        )

        if self.plottype == "contour":
            ax_2d = out.gca()
            ax_x = None
            ax_y = None
        elif self.plottype == "triangle":
            _, ax_x, ax_2d, ax_y = out
        else:
            _, ax_y, ax_2d, ax_x = out

        for (label, grid), color in zip(self._grids.items(), colors):
            x = grid[0].sample_points[p0]
            y = grid[0].sample_points[p1]
            density = np.exp(
                grid[0].marginalize_ln_posterior(not_parameters=self.parameters)
                - grid[1]
            )

            # transpose density to shape (len(y), len(x)) when p0 precedes p1
            p1idx = grid[0].parameter_names.index(p0)
            p2idx = grid[0].parameter_names.index(p1)
            if p1idx < p2idx:
                density = density.T

            cmap_obj = _alpha_cmap(color, cmap_name=user_cmap)
            ax_2d.pcolormesh(
                x, y, density, cmap=cmap_obj, shading=shading, zorder=zorder
            )

            if levels is not None:
                c_levels = _credible_contour_levels(density, levels)
                if c_levels:
                    ax_2d.contour(
                        x, y, density, levels=c_levels, colors=[color], linewidths=1.5
                    )

            if ax_x is not None and ax_y is not None:
                px_pdf = np.exp(
                    grid[0].marginalize_ln_posterior(not_parameters=p0) - grid[1]
                )
                py_pdf = np.exp(
                    grid[0].marginalize_ln_posterior(not_parameters=p1) - grid[1]
                )
                ax_x.plot(x, px_pdf, color=color, lw=1.5)
                ax_y.plot(py_pdf, y, color=color, lw=1.5)

        xlabel = kwargs.get("xlabel", self.latex_labels[p0])
        ylabel = kwargs.get("ylabel", self.latex_labels[p1])

        if not existingfig:
            if self.plottype == "contour":
                ax_2d.set_xlabel(xlabel)
                ax_2d.set_ylabel(ylabel)
            elif self.plottype == "triangle":
                ax_2d.set_xlabel(xlabel)
                ax_2d.set_ylabel(ylabel)
                ax_x.set_xlim(ax_2d.get_xlim())
                ax_y.set_ylim(ax_2d.get_ylim())
                ax_x.set_ylim(bottom=0.0)
                ax_y.set_xlim(left=0.0)
            else:
                ax_x.set_xlabel(xlabel)
                ax_y.set_ylabel(ylabel)
                ax_x.set_xlim(ax_2d.get_xlim())
                ax_y.set_ylim(ax_2d.get_ylim())
                ax_x.set_ylim(bottom=0.0)
                ax_y.set_xlim(left=0.0)

            self._draw_2d_truths(out, truth_color=kwargs.get("injection_color", "k"))
        elif ax_x is not None and ax_y is not None:
            Plot._rescale_marginal_lim(ax_x, axis="y")
            Plot._rescale_marginal_lim(ax_y, axis="x")

        if len(self.results) > 1:
            handles = [
                Line2D([], [], color=c, lw=1.5, label=lbl)
                for lbl, c in self._sample_colors.items()
            ]
            handler_map = {}

            if self.plottype == "contour":
                for lbl, c in self._grid_colors.items():
                    cmap_name = COLOR_MAP.get(c, user_cmap or "viridis")
                    rect = Rectangle((0, 0), 1, 1, label=lbl)
                    handles.append(rect)
                    handler_map[rect] = HandlerColormap(cmap_name)
            else:
                for lbl, c in self._grid_colors.items():
                    handles.append(Line2D([], [], color=c, lw=1.5, label=lbl))

            ax_2d.legend(
                handles=handles,
                handler_map=handler_map or None,
                frameon=False,
                loc="best",
            )

        return out

    def _nd_plot_samples(self, **kwargs):
        """
        Create 2D or ND corner plots from posterior samples using :func:`corner.corner`.
        """

        plotkwargs = kwargs.copy()
        colors = plotkwargs.pop("colors", list(self._sample_colors.values()))
        latex_labels = plotkwargs.pop("latex_labels", self.latex_labels)
        plot_percentile = plotkwargs.pop("plot_percentile", False)
        constrained_layout = plotkwargs.pop("constrained_layout", True)
        plotkwargs.pop("grid2d", None)
        inj_color = plotkwargs.pop("injection_color", None)
        plotkwargs.setdefault(
            "use_math_text", bool(plt.rcParams["axes.formatter.use_mathtext"])
        )

        # determine axis extents across all sample sets for each parameter
        extents = plotkwargs.pop("range", plotkwargs.pop("extent", {}))
        if isinstance(extents, (list, tuple)):
            if len(extents) != self._num_parameters:
                raise ValueError(
                    f"Range list must have length equal to the number of parameters ({self._num_parameters})"
                )
            extents = [list(r) for r in extents]
        elif isinstance(extents, dict):
            ranges = []
            for param in self.parameters:
                if param not in extents:
                    lo = float(
                        np.min([samps[param].min() for samps in self._samples.values()])
                    )
                    hi = float(
                        np.max([samps[param].max() for samps in self._samples.values()])
                    )
                    if lo == hi:
                        lo, hi = lo - 0.5, hi + 0.5
                    ranges.append([lo, hi])
                else:
                    ranges.append(list(extents[param]))
            extents = ranges

        base_hist_kwargs = plotkwargs.pop("hist_kwargs", {}).copy()
        base_hist_kwargs.setdefault("density", True)

        quantiles = plotkwargs.pop(
            "quantiles", [0.05, 0.95] if plot_percentile else None
        )
        truth_color = plotkwargs.pop(
            "truth_color", inj_color if inj_color is not None else "k"
        )
        bins = plotkwargs.pop("bins", 50)
        smooth = plotkwargs.pop("smooth", 0.9)
        levels = plotkwargs.pop(
            "levels", (1.0 - np.exp(-0.5), 1.0 - np.exp(-2.0), 1.0 - np.exp(-4.5))
        )
        fill_contours = plotkwargs.pop("fill_contours", True)
        plot_density = plotkwargs.pop("plot_density", False)
        plot_datapoints = plotkwargs.pop("plot_datapoints", True)
        show_titles = plotkwargs.pop("show_titles", False)
        labels = plotkwargs.pop("labels", [latex_labels[p] for p in self.parameters])
        label_kwargs = plotkwargs.pop("label_kwargs", {"fontsize": 16})

        truths = plotkwargs.pop("truths", None)
        if self.injection_parameters is not None and truths is None:
            cand = [self._get_truth_value(p) for p in self.parameters]
            if any(v is not None for v in cand):
                truths = cand

        fig = plotkwargs.pop("fig", None)
        n_sets = len(self._samples)

        for i, (_, df) in enumerate(self._samples.items()):
            xs = np.column_stack(
                [np.asarray(df[p], dtype=float) for p in self.parameters]
            )
            hkw = base_hist_kwargs.copy()
            hkw["color"] = colors[i]

            ckw = {
                "bins": bins,
                "range": extents if extents else None,
                "smooth": smooth,
                "labels": labels,
                "label_kwargs": label_kwargs,
                "show_titles": show_titles,
                "levels": levels,
                "fill_contours": fill_contours,
                "plot_density": plot_density,
                "plot_datapoints": plot_datapoints,
                "color": colors[i],
                "hist_kwargs": hkw,
                "quantiles": quantiles if quantiles is not None else [],
                "truth_color": truth_color,
                "truths": truths if i == n_sets - 1 else None,
                **plotkwargs,
            }
            if fig is not None:
                ckw["fig"] = fig

            fig = corner.corner(xs, **ckw)

        _make_closeable(fig)

        if extents:
            ax = np.array(fig.get_axes()).reshape(
                (self._num_parameters, self._num_parameters)
            )
            for i in range(self._num_parameters):
                for j in range(self._num_parameters):
                    _set_axes_limits(
                        ax[j, i],
                        self.parameters[i],
                        axis="x",
                        lims=list(extents[i]),
                        no_default=self._outside_bounds[self.parameters[i]],
                    )

                    if i != j:
                        _set_axes_limits(
                            ax[i, j],
                            self.parameters[i],
                            axis="y",
                            lims=list(extents[i]),
                            no_default=self._outside_bounds[self.parameters[i]],
                        )

                if len(self.results) > 1:
                    Plot._rescale_marginal_lim(ax[i, i], axis="y")

        if constrained_layout:
            if hasattr(fig, "set_layout_engine"):
                fig.set_layout_engine("constrained")
                engine = fig.get_layout_engine()
                if engine is not None:
                    engine.set(w_pad=0.02, h_pad=0.02, hspace=0.02, wspace=0.02)
            else:
                fig.set_constrained_layout(True)

        if len(self.results) > 1:
            handles = [
                Line2D([], [], color=c, lw=1.5, label=lbl)
                for lbl, c in self._sample_colors.items()
            ]
            leg = fig.legend(handles=handles, frameon=False, loc="upper right")
            leg.set_in_layout(False)

        return fig

    def _nd_plot_grid(self, **kwargs):
        """
        Create ND corner overlays from posterior grids onto an existing corner plot.
        """

        if "fig" not in kwargs or kwargs["fig"] is None:
            raise TypeError(
                "Can only add Grid results to an existing corner plot showing samples"
            )

        colors = kwargs.pop("colors", list(self._grid_colors.values()))
        fig = _make_closeable(kwargs.pop("fig"))
        ax = fig.axes

        quantiles = kwargs.pop("quantiles", None)
        grid2d = kwargs.pop("grid2d", False)

        for i, (label, grid) in enumerate(self._grids.items()):
            axidx = 0
            for j, param in enumerate(self.parameters):
                x = grid[0].sample_points[param]
                pdf = np.exp(
                    grid[0].marginalize_ln_posterior(not_parameters=param) - grid[1]
                )

                ax[axidx].plot(x, pdf, color=colors[i], lw=1.5, label=label)
                Plot._rescale_marginal_lim(ax[axidx], axis="y")

                if quantiles is not None:
                    bounds = self._credible_interval_grid(
                        grid[0], param, interval=quantiles
                    )
                    for bval in np.atleast_1d(bounds):
                        ax[axidx].axvline(bval, color=colors[i], ls="--")

                if grid2d:
                    zorder = kwargs.get("zorder", -10)
                    shading = kwargs.get("shading", "gouraud")
                    cmap_obj = _alpha_cmap(
                        colors[i], cmap_name=kwargs.get("cmap", None)
                    )

                    for k in range(j + 1, self._num_parameters):
                        y = grid[0].sample_points[self.parameters[k]]
                        density = np.exp(
                            grid[0].marginalize_ln_posterior(
                                not_parameters=[param, self.parameters[k]]
                            )
                            - grid[1]
                        )

                        p1idx = grid[0].parameter_names.index(param)
                        p2idx = grid[0].parameter_names.index(self.parameters[k])
                        if p1idx < p2idx:
                            density = density.T

                        axyidx = axidx + (k - j) * self._num_parameters
                        ax[axyidx].pcolormesh(
                            x,
                            y,
                            density,
                            cmap=cmap_obj,
                            shading=shading,
                            zorder=zorder,
                        )

                axidx += self._num_parameters + 1

        # replace figure legend with combined sample and grid entries
        for leg in list(fig.legends):
            try:
                leg.remove()
            except Exception:
                pass
        fig.legends.clear()

        if len(self.results) > 1:
            all_colors = {**self._sample_colors, **self._grid_colors}
            handles = [
                Line2D([], [], color=c, lw=1.5, label=lbl)
                for lbl, c in all_colors.items()
            ]
            leg = fig.legend(handles=handles, frameon=False, loc="upper right")
            leg.set_in_layout(False)

        return fig

    def credible_interval(self, parameter, interval=[0.05, 0.95]):
        """
        Calculate the credible intervals for a given parameter.

        Parameters
        ----------
        parameter: str
            The name of the parameter for which the credible interval is required.
        interval: list
            The credible interval to output. This defaults to ``[0.05, 0.95]``,
            i.e., the 90% credible interval bounded between the 5% and 95%
            percentiles.

        Returns
        -------
        intervals: dict, list
            If data contains multiple result objects a dictionary will be
            returned containing intervals for each result. If results is a single
            object, a single interval list will be returned.
        """

        if parameter not in self.parameters:
            raise ValueError(f"Parameter '{parameter}' is not available")

        intervals = {}
        for key, value in self.results.items():
            if isinstance(value, Grid):
                intervals[key] = Plot._credible_interval_grid(
                    value, parameter, interval
                )
            else:
                credint = value.posterior[parameter].quantile(interval).to_list()
                intervals[key] = credint[0] if len(interval) == 1 else credint

        return list(intervals.values())[0] if len(self.results) == 1 else intervals

    @staticmethod
    def _credible_interval_grid(grid, parameter, interval):
        """
        Calculate the credible intervals for a given parameter for a bilby
        :class:`~bilby.core.grid.Grid` object.
        """

        margpost = grid.marginalize_posterior(not_parameters=parameter)
        intervals = _weighted_credible_interval(
            grid.sample_points[parameter],
            weights=margpost,
            quantiles=interval,
        )

        return intervals[0] if len(interval) == 1 else intervals

    def upper_limit(self, parameter, bound=0.95):
        """
        Calculate an upper credible interval limit for a given parameter.

        Parameters
        ----------
        parameter: str
            The name of the parameter for which the credible interval is required.
        bound: float
            The quantile value between 0 and 1 at which to calculate the upper
            credible bound.

        Returns
        -------
        upperlimit: dict, list
            If data contains multiple result objects a dictionary will be
            returned containing upper limits for each result. If data is a single
            object, a single upper limit will be returned.
        """

        return self.credible_interval(parameter, interval=[bound])


def _set_axes_limits(ax, parameter, axis="x", lims=None, no_default: bool = False):
    """
    Define the limits of an axis range using the current limits or the default
    bounds if current limits are outside those bounds.
    """

    if lims is None:
        lims = list(ax.get_xlim()) if axis == "x" else list(ax.get_ylim())
    else:
        lims = list(lims)

    if parameter in DEFAULT_BOUNDS and not no_default:
        if "low" in DEFAULT_BOUNDS[parameter]:
            low = DEFAULT_BOUNDS[parameter]["low"]
            if lims[0] < low:
                lims[0] = low
        if "high" in DEFAULT_BOUNDS[parameter]:
            high = DEFAULT_BOUNDS[parameter]["high"]
            if lims[1] > high:
                lims[1] = high

    if axis == "x":
        ax.set_xlim(lims)
    else:
        ax.set_ylim(lims)


class HandlerColormap(HandlerBase):
    """
    A legend handler to create a legend patch to represent a colour map.
    This is taken from https://stackoverflow.com/a/55501861/1862861.
    """

    def __init__(self, cmap, num_stripes=16, **kw):
        super().__init__(**kw)
        self.cmap = plt.get_cmap(cmap)
        self.num_stripes = num_stripes

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        stripes = []
        for i in range(self.num_stripes):
            s = Rectangle(
                [xdescent + i * width / self.num_stripes, ydescent],
                width / self.num_stripes,
                height,
                fc=self.cmap((2 * i + 1) / (2 * self.num_stripes)),
                transform=trans,
            )
            stripes.append(s)

        return stripes
