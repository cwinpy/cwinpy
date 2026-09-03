import logging
from pathlib import Path

import numpy as np
from astropy.time import Time
from bilby.core.grid import Grid
from bilby.core.result import Result, read_in_result
from gwpy.plot.colors import GW_OBSERVATORY_COLORS
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Polygon, Rectangle
from pesummary.conf import colorcycle

from .parfile import EPOCHPARS, TEMPOUNITS, PulsarParameters
from .utils import lalinference_to_bilby_result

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

#: dictionary mapping colors to color map names.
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
}

#: list of allowed 1d plot types
ONED_PLOT_TYPES = ["hist", "kde"]

#: list of allowed 2d plot types
TWOD_PLOT_TYPES = ["contour", "triangle", "reverse_triangle", "corner"]

#: list of allowed nd plot types
MULTID_PLOT_TYPES = ["corner"]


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
                            # add in new column
                            if p[0:3] == "cos":  # trig function
                                tf = np.arccos
                            elif p[0:3] == "sin":
                                tf = np.arcsin

                            self._results[key].posterior[p[3:]] = tf(
                                self._results[key].posterior[p]
                            )

                            # remove old column
                            self._results[key].posterior.drop(columns=p, inplace=True)
                elif isinstance(self._results[key], Grid):
                    raise TypeError("Cannot invert trigonometric parameter in Grid")

        # store the available parameters for each result object
        self._results_parameters = {}
        for key, value in self._results.items():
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
        # try reading in a results file by iterating over it being a bilby
        # Result object, a bilby Grid object, or a LALInference produced file.
        if isinstance(result, (Grid, Result)):
            # no parsing required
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
        # if None the plot all parameters in the results files
        if parameters is None:
            # check for consistent parameters among results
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

            # make sure values are all lower case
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
                # check if label is supplied
                label = labels[param]
            except (TypeError, KeyError):
                if param in LATEX_LABELS:
                    # use existing defined label
                    label = LATEX_LABELS[param]
                else:
                    # create label from parameter name
                    label = param.replace("_", " ")  # remove _ characters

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
                # check if inverted trigonometric function has been performed
                # and if so invert parameter value if required
                if untrig is not None:
                    for p in untrig:
                        if param == p[3:] and self._pulsar[param] is None:
                            if p[0:3] == "cos":  # trig function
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
                                # convert units as required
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
        else:
            return None

    @fig.setter
    def fig(self, fig):
        self._fig = fig[0] if isinstance(fig, tuple) else fig

    def savefig(self, fname, **kwargs):
        """
        An alias to run :meth:`matplotlib.figure.Figure.savefig` on the produced figure.
        """

        self.fig.savefig(fname, **kwargs)

    # alias savefig to save
    save = savefig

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

        When using the "contour" option the keyword arguments for
        :func:`corner.hist2d` can be used (note that here the
        ``plot_datapoints`` option will default to ``False``).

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
            the PESummary default color cycle will be used.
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

        Returns
        -------
        fig: Figure
            The :class:`matplotlib.figure.Figure` object.
        """

        # get colors
        colors = kwargs.get("colors", GW_OBSERVATORY_COLORS)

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
            param: any(
                [
                    np.min(self._samples[det][param])
                    < DEFAULT_BOUNDS.get(param, {}).get("low", -np.inf)
                    or np.max(self._samples[det][param])
                    > DEFAULT_BOUNDS.get(param, {}).get("high", np.inf)
                    for det in self._samples
                ]
            )
            if len(self._samples) > 0
            else False
            for param in self.parameters
        }

        # get Grid posteriors
        self._grids = {
            label: [value, value.ln_evidence]  # store grid and log evidence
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

                        # add offset to the latex label
                        if i == 0:
                            offsetstr = f"{self.injection_parameters[parameter]:.4e}"
                            a, b = offsetstr.split("e")

                            if np.abs(int(b)) < 3:
                                offsetstr = (
                                    f"{self.injection_parameters[parameter]:.4f}"
                                )
                                offset = float(offsetstr)
                            else:
                                offset = float(offsetstr)
                                offsetstr = a + rf"\!\times\!10^{{{int(b)}}}"

                            label_suffix = rf" [${{\scriptstyle {offsetstr}}}$]"
                            self.latex_labels[parameter] += label_suffix

        # apply offsets for slightly nicer plots axes
        self.parameter_offsets = {parameter: 0.0 for parameter in self.parameters}
        if len(self._grids) == 0 and len(self._samples) == 1:
            for label in self._samples:
                for parameter in self.parameters:
                    srange = [
                        np.min(self._samples[label][parameter]),
                        np.max(self._samples[label][parameter]),
                    ]
                    label_suffix = ""

                    # offset values
                    median = np.median(self._samples[label][parameter])
                    relwidth = np.abs((srange[1] - srange[0]) / median)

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

            # check if joint analysis key is concatenation of the other keys
            if len(res) > 0:
                keys = list(res.keys())
                mlk = np.argmax([len(k) for k in keys])
                sk = [k for k in keys if len(k) < len(keys[mlk])]
                jointk = all([k in keys[mlk] for k in sk])

            for i, key in enumerate(res):
                if key in colors:
                    colordicts[-1][key] = colors[key]
                elif key.lower() == "joint" or (
                    len(keys) > 2 and jointk and key == keys[mlk]
                ):
                    # if using "Joint" or concatenated detector string as the
                    # multi-detector analysis key, set the color to black
                    colordicts[-1][key] = "k"
                else:
                    # use PESummary color cycle
                    colordicts[-1][key] = list(colorcycle)[
                        (j * 2 + i) % len(colorcycle)
                    ]

        # store original keywords arguments
        origkwargs = kwargs.copy()

        # plot samples
        fig = None
        if len(self._samples) > 0:
            kwargs["colors"] = list(colordicts[0].values())
            if self._num_parameters == 1:
                fig = self._1d_plot_samples(**kwargs)
            elif self._num_parameters == 2 and self.plottype != "corner":
                fig = self._2d_plot_samples(**kwargs)
            else:
                if "truths" not in kwargs and self.injection_parameters:
                    kwargs["truths"] = [
                        None
                        if self.injection_parameters.get(p, None) is None
                        else 0.0
                        if p in self.remove_injected_value
                        else self.injection_parameters[p]
                        for p in self.parameters
                    ]

                fig = self._nd_plot_samples(**kwargs)

        # restore keywords
        kwargs = origkwargs

        if len(self._grids) > 0:
            kwargs["colors"] = list(colordicts[1].values())
            if fig is not None and "fig" not in kwargs:
                kwargs["fig"] = fig
            if self._num_parameters == 1:
                fig = self._1d_plot_grid(**kwargs)
            elif self._num_parameters == 2 and self.plottype != "corner":
                fig = self._2d_plot_grid(**kwargs)
            else:
                fig = self._nd_plot_grid(**kwargs)

        # add further figure information
        if self._num_parameters == 1:
            ax = fig.gca()

            # set figure bounds if outside defaults
            if self.parameters[0] in DEFAULT_BOUNDS:
                _set_axes_limits(
                    ax,
                    self.parameters[0],
                    axis="x",
                    no_default=self._outside_bounds[self.parameters[0]],
                )

            # add injection values
            if self.injection_parameters is not None:
                if self.injection_parameters[self.parameters[0]] is not None:
                    ax.axvline(
                        (
                            (
                                self.injection_parameters[self.parameters[0]]
                                if self.parameters[0] not in self.remove_injected_value
                                else 0.0
                            )
                            - self.parameter_offsets[self.parameters[0]]
                        ),
                        color=kwargs.get("injection_color", "k"),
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

                # set figure bounds if outside defaults
                for param, axes, axis in zip(params, [[a1, a2], [a2, a3]], order):
                    for ax in axes:
                        _set_axes_limits(
                            ax,
                            param,
                            axis=axis,
                            no_default=self._outside_bounds[param],
                        )

        self.fig = fig
        return self.fig

    def _1d_plot_samples(self, **kwargs):
        """
        Create 1D plots from posterior samples.
        """

        from pesummary.core.plots.plot import _1d_comparison_histogram_plot

        param = self.parameters[0]

        if self.plottype == "kde":
            # set for plotting a KDE
            kwargs["kde"] = True
            kwargs["hist"] = False
        elif self.plottype == "hist":
            # set whether or not to also plot the KDE
            kwargs["kde"] = self.kde

        if "plot_percentile" not in kwargs:
            kwargs["plot_percentile"] = False

        kde_kwargs = kwargs.pop("kde_kwargs", {})
        if kwargs["kde"]:
            from pesummary.utils.bounded_1d_kde import bounded_1d_kde

            # add bounds
            if param in DEFAULT_BOUNDS:
                kde_kwargs["xlow"] = (
                    DEFAULT_BOUNDS[param]["low"]
                    if "low" in DEFAULT_BOUNDS[param]
                    and not self._outside_bounds[param]
                    else None
                )
                kde_kwargs["xhigh"] = (
                    DEFAULT_BOUNDS[param]["high"]
                    if "high" in DEFAULT_BOUNDS[param]
                    and not self._outside_bounds[param]
                    else None
                )
                kde_kwargs["method"] = (
                    DEFAULT_BOUNDS[param]["method"]
                    if "method" in DEFAULT_BOUNDS[param]
                    else "Reflection"
                )

                kde_kwargs["kde_kernel"] = bounded_1d_kde

        singlesamps = [self._samples[key][param].values for key in self._samples]

        origkwargs = kwargs.copy()
        colors = kwargs.pop("colors")

        with DisableLogger():
            fig = _1d_comparison_histogram_plot(
                self.parameters[0],
                singlesamps,
                colors,
                self.latex_labels[param],
                list(self._samples.keys()),
                kde_kwargs=kde_kwargs,
                **kwargs,
            )

        # remove legend if this is the only result to plot
        if len(self.results) == 1:
            fig.axes[0].get_legend().remove()

        kwargs = origkwargs

        return fig

    def _1d_plot_grid(self, **kwargs):
        """
        Create 1D plots from posterior grids.
        """

        from pesummary.core.plots.plot import _1d_analytic_plot

        origkwargs = kwargs.copy()

        if "fig" not in kwargs:
            from pesummary.core.plots.figure import figure

            fig, ax = figure(gca=True)
            kwargs["fig"] = fig
            existingfig = False
        else:
            fig = kwargs["fig"]
            ax = fig.gca()
            existingfig = True

            # get existing legend info if using a KDE plot
            if self.plottype == "kde":
                texts = [
                    text.get_text() for text in fig.axes[0].get_legend().get_texts()
                ]
                leglines = fig.axes[0].get_legend().get_lines()

        colors = kwargs.pop("colors")

        if "plot_percentile" not in kwargs:
            # don't plot percentiles by default
            kwargs["plot_percentile"] = False

        for i, (label, grid) in enumerate(self._grids.items()):
            x = grid[0].sample_points[self.parameters[0]]

            pdf = np.exp(
                grid[0].marginalize_ln_posterior(not_parameters=self.parameters[0])
                - grid[1]
            )
            kwargs["label"] = label
            kwargs["color"] = colors[i]
            kwargs["title"] = False

            fig = _1d_analytic_plot(
                self.parameters[0],
                x,
                pdf,
                self.latex_labels[self.parameters[0]],
                ax=ax,
                **kwargs,
            )

        # update the legend
        if existingfig or len(self._grids) > 1:
            from matplotlib.lines import Line2D

            curhandles, labels = ax.get_legend_handles_labels()
            handles = []

            if self.plottype == "kde":
                # add in values from KDE plot
                curhandles = leglines + curhandles
                labels = texts + labels

            for handle, label in zip(curhandles, labels):
                # switch any Patches labels to Line2D objects
                legcolor = (
                    handle.get_color()
                    if isinstance(handle, Line2D)
                    else handle.get_edgecolor()
                )
                handles.append(Line2D([], [], color=legcolor, label=label))

            ax.legend(handles=handles)

        kwargs = origkwargs

        return fig

    def _2d_plot_samples(self, **kwargs):
        """
        Create 2D plots from posterior samples.
        """

        from pesummary.utils.bounded_1d_kde import bounded_1d_kde
        from pesummary.utils.bounded_2d_kde import Bounded_2d_kde

        # get bounds
        lows = []
        highs = []
        methods = []
        for param in self.parameters[0:2]:
            if param in DEFAULT_BOUNDS:
                lows.append(
                    DEFAULT_BOUNDS[param]["low"]
                    if "low" in DEFAULT_BOUNDS[param]
                    else None
                )
                highs.append(
                    DEFAULT_BOUNDS[param]["high"]
                    if "high" in DEFAULT_BOUNDS[param]
                    else None
                )
                methods.append(
                    DEFAULT_BOUNDS[param]["method"]
                    if "method" in DEFAULT_BOUNDS[param]
                    else "Reflection"
                )

        if self.plottype == "triangle":
            from pesummary.core.plots.publication import triangle_plot as plotfunc
        elif self.plottype == "reverse_triangle":
            from pesummary.core.plots.publication import (
                reverse_triangle_plot as plotfunc,
            )
        else:
            # contour plot
            from pesummary.core.plots.publication import (
                comparison_twod_contour_plot as plotfunc,
            )

            # set KDE information
            kwargs.update(
                {
                    "kde": Bounded_2d_kde,
                    "kde_kwargs": {
                        "xlow": lows[0],
                        "xhigh": highs[0],
                        "ylow": lows[1],
                        "yhigh": highs[1],
                    },
                }
            )

            # default to not showing data points
            if "plot_datapoints" not in kwargs:
                kwargs["plot_datapoints"] = False

        if "triangle" in self.plottype:
            # set KDE informaiton
            kwargs.update(
                {
                    "kde_2d": Bounded_2d_kde,
                    "kde_2d_kwargs": {
                        "xlow": lows[0],
                        "xhigh": highs[0],
                        "ylow": lows[1],
                        "yhigh": highs[1],
                    },
                    "kde": bounded_1d_kde,
                }
            )

            kwargs["kde_kwargs"] = {
                "x_axis": {"xlow": lows[0], "xhigh": highs[0], "method": methods[0]},
                "y_axis": {"xlow": lows[1], "xhigh": highs[1], "method": methods[1]},
            }

        args = [
            [samps[self.parameters[0]].values for samps in self._samples.values()],
            [samps[self.parameters[1]].values for samps in self._samples.values()],
        ]

        if "xlabel" not in kwargs:
            kwargs["xlabel"] = self.latex_labels[self.parameters[0]]
        if "ylabel" not in kwargs:
            kwargs["ylabel"] = self.latex_labels[self.parameters[1]]

        if "labels" not in kwargs and len(self.results) > 1:
            kwargs["labels"] = list(self._samples.keys())

        # set injection parameter values
        if self.injection_parameters is not None:
            if (
                self.injection_parameters[self.parameters[0]] is not None
                and self.injection_parameters[self.parameters[1]] is not None
            ):
                kwargname = "truths" if self.plottype == "corner" else "truth"
                kwargs[kwargname] = [
                    self.injection_parameters[self.parameters[0]]
                    - self.parameter_offsets[self.parameters[0]],
                    self.injection_parameters[self.parameters[1]]
                    - self.parameter_offsets[self.parameters[1]],
                ]

        # create plot
        with DisableLogger():
            fig = plotfunc(*args, **kwargs)

        return fig

    def _2d_plot_grid(self, **kwargs):
        """
        Create 2D plot from posterior grids.
        """

        origkwargs = kwargs.copy()
        colors = kwargs.pop("colors")

        # add no grid by default
        if "grid" not in kwargs:
            kwargs["grid"] = False

        if "shading" not in kwargs:
            kwargs["shading"] = "gouraud"

        if "levels" not in kwargs:
            kwargs["levels"] = None

        existingfig = False
        if self.plottype == "contour":
            from pesummary.core.plots.publication import (
                analytic_twod_contour_plot as plotfunc,
            )

            if "fig" in kwargs:
                ax = kwargs["fig"].gca()
                kwargs["ax"] = ax
                existingfig = True
        elif "triangle" in self.plottype:
            if self.plottype == "triangle":
                from pesummary.core.plots.publication import (
                    analytic_triangle_plot as plotfunc,
                )
            else:
                from pesummary.core.plots.publication import (
                    analytic_reverse_triangle_plot as plotfunc,
                )

            # get existing figure
            kwargs["existing_figure"] = kwargs.pop("fig", None)
            if kwargs["existing_figure"] is not None:
                existingfig = True

        for i, (label, grid) in enumerate(self._grids.items()):
            kwargs["level_kwargs"] = {
                "colors": [colors[i]]
            }  # set colour via level_kwargs
            kwargs["label"] = label

            if colors[i] in COLOR_MAP and "cmap" not in kwargs:
                kwargs["cmap"] = COLOR_MAP[colors[i]]

            if "zorder" not in kwargs:
                kwargs["zorder"] = -10  # try and plot 2D plot first

            if self.plottype == "contour":
                args = [
                    grid[0].sample_points[self.parameters[0]],
                    grid[0].sample_points[self.parameters[1]],
                    np.exp(
                        grid[0].marginalize_ln_posterior(not_parameters=self.parameters)
                        - grid[1]
                    ),
                ]
            else:
                args = [
                    grid[0].sample_points[self.parameters[0]],
                    grid[0].sample_points[self.parameters[1]],
                    np.exp(
                        grid[0].marginalize_ln_posterior(
                            not_parameters=self.parameters[0]
                        )
                        - grid[1]
                    ),
                    np.exp(
                        grid[0].marginalize_ln_posterior(
                            not_parameters=self.parameters[1]
                        )
                        - grid[1]
                    ),
                    np.exp(
                        grid[0].marginalize_ln_posterior(not_parameters=self.parameters)
                        - grid[1]
                    ),
                ]

            # set orientation of the 2D grid
            p1idx = grid[0].parameter_names.index(self.parameters[0])
            p2idx = grid[0].parameter_names.index(self.parameters[1])
            if p1idx < p2idx:
                # transpose density
                args[-1] = args[-1].T

            with DisableLogger():
                fig = plotfunc(*args, **kwargs)

        # update the legend
        if (existingfig or len(self._grids) > 1) and (
            "triangle" in self.plottype or "contour" == self.plottype
        ):
            from matplotlib.lines import Line2D

            if "triangle" in self.plottype:
                legax = fig[3] if self.plottype == "triangle" else fig[1]
            else:
                legax = fig.gca()
            curhandles, labels = legax.get_legend_handles_labels()
            handles = []
            for handle, label in zip(curhandles, labels):
                # switch any Patches labels to Line2D objects
                legcolor = (
                    handle.get_color()
                    if isinstance(handle, Line2D)
                    else handle.get_edgecolor()
                )
                handles.append(Line2D([], [], color=legcolor, label=label))

            # axis to output legend
            if "triangle" in self.plottype:
                # add any additional labels from grid
                kdeax = fig[1]
                for i, label in enumerate(self._grids):
                    for line in kdeax.get_lines():
                        linecolor = line.get_color()
                        # test that colours are the same
                        if linecolor == colors[i]:
                            handles.append(Line2D([], [], color=linecolor, label=label))
                            break
                    fig[2].legend(handles=handles, frameon=False, loc="best")
            else:
                leghandlemaps = legax.get_legend().get_legend_handler_map()

                for i, (label, grid) in enumerate(self._grids.items()):
                    if colors[i] in COLOR_MAP:
                        cmap = COLOR_MAP[colors[i]]
                    else:
                        cmap = kwargs.get("cmap", "viridis")

                    handles.append(Rectangle((0, 0), 1, 1, label=label))
                    leghandlemaps[handles[-1]] = HandlerColormap(cmap)

                # re-draw legend
                legax.legend(
                    handles=handles,
                    handler_map=leghandlemaps,
                    frameon=False,
                    loc="best",
                )

        kwargs = origkwargs

        return fig

    def _nd_plot_samples(self, **kwargs):
        """
        Create ND (where N > 2) plots from posterior samples.
        """

        from pesummary.core.plots.plot import _make_comparison_corner_plot as plotfunc

        plotkwargs = kwargs.copy()

        args = [self._samples]
        plotkwargs["corner_parameters"] = self.parameters
        if "latex_labels" not in kwargs:
            plotkwargs["latex_labels"] = self.latex_labels

        if "plot_percentile" not in kwargs:
            plotkwargs["plot_percentile"] = False

        outside_defaults = [False for _ in range(self._num_parameters)]

        # get values for each parameter to set figure axes extents
        extents = plotkwargs.pop("range", plotkwargs.pop("extent", {}))
        if isinstance(extents, (list, tuple)):
            if len(extents) != self._num_parameters:
                raise ValueError(
                    f"Range list must have length equal to the number of parameters ({self._num_parameters})"
                )
        elif isinstance(extents, dict):
            ranges = []

            for i, param in enumerate(self.parameters):
                if param not in extents:
                    # use extent of the data
                    ranges.append(
                        [
                            np.min(
                                [samps[param].min() for samps in self._samples.values()]
                            ),
                            np.max(
                                [samps[param].max() for samps in self._samples.values()]
                            ),
                        ]
                    )
                else:
                    ranges.append(extents[param])

                if param in DEFAULT_BOUNDS and (
                    ranges[-1][0] < DEFAULT_BOUNDS[param].get("low", -np.inf)
                    or ranges[-1][1] > DEFAULT_BOUNDS[param].get("high", np.inf)
                ):
                    outside_defaults[i] = True

            extents = ranges

        # set density=True for 1d histograms
        plotkwargs.setdefault("hist_kwargs", {})
        plotkwargs["hist_kwargs"].setdefault("density", True)

        # default to not show quantile lines
        plotkwargs.setdefault("quantiles", None)

        # set default injection line color
        plotkwargs.setdefault("truth_color", "k")

        # set injection parameter values
        if self.injection_parameters is not None:
            injpars = [
                self.injection_parameters[p] - self.parameter_offsets[p]
                for p in self.parameters
                if self.injection_parameters[p] is not None
            ]
            if len(injpars) == self._num_parameters:
                plotkwargs["truths"] = injpars

        # create plot
        with DisableLogger():
            fig = plotfunc(*args, **plotkwargs)

        if extents:
            ax = np.array(fig.get_axes()).reshape(
                (self._num_parameters, self._num_parameters)
            )
            for i in range(self._num_parameters):
                for j in range(self._num_parameters):
                    # set x-axis limits
                    _set_axes_limits(
                        ax[j, i],
                        self.parameters[i],
                        axis="x",
                        lims=extents[i],
                        no_default=self._outside_bounds[self.parameters[i]],
                    )

                    if i != j:
                        # set y-axis limits
                        _set_axes_limits(
                            ax[i, j],
                            self.parameters[i],
                            axis="y",
                            lims=extents[i],
                            no_default=self._outside_bounds[self.parameters[i]],
                        )

                # set y-axis limits for diagonal plots
                if len(self.results) > 1:
                    # get max y-value over all histograms
                    yvalues = []
                    for c in ax[i, i].get_children():
                        if isinstance(c, Polygon):
                            ydata = c.get_xy()[:, 1]
                            yvalues.append(ydata.max())

                    # set the y upper limit to 10% more that the max value over
                    # all the histograms
                    ax[i, i].set_ylim(top=1.1 * np.max(yvalues))

        # turn frame off on legend
        fig.legends[0].set_frame_on(False)

        return fig

    def _nd_plot_grid(self, **kwargs):
        """
        Create ND (where N > 2) plots from posterior grids. These can only be
        added to existing corner plot figure axes.
        """

        from matplotlib.lines import Line2D
        from pesummary.core.plots.publication import pcolormesh

        # only add to corner plot if plotting on an existing figure
        if "fig" not in kwargs:
            raise TypeError(
                "Can only add Grid results to an existing corner plot showing samples"
            )

        colors = kwargs.pop("colors")

        fig = kwargs.pop("fig")
        ax = fig.axes

        quantiles = kwargs.pop("quantiles", None)
        grid2d = kwargs.pop("grid2d", False)

        for i, (label, grid) in enumerate(self._grids.items()):
            plotkwargs = {}
            plotkwargs["color"] = colors[i]
            plotkwargs["label"] = label

            axidx = 0
            for j, param in enumerate(self.parameters):
                x = grid[0].sample_points[param]
                pdf = np.exp(
                    grid[0].marginalize_ln_posterior(not_parameters=param) - grid[1]
                )

                ax[axidx].plot(x, pdf, **plotkwargs)

                if quantiles is not None:
                    low, high = self._credible_interval_grid(
                        grid[0], param, interval=quantiles
                    )
                    ax[axidx].axvline(low, color=colors[i], ls="--")
                    ax[axidx].axvline(high, color=colors[i], ls="--")

                # plot 2D posteriors
                if grid2d:
                    meshkwargs = {}
                    meshkwargs["zorder"] = kwargs.get("zorder", -10)
                    meshkwargs["shading"] = kwargs.get("shading", "gouraud")

                    if "cmap" not in kwargs:
                        if colors[i] in COLOR_MAP:
                            meshkwargs["cmap"] = COLOR_MAP[colors[i]]
                    else:
                        meshkwargs["cmap"] = kwargs["cmap"]

                    for k in range(j + 1, self._num_parameters):
                        y = grid[0].sample_points[self.parameters[k]]
                        density = np.exp(
                            grid[0].marginalize_ln_posterior(
                                not_parameters=[param, self.parameters[k]]
                            )
                            - grid[1]
                        )

                        # set orientation of the 2D grid
                        p1idx = grid[0].parameter_names.index(param)
                        p2idx = grid[0].parameter_names.index(self.parameters[k])
                        if p1idx < p2idx:
                            # transpose density
                            density = density.T

                        axyidx = axidx + (k - j) * self._num_parameters
                        pcolormesh(x, y, density, ax=ax[axyidx], **meshkwargs)

                axidx += self._num_parameters + 1

        # update the legend
        handles = []
        try:
            leg_handles = fig.legends[0].legend_handles
        except AttributeError:  # matplotlib < 3.7.0
            leg_handles = fig.legends[0].legendHandles

        for legtext, leghandle in zip(fig.legends[0].texts, leg_handles):
            label = legtext.get_text()
            legcolor = leghandle.get_color()

            handles.append(Line2D([], [], color=legcolor, label=label))

        for i, label in enumerate(self._grids):
            for line in ax[0].get_lines():
                linecolor = line.get_color()
                # test that colours are the same
                if linecolor == colors[i]:
                    handles.append(Line2D([], [], color=linecolor, label=label))
                    break

        # remove original legend
        fig.legends = []

        # re-add legend
        fig.legend(handles=handles, frameon=False, loc="upper right")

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

        from pesummary.utils.credible_interval import weighted_credible_interval

        margpost = grid.marginalize_posterior(not_parameters=parameter)
        intervals = weighted_credible_interval(
            grid.sample_points[parameter],
            weights=margpost,
            percentile=[100 * val for val in interval],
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

    if parameter in DEFAULT_BOUNDS and not no_default:
        if "low" in DEFAULT_BOUNDS[parameter]:
            low = DEFAULT_BOUNDS[parameter]["low"]
            if lims[0] < low:
                lims[0] = DEFAULT_BOUNDS[parameter]["low"]
        if "high" in DEFAULT_BOUNDS[parameter]:
            high = DEFAULT_BOUNDS[parameter]["high"]
            if lims[1] > high:
                lims[1] = DEFAULT_BOUNDS[parameter]["high"]

    if axis == "x":
        ax.set_xlim(lims)
    else:
        ax.set_ylim(lims)


class DisableLogger:
    """
    Context manager class to disable logging propagated from PESummary.
    See https://stackoverflow.com/a/20251235/1862861.
    """

    def __enter__(self):
        logging.disable(logging.CRITICAL)

    def __exit__(self, exit_type, exit_value, exit_traceback):
        logging.disable(logging.NOTSET)


class HandlerColormap(HandlerBase):
    """
    A legend handler to create a legend patch to represent a colour map.
    This is taken from https://stackoverflow.com/a/55501861/1862861.
    """

    def __init__(self, cmap, num_stripes=16, **kw):
        from matplotlib.cm import get_cmap

        HandlerBase.__init__(self, **kw)
        self.cmap = get_cmap(cmap)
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
