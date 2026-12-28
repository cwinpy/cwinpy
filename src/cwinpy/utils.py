"""
A selection of general utility functions.
"""

import ast
import ctypes
import io
import os
import re
import string
import sys
from copy import deepcopy
from functools import reduce
from math import gcd
from pathlib import Path
from tempfile import TemporaryFile, mkstemp

import appdirs
import lalpulsar
import numpy as np
from astropy import units as u
from astropy.coordinates.sky_coordinate import SkyCoord
from solar_system_ephemerides.ephemeris import (
    lal_ephemeris_data,
    lal_time_ephemeris_data,
)
from solar_system_ephemerides.paths import time_ephemeris_path

from ._cutils import (  # noqa: F401
    allzero,
    find_change_point,
    gps_vector_to_times,
    logfactorial,
    times_to_gps_vector,
)
from .parfile import PulsarParameters

#: exit code to return when checkpointing
CHECKPOINT_EXIT_CODE = 77

#: the current solar system ephemeris types in LALSuite
LAL_EPHEMERIS_TYPES = ["DE200", "DE405", "DE421", "DE430"]

#: the location for caching ephemeris files
EPHEMERIS_CACHE_DIR = appdirs.user_cache_dir(appname="cwinpy", appauthor=False)

#: the current TEMPO-compatible binary system model types provided in LALSuite
LAL_BINARY_MODELS = [
    "BT",
    "BT1P",
    "BT2P",
    "BTX",
    "ELL1",
    "DD",
    "DDS",
    "MSS",
    "T2",
]

#: aliases between GW detector prefixes and TEMPO2 observatory names
TEMPO2_GW_ALIASES = {
    "G1": "GEO600",
    "GEO_600": "GEO600",
    "H1": "HANFORD",
    "H2": "HANFORD",
    "LHO_4k": "HANFORD",
    "LHO_2k": "HANFORD",
    "K1": "KAGRA",
    "KAGRA": "KAGRA",
    "L1": "LIVINGSTON",
    "LLO_4k": "LIVINGSTON",
    "V1": "VIRGO",
    "VIRGO": "VIRGO",
}


_TEMPO2_MSG_RE = re.compile(r"^\s*\[[^\]\s]+\.[A-Za-z+]+:\d+\]")
try:
    _LIBC = ctypes.CDLL(None)
    _LIBC.fflush.argtypes = [ctypes.c_void_p]
    _LIBC.fflush.restype = ctypes.c_int
except Exception:
    _LIBC = None


def gcd_array(denominators):
    """
    Function to calculate the greatest common divisor of a list of values.
    """

    if not isinstance(denominators, (tuple, list, np.ndarray)):
        raise TypeError("Must have a list or array")

    denoms = np.asarray(denominators).flatten()  # 1d array
    denoms = denoms.astype(int)

    if len(denoms) < 2:
        raise ValueError("Must have more than two values")

    return reduce(lambda a, b: gcd(a, b), denoms)


def is_par_file(parfile):
    """
    Check if a TEMPO-style pulsar parameter file is valid.

    Parameters
    ----------
    parfile: str, os.PathLike, StringIO
        The path to a file.

    Returns
    -------
    ispar: bool
        Returns True is if it is a valid parameter file.
    """

    try:
        psr = PulsarParameters(parfile)
    except (ValueError, IOError):
        return False

    # file must contain a frequency, right ascension, declination and
    # pulsar name
    if (
        psr["F"] is None
        or (psr["RAJ"] is None and psr["RA"] is None)
        or (psr["DECJ"] is None and psr["DEC"] is None)
        or get_psr_name(psr) is None
    ):
        return False
    else:
        return True


def get_psr_name(psr):
    """
    Get the pulsar name from the Tempo(2)-style parameter files by trying the
    keys "PSRJ", "PSRB", "PSR", and "NAME" in that order of precedence.

    Parameters
    ----------
    psr: PulsarParameter
        A :class:`~cwinpy.parfile.PulsarParameters` object

    Returns
    -------
    name: str
        The string containing the name or None if not found.
    """

    for name in ["PSRJ", "PSRB", "PSR", "NAME"]:
        if psr[name] is not None:
            return psr[name]

    return None


def is_valid_psr_name(
    name: str,
    allowed_names: list = ["psr", "pulsar", "hwinj", "crab", "vela"],
) -> bool:
    """
    Check if a string seems like it contains a valid pulsar name. If the string
    starts with a "B" or "J" followed by 4 numbers (less than 2400), then a "+"
    or "-", followed by 2 numbers (less than 90), it is considered a valid.
    Otherwise, if it contains one of the user defined allowed names it is
    considered valid.

    Parameters
    ----------
    name: str
        The string to check for pulsar name-likeness. If a non-string type is
        passed the function will return False rather than raise a TypeError.
    allowed_names: list
        A list of allowed strings that are also considered value is the
        ``name`` contains them in a case insensitive way.
    """

    if not isinstance(name, str):
        return False

    if name.startswith(("B", "J")):
        try:
            if int(name[1:5]) < 2400 and name[5] in ("+", "-") and int(name[6:8]) <= 90:
                return True
        except (ValueError, IndexError):
            pass

    for a in allowed_names:
        if a.lower() in name.lower():
            return True

    return False


def int_to_alpha(pos, case="upper"):
    """
    For an integer number generate a corresponding alphabetical string
    following the mapping: 1 -> "A", 2 -> "B", ..., 27 -> "AA", 28 -> "AB", ...

    Parameters
    ----------
    pos: int
        A positive integer greater than 0.
    case: str
        Set whether to use upper or lower case. Default is "upper".

    Returns
    -------
    alpha: str
        The alphabetical equivalent
    """

    if case == "lower":
        alphas = list(string.ascii_lowercase)
    else:
        alphas = list(string.ascii_uppercase)

    if not isinstance(pos, int):
        raise TypeError("Value must be an integer")

    if pos < 1:
        raise ValueError("Value must be greater than zero")

    count = pos - 1
    result = ""
    while count >= 0:
        result = alphas[int(count) % len(alphas)] + result
        count /= len(alphas)
        count -= 1

    return result


def ellipticity_to_q22(epsilon, units=False):
    r"""
    Convert the fiducial ellipticity :math:`\\varepsilon` to the mass
    quadrupole :math:`Q_{22}` (in units of kg m\ :sup:`2`) via (see, e.g.,
    Equation A3 of [1]_):

    .. math::

        Q_{22} = \\varepsilon I_{38} \\sqrt{\\frac{15}{8\\pi}},

    where :math:`I_{38} = 10^{38}` kg m\ :sup:`2` is the canonical moment of
    inertia of the star.


    Parameters
    ----------
    epsilon: float, array_like
        A value, or array of values, of the mass quadrupole.
    units: bool
        If True add units to the output.

    Returns
    -------
    q22: float, array_like
        A value, or array of values, of the mass quadrupole.
    """

    if isinstance(epsilon, float):
        q22 = epsilon * 1e38 * np.sqrt(15.0 / (8.0 * np.pi))
    else:
        q22 = np.array(epsilon) * 1e38 * np.sqrt(15.0 / (8.0 * np.pi))

    if units:
        # add units
        return q22 * u.kg * u.m**2
    else:
        return q22


def q22_to_ellipticity(q22):
    r"""
    Convert mass quadrupole :math:`Q_{22}` (in units of kg m\ :sup:`2`) to
    fidicual ellipticity via (see, e.g., Equation A3 of [1]_):

    .. math::

        \\varepsilon = \\frac{Q_{22}}{I_{38}}\\sqrt{\\frac{8\\pi}{15}},

    where :math:`I_{38} = 10^{38}` kg m\ :sup:`2` is the canonical moment of
    inertia of the star.

    Parameters
    ----------
    q22: float, array_like
        A value, or array of values, of the mass quadrupole.

    Returns
    -------
    ellipticity: float, array_like
        A value, or array of values, of the fiducial ellipticity.
    """

    if isinstance(q22, list):
        ellipticity = (np.array(q22) / 1e38) * np.sqrt(8.0 * np.pi / 15.0)
    else:
        ellipticity = (q22 / 1e38) * np.sqrt(8.0 * np.pi / 15.0)

    if hasattr(q22, "value"):
        # remove units if value/array has astropy units
        return ellipticity.value
    else:
        return ellipticity


def lalinference_to_bilby_result(postfile):
    """
    Convert LALInference-derived pulsar posterior samples file, as created by
    ``lalpulsar_parameter_estimation_nested``, into a
    :class:`bilby.core.result.Result` object.

    Parameters
    ----------
    postfile: str
        The path to a posterior samples file.

    Returns
    -------
    result:
        The results as a :class:`bilby.core.result.Result` object
    """

    import h5py
    from bilby.core.result import Result
    from lalinference import bayespputils as bppu
    from pandas import DataFrame

    try:
        peparser = bppu.PEOutputParser("hdf5")
        nsResultsObject = peparser.parse(postfile)
        pos = bppu.Posterior(nsResultsObject, SimInspiralTableEntry=None)
    except Exception as e:
        raise IOError(f"Could not import posterior samples from {postfile}: {e}")

    # remove any unchanging variables and randomly shuffle the rest
    pnames = pos.names
    nsamps = len(pos[pnames[0]].samples)
    permarr = np.arange(nsamps)
    np.random.shuffle(permarr)

    posdict = {}
    for pname in pnames:
        # ignore if all samples are the same
        if not pos[pname].samples.tolist().count(pos[pname].samples[0]) == len(
            pos[pname].samples
        ):
            # shuffle and store
            posdict[pname] = pos[pname].samples[permarr, 0]

    # get evidence values from HDF5 file
    logZ = None
    logZn = None
    logbayes = None
    try:
        hdf = h5py.File(postfile, "r")
        a = hdf["lalinference"]["lalinference_nest"]
        logZ = a.attrs["log_evidence"]
        logZn = a.attrs["log_noise_evidence"]
        logbayes = logZ - logZn
        hdf.close()
    except KeyError:
        pass

    return Result(
        posterior=DataFrame(posdict),
        log_evidence=logZ,
        log_noise_evidence=logZn,
        log_bayes_factor=logbayes,
    )


def draw_ra_dec(n=1, eqhemi=None, eclhemi=None):
    """
    Draw right ascension and declination values uniformly on the sky or
    uniformly from a single equatorial or ecliptic hemisphere.

    Parameters
    ----------
    n: int
        The number of points to draw on the sky.
    eqhemi: str
        A string that this either "north" or "south" to restrict drawn points
        to a single equatorial hemisphere.
    eclhemi: str
        A string that this either "north" or "south" to restrict drawn points
        to a single ecliptic hemisphere.

    Returns
    -------
    radec: tuple
        A tuple containing the pair of values (ra then dec) or a pair of NumPy
        arrays containing the values.
    """

    # check hemisphere arguments are valid
    for hemi in [eqhemi, eclhemi]:
        if hemi is not None:
            if not isinstance(hemi, str):
                raise TypeError("hemisphere arguments must be a string")
            elif hemi.lower() != "north" and hemi.lower() != "south":
                raise ValueError("hemisphere argument must be 'north' or 'south'")

    # draw points
    rng = np.random.default_rng()
    lon = rng.uniform(0.0, 2.0 * np.pi, n)
    lat = np.arcsin(2.0 * rng.uniform(0, 1, n) - 1.0)

    if eclhemi is None and eqhemi is not None:
        # get points from one hemisphere if required
        lat = np.abs(lat) if eqhemi.lower() == "north" else -np.abs(lat)
    elif eclhemi is not None:
        # get points from one hemisphere
        lat = np.abs(lat) if eclhemi.lower() == "north" else -np.abs(lat)

        # convert to right ascension and declination
        pos = SkyCoord(lon, lat, unit="rad", frame="barycentrictrueecliptic")
        lon = pos.icrs.ra.rad
        lat = pos.icrs.dec.rad

    return (lon[0], lat[0]) if n == 1 else (lon, lat)


def overlap(pos1, pos2, f0, T, t0=1000000000, dt=60, det="H1"):
    """
    Calculate the overlap (normalised cross-correlation) between a heterodyned
    signal at one position and a signal re-heterodyned assuming a different
    position. This will assume a circularly polarised signal

    Parameters
    ----------
    pos1: SkyCoord
        The sky position, as an :class:`astropy.coordinates.SkyCoord` object,
        of the heterodyned signal.
    pos2: SkyCoord
        Another position at which the signal has been re-heterodyned.
    f0: int, float
        The signal frequency
    T: int, float
        The signal duration (seconds)
    t0: int, float
        The GPS start time of the signal (default is 1000000000)
    dt: int, float
        The time steps over which to calculate the signal.
    det: str
        A detector name, e.g., "H1" (the default).

    Returns
    -------
    overlap: float
        The fractional overlap between the two models.
    """

    from .signal import HeterodynedCWSimulator

    # set up a pulsar
    p1 = PulsarParameters()
    p1["H0"] = 1.0
    p1["IOTA"] = 0.0
    p1["PSI"] = 0.0
    p1["PHI0"] = 0.0
    p1["F"] = [float(f0)]
    p1["RAJ"] = pos1.ra.rad
    p1["DECJ"] = pos1.dec.rad

    # set the times at which to calculate the model
    times = np.arange(t0, t0 + T, dt)

    het = HeterodynedCWSimulator(par=p1, det=det, times=times)

    # calculate the model at pos1
    hetmodel = het.model()

    denom = abs(np.vdot(hetmodel, hetmodel).real)

    p2 = deepcopy(p1)
    p2["RAJ"] = pos2.ra.rad
    p2["DECJ"] = pos2.dec.rad

    # calculate the model re-heterodyned at pos2
    hetmodel2 = het.model(newpar=p2, updateSSB=True)

    # get the overlap
    numer = abs(np.vdot(hetmodel, hetmodel2).real)

    # the fractional overlap
    overlap = numer / denom

    return overlap


def initialise_ephemeris(
    ephem="DE405",
    units="TCB",
    earthfile=None,
    sunfile=None,
    ssonly=False,
    timeonly=False,
    filenames=False,
):
    """
    Read and return solar system ephemeris and time coordinate data.
    If files are provided these will be used and read. If not provided then,
    using supplied ``ephem`` and ``units`` values, it will first attempt to
    find files locally (either in your current path or in a path supplied by
    a ``LAL_DATA_PATH`` environment variable), and if not present will then
    attempt to download the files from a repository.

    To do: Add the ability to create ephemeris files using astropy.

    Parameters
    ----------
    earthfile: str
        A file containing the Earth's position/velocity ephemeris
    sunfile: str
        A file containing the Sun's position/velocity ephemeris
    ephem: str
        The JPL ephemeris name, e.g., DE405
    units: str
        The time coordinate system, which can be either "TDB" or "TCB" (TCB is
        the default).
    ssonly: bool
        If True only return the initialised solar system ephemeris data.
        Default is False.
    timeonly: bool
        If True only return the initialised time correction ephemeris data.
        Default is False.
    filenames: bool
        If True return the paths to the ephemeris files. Default is False.

    Returns
    -------
    edat, sdat, filenames:
        The LAL EphemerisData object and TimeCorrectionData object.
    """

    filepaths = []

    if not timeonly:
        # check whether reading from a given file
        if earthfile is not None and sunfile is not None:
            try:
                with MuteStream():
                    # get full file path
                    earthf = lalpulsar.PulsarFileResolvePath(earthfile)
                    sunf = lalpulsar.PulsarFileResolvePath(sunfile)
                    edat = lalpulsar.InitBarycenter(earthf, sunf)

            except RuntimeError as e:
                raise IOError("Could not read in ephemeris files: {}".format(e))
        else:
            try:
                edat = lal_ephemeris_data(jplde=ephem)
            except Exception as e:
                raise IOError("Could not read in ephemeris files: {}".format(e))

        filepaths = [edat.filenameE, edat.filenameS]

        if ssonly:
            return (edat, filepaths) if filenames else edat

    try:
        tdat = lal_time_ephemeris_data(units=units)
    except Exception as e:
        raise IOError("Could not read in time correction file: {}".format(e))

    filepaths.append(time_ephemeris_path(units=units, string=True))

    if timeonly:
        return (tdat, filepaths) if filenames else tdat
    else:
        return (edat, tdat, filepaths) if filenames else (edat, tdat)


def check_for_tempo2():
    """
    Check whether the `libstempo <https://github.com/vallis/libstempo>`_
    package (v2.4.2 or greater), and therefore also TEMPO2, is available.
    """

    from packaging import version

    try:
        import libstempo

        hastempo2 = (
            True
            if version.parse(libstempo.__version__) >= version.parse("2.4.2")
            else False
        )
    except ImportError:
        hastempo2 = False

    return hastempo2


def tempopulsar_wrapper(**kwargs):
    """
    Create a :class:`libstempo.tempopulsar` object with atmospheric refraction
    and solar-wind delays disabled via a temporary ``.par`` file.
    """

    if not check_for_tempo2():
        return None

    if (parfile := kwargs.pop("parfile", None)) is None:
        raise ValueError("No par file has been given")

    from libstempo import tempopulsar

    # read lines from PulsarParameters or file path
    if isinstance(parfile, PulsarParameters):
        lines = parfile.pp_to_str().splitlines(keepends=True)
    elif isinstance(parfile, (str, os.PathLike)):
        with open(parfile, "r", encoding="utf-8") as fpin:
            lines = fpin.readlines()
    else:
        raise TypeError("parfile must be a path or PulsarParameters object")

    fd, tmppath = mkstemp(suffix=".par", text=True)

    try:
        # write temporary .par file with troposphere and solar wind disabled
        with os.fdopen(fd, "w", encoding="utf-8") as fpout:
            for line in lines:
                tokens = line.split()
                if tokens and tokens[0].upper() in (
                    "CORRECT_TROPOSPHERE",
                    "NE_SW",
                    "NE_SW1",
                    "NE_SW2",
                ):
                    continue
                fpout.write(line if line.endswith("\n") else f"{line}\n")

            fpout.write("CORRECT_TROPOSPHERE N\n")
            fpout.write("NE_SW 0\n")

        tpsr = tempopulsar(parfile=tmppath, **kwargs)
    finally:
        if os.path.exists(tmppath):
            os.remove(tmppath)

    return tpsr


def relative_topdir(
    path, reference, no_symlinks: bool = False, is_parent: bool = False
):
    """
    Returns the top-level directory name of a path relative to a reference.
    """

    if no_symlinks and Path(path).is_symlink():
        # fail if path is a symlink
        raise ValueError(
            f"{path} is a symlink. Please move an actual copy into the {reference} path."
        )

    if is_parent and Path(reference) not in Path(path).parents:
        # fail if the reference is not a parent of the path
        raise ValueError(
            f"{reference} must be a parent directory of {path}. Please move {path} into {reference}."
        )

    try:
        return os.path.relpath(Path(path).resolve(), Path(reference).resolve())
    except ValueError as exc:
        exc.args = (f"cannot format {path} relative to {reference}",)
        raise


def sighandler(signum, frame):
    # perform periodic eviction with exit code 77
    # see https://git.ligo.org/lscsoft/bilby_pipe/-/commit/c63c3e718f20ce39b0340da27fb696c49409fcd8  # noqa: E501
    sys.exit(CHECKPOINT_EXIT_CODE)


def _c_fflush():
    # flush all open C stdio streams
    if _LIBC is not None:
        _LIBC.fflush(None)


class MuteStream:
    """
    Context manager used to mute output from a stream (e.g., ``stderr`` or
    ``stdout``), or to capture and filter routine Tempo2 C/C++ diagnostic
    messages while forwarding unexpected output to ``sys.stderr``.

    Parameters
    ----------
    stream: file-like, optional
        The stream to be muted when ``tempo2=False``. Defaults to
        ``sys.stderr``.
    tempo2: bool, optional
        If ``True``, capture both OS-level ``stdout`` and ``stderr``, suppress
        TEMPO2 ``[file.C:line]`` diagnostic lines, and forward any other
        non-empty output to ``sys.stderr``. Defaults to ``False``.
    enabled: bool, optional
        Set to ``False`` to make the context manager a no-op. Defaults to
        ``True``.
    """

    def __init__(self, stream=None, tempo2=False, enabled=True):
        # skip fd redirection inside Jupyter notebooks (ipykernel)
        self.in_notebook = "ipykernel" in sys.modules
        self.origstream = sys.stderr if stream is None else stream
        self.tempo2 = bool(tempo2)
        self.enabled = bool(enabled)

        self._active = False
        self._saved_fds = []
        self._cap_file = None
        self._devnull = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, exc_traceback):
        self.stop()

    def start(self):
        """
        Start muting or capturing the target stream(s).
        """

        if not self.enabled or self.in_notebook or self._active:
            return

        if self.tempo2:
            try:
                stdout_fd = sys.stdout.fileno()
                stderr_fd = sys.stderr.fileno()
            except (AttributeError, io.UnsupportedOperation, OSError):
                return

            sys.stdout.flush()
            sys.stderr.flush()
            _c_fflush()

            target_fds = (
                [stdout_fd, stderr_fd] if stderr_fd != stdout_fd else [stdout_fd]
            )
            saved = []
            cap_file = TemporaryFile(mode="w+b")
            try:
                for fd in target_fds:
                    saved.append((os.dup(fd), fd))
                for _, fd in saved:
                    os.dup2(cap_file.fileno(), fd)
            except Exception:
                for sfd, _ in saved:
                    os.close(sfd)
                cap_file.close()
                raise

            self._cap_file = cap_file
            self._saved_fds = saved
            self._active = True
        else:
            try:
                orig_fd = self.origstream.fileno()
            except (AttributeError, io.UnsupportedOperation, OSError):
                return

            self.origstream.flush()
            _c_fflush()

            saved_fd = os.dup(orig_fd)
            devnull = open(os.devnull, "wb")
            try:
                os.dup2(devnull.fileno(), orig_fd)
            except Exception:
                os.close(saved_fd)
                devnull.close()
                raise

            self._devnull = devnull
            self._saved_fds = [(saved_fd, orig_fd)]
            self._active = True

    def stop(self):
        """
        Restore the original stream(s) and emit any unfiltered output.
        """

        if not self._active:
            return

        captured = ""
        try:
            if self.tempo2:
                sys.stdout.flush()
                sys.stderr.flush()
            else:
                self.origstream.flush()
            _c_fflush()
        finally:
            for saved_fd, target_fd in self._saved_fds:
                try:
                    os.dup2(saved_fd, target_fd)
                finally:
                    os.close(saved_fd)
            self._saved_fds = []
            self._active = False

            if self._devnull is not None:
                self._devnull.close()
                self._devnull = None

            if self._cap_file is not None:
                try:
                    self._cap_file.seek(0)
                    captured = self._cap_file.read().decode("utf-8", errors="replace")
                finally:
                    self._cap_file.close()
                    self._cap_file = None

        if self.tempo2 and captured:
            for line in captured.splitlines(keepends=True):
                if line.strip() and not _TEMPO2_MSG_RE.match(line):
                    sys.stderr.write(line)
            sys.stderr.flush()


def parse_args(input_args, parser):
    """
    Parse an argument list using parser generated by create_parser(). This
    function is based on the bilby_pipe.utils.parse_args function from the
    bilby_pipe package.

    Parameters
    ----------
    input_args: list
        A list of arguments

    Returns
    -------
    args: argparse.Namespace
        A simple object storing the input arguments
    unknown_args: list
        A list of any arguments in `input_args` unknown by the parser

    """

    if len(input_args) == 0:
        raise IOError("No command line arguments provided")

    ini_file = input_args[0]
    if os.path.isfile(ini_file) is False:
        if os.path.isfile(os.path.basename(ini_file)):
            input_args[0] = os.path.basename(ini_file)

    args, unknown_args = parser.parse_known_args(input_args)
    return args, unknown_args


def convert_string_to_dict(string, key=None):
    """
    Convert a string repr of a string to a python dictionary. This is based on
    bilby_pipe.utils.convert_string_to_dict from the bilby_pipe package.

    Parameters
    ----------
    string: str
        The string to convert
    key: str (None)
        A key, used for debugging
    """

    if string == "None":
        return None

    string = strip_quotes(string)
    # Convert equals to colons
    string = string.replace("=", ":")
    string = string.replace(" ", "")

    string = re.sub(r'([A-Za-z/\.0-9\-\+][^\[\],:"}]*)', r'"\g<1>"', string)

    # Force double quotes around everything
    string = string.replace('""', '"')

    # Evaluate as a dictionary of str: str
    try:
        dic = ast.literal_eval(string)
        if isinstance(dic, str):
            raise TypeError(f"Unable to format {string} into a dictionary")
    except (ValueError, SyntaxError) as e:
        if key is not None:
            raise TypeError(f"Error {e}. Unable to parse {key}: {string}")
        else:
            raise TypeError(f"Error {e}. Unable to parse {string}")

    # Convert values to bool/floats/ints where possible
    dic = convert_dict_values_if_possible(dic)

    return dic


def convert_dict_values_if_possible(dic):
    """
    Taken from bilby_pipe.utils.convert_dict_values_if_possible from the
    bilby_pipe package.
    """

    for key in dic:
        if isinstance(dic[key], str) and dic[key].lower() == "true":
            dic[key] = True
        elif isinstance(dic[key], str) and dic[key].lower() == "false":
            dic[key] = False
        elif isinstance(dic[key], str):
            dic[key] = string_to_int_float(dic[key])
        elif isinstance(dic[key], dict):
            dic[key] = convert_dict_values_if_possible(dic[key])
    return dic


def strip_quotes(string):
    """
    Taken from bilby_pipe.utils.strip_quotes from the bilby_pipe package.
    """

    try:
        return string.replace('"', "").replace("'", "")
    except AttributeError:
        return string


def string_to_int_float(s):
    """
    Taken from bilby_pipe.utils.string_to_int_float from the bilby_pipe
    package.
    """

    try:
        return int(s)
    except ValueError:
        try:
            return float(s)
        except ValueError:
            return s
