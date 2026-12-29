import os
from socket import create_connection

import pytest
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import HTTPError as RequestsHTTPError
from requests.exceptions import Timeout as RequestsTimeout

from cwinpy.heterodyne import remote_frame_cache
from cwinpy.info import (
    HW_INJ,
    OSDF_GWOSC_DATA_SERVER,
    OSDF_GWOSC_DATA_TYPES,
    OSDF_GWOSC_FRAME_CHANNELS,
    RUNTIMES,
    is_hwinj,
)


def check_connection():
    try:
        with create_connection((OSDF_GWOSC_DATA_SERVER, 443), timeout=5):
            return True
    except OSError:
        return False


@pytest.mark.skipif(
    not check_connection(),
    reason="Could not establish connection to GWOSC frame server",
)
def test_frame_cache():
    """
    Test that OSDF frame caches can be found.
    """

    host = OSDF_GWOSC_DATA_SERVER

    for run in RUNTIMES:
        if run != "O3":
            # exclude full O3 as OSDF_GWOSC_DATA_TYPES contains O3a and O3b separately
            for det in RUNTIMES[run]:
                start, end = RUNTIMES[run][det]
                for rate in ["4k", "16k"]:
                    if rate in OSDF_GWOSC_DATA_TYPES[run]:
                        channel = OSDF_GWOSC_FRAME_CHANNELS[run][rate][det]
                        frtype = OSDF_GWOSC_DATA_TYPES[run][rate][det]

                        # get frame file cache
                        try:
                            cache = remote_frame_cache(
                                start,
                                end,
                                channel,
                                frametype=frtype,
                                host=host,
                                urltype="osdf",
                            )

                            # make sure a list of frame files has been produced
                            assert len(cache[det]) > 1
                        except RequestsHTTPError as exc:
                            if exc.response is None or exc.response.status_code >= 500:
                                pytest.skip(f"Server error from {host}: {exc}")
                            raise
                        except (
                            RequestsConnectionError,
                            RequestsTimeout,
                            OSError,
                        ) as exc:
                            pytest.skip(
                                f"Connection to {host} failed during query: {exc}"
                            )


def test_is_hwinj():
    """
    Test function that checks whether something is a hardware injection file.
    """

    # test incompatible type
    with pytest.raises(TypeError):
        is_hwinj(3.4)

    # test with random string
    assert not is_hwinj("blah")

    # test with current file
    assert not is_hwinj(__file__)

    # test actual HW injection pulsar name
    assert is_hwinj("PULSAR00")

    def idxS5(psr):
        return [
            i
            for i in range(len(HW_INJ["S5"]["hw_inj_files"]))
            if psr in HW_INJ["S5"]["hw_inj_files"][i]
        ][0]

    assert os.path.abspath(is_hwinj("PULSAR00", return_file=True)) == os.path.abspath(
        HW_INJ["S5"]["hw_inj_files"][idxS5("PULSAR00")]
    )

    # test with name of pulsar
    assert is_hwinj("JPULSAR14")

    def idxO1(psr):
        return [
            i
            for i in range(len(HW_INJ["O1"]["hw_inj_files"]))
            if psr in HW_INJ["O1"]["hw_inj_files"][i]
        ][0]

    assert os.path.abspath(is_hwinj("JPULSAR14", return_file=True)) == os.path.abspath(
        HW_INJ["O1"]["hw_inj_files"][idxO1("PULSAR14")]
    )

    # test with PulsarParameters object
    psr = HW_INJ["O2"]["hw_inj_parameters"][4]
    assert is_hwinj(psr)
    assert os.path.abspath(is_hwinj(psr, return_file=True)) == os.path.abspath(
        HW_INJ["O2"]["hw_inj_files"][4]
    )
