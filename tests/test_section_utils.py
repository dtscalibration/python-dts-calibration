import numpy as np
import pytest
import xarray as xr

from dtscalibration.calibration.section_utils import validate_no_overlapping_sections
from dtscalibration.calibration.section_utils import validate_sections
from dtscalibration.calibration.section_utils import validate_sections_definition
from dtscalibration.dts_accessor_utils import suggest_cable_shift_double_ended
from dtscalibration.variance_stokes import variance_stokes_constant


def _make_section_dataset(x: np.ndarray) -> xr.Dataset:
    time = np.array([0, 1])
    return xr.Dataset(
        {
            "cold": (("time",), np.array([0.0, 0.1])),
            "warm": (("time",), np.array([30.0, 30.1])),
        },
        coords={"x": x, "time": time},
    )


def _make_double_ended_dataset(x: np.ndarray, true_shift: int) -> xr.Dataset:
    """Create a synthetic double-ended DTS dataset with a known channel shift.

    When shifted by ``true_shift`` via ``shift_double_ended``, the forward and
    backward log-ratios ``log(st/ast)`` and ``log(rst/rast)`` share the exact
    same spatially varying temperature profile, leaving a purely linear
    attenuation profile ``att = (i_b - i_f) / 2`` with minimal derivatives.
    """
    nx = x.size
    nt = 2
    idx = np.arange(nx, dtype=float)
    # Sharp non-monotonic temperature features so misaligned shifts have high derivative error
    temp_feature = np.sin(0.25 * idx) + 0.5 * np.cos(0.6 * idx)
    alpha = 0.002 * idx

    i_f = np.repeat((temp_feature - alpha)[:, None], nt, axis=1)
    # Build reverse log-ratio so that aligning with `true_shift` cancels temp_feature
    shifted_idx = np.arange(nx, dtype=float) + true_shift
    temp_rev = np.sin(0.25 * shifted_idx) + 0.5 * np.cos(0.6 * shifted_idx)
    alpha_rev = 0.002 * shifted_idx
    i_b = np.repeat((temp_rev + alpha_rev)[:, None], nt, axis=1)

    ast = np.full((nx, nt), 100.0)
    st = ast * np.exp(i_f)
    rast = np.full((nx, nt), 100.0)
    rst = rast * np.exp(i_b)

    return xr.Dataset(
        {
            "st": (("x", "time"), st),
            "ast": (("x", "time"), ast),
            "rst": (("x", "time"), rst),
            "rast": (("x", "time"), rast),
        },
        coords={"x": x, "time": np.arange(nt)},
    )


def test_validate_no_overlapping_sections_rejects_shared_boundary_coordinates():
    ds = _make_section_dataset(np.arange(0.0, 51.0, 1.0))
    touching = {"cold": [slice(0.0, 17.0)], "warm": [slice(17.0, 34.0)]}

    # Boundary 17.0 exists in ds.x -> right-inclusive selection would double-count it
    with pytest.raises(AssertionError, match="sharing x-coordinates"):
        validate_no_overlapping_sections(touching, x_coords=ds.x)

    with pytest.raises(AssertionError, match="sharing x-coordinates"):
        validate_sections(ds, touching)

    # Touching stretches inside the same section sharing a coordinate are rejected
    same_section_touching = {"cold": [slice(0.0, 10.0), slice(10.0, 20.0)]}
    with pytest.raises(AssertionError, match="sharing x-coordinates"):
        validate_sections(ds, same_section_touching)

    # Touching slices whose boundary is NOT in ds.x select disjoint coordinates
    ds_no_boundary = _make_section_dataset(np.linspace(0.0, 100.0, 100))
    validate_sections(
        ds_no_boundary,
        {"cold": [slice(0.0, 50.0)], "warm": [slice(50.0, 100.0)]},
    )

    # variance_stokes_constant also rejects shared boundary coordinates on st.x
    st = xr.DataArray(
        np.ones((ds.x.size, 2)),
        dims=("x", "time"),
        coords={"x": ds.x, "time": ds.time},
    )
    acq = xr.DataArray(np.ones(2), dims=("time",), coords={"time": ds.time})
    with pytest.raises(AssertionError, match="sharing x-coordinates"):
        variance_stokes_constant(st, touching, acq)


def test_validate_no_overlapping_sections_rejects_overlapping_and_accepts_disjoint():
    validate_no_overlapping_sections({})
    validate_no_overlapping_sections({"cold": []})
    validate_no_overlapping_sections(
        {"cold": [slice(0.0, 10.0), slice(20.0, 30.0)], "warm": [slice(11.0, 19.0)]}
    )

    with pytest.raises(AssertionError, match="overlapping stretches"):
        validate_no_overlapping_sections(
            {"cold": [slice(0.0, 15.0)], "warm": [slice(10.0, 20.0)]}
        )

    with pytest.raises(AssertionError, match="overlapping stretches"):
        validate_no_overlapping_sections(
            {"cold": [slice(0.0, 20.0)], "warm": [slice(0.0, 10.0)]}
        )

    # Duplicate or touching single-point slices always double-count that point
    with pytest.raises(AssertionError, match="overlapping stretches"):
        validate_no_overlapping_sections(
            {"cold": [slice(10.0, 10.0)], "warm": [slice(10.0, 10.0)]}
        )

    with pytest.raises(AssertionError, match="overlapping stretches"):
        validate_no_overlapping_sections(
            {"cold": [slice(0.0, 10.0)], "warm": [slice(10.0, 10.0)]}
        )


def test_validate_sections_rejects_malformed_slices():
    ds = _make_section_dataset(np.arange(0.0, 51.0, 1.0))

    # Reversed slice
    with pytest.raises(ValueError, match="start must be <= stop"):
        validate_sections(ds, {"cold": [slice(20.0, 10.0)]})

    with pytest.raises(ValueError, match="start must be <= stop"):
        validate_no_overlapping_sections({"cold": [slice(20.0, 10.0)]})

    # Single-point slice at an existing coordinate is allowed (e.g. 1-pixel section),
    # while a single-point slice missing from ds.x fails the non-empty check
    validate_sections(ds, {"cold": [slice(20.0, 20.0)]})
    with pytest.raises(AssertionError, match="not within the x-dimension"):
        validate_sections(ds, {"cold": [slice(20.5, 20.5)]})

    # NaN endpoint
    with pytest.raises(ValueError, match="start must be <= stop"):
        validate_sections(ds, {"cold": [slice(np.nan, 20.0)]})

    # Missing start or stop endpoint
    with pytest.raises(ValueError, match="both start and stop endpoints are required"):
        validate_sections(ds, {"cold": [slice(None, 20.0)]})

    with pytest.raises(ValueError, match="both start and stop endpoints are required"):
        validate_sections(ds, {"cold": [slice(10.0, None)]})

    # Non-slice stretch entry
    with pytest.raises(TypeError, match="must be slice objects"):
        validate_sections_definition({"cold": [(0.0, 10.0)]})  # type: ignore[list-item]


def test_validate_sections_rejects_out_of_range_and_empty_x():
    ds = _make_section_dataset(np.arange(0.0, 51.0, 1.0))

    # Exceeds x.max()
    with pytest.raises(ValueError, match="outside x-range"):
        validate_sections(ds, {"cold": [slice(45.0, 55.0)]})

    # Below x.min()
    with pytest.raises(ValueError, match="outside x-range"):
        validate_sections(ds, {"cold": [slice(-5.0, 10.0)]})

    # Valid exact-boundary slice passes
    validate_sections(ds, {"cold": [slice(0.0, 20.0)], "warm": [slice(30.0, 50.0)]})

    # Within [x.min(), x.max()] but selecting zero coordinate points
    coarse_ds = _make_section_dataset(np.array([0.0, 10.0, 20.0]))
    with pytest.raises(AssertionError, match="not within the x-dimension"):
        validate_sections(coarse_ds, {"cold": [slice(1.0, 9.0)]})

    # Empty x-coordinate
    empty_ds = _make_section_dataset(np.array([], dtype=float))
    with pytest.raises(ValueError, match="x-coordinate is empty"):
        validate_sections(empty_ds, {"cold": [slice(0.0, 10.0)]})


def test_suggest_cable_shift_double_ended_outside_default_range_raises():
    x = np.linspace(200.0, 400.0, 201)
    ds = _make_double_ended_dataset(x, true_shift=4)
    irange = np.arange(-10, 11)

    with pytest.raises(ValueError, match="No finite attenuation derivative values"):
        suggest_cable_shift_double_ended(ds, irange, plot_result=False)


def test_suggest_cable_shift_double_ended_custom_xmin_xmax_recovers_shift():
    x = np.linspace(200.0, 400.0, 201)
    for expected_shift in (-5, 0, 6):
        ds = _make_double_ended_dataset(x, true_shift=expected_shift)
        irange = np.arange(-10, 11)
        ishift1, ishift2 = suggest_cable_shift_double_ended(
            ds, irange, plot_result=False, xmin=210.0, xmax=390.0
        )
        assert ishift1 == expected_shift
        assert ishift2 == expected_shift


def test_suggest_cable_shift_double_ended_edge_cases():
    x = np.linspace(200.0, 400.0, 41)
    ds = _make_double_ended_dataset(x, true_shift=2)

    with pytest.raises(ValueError, match="irange must not be empty"):
        suggest_cable_shift_double_ended(
            ds, np.array([], dtype=int), plot_result=False, xmin=210.0, xmax=390.0
        )

    with pytest.raises(ValueError, match=r"xmin .* must be < xmax"):
        suggest_cable_shift_double_ended(
            ds, np.arange(-5, 6), plot_result=False, xmin=300.0, xmax=300.0
        )

    # Shifts exceeding cable length must be ignored (inf) instead of winning as 0.0
    irange_wide = np.array([-50, -2, 0, 2, 5, 50])
    ishift1, ishift2 = suggest_cable_shift_double_ended(
        ds, irange_wide, plot_result=False, xmin=220.0, xmax=380.0
    )
    assert ishift1 == 2
    assert ishift2 == 2

    # All-NaN data inside (xmin, xmax) raises ValueError instead of returning irange[0]
    ds_nan = ds.copy(deep=True)
    ds_nan["st"].values[:] = np.nan
    with pytest.raises(ValueError, match="No finite attenuation derivative values"):
        suggest_cable_shift_double_ended(
            ds_nan, np.arange(-3, 4), plot_result=False, xmin=210.0, xmax=390.0
        )
