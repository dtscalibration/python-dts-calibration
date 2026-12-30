import xarray as xr
import yaml


def _validate_slice(section_name: str, stretch: slice) -> None:
    """Validate that a section slice has ordered, non-None start and stop bounds."""
    if not isinstance(stretch, slice):
        raise TypeError(
            f"Section {section_name!r} entries must be slice objects, "
            f"got {type(stretch).__name__}"
        )
    if stretch.start is None or stretch.stop is None:
        raise ValueError(
            f"Section {section_name!r} slice {stretch}: "
            "both start and stop endpoints are required"
        )
    if not (stretch.start <= stretch.stop):
        raise ValueError(
            f"Section {section_name!r} slice {stretch}: start must be <= stop"
        )


def set_sections(ds: xr.Dataset, sections: dict[str, list[slice]]):
    ds.attrs["_sections"] = yaml.dump(sections)


def set_matching_sections(ds: xr.Dataset, matching_sections: dict[str, list[slice]]):
    ds.attrs["_matching_sections"] = yaml.dump(matching_sections)


def validate_no_overlapping_sections(
    sections: dict[str, list[slice]],
    x_coords: xr.DataArray | None = None,
):
    """Check if the sections do not overlap.

    When ``x_coords`` is provided, touching slice boundaries (``stop_i == start_{i+1}``)
    are also rejected whenever a coordinate in ``x_coords`` falls on the shared
    boundary, preventing right-inclusive xarray selection from double-counting
    that coordinate.

    Parameters
    ----------
    sections : dict[str, list[slice]]
        The keys of the dictionary are the names of the sections.
        The values are lists of slice objects.
    x_coords : xr.DataArray, optional
        The ``x`` coordinate array used to detect boundary coordinates shared
        between touching slices under xarray's right-inclusive selection.

    Returns:
    --------
    None

    Raises:
    ------
    AssertionError
        If the sections overlap or share any coordinate in ``x_coords``.
    TypeError
        If any stretch is not a slice object.
    ValueError
        If any slice has missing endpoints or ``start > stop``.
    """
    all_stretches: list[slice] = []

    for k, v in sections.items():
        for vi in v:
            _validate_slice(k, vi)
            all_stretches.append(vi)

    all_start_stop = sorted(
        ((stretch.start, stretch.stop) for stretch in all_stretches),
        key=lambda pair: (pair[0], pair[1]),
    )
    for (start_a, stop_a), (start_b, stop_b) in zip(
        all_start_stop[:-1], all_start_stop[1:]
    ):
        assert stop_a < start_b or (
            stop_a == start_b and start_a < stop_a and start_b < stop_b
        ), "Sections contain overlapping stretches"

    if x_coords is not None:
        seen_coords: set[float] = set()
        for stretch in all_stretches:
            selected = set(x_coords.sel(x=stretch).values.tolist())
            overlap = seen_coords.intersection(selected)
            assert not overlap, (
                "Sections contain overlapping stretches sharing x-coordinates "
                f"{sorted(overlap)}"
            )
            seen_coords.update(selected)


def validate_sections_definition(sections: dict[str, list[slice]]):
    """Check if the sections are defined correctly.

    The sections are defined correctly if:
        - The keys of the sections-dictionary are strings (assertion)
        - The values of the sections-dictionary are lists of slice objects
          with non-None ``start <= stop`` bounds.

    Parameters
    ----------
    sections : dict[str, list[slice]]
        The keys of the dictionary are the names of the sections.
        The values are lists of slice objects.

    Returns:
    --------
    None

    Raises:
    ------
    AssertionError
        If the sections dictionary structure is invalid.
    TypeError
        If any stretch entry is not a slice object.
    ValueError
        If any slice has missing endpoints or ``start > stop``.
    """
    assert isinstance(sections, dict)

    for k, v in sections.items():
        assert isinstance(k, str), (
            "The keys of the sections-dictionary should be strings"
        )

        assert isinstance(v, (list, tuple)), (
            "The values of the sections-dictionary should be lists of slice objects."
        )

        for vi in v:
            _validate_slice(k, vi)


def validate_sections(ds: xr.Dataset, sections: dict[str, list[slice]]):
    """Check if the sections are valid.

    The sections are valid if:
        - The keys of the sections-dictionary refer to a valid timeserie
          already stored in ds.data_vars (assertion)
        - The values of the sections-dictionary are lists of slice objects
          with non-None ``start <= stop`` bounds
        - Each slice lies within ``[ds.x.min(), ds.x.max()]`` and selects at
          least one coordinate along ``x``
        - The slices do not overlap or share any coordinate in ``ds.x``
          (assertion).

    Parameters
    ----------
    ds : xr.Dataset
        The dataset that contains the timeseries that are referred to in
        the sections-dictionary.
    sections : dict[str, list[slice]]
        The keys of the dictionary are the names of the sections.
        The values are lists of slice objects.

    Returns:
    --------
    None

    Raises:
    ------
    AssertionError
        If the sections dictionary structure, data variables, or non-overlap
        checks fail.
    TypeError
        If any stretch entry is not a slice object.
    ValueError
        If any slice has missing endpoints, ``start > stop``, or extends
        outside ``[ds.x.min(), ds.x.max()]``.
    """
    validate_sections_definition(sections=sections)

    if ds.x.size == 0:
        raise ValueError("Dataset x-coordinate is empty")

    x_min = float(ds.x.min())
    x_max = float(ds.x.max())

    for k, v in sections.items():
        assert k in ds.data_vars, (
            "The keys of the "
            "sections-dictionary should "
            "refer to a valid timeserie "
            "already stored in "
            "ds.data_vars "
        )

        for vi in v:
            if not (x_min <= vi.start and vi.stop <= x_max):
                raise ValueError(
                    f"Section {k!r} slice {vi} outside x-range [{x_min}, {x_max}]"
                )
            assert ds.x.sel(x=vi).size > 0, (
                f"Better define the {k} section. You tried {vi}, "
                "which is not within the x-dimension"
            )

    validate_no_overlapping_sections(sections=sections, x_coords=ds.x)


def ufunc_per_section(
    ds: xr.Dataset,
    sections,
    func=None,
    label=None,
    subtract_from_label=None,
    temp_err=False,
    x_indices=False,
    ref_temp_broadcasted=False,
    calc_per="stretch",
    **func_kwargs,
):
    """User function applied to parts of the cable. Super useful,
    many options and slightly
    complicated.

    The function `func` is taken over all the timesteps and calculated
    per `calc_per`. This
    is returned as a dictionary

    Parameters
    ----------
    sections : Dict[str, List[slice]], optional
        If `None` is supplied, `ds.sections` is used. Define calibration
        sections. Each section requires a reference temperature time series,
        such as the temperature measured by an external temperature sensor.
        They should already be part of the DataStore object. `sections`
        is defined with a dictionary with its keywords of the
        names of the reference temperature time series. Its values are
        lists of slice objects, where each slice object is a fiber stretch
        that has the reference temperature. Afterwards, `sections` is stored
        under `ds.sections`.
    func : callable, str
        A numpy function, or lambda function to apple to each 'calc_per'.
    label
    subtract_from_label
    temp_err : bool
        The argument of the function is label minus the reference
        temperature.
    x_indices : bool
        To retreive an integer array with the indices of the
        x-coordinates in the section/stretch. The indices are sorted.
    ref_temp_broadcasted : bool
    calc_per : {'all', 'section', 'stretch'}
    func_kwargs : dict
        Dictionary with options that are passed to func

    TODO: Spend time on creating a slice instead of appendng everything\
    to a list and concatenating after.

    Returns:
    --------

    Examples:
    ---------
    1. Calculate the variance of the residuals in the along ALL the\
    reference sections wrt the temperature of the water baths

    >>> tmpf_var = d.ufunc_per_section(sections, 
    >>>     func='var',
    >>>     calc_per='all',
    >>>     label='tmpf',
    >>>     temp_err=True)

    2. Calculate the variance of the residuals in the along PER\
    reference section wrt the temperature of the water baths

    >>> tmpf_var = d.ufunc_per_section(sections, 
    >>>     func='var',
    >>>     calc_per='stretch',
    >>>     label='tmpf',
    >>>     temp_err=True)

    3. Calculate the variance of the residuals in the along PER\
    water bath wrt the temperature of the water baths

    >>> tmpf_var = d.ufunc_per_section(sections, 
    >>>     func='var',
    >>>     calc_per='section',
    >>>     label='tmpf',
    >>>     temp_err=True)

    4. Obtain the coordinates of the measurements per section

    >>> locs = d.ufunc_per_section(sections, 
    >>>     func=None,
    >>>     label='x',
    >>>     temp_err=False,
    >>>     ref_temp_broadcasted=False,
    >>>     calc_per='stretch')

    5. Number of observations per stretch

    >>> nlocs = d.ufunc_per_section(sections, 
    >>>     func=len,
    >>>     label='x',
    >>>     temp_err=False,
    >>>     ref_temp_broadcasted=False,
    >>>     calc_per='stretch')

    6. broadcast the temperature of the reference sections to\
    stretch/section/all dimensions. The value of the reference\
    temperature (a timeseries) is broadcasted to the shape of self[\
    label]. The self[label] is not used for anything else.

    >>> temp_ref = d.ufunc_per_section(sections, 
    >>>     label='st',
    >>>     ref_temp_broadcasted=True,
    >>>     calc_per='all')

    7. x-coordinate index

    >>> ix_loc = d.ufunc_per_section(sections, x_indices=True)

    Note:
    ----
    If `self[label]` or `self[subtract_from_label]` is a Dask array, a Dask
    array is returned else a numpy array is returned
    """
    from dtscalibration.dts_accessor_utils import ufunc_per_section_helper

    dataarray = None if label is None else ds[label]

    if x_indices:
        x_coords = ds.x
        reference_dataset = None
    else:
        x_coords = None
        reference_dataset = {k: ds[k] for k in sections}

    return ufunc_per_section_helper(
        x_coords=x_coords,
        sections=sections,
        func=func,
        dataarray=dataarray,
        subtract_from_dataarray=subtract_from_label,
        reference_dataset=reference_dataset,
        subtract_reference_from_dataarray=temp_err,
        ref_temp_broadcasted=ref_temp_broadcasted,
        calc_per=calc_per,
        **func_kwargs,
    )
