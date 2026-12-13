import warnings

import numpy as np
import chainladder as cl
import pytest

abc = cl.load_sample("abc")


def test_basic_bz():
    assert np.all(
        np.around(
            cl
            .BarnettZehnwirth(formula="C(origin)+C(development)")
            .fit(abc)
            .coef_.T.values,
            3,
        ).flatten()
        == np.array([
            11.837,
            0.179,
            0.345,
            0.378,
            0.405,
            0.427,
            0.431,
            0.66,
            0.963,
            1.157,
            1.278,
            0.251,
            -0.056,
            -0.449,
            -0.829,
            -1.169,
            -1.508,
            -1.798,
            -2.023,
            -2.238,
            -2.428,
        ])
    )


def test_multiple_triangle_exception():
    d = cl.load_sample("usauto")
    with pytest.raises(ValueError):
        cl.BarnettZehnwirth(formula="C(origin)+C(development)").fit(d)


def test_drops():
    """
    this function tests the passing in a basic drop_valuation
    """
    assert np.all(
        np.around(
            cl
            .BarnettZehnwirth(formula="C(development)", drop_valuation="1979")
            .fit_transform(abc)
            .ldf_.values,
            3,
        )
        == np.around(
            cl
            .BarnettZehnwirth(
                formula="C(development)",
                drop=[("1977", 36), ("1978", 24), ("1979", 12)],
            )
            .fit_transform(abc)
            .ldf_.values,
            3,
        )
    )
    assert np.all(
        np.around(
            cl
            .BarnettZehnwirth(formula="C(development)", drop_valuation="1979")
            .fit(abc)
            .triangle_ml_.values,
            3,
        )
        == np.around(
            cl
            .BarnettZehnwirth(
                formula="C(development)",
                drop=[("1977", 36), ("1978", 24), ("1979", 12)],
            )
            .fit(abc)
            .triangle_ml_.values,
            3,
        )
    )
    assert np.all(
        np.around(
            cl
            .BarnettZehnwirth(formula="C(development)", drop_valuation="1979")
            .fit(abc)
            .ldf_.values,
            3,
        )
        == np.around(
            cl
            .BarnettZehnwirth(
                formula="C(development)",
                drop=[("1977", 36), ("1978", 24), ("1979", 12)],
            )
            .fit(abc)
            .ldf_.values,
            3,
        )
    )


def test_bz_2008():
    """
    this function tests the drop parameter by recreating the example in the 2008 BZ paper, section 4.1
    """
    exposure = np.array([
        [2.2],
        [2.4],
        [2.2],
        [2.0],
        [1.9],
        [1.6],
        [1.6],
        [1.8],
        [2.2],
        [2.5],
        [2.6],
    ])
    abc_adj = abc / exposure

    origin_buckets = [0, 2, 3, 5]
    dev_buckets = [0, 1, 2, 5, 7, 10]
    val_buckets = [0, 7, 8, 11]

    model = cl.BarnettZehnwirth(
        drop=("1982", 72), alpha=origin_buckets, gamma=dev_buckets, iota=val_buckets
    ).fit(abc_adj)
    assert np.all(
        np.around(model.coef_.values, 4).flatten()
        == np.array([
            11.1579,
            0.1989,
            0.0703,
            0.0919,
            0.1871,
            -0.3771,
            -0.4465,
            -0.3727,
            -0.3154,
            0.0432,
            0.0858,
            0.1464,
        ])
    )


def _set_incremental(tri, origin, development, value):
    incr = tri.cum_to_incr().set_backend("numpy")
    values = incr.values.copy()
    values[
        0,
        0,
        list(incr.origin.astype(str)).index(origin),
        list(incr.development).index(development),
    ] = value
    incr.values = values
    return incr.incr_to_cum()


@pytest.mark.parametrize(
    "origin, development, value",
    [("1982", 84, None), ("1983", 48, 0.0)],
)
def test_bz_excludes_nonpositive_incrementals(raa, origin, development, value):
    """
    A zero or negative incremental has no log, so BarnettZehnwirth leaves it
    out of the fit with a warning (gh-1765). It used to enter the regression
    as log value 0 with weight 1, as if the incremental were 1. raa has the
    negative incremental -103 at 1982, age 84.
    """
    tri = raa if value is None else _set_incremental(raa, origin, development, value)
    formula = "C(origin)+C(development)"
    with pytest.warns(UserWarning, match=f"{origin}.*{development}"):
        model = cl.BarnettZehnwirth(formula=formula).fit(tri)
    dropped = cl.BarnettZehnwirth(formula=formula, drop=(origin, development)).fit(tri)
    np.testing.assert_allclose(model.coef_.values, dropped.coef_.values)


def test_bz_positive_incrementals_do_not_warn(raa):
    tri = _set_incremental(raa, "1982", 84, 103.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        cl.BarnettZehnwirth(formula="C(origin)+C(development)").fit(tri)
