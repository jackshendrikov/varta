import pytest

from varta.domain.scoring.baseline_cri import r018_single_bid, r048_proxy_flag, r048_upper_fence


def test_r018_when_method_or_count_missing_then_flag_is_undefined() -> None:
    assert r018_single_bid("open", 1) == 1
    assert r018_single_bid("selective", 2) == 0
    assert r018_single_bid("limited", 1) is None
    assert r018_single_bid("open", None) is None


def test_r048_fence_when_distribution_is_known_then_equals_tukey_upper_bound() -> None:
    fence = r048_upper_fence([1, 1, 1, 2, 3, 4, 5, 9])

    assert fence == pytest.approx(9.125)


def test_r048_flag_when_variety_compared_to_fence_then_only_strict_excess_is_flagged() -> None:
    fence = 9.125

    assert r048_proxy_flag(10, fence) == 1
    assert r048_proxy_flag(9, fence) == 0
    assert r048_proxy_flag(3, 3.0) == 0


def test_r048_flag_when_variety_or_fence_missing_then_flag_is_undefined() -> None:
    assert r048_proxy_flag(None, 9.125) is None
    assert r048_proxy_flag(5, None) is None


def test_r048_fence_when_no_or_constant_values_then_fence_is_undefined() -> None:
    assert r048_upper_fence([]) is None
    assert r048_upper_fence([1] * 20) is None


def test_r048_fence_when_iqr_is_zero_but_outlier_exists_then_outlier_is_flagged() -> None:
    fence = r048_upper_fence([1] * 19 + [2])

    assert fence == pytest.approx(1.0)
    assert r048_proxy_flag(2, fence) == 1
    assert r048_proxy_flag(1, fence) == 0
