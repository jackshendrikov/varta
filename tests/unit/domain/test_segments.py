import pytest

from varta.core.exceptions import SchemaError
from varta.domain.segments import Segment, SegmentMap

_EXPECTED: dict[str, Segment] = {
    "reporting": Segment.A,
    "negotiation": Segment.A,
    "negotiation.quick": Segment.A,
    "belowThreshold": Segment.B,
    "priceQuotation": Segment.B,
    "competitiveOrdering": Segment.B,
    "requestForProposal": Segment.B,
    "simple.defense": Segment.B,
    "aboveThreshold": Segment.C,
    "aboveThresholdUA": Segment.C,
    "aboveThresholdEU": Segment.C,
    "aboveThresholdUA.defense": Segment.C,
    "esco": Segment.C,
    "closeFrameworkAgreementUA": Segment.C,
    "closeFrameworkAgreementSelectionUA": Segment.C,
    "competitiveDialogueUA": Segment.C,
    "competitiveDialogueEU": Segment.C,
    "competitiveDialogueUA.stage2": Segment.C,
    "complexAsset.arma": Segment.X,
}


@pytest.fixture
def segments() -> SegmentMap:
    return SegmentMap(mapping=dict(_EXPECTED))


# ── happy path ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("method_type", "expected"), sorted(_EXPECTED.items()))
def test_of_when_known_method_type_then_expected_segment(
    segments: SegmentMap, method_type: str, expected: Segment
) -> None:
    # Act
    result = segments.of(method_type)

    # Assert
    assert result is expected


def test_classify_all_when_every_type_known_then_segments_in_input_order(segments: SegmentMap) -> None:
    # Arrange
    method_types = ["aboveThreshold", "reporting", "priceQuotation"]

    # Act
    result = segments.classify_all(method_types)

    # Assert
    assert result == (Segment.C, Segment.A, Segment.B)


def test_classify_all_when_type_repeats_then_segment_per_occurrence(segments: SegmentMap) -> None:
    # Arrange
    method_types = ["reporting", "reporting", "negotiation"]

    # Act
    result = segments.classify_all(method_types)

    # Assert
    assert result == (Segment.A, Segment.A, Segment.A)
    assert len(result) == len(method_types)


def test_classify_all_when_iterator_given_then_consumed_once(segments: SegmentMap) -> None:
    # Arrange
    method_types = iter(["esco", "belowThreshold"])

    # Act
    result = segments.classify_all(method_types)

    # Assert
    assert result == (Segment.C, Segment.B)


def test_segment_when_compared_to_letter_then_equal_as_string(segments: SegmentMap) -> None:
    # Act
    result = segments.of("negotiation.quick")

    # Assert
    assert result == "A"
    assert f"{result}" == "A"


def test_segment_map_when_built_from_reference_pairs_then_mapping_exposed(segments: SegmentMap) -> None:
    # Act
    mapping = segments.mapping

    # Assert
    assert len(mapping) == len(_EXPECTED)
    assert mapping["complexAsset.arma"] is Segment.X


# ── негативні ───────────────────────────────────────────────────────────────


def test_of_when_type_outside_reference_then_schema_error_names_the_value(segments: SegmentMap) -> None:
    # Act / Assert
    with pytest.raises(SchemaError, match="openTenderXX"):
        segments.of("openTenderXX")


def test_classify_all_when_several_unknown_types_then_single_error_lists_all(segments: SegmentMap) -> None:
    # Arrange
    method_types = ["zeta", "reporting", "alpha", "zeta"]

    # Act / Assert
    with pytest.raises(SchemaError) as info:
        segments.classify_all(method_types)

    # Перелік має бути повним і відсортованим: інакше кожен прогін відкриває лише один незнаний тип
    assert "alpha, zeta" in str(info.value)


def test_classify_all_when_unknown_type_is_last_then_known_prefix_does_not_hide_it(segments: SegmentMap) -> None:
    # Arrange
    method_types = ["reporting", "aboveThreshold", "unknownTail"]

    # Act / Assert
    with pytest.raises(SchemaError, match="unknownTail"):
        segments.classify_all(method_types)


# ── граничні ────────────────────────────────────────────────────────────────


def test_of_when_type_is_out_of_scope_then_segment_x(segments: SegmentMap) -> None:
    # Act
    result = segments.of("complexAsset.arma")

    # Assert
    assert result is Segment.X
    assert result not in (Segment.A, Segment.B, Segment.C)


def test_classify_all_when_map_is_empty_then_error_lists_every_value() -> None:
    # Arrange
    empty = SegmentMap(mapping={})

    # Act / Assert
    with pytest.raises(SchemaError) as info:
        empty.classify_all(["reporting", "esco"])

    assert "esco, reporting" in str(info.value)


def test_classify_all_when_no_values_given_then_empty_result(segments: SegmentMap) -> None:
    # Act
    result = segments.classify_all([])

    # Assert
    assert result == ()
