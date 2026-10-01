import ast
from pathlib import Path

from varta.domain.features import FEATURES, FeatureGroup, FeatureSetVersion, LabelProvenance, feature_space
from varta.services.analysis.auc_ceiling import AUC_CEILING_REGISTRY_PATH, load_auc_ceiling_config
from varta.services.analysis.audit_history_features import AUDIT_HISTORY_FEATURES
from varta.services.analysis.model_development import candidate_feature_names

_SRC = Path(__file__).resolve().parents[2] / "src" / "varta"
_FORBIDDEN_LAYERS = ("varta.db", "varta.api", "varta.repository")
# Ідентифікатор замовника лишається ключем join; предиктором він не стає за жодних обставин.
_FORBIDDEN_PREDICTORS = ("buyer_id", "procuring_entity_id", "riskIndicators", "risk_indicators")


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def test_audit_history_modules_when_parsed_then_no_infrastructure_imports():
    # Arrange
    modules = [
        _SRC / "services" / "analysis" / "audit_history_features.py",
        *sorted((_SRC / "services" / "analysis" / "auc_ceiling").glob("*.py")),
    ]

    # Act
    imported = {path.name: _imported_modules(path) for path in modules}

    # Assert
    for name, names in imported.items():
        offending = sorted(value for value in names if value.startswith(_FORBIDDEN_LAYERS))
        assert not offending, f"{name} імпортує інфраструктуру: {', '.join(offending)}"


def test_audit_history_features_when_registered_then_own_group_and_no_identifier_predictor():
    # Arrange
    names = AUDIT_HISTORY_FEATURES

    # Act
    groups = {FEATURES[name].group for name in names}

    # Assert
    assert len(names) == 7
    assert groups == {FeatureGroup.AUDIT_HISTORY}
    assert not set(names) & set(_FORBIDDEN_PREDICTORS)


def test_audit_history_candidate_when_scope_resolved_then_predictors_exclude_identifiers():
    # Arrange
    context = tuple(
        name
        for name in feature_space(LabelProvenance.EXTERNAL, version=FeatureSetVersion.V3, registry=FEATURES)
        if FEATURES[name].group is FeatureGroup.CONTEXT
    )
    registry = load_auc_ceiling_config(AUC_CEILING_REGISTRY_PATH).registry
    spec = next(item for item in registry.candidates if item.name == "additive_context_audit_history")

    # Act
    names = candidate_feature_names(spec, (*context, *AUDIT_HISTORY_FEATURES))

    # Assert
    assert set(AUDIT_HISTORY_FEATURES) <= set(names)
    assert not set(names) & set(_FORBIDDEN_PREDICTORS)


def test_audit_history_features_when_registry_read_then_outside_every_frozen_feature_space():
    # Arrange
    spaces = {
        (label, version): set(feature_space(label, version=version, registry=FEATURES))
        for label in LabelProvenance
        for version in FeatureSetVersion
    }

    # Act
    audit = set(AUDIT_HISTORY_FEATURES)

    # Assert: блок рахує окремий pilot-білдер, тому в простір навчання ind_tender він не входить
    assert all(not (names & audit) for names in spaces.values())
