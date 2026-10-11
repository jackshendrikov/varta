import json

from typer.testing import CliRunner

from varta.cli.main import app


def test_openapi_when_exported_without_environment_then_reproducible_schema(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("varta.cli.main.get_settings", lambda: (_ for _ in ()).throw(AssertionError("ETL settings")))
    target = tmp_path / "openapi.json"
    runner = CliRunner()

    first = runner.invoke(app, ["api", "export-openapi", "--output", str(target)])
    assert first.exit_code == 0, first.output
    content = target.read_bytes()
    second = runner.invoke(app, ["api", "export-openapi", "--output", str(target)])

    assert second.exit_code == 0, second.output
    assert target.read_bytes() == content
    schema = json.loads(content)
    assert schema["info"]["title"] == "Varta"
    assert set(schema["paths"]) == {
        "/healthz",
        "/readyz",
        "/api/v1/auth/csrf",
        "/api/v1/auth/email/start",
        "/api/v1/auth/email/verify",
        "/api/v1/auth/logout",
        "/api/v1/me",
        "/api/v1/me/preferences",
        "/api/v1/tenders",
        "/api/v1/tenders/export",
        "/api/v1/watchlist",
        "/api/v1/watchlist/summary",
        "/api/v1/tenders/{id}",
        "/api/v1/tenders/{id}/explanation",
        "/api/v1/tenders/{id}/monitorings",
        "/api/v1/tenders/{id}/related",
        "/api/v1/stats/overview",
        "/api/v1/stats/monthly",
        "/api/v1/stats/disclosure",
        "/api/v1/stats/cpv",
        "/api/v1/stats/regions",
        "/api/v1/search",
        "/api/v1/meta/dataset",
        "/api/v1/meta/model",
        "/api/v1/filters",
        "/api/v1/buyers",
        "/api/v1/buyers/{id}",
        "/api/v1/buyers/{id}/activity",
        "/api/v1/buyers/{id}/concentration",
        "/api/v1/buyers/{id}/suppliers",
        "/api/v1/buyers/{id}/series",
        "/api/v1/buyers/{id}/monitorings",
        "/api/v1/series/{id}/members",
        "/api/v1/cases",
        "/api/v1/cases/{id}",
        "/api/v1/cases/{id}/reviews",
        "/api/v1/reviews/rubric",
        "/api/v1/saved-searches",
        "/api/v1/saved-searches/{id}",
    }
    assert {"Money", "Meta", "Page", "ErrorResponse"} <= schema["components"]["schemas"].keys()
    amount_ref = schema["components"]["schemas"]["Money"]["properties"]["amount"]["$ref"]
    assert schema["components"]["schemas"][amount_ref.rsplit("/", 1)[1]]["type"] == "string"
