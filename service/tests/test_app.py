import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jsonschema
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from fraud_service import app as app_module
from fraud_service import model
from fraud_service.app import DecisionRequest, create_app
from fraud_service.model import Policy

SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "docs/contracts/events/decision-made.v1.schema.json"
)
EVENT_VALIDATOR = jsonschema.Draft202012Validator(
    json.loads(SCHEMA_PATH.read_text()), format_checker=jsonschema.FormatChecker()
)

COMMON = {"card4": "visa", "card6": "debit", "P_emaildomain": "gmail.com", "C1": 2}
LOW = {
    "transaction_id": 1,
    "timestamp_seconds": 90_000,
    "amount": "12.50",
    "fields": {"ProductCD": "W", "D1": 300, "DeviceType": "desktop"},
}
HIGH = {
    "transaction_id": 2,
    "timestamp_seconds": 90_000,
    "amount": "950.00",
    "fields": {"ProductCD": "C", "D1": 1, "DeviceType": "mobile"},
}


def test_health_names_the_demo_model(client):
    body = client.get("/health").json()
    assert body["model_kind"] == "demo" and body["model_version"].startswith("demo-")


def test_low_and_high_risk_get_different_outcomes(client):
    low = client.post("/v1/decisions", json=LOW).json()
    high = client.post("/v1/decisions", json=HIGH).json()
    assert low["outcome"] == "approve" and 0 <= low["score"] <= 1
    assert high["outcome"] in ("review", "decline") and high["score"] > low["score"]


def test_policy_thresholds():
    policy = Policy("p", "v", t_review=0.2, t_decline=0.5)
    assert policy.outcome(0.1)[0] == "approve"
    assert policy.outcome(0.2)[0] == "review"
    assert policy.outcome(0.5)[0] == "decline"
    assert Policy("p", "v", t_review=0.2, t_decline=None).outcome(0.99)[0] == "review"


def _assert_422_shape(response) -> None:
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert isinstance(detail, list) and detail
    for entry in detail:
        assert set(entry) == {"type", "loc", "msg"}


def test_invalid_requests_are_rejected(client):
    for bad in (
        {**LOW, "amount": 12.5},  # float, not a decimal string
        {**LOW, "amount": "-1"},
        {**LOW, "amount": "1.23456"},
        {**LOW, "extra": 1},
        {**LOW, "fields": {"not_a_field": 1}},
        {**LOW, "fields": {"isFraud": 1}},  # the label is never an input
    ):
        _assert_422_shape(client.post("/v1/decisions", json=bad))
    _assert_422_shape(client.post("/v1/decisions", json={**LOW, "amount": "0"}))


def test_non_finite_numbers_are_rejected_without_storing_a_decision_or_event(client):
    for payload in (
        '{"transaction_id": 1, "timestamp_seconds": 90000, "amount": "12.50", '
        '"fields": {"D1": NaN}}',
        '{"transaction_id": 1, "timestamp_seconds": 90000, "amount": "12.50", '
        '"fields": {"D1": Infinity}}',
        '{"transaction_id": 1, "timestamp_seconds": 90000, "amount": "12.50", '
        '"fields": {"D1": 1e400}}',
        '{"transaction_id": NaN, "timestamp_seconds": 90000, "amount": "12.50", '
        '"fields": {"D1": 1}}',
        '{"transaction_id": 1, "timestamp_seconds": Infinity, "amount": "12.50", '
        '"fields": {"D1": 1}}',
    ):
        response = client.post(
            "/v1/decisions", content=payload, headers={"Content-Type": "application/json"}
        )

        assert response.status_code == 422, payload
        if '"D1": NaN' in payload:
            detail = response.json()["detail"]
            assert detail[0]["loc"] == ["body", "fields"]
            assert detail[0]["msg"] == "Value error, fields must not contain non-finite numbers"
        assert client.app.state.store.count("decisions") == 0
        assert client.app.state.store.count("outbox") == 0


def test_normal_request_writes_a_contract_valid_outbox_event(client):
    assert client.post("/v1/decisions", json=LOW).status_code == 200

    (event,) = client.app.state.store.outbox_payloads()
    EVENT_VALIDATOR.validate(event)


def test_model_error_routes_to_review_never_approve(make_client):
    def broken(*_):
        raise RuntimeError("model crashed")

    body = make_client(scorer=broken).post("/v1/decisions", json=LOW).json()
    assert (body["outcome"], body["reason"], body["score"]) == ("review", "model_error", None)


def test_invalid_score_routes_to_review(make_client):
    for bad in (float("nan"), 1.5, -0.1):
        body = make_client(scorer=lambda *_, v=bad: v).post("/v1/decisions", json=LOW).json()
        assert (body["outcome"], body["reason"], body["score"]) == ("review", "invalid_score", None)


def test_timeout_routes_to_review(make_client):
    def slow(*_):
        time.sleep(0.3)
        return 0.0

    body = make_client(scorer=slow, timeout_ms=50).post("/v1/decisions", json=LOW).json()
    assert (body["outcome"], body["reason"]) == ("review", "model_timeout")


def test_same_key_same_body_replays_the_decision(client):
    headers = {"Idempotency-Key": "k1"}
    first = client.post("/v1/decisions", json=LOW, headers=headers)
    second = client.post("/v1/decisions", json=LOW, headers=headers)
    assert second.json() == first.json()
    assert second.headers.get("Idempotent-Replayed") == "true"


def test_same_key_different_body_is_a_conflict(client):
    headers = {"Idempotency-Key": "k2"}
    assert client.post("/v1/decisions", json=LOW, headers=headers).status_code == 200
    assert client.post("/v1/decisions", json=HIGH, headers=headers).status_code == 409


def test_concurrent_duplicates_store_one_decision_and_one_event(make_client):
    clients = [make_client() for _ in range(8)]
    headers = {"Idempotency-Key": "race"}
    with ThreadPoolExecutor(8) as pool:
        bodies = list(
            pool.map(lambda c: c.post("/v1/decisions", json=LOW, headers=headers).json(), clients)
        )
    assert len({b["decision_id"] for b in bodies}) == 1
    store = clients[0].app.state.store
    assert store.count("decisions") == 1 and store.count("outbox") == 1


def test_scores_follow_the_synthetic_risk_pattern(bundle_dir):
    """Regression: a column-order mismatch once made desktop look riskiest."""
    from fraud_service import model

    b = model.load(bundle_dir)
    fields = {"ProductCD": "W", "D1": 300, **COMMON}
    desktop = b.score(1, 90_000, 12.5, {**fields, "DeviceType": "desktop"})
    mobile = b.score(1, 90_000, 12.5, {**fields, "DeviceType": "mobile"})
    assert mobile > desktop


def test_field_type_mismatches_and_int64_bounds_return_422_without_storing(client):
    for bad in (
        {**LOW, "fields": {**LOW["fields"], "D1": "abc"}},
        {**LOW, "fields": {**LOW["fields"], "D1": "300"}},
        {**LOW, "fields": {**LOW["fields"], "ProductCD": 123}},
        {**LOW, "fields": {**LOW["fields"], "D1": True}},
        {**LOW, "transaction_id": True},
        {**LOW, "transaction_id": 2**63},
        {**LOW, "timestamp_seconds": 2**63},
    ):
        response = client.post("/v1/decisions", json=bad)
        _assert_422_shape(response)
    assert client.app.state.store.count("decisions") == 0
    assert client.app.state.store.count("outbox") == 0


def test_health_returns_503_when_database_is_unavailable(client, monkeypatch):
    def broken_ping():
        raise RuntimeError("db down")

    monkeypatch.setattr(client.app.state.store, "ping", broken_ping)
    response = client.get("/health")
    body = response.json()
    assert response.status_code == 503
    assert body["status"] == "unhealthy"
    assert body["database"] == "unavailable"
    assert body["model_kind"] == "demo"


@pytest.mark.parametrize(
    "bad",
    [
        {**LOW, "transaction_id": True},
        {**LOW, "timestamp_seconds": False},
        {**LOW, "transaction_id": 2**63},
        {**LOW, "timestamp_seconds": 2**63},
        {**LOW, "fields": {"D1": True}},
    ],
)
def test_decision_request_rejects_booleans_and_int64_overflow(bad):
    with pytest.raises(ValidationError):
        DecisionRequest.model_validate(bad)


def test_bundle_invalid_field_types_unit(bundle_dir):
    loaded = model.load(bundle_dir)
    assert loaded.invalid_field_types({"D1": 10, "ProductCD": "W", "DeviceType": None}) == []
    assert loaded.invalid_field_types({"D1": "300", "ProductCD": 123, "C1": True}) == [
        "C1",
        "D1",
        "ProductCD",
    ]


@pytest.mark.parametrize("bad_timeout", [0, 0.0, -5, float("nan"), float("inf")])
def test_create_app_rejects_non_positive_or_non_finite_timeout(bundle_dir, bad_timeout):
    with pytest.raises(ValueError, match="timeout_ms"):
        create_app(bundle_dir, "postgresql://unused", timeout_ms=bad_timeout)


def test_is_finite_number():
    assert model.is_finite_number(0)
    assert model.is_finite_number(3.5)
    assert not model.is_finite_number(True)
    assert not model.is_finite_number(False)
    assert not model.is_finite_number("1")
    assert not model.is_finite_number(float("nan"))
    assert not model.is_finite_number(float("inf"))


def test_create_app_registers_health_and_handles_ping_states(bundle_dir, monkeypatch):
    class FakeStore:
        def __init__(self, _: str) -> None:
            self.healthy = True

        def ping(self) -> None:
            if not self.healthy:
                raise RuntimeError("db down")

        def close(self) -> None:
            pass

    monkeypatch.setattr(app_module, "Store", FakeStore)
    app = create_app(bundle_dir, "postgresql://unused")

    with TestClient(app) as client:
        ok = client.get("/health")
        assert ok.status_code == 200
        assert ok.json()["status"] == "ok"
        assert ok.json()["model_kind"] == "demo"

        app.state.store.healthy = False
        degraded = client.get("/health")
        assert degraded.status_code == 503
        assert degraded.json()["status"] == "unhealthy"
        assert degraded.json()["database"] == "unavailable"
