import numpy as np
import pytest
from fastapi.testclient import TestClient

from dynpricing.agents.base import PolicyTable, build_table
from dynpricing.agents.baselines import MyopicPolicy
from dynpricing.serving.app import create_app


@pytest.fixture
def policy_file(seasonal_cfg, tmp_path):
    table = build_table(MyopicPolicy(seasonal_cfg), seasonal_cfg)
    return table.save(tmp_path / "policy.json")


@pytest.fixture
def client(policy_file):
    return TestClient(create_app(policy_file))


def test_round_trip_preserves_the_table(seasonal_cfg, policy_file):
    original = build_table(MyopicPolicy(seasonal_cfg), seasonal_cfg)
    loaded = PolicyTable.load(policy_file)
    assert np.array_equal(loaded.actions, original.actions)
    assert loaded.prices == pytest.approx(original.prices)
    assert loaded.name == original.name


def test_health_reports_the_loaded_policy(client, seasonal_cfg):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["policy"] == "myopic"
    assert body["horizon"] == seasonal_cfg.horizon


def test_price_matches_the_table(client, policy_file):
    table = PolicyTable.load(policy_file)
    body = client.post("/price", json={"period": 3, "inventory": 120}).json()
    assert body["price"] == pytest.approx(table.price(3, 120))
    assert (body["period"], body["inventory"]) == (3, 120)


def test_scarcity_raises_the_recommended_price(client):
    scarce = client.post("/price", json={"period": 0, "inventory": 5}).json()["price"]
    plentiful = client.post("/price", json={"period": 0, "inventory": 300}).json()["price"]
    assert scarce > plentiful


def test_period_beyond_the_season_is_rejected(client, seasonal_cfg):
    response = client.post("/price", json={"period": seasonal_cfg.horizon, "inventory": 10})
    assert response.status_code == 422
    assert "season" in response.json()["detail"]


def test_empty_inventory_is_rejected(client):
    assert client.post("/price", json={"period": 0, "inventory": 0}).status_code == 422


def test_malformed_body_is_rejected(client):
    assert client.post("/price", json={"period": "soon"}).status_code == 422


def test_subsampled_table_snaps_to_the_nearest_level(seasonal_cfg, tmp_path):
    """Large inventories are stored on a coarse grid; lookups must still resolve."""
    table = build_table(MyopicPolicy(seasonal_cfg), seasonal_cfg, max_levels=20)
    assert len(table.inventory_levels) <= 20
    client = TestClient(create_app(table.save(tmp_path / "coarse.json")))
    assert client.post("/price", json={"period": 2, "inventory": 137}).status_code == 200
