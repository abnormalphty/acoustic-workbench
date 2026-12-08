import time

import meshio
import numpy as np
from fastapi.testclient import TestClient

from analysis import summarize
from config import default_config
from server.app import app


def test_peak_interpolation_and_q():
    frequency = np.arange(80.0, 121.0)
    curve = [{"name": "reference", "points": [
        {"frequency": f, "mic": [1 / np.sqrt(1 + ((f - 100) / 2) ** 2), 0]}
        for f in frequency
    ]}]
    peak = summarize(curve)[0]
    assert abs(peak["frequency"] - 100) < 0.1
    assert abs(peak["q"] - 25) < 0.1


def wait_for_job(client, job_id):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in {"completed", "failed", "cancelled"}:
            return job
        time.sleep(0.1)
    raise AssertionError("Timed out waiting for solver")


def test_api_runs_fem_and_exports(tmp_path):
    with TestClient(app) as client:
        config = client.get("/api/config").json()
        assert config == default_config()
        response = client.post("/api/preview", json={"config": config})
        assert response.status_code == 200, response.text
        assert response.json()["estimate"]["dof"] > 0
        yaml_response = client.post("/api/yaml/export", json={"config": config})
        assert client.post("/api/yaml/import", content=yaml_response.content).json() == config
        config["mesh"]["order"] = 2
        config["tube"]["enabled"] = False
        config["speaker"]["auto_aim"] = False
        request = client.post("/api/jobs", json={"kind": "field", "frequency": 108, "config": config})
        assert request.status_code == 202, request.text
        job_id = request.json()["id"]
        status = wait_for_job(client, job_id)
        assert status["status"] == "completed", status
        mesh = client.get(f"/api/jobs/{job_id}/mesh").json()
        field = client.get(f"/api/jobs/{job_id}/field").json()
        assert len(mesh["points"]) == len(field["pressure"])
        assert len(mesh["tets"]) > 100
        assert field["frequency"] == 108
        assert max(abs(complex(*p)) for p in field["pressure"]) > 1e-6
        out = tmp_path / "field.vtu"
        out.write_bytes(client.get(f"/api/jobs/{job_id}/vtu").content)
        vtu = meshio.read(out)
        assert vtu.cells[0].type == "tetra10"
        assert np.isfinite(vtu.point_data["Pressure_real_Pa"]).all()
        assert "Mic_pressure_re_Pa" in client.get(f"/api/jobs/{job_id}/csv").text
        request = client.post("/api/jobs", json={"kind": "compare", "config": config})
        assert request.status_code == 202, request.text
        compare_id = request.json()["id"]
        assert client.post(f"/api/jobs/{compare_id}/cancel").status_code == 200
        assert wait_for_job(client, compare_id)["status"] == "cancelled"


def test_validation_rejects_invalid_inputs():
    with TestClient(app) as client:
        config = client.get("/api/config").json()
        config["tube"]["start"] = [-1, 0.3, 0.5]
        response = client.post("/api/preview", json={"config": config})
        assert response.status_code == 422
        assert client.post("/api/yaml/import", content="room: [1, 2, 3]").status_code == 422
        assert client.post("/api/jobs", json={"kind": "field", "frequency": -4}).status_code == 422
