"""The MLOps jobs image: its lock file agrees with the API's, and Compose keeps it off the team registry."""
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def pins(name: str) -> dict[str, str]:
    """{package: version} of the `==` lines of a requirements file."""
    found = re.findall(r"^([A-Za-z0-9._-]+)(?:\[[^\]]*\])?==([^\s;#]+)", (ROOT / name).read_text("utf-8"), re.M)
    return {re.sub(r"[-_.]+", "-", package.lower()): version for package, version in found}


def test_mlops_lock_has_the_same_versions_as_the_api_lock():
    api, mlops = pins("requirements.lock"), pins("requirements-mlops.lock")
    differing = {p: (api[p], mlops[p]) for p in api.keys() & mlops.keys() if api[p] != mlops[p]}
    assert not differing, "regenerate requirements-mlops.lock (README, 'Docker images')"


def test_mlops_lock_covers_the_direct_dependencies():
    mlops = pins("requirements-mlops.lock")
    direct = {**pins("requirements.txt"), **pins("requirements-mlops.txt")}
    assert {p: v for p, v in direct.items() if mlops.get(p, "").split("+")[0] != v} == {}


def test_compose_jobs_use_a_local_registry_unless_asked():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text("utf-8"))
    for name in ("mlops", "mlops-serve"):
        service = compose["services"][name]
        uri = service["environment"]["MLFLOW_TRACKING_URI"]
        assert uri.startswith("${MLOPS_MLFLOW_TRACKING_URI:-sqlite:"), "must not follow MLFLOW_TRACKING_URI of .env"
        assert "env_file" not in service


def test_image_parses_one_pdf_at_a_time():
    """PyMuPDF is not thread-safe: parallel parse tasks on broken PDFs crash the run."""
    dockerfile = (ROOT / "backend" / "Dockerfile.mlops").read_text("utf-8")
    assert re.search(r"^ENV PREFECT_TASK_RUNNER_THREAD_POOL_MAX_WORKERS=1$", dockerfile, re.M)
