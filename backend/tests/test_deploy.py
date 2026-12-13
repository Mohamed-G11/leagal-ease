"""deploy/deploy.py: promotion, rollback and smoke test, with a fake Docker (nothing is started)."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "deploy" / "deploy.py"
spec = importlib.util.spec_from_file_location("legalease_deploy", SCRIPT)
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)

PREFIX = "registry.test/legalease"


class FakeDocker:
    """Records what would be done. One instance serves both environments."""

    def __init__(self):
        self.calls = []
        self.running = {}
        self.broken = set()  # tags that never become healthy
        self.digest_suffix = {}  # tag -> suffix, to simulate a moved tag
        self.fail_migration = set()
        self.marked = None  # revision of the 'staging' image
        self.env = None

    def __call__(self, env):
        self.env = env
        return self

    def pull(self, prefix, tag):
        self.calls.append(("pull", self.env, tag))

    def has_images(self, prefix, tag):
        return True

    def digests(self, prefix, tag):
        return {name: f"sha256:{name}-{tag}{self.digest_suffix.get(tag, '')}" for name in deploy.IMAGES}

    def start_data(self, prefix, tag):
        self.calls.append(("start_data", self.env, tag))

    def backup(self, prefix, tag, target):
        self.calls.append(("backup", self.env, tag))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"dump")

    def migrate(self, prefix, tag):
        self.calls.append(("migrate", self.env, tag))
        if tag in self.fail_migration:
            raise deploy.DeployError("the database migration failed")

    def start_app(self, prefix, tag):
        self.calls.append(("start_app", self.env, tag))
        self.running[self.env] = tag

    def stop_app(self, prefix, tag):
        self.calls.append(("stop_app", self.env, tag))
        self.running.pop(self.env, None)

    def restarts(self, prefix, tag):
        return 0

    def logs(self, prefix, tag):
        pass

    def revision(self, ref):
        return self.marked

    def done(self, action):
        return [tag for name, _, tag in self.calls if name == action]


@pytest.fixture
def docker():
    return FakeDocker()


@pytest.fixture
def deployer(tmp_path, docker):
    def smoke(ports, restarts, timeout):
        if docker.running.get(docker.env) in docker.broken:
            raise deploy.DeployError("unhealthy")

    return deploy.Deployer(tmp_path, docker=docker, smoke=smoke)


def tags(deployer, env):
    state = deployer.state(env)
    return tuple((state[key] or {}).get("tag") for key in ("current", "previous"))


def test_deploy_records_current_and_previous(deployer, docker):
    deployer.deploy("staging", "v1", PREFIX, 1)
    assert docker.done("backup") == []  # nothing to back up on the first deployment
    deployer.deploy("staging", "v2", PREFIX, 1)

    assert tags(deployer, "staging") == ("v2", "v1")
    assert docker.done("migrate") == ["v1", "v2"]
    assert docker.done("backup") == ["v1"]  # taken with the running version, before migrating
    assert set(deployer.state("staging")["passed"]) == {"v1", "v2"}


def test_redeploying_the_same_tag_keeps_the_previous_one(deployer):
    for tag in ("v1", "v2", "v2"):
        deployer.deploy("staging", tag, PREFIX, 1)
    assert tags(deployer, "staging") == ("v2", "v1")


def test_broken_release_is_rolled_back_automatically(deployer, docker):
    deployer.deploy("staging", "v1", PREFIX, 1)
    docker.broken.add("bad")

    with pytest.raises(deploy.DeployError, match="staging is back on v1"):
        deployer.deploy("staging", "bad", PREFIX, 1)

    assert docker.running["staging"] == "v1"
    assert docker.done("start_app") == ["v1", "bad", "v1"]
    assert docker.done("migrate") == ["v1", "bad"]  # the rollback itself migrates nothing
    assert tags(deployer, "staging") == ("v1", None)
    state = deployer.state("staging")
    assert state["failed"] == ["bad"] and "bad" not in state["passed"]


def test_failed_redeployment_of_the_current_tag_records_what_runs(deployer, docker):
    deployer.deploy("staging", "v1", PREFIX, 1)
    deployer.deploy("staging", "v2", PREFIX, 1)
    docker.broken.add("v2")

    with pytest.raises(deploy.DeployError, match="back on v1"):
        deployer.deploy("staging", "v2", PREFIX, 1)
    assert tags(deployer, "staging") == ("v1", "v2")


def test_failed_redeployment_of_the_only_release_clears_the_record(deployer, docker):
    deployer.deploy("staging", "v1", PREFIX, 1)
    docker.broken.add("v1")
    with pytest.raises(deploy.DeployError, match="no earlier release"):
        deployer.deploy("staging", "v1", PREFIX, 1)
    assert tags(deployer, "staging") == (None, None)


def test_broken_first_release_is_stopped(deployer, docker):
    docker.broken.add("bad")
    with pytest.raises(deploy.DeployError, match="no earlier release"):
        deployer.deploy("staging", "bad", PREFIX, 1)
    assert "staging" not in docker.running
    assert tags(deployer, "staging") == (None, None)


def test_failed_migration_leaves_the_running_release(deployer, docker):
    deployer.deploy("staging", "v1", PREFIX, 1)
    docker.fail_migration.add("v2")
    with pytest.raises(deploy.DeployError, match="migration"):
        deployer.deploy("staging", "v2", PREFIX, 1)
    assert docker.done("start_app") == ["v1"]
    assert tags(deployer, "staging") == ("v1", None)


def test_prod_only_takes_what_passed_staging(deployer, docker):
    with pytest.raises(deploy.DeployError, match="has not passed staging"):
        deployer.deploy("prod", "v1", PREFIX, 1)
    assert docker.done("start_app") == [] and docker.done("migrate") == []

    deployer.deploy("staging", "v1", PREFIX, 1)
    docker.digest_suffix["v1"] = "-moved"
    with pytest.raises(deploy.DeployError, match="changed since"):
        deployer.deploy("prod", "v1", PREFIX, 1)

    docker.digest_suffix.clear()
    deployer.deploy("prod", "v1", PREFIX, 1)
    assert tags(deployer, "prod") == ("v1", None)


def test_rollback_swaps_back_without_migrating(deployer, docker):
    deployer.deploy("staging", "v1", PREFIX, 1)
    deployer.deploy("staging", "v2", PREFIX, 1)
    deployer.rollback("staging", 1)

    assert docker.running["staging"] == "v1"
    assert tags(deployer, "staging") == ("v1", "v2")
    assert docker.done("migrate") == ["v1", "v2"]


def test_rollback_to_a_broken_release_returns_to_the_current_one(deployer, docker):
    deployer.deploy("staging", "v1", PREFIX, 1)
    deployer.deploy("staging", "v2", PREFIX, 1)
    docker.broken.add("v1")

    with pytest.raises(deploy.DeployError, match="back on v2"):
        deployer.rollback("staging", 1)
    assert docker.running["staging"] == "v2"
    assert tags(deployer, "staging") == ("v2", "v1")


def test_rollback_needs_a_previous_release(deployer):
    with pytest.raises(deploy.DeployError, match="no previous release"):
        deployer.rollback("staging", 1)


def test_only_one_deployment_at_a_time(deployer):
    with deployer.lock("staging"), pytest.raises(deploy.DeployError, match="another deployment"):
        deployer.deploy("staging", "v1", PREFIX, 1)


def test_watch_deploys_each_new_build_once(deployer, docker):
    docker.marked = "v1"
    assert deployer.watch_once("staging", PREFIX, 1) is True
    assert deployer.watch_once("staging", PREFIX, 1) is False

    docker.marked = "bad"
    docker.broken.add("bad")
    with pytest.raises(deploy.DeployError):
        deployer.watch_once("staging", PREFIX, 1)
    assert deployer.watch_once("staging", PREFIX, 1) is False  # no retry loop on a broken build


def fake_fetch(checks=None, status="ok", login=401, config=b"http://127.0.0.1:8100/api/v1"):
    checks = checks or {"postgres": "ok", "qdrant": "ok", "pipeline": "ready", "groq_key": "present"}

    def fetch(url, data=None, headers=None, method=None, timeout=10):
        if url.endswith("/health"):
            return 200, json.dumps({"status": status, "checks": checks}).encode()
        if url.endswith("/auth/login"):
            return login, b"{}"
        assert "/chat" not in url
        return 200, config

    return fetch


def run_smoke(fetch, restarts=lambda: 0):
    seconds = iter(range(0, 10_000, 5))
    deploy.smoke_test(deploy.ENVIRONMENTS["staging"], restarts, 60, fetch=fetch, sleep=lambda _: None,
                      clock=lambda: next(seconds))


def test_smoke_test_passes_on_a_healthy_environment():
    run_smoke(fake_fetch())


@pytest.mark.parametrize(
    ("fetch", "message"),
    [
        # /health answers 200 here too: only the fields tell
        (fake_fetch({"pipeline": "failed"}, status="degraded"), "failed to load"),
        (fake_fetch({"pipeline": "ready", "qdrant": "empty"}, status="degraded"), "not healthy"),
        (fake_fetch({"pipeline": "loading"}, status="degraded"), "after 60s"),
        (fake_fetch(login=500), "returned 500"),
        (fake_fetch(config=b"window.__LEGALEASE_CONFIG__ = {};"), "does not point"),
    ],
)
def test_smoke_test_fails(fetch, message):
    with pytest.raises(deploy.DeployError, match=message):
        run_smoke(fetch)


def test_smoke_test_stops_early_when_the_container_keeps_restarting():
    def unreachable(url, **_):
        raise OSError("refused")

    with pytest.raises(deploy.DeployError, match="restarting"):
        run_smoke(unreachable, restarts=lambda: 2)


def test_init_creates_distinct_secrets_and_never_overwrites(tmp_path):
    for env in deploy.ENVIRONMENTS:
        template = f".env.{env}.example"
        (tmp_path / template).write_bytes((SCRIPT.parents[1] / template).read_bytes())

    def values(env):
        lines = deploy.init(env, tmp_path, dummy_groq_key=True).read_text(encoding="utf-8").splitlines()
        return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))

    staging, prod = values("staging"), values("prod")
    for name in ("SECRET_KEY", "POSTGRES_PASSWORD"):
        assert len(staging[name]) >= 32 and staging[name] != prod[name]
    assert staging["GROQ_API_KEY"] == "dummy-key-for-testing"
    assert "MLFLOW_TRACKING_URI" not in staging
    with pytest.raises(deploy.DeployError, match="already exists"):
        deploy.init("staging", tmp_path)
