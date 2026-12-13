"""Deploy published images to the staging and prod environments, with smoke test and rollback.

    python deploy/deploy.py init staging          # create .env.staging with random passwords
    python deploy/deploy.py seed staging          # copy the dev Qdrant index
    python deploy/deploy.py deploy staging <sha>
    python deploy/deploy.py promote               # staging's current tag to prod
    python deploy/deploy.py rollback prod
    python deploy/deploy.py status
    python deploy/deploy.py watch staging         # deploy new builds of main as CD publishes them

Standard library only. It never reads the env files: Docker Compose does.
"""

import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREFIX = "ghcr.io/mohamed-g11/leagal-ease"
HF_CACHE_VOLUME = "legalease-rag_hf_cache"  # the dev stack's model cache
ENVIRONMENTS = {
    "staging": {"api": 8100, "web": 5273, "qdrant": 6433},
    "prod": {"api": 8200, "web": 5373, "qdrant": 6533},
}
PROMOTION_SOURCE = {"prod": "staging"}  # prod only takes what passed here
IMAGES = ("api", "frontend")
TAG_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")
BACKUPS_KEPT = 10


class DeployError(Exception):
    pass


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def say(message: str) -> None:
    print(f"[deploy] {message}", flush=True)


# --- HTTP and smoke test ---------------------------------------------------------------------------


def http(url: str, data: bytes | None = None, headers: dict | None = None, method: str | None = None, timeout=10):
    """(status, body). HTTP error statuses are returned, connection problems raise OSError."""
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def read_health(api_url: str, fetch=http) -> dict | None:
    try:
        _, body = fetch(f"{api_url}/health")
        health = json.loads(body)
        return health if "checks" in health else None
    except (OSError, ValueError):
        return None


def smoke_test(ports: dict, restarts, timeout: float, fetch=http, sleep=time.sleep, clock=time.monotonic) -> None:
    """Wait for a fully healthy API, then check one database route and the web app. Raises DeployError.

    /health answers 200 even when the pipeline is broken, so its fields are what counts.
    Nothing here calls the chat or Groq.
    """
    api, web = f"http://127.0.0.1:{ports['api']}", f"http://127.0.0.1:{ports['web']}"
    deadline = clock() + timeout
    last, unhealthy = "no answer", 0
    while True:
        health = read_health(api, fetch)
        if health:
            checks = health["checks"]
            last = ", ".join(f"{name}={value}" for name, value in checks.items())
            if health["status"] == "ok":
                break
            if checks.get("pipeline") == "failed":
                raise DeployError(f"the pipeline failed to load ({last})")
            # Once the pipeline is ready, the other checks do not fix themselves.
            unhealthy = unhealthy + 1 if checks.get("pipeline") == "ready" else 0
            if unhealthy >= 3:
                raise DeployError(f"the API is not healthy ({last})")
        if restarts() >= 2:
            raise DeployError("the API container keeps restarting")
        if clock() >= deadline:
            raise DeployError(f"not healthy after {timeout:.0f}s (last: {last})")
        sleep(5)

    # A login that must be refused: goes through the /api/v1 router and a database query.
    form = urllib.parse.urlencode({"username": f"smoke-{uuid.uuid4().hex}", "password": "not-a-password"})
    try:
        status, _ = fetch(
            f"{api}/api/v1/auth/login",
            data=form.encode(),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        if status != 401:
            raise DeployError(f"login with an unknown user returned {status}, expected 401")
        status, body = fetch(f"{web}/config.js")
        if status != 200 or f"{api}/api/v1".encode() not in body:
            raise DeployError("the web app does not point at this environment's API")
        status, _ = fetch(f"{web}/")
        if status != 200:
            raise DeployError(f"the web app returned {status}")
    except OSError as exc:
        raise DeployError(f"smoke test request failed: {exc}") from exc


# --- Docker ------------------------------------------------------------------------------------------


class Docker:
    """The few Docker operations a deployment needs, for one environment."""

    def __init__(self, env: str, root: Path = ROOT):
        self.env, self.root = env, root
        self.ports = ENVIRONMENTS[env]

    def _compose(self, prefix: str, tag: str, *args: str, **options) -> subprocess.CompletedProcess:
        env_file = self.root / f".env.{self.env}"
        if not env_file.exists():
            raise DeployError(f"{env_file.name} is missing: run 'init {self.env}' first")
        # A variable of the shell would win over the env file: drop those that could leak in.
        variables = {k: v for k, v in os.environ.items() if not k.startswith("POSTGRES_")}
        variables.update(
            DEPLOY_ENV=self.env,
            IMAGE_PREFIX=prefix,
            IMAGE_TAG=tag,
            API_PORT=str(self.ports["api"]),
            WEB_PORT=str(self.ports["web"]),
            QDRANT_PORT=str(self.ports["qdrant"]),
            HF_CACHE_VOLUME=HF_CACHE_VOLUME,
        )
        command = ["docker", "compose", "-f", str(self.root / "deploy" / "compose.yml"), "--env-file", str(env_file)]
        return subprocess.run([*command, *args], env=variables, cwd=self.root, **options)

    def _checked(self, prefix: str, tag: str, *args: str, what: str) -> None:
        if self._compose(prefix, tag, *args).returncode != 0:
            raise DeployError(f"{what} failed (see the Docker output above)")

    def pull(self, prefix: str, tag: str) -> None:
        self._checked(prefix, tag, "pull", *IMAGES, what=f"pulling {tag}")

    def has_images(self, prefix: str, tag: str) -> bool:
        return all(self._inspect(f"{prefix}-{name}:{tag}", "{{.Id}}") for name in IMAGES)

    def _inspect(self, ref: str, template: str) -> str:
        result = subprocess.run(["docker", "image", "inspect", "--format", template, ref], capture_output=True)
        return result.stdout.decode().strip() if result.returncode == 0 else ""

    def digests(self, prefix: str, tag: str) -> dict:
        """The registry digest of each image: unlike a tag, it cannot be moved to other content."""
        found = {}
        for name in IMAGES:
            repository = f"{prefix}-{name}"
            entries = json.loads(self._inspect(f"{repository}:{tag}", "{{json .RepoDigests}}") or "null") or []
            digest = next((e.split("@", 1)[1] for e in entries if e.startswith(f"{repository}@")), None)
            if digest is None:
                raise DeployError(f"no registry digest for {repository}:{tag}")
            found[name] = digest
        return found

    def revision(self, ref: str) -> str:
        """The commit an image was built from (label set by CD)."""
        subprocess.run(["docker", "pull", "--quiet", ref], check=True, stdout=subprocess.DEVNULL)
        return self._inspect(ref, '{{index .Config.Labels "org.opencontainers.image.revision"}}')

    def start_data(self, prefix: str, tag: str) -> None:
        subprocess.run(["docker", "volume", "create", HF_CACHE_VOLUME], check=True, stdout=subprocess.DEVNULL)
        self._checked(prefix, tag, "up", "-d", "--wait", "postgres", "qdrant", what="starting PostgreSQL and Qdrant")

    def backup(self, prefix: str, tag: str, target: Path) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        dump = 'pg_dump -Fc -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
        with open(target, "wb") as out:
            result = self._compose(prefix, tag, "exec", "-T", "postgres", "sh", "-c", dump, stdout=out)
        if result.returncode != 0:
            target.unlink(missing_ok=True)
            raise DeployError("the database backup failed: nothing was changed")

    def migrate(self, prefix: str, tag: str) -> None:
        self._checked(prefix, tag, "run", "--rm", "--no-deps", "-T", "api", "alembic", "upgrade", "head",
                      what="the database migration")

    def start_app(self, prefix: str, tag: str) -> None:
        self._checked(prefix, tag, "up", "-d", "--no-deps", *IMAGES, what=f"starting {tag}")

    def stop_app(self, prefix: str, tag: str) -> None:
        self._compose(prefix, tag, "stop", *IMAGES)

    def restarts(self, prefix: str, tag: str) -> int:
        container = self._compose(prefix, tag, "ps", "-a", "-q", "api", capture_output=True).stdout.decode().strip()
        if not container:
            return 0
        result = subprocess.run(["docker", "inspect", "--format", "{{.RestartCount}}", container], capture_output=True)
        return int(result.stdout.decode().strip() or 0) if result.returncode == 0 else 0

    def logs(self, prefix: str, tag: str) -> None:
        self._compose(prefix, tag, "logs", "--tail", "30", "api")


# --- Deployment record and logic ---------------------------------------------------------------------


class Deployer:
    """What is deployed where, and how it changes. One JSON file per environment in deploy/state/."""

    def __init__(self, root: Path = ROOT, docker=None, smoke=smoke_test):
        self.root = root
        self.docker = docker or (lambda env: Docker(env, root))
        self.smoke = smoke

    def state(self, env: str) -> dict:
        path = self.root / "deploy" / "state" / f"{env}.json"
        empty = {"current": None, "previous": None, "passed": {}, "failed": []}
        return empty | json.loads(path.read_text(encoding="utf-8")) if path.exists() else empty

    def save(self, env: str, state: dict) -> None:
        path = self.root / "deploy" / "state" / f"{env}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(temporary, path)

    @contextmanager
    def lock(self, env: str):
        """One change at a time per environment (a manual deploy while 'watch' runs)."""
        path = self.root / "deploy" / "state" / f"{env}.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            raise DeployError(f"another deployment of {env} is running (if not, delete {path})") from None
        try:
            yield
        finally:
            path.unlink(missing_ok=True)

    def deploy(self, env: str, tag: str, prefix: str, timeout: float) -> None:
        """Pull, back up, migrate, start, smoke test. On failure, go back to what was running."""
        with self.lock(env):
            state, docker = self.state(env), self.docker(env)
            docker.pull(prefix, tag)
            digests = docker.digests(prefix, tag)
            self._check_promotion(env, tag, digests)
            docker.start_data(prefix, tag)
            if state["current"]:
                self._backup(env, docker, state["current"], tag)
            docker.migrate(prefix, tag)  # a failure here leaves the running version untouched

            release = {"tag": tag, "prefix": prefix, "digests": digests, "at": now()}
            fallback = state["current"]
            if fallback and fallback["tag"] == tag:
                fallback = state["previous"]
            self._switch(env, docker, release, fallback, timeout)

            if state["current"] and state["current"]["tag"] != tag:
                state["previous"] = state["current"]
            state["current"] = release
            state["passed"][tag] = {"digests": digests, "at": release["at"]}
            state["failed"] = [t for t in state["failed"] if t != tag]
            self.save(env, state)
            say(f"{env} now runs {tag}")

    def rollback(self, env: str, timeout: float) -> None:
        """Back to the previous tag. No migration: the database stays at the newer schema."""
        with self.lock(env):
            state, docker = self.state(env), self.docker(env)
            current, previous = state["current"], state["previous"]
            if not previous:
                raise DeployError(f"{env} has no previous release to go back to")
            try:
                docker.pull(previous["prefix"], previous["tag"])
            except DeployError:
                if not docker.has_images(previous["prefix"], previous["tag"]):
                    raise
                say("the registry is not reachable: using the local images")
            self._switch(env, docker, previous, current, timeout)
            state["current"], state["previous"] = previous, current
            self.save(env, state)
            say(f"{env} rolled back to {previous['tag']}")

    def _switch(self, env: str, docker, release: dict, fallback: dict | None, timeout: float) -> None:
        """Start a release and test it. If it fails, restart the fallback and raise."""
        prefix, tag = release["prefix"], release["tag"]
        ports = ENVIRONMENTS[env]
        try:
            docker.start_app(prefix, tag)
            say(f"smoke testing {tag} (up to {timeout:.0f}s)")
            self.smoke(ports, lambda: docker.restarts(prefix, tag), timeout)
            return
        except (DeployError, KeyboardInterrupt) as exc:
            reason = str(exc) or "interrupted"

        say(f"FAILED: {reason}")
        docker.logs(prefix, tag)
        state = self.state(env)
        state["passed"].pop(tag, None)  # it may have passed before: it does not count any more
        if tag not in state["failed"]:
            state["failed"].append(tag)
        self.save(env, state)
        was_current = (state["current"] or {}).get("tag") == tag  # a redeployment of what was running

        if not fallback:
            docker.stop_app(prefix, tag)
            if was_current:
                state["current"] = None
                self.save(env, state)
            raise DeployError(f"{tag} failed and there is no earlier release: {env} is stopped")
        say(f"rolling back to {fallback['tag']}")
        try:
            docker.start_app(fallback["prefix"], fallback["tag"])
            self.smoke(ports, lambda: docker.restarts(fallback["prefix"], fallback["tag"]), timeout)
        except DeployError as exc:
            raise DeployError(f"{tag} failed, and {fallback['tag']} is unhealthy too: {exc}") from exc
        if was_current:  # the record must say what runs
            state["current"], state["previous"] = fallback, state["current"]
            self.save(env, state)
        raise DeployError(f"{tag} failed ({reason}). {env} is back on {fallback['tag']}")

    def _check_promotion(self, env: str, tag: str, digests: dict) -> None:
        source = PROMOTION_SOURCE.get(env)
        if source is None:
            return
        passed = self.state(source)["passed"].get(tag)
        if not passed:
            raise DeployError(f"{tag} has not passed {source}: deploy it there first")
        if passed["digests"] != digests:
            raise DeployError(f"the images behind {tag} changed since they passed {source}")

    def _backup(self, env: str, docker, current: dict, tag: str) -> None:
        folder = self.root / "deploy" / "backups" / env
        target = folder / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-before-{tag[:12]}.dump"
        docker.backup(current["prefix"], current["tag"], target)
        say(f"database backed up to {target.relative_to(self.root)}")
        for old in sorted(folder.glob("*.dump"))[:-BACKUPS_KEPT]:
            old.unlink()

    def watch_once(self, env: str, prefix: str, timeout: float) -> bool:
        """Deploy the build CD last marked 'staging', unless it runs already or failed before."""
        tag = self.docker(env).revision(f"{prefix}-api:staging")
        if not TAG_PATTERN.fullmatch(tag or ""):
            raise DeployError("the 'staging' image has no revision label")
        state = self.state(env)
        if (state["current"] or {}).get("tag") == tag or tag in state["failed"]:
            return False
        say(f"new build: {tag}")
        self.deploy(env, tag, prefix, timeout)
        return True


# --- init and seed -----------------------------------------------------------------------------------


def init(env: str, root: Path = ROOT, dummy_groq_key: bool = False) -> Path:
    """Create .env.<env> from .env.<env>.example, with random passwords. Never overwrites."""
    content = (root / f".env.{env}.example").read_text(encoding="utf-8")
    content = re.sub("(?m)^([A-Z_]+)=__GENERATE__$", lambda m: f"{m[1]}={secrets.token_urlsafe(32)}", content)
    if dummy_groq_key:
        content = content.replace("\nGROQ_API_KEY=\n", "\nGROQ_API_KEY=dummy-key-for-testing\n")
    target = root / f".env.{env}"
    try:
        with open(target, "x", encoding="utf-8", newline="\n") as out:
            out.write(content)
    except FileExistsError:
        raise DeployError(f"{target.name} already exists: it is left as it is") from None
    return target


def wait_for_qdrant(url: str, timeout: float = 60) -> None:
    """A container that just started does not answer at once."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            if http(f"{url}/collections")[0] == 200:
                return
        except OSError:
            pass
        if time.monotonic() >= deadline:
            raise DeployError(f"Qdrant does not answer on {url}")
        time.sleep(1)


def copy_collection(source: str, target: str, collection: str) -> None:
    """Copy a Qdrant collection through a snapshot. The target collection is replaced."""
    wait_for_qdrant(source)
    wait_for_qdrant(target)
    base = f"{source}/collections/{collection}/snapshots"
    status, body = http(base, data=b"", method="POST", timeout=300)
    if status != 200:
        raise DeployError(f"cannot snapshot '{collection}' on {source} (HTTP {status}). Is it indexed?")
    name = json.loads(body)["result"]["name"]
    try:
        status, snapshot = http(f"{base}/{name}", timeout=300)
        if status != 200:
            raise DeployError(f"cannot download the snapshot (HTTP {status})")
        boundary = uuid.uuid4().hex
        head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"snapshot\"; filename=\"{name}\"\r\n"
                "Content-Type: application/octet-stream\r\n\r\n")
        payload = head.encode() + snapshot + f"\r\n--{boundary}--\r\n".encode()
        status, body = http(
            f"{target}/collections/{collection}/snapshots/upload?priority=snapshot",
            data=payload,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            timeout=600,
        )
        if status != 200:
            raise DeployError(f"cannot restore the snapshot (HTTP {status}): {body[:200]!r}")
    finally:
        http(f"{base}/{name}", method="DELETE", timeout=60)


# --- Command line ------------------------------------------------------------------------------------


def expand_tag(tag: str) -> str:
    """CD tags images with the full commit SHA: accept a short one when git knows it."""
    if re.fullmatch(r"[0-9a-f]{7,39}", tag):
        result = subprocess.run(["git", "rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}"],
                                cwd=ROOT, capture_output=True)
        if result.returncode == 0:
            return result.stdout.decode().strip()
    if not TAG_PATTERN.fullmatch(tag):
        raise DeployError(f"not a valid image tag: {tag!r}")
    return tag


def status(deployer: Deployer) -> None:
    for env, ports in ENVIRONMENTS.items():
        state = deployer.state(env)
        health = read_health(f"http://127.0.0.1:{ports['api']}")
        print(f"{env}  (web http://localhost:{ports['web']}, API http://localhost:{ports['api']})")
        for label in ("current", "previous"):
            release = state[label]
            print(f"  {label:<9} {release['tag'] + '  ' + release['at'] if release else '-'}")
        print(f"  health    {health['status'] if health else 'not running'}")
        if state["failed"]:
            print(f"  failed    {', '.join(state['failed'])}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    environments = list(ENVIRONMENTS)

    def command(name: str, env: bool = True):
        sub = commands.add_parser(name)
        if env:
            sub.add_argument("env", choices=environments)
        return sub

    command("init").add_argument("--dummy-groq-key", action="store_true", help="for testing without a key")
    seed = command("seed")
    seed.add_argument("--from-url", default="http://127.0.0.1:6333", help="Qdrant to copy from (default: dev)")
    seed.add_argument("--collection", default="legalease_e1")
    deploy = command("deploy")
    deploy.add_argument("tag")
    promote = command("promote", env=False)
    rollback = command("rollback")
    watch = command("watch")
    watch.add_argument("--interval", type=float, default=300)
    watch.add_argument("--once", action="store_true", help="check once and exit (for Task Scheduler)")
    command("status", env=False)
    for sub in (deploy, promote, rollback, watch):
        # The first start of a machine downloads the embedding model, which takes a while.
        sub.add_argument("--timeout", type=float, default=900, help="seconds to wait for a healthy API")
    args = parser.parse_args(argv)

    prefix = os.getenv("LEGALEASE_IMAGE_PREFIX", DEFAULT_PREFIX)
    deployer = Deployer()
    try:
        if args.command == "init":
            target = init(args.env, dummy_groq_key=args.dummy_groq_key)
            say(f"created {target.name}. Open it and set GROQ_API_KEY.")
        elif args.command == "seed":
            docker = Docker(args.env)
            docker.start_data(prefix, "seed")  # the tag is unused: only the databases start
            copy_collection(args.from_url, f"http://127.0.0.1:{docker.ports['qdrant']}", args.collection)
            say(f"{args.collection} copied to {args.env}")
        elif args.command == "deploy":
            deployer.deploy(args.env, expand_tag(args.tag), prefix, args.timeout)
        elif args.command == "promote":
            release = deployer.state("staging")["current"]
            if not release:
                raise DeployError("staging has no release to promote")
            deployer.deploy("prod", release["tag"], release["prefix"], args.timeout)
        elif args.command == "rollback":
            deployer.rollback(args.env, args.timeout)
        elif args.command == "status":
            status(deployer)
        elif args.command == "watch":
            if args.env != "staging":
                raise DeployError("only staging is deployed automatically: use 'promote' for prod")
            while True:
                try:
                    with_tag = deployer.watch_once(args.env, prefix, args.timeout)
                    if args.once:
                        say("deployed" if with_tag else "nothing new")
                        return 0
                except (DeployError, subprocess.CalledProcessError, OSError) as exc:
                    say(f"ERROR: {exc}")
                    if args.once:
                        return 1
                time.sleep(args.interval)
    except (DeployError, subprocess.CalledProcessError, OSError) as exc:
        say(f"ERROR: {exc}")
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
