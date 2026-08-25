"""Alg-12 (part 1) — execute_real + RealSandbox (hybrid real-execution routing).

Realises ``plan.md §2`` Alg-12 (the ``execute_real`` half) and
``pipeline_reconstruction.md §3.3`` (lines 328–343). kimi-k2.md §3.1.1
(line 276), verbatim: *"real execution sandboxes for scenarios where
authenticity is crucial, particularly in coding and software engineering
… ground-truth feedback through objective metrics such as test suite
pass rates."* The K8s sandbox infra is described in kimi-k2.md §3.2.1
(>10000 concurrent instances); the synthesis pipeline reuses it
(reconstruction §3.3 line 332, ``[inf:reason: reuse §3.2.1 sandbox infra]``).

The hybrid routing predicate is ``task.domain in SANDBOX_DOMAINS``
(verbatim from kimi-k2.md §3.1.1 line 276 + reconstruction §3.3 lines
336–340). The ``kubernetes`` Python client is lazy-imported inside
:meth:`RealSandbox.run` so non-sandbox runs (every non-coding/SWE domain)
do not require the dependency (plan §5 Phase-3 note).

Ported verbatim from ``k2-agentic/src/k2_agentic/stage3/real_sandbox.py``
onto the ``toolsynth`` schemas, plus the
:class:`toolsynth.environment.base.BaseEnvironment` contract:
:meth:`RealSandbox.execute` is the BaseEnvironment-shaped entry point —
it reads the code payload from ``arguments["code"]`` (the coding/SWE
"tool" is the code submission itself; the k2 rollout instead built a
``ToolCall`` and called :func:`execute_real` directly, which remains
exported verbatim) — and :meth:`RealSandbox.render_observation` renders
the same string the k2 rollout would append
(``_obs_to_tool_message``: ``response`` on success, else
``"error=<err>: <response>"``).
"""

from __future__ import annotations

from typing import Any, Optional, Protocol

from toolsynth.environment.base import BaseEnvironment
from toolsynth.schemas.observation import Obs
from toolsynth.schemas.trajectory import SANDBOX_DOMAINS, Task, ToolCall

# kimi-k2.md §3.2.1: *>10000 concurrent instances*. Recorded as the cited
# floor; the constructor takes the cap as an injectable parameter so a
# real deployment can pin it to its cluster size.
DEFAULT_MAX_CONCURRENT: int = 10000


class RoutingError(RuntimeError):
    """Raised when ``execute_real`` is called for a non-sandbox domain.

    The driver (Alg-14) is responsible for routing by fidelity-sensitivity
    (``task.domain ∈ SANDBOX_DOMAINS``); calling ``execute_real`` on a
    task outside that set is a programmer error, not a runtime branch
    (plan §2 line 522).
    """


class K8sSandboxLike(Protocol):
    """Minimal interface a K8s sandbox client must satisfy.

    Decouples :class:`RealSandbox` from the (lazy-imported)
    :mod:`kubernetes` client so tests can inject a fake. The real
    :class:`K8sSandbox` adapter below implements this with the python
    ``kubernetes`` package.
    """

    def run(self, code: str, tests: Any) -> "SandboxResult":
        """Submit ``code`` + ``tests``; return the :class:`SandboxResult`."""


class SandboxResult:
    """The structured outcome of one sandbox run.

    Carries the test-suite ``pass_rate`` (kimi-k2.md §3.1.1 line 276
    ground-truth reward) plus the stdout and a boolean ``passed``
    convenience flag.
    """

    def __init__(
        self,
        *,
        pass_rate: float,
        stdout: str = "",
        passed: Optional[bool] = None,
    ) -> None:
        self.pass_rate = pass_rate
        self.stdout = stdout
        # When ``passed`` is None, derive from pass_rate == 1.0.
        self.passed = passed if passed is not None else (pass_rate >= 1.0)


class K8sSandbox:
    """Concrete :class:`K8sSandboxLike` adapter over the python ``kubernetes`` client.

    Constructs the K8s clients eagerly but does NOT import ``kubernetes``
    at module import time — the import happens lazily inside
    :meth:`_ensure_clients` so importing this module (and hence the whole
    ``stage3`` package) is side-effect-free for non-sandbox runs.

    The actual K8s submission follows ``kimi-k2.md §3.2.1``'s sandbox
    infra model: submit a pod/job with resource limits and a timeout,
    poll ``pod.status.phase`` until ``Succeeded``/``Failed``, then read
    stdout and the test-runner's exit code as the ``pass_rate``
    ground-truth reward (plan §1 ``kubernetes`` row).
    """

    def __init__(
        self,
        *,
        namespace: str = "default",
        image: str = "python:3.11-slim",
        kubeconfig_path: Optional[str] = None,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        poll_timeout_seconds: float = 600.0,
        poll_interval_seconds: float = 2.0,
    ) -> None:
        self.namespace = namespace
        self.image = image
        self.kubeconfig_path = kubeconfig_path
        self.max_concurrent = max_concurrent
        self.poll_timeout_seconds = poll_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        # Lazily constructed K8s clients (``CoreV1Api`` / ``BatchV1Api``).
        self._core_v1: Any = None
        self._batch_v1: Any = None

    def _ensure_clients(self) -> None:
        """Lazy-import ``kubernetes`` and build the API clients on first use."""
        if self._core_v1 is not None and self._batch_v1 is not None:
            return
        # Lazy import: non-sandbox runs never reach this path, so the
        # ``kubernetes`` package is NOT a hard dependency of the method
        # (plan §5 Phase-3 ``real_sandbox`` note). A runtime RuntimeError
        # is raised only when a sandbox run is attempted without it.
        try:
            from kubernetes import client, config  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - env-dependent
            raise RuntimeError(
                "K8sSandbox requires the 'kubernetes' package; install it "
                "for the real-execution path, or route non-sandbox "
                "domains through WorldModelSimulator."
            ) from exc
        if self.kubeconfig_path is not None:
            config.load_kubeconfig(config_file=self.kubeconfig_path)
        else:
            # Try in-cluster config first (the >10k-instance pool runs
            # in-cluster); fall back to the user's kubeconfig.
            try:
                config.load_incluster_config()
            except Exception:
                config.load_kubeconfig()
        self._core_v1 = client.CoreV1Api()
        self._batch_v1 = client.BatchV1Api()

    def run(self, code: str, tests: Any) -> SandboxResult:
        """Submit ``code`` + ``tests`` to the K8s sandbox; return the result.

        Implements the kimi-k2.md §3.2.1 sandbox infra pattern: create a
        pod with the ``code`` + ``tests`` mounted, poll until it
        terminates, read the test-runner's stdout and exit code, and
        derive the ``pass_rate`` ground-truth reward.

        Concrete pod-spec assembly is delegated to :meth:`_build_pod`; the
        polling loop is delegated to :meth:`_poll_pod`.
        """
        self._ensure_clients()
        pod_name = self._submit_pod(code, tests)
        stdout, exit_ok = self._poll_pod(pod_name)
        # The test-runner emits a pass_rate in its stdout (K2 §3.2.1
        # convention: the sandbox runner reports ``pass_rate=k/n`` on its
        # last line). Parse defensively; default to 0.0 / 1.0 mapping.
        pass_rate = _parse_pass_rate(stdout, exit_ok)
        return SandboxResult(pass_rate=pass_rate, stdout=stdout, passed=exit_ok)

    # --- K8s plumbing -------------------------------------------------------

    def _submit_pod(self, code: str, tests: Any) -> str:
        """Create one pod running the test-suite; return its name.

        The pod spec carries resource limits and the test-runner command
        (plan §1 ``kubernetes`` row: ``create_namespaced_pod(...)`` with
        resource limits and a timeout).
        """
        import uuid

        pod_name = f"k2-sandbox-{uuid.uuid4().hex[:12]}"
        # Build the test-runner command: write ``code`` to a file, run the
        # ``tests`` runner against it, print ``pass_rate=<k>/<n>``. The
        # tests payload is JSON-serialisable so it survives the command
        # line; the runner is the caller's responsibility (the task
        # carries the tests payload per :class:`Task.tests`).
        cmd = _build_test_command(code, tests)
        manifest = {
            "metadata": {"name": pod_name, "labels": {"app": "k2-sandbox"}},
            "spec": {
                "restartPolicy": "Never",
                "containers": [
                    {
                        "name": "runner",
                        "image": self.image,
                        "command": cmd,
                        "resources": {
                            "limits": {"cpu": "1", "memory": "1Gi"},
                            "requests": {"cpu": "500m", "memory": "512Mi"},
                        },
                    }
                ],
            },
        }
        self._core_v1.create_namespaced_pod(namespace=self.namespace, body=manifest)
        return pod_name

    def _poll_pod(self, pod_name: str) -> tuple[str, bool]:
        """Poll ``pod_name`` until terminal; return ``(stdout, exit_ok)``.

        Reads ``pod.status.phase`` until ``Succeeded`` / ``Failed``, then
        reads the pod log as the test-runner stdout (plan §1
        ``kubernetes`` row: ``read_namespaced_pod_log(name, namespace)``).
        """
        import time

        deadline = time.monotonic() + self.poll_timeout_seconds
        while time.monotonic() < deadline:
            pod = self._core_v1.read_namespaced_pod(name=pod_name, namespace=self.namespace)
            phase = pod.status.phase
            if phase in ("Succeeded", "Failed"):
                stdout = self._core_v1.read_namespaced_pod_log(
                    name=pod_name, namespace=self.namespace
                )
                return (stdout or ""), phase == "Succeeded"
            time.sleep(self.poll_interval_seconds)
        # Timeout — treat as failure with empty stdout.
        return "", False


class RealSandbox(BaseEnvironment):
    """The Alg-12 hybrid-execution environment wrapper.

    Holds the K8s sandbox client and the task whose domain routed here.
    Exposes :meth:`run` so the rollout loop (Alg-12) can call
    ``env.sandbox.run(code, tests)`` uniformly with the simulator path.
    As a :class:`~toolsynth.environment.base.BaseEnvironment`,
    :meth:`execute` routes one code-submission call through
    :func:`execute_real` and returns the pass-rate :class:`Obs`.
    """

    def __init__(self, task: Task, k8s_client: K8sSandboxLike) -> None:
        """Construct the wrapper.

        Args:
            task: the rubric-paired task; ``task.domain`` MUST be in
                :data:`~toolsynth.schemas.trajectory.SANDBOX_DOMAINS`
                (the routing predicate, verbatim kimi-k2.md §3.1.1 line 276).
            k8s_client: the K8s sandbox client (or a fake for tests).
        """
        if task.domain not in SANDBOX_DOMAINS:
            raise RoutingError(
                f"RealSandbox: task.domain {task.domain!r} not in "
                f"SANDBOX_DOMAINS={sorted(SANDBOX_DOMAINS)} (kimi-k2.md "
                "§3.1.1 line 276 routing predicate)."
            )
        self.task = task
        self.sandbox = k8s_client

    def initialize(self, task: Any = None) -> None:
        """BaseEnvironment contract — re-target this wrapper at ``task``.

        Re-runs the construction-time routing validation (the k2 rollout
        instead built a fresh ``RealSandbox`` per task; the reset lets one
        environment instance serve sequential tasks). Returns ``None`` —
        the real sandbox has no stateful simulator state to seed.
        """
        if task is None:
            return None
        if task.domain not in SANDBOX_DOMAINS:
            raise RoutingError(
                f"RealSandbox.initialize: task.domain {task.domain!r} not in "
                f"SANDBOX_DOMAINS={sorted(SANDBOX_DOMAINS)} (kimi-k2.md "
                "§3.1.1 line 276 routing predicate)."
            )
        self.task = task
        return None

    def run(self, code: str, tests: Any) -> SandboxResult:
        """Run ``code`` against ``tests`` in the sandbox; return the result."""
        return self.sandbox.run(code, tests)

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> Obs:
        """BaseEnvironment contract — submit one code-execution call.

        The coding/SWE "tool" is the code submission itself, so the code
        payload is read from ``arguments["code"]`` (the argument dict the
        BaseEnvironment contract passes through; the k2 rollout carried
        it on ``ToolCall.code`` instead). Delegates to :func:`execute_real`
        and returns the pass-rate :class:`Obs` (``pass_rate`` set,
        ``response`` carrying the sandbox stdout, ``error`` empty on full
        pass / ``"test_failure"`` otherwise, ``outcome`` left ``None``).
        """
        call = ToolCall(
            id=f"call_real_{tool_name}",
            tool=tool_name,
            args=dict(arguments),
            code=arguments.get("code"),
        )
        return execute_real(call, self.task, self.sandbox)

    def tool_definitions(self) -> None:
        """BaseEnvironment contract — ``None`` (free-form code emission).

        Coding/SWE: the teacher emits code via the final-answer path; no
        function-call tool schemas are needed (the sandbox runs the code,
        not an API call) — same decision as the k2 rollout's
        ``_tool_schemas_for`` on the ``RealSandbox`` branch.
        """
        return None

    def render_observation(self, result: Any) -> str:
        """Render an :class:`Obs` as the ``tool``-message content.

        Same rendering as the k2 rollout's ``_obs_to_tool_message``
        (``stage3/rollout.py``): the bare ``response`` on success, else
        ``"error=<err>: <response>"``.
        """
        obs: Obs = result
        return obs.response if obs.error == "" else f"error={obs.error}: {obs.response}"


def execute_real(call: ToolCall, task: Task, sandbox: K8sSandboxLike) -> Obs:
    """Execute ``call`` in the real sandbox; return the ground-truth Obs (Alg-12).

    Implements ``pipeline_reconstruction.md §3.3`` (lines 336–340):

    1. Assert ``task.domain ∈ SANDBOX_DOMAINS`` (else :class:`RoutingError`).
    2. Submit ``call.code`` against ``task.tests`` in the sandbox
       (>10k concurrent instances, kimi-k2.md §3.2.1).
    3. Build the :class:`Obs` with ``pass_rate`` as the ground-truth reward
       (kimi-k2.md §3.1.1 line 276: *"test suite pass rates"*) and the
       sandbox stdout as the ``response`` payload.

    Args:
        call: the tool call carrying the ``code`` to execute.
        task: the rubric-paired task whose ``tests`` payload grounds the
            pass-rate computation.
        sandbox: the K8s sandbox client.

    Returns:
        An :class:`Obs` with ``pass_rate`` set, ``response`` carrying the
        sandbox stdout, ``error`` empty on full pass / ``"test_failure"``
        on any failure. ``outcome`` is left ``None`` (real-sandbox Obs do
        not carry a controlled-stochasticity tag).
    """
    if task.domain not in SANDBOX_DOMAINS:
        raise RoutingError(
            f"execute_real: task.domain {task.domain!r} not in SANDBOX_DOMAINS "
            f"(kimi-k2.md §3.1.1 line 276). Route via WorldModelSimulator instead."
        )
    code = call.code if call.code is not None else ""
    if not code:
        return Obs(
            error="empty_code",
            response="execute_real: ToolCall.code is empty; nothing to run.",
            pass_rate=0.0,
        )
    result = sandbox.run(code, task.tests)
    return Obs(
        error="" if result.passed else "test_failure",
        response=result.stdout,
        pass_rate=result.pass_rate,
    )


# --- helpers ----------------------------------------------------------------


def _build_test_command(code: str, tests: Any) -> list[str]:
    """Build the test-runner command for the K8s pod.

    The runner writes ``code`` to a file and invokes a test harness against
    it, printing ``pass_rate=<k>/<n>`` on the last line. The exact test
    harness depends on ``task.tests``; the default is ``pytest``-shaped
    (the common coding/SWE convention).
    """
    import json
    import shlex

    tests_json = json.dumps(tests, default=str)
    # Use a heredoc to embed the code safely (avoid shell-escaping issues).
    return [
        "sh", "-c",
        f"printf %s {shlex.quote(code)} > /tmp/solution.py && "
        f"printf %s {shlex.quote(tests_json)} > /tmp/tests.json && "
        "python -m pytest -q /tmp/tests.json --json-report --json-report-file=/tmp/report.json "
        "|| true; "
        "python -c \"import json,sys;"
        "r=json.load(open('/tmp/report.json'));"
        "s=r.get('summary',{});"
        "p=s.get('passed',0);f=s.get('failed',0);"
        "n=p+f;"
        "print('pass_rate='+str(p)+'/'+str(n) if n else 'pass_rate=0/0')"
        "\"",
    ]


def _parse_pass_rate(stdout: str, exit_ok: bool) -> float:
    """Parse ``pass_rate=k/n`` from the test-runner stdout.

    Returns ``1.0`` on a clean exit with no parsable line (defensive), and
    ``0.0`` on failure with no parsable line.
    """
    if not stdout:
        return 1.0 if exit_ok else 0.0
    last_line = stdout.strip().splitlines()[-1] if stdout.strip() else ""
    if not last_line.startswith("pass_rate="):
        return 1.0 if exit_ok else 0.0
    payload = last_line[len("pass_rate="):]
    if "/" not in payload:
        try:
            return float(payload)
        except ValueError:
            return 1.0 if exit_ok else 0.0
    num_str, _, den_str = payload.partition("/")
    try:
        num = float(num_str)
        den = float(den_str)
    except ValueError:
        return 1.0 if exit_ok else 0.0
    if den <= 0:
        return 0.0
    return num / den


__all__ = [
    "DEFAULT_MAX_CONCURRENT",
    "RoutingError",
    "K8sSandboxLike",
    "SandboxResult",
    "K8sSandbox",
    "RealSandbox",
    "execute_real",
]
