"""Implementation of the ``roottrace rca`` command.

The command accepts a local repository, a GitHub Issue-style Markdown/JSON
file, a model name, an output directory, and optional stack trace / CI log /
PR diff files. It runs the full local pipeline:

Issue -> Specialists -> Evidence -> Hypotheses -> Verification -> RCA Report.

The analyzed repository is always read-only; runtime tests execute only in a
disposable sandbox copy, and every artifact is written inside the configured
output directory.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from roottrace.agents import (
    LeadSynthesizer,
    PlanError,
    ProviderProtocol,
    SynthesisError,
)
from roottrace.agents.schema import PlanBudgets
from roottrace.agents.synthesis import failed_synthesis_report
from roottrace.artifacts import (
    ARTIFACT_EVIDENCE_GRAPH,
    ARTIFACT_HYPOTHESES,
    ARTIFACT_INCIDENT,
    ARTIFACT_INVESTIGATION_PLAN,
    ARTIFACT_RCA_REPORT,
    ARTIFACT_VERIFICATION,
    ArtifactWriter,
)
from roottrace.diagnostics import (
    DiagnosticSeverity,
    PipelineDiagnostic,
    merge_diagnostics,
    project_diagnostics,
)
from roottrace.evidence.graph import EvidenceGraph
from roottrace.evidence.schema import AgentRole, FindingStatus
from roottrace.github import (
    GitHubClient,
    GitHubClientError,
    GitHubIngestor,
    GitHubRepositoryError,
    prepare_github_repository,
    resolve_default_branch_revision,
)
from roottrace.incident.builder import list_tracked_source_files
from roottrace.incident.loader import LoadedIncident, load_incident
from roottrace.llm.provider import create_provider_from_config
from roottrace.llm.usage import UsageTracker
from roottrace.orchestrator import RcaOrchestrator, RcaRunResult
from roottrace.reporting import RCAReport, render_rca_markdown
from roottrace.runtime import RuntimeVerificationSandbox, Workspace
from roottrace.runtime.docker import (
    DockerEnvironment,
    DockerEnvironmentPreparer,
    EnvironmentPreparationError,
)
from roottrace.runtime.sandbox import SandboxSetupError
from roottrace.tools import RcaToolRegistry
from roottrace.tracing import TraceEvent, TraceWriter
from roottrace.verification import RuntimeTestVerifier, VerificationRun
from roottrace.verification.verifier import unavailable_verification

_TRACE_STAGE = "RCA"
_RUN_SUMMARY = "run_summary.json"
_EXECUTION_TRACE = "execution_trace.jsonl"


class RcaCliResult(BaseModel):
    """Typed outcome of one ``roottrace rca`` pipeline run."""

    incident_id: str
    run: RcaRunResult
    verification: VerificationRun
    report: RCAReport
    output_dir: str
    artifacts: list[str] = Field(default_factory=list)


def add_rca_subparser(subparsers: Any) -> None:
    """Register the ``rca`` subcommand on the RootTrace CLI parser."""
    parser = subparsers.add_parser(
        "rca",
        help="Run RootTrace RCA on a local repository",
    )
    parser.add_argument("--repo", required=True, help="Path to the target repository")
    parser.add_argument("--verification-image", help="Local Docker image for isolated verification")
    parser.add_argument("--verification-backend", choices=("docker", "host"), default="docker")
    parser.add_argument("--verification-snapshot", choices=("git_clone", "cow_auto"), default="git_clone")
    parser.add_argument("--verification-image-map", type=Path, help="SWE-bench instance image mapping JSON")
    parser.add_argument("--verification-requirements", type=Path, help="Hash-pinned requirements file")
    parser.add_argument("--verification-index-url", help="HTTPS index for controlled wheel download")
    parser.add_argument(
        "--issue",
        required=True,
        help="Path to the Issue Markdown/JSON file",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name from config file or direct model identifier",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for RCA artifacts",
    )
    parser.add_argument(
        "--stack-trace",
        default=None,
        help="Optional stack trace file",
    )
    parser.add_argument(
        "--ci-log",
        default=None,
        help="Optional CI log file",
    )
    parser.add_argument(
        "--pr-diff",
        default=None,
        help="Optional PR diff/context file",
    )


def add_analyze_subparser(subparsers: Any) -> None:
    """Register direct GitHub Issue/PR analysis."""
    parser = subparsers.add_parser(
        "analyze",
        help="Analyze a GitHub Issue or Pull Request URL",
    )
    parser.add_argument("url", help="Canonical GitHub Issue or Pull Request URL")
    parser.add_argument("--verification-image", help="Local Docker image for isolated verification")
    parser.add_argument(
        "--model",
        default=None,
        help="Model name from config file or direct model identifier",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for RCA artifacts (default: output/<resource>)",
    )
    parser.add_argument(
        "--repo-cache",
        default=None,
        help="Directory for cached GitHub repository mirrors",
    )
    parser.add_argument(
        "--github-token",
        default=None,
        help="GitHub token (otherwise GITHUB_TOKEN is used)",
    )
    parser.add_argument(
        "--github-timeout",
        type=float,
        default=30.0,
        help="GitHub API request timeout in seconds",
    )
    parser.add_argument(
        "--include-review-comments",
        action="store_true",
        help="Include bounded pull request review-comment evidence",
    )


def run_rca_command(args: argparse.Namespace) -> int:
    """Run the RCA pipeline from parsed CLI arguments."""
    try:
        loaded = load_incident(
            issue_path=args.issue,
            repo_path=args.repo,
            stack_trace_path=args.stack_trace,
            ci_log_path=args.ci_log,
            pr_diff_path=args.pr_diff,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"RCA input error: {exc}", file=sys.stderr)
        return 2

    def provider_factory() -> ProviderProtocol:
        return create_provider_from_config(model_name=args.model)

    log_sources: dict[str, Path] = {}
    if args.ci_log:
        log_sources["ci.log"] = Path(args.ci_log)
    if args.stack_trace:
        log_sources["stack_trace.log"] = Path(args.stack_trace)
    try:
        result = run_rca_pipeline(
            loaded,
            args.repo,
            args.output_dir,
            provider_factory=provider_factory,
            log_sources=log_sources,
            verification_backend=args.verification_backend,
            verification_snapshot=args.verification_snapshot,
            verification_image=getattr(args, "verification_image", None),
            verification_image_map=getattr(args, "verification_image_map", None),
            verification_requirements=getattr(args, "verification_requirements", None),
            verification_index_url=getattr(args, "verification_index_url", None),
        )
    except (PlanError, SynthesisError, ValueError, RuntimeError) as exc:
        print(f"RCA run failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"RCA complete: incident={result.incident_id} "
        f"status={result.run.status.value} output={result.output_dir}"
    )
    return 0


def run_analyze_command(args: argparse.Namespace) -> int:
    """Fetch a GitHub resource, prepare its revision, and run existing RCA."""
    try:
        client = GitHubClient(token=args.github_token, timeout=args.github_timeout)
        if getattr(args, "include_review_comments", False):
            ingestor = GitHubIngestor(client, include_review_comments=True)
        else:
            ingestor = GitHubIngestor(client)
        fetched = ingestor.fetch(args.url)
        cache_dir = Path(args.repo_cache or Path.home() / ".cache" / "roottrace" / "github")
        if fetched.reference.kind == "issue":
            revision = resolve_default_branch_revision(
                fetched.reference.repository,
                cache_dir=cache_dir,
                clone_url=None,
                token=client.token,
            )
            normalized = ingestor.normalize(fetched, base_commit=revision)
        else:
            normalized = ingestor.normalize(fetched)
            revision = normalized.base_commit
        policy = getattr(normalized.incident, "git_verification_policy", None)
        history_depth = getattr(policy, "history_depth", 1)
        output_dir = (
            Path(args.output_dir)
            if args.output_dir
            else Path("output") / normalized.incident.id
        )
        with prepare_github_repository(
            fetched.reference.repository,
            revision,
            cache_dir=cache_dir,
            clone_url=normalized.repository_url,
            token=client.token,
            history_depth=history_depth,
        ) as prepared:
            def provider_factory() -> ProviderProtocol:
                return create_provider_from_config(model_name=args.model)

            result = run_rca_pipeline(
                normalized.loaded_incident,
                prepared.repo,
                output_dir,
                provider_factory=provider_factory,
                verification_image=getattr(args, "verification_image", None),
            )
    except (
        GitHubClientError,
        GitHubRepositoryError,
        PlanError,
        SynthesisError,
        ValueError,
        RuntimeError,
    ) as exc:
        print(f"GitHub analysis failed: {exc}", file=sys.stderr)
        return 1
    print(
        f"RCA complete: incident={result.incident_id} "
        f"status={result.run.status.value} output={result.output_dir}"
    )
    return 0


def run_rca_pipeline(
    loaded: LoadedIncident,
    repo: str | Path,
    output_dir: str | Path,
    *,
    provider_factory: Callable[[], ProviderProtocol],
    budgets: PlanBudgets | None = None,
    log_sources: dict[str, str | Path] | None = None,
    worker_concurrency: int = 3,
    enabled_roles: frozenset[AgentRole] | None = None,
    retriever: Any | None = None,
    retrieval_mode: str = "off",
    history_excluded_ids: frozenset[str] = frozenset(),
    verification_backend: str = "docker",
    verification_snapshot: str = "git_clone",
    verification_image: str | None = None,
    verification_image_map: Path | None = None,
    verification_swebench_auto: bool = False,
    verification_pull_missing: bool = False,
    verification_bootstrap_pytest: bool = False,
    verification_requirements: Path | None = None,
    verification_index_url: str | None = None,
    preparation_timeout_seconds: int = 180,
    verification_wait_seconds: int = 30,
) -> RcaCliResult:
    """Run the full local RCA pipeline and persist all artifacts."""
    output = Path(output_dir).resolve()
    repo_path = Path(repo).resolve()
    if output == repo_path or repo_path in output.parents:
        raise ValueError("RCA output directory must be outside the analyzed repository")
    output.mkdir(parents=True, exist_ok=True)
    budgets = budgets or PlanBudgets()
    incident = loaded.incident
    external_root = _stage_external_logs(output, log_sources or {})

    registry = RcaToolRegistry(
        Workspace(repo_path),
        external_root=external_root,
        base_commit=incident.base_commit,
        history_depth=incident.git_verification_policy.history_depth,
    )
    orchestrator = RcaOrchestrator(
        lead_provider=provider_factory(),
        issue_ci_provider=provider_factory(),
        code_provider=provider_factory(),
        git_history_provider=provider_factory(),
        registry=registry,
        budgets=budgets,
        worker_concurrency=worker_concurrency,
        enabled_roles=enabled_roles,
        retriever=retriever,
        retrieval_mode=retrieval_mode,
        history_excluded_ids=history_excluded_ids,
    )
    if verification_backend not in {"host", "docker"}:
        raise ValueError("verification_backend must be host or docker")
    preparation_pool = ThreadPoolExecutor(max_workers=1) if verification_backend == "docker" else None
    preparation = None
    if preparation_pool is not None:
        preparer = DockerEnvironmentPreparer(
            verification_image,
            instance_id=incident.id if verification_image_map or verification_swebench_auto else None,
            swebench_image=verification_swebench_auto,
            pull_missing=verification_pull_missing,
            bootstrap_pytest=verification_bootstrap_pytest,
            prefer_testbed_python=verification_swebench_auto or verification_image_map is not None,
            image_map=verification_image_map,
            requirements=verification_requirements,
            index_url=verification_index_url,
            timeout_seconds=preparation_timeout_seconds,
            wheels_parent=output,
        )
        preparation = preparation_pool.submit(preparer.prepare, incident.base_commit)
    try:
        run_result = orchestrator.run(loaded, repo, output_dir=output)
    finally:
        if preparation_pool is not None:
            preparation_pool.shutdown(wait=False, cancel_futures=True)

    environment: DockerEnvironment | None = None
    environment_error: str | None = None
    if preparation is not None:
        try:
            environment = preparation.result(timeout=verification_wait_seconds)
        except FutureTimeout:
            environment_error = "Docker environment preparation exceeded verification wait limit"
        except EnvironmentPreparationError as exc:
            environment_error = f"Docker environment unavailable: {exc}"
        except Exception as exc:  # noqa: BLE001 - environment failures must not abort RCA
            environment_error = f"Docker environment preparation failed: {type(exc).__name__}"

    trace = TraceWriter(output / _EXECUTION_TRACE)
    _trace(trace, incident.id, "verification_start", run_result)
    try:
        verification = _run_verification(
            repo_path,
            loaded,
            run_result.graph,
            work_dir=output,
            docker_environment=environment,
            unavailable_reason=environment_error,
            snapshot_method=verification_snapshot,
        )
    except SandboxSetupError as exc:
        reason = str(exc)
        verification = unavailable_verification(run_result.graph, reason)
        diagnostics = merge_diagnostics(
            run_result.diagnostics,
            [
                PipelineDiagnostic(
                    code="verification.sandbox_setup_failed",
                    stage="verification",
                    severity=DiagnosticSeverity.RECOVERABLE,
                    message=reason[:500],
                )
            ],
        )
        run_result = run_result.model_copy(
            update={
                "diagnostics": diagnostics,
                "errors": project_diagnostics(diagnostics),
            }
        )
    _trace(trace, incident.id, "verification_end", run_result)

    # Keep executed verification auditable even if final model synthesis fails.
    writer = ArtifactWriter(output)
    writer.write_model(ARTIFACT_INCIDENT, incident)
    writer.write_model(ARTIFACT_INVESTIGATION_PLAN, run_result.plan)
    writer.write_model(ARTIFACT_EVIDENCE_GRAPH, verification.graph)
    _persist_hypotheses(writer, verification.graph)
    _persist_verification(writer, verification)
    writer.write_dict(
        "verification_environment.json",
        {
            "backend": verification_backend,
            "image_reference": environment.reference if environment else None,
            "image_digest": environment.digest if environment else None,
            "base_image_digest": environment.base_digest if environment else None,
            "image_platform": environment.platform if environment else None,
            "python_version": environment.python_version if environment else None,
            "cache_key": environment.cache_key if environment else None,
            "image_pulled": environment.pulled if environment else None,
            "python_executable": environment.python_executable if environment else None,
            "python_path": environment.execution_path if environment else None,
            "pytest_bootstrapped": environment.pytest_bootstrapped if environment else None,
            "image_cache_hit": environment.cache_hit if environment else None,
            "preparation_error": environment_error,
        },
    )
    _persist_agent_artifacts(writer, verification.graph)

    _trace(trace, incident.id, "synthesis_start", run_result)
    synthesis_usage = UsageTracker()
    synthesizer = LeadSynthesizer(
        provider=provider_factory(),
        usage=synthesis_usage,
    )
    try:
        report = synthesizer.synthesize(verification.graph, verification)
    except SynthesisError as exc:
        diagnostics = merge_diagnostics(
            run_result.diagnostics,
            [
                PipelineDiagnostic(
                    code="synthesis.invalid_report",
                    stage="synthesis",
                    severity=DiagnosticSeverity.RECOVERABLE,
                    message=str(exc)[:500],
                    agent=AgentRole.LEAD,
                )
            ],
        )
        run_result = run_result.model_copy(
            update={
                "status": FindingStatus.PARTIAL,
                "diagnostics": diagnostics,
                "errors": project_diagnostics(diagnostics),
            }
        )
        report = failed_synthesis_report(
            verification.graph, verification, synthesis_usage, str(exc),
        )
    if synthesizer.diagnostics:
        diagnostics = merge_diagnostics(
            run_result.diagnostics,
            synthesizer.diagnostics,
        )
        run_result = run_result.model_copy(
            update={
                "diagnostics": diagnostics,
                "errors": project_diagnostics(diagnostics),
            }
        )
    tracked_sources = set(list_tracked_source_files(repo_path, incident.base_commit))
    valid_locations = [
        location for location in report.top_k_locations
        if location.path in tracked_sources
    ]
    if len(valid_locations) != len(report.top_k_locations):
        rejected = [
            location.path for location in report.top_k_locations
            if location.path not in tracked_sources
        ]
        report = report.model_copy(update={"top_k_locations": valid_locations})
        diagnostics = merge_diagnostics(
            run_result.diagnostics,
            [PipelineDiagnostic(
                code="synthesis.invalid_location",
                stage="synthesis",
                severity=DiagnosticSeverity.RECOVERABLE,
                message=(
                    "Top-K locations are not tracked source files at base commit: "
                    f"{str(rejected)[:400]}"
                ),
                agent=AgentRole.LEAD,
            )],
        )
        run_result = run_result.model_copy(update={
            "diagnostics": diagnostics,
            "errors": project_diagnostics(diagnostics),
        })
    _trace(trace, incident.id, "synthesis_end", run_result)

    writer.write_model(ARTIFACT_RCA_REPORT, report)
    (output / "rca_report.md").write_text(
        render_rca_markdown(report),
        encoding="utf-8",
    )
    artifacts = _persist_run_summary(
        writer,
        output,
        run_result,
        verification,
        report,
        synthesizer_usage=report.usage,
    )
    return RcaCliResult(
        incident_id=incident.id,
        run=run_result,
        verification=verification,
        report=report,
        output_dir=str(output),
        artifacts=artifacts,
    )


def _stage_external_logs(
    output: Path,
    log_sources: dict[str, str | Path],
) -> Path:
    """Copy external logs into the output directory with stable names."""
    external_root = output / "inputs"
    external_root.mkdir(parents=True, exist_ok=True)
    for name, source in log_sources.items():
        source_path = Path(source)
        if not source_path.is_file():
            raise ValueError(f"external log file not found: {source_path}")
        shutil.copyfile(source_path, external_root / name)
    return external_root


def _run_verification(
    repo: Path,
    loaded: LoadedIncident,
    graph: EvidenceGraph,
    *,
    work_dir: Path | None = None,
    docker_environment: DockerEnvironment | None = None,
    unavailable_reason: str | None = None,
    snapshot_method: str = "git_clone",
) -> VerificationRun:
    sandbox = RuntimeVerificationSandbox(
        repo,
        base_commit=loaded.incident.base_commit,
        work_dir=work_dir,
        docker_environment=docker_environment,
        unavailable_reason=unavailable_reason,
        snapshot_method=snapshot_method,
        metrics_path=work_dir / "sandbox_metrics.json" if work_dir is not None else None,
    )
    try:
        return RuntimeTestVerifier(sandbox).verify(graph)
    finally:
        sandbox.close()
def _persist_hypotheses(writer: ArtifactWriter, graph: EvidenceGraph) -> None:
    writer.write_dict(
        ARTIFACT_HYPOTHESES,
        {
            "hypotheses": [
                hypothesis.model_dump(mode="json")
                for hypothesis in graph.hypotheses
            ]
        },
    )


def _persist_verification(
    writer: ArtifactWriter,
    verification: VerificationRun,
) -> None:
    writer.write_dict(
        ARTIFACT_VERIFICATION,
        {
            "results": [
                result.model_dump(mode="json") for result in verification.results
            ],
            "evidence": [
                item.model_dump(mode="json") for item in verification.evidence
            ],
            "timing_seconds": verification.timing_seconds,
        },
    )


def _persist_agent_artifacts(
    writer: ArtifactWriter,
    graph: EvidenceGraph,
) -> None:
    for finding in graph.findings:
        evidence = [
            item.model_dump(mode="json")
            for item in graph.evidence
            if item.agent == finding.agent
        ]
        writer.write_dict(
            f"agents/{finding.agent.value}.json",
            {
                "finding": finding.model_dump(mode="json"),
                "evidence": evidence,
            },
        )


def _persist_run_summary(
    writer: ArtifactWriter,
    output: Path,
    run_result: RcaRunResult,
    verification: VerificationRun,
    report: RCAReport,
    *,
    synthesizer_usage: Any,
) -> list[str]:
    artifact_names = sorted(
        path.relative_to(output).as_posix()
        for path in output.rglob("*")
        if path.is_file()
        and path.relative_to(output).as_posix() != _RUN_SUMMARY
    )
    artifact_names.append(_RUN_SUMMARY)
    writer.write_dict(
        _RUN_SUMMARY,
        {
            "incident_id": run_result.incident_id,
            "status": run_result.status.value,
            "base_commit": report.evidence_graph.incident.base_commit,
            "resource_kind": report.evidence_graph.incident.resource_kind,
            "git_verification_policy": report.evidence_graph.incident.git_verification_policy.model_dump(
                mode="json"
            ),
            "conclusion": report.conclusion.value,
            "timing_seconds": run_result.timing_seconds,
            "verification_seconds": verification.timing_seconds,
            "usage": run_result.usage.model_dump(mode="json")
            if run_result.usage is not None
            else None,
            "synthesis_usage": synthesizer_usage.model_dump(mode="json"),
            "diagnostics": [
                diagnostic.model_dump(mode="json")
                for diagnostic in run_result.diagnostics
            ],
            "errors": run_result.errors,
            "isolation_violations": run_result.isolation_violations,
            "enabled_roles": run_result.enabled_roles,
            "retrieval": (
                run_result.retrieval.model_dump(mode="json")
                if run_result.retrieval is not None
                else None
            ),
            "artifacts": artifact_names,
        },
    )
    return sorted(artifact_names)


def _trace(
    writer: TraceWriter,
    run_id: str,
    event_type: str,
    run_result: RcaRunResult,
) -> None:
    writer.write(
        TraceEvent(
            run_id=run_id,
            event_type=event_type,
            workflow_stage=_TRACE_STAGE,
            final_status=run_result.status.value.upper(),
        )
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the RootTrace command-line parser."""
    parser = argparse.ArgumentParser(
        prog="roottrace",
        description="Evidence-grounded root cause analysis for Python repositories",
    )
    subparsers = parser.add_subparsers(dest="command")
    add_rca_subparser(subparsers)
    add_analyze_subparser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the selected RootTrace command."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "rca":
        return run_rca_command(args)
    if args.command == "analyze":
        return run_analyze_command(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
