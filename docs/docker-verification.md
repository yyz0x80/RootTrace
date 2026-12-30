# Docker runtime verification

`roottrace rca` uses Docker verification by default. Select an existing local
image with `--verification-image IMAGE`. The image must contain Python 3;
RootTrace can add pytest when it is missing. The target repository is cloned
at `base_commit` into a disposable
directory before it is bind-mounted at `/work`; the original repository is
never mounted. Tests run without network access, Docker socket, host secrets,
or inherited environment variables, as a non-root user with reduced
capabilities and CPU, memory, process, and time limits. The original repository
fingerprint is checked again after the clone is destroyed.

`--verification-snapshot cow_auto` is an opt-in macOS experiment. For a clean
checkout already at `base_commit` on the same filesystem, it uses `clonefile`
to make an independent copy-on-write sandbox, including its Git metadata.
It never hard-links files. Dirty checkouts, unsupported filesystems, and
snapshot errors fall back to the existing `git clone --no-hardlinks` path;
`sandbox_metrics.json` records the actual method and reason. The default is
`git_clone`. The evaluation runner accepts the same flag and includes it in
the configuration hash, so `--resume` cannot mix the two modes.

Each RCA run writes `sandbox_metrics.json`, including setup/cleanup time,
observed filesystem free-space deltas, fallback, setup failure, and source
immutability. Evaluation `metrics.json` and `report.md` aggregate setup P50/P95,
setup disk delta P50, fallbacks, and failures. Disk deltas are *volume-wide
observations at checkpoints*, not exact per-sandbox allocation or true peaks;
measure them on an otherwise idle, isolated volume. Compare matched cases
with the same image and verification commands, then inspect total case latency
and verification outcomes before treating the snapshot as an improvement.

For SWE-bench evaluation, `python -m evaluation.runner` derives the official
`swebench/sweb.eval.x86_64.<instance_id>:latest` reference (replacing `__`
with `_1776_`). It inspects a local image first and pulls only that derived
Docker Hub reference when missing. Use `--no-verification-image-pull` to keep
image pulls disabled. The preparation stage verifies `linux/amd64`, confirms the
target base commit is an ancestor of `/testbed` HEAD, requires the image's
`testbed` Python, checks Python 3 and pytest, and records the inspected digest.
If pytest is missing, it downloads a fixed, hash-pinned wheel set from PyPI,
installs it with no network or target checkout mounted in a disposable
container, and caches the resulting RootTrace-owned image. It never builds an
instance Dockerfile or passes gold/test patches to an RCA Agent. An unavailable
image, unsupported Python version, or failed setup makes verification
`unverified` with a specific reason; RCA reporting continues.

Run `python -m evaluation.runner --verification-preflight --max-cases 1`
to inspect or pull images and check their environment without model calls.
It emits one JSON record per case, including `pytest_bootstrapped`,
`image_cache_hit`, and the effective image digest, and exits 1 if any case is
not ready. `--no-verification-pytest-bootstrap` disables automatic setup;
combine it with `--no-verification-image-pull` to prevent downloads. Pull,
wheel setup, and preflight share a preparation timeout; the verification node has a
separate wait limit. The runner accepts `--verification-preparation-timeout`
and `--verification-wait-seconds` to adjust them. The image policy and mapping
checksum are included in the resume configuration hash.

To override automatic resolution with a prepared local image, pass
`--verification-image-map images.json`. The JSON maps each `instance_id` to an object
with `image`, `base_commit`, and `platform` (for example `linux/amd64`). The
image must carry a `roottrace.base_commit` label matching the target commit.
Docker inspection records the executed image's content digest in
`verification_environment.json`; execution uses the inspected image ID so a
mutable tag cannot change the image between inspection and use. Evaluation
gold and test patches are never passed to the RCA pipeline.

Automatic pytest setup supports Python 3.6 and 3.8 through 3.13 and uses a committed
wheel lock: pytest 6.2.5 for Python 3.6, pytest 8.3.5 for Python 3.8–3.9,
pytest 9.0.3 for Python 3.10–3.13, and their pinned dependencies. Wheels are downloaded for universal
Python tags, verified by SHA-256, and installed under `/roottrace-deps` without
changing the selected base image. The cache key includes the base digest,
platform, Python interpreter and version, lock contents, and install method.
Only a dedicated temporary wheel directory is mounted during installation.

An optional `--verification-requirements` file contains one pinned package and
SHA-256 wheel hash per line, such as
`pytest==8.3.4 --hash=sha256:<64 hex digits>`. The evaluation runner accepts
the same file through `--verification-requirements`, records its SHA-256 in
`variant.json`, and also accepts `--verification-index-url`. With
`--verification-index-url https://...`, RootTrace downloads binary wheels
with isolated pip settings and hashes, then installs them with no network in
a disposable container. The resulting image is cached under a RootTrace tag
keyed by base image digest, platform, Python version, requirements bytes, and
installation method. Cache hits require a matching RootTrace ownership label.
Project locks must list their complete Python dependency closure as pinned,
hash-verified universal wheels. If pytest is missing, its compatible lock is
combined with the project lock; conflicting pins are rejected. This does not
install arbitrary imports or native system packages.
RootTrace does not build or run repository Dockerfiles. Projects needing
system packages, editable/source builds, private indexes without an explicit
HTTPS endpoint, or non-pip setup need a prepared image.

Docker tests stream bounded per-test events to the host. After a complete event
stream, RootTrace builds and validates JUnit XML outside the container. Missing
completion events or malformed records make verification `unverified`; no
container result directory is mounted. Verification candidates
are tracked files with pytest-style names; support files such as
`tests/roots/.../conf.py` are excluded. A named test file can still contain no
collected tests, which is reported as `no_tests`. For a Django checkout with
`tests/runtests.py`, RootTrace converts validated file targets to Django test
labels, runs the repository's native test runner with its SQLite test settings,
and records the executed command in the verification evidence.

RootTrace persists the evidence graph and verification artifacts before final
model synthesis. If the Lead still produces an invalid final report after its
repair retry, RootTrace records `synthesis.invalid_report` and writes a valid
`insufficient_evidence` report containing the actual verification results and
high uncertainty. It does not retain unsupported regression or root-cause
claims from the invalid response. The evaluation runner keeps such a case in
`error` status so its fallback locations do not inflate localization coverage.

Image or dependency preparation failure, or an exceeded preparation/wait
deadline, makes valid verification steps `unverified` with the reason in
`verification.json`. Invalid test targets and pytest options are rejected
before container startup. No host execution follows a Docker failure. The
legacy `--verification-backend host` remains an explicit development option.
