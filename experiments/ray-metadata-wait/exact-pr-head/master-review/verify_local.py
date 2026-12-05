"""Run the ResourceBank regression against a reviewed Ray checkout and pinned wheel."""

import argparse
from hashlib import file_digest, sha1
import json
import os
from pathlib import Path
import subprocess
import sys
import venv


RESOURCE_BANK = "python/ray/data/_internal/execution/resource_bank.py"
TEST_FILE = "python/ray/data/tests/actor_only/test_resource_bank.py"
REGRESSION = "test_prebuffer_bytes_use_effective_target_until_output_is_measured"


def source_blob(path):
    contents = path.read_bytes().replace(b"\r\n", b"\n")
    prefix = f"blob {len(contents)}\0".encode("ascii")
    return sha1(prefix + contents).hexdigest()


def run_tests(python, test_path, output, env, *, new_case_only):
    command = [str(python), "-m", "pytest", "-q", "--noconftest", "-p", "no:cacheprovider", str(test_path)]
    if new_case_only:
        command.extend(["-k", REGRESSION])
    report = subprocess.run(command, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    logfile = output / ("original-test.log" if new_case_only else "candidate-tests.log")
    logfile.write_text(report.stdout + report.stderr, encoding="utf-8")
    print(f"{logfile.name}: exit {report.returncode}", flush=True)
    return report


def main(args):
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Use Python 3.12 with the pinned cp312 wheel")
    manifest = json.loads(Path(__file__).with_name("review-manifest.json").read_text(encoding="utf-8"))
    checkout_revision = subprocess.check_output(
        ["git", "-C", str(args.checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    if checkout_revision != manifest["revision"]:
        raise SystemExit("The checkout must be at the pinned Ray revision with the review patches applied")
    for filename, expected in manifest["candidate_source_blobs"].items():
        if source_blob(args.checkout / filename) != expected:
            raise SystemExit(f"The file does not match the reviewed patch: {filename}")
    with args.wheel.open("rb") as stream:
        wheel_sha = file_digest(stream, "sha256").hexdigest()
    if wheel_sha != manifest["wheel_sha256"].get(args.wheel.name):
        raise SystemExit("The wheel does not match the pinned official Ray nightly")

    args.output.mkdir(parents=True)
    virtualenv = args.output / "venv"
    venv.EnvBuilder(with_pip=True).create(virtualenv)
    python = virtualenv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    env = dict(os.environ, RAY_DATA_ACTOR_ONLY_BACKEND="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    install = [str(python), "-m", "pip", "install", f"ray[data] @ {args.wheel.as_uri()}", "pytest==8.4.2"]
    with (args.output / "install.log").open("wb") as stream:
        subprocess.run(install, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    code = "import ray, pathlib; print(ray.__commit__); print(pathlib.Path(ray.__file__).parent)"
    revision, runtime_path = subprocess.check_output([str(python), "-c", code], env=env, text=True).splitlines()
    if revision != checkout_revision:
        raise SystemExit("The installed runtime reports a different Ray revision")
    bank = Path(runtime_path) / "data/_internal/execution/resource_bank.py"
    if source_blob(bank) != manifest["original_resource_bank_blob"]:
        raise SystemExit("The installed ResourceBank does not match the original source")
    test_path = args.checkout / TEST_FILE
    original = run_tests(python, test_path, args.output, env, new_case_only=True)
    if original.returncode != 1 or "268435456" not in original.stdout or REGRESSION not in original.stdout:
        raise SystemExit("The pinned original did not fail at the expected prebuffer charge")

    bank.write_bytes((args.checkout / RESOURCE_BANK).read_bytes())
    candidate = run_tests(python, test_path, args.output, env, new_case_only=False)
    if candidate.returncode:
        raise SystemExit(f"Candidate tests failed. See {args.output / 'candidate-tests.log'}")
    report = {
        "runtime_revision": revision,
        "wheel_sha256": wheel_sha,
        "original_regression": "failed with 268435456 bytes",
        "candidate_test_report": candidate.stdout.strip().splitlines()[-1],
        "candidate_source_blobs": manifest["candidate_source_blobs"],
    }
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["candidate_test_report"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkout", "wheel", "output"):
        parser.add_argument(arg, type=lambda value: Path(value).resolve())
    main(parser.parse_args())
