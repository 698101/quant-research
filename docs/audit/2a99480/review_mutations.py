"""Targeted changes, each in a temporary copy of the pinned code and tests."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

CASES = [
    ("execute at a later split-adjusted raw price using an unadjusted pending quantity",
     "qr/backtest/engine.py", '                    o["target"] *= r\n', "",
     ["tests/unit/test_backtest.py::test_split_on_execution_day_scales_the_pending_order"]),
    ("treat membership's inclusive ending date as exclusive in historical eligibility",
     "qr/data/quality.py", '(day <= ix["m_end"])', '(day < ix["m_end"])',
     ["tests/unit/test_audit_131ed61.py::test_F15_quality_decision_must_use_the_same_calendar", "tests/unit/test_quality.py", "-k", "membership"]),
    ("remove nonempty synthetic truth verification",
     "qr/data/sources.py", 'if out.truth_fingerprint != manifest.get("truth_fingerprint"):', "if False:",
     ["tests/unit/test_sources.py::test_cache_detects_tampering", "tests/unit/test_audit_131ed61.py::test_F12_cache_keeps_truth_and_rejects_redirected_files"]),
]

for title, filename, old, new, selectors in CASES:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in ("qr", "tests", "pyproject.toml"):
            src = Path(name)
            if src.is_dir():
                shutil.copytree(src, root / name)
            else:
                shutil.copyfile(src, root / name)
        source = root / filename
        text = source.read_text()
        assert text.count(old) == 1
        source.write_text(text.replace(old, new))
        result = subprocess.run([sys.executable, "-sB", "-m", "pytest", "-q", "--tb=no", *selectors],
                                cwd=root, capture_output=True, text=True)
        assert result.returncode in (0, 1), result.stdout + result.stderr
        print(title, "- caught" if result.returncode else "- survived", flush=True)
        for line in result.stdout.splitlines():
            if line.startswith("FAILED") or " passed" in line:
                print(line, flush=True)

        if filename == "qr/data/sources.py":
            evidence_script = Path(__file__).resolve().with_name("review_cases.py")
            launch = (
                "import runpy, sys; "
                "runpy.run_path(sys.argv[1])['sources']()"
            )
            result = subprocess.run(
                [sys.executable, "-sB", "-c", launch, str(evidence_script)],
                cwd=root, capture_output=True, text=True,
            )
            assert result.returncode == 1 and "expected CacheIntegrityError: truth fingerprint mismatch" in result.stderr
            print("Independent truth fixture catches the surviving mutation.", flush=True)
