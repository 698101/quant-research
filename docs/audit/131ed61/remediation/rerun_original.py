"""Run the auditor's original, unmodified audit_cases.py (from the evidence bundle) on the current code.

The F cases assert the audited DEFECTS, so "defect not reproduced" is the desired outcome for them. The checks_* cases are
positive controls. Run from the repository root: python docs/audit/131ed61/remediation/rerun_original.py
"""
import sys
import types
import warnings
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
bundle = Path(__file__).resolve().parents[1] / "audit-evidence-131ed61.zip"
module = types.ModuleType("audit_cases")
exec(compile(zipfile.ZipFile(bundle).read("audit_cases.py"), "audit_cases.py", "exec"), module.__dict__)
warnings.simplefilter("ignore")
for case in module.CASE:
    try:
        case()
        outcome = "assertions hold"
    except Exception as exc:
        tb = exc.__traceback__
        while tb.tb_next and tb.tb_next.tb_frame.f_code.co_filename == "audit_cases.py":
            tb = tb.tb_next
        text = str(exc).splitlines()[0][:110] if str(exc) else "assertion no longer true"
        outcome = f"stops at audit_cases.py:{tb.tb_lineno}, {type(exc).__name__}: {text}"
    print(f"{case.__name__:36} {outcome}", flush=True)

# checks_metrics passes a bare callable, which is now refused. Adapt that single argument; all expected values stay.
source = zipfile.ZipFile(bundle).read("audit_cases.py").decode()
old = "run_cost_scenarios(MarketData(b), t, cfg_b, membership=membership())"
assert source.count(old) == 1
adapted = types.ModuleType("adapted")
exec(compile(source.replace(old, "run_cost_scenarios(MarketData(b), config=cfg_b, membership=membership(), "
                                 "strategy_factory=lambda seed: t)"), "adapted.py", "exec"), adapted.__dict__)
adapted.checks_metrics()
print("checks_metrics, strategy_factory     assertions hold")
