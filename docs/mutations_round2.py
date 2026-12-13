"""Run from the archive root. Each mutation runs in a fresh directory with a selected regression."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ENGINE = "qr/backtest/engine.py"
QUALITY = "qr/data/quality.py"
MODEL = "qr/data/model.py"
SOURCE = "qr/data/sources.py"
METRICS = "qr/metrics.py"
AUDIT = "audit_131ed61"
ROUND = "round2"

# First 25 are the archived mutation families, retargeted to current statements.
CASES = [
    (MODEL, 'data._bars["available_at"] <= as_of', 'data._bars["available_at"] < as_of', 'model', 'availability_boundary'),
    (SOURCE, 'if sha256_bytes(raw) != info["sha256"]:', 'if False:', 'sources', 'cache_detects_tampering'),
    (QUALITY, 'put("spike_reversal", av[cur[j + 1]],', 'put("spike_reversal", av[cur[j]],', 'quality', 'plausible_prices'),
    (ENGINE, 'vol = o["ref_volume"]', 'vol = market.volume[i, s]', 'backtest', 'volume_cap_uses'),
    (METRICS, 'shortfall / scale', 'shortfall[shortfall < 0] / scale', 'metrics', 'sharpe_and_sortino'),
    (MODEL, 'self.as_of = as_of', 'self.as_of = as_of\n        self._data = data', AUDIT, 'F01_context_holds'),
    (ENGINE, 'if market.dividend_avail[i, s] <= opens_ns[i]:', 'if True:', AUDIT, 'F04_late_dividend'),
    (ENGINE, ' and self.split_avail[j, s] <= t_ns:', ':', AUDIT, 'F04_hidden_split_does'),
    (ENGINE, 'if market.split_avail[i, s] > opens_ns[i]:', 'if False:', AUDIT, 'F04_hidden_split_of'),
    (ENGINE, 'self.tradable = self.markable &', 'self.tradable = self.published &', AUDIT, 'F05_inadmissible'),
    (ENGINE, '(self.volume > 0)', '(self.volume >= 0)', AUDIT, 'F05_inadmissible'),
    (ENGINE, 'self.has_bar & (self.avail <= self.deadline[:, None])', 'self.has_bar', AUDIT, 'F05_inadmissible'),
    (ENGINE, 'max(last + 1, int(np.searchsorted(opens_ns, known, side="left")))', 'last + 1', AUDIT, 'F06_proceeds'),
    (ENGINE, 'candidates & ~market.published[i]', 'candidates & ~market.has_bar[i:].any(axis=0)', AUDIT, 'F06_later_bars'),
    (ENGINE, 'if (_ns(decision_times) >= market.deadline).any():', 'if False:', AUDIT, 'F07'),
    (ENGINE, 'if not same_result(simulate(m), results[m]):', 'if False:', AUDIT, 'F08_shared_state'),
    (METRICS, 'if differs:', 'if False:', AUDIT, 'F08_report'),
    (METRICS, 'max(peak_v, e[t]), t', '(e[t], t) if e[t] > peak_v else (peak_v, peak_p)', AUDIT, 'F09'),
    (METRICS, 's = s if s > 1e100 else 1.0', 's = 1.0', AUDIT, 'F10_extreme'),
    (SOURCE, 'path.is_symlink() or path.resolve() != self.root.resolve() / key / fname or not path.is_file()',
     'not path.is_file()', AUDIT, 'F12'),
    (ENGINE, 'elif quality.report.calendar != cal:', 'elif False:', AUDIT, 'F15'),
    (QUALITY, '(bad print or genuine reversal)", False)', '(bad print or genuine reversal)", True)', AUDIT, 'F16'),
    (MODEL, 'prev_basis = prev / float(np.prod(split_values[between]))', 'prev_basis = prev', AUDIT, 'F17'),
    (ENGINE, 'avg_cost[s] /= r', 'pass', ROUND, 'combined'),
    (ENGINE, 'credit_dividend(i, x["s"], x["shares"],', 'credit_dividend(i, x["s"], shares[x["s"]],', AUDIT, 'F04_late_dividend_belongs'),
    (ENGINE, 'prior_cash if unresolved else cash', 'cash', ROUND, 'test_confirmation'),
    (ENGINE, 'prior_shares if unresolved else shares.copy()', 'shares.copy()', ROUND, 'test_confirmation'),
    (ENGINE, 'confirmed_cash if reserve else 0.', '0.', ROUND, 'test_confirmation'),
    ('qr/backtest/invariance.py', 'known_by(data, decision,', 'known_by(data, deadline,', ROUND, 'prefix_detects'),
    (ENGINE, 'if known > market.deadline[-1]:', 'if False:', ROUND, 'terminal_hidden'),
    (ENGINE, 'key = (s, last_i)', 'key = (s, 0)', ROUND, 'two_estates'),
    (ENGINE, 'if limit > market.volume[i, s]:', 'if False:', ROUND, 'liquidity'),
    (METRICS, 'if res.execution_uncertain:', 'if False:', ROUND, 'liquidity'),
    (METRICS, 'or res._batch is not first._batch', 'or False', ROUND, 'provenance'),
    (METRICS, 'scale = float(np.max(np.abs(shortfall)))', 'scale = 1.', ROUND, 'downside'),
    (QUALITY, 'or active[k][-1] != verdicts[k][-1]', 'or False', ROUND, 'test_evidence'),
    (ENGINE, 'refresh(i, market.deadline[i])', 'pass', ROUND, 'forward_mark'),
    (SOURCE, 'if out.truth_fingerprint != manifest.get("truth_fingerprint"):', 'if False:', ROUND, 'truth_guard'),
    (ENGINE, 'o["target"] *= r', 'pass', 'backtest', 'split_on_execution_day'),
    (QUALITY, '(day <= ix["m_end"])', '(day < ix["m_end"])', 'quality', 'delisted_asset_stays'),
]


def run(case):
    filename, old, new, suite, selector = case
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for src in ('qr', 'tests', 'docs/audit/2a99480', 'docs/audit/16e67ff'):
            shutil.copytree(src, root / src, ignore=shutil.ignore_patterns('__pycache__'))
        path = root / filename
        text = path.read_text(encoding='utf8')
        assert text.count(old) == 1, old
        path.write_text(text.replace(old, new), encoding='utf8')
        cmd = [sys.executable, '-B', '-m', 'pytest', '-p', 'no:cacheprovider', '-q', '--tb=no',
               f'tests/unit/test_{suite}.py', '-k', selector]
        result = subprocess.run(cmd, cwd=root, text=True, capture_output=True)
        if result.returncode == 1 and 'FAILED tests/unit/' in result.stdout:
            return True
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        return False


if __name__ == '__main__':
    survivors = []
    for index, case in enumerate(CASES, 1):
        if sys.argv[1:] and str(index) not in sys.argv[1:]:
            continue
        detected = run(case)
        if not detected:
            survivors.append(index)
        print(index, 'caught' if detected else 'SURVIVED', case[-1], flush=True)
    sys.exit(bool(survivors))
