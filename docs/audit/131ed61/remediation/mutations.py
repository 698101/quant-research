"""Mutation check: each audited defect is put back in a throwaway copy and the named tests must fail.

Run from the repository root: python docs/audit/131ed61/remediation/mutations.py [text in the title]
"""
import subprocess,sys
from pathlib import Path
from shutil import copytree,ignore_patterns
from tempfile import TemporaryDirectory
M,Q,S,E,X='qr/data/model.py','qr/data/quality.py','qr/data/sources.py','qr/backtest/engine.py','qr/metrics.py'
A='tests/unit/test_audit_131ed61.py'; I='tests/unit/test_invariance.py'; U='tests/unit/test_'
cases=[
("auditor: PIT bar boundary",M,'(data._bars["available_at"] <= as_of)','(data._bars["available_at"] < as_of)',U+'model.py'),
("auditor: cache byte verification",S,'if sha256_bytes(raw) != info["sha256"]:','if False:',U+'sources.py'),
("auditor: spike excluded before confirmation",Q,'put("spike_reversal", av[cur[j + 1]],','put("spike_reversal", av[cur[j]],',U+'quality.py'),
("auditor: participation uses execution volume",E,'        if pending:\n            price_row','        if pending:\n            for o in pending:\n                o["ref_volume"] = market.volume[i, o["s"]]\n            price_row',U+'backtest.py'),
("auditor: Sortino drops non-shortfalls",X,'np.mean(shortfall ** 2)','np.mean(shortfall[shortfall < 0] ** 2)',U+'metrics.py'),
("F01 view keeps the dataset",M,'        self.as_of = as_of\n','        self.as_of = as_of\n        self._data = data\n',A),
("F04 late dividend spendable at once",E,'if market.dividend_avail[i, s] <= opens_ns[i]:','if True:',A),
("F04 hidden split in decision price",E,' and self.split_avail[j, s] <= t_ns:',':',A),
("F04 late split accepted",E,'if market.split_avail[i, s] > opens_ns[i]:','if False:',A),
("F05 coherence not required",E,'self.tradable = self.markable & ','self.tradable = self.published & ',A),
("F05 zero volume fills",E,'(self.volume > 0)','(self.volume >= 0)',A),
("F05/F06 evidence deadline dropped",E,'self.published = self.has_bar & (self.avail <= self.deadline[:, None])','self.published = self.has_bar',A),
("F06 proceeds used before publication",E,'due = max(last + 1, int(np.searchsorted(opens_ns, known, side="left")))','due = last + 1',A),
("F06 any future bar blocks settlement",E,'& ~market.published[i]\n','& ~market.has_bar[i:].any(axis=0)\n',A),
("F07 lag check dropped",E,'if (_ns(decision_times) >= market.deadline).any():','if False:',A),
("F08 repeat check dropped",E,'if strategy_factory is not None and not same_result(','if False and not same_result(',A),
("F08 identity not compared",X,'        if differs:','        if False:',A),
("F09 first peak kept",X,'peak_v, peak_p = max(peak_v, e[t]), t','peak_v, peak_p = (e[t], t) if e[t] > peak_v else (peak_v, peak_p)',A),
("F10 unscaled moments",X,'s = s if s > 1e100 else 1.0','s = 1.0',A),
("F12 links followed",S,'if path.is_symlink() or path.resolve() != self.root.resolve() / key / fname or not path.is_file():','if not path.is_file():',A),
("F15 calendar not compared",E,'elif quality.report.calendar != cal:','elif False:',A),
("F16 reversal excluded",Q,'(bad print or genuine reversal)", False)','(bad print or genuine reversal)", True)',A),
("F17 split gap ignored",M,'prev_basis = prev / float(np.prod(split_values[between]))','prev_basis = prev',A),
("accounting: average cost not split",E,'            avg_cost[s] /= r\n','',I),
("accounting: late dividend on current shares",E,'credit_dividend(i, x["s"], x["shares"],','credit_dividend(i, x["s"], shares[x["s"]],',A),
]
launch="import sys,pytest; sys.exit(pytest.main(sys.argv[1:]))"
alive=0
for title,file,old,new,test in cases:
    if len(sys.argv)>1 and sys.argv[1] not in title: continue
    with TemporaryDirectory() as root:
        root=Path(root)
        for d in("qr","tests"): copytree(d,root/d,ignore=ignore_patterns("__pycache__"))
        p=root/file; s=p.read_text(encoding="utf8"); n=s.count(old)
        if n!=1: print("!! PATTERN",n,title); alive+=1; continue
        p.write_text(s.replace(old,new),encoding="utf8",newline="\n")
        r=subprocess.run([sys.executable,"-sB" if sys.platform!="win32" else "-B","-c",launch,"-q","--tb=no","-p","no:cacheprovider",test],cwd=root,capture_output=True,text=True)
        last=[l for l in r.stdout.splitlines() if " passed" in l or " failed" in l][-1:]
        fails=[l.split("::")[1].split(" - ")[0] for l in r.stdout.splitlines() if l.startswith("FAILED")]
        alive+=r.returncode==0
        print("caught  " if r.returncode==1 else f"SURVIVED({r.returncode})",title,"|",len(fails),"failed, e.g.",fails[:1],flush=True)
print("survivors:",alive)
