"""Level-1 reproduction: recompute the result files of this package from its shipped tables.

Usage:  python reproduce.py OUT        (OUT: a folder that does not exist yet)

Checks every file of `inputs/` (from the data record https://doi.org/10.5281/zenodo.24773419, unpacked at the
repository root) against RELEASE_MANIFEST.json, copies `analysis/` and
`papers/rollup-poisoning-access/` into OUT, runs the report stages there in order (inputs are read
from `inputs/`), and compares every recomputed result with the shipped file by SHA-256. Writes
OUT/reproduce_report.json and exits 0 when every result is identical, except those that the
manifest lists as reproduced exactly only with the later release (they are reported as such). Needs neither the corpus nor
a network.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
REL = Path("papers/rollup-poisoning-access")
# (stage, script, arguments, result files it writes), in dependency order.
STEPS = [
 [
  "signers",
  "checks/classify_transactions.py",
  [
   "arbitrum-one",
   "optimism",
   "base"
  ],
  [
   "signers_arbitrum-one.json",
   "signers_arbitrum-one_pairs.csv",
   "signers_base.json",
   "signers_base_pairs.csv",
   "signers_optimism.json",
   "signers_optimism_pairs.csv"
  ]
 ],
 [
  "wp11_removed",
  "checks/wp11_removed.py",
  [],
  [
   "wp11_removed.json"
  ]
 ],
 [
  "wp11_failure",
  "checks/wp11_failure.py",
  [],
  [
   "wp11_failure.json"
  ]
 ],
 [
  "wp1_reconcile",
  "checks/wp1_reconcile.py",
  [],
  [
   "wp1_reconcile.json"
  ]
 ],
 [
  "wp2d_losses",
  "checks/wp2d_losses.py",
  [],
  [
   "wp2d_losses.json"
  ]
 ],
 [
  "wp2b_capbound",
  "checks/wp2b_label.py",
  [
   "capbound"
  ],
  [
   "wp2b_capbound.json"
  ]
 ],
 [
  "wp2d_window",
  "checks/wp2d_window.py",
  [],
  [
   "wp2d_window.json"
  ]
 ],
 [
  "wp4_null",
  "checks/wp4_null.py",
  [
   "report"
  ],
  [
   "wp4_null.json"
  ]
 ],
 [
  "wp3_recall",
  "checks/wp3_recall.py",
  [
   "report"
  ],
  [
   "wp3_recall.json"
  ]
 ],
 [
  "wp3_invisible",
  "checks/wp3_invisible.py",
  [
   "report"
  ],
  [
   "wp3_invisible.json"
  ]
 ],
 [
  "wp3_dust",
  "checks/wp3_dust.py",
  [
   "report"
  ],
  [
   "wp3_dust.json"
  ]
 ],
 [
  "wp5_exposure",
  "checks/wp5_exposure.py",
  [
   "report"
  ],
  [
   "wp5_exposure.json"
  ]
 ],
 [
  "wp6_ftt",
  "checks/wp6_ftt.py",
  [
   "report"
  ],
  [
   "wp6_ftt.json"
  ]
 ],
 [
  "wp7_counterfactual",
  "checks/wp7_counterfactual.py",
  [
   "report"
  ],
  [
   "wp7_counterfactual.json"
  ]
 ]
]
# results reproduced exactly only with the later release, which adds the rows held back here
LATER = set(json.loads((PKG / "RELEASE_MANIFEST.json").read_text())
            .get("reproduced_only_with_later_release", []))


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_inputs():
    files = json.loads((PKG / "RELEASE_MANIFEST.json").read_text())["files"]
    need = {k: v for k, v in files.items() if v["part"] == "data record"}
    missing = [k for k in need if not (PKG / k).is_file()]
    if missing:
        sys.exit(f"{len(missing)} input files are missing (e.g. {missing[0]}): download inputs.tar "
                 "from the data record https://doi.org/10.5281/zenodo.24773419 and unpack it here (tar -xf inputs.tar)")
    bad = [k for k, v in need.items() if sha256(PKG / k) != v["sha256"]]
    if bad:
        sys.exit(f"{len(bad)} input files differ from RELEASE_MANIFEST.json (e.g. {bad[0]})")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    check_inputs()
    out = Path(sys.argv[1]).resolve()
    if out.exists():
        sys.exit(f"{out} exists: give a new folder")
    shutil.copytree(PKG / "analysis", out / "analysis")
    shutil.copytree(PKG / REL, out / REL)
    for _, _, _, outs in STEPS:            # a stage that fails must not leave the shipped file
        for f in outs:
            (out / REL / "results" / f).unlink(missing_ok=True)
    env = dict(os.environ, ROLLUPS_MAIN_CHECKOUT=str(PKG / "inputs" / "main"),
               WP2A_WORK=str(PKG / "inputs" / "work" / "wp2a"))
    report = {"steps": {}, "results": {}}
    for name, script, argv, outs in STEPS:
        t0 = time.time()
        p = subprocess.run([sys.executable, script, *argv], cwd=out / REL, env=env,
                           capture_output=True, text=True)
        report["steps"][name] = {"exit": p.returncode, "seconds": round(time.time() - t0, 1),
                                 "stderr_tail": p.stderr.strip().splitlines()[-5:] if p.returncode else []}
        for f in outs:
            got, ref = out / REL / "results" / f, PKG / REL / "results" / f
            report["results"][f] = ("identical" if got.is_file() and sha256(got) == sha256(ref)
                                    else "needs the later release" if f in LATER
                                    else "missing" if not got.is_file() else "differs")
        print(f"{name:20s} exit {p.returncode} " + ", ".join(
            f"{f}: {report['results'][f]}" for f in outs), flush=True)
    (out / "reproduce_report.json").write_text(json.dumps(report, indent=1) + "\n")
    later = [f for f, v in report["results"].items() if v == "needs the later release"]
    bad = [f for f, v in report["results"].items() if v not in ("identical", "needs the later release")]
    # a stage whose every result needs the later release may stop on a cross-check of its own
    failed = [n for n, _, _, outs in STEPS if report["steps"][n]["exit"]
              and not all(f in LATER for f in outs)]
    print(json.dumps({"results": len(report["results"]), "later_release": later,
                      "not_identical": bad, "failed_stages": failed}))
    sys.exit(1 if bad or failed else 0)


if __name__ == "__main__":
    main()
