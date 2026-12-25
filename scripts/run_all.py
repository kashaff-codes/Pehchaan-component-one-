"""Resumable pipeline: extract -> manifest -> Urdu speaker split -> augment -> train x3 -> fusion -> evaluate
-> per-channel calibration -> report.

Each step writes its outputs and is skipped next time if they exist. Fix a failing step and re-run;
use --from STEP to force that step and everything after it.

    python scripts/run_all.py                 # run / resume everything
    python scripts/run_all.py --from train_aasist
    python scripts/run_all.py --only evaluate report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pehchaan.voice import config, data  # noqa: E402

STEPS = ["extract", "manifest", "urdu_split", "augment", "train_lfcc_rf", "train_aasist", "train_xlsr", "fuse", "evaluate", "channel", "report"]


def R(*p) -> Path:
    return Path(config.path("results")).joinpath(*p)


def done(step: str) -> bool:
    cache = Path(config.load().paths.work) / "cache"
    return {
        # results/ is committed to git, so a fresh clone has the marker files but none of the data:
        # each data step also needs its files under the work folder before it counts as done
        "extract": R("extract.json").exists() and any((Path(config.load().paths.work) / "asvspoof5").glob("*.flac")),
        "manifest": data.manifest_path().exists() and (cache / "train.npy").exists(),
        "urdu_split": (cache / "urdu_train.npy").exists() or not config.load().subset.get("urdu_finetune"),
        "augment": (cache / "train_aug.npy").exists() or not config.load().augment.enabled,
        "train_lfcc_rf": R("scores", "lfcc_rf_dev.csv").exists(),
        "train_aasist": R("scores", "aasist_dev.csv").exists(),
        "train_xlsr": R("scores", "xlsr_dev.csv").exists(),
        "fuse": R("scores", "fusion_dev.csv").exists(),
        "evaluate": R("results.json").exists(),
        "channel": R("channel_calibration.json").exists(),
        "report": R("REPORT_DRAFT.md").exists(),
    }[step]


def step_extract():
    out = {s: len(data.extract_available(s)) for s in ["train", "dev", "eval"]}
    print("extracted:", out)
    R("extract.json").write_text(json.dumps(out, indent=2))


def step_manifest():
    cfg = config.load()
    rng = np.random.default_rng(cfg.seed)
    parts = []
    for s in ["train", "dev", "eval"]:
        df = data.sample_asv(s, rng)
        print(f"{s}: sampled {len(df)} ({int((df.label == 0).sum())} real)")
        parts.append(data.preprocess(df, s))
    ur = data.sample_urdu(rng)
    if len(ur):
        print(f"urdu: sampled {len(ur)}")
        ur_ok = data.preprocess(ur, "urdu_test")
        ur_ok[["sha256", "file", "speaker", "generator", "label"]].to_csv(R("urdu_split.csv"), index=False)
        parts.append(ur_ok)
    man = pd.concat(parts, ignore_index=True)
    man = man[[c for c in data.MANIFEST_COLS if c in man.columns]]
    man.to_csv(data.manifest_path(), index=False)
    print(man.groupby(["cache", "label"]).size())


def step_augment():
    d = data.augment_cache("train", config.load().seed)
    d.aug.value_counts().head(20).to_csv(R("augmentation_ops.csv"))
    if (Path(config.load().paths.work) / "cache" / "urdu_train.npy").exists():
        data.augment_cache("urdu_train", config.load().seed + 1)


def step_train(name):
    from pehchaan.voice import train
    man = data.load_manifest()
    if name == "lfcc_rf":
        train.run_lfcc_rf(man)
    else:
        train.run_neural(name, man)


def _script(name, *args):
    import subprocess
    subprocess.run([sys.executable, str(Path(__file__).parent / name), *args], check=True)


def step_evaluate():
    from pehchaan.voice import evaluate
    evaluate.run()


def step_report():
    from pehchaan.voice import report
    report.build()


RUN = {"extract": step_extract, "manifest": step_manifest, "augment": step_augment,
       "urdu_split": lambda: _script("urdu_split.py"), "fuse": lambda: _script("fuse.py"),
       "channel": lambda: _script("channel_calibration.py"),
       "train_lfcc_rf": lambda: step_train("lfcc_rf"), "train_aasist": lambda: step_train("aasist"),
       "train_xlsr": lambda: step_train("xlsr"), "evaluate": step_evaluate, "report": step_report}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="frm", choices=STEPS)
    ap.add_argument("--only", nargs="+", choices=STEPS)
    ap.add_argument("--skip", nargs="+", choices=STEPS, default=[])
    a = ap.parse_args()
    steps = a.only or STEPS
    force_from = STEPS.index(a.frm) if a.frm else len(STEPS)
    for s in steps:
        if s in a.skip:
            continue
        forced = a.only is not None or STEPS.index(s) >= force_from
        if done(s) and not forced:
            print(f"== {s}: done, skipping")
            continue
        print(f"== {s}")
        t = time.time()
        RUN[s]()
        print(f"== {s}: {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
