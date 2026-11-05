# IEEE manuscript: drift-aware anytime-valid training-integrity monitoring

`main.tex` (+ `sec_front.tex`, `sec_results.tex`) is the manuscript, built on the IEEE conference template
(`IEEEtran.cls`). `PID1013_CameraReady.pdf` is the accepted camera-ready version. Earlier drafts made claims that
were later retracted (see `results/FROZEN_DESIGN.md` and the paper's "Lessons" section); cite numbers from this one only.

## Rebuild the paper
```
python paper/ieee/figs_v2.py            # figures (reads streams/*.npz and results/analysis_final.json)
python paper/ieee/make_tables.py        # tables  (reads results/*.json, writes paper/ieee/tab_*.tex)
cd paper/ieee && tectonic main.tex      # or pdflatex/bibtex-free build: bibliography is inline
```

## Regenerate the evidence (run from the repo root)
1. Record curvature streams (CPU, ~15-30 min per 300-run set with 10-14 processes):
   `python scripts/collect_streams.py --model small_cnn --seeds 5000-5014 --out streams/fresh_cnn.npz`
   (also `tiny_transformer`; real data: `scripts/collect_streams_real.py --dataset mnist|cifar10 ...`;
   use <= 3 processes for ResNet-18, ~1.5 GB each). Seed sets used are listed in `results/FROZEN_DESIGN.md`.
2. Replay every detector on the recorded streams: `python scripts/replay_detectors.py streams/X.npz results/final_X.json`.
3. Analyses: `scripts/analyze_final.py` (synthetic architectures, conformal, AUROC), `scripts/analyze_real.py`
   (MNIST/CIFAR), `scripts/synthetic_null_table.py` (synthetic nulls).
4. Tests: `python -m pytest tests/test_innovation.py` (validity on synthetic nulls, SR identity, documented limitations).

## Protocol and selection rules
`results/FROZEN_DESIGN.md` is a timestamped log. Every design choice was made on development seeds by a rule written
*before* the experiment ran; amendments 1-6c record each change, including the negative results (guard gaps,
sub-Gaussian evidence). Seeds used for evaluation entered no selection.

## Core implementation
`src/monitor/innovation.py` -- `InnovationEDetector` (forecast/fixed null x cumulative/SR evidence; bounded or
sub-Gaussian bets). Note: Windows multiprocessing needs `if __name__ == "__main__":` in every script that creates a Pool.

## Loss-channel power experiments (Amendments 9-12 in results/FROZEN_DESIGN.md)
1. `scripts/collect_streams_multi.py` records six per-step channels (curvature, loss, gradient norm, velocity, smoothness, divergence).
   The recorded streams are in `streams_m/` (~25 MB); the `.final.json` score caches are rebuilt from them on first use.
2. `scripts/power_menu.py dev ...` scores the 68-statistic development menu; `scripts/final_power_eval.py` evaluates the frozen
   calibrated innovation scan and baselines on held-out seeds; `paper/ieee/make_power_numbers.py` writes `numbers.tex` and `tab_power2.tex`.
3. Tests: `python -m pytest tests/test_power.py tests/test_spc.py tests/test_innovation.py`.
