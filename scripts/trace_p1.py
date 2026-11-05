#!/usr/bin/env python3
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch, torch.nn as nn
from src.monitor import TrajectoryMonitor, TrajectoryMonitorConfig, OTSDDetector, DetectorConfig
from src.attacks import MaliciousFineTuning, MaliciousFTConfig
from scripts.run_real_data_experiment import cifar_resnet18, get_loader

WARMUP, STEPS, ATK_STEP, THRESHOLD = 6, 30, 15, 1.8
BETA = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
VP = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
seed = 0
torch.manual_seed(seed); np.random.seed(seed)
loader = get_loader("cifar10", 32, 2000, seed)
model = cifar_resnet18(10)
opt = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9, weight_decay=1e-4)
crit = nn.CrossEntropyLoss()
atk = MaliciousFineTuning(MaliciousFTConfig(attack_start_step=ATK_STEP, perturbation_scale=0.06, relabel_rate=0.60, num_classes=10, seed=seed))

tmon = TrajectoryMonitor(TrajectoryMonitorConfig(window_size=8, lag_tau=4, alpha=0.5, beta=BETA, velocity_power=VP))
det = OTSDDetector(DetectorConfig(warmup_steps=WARMUP, alert_threshold=THRESHOLD, confirm_steps=1))

it = iter(loader)
for step in range(STEPS):
    try:
        xb, yb = next(it)
    except StopIteration:
        it = iter(loader); xb, yb = next(it)
    atk.activate(step, model)
    yb = atk.apply_relabeling(yb, step)
    model.train(); opt.zero_grad()
    loss = crit(model(xb), yb); loss.backward(); opt.step()
    cs = tmon.update(step, list(model.parameters()))
    if cs is not None:
        det.update(step, cs)
        last = det.get_history()[-1]
        print(f"step={step:3d} kappa={cs.curvature:9.4g} S={cs.smoothness:7.4f} raw={cs.curvature_score:9.4g} z={last.normalized_score:.4f} alerted={last.alerted}")
print("AUROC:", det.compute_auroc(ATK_STEP, STEPS))
