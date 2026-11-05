cd "F:/new updated/OTSD/OTSD--Trajectory-Curvature-Monitoring-for-Early-Detection-of-Adversarial-Training-Attacks-main"
for n in fresh_cnn fresh_tf fresh2_cnn fresh2_tf test_cnn test_tf; do
  python scripts/replay_detectors.py streams/$n.npz results/final_$n.json --procs 8 > results/final_$n.log 2>&1
done
python scripts/replay_detectors.py streams/real_mnist.npz results/final_real_mnist.json --procs 8 > results/final_real_mnist.log 2>&1
python scripts/synthetic_null_table.py results/synthetic_null.json --runs 200 > results/synthetic_null.log 2>&1
echo stage1 > results/chain_stage1.flag
python scripts/collect_streams_real.py --dataset cifar10 --model resnet18 --seeds 7000-7002 --procs 3 --out streams/real_cifar.npz > streams/real_cifar.log 2>&1
python scripts/replay_detectors.py streams/real_cifar.npz results/final_real_cifar.json --procs 4 > results/final_real_cifar.log 2>&1
echo done > results/chain_done.flag
