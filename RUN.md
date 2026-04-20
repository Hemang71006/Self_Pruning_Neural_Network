# Run Instructions

## 1) Install dependencies

```bash
pip install -r requirements.txt
```

## 2) Baseline run (optional)

```bash
python self_pruning_cifar10.py --epochs 10 --lambdas 1e-7,5e-7,1e-6 --output-dir outputs_baseline
```

## 3) Fast-submit run (recommended)

Use a dedicated output folder so plot and report always match this exact run:

```bash
python self_pruning_cifar10.py --epochs 12 --batch-size 128 --lambdas 1e-4,3e-4,1e-3 --gate-init -0.8 --gate-temp-start 1.0 --gate-temp-end 0.4 --lambda-warmup-epochs 4 --output-dir outputs_final
```

## 4) Submission files

From the recommended run, submit files from `outputs_final/`:

- `report.md`
- `best_model_gate_distribution.png`

## 5) Optional tuning run

```bash
python self_pruning_cifar10.py --epochs 14 --batch-size 128 --lambdas 5e-5,1e-4,3e-4 --gate-init -0.6 --gate-temp-start 1.0 --gate-temp-end 0.5 --lambda-warmup-epochs 4 --output-dir outputs_tuned
```
