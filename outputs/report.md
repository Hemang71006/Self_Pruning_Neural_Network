# Self-Pruning Neural Network Report

## Why L1 on Sigmoid Gates Encourages Sparsity

Each gate is `sigmoid(gate_score)` so it stays in `[0, 1]` and scales one weight. Adding an L1 penalty on these gate values pushes many of them toward `0` because every active gate adds direct cost to the loss. The optimizer keeps a gate high only when it significantly improves classification, creating a sparse set of useful connections.

## Lambda vs Accuracy-Sparsity Trade-off

|  Lambda | Test Accuracy (%) | Sparsity Level (%) |
| ------: | ----------------: | -----------------: |
| 1.0e-04 |             46.23 |              99.62 |
| 3.0e-04 |             41.24 |              99.90 |
| 1.0e-03 |             29.85 |              99.97 |

Best model by test accuracy used **lambda = 1.0e-04**.

## Final Gate Distribution (Best Model)

![Gate distribution](best_model_gate_distribution.png)
