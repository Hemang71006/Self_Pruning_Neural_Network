# Self-Pruning Neural Network Report

## Why L1 on Sigmoid Gates Encourages Sparsity

Each gate is computed as `sigmoid(gate_score)`, so every gate stays between 0 and 1 and scales one weight.
The L1 penalty adds a direct cost for each active gate value, so optimization pushes many gates toward 0 unless they are useful for classification.
This creates a sparse network by keeping only important connections active.

## Lambda vs Accuracy-Sparsity Trade-off

|  Lambda | Test Accuracy (%) | Sparsity Level (%) |
| ------: | ----------------: | -----------------: |
| 1.0e-04 |             46.23 |              99.62 |
| 3.0e-04 |             41.24 |              99.90 |
| 1.0e-03 |             29.85 |              99.97 |

Best model by test accuracy used **lambda = 1.0e-04**.

These results show a clear sparsity-accuracy trade-off: as lambda increases, sparsity increases and accuracy drops.

## Final Gate Distribution (Best Model)

![Gate distribution](outputs/best_model_gate_distribution.png)
