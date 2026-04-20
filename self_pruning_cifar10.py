import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


class PrunableLinear(nn.Module):
    """Linear layer with learnable gates over each weight."""

    def __init__(self, in_features: int, out_features: int, gate_init: float = -0.8):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        # Start slightly closed so only useful connections are kept open.
        self.gate_scores = nn.Parameter(torch.full((out_features, in_features), gate_init))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        fan_in = self.in_features
        bound = 1 / fan_in**0.5
        nn.init.uniform_(self.bias, -bound, bound)

    def gates(self, gate_temp: float = 1.0) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores / gate_temp)

    def forward(self, x: torch.Tensor, gate_temp: float = 1.0) -> torch.Tensor:
        gates = self.gates(gate_temp=gate_temp)
        pruned_weights = self.weight * gates
        return F.linear(x, pruned_weights, self.bias)


class SelfPruningMLP(nn.Module):
    """Simple feed-forward network for CIFAR-10 using only PrunableLinear layers."""

    def __init__(
        self,
        input_dim: int = 32 * 32 * 3,
        hidden_dims: List[int] = None,
        num_classes: int = 10,
        gate_init: float = -0.8,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [1024, 512]

        dims = [input_dim] + hidden_dims + [num_classes]
        self.layers = nn.ModuleList(
            [PrunableLinear(dims[i], dims[i + 1], gate_init=gate_init) for i in range(len(dims) - 1)]
        )

    def forward(self, x: torch.Tensor, gate_temp: float = 1.0) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for i, layer in enumerate(self.layers):
            x = layer(x, gate_temp=gate_temp)
            if i < len(self.layers) - 1:
                x = F.relu(x)
        return x


@dataclass
class RunResult:
    lambda_value: float
    test_accuracy: float
    sparsity_pct: float


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_dataloaders(data_dir: str, batch_size: int, num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    transform_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    transform_test = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )

    train_ds = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform_train)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=transform_test)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader


def iter_prunable_layers(model: nn.Module):
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            yield module


def compute_sparsity_loss(model: nn.Module, gate_temp: float = 1.0) -> torch.Tensor:
    gate_l1 = None
    for layer in iter_prunable_layers(model):
        val = layer.gates(gate_temp=gate_temp).sum()
        gate_l1 = val if gate_l1 is None else gate_l1 + val
    if gate_l1 is None:
        raise RuntimeError("No PrunableLinear layers found in model.")
    return gate_l1


def collect_gate_values(model: nn.Module, gate_temp: float = 1.0) -> torch.Tensor:
    all_gates = [layer.gates(gate_temp=gate_temp).detach().view(-1).cpu() for layer in iter_prunable_layers(model)]
    if not all_gates:
        raise RuntimeError("No gates available to collect.")
    return torch.cat(all_gates)


def compute_sparsity_level(model: nn.Module, threshold: float = 1e-2, gate_temp: float = 1.0) -> float:
    gates = collect_gate_values(model, gate_temp=gate_temp)
    sparse_count = (gates < threshold).sum().item()
    total = gates.numel()
    return 100.0 * sparse_count / total


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, gate_temp: float = 1.0) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images, gate_temp=gate_temp)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def linear_anneal(start: float, end: float, step: int, total_steps: int) -> float:
    if total_steps <= 1:
        return end
    alpha = (step - 1) / (total_steps - 1)
    return start + alpha * (end - start)


def train_one_lambda(
    lambda_value: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[RunResult, nn.Module]:
    set_seed(args.seed)
    hidden_dims = [int(v) for v in args.hidden_dims.split(",") if v.strip()]
    model = SelfPruningMLP(hidden_dims=hidden_dims, gate_init=args.gate_init).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        gate_temp = linear_anneal(args.gate_temp_start, args.gate_temp_end, epoch, args.epochs)
        warmup_ratio = min(1.0, epoch / max(1, args.lambda_warmup_epochs))
        effective_lambda = lambda_value * warmup_ratio

        progress = tqdm(train_loader, desc=f"lambda={lambda_value:.1e} | epoch={epoch}/{args.epochs}", leave=False)
        for images, labels in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images, gate_temp=gate_temp)
            cls_loss = criterion(logits, labels)
            sparsity_loss = compute_sparsity_loss(model, gate_temp=gate_temp)
            total_loss = cls_loss + effective_lambda * sparsity_loss
            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            progress.set_postfix({
                "loss": f"{total_loss.item():.4f}",
                "cls": f"{cls_loss.item():.4f}",
                "sp": f"{sparsity_loss.item():.1f}",
                "tau": f"{gate_temp:.2f}",
            })

        epoch_loss = running_loss / len(train_loader)
        test_acc = evaluate(model, test_loader, device, gate_temp=args.gate_temp_end)
        current_sparsity = compute_sparsity_level(
            model,
            threshold=args.sparsity_threshold,
            gate_temp=args.gate_temp_end,
        )
        print(
            f"[lambda={lambda_value:.1e}] epoch {epoch:02d} | "
            f"train_loss={epoch_loss:.4f} | test_acc={test_acc:.2f}% | sparsity={current_sparsity:.2f}% | "
            f"tau={gate_temp:.3f} | lambda_eff={effective_lambda:.2e}"
        )

    final_acc = evaluate(model, test_loader, device, gate_temp=args.gate_temp_end)
    final_sparsity = compute_sparsity_level(
        model,
        threshold=args.sparsity_threshold,
        gate_temp=args.gate_temp_end,
    )

    result = RunResult(
        lambda_value=lambda_value,
        test_accuracy=final_acc,
        sparsity_pct=final_sparsity,
    )
    return result, model


def save_gate_distribution_plot(gates: torch.Tensor, out_path: str) -> None:
    plt.figure(figsize=(8, 5))
    plt.hist(gates.numpy(), bins=80, color="#006d77", alpha=0.9)
    plt.xlabel("Gate value (after sigmoid)")
    plt.ylabel("Count")
    plt.title("Distribution of Learned Gate Values")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def write_report(report_path: str, results: List[RunResult], best_lambda: float, plot_path: str) -> None:
    lines = []
    lines.append("# Self-Pruning Neural Network Report")
    lines.append("")
    lines.append("## Why L1 on Sigmoid Gates Encourages Sparsity")
    lines.append(
        "Each gate is `sigmoid(gate_score)` so it stays in `[0, 1]` and scales one weight. "
        "Adding an L1 penalty on these gate values pushes many of them toward `0` because every "
        "active gate adds direct cost to the loss. The optimizer keeps a gate high only when it "
        "significantly improves classification, creating a sparse set of useful connections."
    )
    lines.append("")
    lines.append("## Lambda vs Accuracy-Sparsity Trade-off")
    lines.append("")
    lines.append("| Lambda | Test Accuracy (%) | Sparsity Level (%) |")
    lines.append("|---:|---:|---:|")
    for r in results:
        lines.append(f"| {r.lambda_value:.1e} | {r.test_accuracy:.2f} | {r.sparsity_pct:.2f} |")
    lines.append("")
    lines.append(f"Best model by test accuracy used **lambda = {best_lambda:.1e}**.")
    lines.append("")
    lines.append("## Final Gate Distribution (Best Model)")
    lines.append("")
    lines.append(f"![Gate distribution]({plot_path.replace('\\\\', '/')})")
    lines.append("")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a self-pruning neural network on CIFAR-10.")
    parser.add_argument("--data-dir", type=str, default="./data", help="Directory to store CIFAR-10 data.")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Directory to save report and plot.")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs per lambda value.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay.")
    parser.add_argument(
        "--lambdas",
        type=str,
        default="1e-7,5e-7,1e-6",
        help="Comma-separated lambda values. Example: '1e-7,5e-7,1e-6'",
    )
    parser.add_argument(
        "--hidden-dims",
        type=str,
        default="1024,512",
        help="Comma-separated hidden layer sizes for the MLP.",
    )
    parser.add_argument(
        "--sparsity-threshold",
        type=float,
        default=1e-2,
        help="Gate threshold below which a weight is counted as pruned.",
    )
    parser.add_argument(
        "--gate-init",
        type=float,
        default=-0.8,
        help="Initial value for gate scores. Lower values start with smaller gates.",
    )
    parser.add_argument(
        "--gate-temp-start",
        type=float,
        default=1.0,
        help="Starting gate sigmoid temperature.",
    )
    parser.add_argument(
        "--gate-temp-end",
        type=float,
        default=0.4,
        help="Final gate sigmoid temperature used for evaluation and sparsity stats.",
    )
    parser.add_argument(
        "--lambda-warmup-epochs",
        type=int,
        default=4,
        help="Epochs to linearly warm up lambda from 0 to target value.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    lambda_values = [float(v) for v in args.lambdas.split(",") if v.strip()]
    if len(lambda_values) < 3:
        raise ValueError("Please provide at least three lambda values.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = get_dataloaders(args.data_dir, args.batch_size)

    all_results: List[RunResult] = []
    best_model = None
    best_result = None

    for lambda_value in lambda_values:
        result, trained_model = train_one_lambda(
            lambda_value=lambda_value,
            train_loader=train_loader,
            test_loader=test_loader,
            args=args,
            device=device,
        )
        all_results.append(result)
        if best_result is None or result.test_accuracy > best_result.test_accuracy:
            best_result = result
            best_model = trained_model

    all_results.sort(key=lambda r: r.lambda_value)
    print("\n=== Final Results ===")
    print("Lambda\t\tTest Acc (%)\tSparsity (%)")
    for r in all_results:
        print(f"{r.lambda_value:.1e}\t{r.test_accuracy:.2f}\t\t{r.sparsity_pct:.2f}")

    if best_model is None or best_result is None:
        raise RuntimeError("Training did not produce a best model.")

    gates = collect_gate_values(best_model, gate_temp=args.gate_temp_end)
    plot_path_abs = os.path.join(args.output_dir, "best_model_gate_distribution.png")
    save_gate_distribution_plot(gates, plot_path_abs)

    report_path = os.path.join(args.output_dir, "report.md")
    plot_path_rel = os.path.relpath(plot_path_abs, start=args.output_dir)
    write_report(report_path, all_results, best_result.lambda_value, plot_path_rel)

    print(f"\nReport written to: {report_path}")
    print(f"Plot written to:   {plot_path_abs}")


if __name__ == "__main__":
    main()
