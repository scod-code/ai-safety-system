# harness.py
# Secure & robust distributed learning mini-harness:
# - synthetic data generator
# - adversarial perturbations (FGSM + random bounded)
# - distributed evaluation harness (N clients, optional malicious fraction)
# - simple PyTorch models (logistic regression, shallow MLP)
# - baseline centralised training
# - utilities for neuroevolution, federated simulation, and deep optimisation helpers

from __future__ import annotations

import math
import time
import random
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Set

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader


# ----------------------------
# Repro / device
# ----------------------------
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------
# A2. Synthetic data generator
# ----------------------------
def make_synthetic_classification(
    n: int = 6000,
    d: int = 20,
    class_sep: float = 2.0,
    noise: float = 0.6,
    imbalance: float = 0.6,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Binary classification from two Gaussians with controllable class imbalance.
    Returns X (float32) and y (int64).
    """
    n1 = int(n * imbalance)
    n0 = n - n1

    direction = np.zeros(d, dtype=np.float32)
    direction[0] = 1.0
    mu1 = class_sep * direction
    mu0 = -class_sep * direction

    cov = (noise ** 2) * np.eye(d, dtype=np.float32)
    x1 = np.random.multivariate_normal(mu1, cov, size=n1).astype(np.float32)
    x0 = np.random.multivariate_normal(mu0, cov, size=n0).astype(np.float32)

    X = np.vstack([x0, x1]).astype(np.float32)
    y = np.array([0] * n0 + [1] * n1, dtype=np.int64)

    idx = np.random.permutation(n)
    return X[idx], y[idx]


def random_bounded_perturbation(X: np.ndarray, eps: float = 0.15) -> np.ndarray:
    """Uniform random perturbation in [-eps, eps] applied elementwise."""
    return (X + np.random.uniform(-eps, eps, size=X.shape).astype(np.float32)).astype(np.float32)


@torch.no_grad()
def _clamp_linf(X: torch.Tensor, X_ref: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.max(torch.min(X, X_ref + eps), X_ref - eps)


def fgsm_attack(model: nn.Module, X: torch.Tensor, y: torch.Tensor, eps: float = 0.15) -> torch.Tensor:
    """
    FGSM-like L_infty attack on inputs.
    Expects X and y on the same device as model.
    """
    model.eval()
    X0 = X.detach()
    X_adv = X0.clone().detach().requires_grad_(True)
    logits = model(X_adv)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    grad_sign = X_adv.grad.detach().sign()
    X_adv = X_adv.detach() + eps * grad_sign
    return _clamp_linf(X_adv, X0, eps).detach()


# ----------------------------
# A2. Distributed harness
# ----------------------------
ClientData = Tuple[np.ndarray, np.ndarray]


def split_clients(X, y, n_clients=10, iid=True, alpha=0.5):
    """
    Split dataset into N clients.
    - iid=True: random equal-ish shards
    - iid=False: label-skew via Dirichlet, with hard guarantee: no empty clients
    """
    n = len(y)
    if n <= 0:
        raise ValueError("Cannot split empty dataset")
    if n_clients <= 0:
        raise ValueError("n_clients must be positive")
    if n_clients > n:
        n_clients = n  # ensure non-empty possible

    idx = np.random.permutation(n)

    # Base non-empty partition (always)
    base = np.array_split(idx, n_clients)

    if iid:
        return [(X[s], y[s]) for s in base]

    # Dirichlet counts per class
    idx0 = idx[y[idx] == 0]
    idx1 = idx[y[idx] == 1]

    def dirichlet_counts(total):
        if total == 0:
            return np.zeros(n_clients, dtype=int)
        p = np.random.dirichlet(alpha=np.ones(n_clients) * alpha)
        counts = np.floor(p * total).astype(int)
        while counts.sum() < total:
            counts[np.argmax(p)] += 1
        while counts.sum() > total:
            counts[np.argmax(counts)] -= 1
        return counts

    c0 = dirichlet_counts(len(idx0))
    c1 = dirichlet_counts(len(idx1))

    def slice_pool(pool, counts):
        out = []
        start = 0
        for k in counts:
            out.append(pool[start:start+k])
            start += k
        return out

    a0 = slice_pool(idx0, c0)
    a1 = slice_pool(idx1, c1)

    client_indices = []
    for i in range(n_clients):
        ci = np.concatenate([a0[i], a1[i]])
        client_indices.append(ci)

    # Repair empties by borrowing from base shards first, then from largest client
    sizes = np.array([len(ci) for ci in client_indices], dtype=int)

    for i in range(n_clients):
        if sizes[i] == 0:
            # borrow one from its base shard (guaranteed non-empty)
            ci = base[i]
            client_indices[i] = ci[:1]
            # remove borrowed sample from wherever it currently lives (optional; not required)
            sizes[i] = 1

    # Final repair in case any base shard was also empty (should not happen when n_clients<=n)
    sizes = np.array([len(ci) for ci in client_indices], dtype=int)
    empties = np.where(sizes == 0)[0]
    for i in empties:
        j = int(np.argmax(sizes))
        client_indices[i] = client_indices[j][:1]
        client_indices[j] = client_indices[j][1:]
        sizes[i] += 1
        sizes[j] -= 1

    # Shuffle each client
    for i in range(n_clients):
        np.random.shuffle(client_indices[i])

    return [(X[ci], y[ci]) for ci in client_indices]


def inject_poisoning(
    client_data: Sequence[ClientData],
    malicious_frac: float = 0.2,
    mode: str = "label_flip",  # label_flip | feature_noise
    feature_eps: float = 0.30,
) -> Tuple[List[ClientData], Set[int]]:
    """
    Poison a fraction of clients by modifying their local data.
    mode:
      - label_flip: y -> 1-y
      - feature_noise: bounded random perturbation on features
    Returns (poisoned_client_data, malicious_indices)
    """
    n_clients = len(client_data)
    m = int(round(n_clients * malicious_frac))
    malicious = set(np.random.choice(np.arange(n_clients), size=m, replace=False).tolist())

    out: List[ClientData] = []
    for i, (Xc, yc) in enumerate(client_data):
        Xp, yp = Xc.copy(), yc.copy()
        if i in malicious:
            if mode == "label_flip":
                yp = 1 - yp
            elif mode == "feature_noise":
                Xp = random_bounded_perturbation(Xp, eps=feature_eps)
            else:
                raise ValueError(f"Unknown poison mode: {mode}")
        out.append((Xp, yp))
    return out, malicious


def client_metrics(
    model_fn: Callable[[], nn.Module],
    client_data: Sequence[ClientData],
    eps_adv: float = 0.15,
    adv_mode: str = "fgsm",  # fgsm | random
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """
    Evaluate per-client clean and adversarial accuracy.
    Returns mean/var and per-client lists.
    """
    device = device or get_device()
    model = model_fn().to(device)
    model.eval()

    clean_accs: List[float] = []
    adv_accs: List[float] = []

    for Xc, yc in client_data:
        Xt = torch.from_numpy(Xc).to(device)
        yt = torch.from_numpy(yc).to(device)

        with torch.no_grad():
            pred = model(Xt).argmax(dim=1)
            clean_accs.append(float((pred == yt).float().mean().item()))

        if adv_mode == "fgsm":
            Xadv = fgsm_attack(model, Xt, yt, eps=eps_adv)
        else:
            Xadv = torch.from_numpy(random_bounded_perturbation(Xc, eps=eps_adv)).to(device)

        with torch.no_grad():
            pred_adv = model(Xadv).argmax(dim=1)
            adv_accs.append(float((pred_adv == yt).float().mean().item()))

    return {
        "mean_clean_acc": float(np.mean(clean_accs)),
        "mean_adv_acc": float(np.mean(adv_accs)),
        "var_clean_acc": float(np.var(clean_accs)),
        "var_adv_acc": float(np.var(adv_accs)),
        "per_client_clean_acc": clean_accs,
        "per_client_adv_acc": adv_accs,
    }


# ----------------------------
# A2. Simple models
# ----------------------------
class LogisticModel(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin(x)


class ShallowMLP(nn.Module):
    def __init__(self, d: int, h: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------
# A3. Centralised training baseline
# ----------------------------
def train_centralised(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    lr: float = 1e-2,
    weight_decay: float = 0.0,
    epochs: int = 20,
    batch_size: int = 256,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, float]]:
    device = device or get_device()
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    dl = DataLoader(ds, batch_size=min(batch_size, len(y_train)), shuffle=True)

    t0 = time.time()
    model.train()
    for _ in range(epochs):
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
    train_time = time.time() - t0

    model.eval()
    Xt = torch.from_numpy(X_val).to(device)
    yt = torch.from_numpy(y_val).to(device)
    with torch.no_grad():
        acc = float((model(Xt).argmax(dim=1) == yt).float().mean().item())

    return model, {"train_time_s": float(train_time), "val_clean_acc": acc}


# ----------------------------
# Part B. Neuroevolution helpers
# ----------------------------
class FrozenFeatures(nn.Module):
    """
    Feature extractor + head. Freeze feature extractor and evolve head parameters.
    """
    def __init__(self, d: int, h: int = 32):
        super().__init__()
        self.feat = nn.Sequential(nn.Linear(d, h), nn.ReLU())
        self.head = nn.Linear(h, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.feat(x))


def theta_from_head(head: nn.Linear) -> np.ndarray:
    with torch.no_grad():
        w = head.weight.flatten().detach().cpu().numpy()
        b = head.bias.flatten().detach().cpu().numpy()
    return np.concatenate([w, b]).astype(np.float32)


def build_model_from_theta(
    d: int,
    h: int,
    frozen_W: torch.Tensor,
    frozen_b: torch.Tensor,
    theta_vec: np.ndarray,
    device: Optional[torch.device] = None,
) -> Callable[[], nn.Module]:
    """
    Create model_fn() with frozen first layer weights and head defined by theta_vec.
    For h=32: theta_vec length = 2*h + 2 (W is 2xh, bias is 2).
    """
    device = device or get_device()
    theta_t = torch.tensor(theta_vec, dtype=torch.float32)
    W = theta_t[: 2 * h].view(2, h)
    b = theta_t[2 * h :].view(2)

    def model_fn() -> nn.Module:
        m = FrozenFeatures(d, h=h).to(device)
        with torch.no_grad():
            m.feat[0].weight.copy_(frozen_W.to(device))
            m.feat[0].bias.copy_(frozen_b.to(device))
            m.head.weight.copy_(W.to(device))
            m.head.bias.copy_(b.to(device))
        for p in m.feat.parameters():
            p.requires_grad_(False)
        return m

    return model_fn


def fitness_theta(
    theta_vec: np.ndarray,
    d: int,
    h: int,
    frozen_W: torch.Tensor,
    frozen_b: torch.Tensor,
    clients: Sequence[ClientData],
    eps_adv: float = 0.15,
    lambda1: float = 0.7,   # adversarial penalty
    lambda2: float = 1e-6,  # communication penalty
    lambda3: float = 2.0,   # instability penalty
    malicious_frac: float = 0.0,
    poison_mode: str = "label_flip",
    device: Optional[torch.device] = None,
) -> Tuple[float, Dict[str, object], Set[int]]:
    device = device or get_device()

    poisoned = list(clients)
    malicious_set: Set[int] = set()
    if malicious_frac > 0:
        poisoned, malicious_set = inject_poisoning(poisoned, malicious_frac=malicious_frac, mode=poison_mode)

    model_fn = build_model_from_theta(d, h, frozen_W, frozen_b, theta_vec, device=device)
    metrics = client_metrics(model_fn, poisoned, eps_adv=eps_adv, adv_mode="fgsm", device=device)

    clean_acc = float(metrics["mean_clean_acc"])
    adv_acc = float(metrics["mean_adv_acc"])
    adv_loss = 1.0 - adv_acc

    comm_cost = float(len(theta_vec) * len(clients))
    instability = float(metrics["var_clean_acc"] + metrics["var_adv_acc"])

    fitness = clean_acc - lambda1 * adv_loss - lambda2 * comm_cost - lambda3 * instability
    return float(fitness), metrics, malicious_set


def evolutionary_search(
    theta0: np.ndarray,
    d: int,
    h: int,
    frozen_W: torch.Tensor,
    frozen_b: torch.Tensor,
    clients: Sequence[ClientData],
    generations: int = 30,
    pop_size: int = 40,
    elite_k: int = 8,
    sigma: float = 0.2,
    eps_adv: float = 0.15,
    malicious_frac: float = 0.0,
    poison_mode: str = "label_flip",
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    device = device or get_device()

    theta_mean = theta0.copy()
    best_fit = -1e9
    best_theta = theta_mean.copy()
    best_metrics: Optional[Dict[str, object]] = None

    best_hist: List[float] = []
    mean_hist: List[float] = []

    for _g in range(generations):
        pop: List[np.ndarray] = []
        fits: List[float] = []

        for _ in range(pop_size):
            theta = theta_mean + (np.random.randn(theta_mean.size).astype(np.float32) * sigma)
            fit, _m, _ = fitness_theta(
                theta, d, h, frozen_W, frozen_b, clients,
                eps_adv=eps_adv,
                malicious_frac=malicious_frac,
                poison_mode=poison_mode,
                device=device,
            )
            pop.append(theta)
            fits.append(fit)

        fits_np = np.asarray(fits)
        elites_idx = np.argsort(fits_np)[-elite_k:]
        elites = [pop[i] for i in elites_idx]
        elite_fits = fits_np[elites_idx]

        w = np.exp(elite_fits - elite_fits.max())
        w = w / (w.sum() + 1e-12)
        theta_mean = (np.stack(elites, axis=0) * w[:, None]).sum(axis=0).astype(np.float32)

        gen_best_i = int(np.argmax(fits_np))
        if fits_np[gen_best_i] > best_fit:
            best_fit = float(fits_np[gen_best_i])
            best_theta = pop[gen_best_i].copy()
            best_metrics = fitness_theta(
                best_theta, d, h, frozen_W, frozen_b, clients,
                eps_adv=eps_adv,
                malicious_frac=malicious_frac,
                poison_mode=poison_mode,
                device=device,
            )[1]

        best_hist.append(float(best_fit))
        mean_hist.append(float(fits_np.mean()))

    return {
        "best_theta": best_theta,
        "best_fit": best_fit,
        "best_metrics": best_metrics,
        "best_hist": best_hist,
        "mean_hist": mean_hist,
    }


# ----------------------------
# Part C. Federated simulation + robust aggregation
# ----------------------------
def trimmed_mean(updates: np.ndarray, trim_ratio: float = 0.1) -> np.ndarray:
    """
    Coordinate-wise trimmed mean.
    updates shape: (n_clients, dim)
    """
    U = np.sort(updates, axis=0)
    n = U.shape[0]
    k = int(math.floor(trim_ratio * n))
    if 2 * k >= n:
        return U.mean(axis=0)
    return U[k : n - k].mean(axis=0)


def federated_train_sim(
    model_factory: Callable[[], nn.Module],
    X: np.ndarray,
    y: np.ndarray,
    init_state: Dict[str, torch.Tensor],
    n_clients: int = 12,
    rounds: int = 10,
    local_epochs: int = 1,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    eps_adv_train: float = 0.0,
    agg: str = "mean",   # mean | median | trimmed
    trim_ratio: float = 0.0,
    malicious_frac: float = 0.0,
    poison_mode: str = "sign_flip",  # sign_flip affects updates; label_flip affects data
    client_alpha: float = 0.25,
    device: Optional[torch.device] = None,
) -> Tuple[nn.Module, Dict[str, float]]:
    """
    Minimal FL-style simulation:
    - split non-IID clients
    - local train on each client
    - aggregate updates (mean/median/trimmed mean)
    - optional poisoned clients
    """
    device = device or get_device()

    clients = split_clients(X, y, n_clients=n_clients, iid=False, alpha=client_alpha)

    malicious_set: Set[int] = set()
    if malicious_frac > 0 and poison_mode == "label_flip":
        clients, malicious_set = inject_poisoning(clients, malicious_frac=malicious_frac, mode="label_flip")
    elif malicious_frac > 0 and poison_mode == "sign_flip":
        malicious_set = set(
            np.random.choice(np.arange(len(clients)), size=int(round(len(clients) * malicious_frac)), replace=False).tolist()
        )

    global_model = model_factory().to(device)
    global_model.load_state_dict(init_state, strict=True)

    def vec_to_model(vec: np.ndarray) -> nn.Module:
        m = model_factory().to(device)
        with torch.no_grad():
            offset = 0
            for p in m.parameters():
                n = p.numel()
                chunk = torch.tensor(vec[offset : offset + n], dtype=torch.float32, device=device).view_as(p)
                p.copy_(chunk)
                offset += n
        return m

    def model_to_vec(m: nn.Module) -> np.ndarray:
        return torch.cat([p.data.flatten() for p in m.parameters()]).detach().cpu().numpy().astype(np.float32)

    param_vec = model_to_vec(global_model)
    comm_cost = 0.0

    for _r in range(rounds):
        updates: List[np.ndarray] = []

        for ci, (Xc, yc) in enumerate(clients):
            # Defensive guard; should not happen after split_clients fix
            if len(yc) == 0:
                continue

            local = vec_to_model(param_vec)
            opt = torch.optim.Adam(local.parameters(), lr=lr, weight_decay=weight_decay)
            if len(yc) == 0:
                continue
            ds = TensorDataset(torch.from_numpy(Xc), torch.from_numpy(yc))
            dl = DataLoader(ds, batch_size=min(batch_size, len(yc)), shuffle=True)

            local.train()
            for _ in range(local_epochs):
                for xb, yb in dl:
                    xb = xb.to(device)
                    yb = yb.to(device)

                    if eps_adv_train > 0.0:
                        xb_adv = fgsm_attack(local, xb, yb, eps=eps_adv_train)
                        xb_use = torch.cat([xb, xb_adv], dim=0)
                        yb_use = torch.cat([yb, yb], dim=0)
                    else:
                        xb_use, yb_use = xb, yb

                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(local(xb_use), yb_use)
                    loss.backward()
                    opt.step()

            new_vec = model_to_vec(local)
            delta = (new_vec - param_vec).astype(np.float32)

            if ci in malicious_set and poison_mode == "sign_flip":
                delta = (-delta).astype(np.float32)

            updates.append(delta)

        if len(updates) == 0:
            # No updates this round (should not happen), keep params unchanged
            continue

        U = np.stack(updates, axis=0)
        comm_cost += float(U.size)

        if agg == "mean":
            agg_update = U.mean(axis=0)
        elif agg == "median":
            agg_update = np.median(U, axis=0)
        elif agg == "trimmed":
            agg_update = trimmed_mean(U, trim_ratio=trim_ratio)
        else:
            raise ValueError(f"Unknown agg: {agg}")

        param_vec = (param_vec + agg_update).astype(np.float32)

    final_model = vec_to_model(param_vec)
    return final_model, {"comm_cost": float(comm_cost)}


def combined_objective(
    model: nn.Module,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    eps_test: float = 0.15,
    comm_cost: float = 0.0,
    budget_penalty: float = 1e-10,
    device: Optional[torch.device] = None,
) -> Tuple[float, float, float]:
    """
    Scalar objective combining clean and robust accuracy and a communication penalty.
    """
    device = device or get_device()
    model = model.to(device)
    model.eval()

    Xt = torch.from_numpy(X_eval).to(device)
    yt = torch.from_numpy(y_eval).to(device)

    with torch.no_grad():
        clean_acc = float((model(Xt).argmax(dim=1) == yt).float().mean().item())

    Xadv = fgsm_attack(model, Xt, yt, eps=eps_test)
    with torch.no_grad():
        adv_acc = float((model(Xadv).argmax(dim=1) == yt).float().mean().item())

    obj = 0.5 * clean_acc + 0.5 * adv_acc - budget_penalty * float(comm_cost)
    return float(obj), clean_acc, adv_acc


# ----------------------------
# Part D. Deep Optimisation building blocks
# ----------------------------
def hill_climb_binary(
    x0: np.ndarray,
    objective: Callable[[np.ndarray], float],
    iters: int = 200,
) -> Tuple[np.ndarray, float]:
    x = x0.copy().astype(np.int64)
    best = float(objective(x))
    n = len(x)

    improved = True
    steps = 0
    while improved and steps < iters:
        improved = False
        steps += 1
        for i in range(n):
            x2 = x.copy()
            x2[i] = 1 - x2[i]
            v = float(objective(x2))
            if v > best + 1e-9:
                x, best = x2, v
                improved = True
    return x, best


class BinaryAutoEncoder(nn.Module):
    def __init__(self, n: int, z_dim: int = 8):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, 24), nn.ReLU(), nn.Linear(24, z_dim))
        self.dec = nn.Sequential(nn.Linear(z_dim, 24), nn.ReLU(), nn.Linear(24, n))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.enc(x)

    def decode_logits(self, z: torch.Tensor) -> torch.Tensor:
        return self.dec(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode_logits(z)


def train_autoencoder(
    Xbin: np.ndarray,
    z_dim: int = 8,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
) -> BinaryAutoEncoder:
    device = device or get_device()
    model = BinaryAutoEncoder(Xbin.shape[1], z_dim=z_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    ds = TensorDataset(torch.from_numpy(Xbin.astype(np.float32)))
    dl = DataLoader(ds, batch_size=min(batch_size, len(Xbin)), shuffle=True)

    for _ in range(epochs):
        model.train()
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.binary_cross_entropy_with_logits(logits, xb)
            loss.backward()
            opt.step()

    return model


@torch.no_grad()
def decode_to_binary(ae: BinaryAutoEncoder, z: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(ae.decode_logits(z))
    return (probs > 0.5).float()