from typing import Iterable, Optional, Tuple

import torch
from torch.optim import Optimizer
import math


class AdamW(Optimizer):
    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float,
                 betas: Tuple[float, float], eps: float,
                 weight_decay: float):
        # TODO: implement AdamW initialization.
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        # TODO: implement one AdamW optimizer step.
        for group in self.param_groups:
            lr = group["lr"]
            weight_decay = group["weight_decay"]
            
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                state["exp_avg"] = group["betas"][0] * state["exp_avg"] + (1 - group["betas"][0]) * p.grad
                state["exp_avg_sq"] = group["betas"][1] * state["exp_avg_sq"] + (1 - group["betas"][1]) * p.grad * p.grad
                m = state["exp_avg"] / (1 - group["betas"][0] ** state["step"])
                v = state["exp_avg_sq"] / (1 - group["betas"][1] ** state["step"])
                updated = (1 - weight_decay * lr) * p -  lr * m / (torch.sqrt(v) + group["eps"])
                p.copy_(updated)


POLAR_EXPRESS_COEFFICIENTS = (
    (8.237312490495555, -23.1577474145582, 16.680568411445915),
    (4.082441999064829, -2.8930477353325843, .5252849256975644),
    (3.9263479922546485, -2.854746803476524, .5318022422894979),
    (3.2982187133085197, -2.4245419810267106, .4863200835884415),
    (2.2970369434552587, -1.6366255812590325, .4002628455953631),
    (1.8763805351440381, -1.23478965777222, .3589188750166826),
    (1.856442348565278, -1.2132449881003775, .3568003487859341),
    (1.85643356156706, -1.2132336029471178, .3567976320793584),
)


def newtonschulz5(g: torch.Tensor) -> torch.Tensor:
    # TODO: implement the Newton-Schulz iterations.
    a = 3.4445
    b = -4.775
    c = 2.0315
    if(g.shape[0] > g.shape[1]):
        Y = g.T
    else: Y = g
    norm = torch.linalg.norm(Y, ord="fro")
    X = Y / norm.clamp_min(1e-7)
    for i in range(5):
        X = a * X + b * X @ X.T @ X + c * X @ X.T @ X @ X.T @ X

    if(g.shape[0] > g.shape[1]):
        return X.T
    else:
        return X


def polar_express(g: torch.Tensor) -> torch.Tensor:
    # TODO: implement the Polar Express iterations.
    if g.shape[0] > g.shape[1]:
        Y = g.T
    else:
        Y = g
    norm = torch.linalg.norm(Y, ord="fro")
    X = Y / (1.01 * norm + 1e-7)
    for i in range(8):
        a, b, c = POLAR_EXPRESS_COEFFICIENTS[i]
        X = a * X + b * X @ X.T @ X + c * X @ X.T @ X @ X.T @ X

    if(g.shape[0] > g.shape[1]):
        return X.T
    else:
        return X

class Muon(Optimizer):
    def __init__(self, params, lr: float, momentum: float,
                 weight_decay: float, variant: str):
        # TODO: initialize the Muon optimizer.
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "variant": variant,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        # TODO: implement one Muon optimizer step.
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            variant = group["variant"]
            head_dim = group["head_dim"] if "head_dim" in group else None

            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue

                if p.ndim != 2:
                    raise ValueError("Muon requires a 2D matrix parameter")
            
                state = self.state[p]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                
                state["momentum_buffer"] = momentum * state["momentum_buffer"] + g
                
                m, n = p.shape
                rows_per_block = m if head_dim is None else head_dim
                if head_dim is not None and (head_dim <= 0 or m % head_dim != 0):
                    raise ValueError("head_dim must be positive and divide the row count")
                momentum_blocks = state["momentum_buffer"].split(rows_per_block, dim=0)
                block_m, block_n = momentum_blocks[0].shape
                scale = math.sqrt(max(block_m, block_n))
                

                if variant == "ns5":          
                    update = torch.cat(
                        [newtonschulz5(block) for block in momentum_blocks],
                        dim=0,
                    )
                    p.copy_((1 - weight_decay * lr) * p - lr * update)
                    
                elif variant == "moonlight-pe8":
                    D = g + momentum * state["momentum_buffer"]
                    D_blocks = D.split(rows_per_block, dim=0)
                    update = torch.cat(
                        [polar_express(block) for block in D_blocks],
                        dim=0,
                    )
                    p.copy_((1 - weight_decay * lr) * p - 0.2 * lr * scale * update)
                else:
                    raise ValueError(f"Unknown Muon variant: {variant}")
                 


def get_lr_linear_decay(it: int, max_learning_rate: float,
                        min_learning_rate: float, warmup_iters: int,
                        total_iters: int) -> float:
    # TODO: implement linear decay with warmup.
    if it < warmup_iters:
        return max_learning_rate * (it / warmup_iters)
    else:
        decay_iters = total_iters - warmup_iters
        decay_factor = (it - warmup_iters) / decay_iters
        return max_learning_rate - decay_factor * (max_learning_rate - min_learning_rate)


def gradient_clipping(parameters: Iterable[torch.nn.Parameter],
                      max_l2_norm: float) -> None:
    # TODO: implement gradient clipping.
    grads = [p.grad for p in parameters if p.grad is not None]

    total_norm_square = sum(g.norm(2).item() ** 2 for g in grads)
    scale = min(1.0, max_l2_norm / (math.sqrt(total_norm_square) + 1e-6))

    for g in grads:
        g.mul_(scale)   
     

