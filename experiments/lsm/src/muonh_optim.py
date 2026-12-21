"""Muon-Hyperball on the full FP32 matrix owned by each baseline optimizer shard."""
import torch

from optim_optimized import Muon, polar_express


class MatrixMuonH(Muon):
    """Keep baseline PE8 batching and directions; constrain each original matrix."""

    def __init__(self, groups, lr, momentum=0.95):
        super().__init__(groups, lr=lr, momentum=momentum, weight_decay=0.0,
                         variant="moonlight-pe8", group_parameters=True, bf16_pe8=True)
        with torch.no_grad():
            for group in self.param_groups:
                params = group["params"]
                if not params:
                    continue
                if any(p.ndim != 2 or p.dtype != torch.float32 for p in params):
                    raise ValueError("MuonH requires complete FP32 master matrices")
                radii = torch._foreach_norm(params)
                positive = torch.stack(radii)
                if not (positive.isfinite() & (positive > 0)).all().item():
                    raise ValueError("MuonH requires positive finite initial matrix radii")
                for param, radius in zip(params, radii):
                    self.state[param]["radius"] = radius

    def _update_pe8_batch(self, params, group):
        # Muon.step has already selected active, same-shape masters on this rank.
        gradients = [p.grad for p in params]
        momenta = []
        for param in params:
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(param)
            momenta.append(state["momentum_buffer"])
        momentum = group["momentum"]
        torch._foreach_mul_(momenta, momentum)
        torch._foreach_add_(momenta, gradients)
        direction = torch.stack(momenta).mul_(momentum)
        torch._foreach_add_(direction.unbind(0), gradients)

        rows, cols = params[0].shape
        block_rows = group.get("head_dim") or rows
        blocks = direction.reshape(-1, block_rows, cols)
        update = polar_express(blocks, bf16_pe8=self.bf16_pe8).reshape_as(direction)
        # PE8 computes Q/K/V updates head by head. Hyperball uses one radius
        # and one update norm for the assembled projection across all its heads.
        radius = torch.stack([self.state[p]["radius"] for p in params])
        update_norm = torch.linalg.vector_norm(update, dim=(1, 2))
        safe_norm = torch.where(update_norm == 0, torch.ones_like(update_norm), update_norm)
        update.mul_((radius / safe_norm).view(-1, 1, 1))
        torch._foreach_sub_(params, update.unbind(0), alpha=group["lr"])
        # Trial step is shorter than the radius for the scheduled lr <= 0.01.
        trial_norm = torch.stack(torch._foreach_norm(params))
        torch._foreach_mul_(params, (radius / trial_norm).unbind(0))


def build_muonh(sharded, head_matrices, whole_matrices, head_dim, lr):
    # A logical matrix is wholly assigned to one rank by ShardedMasterParams.
    # Its FP32 tensor therefore already contains all entries needed for its norms.
    groups = [
        {"params": sharded.local_main_weights(head_matrices), "head_dim": head_dim},
        {"params": sharded.local_main_weights(whole_matrices)},
    ]
    return MatrixMuonH(groups, lr=lr)
