"""Task 4 的批量优化器、FP32 主权重和第八轮的对齐连续存储。"""

from functools import partial
from typing import Iterable, Optional, Tuple

import torch
from torch.optim import Optimizer
import math


class _BF16Weight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, main_weight, model_weight):
        # 优化 4：直接读取已初始化或已回写的 BF16 权重。所有 microbatch 共用这份存储。
        # 第九轮的 o_proj 可能已写好 main_grad。让未定义的梯度沿这条边继续传递，
        # 否则 autograd 会创建与整个 BF16 权重同形状的零张量。
        ctx.set_materialize_grads(False)
        return model_weight

    @staticmethod
    def backward(ctx, grad):
        # BF16 算子产生本次贡献，先升到 FP32 再交给主权重累加；DDP 也归约 FP32。
        return (grad.float() if grad is not None else None), None


_BUFFER_ALIGNMENT = 256  # 字节；同一元素偏移在 BF16、FP32 两种存储里都满足此对齐。


def _aligned_buffer(numel, dtype, device):
    # CUDA 分配器通常已经对齐。CPU 的基地址也纳入计算，额外预留最多一个对齐单位。
    element_bytes = dtype.itemsize
    # torch.save 会序列化视图背后的整个 storage，包括对齐所预留的空间。
    storage = torch.zeros(numel + _BUFFER_ALIGNMENT // element_bytes - 1, dtype=dtype, device=device)
    start = (-storage.data_ptr() % _BUFFER_ALIGNMENT) // element_bytes
    return storage.narrow(0, start, numel)


def _prepare_main_grad(main, view, written):
    if main.grad is view:
        return view
    if main.grad is not None:
        view.copy_(main.grad)
    elif main in written:
        # 常规 zero_grad(set_to_none=True) 会解除绑定，切片中可能仍有旧值。
        view.zero_()
    main.grad = view
    written.add(main)
    return view


def _bind_main_grad(main, view, written, incoming):
    # 仅当 autograd 真正要往这个叶子累加时绑定。未用参数保持 grad=None，
    # 优化器会跳过其动量和衰减；torch.autograd.grad 单独查询导数也不会改写 .grad。
    if main.grad is None and incoming[0] is not None:
        _prepare_main_grad(main, view, written)


class _DirectWGradTarget:
    """第九轮：把一个输出投影与其第八轮的主梯度切片对应起来。"""

    def __init__(self, main, view, written):
        self.main = main
        self.view = view
        self.written = written
        self.active = False

    def destination(self):
        return _prepare_main_grad(self.main, self.view, self.written)


class FP32MasterParams(torch.nn.Module):
    """由 DDP 包装，优化器更新 FP32 主权重。启用第八轮时，在模型的最终设备上构造。"""

    def __init__(self, model, *, use_contiguous_buffers=False):
        super().__init__()
        self.model = model
        self._working = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if any(p.dtype != torch.bfloat16 for p in self._working.values()):
            raise ValueError("FP32MasterParams requires BF16 model parameters")

        # 只复制一次。工作权重和主权重都注册在本模块内，DDP 初始化时会从 rank 0
        # 广播两者。之后，只有主权重是 autograd 的可训练叶子，其 .grad 就是 main_grad。
        self.use_contiguous_buffers = use_contiguous_buffers
        if use_contiguous_buffers:
            self._pack_aligned_buffers()
        else:
            self.main_weights = torch.nn.ParameterList(
                [torch.nn.Parameter(p.detach().float()) for p in self._working.values()]
            )
        self._main_by_model_weight = dict(zip(self._working.values(), self.main_weights))
        self._direct_wgrad_targets = {}
        for p in self._working.values():
            p.requires_grad_(False)

    @torch.no_grad()
    def _pack_aligned_buffers(self):
        # 第八轮优化：在每个 rank 的最终设备上只打包一次，工作权重和 main_grad 各用
        # 一块连续存储。FP32 主权重也直接以视图保存，整步结束可一次转换回写 BF16。
        trainable = list(self._working.values())
        frozen = [p for p in self.model.parameters() if not p.requires_grad and p.dtype == torch.bfloat16]
        weights = trainable + frozen
        if not trainable:
            raise ValueError("aligned optimizer buffers require at least one trainable BF16 parameter")
        device = trainable[0].device
        if any(p.device != device for p in weights):
            raise ValueError("construct the aligned buffers after moving the model to one device")

        # 用共同的元素偏移：先将 BF16 权重对齐到 256 B，同一偏移在 FP32 中也对齐。
        # 冻结的 BF16 权重放在末尾，照常参与前向，但不占主权重或梯度的空间。
        alignment = _BUFFER_ALIGNMENT // trainable[0].element_size()
        offsets = []
        end = 0
        for p in weights:
            start = (end + alignment - 1) // alignment * alignment
            offsets.append(start)
            end = start + p.numel()
        trainable_end = offsets[len(trainable) - 1] + trainable[-1].numel()

        # 普通张量属性保管存储：DDP 仍按已注册参数同步，避免每次 forward 广播整块缓冲。
        self.working_weight_buffer = _aligned_buffer(end, torch.bfloat16, device)
        for p, start in zip(weights, offsets):
            view = self.working_weight_buffer.narrow(0, start, p.numel()).view(p.shape)
            view.copy_(p)
            p.set_(view)  # 保留原 Parameter 的身份、名字和共享权重关系。
        self._main_buffer = _aligned_buffer(trainable_end, torch.float32, device)
        self._main_buffer.copy_(self.working_weight_buffer[:trainable_end])
        self.main_grad_buffer = _aligned_buffer(trainable_end, torch.float32, device)
        self.main_weights = torch.nn.ParameterList()
        self._grad_views = []
        self._accumulators = []
        self._written_grads = set()
        for p, start in zip(trainable, offsets):
            main = torch.nn.Parameter(self._main_buffer.narrow(0, start, p.numel()).view(p.shape))
            view = self.main_grad_buffer.narrow(0, start, p.numel()).view(p.shape)
            self.main_weights.append(main)
            self._grad_views.append(view)
            # 保持 AccumulateGrad 节点存活。四个 microbatch 的 FP32 梯度由原来的
            # autograd 累加逻辑直接加到 view，DDP 可以照常按就绪顺序分桶通信。
            with torch.enable_grad():
                accumulator = torch.autograd.graph.get_gradient_edge(main).node
            accumulator.register_prehook(partial(_bind_main_grad, main, view, self._written_grads))
            self._accumulators.append(accumulator)

    @torch.no_grad()
    def clear_main_grads(self):
        """第八轮：在每个训练步开始时清零一次，同时保留未用参数的 grad=None 语义。"""
        self.main_grad_buffer.zero_()
        self._written_grads.clear()
        for main in self.main_weights:
            main.grad = None

    @torch.no_grad()
    def finalize_main_grads(self):
        """最后一次同步 backward 后、使用整个 main_grad_buffer 前调用。"""
        for main, view in zip(self.main_weights, self._grad_views):
            # 稠密训练的 .grad 已经是 view。若仅其他 rank 用到了此参数，DDP 可能在
            # 本 rank 新建一个归约结果；只有这种情况下才需要把它放回连续存储。
            if main.grad is view:
                continue
            if main.grad is not None:
                view.copy_(main.grad)
                main.grad = view
                self._written_grads.add(main)
            elif main in self._written_grads:
                # 兼容用标准 zero_grad 清零后，本步始终没有用到的参数。
                view.zero_()
                self._written_grads.remove(main)

    def main_weight(self, model_weight):
        return self._main_by_model_weight[model_weight]

    def enable_direct_wgrad(self, projections):
        """为选中的 o_proj 接入直接累加；其余参数继续走第八轮的 autograd 路径。"""
        if not self.use_contiguous_buffers:
            raise ValueError("direct weight gradients require the aligned gradient buffer")
        views = dict(zip(self._working.values(), self._grad_views))
        for projection in projections:
            weight = projection.weight
            if weight not in self._direct_wgrad_targets:
                self._direct_wgrad_targets[weight] = _DirectWGradTarget(
                    self.main_weight(weight), views[weight], self._written_grads
                )
            projection.direct_wgrad_target = self._direct_wgrad_targets[weight]

    def backward(self, loss):
        # 第九轮：仅在训练入口明确要求累加叶子梯度时启用。普通 autograd.grad 查询
        # 仍可返回 dW，且不向 main_grad 写入。每次反向结束或报错后都撤销开关。
        for target in self._direct_wgrad_targets.values():
            target.active = True
        try:
            loss.backward()
        finally:
            for target in self._direct_wgrad_targets.values():
                target.active = False

    def forward(self, *args, **kwargs):
        if not torch.is_grad_enabled():
            return self.model(*args, **kwargs)
        # functional_call 在本次 forward 中用这些 BF16 张量执行原模型。它们共享工作
        # 权重的存储，但各自带有回到 main_weight 的求导路径；不需要存两份模型梯度。
        weights = {
            name: _BF16Weight.apply(self._main_by_model_weight[p], p)
            for name, p in self._working.items()
        }
        return torch.func.functional_call(self.model, weights, args, kwargs)

    @torch.no_grad()
    def copy_to_model(self):
        # 每个 optimizer step 完成后只回写一次。低于 BF16 分辨率的更新保留在 main_weight。
        if self.use_contiguous_buffers:
            self.working_weight_buffer[:self._main_buffer.numel()].copy_(self._main_buffer)
            return
        for working, main in self._main_by_model_weight.items():
            working.copy_(main)

    def model_state_dict(self):
        # 保留原模型的参数名和 buffer，同时把主权重的 FP32 低位写入最终 checkpoint。
        state = self.model.state_dict()
        frozen_weights = {}
        for name, working in self.model.named_parameters(remove_duplicate=False):
            if working in self._main_by_model_weight:
                state[name] = self._main_by_model_weight[working].detach()
            elif self.use_contiguous_buffers and working.dtype == torch.bfloat16:
                # 单独保存冻结切片，避免为一小段冻结权重把整块 BF16 工作存储也写入文件。
                if working not in frozen_weights:
                    frozen_weights[working] = working.detach().clone()
                state[name] = frozen_weights[working]
        return state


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


class GroupedAdamW(torch.optim.AdamW):
    """优化 7（第七轮优化）：在每个超参数组内，使用融合的多张量 AdamW 更新。"""

    def __init__(self, params, lr, betas, eps, weight_decay):
        # 训练入口已把 embedding / RMSNorm (decay=0) 与 LM head (decay=0.1) 分开。
        # PyTorch 收集本组所有有梯度的参数，每个参数保留独立的 step、m 和 v。
        # GPU 内核接收张量列表，一次处理多个不同尺寸的参数，并直接更新矩和权重。
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                         fused=True)

    def load_state_dict(self, state_dict):
        # 第六轮保存的组里没有 fused 标志，step 是 Python 整数。先指定更新方式，
        # 再让 PyTorch 恢复各参数的计数和矩，它会把 step 移到融合内核使用的设备。
        groups = [dict(group, fused=True, foreach=False) for group in state_dict["param_groups"]]
        return super().load_state_dict({**state_dict, "param_groups": groups})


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


def polar_express(g: torch.Tensor, *, bf16_pe8: bool = False) -> torch.Tensor:
    """对每个矩阵独立执行八轮 PE8；开启第十二轮时以 FP32 归一化并返回 FP32 更新方向。"""
    # 给单个矩阵加上 batch 维。mT 只交换最后两维，让 Gram 矩阵取较小的边长。
    x = g.unsqueeze(0) if g.ndim == 2 else g
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    # 第十二轮优化：每个 head 先用 FP32 算 Frobenius 范数和归一化方向，
    # 再把临时迭代矩阵转为 BF16。调用方的 FP32 动量和主权重保持独立。
    if bf16_pe8:
        x = x.float()
    norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)
    x = x / (1.01 * norm + 1e-7)
    if bf16_pe8:
        x = x.bfloat16()

    for a, b, c in POLAR_EXPRESS_COEFFICIENTS:
        # 优化 3：原式为 aX + b(XXᵀ)X + c(XXᵀ)(XXᵀ)X。
        # 先算 A = XXᵀ，复用它得到 P = bA + cA²，最后算 aX + PX。
        # bmm 和 baddbmm 都独立处理每个 head；每轮共 3 次批量矩阵乘法。
        gram = torch.bmm(x, x.mT)
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, polynomial, x, beta=a)

    if bf16_pe8:
        # 在乘学习率及更新主权重之前恢复 FP32，这样小的参数更新仍在 FP32 中累积。
        x = x.float()
    if transpose:
        x = x.mT
    return x.reshape_as(g)

class Muon(Optimizer):
    def __init__(self, params, lr: float, momentum: float,
                 weight_decay: float, variant: str, *, group_parameters: bool = False,
                 bf16_pe8: bool = False):
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "variant": variant,
        }
        super().__init__(params, defaults)
        self.group_parameters = group_parameters
        self.bf16_pe8 = bf16_pe8

    def _step_grouped_pe8(self, group):
        # 优化 7（第七轮优化）：每个 param_group 可有不同的学习率、动量、衰减、head_dim。
        # 只在本组内配对同形状、同设备、同 dtype 的参数；grad=None 的参数连动量都不更新。
        head_dim = group.get("head_dim")
        buckets = {}
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.ndim != 2:
                raise ValueError("Muon requires a 2D matrix parameter")
            if head_dim is not None and (head_dim <= 0 or p.size(0) % head_dim != 0):
                raise ValueError("head_dim must be positive and divide the row count")
            buckets.setdefault((p.device, p.dtype, p.shape), []).append(p)

        for params in buckets.values():
            # 一次至多打包 8 个参数，方向张量以 64 MiB 为目标上限；单个大矩阵独自处理。
            # PE8 还需要迭代矩阵与 Gram 矩阵，分小批可避免 20 层同时分配这些中间量。
            param_bytes = params[0].numel() * params[0].element_size()
            batch_size = max(1, min(8, (64 * 1024**2) // max(1, param_bytes)))
            for start in range(0, len(params), batch_size):
                self._update_pe8_batch(params[start:start + batch_size], group)

    def _update_pe8_batch(self, params, group):
        gradients = [p.grad for p in params]
        momenta = []
        for p in params:
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p)
            momenta.append(state["momentum_buffer"])

        # 每个参数保留独立的动量与 checkpoint 状态。foreach 在多个张量上批量做同一运算。
        # 分开乘、加，保留第六轮的舍入顺序；只有送入 PE8 的方向需要按层堆叠。
        momentum = group["momentum"]
        torch._foreach_mul_(momenta, momentum)
        torch._foreach_add_(momenta, gradients)
        direction = torch.stack(momenta)
        direction.mul_(momentum)
        torch._foreach_add_(direction.unbind(0), gradients)

        # Q/K/V 的 batch 维是「参数数 × 每个参数的 head 数」；其余权重是一参数一矩阵。
        # 每个矩阵独立执行归一化与 PE8，跨层只共享 GPU 调用，数学上的更新仍逐矩阵计算。
        rows, cols = params[0].shape
        rows_per_block = group.get("head_dim") or rows
        blocks = direction
        if group.get("head_dim") is not None:
            heads_per_param = rows // rows_per_block
            blocks = direction.reshape(len(params) * heads_per_param, rows_per_block, cols)
        update = polar_express(blocks, bf16_pe8=self.bf16_pe8).reshape_as(direction)
        lr = group["lr"]
        update.mul_(0.2 * lr * math.sqrt(max(rows_per_block, cols)))
        torch._foreach_mul_(params, 1 - group["weight_decay"] * lr)
        torch._foreach_sub_(params, update.unbind(0))

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        # TODO: implement one Muon optimizer step.
        for group in self.param_groups:
            if self.group_parameters and group["variant"] == "moonlight-pe8":
                self._step_grouped_pe8(group)
                continue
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
                if variant == "ns5":
                    momentum_blocks = state["momentum_buffer"].split(rows_per_block, dim=0)
                    update = torch.cat(
                        [newtonschulz5(block) for block in momentum_blocks],
                        dim=0,
                    )
                    p.copy_((1 - weight_decay * lr) * p - lr * update)
                    
                elif variant == "moonlight-pe8":
                    direction = g + momentum * state["momentum_buffer"]
                    # 优化 3：以 Q 为例，[3072, 1536] 按行拆成 [24, 128, 1536]。
                    # 一次调用处理 24 个 head，结果按原顺序还原。整矩阵组直接用二维输入。
                    if head_dim is not None:
                        direction = direction.unflatten(0, (-1, head_dim))
                    update = polar_express(direction, bf16_pe8=self.bf16_pe8).reshape_as(p)
                    scale = math.sqrt(max(rows_per_block, n))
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
     

