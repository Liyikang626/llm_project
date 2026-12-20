"""Task 4 第十轮优化：保留 BF16 数据并行副本，按完整参数分片更新 FP32 主权重。"""

import torch
import torch.distributed as dist
from torch import nn

if __package__:
    from .optim_optimized import _BUFFER_ALIGNMENT, _aligned_buffer
else:
    from optim_optimized import _BUFFER_ALIGNMENT, _aligned_buffer


def plan_parameter_owners(parameters, world_size, muon_head_dims=None):
    """仅根据形状分配 owner；相同模型顺序在每个进程上得到相同结果。"""
    if world_size < 1:
        raise ValueError("world_size must be positive")
    muon_head_dims = {} if muon_head_dims is None else muon_head_dims
    costs = {}
    for p in parameters:
        if not p.requires_grad or p in costs:
            continue
        elements = p.numel()
        if p in muon_head_dims:
            rows, cols = p.shape
            head_dim = muon_head_dims[p]
            block_rows = rows if head_dim is None else head_dim
            if block_rows <= 0 or rows % block_rows:
                raise ValueError("invalid Muon head partition")
            # PE8 对每个原始矩阵或每个 head 独立正交化。按其三次矩阵乘的
            # 形状估计相对工作量，无须真的构造矩阵。主权重和动量各一份。
            a, b = sorted((block_rows, cols))
            work = (rows // block_rows) * (2 * a * a * b + a ** 3)
            costs[p] = (elements, 2 * elements, work)
        else:
            # AdamW 保存 FP32 主权重和两个矩，更新工作量与元素数成正比。
            costs[p] = (elements, 3 * elements, elements)

    totals = [max(sum(cost[i] for cost in costs.values()), 1) for i in range(3)]
    fractions = {p: tuple(x / total for x, total in zip(cost, totals))
                 for p, cost in costs.items()}
    loads = [[0.0, 0.0, 0.0] for _ in range(world_size)]
    owners = {}
    # 给占单项资源较多的大矩阵先选 owner。最小化加入这块权重后的负载平方和；
    # 第一项控制传输/对齐尺寸，第二项控制常驻内存，第三项控制 PE8 耗时。
    for p in sorted(costs, key=lambda param: max(fractions[param]), reverse=True):
        cost = fractions[p]
        owner = min(range(world_size), key=lambda r: sum(
            (2 * used + delta) * delta for used, delta in zip(loads[r], cost)
        ))
        owners[p] = owner
        loads[owner] = [used + delta for used, delta in zip(loads[owner], cost)]
    return owners


class _ShardGradTarget:
    """同一个 FP32 累加位置同时供常规 autograd 和第九轮的直接 wgrad 使用。"""

    def __init__(self, weight, view, used_weights):
        self.weight = weight
        self.view = view
        self.used_weights = used_weights
        self.active = False

    def destination(self):
        self.used_weights.add(self.weight)
        return self.view

    @torch.no_grad()
    def accumulate(self, weight):
        if weight.grad is not None:
            self.destination().add_(weight.grad)
            # 每个 microbatch 都先累加进 FP32，随即释放本次临时 BF16 叶子梯度。
            weight.grad = None


class ShardedMasterParams(nn.Module):
    """第十轮优化：在训练模型的最终设备上、进程组建立后构造。"""

    @torch.no_grad()
    def __init__(self, model, *, muon_head_dims=None, replicated_fp32=()):
        super().__init__()
        self.model = model
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        # A small learned position-bias vector stays in FP32 even for forward.
        # Keeping it out of the BF16 buffer avoids rounding its updates.
        replicas = tuple(replicated_fp32)
        params = set(model.parameters())
        if len(set(replicas)) != len(replicas) or any(
                p not in params or not p.requires_grad or p.dtype != torch.float32 for p in replicas):
            raise ValueError("replicated_fp32 must contain distinct, trainable FP32 model parameters")
        self._replica_packets = {p: p.new_empty(p.numel() + 1) for p in replicas}
        self._working = [p for p in model.parameters() if p.requires_grad and p not in self._replica_packets]
        if not self._working or any(p.dtype != torch.bfloat16 for p in self._working):
            raise ValueError("optimizer sharding requires trainable BF16 model parameters")
        device = self._working[0].device
        if any(p.device != device for p in model.parameters()):
            raise ValueError("move all model weights to the rank's device before sharding")

        self._owners = plan_parameter_owners(self._working, self.world_size, muon_head_dims)
        alignment = _BUFFER_ALIGNMENT // torch.bfloat16.itemsize

        def aligned(offset):
            return (offset + alignment - 1) // alignment * alignment

        # 每个 rank 负责一些完整参数。把同一个 owner 的权重排在一起，并让所有
        # owner 段等长，以便一次 reduce-scatter 或 all-gather 传输整组参数。
        ends = [0] * self.world_size
        self._by_owner = [[] for _ in range(self.world_size)]
        self._offsets = {}
        for p in self._working:
            owner = self._owners[p]
            self._by_owner[owner].append(p)
            start = aligned(ends[owner])
            self._offsets[p] = start
            ends[owner] = start + p.numel()
        # 每个梯度分片的末尾预留每个参数一个 FP32 标志，让“本步用过”与梯度
        # 一起做 SUM。BF16/主权重保留同样的小段 padding，从而继续共用元素偏移。
        self._flags_start = aligned(max(ends))
        flag_count = max(map(len, self._by_owner))
        self.shard_size = aligned(self._flags_start + flag_count)
        trainable_size = self.world_size * self.shard_size
        starts = {p: self._owners[p] * self.shard_size + start
                  for p, start in self._offsets.items()}
        end = trainable_size
        for p in model.parameters():
            if not p.requires_grad and p.dtype == torch.bfloat16:
                starts[p] = aligned(end)
                end = starts[p] + p.numel()

        self.working_weight_buffer = _aligned_buffer(end, torch.bfloat16, device)
        for p, start in starts.items():
            view = self.working_weight_buffer.narrow(0, start, p.numel()).view_as(p)
            view.copy_(p)
            p.set_(view)  # 原 Parameter、模块名称、共享权重身份均保持有效。
        if self.world_size > 1:
            # 代替原 DDP 初始化广播。所有 owner 从同一组 BF16 初值创建主权重。
            dist.broadcast(self.working_weight_buffer, src=0)
            other_tensors = [p for p in model.parameters() if p not in starts]
            for value in [*other_tensors, *model.buffers()]:
                if value.device != device:
                    raise ValueError("move all model buffers to the rank's device before sharding")
                contiguous = value.contiguous()
                dist.broadcast(contiguous, src=0)
                if not value.is_contiguous():
                    value.copy_(contiguous)

        self._trainable_working_buffer = self.working_weight_buffer[:trainable_size]
        self._main_buffer = _aligned_buffer(self.shard_size, torch.float32, device)
        self._main_buffer.copy_(self._trainable_working_buffer.narrow(
            0, self.rank * self.shard_size, self.shard_size
        ))
        self.main_grad_buffer = _aligned_buffer(trainable_size, torch.float32, device)
        self._usage_flags = self.main_grad_buffer.view(self.world_size, self.shard_size).narrow(
            1, self._flags_start, flag_count
        )
        # collective 的输入和输出使用独立存储。接收区仅占一片；返回的 owner 梯度
        # 直接引用接收区。工作权重发送区在每步重复利用，不创建完整 FP32 副本。
        self._reduced_grad = _aligned_buffer(self.shard_size, torch.float32, device)
        self._send_weight = _aligned_buffer(self.shard_size, torch.bfloat16, device)
        self.main_weights = nn.ParameterList()
        self._local_main = {}
        self._targets = {}
        self._direct = {}
        self._used_weights = set()
        for p in self._working:
            view = self.main_grad_buffer.narrow(0, starts[p], p.numel()).view_as(p)
            target = _ShardGradTarget(p, view, self._used_weights)
            self._targets[p] = target
            p.register_post_accumulate_grad_hook(target.accumulate)
            if self._owners[p] == self.rank:
                master = nn.Parameter(self._main_buffer.narrow(0, self._offsets[p], p.numel()).view_as(p))
                self.main_weights.append(master)
                self._local_main[p] = master

    def owner_of(self, weight):
        return self._owners[weight]

    def main_weight(self, weight):
        return self._local_main[weight]

    def local_main_weights(self, weights):
        return [self._local_main[p] for p in weights if p in self._local_main]

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def enable_direct_wgrad(self, projections):
        for projection in projections:
            target = self._targets[projection.weight]
            projection.direct_wgrad_target = target
            self._direct[projection.weight] = target

    def backward(self, loss):
        for target in self._direct.values():
            target.active = True
        try:
            loss.backward()
        finally:
            for target in self._direct.values():
                target.active = False

    @torch.no_grad()
    def clear_main_grads(self):
        self.main_grad_buffer.zero_()
        self._used_weights.clear()
        for main in self.main_weights:
            main.grad = None
        for replica in self._replica_packets:
            replica.grad = None

    @torch.no_grad()
    def reduce_and_clip_grads(self, global_valid_tokens, max_norm=1.0):
        """必须由每个 rank 调用，返回归一化后、裁剪前的全模型 L2 范数。"""
        if max_norm < 0:
            raise ValueError("max_norm must be nonnegative")
        all_used_here = len(self._used_weights) == len(self._working)
        if all_used_here:
            # 常规稠密 Transformer 的快路：本卡用过全部参数，owner 也就可以
            # 确认自己的参数全局都被用过，不必从 GPU 取回标志。
            self._usage_flags.fill_(1)
        else:
            width = self._usage_flags.size(1)
            flags = [[p in self._used_weights for p in group] + [False] * (width - len(group))
                     for group in self._by_owner]
            self._usage_flags.copy_(self._usage_flags.new_tensor(flags))
        if self.world_size > 1:
            # 这是 SUM，owner 直接除以全局有效 token 数就得到全局 mean loss 的梯度。
            # 本轮在最后一个 microbatch 后集中归约，耗时包含在训练步内。
            dist.reduce_scatter_tensor(self._reduced_grad, self.main_grad_buffer, op=dist.ReduceOp.SUM)
        else:
            self._reduced_grad.copy_(self.main_grad_buffer)
        if all_used_here:
            active = [True] * len(self._local_main)
        else:
            active = self._reduced_grad.narrow(0, self._flags_start, len(self._local_main)).tolist()
        self._reduced_grad.div_(global_valid_tokens)
        local_grads = []
        for (p, main), was_used in zip(self._local_main.items(), active):
            # 一个 rank 用到该参数就应该更新；全部未用时维持 grad=None，
            # Muon 动量、AdamW 计数和权重衰减因此都跳过它。
            main.grad = (self._reduced_grad.narrow(0, self._offsets[p], p.numel()).view_as(p)
                         if was_used else None)
            if was_used:
                local_grads.append(main.grad)
        # 每个参数只计入一次，各 owner 的平方和相加才是全模型裁剪系数。
        if local_grads:
            norm_sq = torch.stack(torch._foreach_norm(local_grads)).double().square().sum()
        else:
            norm_sq = self._reduced_grad.new_zeros((), dtype=torch.float64)
        if self.world_size > 1:
            dist.all_reduce(norm_sq, op=dist.ReduceOp.SUM)
        # Every rank owns the same FP32 replica. Sum its microbatch gradients across
        # ranks, normalize by all valid targets, and add its norm only AFTER the
        # shard norm sum. Counting it once per rank would over-clip all gradients.
        for replica, packet in self._replica_packets.items():
            if self.world_size > 1:
                combined = packet[:-1].view_as(replica)
                if replica.grad is None:
                    packet.zero_()
                else:
                    combined.copy_(replica.grad)
                    packet[-1].fill_(1)
                dist.all_reduce(packet, op=dist.ReduceOp.SUM)
                # Do not advance AdamW momentum on an entirely unused parameter.
                replica.grad = combined if packet[-1].item() else None
            if replica.grad is not None:
                replica.grad.div_(global_valid_tokens)
                norm_sq.add_(replica.grad.double().square().sum())
        norm = norm_sq.sqrt()
        scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
        if getattr(self, "_spectral_hook", None) is not None:
            self._spectral_hook()
        self._reduced_grad.mul_(scale)
        for replica in self._replica_packets:
            if replica.grad is not None:
                replica.grad.mul_(scale)
        return norm

    @torch.no_grad()
    def copy_to_model(self):
        # 每个 owner 只把本地 FP32 主权重舍入一次。收齐所有 BF16 段后，
        # 每个数据并行副本才开始下一步前向；FP32 低位和优化器状态始终留在 owner。
        if self.world_size > 1:
            self._send_weight.copy_(self._main_buffer)
            dist.all_gather_into_tensor(self._trainable_working_buffer, self._send_weight)
        else:
            self._trainable_working_buffer.copy_(self._main_buffer)

    @torch.no_grad()
    def model_state_dict(self):
        """所有 rank 同时调用；仅 rank 0 得到原模型名称对应的完整 CPU state_dict。"""
        if self.rank != 0:
            dist.send(self._main_buffer, dst=0)
            return None
        # 仅在保存时逐片汇总。rank 0 的 GPU 最多暂存一个远端分片，其余分片放 CPU。
        state = self.model.state_dict()
        names = dict(self.model.named_parameters(remove_duplicate=False))
        by_owner = [[] for _ in range(self.world_size)]
        for name in state:
            weight = names.get(name)
            if weight is not None and weight in self._owners:
                by_owner[self._owners[weight]].append((name, weight))
            elif torch.is_tensor(state[name]):
                state[name] = state[name].detach().to(device="cpu", copy=True)
        receive = torch.empty_like(self._main_buffer) if self.world_size > 1 else None
        for owner, entries in enumerate(by_owner):
            shard = self._main_buffer
            if owner != 0:
                dist.recv(receive, src=owner)
                shard = receive
            cpu = shard.to(device="cpu", copy=True)
            for name, p in entries:
                state[name] = cpu.narrow(0, self._offsets[p], p.numel()).view_as(p)
        return state
