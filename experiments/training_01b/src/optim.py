def get_lr_linear_decay(it: int, max_learning_rate: float,
                        min_learning_rate: float, warmup_iters: int,
                        total_iters: int) -> float:
    if it < warmup_iters:
        return max_learning_rate * (it / warmup_iters)
    else:
        decay_iters = total_iters - warmup_iters
        decay_factor = (it - warmup_iters) / decay_iters
        return max_learning_rate - decay_factor * (max_learning_rate - min_learning_rate)
