"""跨初始化的参数点云有效维数估计。仅依赖 Python 3 与 NumPy。

合成检验       python endpoint_dimension.py --demo
一行一个终点   python endpoint_dimension.py --points endpoints.npy
同一组终点的不同参数块（各文件行顺序必须一致）
               python endpoint_dimension.py --points layer0.npy layer1.npy
已有 Gram 矩阵 python endpoint_dimension.py --gram gram.npy

每行对应同一步数下一个独立初始化的模型，所有训练条件保持一致。
所有输入文件均为二维实数矩阵。分块时不要重复统计共享权重。
可以按层、按时间、对终点减初值后的更新量分别运行。
总体 PR 为 (tr C)^2 / tr(C^2)，C 是终点分布的协方差。
四样本法分开估两个矩，最终比值仍可能有偏或不稳定，不能估计非线性流形维数。
"""

import argparse
import json
import numpy as np


def gram_blocks(blocks, chunk=32768):
    """逐块累加中心化 Gram。每块形状为 (独立模型数, 本块的参数个数)。"""
    out = None
    for x in blocks:
        if x.ndim != 2 or x.dtype.kind not in "fiu":
            raise ValueError("输入须为二维实数矩阵")
        n, d = x.shape
        if out is None:
            out = np.zeros((n, n), dtype=np.float64)
        if out.shape[0] != n:
            raise ValueError("所有参数块须包含相同数量且顺序一致的模型")
        for j in range(0, d, chunk):
            a = np.array(x[:, j : j + chunk], dtype=np.float64, copy=True)
            a -= a.mean(axis=0, keepdims=True)
            out += np.einsum("ik,jk->ij", a, a)
    if out is None:
        raise ValueError("没有输入参数块")
    return out


def estimate(gram):
    """支持原始或已中心化的 Gram 矩阵，耗时及内存均为 O(n²)。"""
    g = np.asarray(gram, dtype=np.float64)
    if g.ndim != 2 or g.shape[0] != g.shape[1] or len(g) < 4:
        raise ValueError("需要至少四个独立模型的方形 Gram 矩阵")
    if not np.isfinite(g).all() or not np.allclose(g, g.T):
        raise ValueError("Gram 矩阵必须有限且对称")
    n = len(g)
    m = g.mean(axis=0)
    g = (g + g.T) / 2 - m[None, :] - m[:, None] + m.mean()
    diag = g.diagonal()
    trace = diag.sum()
    if trace <= 0:
        raise ValueError("点云没有可测方差，PR 未定义")
    # 对互不重合的四个索引 i,j,k,l 取平均。分子为两条弦的平方长度之积，
    # 分母为两条弦内积的平方。两者均含相同的因子 4，作比时抵消。
    dist = diag[:, None] + diag[None, :] - 2 * g
    np.fill_diagonal(dist, 0.0)
    numerator = dist.sum() ** 2 - 4 * np.sum(dist.sum(axis=1) ** 2) + 2 * np.sum(dist**2)
    # 乘积和的等价化简，使用非对角 U 中心化，避免枚举 O(n^4) 个四元组。
    u = g.copy()
    np.fill_diagonal(u, 0.0)
    s = u.sum(axis=1)
    u -= (s[:, None] + s[None, :] - s.sum() / (n - 1)) / (n - 2)
    np.fill_diagonal(u, 0.0)
    denominator = 4 * (n - 1) * (n - 2) * np.sum(u**2)
    scale = 4 * n * (n - 1) * (n - 2) * (n - 3)
    return dict(
        n=n,
        total_variance=float(trace / (n - 1)),
        sample_pr=float(trace**2 / np.sum(g**2)),
        estimated_trace_squared=float(numerator / scale),
        estimated_trace_of_square=float(denominator / scale),
        four_seed_pr=(
            float(numerator / denominator) if denominator > 0 and numerator > 0 else None
        ),
    )


def summarize(g):
    result = estimate(g)
    # 删除一个完整的 seed 后重算，作为敏感性诊断。此范围不是置信区间。
    if len(g) >= 5:
        leave_one_out = []
        for i in range(len(g)):
            keep = np.arange(len(g)) != i
            try:
                pr = estimate(g[np.ix_(keep, keep)])["four_seed_pr"]
            except ValueError:
                pr = None
            if pr is not None:
                leave_one_out.append(pr)
        result["valid_leave_one_out"] = len(leave_one_out)
        if leave_one_out:
            result["leave_one_out_range"] = [min(leave_one_out), max(leave_one_out)]
    return result


def demo():
    rng = np.random.default_rng(20261220)
    for d, spike in [(100, 1), (10000, 1), (10000, 1000)]:
        var = np.ones(d)
        var[0] = spike
        target = var.sum() ** 2 / np.sum(var**2)
        results = []
        for _ in range(300):
            x = rng.normal(size=(32, d)) * np.sqrt(var)
            stats = estimate(gram_blocks([x]))
            results.append([stats["sample_pr"], stats["four_seed_pr"]])
        print(f"D={d}, 首维方差={spike}, 总体 PR={target:.2f}")
        print("每行依次为 5%、50%、95% 分位数，上行样本 PR，下行四样本估计")
        print(np.quantile(results, [0.05, 0.5, 0.95], axis=0).T.round(2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", action="store_true", help="合成高斯点云检验")
    group.add_argument("--gram", help="输入 n × n 的 .npy 矩阵")
    group.add_argument("--points", nargs="+", help="输入 n × 参数块大小的 .npy 文件")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        matrix = (
            np.load(args.gram, allow_pickle=False)
            if args.gram
            else gram_blocks(np.load(p, mmap_mode="r", allow_pickle=False) for p in args.points)
        )
        print(json.dumps(summarize(matrix), ensure_ascii=False, indent=2))
