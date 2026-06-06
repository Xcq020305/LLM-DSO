import numpy as np
import matplotlib.pyplot as plt
import contextlib
import io
import os
import pandas as pd
from cec2022 import cec2022_func


def initialize_population(dim, pop_size, lb, ub, rng):
    """Create the shared initial population used for fair algorithm comparison."""
    return rng.uniform(lb, ub, size=(dim, pop_size))


def run_basic_pso(func_num, dim, run_idx, max_iter=100, pop_size=100):
    """
    PSO
    """
    # 初始化CEC2022测试函数
    CEC = cec2022_func(func_num=func_num)
    lb, ub = -100, 100
    base_seed = 20260305
    seed = base_seed + func_num * 100000 + dim * 1000 + run_idx
    rng = np.random.default_rng(seed)

    # 初始化粒子位置和速度
    X = initialize_population(dim, pop_size, lb, ub, rng)
    V = np.zeros((dim, pop_size))
    pbest = X.copy()

    # 计算初始适应度
    with contextlib.redirect_stdout(io.StringIO()):
        pbest_val = CEC.values(X).ObjFunc.flatten()

    # 初始化全局最优
    gbest_idx = np.argmin(pbest_val)
    gbest, gbest_val = pbest[:, gbest_idx].copy(), pbest_val[gbest_idx]
    convergence = [gbest_val]

    # PSO核心迭代
    for t in range(max_iter):
        # 标准PSO速度更新公式
        r1, r2 = np.random.rand(dim, pop_size), np.random.rand(dim, pop_size)
        V = 0.5 * V + 1.5 * r1 * (pbest - X) + 1.5 * r2 * (gbest.reshape(-1, 1) - X)
        X = np.clip(X + V, lb, ub)

        # 计算适应度
        with contextlib.redirect_stdout(io.StringIO()):
            fitness = CEC.values(X).ObjFunc.flatten()

        # 更新个体最优
        update = fitness < pbest_val
        pbest[:, update] = X[:, update]
        pbest_val[update] = fitness[update]

        # 更新全局最优
        min_idx = np.argmin(pbest_val)
        if pbest_val[min_idx] < gbest_val:
            gbest = pbest[:, min_idx].copy()
            gbest_val = pbest_val[min_idx]
        convergence.append(gbest_val)

    return gbest_val, convergence


def main():
    # ===================== 基础参数设置 =====================
    dims = [10, 20]  # 测试维度：10/20
    funcs = list(range(1, 13))  # CEC2022测试函数 F1-F12
    max_iter = 100  # 每次运行迭代次数
    pop_size = 100  # 粒子种群大小
    num_runs = 10  # 独立运行10次
    # ========================================================

    # 创建结果保存目录
    result_dir = "results/basic_pso"
    os.makedirs(f"{result_dir}/convergence_curves", exist_ok=True)

    # 存储所有实验结果
    final_results = {dim: {f"F{fn}": [] for fn in funcs} for dim in dims}
    convergence_data = {}

    # 1. 运行所有测试函数 + 维度 + 10次独立实验
    for dim in dims:
        convergence_data[dim] = {}
        print(f"\n==================== 维度 D={dim} ====================")

        for func_num in funcs:
            func_name = f"F{func_num}"
            print(f"\n正在运行 {func_name} (D={dim})，独立运行10次...")
            all_runs_conv = []
            all_final_vals = []

            for run in range(num_runs):
                final_val, conv = run_basic_pso(func_num, dim, run, max_iter, pop_size)
                all_runs_conv.append(conv)
                all_final_vals.append(final_val)
                print(f"  第 {run + 1} 次运行 | 最终适应度: {final_val:.6e}")

            # 保存当前函数的10次结果
            final_results[dim][func_name] = all_final_vals
            convergence_data[dim][func_name] = all_runs_conv

    # 2. 保存收敛曲线数据（每次运行的迭代过程）
    excel_conv = pd.ExcelWriter(f"{result_dir}/convergence_curves/basic_pso_aligned_convergence.xlsx", engine="openpyxl")
    for dim in dims:
        for func_num in funcs:
            func_name = f"F{func_num}"
            conv_list = convergence_data[dim][func_name]

            # 对齐长度
            min_len = min(len(c) for c in conv_list)
            aligned = [c[:min_len] for c in conv_list]

            df = pd.DataFrame({
                "Iteration": range(min_len),
                **{f"Run_{i + 1}": run for i, run in enumerate(aligned)},
                "Mean": np.mean(aligned, axis=0),
                "Std": np.std(aligned, axis=0)
            })
            df.to_excel(excel_conv, sheet_name=f"{func_name}_D{dim}", index=False)
    excel_conv.close()

    # 3. 统计10次运行结果：均值、标准差、最优、最差
    stats_rows = []
    for dim in dims:
        for func_num in funcs:
            func_name = f"F{func_num}"
            vals = final_results[dim][func_name]

            mean_val = np.mean(vals)
            std_val = np.std(vals)
            best_val = np.min(vals)
            worst_val = np.max(vals)

            stats_rows.append({
                "Dimension": dim,
                "Function": func_name,
                "Mean": mean_val,
                "Std": std_val,
                "Best": best_val,
                "Worst": worst_val,
                "Runs": num_runs,
                "Iterations": max_iter
            })
            print(f"\n{func_name} D{dim} 10次运行统计：")
            print(f"  平均值: {mean_val:.6e}")
            print(f"  标准差: {std_val:.6e}")
            print(f"  最优值: {best_val:.6e}")
            print(f"  最差值: {worst_val:.6e}")

    # 4. 保存统计结果到总表
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_excel(f"{result_dir}/basic_pso_aligned_final_statistics.xlsx", index=False)

    print(f"\n✅ 所有实验完成！结果保存在目录: {result_dir}")
    print(f"   - 收敛曲线: {result_dir}/convergence_curves/")
    print(f"   - 最终统计: {result_dir}/basic_pso_aligned_final_statistics.xlsx")


if __name__ == "__main__":
    main()
