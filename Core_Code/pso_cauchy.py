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


def apply_llm_population_operation(X_llm, gbest, rng, lb, ub, t, max_iter):
    """
    Placeholder for the second population's large-model operation.

    The concrete LLM-based update strategy will be added later. For now this
    function keeps the second population unchanged while preserving the two
    population structure.
    """
    return np.clip(X_llm, lb, ub)


def run_pso_cauchy(func_num, dim, run_idx, max_iter=100, pop_size=100):
    """
    标准PSO + 全局最优柯西变异
    """
    from cec2022 import cec2022_func
    CEC = cec2022_func(func_num=func_num)
    lb, ub = -100, 100
    base_seed = 20260305
    seed = base_seed + func_num * 100000 + dim * 1000 + run_idx
    rng = np.random.default_rng(seed)

    if pop_size % 2 != 0:
        raise ValueError("pop_size must be even so the two populations have the same size.")
    sub_pop_size = pop_size // 2

    # 初始化
    X0 = initialize_population(dim, pop_size, lb, ub, rng)
    X_pso = X0[:, :sub_pop_size].copy()
    V_pso = np.zeros((dim, sub_pop_size))
    pbest_pso = X_pso.copy()

    X_llm = X0[:, sub_pop_size:].copy()
    pbest_llm = X_llm.copy()

    with contextlib.redirect_stdout(io.StringIO()):
        pbest_val_pso = CEC.values(X_pso).ObjFunc.flatten()
        pbest_val_llm = CEC.values(X_llm).ObjFunc.flatten()

    pso_best_idx = np.argmin(pbest_val_pso)
    llm_best_idx = np.argmin(pbest_val_llm)
    if pbest_val_pso[pso_best_idx] <= pbest_val_llm[llm_best_idx]:
        gbest = pbest_pso[:, pso_best_idx].copy()
        gbest_val = pbest_val_pso[pso_best_idx]
    else:
        gbest = pbest_llm[:, llm_best_idx].copy()
        gbest_val = pbest_val_llm[llm_best_idx]
    convergence = [gbest_val]

    # 主循环
    for t in range(max_iter):
        # --- 标准PSO速度更新 ---
        r1 = rng.random((dim, sub_pop_size))
        r2 = rng.random((dim, sub_pop_size))
        V_pso = 0.5 * V_pso + 1.5 * r1 * (pbest_pso - X_pso) + 1.5 * r2 * (gbest.reshape(-1, 1) - X_pso)
        X_pso = np.clip(X_pso + V_pso, lb, ub)

        # --- LLM population operation placeholder ---
        X_llm = apply_llm_population_operation(X_llm, gbest, rng, lb, ub, t, max_iter)

        # 评估
        with contextlib.redirect_stdout(io.StringIO()):
            fitness_pso = CEC.values(X_pso).ObjFunc.flatten()
            fitness_llm = CEC.values(X_llm).ObjFunc.flatten()

        # 更新pbest
        update_pso = fitness_pso < pbest_val_pso
        pbest_pso[:, update_pso] = X_pso[:, update_pso]
        pbest_val_pso[update_pso] = fitness_pso[update_pso]

        update_llm = fitness_llm < pbest_val_llm
        pbest_llm[:, update_llm] = X_llm[:, update_llm]
        pbest_val_llm[update_llm] = fitness_llm[update_llm]

        # 更新gbest
        pso_min_idx = np.argmin(pbest_val_pso)
        if pbest_val_pso[pso_min_idx] < gbest_val:
            gbest = pbest_pso[:, pso_min_idx].copy()
            gbest_val = pbest_val_pso[pso_min_idx]

        llm_min_idx = np.argmin(pbest_val_llm)
        if pbest_val_llm[llm_min_idx] < gbest_val:
            gbest = pbest_llm[:, llm_min_idx].copy()
            gbest_val = pbest_val_llm[llm_min_idx]

        # --- 柯西变异  ---
        # 步长随迭代从大变小
        sigma = max(2.0, 0.1 * (ub - lb) * (1 - t / max_iter))   # 下限 = 2.0
        cauchy_noise = rng.standard_cauchy(dim) * sigma
        mutated = gbest + cauchy_noise
        mutated = np.clip(mutated, lb, ub)

        with contextlib.redirect_stdout(io.StringIO()):
            mutated_fit = CEC.values(mutated.reshape(-1, 1)).ObjFunc[0]

        if mutated_fit < gbest_val:
            gbest = mutated
            gbest_val = mutated_fit
            # 变异的点可直接作为新的gbest，但pbest中可能没有对应个体，保留即可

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
    result_dir = "results/pso_cauchy"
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
                final_val, conv = run_pso_cauchy(func_num, dim, run, max_iter, pop_size)
                all_runs_conv.append(conv)
                all_final_vals.append(final_val)
                print(f"  第 {run + 1} 次运行 | 最终适应度: {final_val:.6e}")

            # 保存当前函数的10次结果
            final_results[dim][func_name] = all_final_vals
            convergence_data[dim][func_name] = all_runs_conv

    # 2. 保存收敛曲线数据（每次运行的迭代过程）
    excel_conv = pd.ExcelWriter(f"{result_dir}/convergence_curves/pso_cauchy_aligned_convergence.xlsx", engine="openpyxl")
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
    stats_df.to_excel(f"{result_dir}/pso_cauchy_aligned_final_statistics.xlsx", index=False)

    print(f"\n✅ 所有实验完成！结果保存在目录: {result_dir}")
    print(f"   - 收敛曲线: {result_dir}/convergence_curves/")
    print(f"   - 最终统计: {result_dir}/pso_cauchy_aligned_final_statistics.xlsx")


if __name__ == "__main__":
    main()
