import contextlib
from datetime import datetime
import io
import json
import os

import numpy as np
import pandas as pd
from cec2022 import cec2022_func

LLM_STRATEGY_DEFINITIONS = {
    "A1": "Migrate population-1 elite to weak particles in population 2.",
    "A2": "Guide population 2 with population-1 elite through one-step velocity terms.",
    "A3": "Let population 2 learn from top-k pbest history in population 1.",
    "A4": "Repulse population 2 away from population 1 to restore search difference.",
    "A5": "Bridge search between the two elites and inject the candidate into population 2.",
}
LLM_SELECTION_GUIDANCE = [
    "If both sub-swarms have low diversity and their centers are close, prefer A4.",
    "If the two elite particles are far apart and both have competitive fitness, prefer A5.",
    "Use A1 when swarm1 has found a clearly better best solution than swarm2, especially if swarm2 is stagnant.",
    "Avoid A1 when swarm1 is not clearly better or both swarms are already concentrated in the same region.",
    "For fixed-interval calls without a severe warning signal, prefer A3 rather than a stronger intervention.",
    "Prefer A3 for safe information exchange when the current PSO search is still making progress.",
    "Use A2 only when swarm2 has a clearly reliable elite and the two elite particles are not too far apart.",
    "Prefer the strategy whose mechanism best matches the trigger reasons.",
    "Consider strategy_usage: avoid overusing A4/A5 and keep A1 available when a1_candidate_info is true.",
]

LLM_MODEL = "gpt-4.1-mini"
LLM_LOG_PATH = os.path.join("results", "llm_dso_gpt", "llm_strategy_calls.jsonl")
OPTIMIZATION_MODE = "min"
ENABLE_LLM = False
USE_RANDOM_STRATEGY_WHEN_DISABLED = False


# ---------------------------------------------------------------------------
# General utilities
# ---------------------------------------------------------------------------


def clip_to_bounds(x, lb, ub):
    """Clip a vector or population matrix to scalar or per-dimension bounds."""
    return np.clip(x, lb, ub)


def is_better(new_fit, old_fit, minimize=True):
    """Return elementwise whether new_fit is better than old_fit."""
    if minimize:
        return np.asarray(new_fit) < np.asarray(old_fit)
    return np.asarray(new_fit) > np.asarray(old_fit)


def better(a, b):
    """Compatibility wrapper for the current optimization mode."""
    return is_better(a, b, minimize=(OPTIMIZATION_MODE == "min"))


def worse(a, b):
    """Return elementwise whether a is worse than b."""
    return better(b, a)


def best_index(values):
    """Return the best index under the current optimization mode."""
    return int(np.argmin(values)) if OPTIMIZATION_MODE == "min" else int(np.argmax(values))


def worst_index(values):
    """Return the worst index under the current optimization mode."""
    return int(np.argmax(values)) if OPTIMIZATION_MODE == "min" else int(np.argmin(values))


def top_indices(values, k):
    """Return the k best indices under the current optimization mode."""
    order = np.argsort(values)
    if OPTIMIZATION_MODE == "max":
        order = order[::-1]
    return order[:k]


def worst_indices(values, k):
    """Return the k worst indices under the current optimization mode."""
    order = np.argsort(values)
    return order[-k:] if OPTIMIZATION_MODE == "min" else order[:k]


def compute_diversity(population):
    """Compute mean Euclidean distance from particles to the population center.

    The expected shape is (num_particles, dim).
    """
    center = np.mean(population, axis=0)
    return float(np.mean(np.linalg.norm(population - center, axis=1)))


def calculate_population_diversity(population):
    """Backward-compatible alias for compute_diversity."""
    return compute_diversity(population)


def compute_population_stats(population, fitness):
    """Return best/mean/std fitness and diversity for one population."""
    return {
        "best_fitness": float(fitness[best_index(fitness)]),
        "mean_fitness": float(np.mean(fitness)),
        "std_fitness": float(np.std(fitness)),
        "diversity": compute_diversity(population.T),
    }


def evaluate_candidates(objective_func, x):
    """Evaluate candidates while suppressing noisy benchmark output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return objective_func.values(x).ObjFunc.flatten()


def initialize_population(dim, pop_size, lb, ub, rng):
    """Create the shared initial population used for fair algorithm comparison."""
    return rng.uniform(lb, ub, size=(dim, pop_size))


def clamp_velocity(v, lb, ub, velocity_limit=None):
    """Clamp velocity using a configured limit or 20 percent of the search range."""
    limit = 0.2 * (np.asarray(ub) - np.asarray(lb)) if velocity_limit is None else velocity_limit
    return np.clip(v, -limit, limit)


def update_pbest(x, fitness, pbest, pbest_fit):
    """Update personal best positions and fitness values in place."""
    improved = better(fitness, pbest_fit)
    pbest[:, improved] = x[:, improved]
    pbest_fit[improved] = fitness[improved]
    return pbest, pbest_fit


def update_gbest(gbest, gbest_fit, candidates, candidate_fitness):
    """Update global best from a candidate population or a single candidate."""
    candidate_fitness = np.asarray(candidate_fitness).flatten()
    idx = best_index(candidate_fitness)
    if better(candidate_fitness[idx], gbest_fit):
        if candidates.ndim == 1:
            return candidates.copy(), candidate_fitness[idx]
        return candidates[:, idx].copy(), candidate_fitness[idx]
    return gbest, gbest_fit


def update_stagnation_counter(prev_best, current_best, stagnation_counter, epsilon):
    """Update stagnation count and report whether the best value changed meaningfully."""
    improved = abs(prev_best - current_best) >= epsilon
    return (0 if improved else stagnation_counter + 1), improved


def compute_recent_improvement(history, recent_window):
    """Compute absolute best-fitness change over the latest history window."""
    if len(history) <= 1:
        return float("inf")
    window = min(recent_window, len(history) - 1)
    return float(abs(history[-window - 1] - history[-1]))


def compute_recent_relative_improvement(history, recent_window):
    """Compute scale-normalized recent gbest improvement for PSO progress protection."""
    if len(history) <= 1:
        return float("inf")
    window = min(recent_window, len(history) - 1)
    previous = float(history[-window - 1])
    current = float(history[-1])
    return float(abs(previous - current) / (abs(previous) + 1.0))


def should_trigger_llm(
    stagnation_counter,
    stagnation_threshold,
    diversity_pso,
    diversity_llm,
    theta_div,
    center_distance,
    theta_center,
    history,
    recent_window,
    recent_improvement_epsilon,
    enable_multi_trigger=True,
):
    """Decide whether the LLM should be triggered and record trigger reasons."""
    reasons = []
    if stagnation_counter >= stagnation_threshold:
        reasons.append("stagnation")

    both_low_diversity = diversity_pso < theta_div and diversity_llm < theta_div
    if enable_multi_trigger and both_low_diversity:
        reasons.append("low_diversity")

    if enable_multi_trigger and both_low_diversity and center_distance < theta_center:
        reasons.append("low_diversity_close_centers")

    recent_improvement = compute_recent_improvement(history, recent_window)
    if enable_multi_trigger and recent_improvement < recent_improvement_epsilon:
        reasons.append("low_recent_improvement")

    metrics = {
        "diversity_pso": float(diversity_pso),
        "diversity_llm": float(diversity_llm),
        "theta_div": float(theta_div),
        "center_distance": float(center_distance),
        "theta_center": float(theta_center),
        "recent_improvement": float(recent_improvement),
        "recent_improvement_epsilon": float(recent_improvement_epsilon),
    }
    return bool(reasons), reasons, metrics


def update_log(
    logs,
    t,
    gbest_fit,
    cauchy_success,
    llm_triggered,
    strategy,
    gbest_before_llm,
    gbest_after_llm,
    stagnation_counter,
    total_llm_calls,
    trigger_reasons=None,
    trigger_metrics=None,
    llm_accepted=None,
    llm_reverted=None,
    llm_cooldown_counter=0,
):
    """Append one per-iteration experiment log row."""
    logs.append({
        "iteration": t,
        "gbest_fitness": float(gbest_fit),
        "cauchy_success": bool(cauchy_success),
        "llm_triggered": bool(llm_triggered),
        "strategy": strategy,
        "gbest_before_llm": float(gbest_before_llm),
        "gbest_after_llm": float(gbest_after_llm),
        "stagnation_counter": int(stagnation_counter),
        "total_llm_calls_so_far": int(total_llm_calls),
        "trigger_reasons": "|".join(trigger_reasons or []),
        "llm_accepted": llm_accepted,
        "llm_reverted": llm_reverted,
        "llm_cooldown_counter": int(llm_cooldown_counter),
    })
    if trigger_metrics:
        logs[-1].update(trigger_metrics)


# ---------------------------------------------------------------------------
# Optimizer steps
# ---------------------------------------------------------------------------


def pso_update(x, v, pbest, gbest, w, c1, c2, lb, ub, rng, extra_terms=None, velocity_limit=None):
    """Run one PSO velocity and position update."""
    r1 = rng.random(x.shape)
    r2 = rng.random(x.shape)
    v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest.reshape(-1, 1) - x)
    if extra_terms is not None:
        if isinstance(extra_terms, (list, tuple)):
            for term in extra_terms:
                v += term
        else:
            v += extra_terms
    v = clamp_velocity(v, lb, ub, velocity_limit)
    x = clip_to_bounds(x + v, lb, ub)
    return x, v


def apply_llm_population_operation(x_llm, v_llm, gbest, rng, lb, ub, t, max_iter):
    """Apply one-step interaction velocity to population 2 and clear it."""
    x_llm = clip_to_bounds(x_llm + v_llm, lb, ub)
    v_llm[:, :] = 0.0
    return x_llm, v_llm


def apply_cauchy_mutation(gbest, gbest_fit, t, max_iter, lb, ub, dim, objective_func, rng):
    """Try the existing Cauchy mutation and keep it only if it improves gbest."""
    sigma = np.maximum(2.0, 0.1 * (np.asarray(ub) - np.asarray(lb)) * (1 - t / max_iter))
    cauchy_noise = rng.standard_cauchy(dim) * sigma
    mutated = clip_to_bounds(gbest + cauchy_noise, lb, ub)
    mutated_fit = evaluate_candidates(objective_func, mutated.reshape(-1, 1))[0]
    if better(mutated_fit, gbest_fit):
        return mutated, mutated_fit, True
    return gbest, gbest_fit, False


# ---------------------------------------------------------------------------
# LLM prompt, strategy selection, and logs
# ---------------------------------------------------------------------------


def build_llm_prompt(
    t,
    max_iter,
    gbest_fit,
    history,
    swarm1_stats,
    swarm2_stats,
    g1_best,
    g2_best,
    stagnation_counter,
    cauchy_success,
    strategies_description,
    trigger_info=None,
    strategy_counts=None,
    strategy_recent_success=None,
):
    """Build the structured JSON prompt used only for strategy selection."""
    prompt_data = {
        "task": "Select exactly one strategy for a dual-population optimizer.",
        "iteration": {"current_t": int(t), "max_iter": int(max_iter)},
        "current_gbest_fitness": float(gbest_fit),
        "recent_best_fitness_history": [float(v) for v in history],
        "population_1": {"role": "PSO + Cauchy mutation population", **swarm1_stats},
        "population_2": {"role": "LLM-operated population", **swarm2_stats},
        "distance_between_population_best_particles": float(np.linalg.norm(g1_best - g2_best)),
        "stagnation_counter": int(stagnation_counter),
        "trigger_info": trigger_info or {},
        "strategy_usage": strategy_counts or {},
        "strategy_recent_success": strategy_recent_success or {},
        "cauchy_mutation_recently_improved_gbest": bool(cauchy_success),
        "candidate_strategies": strategies_description,
        "strategy_selection_guidance": LLM_SELECTION_GUIDANCE,
        "output_rules": [
            "Return JSON only.",
            "The JSON must contain only strategy and reason.",
            "The strategy must be one of A1, A2, A3, A4, A5.",
            "Do not output particle coordinates.",
            "Do not output new candidate solutions.",
            "Do not overuse A1; select it only when swarm2 best is clearly better than swarm1 best.",
            "Consider strategy_usage and prefer underused strategies when their mechanism matches the trigger.",
        ],
        "required_output_example": {"strategy": "A2", "reason": "..."},
    }
    return json.dumps(prompt_data, ensure_ascii=False, indent=2)


def build_llm_strategy_prompt(
    t,
    max_iter,
    gbest_val,
    best_fitness_history,
    fitness_pso,
    fitness_llm,
    x_pso,
    x_llm,
    stagnation_counter,
    cauchy_improved,
    trigger_info=None,
    strategy_counts=None,
    strategy_recent_success=None,
):
    """Backward-compatible wrapper around build_llm_prompt."""
    g1_best = x_pso[:, best_index(fitness_pso)]
    g2_best = x_llm[:, best_index(fitness_llm)]
    return build_llm_prompt(
        t,
        max_iter,
        gbest_val,
        best_fitness_history,
        compute_population_stats(x_pso, fitness_pso),
        compute_population_stats(x_llm, fitness_llm),
        g1_best,
        g2_best,
        stagnation_counter,
        cauchy_improved,
        LLM_STRATEGY_DEFINITIONS,
        trigger_info=trigger_info,
        strategy_counts=strategy_counts,
        strategy_recent_success=strategy_recent_success,
    )


def _extract_prompt_metadata(prompt):
    """Read iteration and current gbest fitness from a structured prompt."""
    try:
        data = json.loads(prompt)
        return data.get("iteration", {}).get("current_t"), data.get("current_gbest_fitness")
    except json.JSONDecodeError:
        return None, None


def _write_llm_call_log(prompt, raw_response, strategy, reason):
    """Append one LLM strategy-selection record to the JSONL log file."""
    iteration, gbest_fitness = _extract_prompt_metadata(prompt)
    log_dir = os.path.dirname(LLM_LOG_PATH)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "iteration": iteration,
        "gbest_fitness": gbest_fitness,
        "prompt": prompt,
        "raw_response": raw_response,
        "strategy": strategy,
        "reason": reason,
    }
    with open(LLM_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _call_openai_for_strategy(prompt):
    """Call OpenAI if configured; return None when no API key is available."""
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        client = OpenAI(
            api_key=api_key,
            base_url="https://api.openai.com/v1",
        )
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": "Return JSON only. Do not output particle coordinates."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
        )
        return response.choices[0].message.content
    except Exception as exc:
        return json.dumps({"strategy": None, "reason": f"OpenAI call failed: {exc}"})


def select_strategy_with_llm(
    prompt,
    available_strategies,
    fallback_strategy,
    enable_llm=None,
    rng=None,
    random_strategy=None,
):
    """Select a strategy from an LLM JSON response, with safe fallback behavior."""
    if enable_llm is None:
        enable_llm = ENABLE_LLM
    if random_strategy is None:
        random_strategy = USE_RANDOM_STRATEGY_WHEN_DISABLED
    fallback_strategy = fallback_strategy if fallback_strategy in available_strategies else available_strategies[0]

    if not enable_llm:
        strategy = fallback_strategy
        if random_strategy and rng is not None:
            strategy = str(rng.choice(available_strategies))
        raw_response = json.dumps({"strategy": strategy, "reason": "Mock mode: enable_llm=False."})
    else:
        raw_response = _call_openai_for_strategy(prompt)
        if raw_response is None:
            raw_response = json.dumps({
                "strategy": fallback_strategy,
                "reason": "enable_llm=True but OPENAI_API_KEY is missing; fallback strategy used.",
            })

    try:
        parsed = json.loads(raw_response)
        strategy = parsed.get("strategy", fallback_strategy)
        reason = parsed.get("reason", "")
        if strategy not in available_strategies:
            strategy = fallback_strategy
            reason = f"Invalid strategy in LLM response; fallback strategy used. Original reason: {reason}"
    except json.JSONDecodeError:
        strategy = fallback_strategy
        reason = "LLM response was not valid JSON; fallback strategy used."

    _write_llm_call_log(prompt, raw_response, strategy, reason)
    return {"strategy": strategy, "reason": reason, "raw_response": raw_response}


def choose_underused_strategy(candidates, strategy_counts):
    """Choose the least-used candidate strategy with deterministic tie breaking."""
    return min(candidates, key=lambda name: (strategy_counts.get(name, 0), name))


def is_strategy_available(strategy, t, last_strategy_iter, strategy_cooldown):
    """Return whether a strategy has passed its cooldown at iteration t."""
    return (t - last_strategy_iter.get(strategy, -10**9)) >= strategy_cooldown.get(strategy, 0)


def filter_available_strategies(candidates, t, last_strategy_iter, strategy_cooldown):
    """Keep only candidates whose cooldown has expired; fall back to the original list if all are cooling."""
    available = [
        name for name in candidates
        if is_strategy_available(name, t, last_strategy_iter, strategy_cooldown)
    ]
    return available or list(candidates)


def get_a1_candidate_info(state, params):
    """Evaluate whether population 1 is clearly good enough to guide population 2 with A1/A2."""
    g1_fit = state["pbest_fit_pso"][best_index(state["pbest_fit_pso"])]
    g2_fit = state["pbest_fit_llm"][best_index(state["pbest_fit_llm"])]
    abs_gap = float(g2_fit - g1_fit) if OPTIMIZATION_MODE == "min" else float(g1_fit - g2_fit)
    ratio = float(g1_fit / (abs(g2_fit) + 1e-12)) if OPTIMIZATION_MODE == "min" else float(g2_fit / (abs(g1_fit) + 1e-12))
    is_candidate = bool(
        better(g1_fit, g2_fit)
        and (
            abs_gap > params.get("a1_abs_margin", 1e-8)
            or ratio < params.get("a1_ratio", 0.98)
        )
    )
    return {
        "a1_candidate": is_candidate,
        "swarm1_best": float(g1_fit),
        "swarm2_best": float(g2_fit),
        "swarm2_minus_swarm1_gap_for_minimization": abs_gap,
        "swarm1_to_swarm2_ratio_for_minimization": ratio,
    }


def choose_contextual_strategy(candidates, counts, params, t, last_strategy_iter):
    """Choose the least-used available strategy from context-matched candidates."""
    candidates = filter_available_strategies(
        candidates,
        t,
        last_strategy_iter,
        params.get("strategy_cooldown", {}),
    )
    return choose_underused_strategy(candidates, counts)


def rebalance_strategy_selection(strategy, state, params, trigger_info, strategy_counts, last_strategy_iter, t):
    """Apply cooldown and soft usage quotas without ignoring optimization context."""
    if not params.get("enable_strategy_rebalance", True):
        return strategy, "not_applied"

    counts = {name: strategy_counts.get(name, 0) for name in LLM_STRATEGY_DEFINITIONS}
    total_count = max(1, sum(counts.values()))
    avg_count = sum(counts.values()) / max(1, len(counts))
    overused = counts.get(strategy, 0) > avg_count + params.get("strategy_balance_margin", 1)
    strategy_ratio = counts.get(strategy, 0) / total_count
    reasons = set((trigger_info or {}).get("trigger_reasons", []))
    g1_best = state["pbest_pso"][:, best_index(state["pbest_fit_pso"])]
    g2_best = state["pbest_llm"][:, best_index(state["pbest_fit_llm"])]
    elite_distance = float(np.linalg.norm(g1_best - g2_best))
    center_close = (trigger_info or {}).get("center_distance", float("inf")) < params["theta_center"]
    low_diversity = "low_diversity" in reasons or "low_diversity_close_centers" in reasons
    a1_info = get_a1_candidate_info(state, params)
    a1_candidate = a1_info["a1_candidate"]
    a1_ratio_now = counts["A1"] / total_count
    max_ratios = params.get("strategy_max_ratio", {})
    min_ratios = params.get("strategy_min_ratio", {})
    fixed_only = bool(reasons) and all(reason.startswith("fixed_interval") for reason in reasons)
    a2_allowed = (
        a1_candidate
        and elite_distance <= params.get("a2_elite_distance_threshold", params["theta_center"] * 4.0)
    )
    selected_available = is_strategy_available(
        strategy,
        t,
        last_strategy_iter,
        params.get("strategy_cooldown", {}),
    )

    if (trigger_info or {}).get("pso_still_progressing", False):
        return choose_contextual_strategy(["A3"], counts, params, t, last_strategy_iter), f"pso_progress_safe_A3_from_{strategy}"

    if fixed_only:
        return choose_contextual_strategy(["A3"], counts, params, t, last_strategy_iter), f"fixed_interval_safe_A3_from_{strategy}"

    if strategy == "A2" and not a2_allowed:
        return choose_contextual_strategy(["A3", "A5"], counts, params, t, last_strategy_iter), "a2_blocked_unreliable_cross_global_best"

    if not selected_available:
        if low_diversity and center_close:
            candidates = ["A4", "A3"]
        elif a1_candidate and a1_ratio_now < params.get("a1_max_ratio", 0.30):
            candidates = ["A1", "A2", "A3"] if a2_allowed else ["A1", "A3"]
        elif "stagnation" in reasons or "low_recent_improvement" in reasons:
            candidates = ["A2", "A3", "A5"] if a2_allowed else ["A3", "A5"]
        elif elite_distance > params.get("elite_far_threshold", 0.5 * float(np.mean(np.asarray(params["ub"]) - np.asarray(params["lb"])))):
            candidates = ["A5", "A3"]
        else:
            candidates = ["A3", "A4", "A5"]
        return choose_contextual_strategy(candidates, counts, params, t, last_strategy_iter), f"cooldown_from_{strategy}"

    if strategy_ratio >= max_ratios.get(strategy, 1.0):
        candidates = ["A2", "A3"]
        if not a2_allowed and "A2" in candidates:
            candidates.remove("A2")
        if a1_candidate and a1_ratio_now < params.get("a1_max_ratio", 0.30):
            candidates.append("A1")
        if low_diversity and center_close:
            candidates.append("A4")
        return choose_contextual_strategy(candidates, counts, params, t, last_strategy_iter), f"max_ratio_from_{strategy}"

    a1_available = is_strategy_available("A1", t, last_strategy_iter, params.get("strategy_cooldown", {}))
    if (
        a1_candidate
        and a1_available
        and a1_ratio_now < min_ratios.get("A1", params.get("a1_min_ratio", 0.10))
        and total_count >= params.get("a1_min_calls_before_quota", 5)
    ):
        return "A1", f"a1_soft_quota_from_{strategy}"

    if strategy == "A1" and a1_candidate and a1_ratio_now <= params.get("a1_max_ratio", 0.30):
        return strategy, "keep_a1_swarm2_clearly_better"

    overused_a4_a5 = strategy in ("A4", "A5") and counts[strategy] > avg_count + params.get("strategy_balance_margin", 1)
    exploratory_a1_allowed = (
        params.get("allow_exploratory_a1", True)
        and a1_ratio_now < params.get("a1_explore_ratio", 0.05)
        and total_count >= params.get("a1_min_calls_before_quota", 5)
        and strategy in ("A4", "A5")
        and overused_a4_a5
        and a1_available
    )
    if exploratory_a1_allowed:
        return "A1", f"exploratory_a1_from_overused_{strategy}"

    if overused_a4_a5:
        candidates = ["A1", "A2", "A3"] if a1_candidate and a2_allowed else ["A1", "A3"] if a1_candidate else ["A3"]
        return choose_contextual_strategy(candidates, counts, params, t, last_strategy_iter), f"reduce_overused_{strategy}"

    if not overused:
        return strategy, "not_overused"

    if low_diversity and center_close:
        candidates = ["A4"]
    elif elite_distance > params.get("elite_far_threshold", 0.5 * float(np.mean(np.asarray(params["ub"]) - np.asarray(params["lb"])))):
        candidates = ["A5"]
    elif "stagnation" in reasons or "low_recent_improvement" in reasons:
        candidates = ["A2", "A3", "A5"] if a2_allowed else ["A3", "A5"]
    elif a1_candidate:
        candidates = ["A1", "A2", "A3"] if a2_allowed else ["A1", "A3"]
    else:
        candidates = ["A3", "A4", "A5"]

    if strategy in candidates and counts[strategy] <= min(counts[c] for c in candidates) + params.get("strategy_balance_margin", 1):
        return strategy, "kept_contextually_reasonable"
    return choose_contextual_strategy(candidates, counts, params, t, last_strategy_iter), f"rebalanced_from_{strategy}"


# ---------------------------------------------------------------------------
# Interaction strategies
# ---------------------------------------------------------------------------


def apply_strategy_A1_elite_migration(state, params, rng):
    """A1: migrate population-1 elite near the worst particles in population 2."""
    p1_best_idx = best_index(state["pbest_fit_pso"])
    p2_best_idx = best_index(state["pbest_fit_llm"])
    if not better(state["pbest_fit_pso"][p1_best_idx], state["pbest_fit_llm"][p2_best_idx]):
        return state

    x_llm = state["x_llm"]
    migration_count = params.get("migration_count")
    if migration_count is None:
        migration_count = max(1, int(0.1 * x_llm.shape[1]))
    migration_count = min(migration_count, x_llm.shape[1])

    idx = worst_indices(state["fitness_llm"], migration_count)
    g1_best = state["pbest_pso"][:, p1_best_idx]
    migrated = clip_to_bounds(
        g1_best.reshape(-1, 1) + params["eta"] * rng.normal(size=(x_llm.shape[0], migration_count)),
        params["lb"],
        params["ub"],
    )

    state["x_llm"][:, idx] = migrated
    state["v_llm"][:, idx] = 0.0
    migrated_fit = evaluate_candidates(params["objective_func"], migrated)
    state["fitness_llm"][idx] = migrated_fit
    state["pbest_llm"], state["pbest_fit_llm"] = update_pbest(
        state["x_llm"], state["fitness_llm"], state["pbest_llm"], state["pbest_fit_llm"]
    )
    state["gbest"], state["gbest_fit"] = update_gbest(state["gbest"], state["gbest_fit"], migrated, migrated_fit)
    return state


def apply_strategy_A2_cross_global_guidance(state, params, rng):
    """A2: add one-step population-1 elite guidance to population 2 only."""
    g1 = state["pbest_pso"][:, best_index(state["pbest_fit_pso"])]
    c3 = params["c3"]
    state["v_llm"] += c3 * rng.random(state["x_llm"].shape) * (g1.reshape(-1, 1) - state["x_llm"])
    state["v_llm"] = clamp_velocity(state["v_llm"], params["lb"], params["ub"], params.get("velocity_limit"))
    return state


def apply_strategy_A3_cross_pbest_learning(state, params, rng):
    """A3: let population 2 learn from top-k pbest samples from population 1."""
    x_llm = state["x_llm"]
    top_k = params["top_k"]
    if top_k is None:
        top_k = max(1, int(0.2 * state["pbest_pso"].shape[1]))
    top_k = min(top_k, state["pbest_pso"].shape[1])
    learn_count = min(params.get("learn_count", max(1, int(0.5 * x_llm.shape[1]))), x_llm.shape[1])

    particle_idx = rng.choice(x_llm.shape[1], size=learn_count, replace=False)
    elite_idx = top_indices(state["pbest_fit_pso"], top_k)
    sampled_elites = rng.choice(elite_idx, size=learn_count, replace=True)
    elite_targets = state["pbest_pso"][:, sampled_elites]
    mask = rng.random(elite_targets.shape) < params["mu"]
    targets = np.where(mask, elite_targets, state["pbest_llm"][:, particle_idx])
    state["v_llm"][:, particle_idx] += params["c4"] * rng.random(targets.shape) * (targets - x_llm[:, particle_idx])
    state["v_llm"] = clamp_velocity(state["v_llm"], params["lb"], params["ub"], params.get("velocity_limit"))
    return state


def apply_strategy_A4_repulsion_exploration(state, params, rng):
    """A4: add one-step repulsive velocity terms to population 2 away from population 1."""
    center1 = np.mean(state["x_pso"], axis=1, keepdims=True)
    delta = params["delta"]

    repulse2 = state["x_llm"] - center1
    repulse2 /= np.linalg.norm(repulse2, axis=0, keepdims=True) + delta

    state["v_llm"] += params["c5"] * rng.random(state["x_llm"].shape) * repulse2
    state["v_llm"] = clamp_velocity(state["v_llm"], params["lb"], params["ub"], params.get("velocity_limit"))
    return state


def apply_strategy_A5_elite_bridge_search(state, params, rng):
    """A5: evaluate a bridge candidate and inject it into population 2 if useful."""
    g1 = state["pbest_pso"][:, best_index(state["pbest_fit_pso"])]
    g2 = state["pbest_llm"][:, best_index(state["pbest_fit_llm"])]
    lam = rng.random()
    bridge = clip_to_bounds(
        lam * g1 + (1.0 - lam) * g2 + params["tau"] * rng.normal(size=g1.shape),
        params["lb"],
        params["ub"],
    )
    bridge_fit = evaluate_candidates(params["objective_func"], bridge.reshape(-1, 1))[0]
    state["gbest"], state["gbest_fit"] = update_gbest(state["gbest"], state["gbest_fit"], bridge, np.array([bridge_fit]))

    llm_worst = worst_index(state["fitness_llm"])
    state["x_llm"][:, llm_worst] = bridge
    state["v_llm"][:, llm_worst] = 0.0
    state["fitness_llm"][llm_worst] = bridge_fit
    state["pbest_llm"], state["pbest_fit_llm"] = update_pbest(
        state["x_llm"], state["fitness_llm"], state["pbest_llm"], state["pbest_fit_llm"]
    )
    return state


def apply_llm_interaction_strategy(strategy, state, params, rng):
    """Dispatch a validated strategy id to the matching interaction implementation."""
    handlers = {
        "A1": apply_strategy_A1_elite_migration,
        "A2": apply_strategy_A2_cross_global_guidance,
        "A3": apply_strategy_A3_cross_pbest_learning,
        "A4": apply_strategy_A4_repulsion_exploration,
        "A5": apply_strategy_A5_elite_bridge_search,
    }
    return handlers.get(strategy, lambda s, p, r: s)(state, params, rng)


# Backward-compatible strategy names used by the minimal tests and earlier code.
def _old_state_to_new(state):
    """Convert older uppercase-key strategy state into the refactored key names."""
    if "x_pso" in state:
        return state
    converted = {
        "x_pso": state["X_pso"],
        "x_llm": state["X_llm"],
        "v_pso": state["V_pso"],
        "v_llm": state["V_llm"],
        "pbest_pso": state["pbest_pso"],
        "pbest_llm": state["pbest_llm"],
        "pbest_fit_pso": state["pbest_val_pso"],
        "pbest_fit_llm": state["pbest_val_llm"],
        "fitness_pso": state["fitness_pso"],
        "fitness_llm": state["fitness_llm"],
        "gbest": state["gbest"],
        "gbest_fit": state["gbest_val"],
    }
    return converted


def _new_state_to_old(refactored, original):
    """Copy refactored state values back into an older uppercase-key state."""
    if "X_pso" not in original:
        return refactored
    original.update({
        "X_pso": refactored["x_pso"],
        "X_llm": refactored["x_llm"],
        "V_pso": refactored["v_pso"],
        "V_llm": refactored["v_llm"],
        "pbest_pso": refactored["pbest_pso"],
        "pbest_llm": refactored["pbest_llm"],
        "pbest_val_pso": refactored["pbest_fit_pso"],
        "pbest_val_llm": refactored["pbest_fit_llm"],
        "fitness_pso": refactored["fitness_pso"],
        "fitness_llm": refactored["fitness_llm"],
        "gbest": refactored["gbest"],
        "gbest_val": refactored["gbest_fit"],
    })
    return original


def _old_params_to_new(params):
    """Convert older strategy params into the refactored parameter keys."""
    if "objective_func" in params:
        return params
    converted = dict(params)
    converted["objective_func"] = params["CEC"]
    converted.setdefault("eta", 0.01 * (params["ub"] - params["lb"]))
    converted.setdefault("tau", 0.01 * (params["ub"] - params["lb"]))
    converted.setdefault("c3", 0.5)
    converted.setdefault("c4", 0.5)
    converted.setdefault("mu", 0.5)
    converted.setdefault("top_k", None)
    converted.setdefault("c5", 0.3)
    converted.setdefault("delta", 1e-12)
    return converted


def _compat_strategy_call(strategy, state, params):
    """Run a refactored strategy while preserving the caller's state key style."""
    old_style = "X_pso" in state
    ref_state = _old_state_to_new(state)
    ref_params = _old_params_to_new(params)
    updated = apply_llm_interaction_strategy(strategy, ref_state, ref_params, ref_params["rng"])
    return _new_state_to_old(updated, state) if old_style else updated


def apply_strategy_a1_elite_migration(state, params):
    """Backward-compatible A1 wrapper."""
    return _compat_strategy_call("A1", state, params)


def apply_strategy_a2_global_guidance(state, params):
    """Backward-compatible A2 wrapper."""
    return _compat_strategy_call("A2", state, params)


def apply_strategy_a3_pbest_learning(state, params):
    """Backward-compatible A3 wrapper."""
    return _compat_strategy_call("A3", state, params)


def apply_strategy_a4_repulsive_exploration(state, params):
    """Backward-compatible A4 wrapper."""
    return _compat_strategy_call("A4", state, params)


def apply_strategy_a5_bridge_search(state, params):
    """Backward-compatible A5 wrapper."""
    return _compat_strategy_call("A5", state, params)


def apply_interaction_strategy(strategy, state, params):
    """Backward-compatible strategy dispatcher."""
    return _compat_strategy_call(strategy, state, params)


def apply_dual_population_interaction(
    state,
    params,
    t,
    max_iter,
    history,
    stagnation_counter,
    cauchy_success,
    rng,
    trigger_info=None,
    strategy_counts=None,
    last_strategy_iter=None,
    strategy_recent_success=None,
):
    """Build the LLM prompt, select a strategy, apply it, and return strategy metadata."""
    g1_best = state["pbest_pso"][:, best_index(state["pbest_fit_pso"])]
    g2_best = state["pbest_llm"][:, best_index(state["pbest_fit_llm"])]
    prompt = build_llm_prompt(
        t,
        max_iter,
        state["gbest_fit"],
        history,
        compute_population_stats(state["x_pso"], state["fitness_pso"]),
        compute_population_stats(state["x_llm"], state["fitness_llm"]),
        g1_best,
        g2_best,
        stagnation_counter,
        cauchy_success,
        LLM_STRATEGY_DEFINITIONS,
        trigger_info=trigger_info,
        strategy_counts=strategy_counts,
        strategy_recent_success=strategy_recent_success,
    )
    decision = select_strategy_with_llm(
        prompt,
        list(LLM_STRATEGY_DEFINITIONS.keys()),
        params["fallback_strategy"],
        enable_llm=params["enable_llm"],
        rng=rng,
        random_strategy=params["random_strategy"],
    )
    strategy = decision["strategy"] if decision["strategy"] in LLM_STRATEGY_DEFINITIONS else params["fallback_strategy"]
    strategy, rebalance_reason = rebalance_strategy_selection(
        strategy,
        state,
        params,
        trigger_info,
        strategy_counts or {},
        last_strategy_iter or {},
        t,
    )
    decision["strategy"] = strategy
    decision["rebalance_reason"] = rebalance_reason
    state = apply_llm_interaction_strategy(strategy, state, params, rng)
    return state, strategy, decision


def select_llm_interaction_strategy(
    state,
    params,
    t,
    max_iter,
    history,
    stagnation_counter,
    cauchy_success,
    rng,
    trigger_info=None,
    strategy_counts=None,
    last_strategy_iter=None,
    strategy_recent_success=None,
):
    """Select and rebalance an LLM interaction strategy without mutating optimizer state."""
    g1_best = state["pbest_pso"][:, best_index(state["pbest_fit_pso"])]
    g2_best = state["pbest_llm"][:, best_index(state["pbest_fit_llm"])]
    prompt = build_llm_prompt(
        t,
        max_iter,
        state["gbest_fit"],
        history,
        compute_population_stats(state["x_pso"], state["fitness_pso"]),
        compute_population_stats(state["x_llm"], state["fitness_llm"]),
        g1_best,
        g2_best,
        stagnation_counter,
        cauchy_success,
        LLM_STRATEGY_DEFINITIONS,
        trigger_info=trigger_info,
        strategy_counts=strategy_counts,
        strategy_recent_success=strategy_recent_success,
    )
    decision = select_strategy_with_llm(
        prompt,
        list(LLM_STRATEGY_DEFINITIONS.keys()),
        params["fallback_strategy"],
        enable_llm=params["enable_llm"],
        rng=rng,
        random_strategy=params["random_strategy"],
    )
    strategy = decision["strategy"] if decision["strategy"] in LLM_STRATEGY_DEFINITIONS else params["fallback_strategy"]
    strategy, rebalance_reason = rebalance_strategy_selection(
        strategy,
        state,
        params,
        trigger_info,
        strategy_counts or {},
        last_strategy_iter or {},
        t,
    )
    decision["strategy"] = strategy
    decision["rebalance_reason"] = rebalance_reason
    return strategy, decision


# ---------------------------------------------------------------------------
# Experiment setup and main loop
# ---------------------------------------------------------------------------


def build_interaction_params(
    objective_func,
    lb,
    ub,
    epsilon,
    stagnation_threshold,
    eta,
    migration_count,
    c3,
    c4,
    mu,
    top_k,
    c5,
    delta,
    tau,
    velocity_limit,
    enable_llm,
    fallback_strategy,
    random_strategy,
    theta_div,
    theta_center,
    recent_window,
    recent_improvement_epsilon,
    enable_multi_trigger,
    enable_strategy_rebalance=True,
    strategy_balance_margin=1,
    a1_clear_margin=0.0,
    a1_abs_margin=1e-6,
    a1_ratio=0.95,
    a1_min_ratio=0.10,
    a1_max_ratio=0.30,
    a1_min_calls_before_quota=5,
    allow_exploratory_a1=True,
    a1_explore_ratio=0.05,
    elite_far_threshold=None,
    a2_elite_distance_threshold=None,
    llm_call_interval=0,
    llm_min_interval=5,
    llm_warmup=20,
    llm_reject_cooldown=5,
    llm_trial_steps=3,
    llm_accept_margin=1e-8,
    pso_progress_threshold=1e-4,
    strategy_cooldown=None,
    strategy_failure_threshold=None,
    strategy_failure_cooldown=None,
    strategy_min_ratio=None,
    strategy_max_ratio=None,
):
    """Collect interaction and optimizer constants into one parameter dict."""
    return {
        "objective_func": objective_func,
        "lb": lb,
        "ub": ub,
        "w": 0.5,
        "c1": 1.5,
        "c2": 1.5,
        "c3": c3,
        "c4": c4,
        "c5": c5,
        "eta": 0.01 * (np.asarray(ub) - np.asarray(lb)) if eta is None else eta,
        "tau": 0.01 * (np.asarray(ub) - np.asarray(lb)) if tau is None else tau,
        "mu": mu,
        "top_k": top_k,
        "delta": delta,
        "epsilon": epsilon,
        "stagnation_threshold": stagnation_threshold,
        "migration_count": migration_count,
        "velocity_limit": velocity_limit,
        "enable_llm": enable_llm,
        "fallback_strategy": fallback_strategy,
        "random_strategy": random_strategy,
        "theta_div": 0.01 * float(np.mean(np.asarray(ub) - np.asarray(lb))) if theta_div is None else theta_div,
        "theta_center": 0.05 * float(np.mean(np.asarray(ub) - np.asarray(lb))) if theta_center is None else theta_center,
        "recent_window": recent_window,
        "recent_improvement_epsilon": epsilon if recent_improvement_epsilon is None else recent_improvement_epsilon,
        "enable_multi_trigger": enable_multi_trigger,
        "enable_strategy_rebalance": enable_strategy_rebalance,
        "strategy_balance_margin": strategy_balance_margin,
        "a1_clear_margin": a1_clear_margin,
        "a1_abs_margin": a1_abs_margin,
        "a1_ratio": a1_ratio,
        "a1_min_ratio": a1_min_ratio,
        "a1_max_ratio": a1_max_ratio,
        "a1_min_calls_before_quota": a1_min_calls_before_quota,
        "allow_exploratory_a1": allow_exploratory_a1,
        "a1_explore_ratio": a1_explore_ratio,
        "elite_far_threshold": 0.5 * float(np.mean(np.asarray(ub) - np.asarray(lb))) if elite_far_threshold is None else elite_far_threshold,
        "a2_elite_distance_threshold": 0.2 * float(np.mean(np.asarray(ub) - np.asarray(lb))) if a2_elite_distance_threshold is None else a2_elite_distance_threshold,
        "llm_call_interval": llm_call_interval,
        "llm_min_interval": llm_min_interval,
        "llm_warmup": llm_warmup,
        "llm_reject_cooldown": llm_reject_cooldown,
        "llm_trial_steps": llm_trial_steps,
        "llm_accept_margin": llm_accept_margin,
        "pso_progress_threshold": pso_progress_threshold,
        "strategy_cooldown": strategy_cooldown or {"A1": 5, "A2": 10, "A3": 2, "A4": 10, "A5": 5},
        "strategy_failure_threshold": strategy_failure_threshold or {"A1": 3, "A2": 2, "A3": 4, "A4": 3, "A5": 3},
        "strategy_failure_cooldown": strategy_failure_cooldown or {"A1": 10, "A2": 15, "A3": 6, "A4": 15, "A5": 10},
        "strategy_min_ratio": strategy_min_ratio or {"A1": 0.08, "A2": 0.05, "A3": 0.30, "A4": 0.08, "A5": 0.12},
        "strategy_max_ratio": strategy_max_ratio or {"A1": 0.25, "A2": 0.20, "A3": 0.55, "A4": 0.22, "A5": 0.25},
    }


def initialize_state(dim, sub_pop_size, lb, ub, objective_func, rng, initial_population=None):
    """Initialize two equal-size populations and their personal/global bests."""
    if initial_population is None:
        initial_population = initialize_population(dim, sub_pop_size * 2, lb, ub, rng)
    x_pso = initial_population[:, :sub_pop_size].copy()
    x_llm = initial_population[:, sub_pop_size:sub_pop_size * 2].copy()
    state = {
        "x_pso": x_pso,
        "v_pso": np.zeros_like(x_pso),
        "pbest_pso": x_pso.copy(),
        "x_llm": x_llm,
        "v_llm": np.zeros_like(x_llm),
        "pbest_llm": x_llm.copy(),
    }
    state["pbest_fit_pso"] = evaluate_candidates(objective_func, x_pso)
    state["pbest_fit_llm"] = evaluate_candidates(objective_func, x_llm)
    state["fitness_pso"] = state["pbest_fit_pso"].copy()
    state["fitness_llm"] = state["pbest_fit_llm"].copy()

    pso_idx = best_index(state["pbest_fit_pso"])
    llm_idx = best_index(state["pbest_fit_llm"])
    if better(state["pbest_fit_pso"][pso_idx], state["pbest_fit_llm"][llm_idx]) or state["pbest_fit_pso"][pso_idx] == state["pbest_fit_llm"][llm_idx]:
        state["gbest"] = state["pbest_pso"][:, pso_idx].copy()
        state["gbest_fit"] = state["pbest_fit_pso"][pso_idx]
    else:
        state["gbest"] = state["pbest_llm"][:, llm_idx].copy()
        state["gbest_fit"] = state["pbest_fit_llm"][llm_idx]
    return state


def update_swarm_fitness_and_bests(state, objective_func):
    """Evaluate both swarms and update pbest/gbest consistently."""
    state["fitness_pso"] = evaluate_candidates(objective_func, state["x_pso"])
    state["fitness_llm"] = evaluate_candidates(objective_func, state["x_llm"])
    state["pbest_pso"], state["pbest_fit_pso"] = update_pbest(
        state["x_pso"], state["fitness_pso"], state["pbest_pso"], state["pbest_fit_pso"]
    )
    state["pbest_llm"], state["pbest_fit_llm"] = update_pbest(
        state["x_llm"], state["fitness_llm"], state["pbest_llm"], state["pbest_fit_llm"]
    )
    state["gbest"], state["gbest_fit"] = update_gbest(
        state["gbest"], state["gbest_fit"], state["pbest_pso"], state["pbest_fit_pso"]
    )
    state["gbest"], state["gbest_fit"] = update_gbest(
        state["gbest"], state["gbest_fit"], state["pbest_llm"], state["pbest_fit_llm"]
    )
    return state


def copy_optimizer_state(state):
    """Create a rollback snapshot of mutable optimizer state arrays and scalars."""
    snapshot = {}
    for key, value in state.items():
        snapshot[key] = value.copy() if isinstance(value, np.ndarray) else value
    return snapshot


def advance_trial_state(state, params, lb, ub, dim, max_iter, start_t, trial_steps, rng):
    """Advance a shadow state for a few PSO-Cauchy steps before deciding acceptance."""
    objective_func = params["objective_func"]
    for step in range(trial_steps):
        trial_t = min(start_t + step + 1, max_iter)
        state["x_pso"], state["v_pso"] = pso_update(
            state["x_pso"],
            state["v_pso"],
            state["pbest_pso"],
            state["gbest"],
            params["w"],
            params["c1"],
            params["c2"],
            lb,
            ub,
            rng,
            velocity_limit=params["velocity_limit"],
        )
        state["x_llm"], state["v_llm"] = pso_update(
            state["x_llm"],
            state["v_llm"],
            state["pbest_llm"],
            state["gbest"],
            params["w"],
            params["c1"],
            params["c2"],
            lb,
            ub,
            rng,
            velocity_limit=params["velocity_limit"],
        )
        state = update_swarm_fitness_and_bests(state, objective_func)
        state["gbest"], state["gbest_fit"], _ = apply_cauchy_mutation(
            state["gbest"],
            state["gbest_fit"],
            trial_t,
            max_iter,
            lb,
            ub,
            dim,
            objective_func,
            rng,
        )
    return state


def update_table_file(path, new_rows, key_cols, file_type="excel"):
    """Append new result rows while replacing rows with the same key columns."""
    new_df = pd.DataFrame(new_rows)
    if new_df.empty:
        return

    if os.path.exists(path):
        old_df = pd.read_excel(path) if file_type == "excel" else pd.read_csv(path, low_memory=False)
        if not old_df.empty and all(col in old_df.columns for col in key_cols):
            new_keys = set(map(tuple, new_df[key_cols].to_numpy()))
            keep_mask = ~old_df[key_cols].apply(tuple, axis=1).isin(new_keys)
            new_df = pd.concat([old_df[keep_mask], new_df], ignore_index=True)

    if "Function" in new_df.columns:
        new_df["_FunctionOrder"] = (
            new_df["Function"].astype(str).str.extract(r"F(\d+)")[0].astype(float)
        )
    sort_cols = [col for col in ["Dimension", "Function", "Run", "Iteration"] if col in new_df.columns]
    if "Function" in sort_cols:
        sort_cols[sort_cols.index("Function")] = "_FunctionOrder"
    if sort_cols:
        new_df = new_df.sort_values(sort_cols).reset_index(drop=True)
    if "_FunctionOrder" in new_df.columns:
        new_df = new_df.drop(columns=["_FunctionOrder"])

    if file_type == "excel":
        new_df.to_excel(path, index=False)
    else:
        new_df.to_csv(path, index=False, encoding="utf-8-sig")


def save_convergence_incrementally(result_dir, dims, funcs, convergence_data):
    """Save each function-dimension convergence curve as one replaceable Excel sheet."""
    path = f"{result_dir}/convergence_curves/llm_dso_gpt_convergence.xlsx"
    mode = "a" if os.path.exists(path) else "w"
    writer_kwargs = {"engine": "openpyxl", "mode": mode}
    if mode == "a":
        writer_kwargs["if_sheet_exists"] = "replace"

    with pd.ExcelWriter(path, **writer_kwargs) as excel_conv:
        for dim in dims:
            for func_num in funcs:
                func_name = f"F{func_num}"
                conv_list = convergence_data[dim][func_name]
                min_len = min(len(c) for c in conv_list)
                aligned = [c[:min_len] for c in conv_list]
                df = pd.DataFrame({
                    "Iteration": range(min_len),
                    **{f"Run_{i + 1}": run for i, run in enumerate(aligned)},
                    "Mean": np.mean(aligned, axis=0),
                    "Std": np.std(aligned, axis=0),
                })
                df.to_excel(excel_conv, sheet_name=f"{func_name}_D{dim}", index=False)


def run_llm_dso(
    func_num,
    dim,
    run_idx,
    max_iter=100,
    pop_size=100,
    epsilon=1e-8,
    stagnation_threshold=10,
    eta=None,
    migration_count=None,
    c3=0.5,
    c4=0.5,
    mu=0.5,
    top_k=None,
    c5=0.3,
    delta=1e-12,
    tau=None,
    velocity_limit=None,
    enable_llm=False,
    fallback_strategy="A1",
    llm_log_path=None,
    random_strategy=False,
    return_log=False,
    theta_div=None,
    theta_center=None,
    recent_window=10,
    recent_improvement_epsilon=None,
    enable_multi_trigger=True,
    enable_strategy_rebalance=True,
    strategy_balance_margin=1,
    a1_clear_margin=0.0,
    a1_abs_margin=1e-6,
    a1_ratio=0.95,
    a1_min_ratio=0.10,
    a1_max_ratio=0.30,
    a1_min_calls_before_quota=5,
    allow_exploratory_a1=True,
    a1_explore_ratio=0.05,
    elite_far_threshold=None,
    a2_elite_distance_threshold=None,
    llm_call_interval=0,
    llm_min_interval=5,
    llm_warmup=20,
    llm_reject_cooldown=5,
    llm_trial_steps=3,
    llm_accept_margin=1e-8,
    pso_progress_threshold=1e-4,
    strategy_cooldown=None,
    strategy_failure_threshold=None,
    strategy_failure_cooldown=None,
    strategy_min_ratio=None,
    strategy_max_ratio=None,
):
    """Run one LLM-DSO/PSO-Cauchy experiment on one CEC2022 function."""
    objective_func = cec2022_func(func_num=func_num)
    lb, ub = -100, 100
    seed = 20260305 + func_num * 100000 + dim * 1000 + run_idx
    rng = np.random.default_rng(seed)

    global ENABLE_LLM, LLM_LOG_PATH, USE_RANDOM_STRATEGY_WHEN_DISABLED
    ENABLE_LLM = enable_llm
    USE_RANDOM_STRATEGY_WHEN_DISABLED = random_strategy
    if llm_log_path is not None:
        LLM_LOG_PATH = llm_log_path

    if pop_size % 2 != 0:
        raise ValueError("pop_size must be even so the two populations have the same size.")
    sub_pop_size = pop_size // 2
    params = build_interaction_params(
        objective_func,
        lb,
        ub,
        epsilon,
        stagnation_threshold,
        eta,
        migration_count,
        c3,
        c4,
        mu,
        top_k,
        c5,
        delta,
        tau,
        velocity_limit,
        enable_llm,
        fallback_strategy,
        random_strategy,
        theta_div,
        theta_center,
        recent_window,
        recent_improvement_epsilon,
        enable_multi_trigger,
        enable_strategy_rebalance,
        strategy_balance_margin,
        a1_clear_margin,
        a1_abs_margin,
        a1_ratio,
        a1_min_ratio,
        a1_max_ratio,
        a1_min_calls_before_quota,
        allow_exploratory_a1,
        a1_explore_ratio,
        elite_far_threshold,
        a2_elite_distance_threshold,
        llm_call_interval,
        llm_min_interval,
        llm_warmup,
        llm_reject_cooldown,
        llm_trial_steps,
        llm_accept_margin,
        pso_progress_threshold,
        strategy_cooldown,
        strategy_failure_threshold,
        strategy_failure_cooldown,
        strategy_min_ratio,
        strategy_max_ratio,
    )
    initial_population = initialize_population(dim, pop_size, lb, ub, rng)
    state = initialize_state(dim, sub_pop_size, lb, ub, objective_func, rng, initial_population)

    prev_best = state["gbest_fit"]
    stagnation_counter = 0
    convergence = [state["gbest_fit"]]
    iteration_logs = []
    strategy_counts = {name: 0 for name in LLM_STRATEGY_DEFINITIONS}
    strategy_recent_results = {name: [] for name in LLM_STRATEGY_DEFINITIONS}
    strategy_fail_counts = {name: 0 for name in LLM_STRATEGY_DEFINITIONS}
    last_strategy_iter = {name: -10**9 for name in LLM_STRATEGY_DEFINITIONS}
    last_llm_iter = -10**9
    llm_cooldown_counter = 0
    total_llm_calls = 0

    for t in range(max_iter):
        state["x_pso"], state["v_pso"] = pso_update(
            state["x_pso"],
            state["v_pso"],
            state["pbest_pso"],
            state["gbest"],
            params["w"],
            params["c1"],
            params["c2"],
            lb,
            ub,
            rng,
            velocity_limit=velocity_limit,
        )
        state["x_llm"], state["v_llm"] = pso_update(
            state["x_llm"],
            state["v_llm"],
            state["pbest_llm"],
            state["gbest"],
            params["w"],
            params["c1"],
            params["c2"],
            lb,
            ub,
            rng,
            velocity_limit=velocity_limit,
        )
        state = update_swarm_fitness_and_bests(state, objective_func)

        state["gbest"], state["gbest_fit"], cauchy_success = apply_cauchy_mutation(
            state["gbest"], state["gbest_fit"], t, max_iter, lb, ub, dim, objective_func, rng
        )

        stagnation_counter, _ = update_stagnation_counter(
            prev_best, state["gbest_fit"], stagnation_counter, epsilon
        )
        prev_best = state["gbest_fit"]

        llm_triggered = False
        selected_strategy = None
        llm_accepted = None
        llm_reverted = None
        gbest_before_llm = state["gbest_fit"]
        gbest_after_llm = state["gbest_fit"]
        diversity_pso = compute_diversity(state["x_pso"].T)
        diversity_llm = compute_diversity(state["x_llm"].T)
        center_distance = float(np.linalg.norm(
            np.mean(state["x_pso"], axis=1) - np.mean(state["x_llm"], axis=1)
        ))
        trigger_history = convergence + [state["gbest_fit"]]
        recent_improvement = compute_recent_improvement(trigger_history, params["recent_window"])
        recent_relative_improvement = compute_recent_relative_improvement(trigger_history, params["recent_window"])
        pso_still_progressing = recent_relative_improvement >= params["pso_progress_threshold"]
        event_trigger, event_reasons, event_metrics = should_trigger_llm(
            stagnation_counter,
            params["stagnation_threshold"],
            diversity_pso,
            diversity_llm,
            params["theta_div"],
            center_distance,
            params["theta_center"],
            trigger_history,
            params["recent_window"],
            params["recent_improvement_epsilon"],
            params["enable_multi_trigger"],
        )
        trigger_reasons = list(event_reasons)
        event_allowed = (
            (t + 1) >= params["llm_warmup"]
            and (t - last_llm_iter) >= params["llm_min_interval"]
            and not pso_still_progressing
            and llm_cooldown_counter == 0
        )
        llm_should_trigger = event_trigger and event_allowed
        trigger_metrics = {
            **event_metrics,
            "recent_relative_improvement": float(recent_relative_improvement),
            "pso_progress_threshold": float(params["pso_progress_threshold"]),
            "pso_still_progressing": bool(pso_still_progressing),
            "llm_call_interval": int(llm_call_interval),
            "llm_min_interval": int(params["llm_min_interval"]),
            "llm_warmup": int(params["llm_warmup"]),
            "llm_reject_cooldown": int(params["llm_reject_cooldown"]),
            "llm_trial_steps": int(params["llm_trial_steps"]),
            "llm_accept_margin": float(params["llm_accept_margin"]),
            "fixed_trigger": False,
            "event_trigger": bool(event_trigger),
            "event_allowed": bool(event_allowed),
            "llm_cooldown_active": bool(llm_cooldown_counter > 0),
        }
        if llm_should_trigger:
            llm_triggered = True
            total_llm_calls += 1
            last_llm_iter = t
            a1_candidate_info = get_a1_candidate_info(state, params)
            trigger_info = {
                "trigger_reasons": trigger_reasons,
                "stagnation_counter": int(stagnation_counter),
                "a1_candidate_info": a1_candidate_info,
                **trigger_metrics,
            }
            selected_strategy, _ = select_llm_interaction_strategy(
                state,
                params,
                t,
                max_iter,
                trigger_history[-10:],
                stagnation_counter,
                cauchy_success,
                rng,
                trigger_info=trigger_info,
                strategy_counts=strategy_counts,
                last_strategy_iter=last_strategy_iter,
                strategy_recent_success={
                    name: float(np.mean(results[-5:])) if results else None
                    for name, results in strategy_recent_results.items()
                },
            )
            strategy_counts[selected_strategy] += 1
            last_strategy_iter[selected_strategy] = t
            trial_state = copy_optimizer_state(state)
            trial_state = apply_llm_interaction_strategy(selected_strategy, trial_state, params, rng)
            trial_state = advance_trial_state(
                trial_state,
                params,
                lb,
                ub,
                dim,
                max_iter,
                t,
                params["llm_trial_steps"],
                rng,
            )
            gbest_after_llm = trial_state["gbest_fit"]
            accept_target = gbest_before_llm - params["llm_accept_margin"] if OPTIMIZATION_MODE == "min" else gbest_before_llm + params["llm_accept_margin"]
            strategy_success = bool(better(gbest_after_llm, accept_target))
            strategy_recent_results[selected_strategy].append(float(strategy_success))
            if strategy_success:
                llm_accepted = True
                llm_reverted = False
                state = trial_state
                strategy_fail_counts[selected_strategy] = 0
                stagnation_counter = 0
                prev_best = state["gbest_fit"]
            else:
                llm_accepted = False
                llm_reverted = True
                llm_cooldown_counter = params["llm_reject_cooldown"]
                strategy_fail_counts[selected_strategy] += 1
                failure_threshold = params["strategy_failure_threshold"].get(selected_strategy, 3)
                if strategy_fail_counts[selected_strategy] >= failure_threshold:
                    params["strategy_cooldown"][selected_strategy] = max(
                        params["strategy_cooldown"].get(selected_strategy, 0),
                        params["strategy_failure_cooldown"].get(selected_strategy, 10),
                    )
                prev_best = state["gbest_fit"]

        convergence.append(state["gbest_fit"])
        update_log(
            iteration_logs,
            t,
            state["gbest_fit"],
            cauchy_success,
            llm_triggered,
            selected_strategy,
            gbest_before_llm,
            gbest_after_llm,
            stagnation_counter,
            total_llm_calls,
            trigger_reasons,
            trigger_metrics,
            llm_accepted,
            llm_reverted,
            llm_cooldown_counter,
        )
        if not llm_reverted and llm_cooldown_counter > 0:
            llm_cooldown_counter -= 1

    if return_log:
        return state["gbest_fit"], convergence, {
            "iteration_log": pd.DataFrame(iteration_logs),
            "strategy_counts": strategy_counts,
            "total_llm_calls": total_llm_calls,
        }
    return state["gbest_fit"], convergence


def main():
    """Run selected functions and incrementally save them into shared result tables."""
    dims = [10, 20]
    funcs = list(range(1, 13))
    max_iter = 100
    pop_size = 100
    num_runs = 10
    result_dir = "results/llm_dso_gpt"
    os.makedirs(f"{result_dir}/convergence_curves", exist_ok=True)
    os.makedirs(f"{result_dir}/experiment_logs", exist_ok=True)

    final_results = {dim: {f"F{fn}": [] for fn in funcs} for dim in dims}
    convergence_data = {}
    iteration_log_frames = []
    strategy_summary_rows = []

    for dim in dims:
        convergence_data[dim] = {}
        print(f"\n==================== Dimension D={dim} ====================")
        for func_num in funcs:
            func_name = f"F{func_num}"
            print(f"\nRunning {func_name} (D={dim}), {num_runs} independent runs...")
            all_runs_conv = []
            all_final_vals = []

            for run in range(num_runs):
                final_val, conv, experiment_log = run_llm_dso(
                    func_num, dim, run, max_iter, pop_size, return_log=True, enable_llm=True
                )
                all_runs_conv.append(conv)
                all_final_vals.append(final_val)

                run_log = experiment_log["iteration_log"].copy()
                run_log.insert(0, "Run", run + 1)
                run_log.insert(0, "Function", func_name)
                run_log.insert(0, "Dimension", dim)
                iteration_log_frames.append(run_log)
                strategy_summary_rows.append({
                    "Dimension": dim,
                    "Function": func_name,
                    "Run": run + 1,
                    "Total_LLM_Calls": experiment_log["total_llm_calls"],
                    **{f"{k}_Count": v for k, v in experiment_log["strategy_counts"].items()},
                })
                print(f"  Run {run + 1} | final fitness: {final_val:.6e}")

            final_results[dim][func_name] = all_final_vals
            convergence_data[dim][func_name] = all_runs_conv

    save_convergence_incrementally(result_dir, dims, funcs, convergence_data)

    stats_rows = []
    for dim in dims:
        for func_num in funcs:
            func_name = f"F{func_num}"
            vals = final_results[dim][func_name]
            stats_rows.append({
                "Dimension": dim,
                "Function": func_name,
                "Mean": np.mean(vals),
                "Std": np.std(vals),
                "Best": np.min(vals),
                "Worst": np.max(vals),
                "Runs": num_runs,
                "Iterations": max_iter,
            })

    update_table_file(
        f"{result_dir}/llm_dso_gpt_statistics.xlsx",
        stats_rows,
        key_cols=["Dimension", "Function"],
        file_type="excel",
    )
    if iteration_log_frames:
        update_table_file(
            f"{result_dir}/experiment_logs/iteration_log.csv",
            pd.concat(iteration_log_frames, ignore_index=True),
            key_cols=["Dimension", "Function", "Run", "iteration"],
            file_type="csv",
        )
    update_table_file(
        f"{result_dir}/experiment_logs/strategy_summary.csv",
        strategy_summary_rows,
        key_cols=["Dimension", "Function", "Run"],
        file_type="csv",
    )

    print(f"\nAll experiments finished. Results saved in: {result_dir}")


if __name__ == "__main__":
    main()
