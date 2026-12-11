from __future__ import annotations

import argparse
from typing import Any

import numpy as np

from ai.network import FlappyNet
from flappybird import run_game
from game_engine import FlappyEngine


def watch_agent(
    checkpoint_path: str = "best_ga.pth",
    episodes: int = 3,
) -> None:
    net = FlappyNet.load_checkpoint(checkpoint_path)
    net.eval()
    run_game(ai_net=net, episodes=episodes)


def _unpack_step(step_out: Any) -> tuple[Any, float, bool, dict]:
    """Normalize 3-tuple or 4-tuple step() outputs from FlappyEngine."""
    if len(step_out) == 4:
        state, reward, done, info = step_out
        return state, float(reward), bool(done), info if isinstance(info, dict) else {}
    state, reward, done = step_out
    return state, float(reward), bool(done), {}


def _make_engine(render: bool = False) -> FlappyEngine:
    """Create FlappyEngine, passing render if supported by your engine constructor."""
    try:
        return FlappyEngine(render=render)
    except TypeError:
        return FlappyEngine()


def evaluate_genome(
    weights: np.ndarray,
    net: FlappyNet,
    max_steps: int = 5000,
    pipe_bonus: float = 50.0,
) -> tuple[float, int]:
    net.set_weights(weights)
    engine = _make_engine(render=False)
    state = engine.reset()

    fitness = 0.0
    pipes_passed = 0
    prev_score = getattr(engine, "score", 0)

    for _ in range(max_steps):
        action = net.act(state)
        state, reward, done, info = _unpack_step(engine.step(action))

        fitness += reward if reward is not None else 1.0

        current_score = info.get("score", getattr(engine, "score", prev_score))
        if current_score > prev_score:
            delta = current_score - prev_score
            pipes_passed += int(delta)
            fitness += pipe_bonus * float(delta)
            prev_score = current_score

        if done:
            break

    return fitness, pipes_passed


def mutate(
    genome: np.ndarray,
    mutation_rate: float = 0.08,
    mutation_std: float = 0.08,
) -> np.ndarray:
    child = genome.copy()
    mask = np.random.rand(child.size) < mutation_rate
    noise = np.random.normal(0.0, mutation_std, size=child.size).astype(np.float32)
    child[mask] += noise[mask]
    return child


def crossover(parent_a: np.ndarray, parent_b: np.ndarray) -> np.ndarray:
    mask = np.random.rand(parent_a.size) < 0.5
    return np.where(mask, parent_a, parent_b).astype(np.float32)


def tournament_select(
    population: list[np.ndarray],
    fitnesses: list[float],
    tournament_size: int = 4,
) -> np.ndarray:
    k = min(tournament_size, len(population))
    indices = np.random.choice(len(population), size=k, replace=False)
    best_idx = max(indices, key=lambda idx: fitnesses[idx])
    return population[best_idx]


def train_ga(
    pop_size: int = 80,
    generations: int = 60,
    elite_count: int = 4,
    max_steps: int = 5000,
    mutation_rate: float = 0.08,
    mutation_std_start: float = 0.12,
    mutation_std_end: float = 0.03,
    checkpoint_name: str = "best_ga.pth",
) -> FlappyNet:
    net = FlappyNet()
    genome_size = net.get_weights().size

    population = [
        np.random.normal(0.0, 0.5, size=genome_size).astype(np.float32)
        for _ in range(pop_size)
    ]

    best_overall_fitness = float("-inf")
    best_overall_pipes = 0
    best_overall_weights = population[0].copy()

    for gen in range(1, generations + 1):
        progress = (gen - 1) / max(1, generations - 1)
        current_std = mutation_std_start + (mutation_std_end - mutation_std_start) * progress

        results = [evaluate_genome(genome, net, max_steps=max_steps) for genome in population]
        fitnesses = [r[0] for r in results]
        pipes_list = [r[1] for r in results]

        ranked_indices = sorted(range(pop_size), key=lambda i: fitnesses[i], reverse=True)
        gen_best_idx = ranked_indices[0]
        gen_best_fitness = fitnesses[gen_best_idx]
        gen_best_pipes = pipes_list[gen_best_idx]
        mean_fitness = float(np.mean(fitnesses))

        if gen_best_fitness > best_overall_fitness:
            best_overall_fitness = gen_best_fitness
            best_overall_pipes = gen_best_pipes
            best_overall_weights = population[gen_best_idx].copy()
            net.set_weights(best_overall_weights)
            saved_path = net.save_checkpoint(
                checkpoint_name,
                extra={
                    "generation": gen,
                    "best_fitness": best_overall_fitness,
                    "pipes_passed": best_overall_pipes,
                },
            )
        else:
            saved_path = None

        print(
            f"Gen {gen:02d}/{generations:02d} | "
            f"Best Fit: {gen_best_fitness:8.2f} | "
            f"Mean Fit: {mean_fitness:8.2f} | "
            f"Top Pipes: {int(gen_best_pipes):3d} | "
            f"Best Ever: {best_overall_fitness:8.2f} ({int(best_overall_pipes)} pipes)"
            + (f" -> saved {saved_path}" if saved_path else "")
        )

        next_population = [population[idx].copy() for idx in ranked_indices[:elite_count]]

        while len(next_population) < pop_size:
            parent_a = tournament_select(population, fitnesses)
            parent_b = tournament_select(population, fitnesses)
            child = crossover(parent_a, parent_b)
            child = mutate(child, mutation_rate=mutation_rate, mutation_std=current_std)
            next_population.append(child)

        population = next_population

    best_net = FlappyNet()
    best_net.set_weights(best_overall_weights)
    best_net.eval()
    return best_net


def main() -> None:
    parser = argparse.ArgumentParser(description="Flappy Bird Genetic Algorithm Trainer & Viewer")
    parser.add_argument("--watch", action="store_true", help="Watch a saved checkpoint play")
    parser.add_argument("--checkpoint", type=str, default="best_ga.pth", help="Checkpoint file name or path")
    parser.add_argument("--pop-size", type=int, default=80, help="Population size")
    parser.add_argument("--generations", type=int, default=60, help="Number of generations")
    parser.add_argument("--episodes", type=int, default=3, help="Episodes to watch in --watch mode")
    args = parser.parse_args()

    if args.watch:
        watch_agent(checkpoint_path=args.checkpoint, episodes=args.episodes)
    else:
        train_ga(pop_size=args.pop_size, generations=args.generations)


if __name__ == "__main__":
    main()