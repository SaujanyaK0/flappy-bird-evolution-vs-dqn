from __future__ import annotations

import argparse
from collections import deque
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ai.network import FlappyNet
from flappybird import run_game
from game_engine import FlappyEngine


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000) -> None:
        self.buffer: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(maxlen=capacity)

    def push(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        self.buffer.append(
            (
                np.asarray(state, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32),
                bool(done),
            )
        )

    def sample(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long).unsqueeze(1),
            torch.tensor(rewards, dtype=torch.float32).unsqueeze(1),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32).unsqueeze(1),
        )

    def __len__(self) -> int:
        return len(self.buffer)


def _unpack_step(step_out: Any) -> tuple[Any, float, bool, dict]:
    if len(step_out) == 4:
        state, reward, done, info = step_out
        return state, float(reward), bool(done), info if isinstance(info, dict) else {}
    state, reward, done = step_out
    return state, float(reward), bool(done), {}


def _optimize_step(
    policy_net: FlappyNet,
    target_net: FlappyNet,
    replay: ReplayBuffer,
    optimizer: torch.optim.Optimizer,
    batch_size: int,
    gamma: float,
    min_buffer_size: int = 256,
) -> float | None:
    if len(replay) < max(batch_size, min_buffer_size):
        return None

    states, actions, rewards, next_states, dones = replay.sample(batch_size)

    current_q = policy_net(states).gather(1, actions)
    with torch.no_grad():
        next_actions = policy_net(next_states).argmax(dim=1, keepdim=True)
        next_q = target_net(next_states).gather(1, next_actions)
        target_q = rewards + gamma * next_q * (1.0 - dones)

    loss = nn.functional.smooth_l1_loss(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=5.0)
    optimizer.step()
    return float(loss.item())


def _shape_reward(
    raw_reward: float,
    state: Any,
    action: int,
    pipe_bonus: float,
    score_delta: float,
    gap_weight: float = 0.25,
    flap_penalty: float = 0.02,
) -> float:
    arr = np.asarray(state, dtype=np.float32)
    gap_offset = abs(float(arr[3])) if arr.size > 3 else 0.0
    shaped = raw_reward - gap_weight * gap_offset
    if action == 1:
        shaped -= flap_penalty
    if score_delta > 0:
        shaped += pipe_bonus * float(score_delta)
    return shaped


def train_dqn(
    episodes: int = 300,
    max_steps: int = 5000,
    batch_size: int = 64,
    gamma: float = 0.99,
    lr: float = 5e-4,
    eps_start: float = 1.0,
    eps_end: float = 0.03,
    eps_decay_episodes: int = 180,
    random_flap_prob: float = 0.12,
    target_sync_interval: int = 150,
    pipe_bonus: float = 50.0,
    gap_weight: float = 0.25,
    flap_penalty: float = 0.02,
    checkpoint_name: str = "best_dqn.pth",
) -> FlappyNet:
    policy_net = FlappyNet()
    target_net = FlappyNet()
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = torch.optim.Adam(policy_net.parameters(), lr=lr)
    replay = ReplayBuffer(capacity=50_000)
    env = FlappyEngine()

    best_score = -1
    best_ticks = 0
    best_reward = float("-inf")
    global_steps = 0

    for ep in range(1, episodes + 1):
        progress = min(1.0, (ep - 1) / max(1, eps_decay_episodes))
        epsilon = eps_start + (eps_end - eps_start) * progress

        state = env.reset()
        prev_score = getattr(env, "score", 0.0)
        ep_reward = 0.0
        losses: list[float] = []

        for _ in range(max_steps):
            global_steps += 1
            policy_net.train()
            if random.random() < epsilon:
                action = 1 if random.random() < random_flap_prob else 0
            else:
                action = policy_net.act(state)

            next_state, raw_reward, done, info = _unpack_step(env.step(action))
            current_score = info.get("score", getattr(env, "score", prev_score))
            score_delta = max(0.0, float(current_score - prev_score))
            prev_score = current_score

            shaped_reward = _shape_reward(
                raw_reward=raw_reward,
                state=next_state,
                action=action,
                pipe_bonus=pipe_bonus,
                score_delta=score_delta,
                gap_weight=gap_weight,
                flap_penalty=flap_penalty,
            )

            replay.push(state, action, shaped_reward, next_state, done)
            state = next_state
            ep_reward += shaped_reward

            policy_net.train()
            loss_val = _optimize_step(
                policy_net, target_net, replay, optimizer, batch_size=batch_size, gamma=gamma
            )
            if loss_val is not None:
                losses.append(loss_val)

            if global_steps % target_sync_interval == 0:
                target_net.load_state_dict(policy_net.state_dict())

            if done:
                break

        pipes = int(getattr(env, "score", 0))
        ticks = int(getattr(env, "ticks", 0))
        best_ticks = max(best_ticks, ticks)
        mean_loss = float(np.mean(losses)) if losses else 0.0

        saved_path = None
        if pipes > best_score or (pipes == best_score and ep_reward > best_reward):
            best_score = pipes
            best_reward = ep_reward
            saved_path = policy_net.save_checkpoint(
                checkpoint_name,
                extra={
                    "episode": ep,
                    "pipes_passed": best_score,
                    "best_ticks": best_ticks,
                    "best_reward": best_reward,
                },
            )

        if ep % 20 == 0 or saved_path is not None:
            print(
                f"Ep {ep:03d}/{episodes:03d} | "
                f"Pipes: {pipes:2d} | "
                f"Ticks: {ticks:4d} (Max: {best_ticks:4d}) | "
                f"Reward: {ep_reward:7.2f} | "
                f"Eps: {epsilon:.2f} | "
                f"Loss: {mean_loss:.4f} | "
                f"Best: {best_score:2d} pipes"
                + (f" -> saved {saved_path}" if saved_path else "")
            )

    best_net = FlappyNet.load_checkpoint(checkpoint_name)
    best_net.eval()
    return best_net


def watch_dqn(checkpoint_path: str = "best_dqn.pth", episodes: int = 3) -> None:
    net = FlappyNet.load_checkpoint(checkpoint_path)
    net.eval()
    run_game(ai_net=net, episodes=episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flappy Bird DQN Trainer & Viewer")
    parser.add_argument("--watch", action="store_true", help="Watch a saved DQN checkpoint play")
    parser.add_argument("--checkpoint", type=str, default="best_dqn.pth", help="Checkpoint name or path")
    parser.add_argument(
        "--episodes",
        type=int,
        default=300,
        help="Training episodes (or watch episodes with --watch)",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Replay batch size")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate")
    parser.add_argument(
        "--eps-decay-episodes",
        type=int,
        default=180,
        help="Number of episodes over which epsilon decays from 1.0 to eps_end",
    )
    parser.add_argument(
        "--random-flap-prob",
        type=float,
        default=0.12,
        help="Probability of flapping when taking a random exploratory action",
    )
    parser.add_argument("--pipe-bonus", type=float, default=50.0, help="Bonus reward per pipe cleared")
    parser.add_argument("--gap-weight", type=float, default=0.25, help="Penalty weight on distance from gap center")
    parser.add_argument("--flap-penalty", type=float, default=0.02, help="Small per-flap penalty")
    args = parser.parse_args()

    if args.watch:
        watch_episodes = args.episodes if args.episodes != 300 else 3
        watch_dqn(checkpoint_path=args.checkpoint, episodes=watch_episodes)
    else:
        train_dqn(
            episodes=args.episodes,
            batch_size=args.batch_size,
            lr=args.lr,
            eps_decay_episodes=args.eps_decay_episodes,
            random_flap_prob=args.random_flap_prob,
            pipe_bonus=args.pipe_bonus,
            gap_weight=args.gap_weight,
            flap_penalty=args.flap_penalty,
        )


if __name__ == "__main__":
    main()