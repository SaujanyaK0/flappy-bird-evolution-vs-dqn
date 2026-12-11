import argparse
import os
import sys

import pygame

from ai.network import FlappyNet
from game_engine import FlappyEngine


def _load_assets(env: FlappyEngine) -> dict:
    image_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "images")
    image_files = ["background.png", "bird.png", "bottompipe.png", "toppipe.png"]

    assets = {}
    for file in image_files:
        name = os.path.splitext(file)[0]
        assets[name] = pygame.image.load(os.path.join(image_dir, file)).convert_alpha()

    assets["toppipe"] = pygame.transform.scale(assets["toppipe"], (env.pipe_width, env.pipe_height))
    assets["bottompipe"] = pygame.transform.scale(
        assets["bottompipe"], (env.pipe_width, env.pipe_height)
    )
    assets["bird"] = pygame.transform.scale(assets["bird"], (env.bird_width, env.bird_height))
    return assets


def run_game(
    ai_net: FlappyNet | None = None,
    episodes: int = 3,
    auto_restart: bool = True,
) -> None:
    pygame.init()

    env = FlappyEngine()
    window = pygame.display.set_mode((env.width, env.height))
    caption = "Flappy Bird (AI)" if ai_net is not None else "Flappy Bird"
    pygame.display.set_caption(caption)
    clock = pygame.time.Clock()
    assets = _load_assets(env)
    font = pygame.font.SysFont("Comic Sans MS", 45)

    state = env.get_state()
    completed_episodes = 0
    game_over_hold_frames = 0

    def draw() -> None:
        window.blit(assets["background"], (0, 0))
        window.blit(assets["bird"], (env.bird_x, env.bird_y))

        for pipe in env.pipes:
            img = assets["toppipe"] if pipe["kind"] == "top" else assets["bottompipe"]
            window.blit(img, (pipe["x"], pipe["y"]))

        text_str = str(int(env.score))
        if env.game_over:
            text_str = "Game Over:" + text_str

        text_render = font.render(text_str, True, "white")
        window.blit(text_render, (5, 0))

    while True:
        flap = 0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_SPACE, pygame.K_x, pygame.K_UP):
                    if ai_net is None:
                        if not env.game_over:
                            flap = 1
                        else:
                            state = env.reset()
                    elif env.game_over and not auto_restart:
                        state = env.reset()

        if not env.game_over:
            if ai_net is not None:
                flap = int(ai_net.act(state))
            state, reward, done = env.step(flap)
            if env.ticks % 15 == 0:
                print(f"Tick {env.ticks} | State:", [round(x, 3) for x in state])

            if done and ai_net is not None:
                completed_episodes += 1
                print(
                    f"AI Episode {completed_episodes}/{episodes} | "
                    f"Ticks: {env.ticks} | Pipes: {int(env.score)}"
                )
                game_over_hold_frames = 25
        elif ai_net is not None and auto_restart:
            if game_over_hold_frames > 0:
                game_over_hold_frames -= 1
            else:
                if completed_episodes >= episodes:
                    pygame.quit()
                    return
                state = env.reset()

        draw()
        pygame.display.update()
        clock.tick(60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Flappy Bird (Human or AI)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path or filename in models/ to let FlappyNet play (e.g., best_ga.pth)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of episodes to run in AI mode before exiting",
    )
    args = parser.parse_args()

    ai_net = None
    if args.checkpoint:
        ai_net = FlappyNet.load_checkpoint(args.checkpoint)
        ai_net.eval()

    run_game(ai_net=ai_net, episodes=args.episodes)


if __name__ == "__main__":
    main()