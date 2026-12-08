import os
import pygame
from game_engine import FlappyEngine

pygame.init()

env = FlappyEngine()
window = pygame.display.set_mode((env.width, env.height))
pygame.display.set_caption("Flappy Bird")
clock = pygame.time.Clock()

IMAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "images")
image_files = ["background.png", "bird.png", "bottompipe.png", "toppipe.png"]

assets = {}
for file in image_files:
    name = os.path.splitext(file)[0]
    assets[name] = pygame.image.load(os.path.join(IMAGE_DIR, file)).convert_alpha()

assets["toppipe"] = pygame.transform.scale(assets["toppipe"], (env.pipe_width, env.pipe_height))
assets["bottompipe"] = pygame.transform.scale(assets["bottompipe"], (env.pipe_width, env.pipe_height))
assets["bird"] = pygame.transform.scale(assets["bird"], (env.bird_width, env.bird_height))

font = pygame.font.SysFont("Comic Sans MS", 45)


def draw():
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
            exit()

        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_SPACE, pygame.K_x, pygame.K_UP):
                if not env.game_over:
                    flap = 1
                else:
                    env.reset()

    if not env.game_over:
        state, reward, done = env.step(flap)
        if env.ticks % 15 == 0:
            print(f"Tick {env.ticks} | State:", [round(x, 3) for x in state])

    draw()
    pygame.display.update()
    clock.tick(60)