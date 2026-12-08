import random


class FlappyEngine:
    def __init__(
        self,
        width=360,
        height=640,
        pipe_width=64,
        pipe_height=512,
        bird_width=34,
        bird_height=28,
        velocity_x=-2,
        gravity=0.4,
        flap_velocity=-6.1,
        pipe_interval_ticks=90,
    ):
        self.width = width
        self.height = height
        self.pipe_width = pipe_width
        self.pipe_height = pipe_height
        self.bird_x = width / 8
        self.bird_width = bird_width
        self.bird_height = bird_height
        self.velocity_x = velocity_x
        self.gravity = gravity
        self.flap_velocity = flap_velocity
        self.pipe_interval_ticks = pipe_interval_ticks
        self.opening_space = height / 4
        self.reset()

    def reset(self):
        self.bird_y = self.height / 2
        self.velocity_y = 0.0
        self.pipes = []
        self.ticks = 0
        self.score = 0.0
        self.game_over = False
        return self.get_state()

    def create_pipes(self):
        random_pipe_y = -self.pipe_height / 4 - random.random() * (self.pipe_height / 2)
        top_y = random_pipe_y
        bottom_y = top_y + self.pipe_height + self.opening_space
        self.pipes.append({"x": float(self.width), "y": top_y, "kind": "top", "passed": False})
        self.pipes.append({"x": float(self.width), "y": bottom_y, "kind": "bottom", "passed": False})

    def step(self, action: int = 0):
        if self.game_over:
            return self.get_state(), 0.0, True

        self.ticks += 1
        if action == 1:
            self.velocity_y = self.flap_velocity

        if self.ticks % self.pipe_interval_ticks == 0:
            self.create_pipes()

        self.velocity_y += self.gravity
        self.bird_y = max(0.0, self.bird_y + self.velocity_y)

        reward = 0.1

        if self.bird_y + self.bird_height >= self.height:
            self.game_over = True
            return self.get_state(), -10.0, True

        for pipe in self.pipes:
            pipe["x"] += self.velocity_x

            if not pipe["passed"] and self.bird_x > pipe["x"] + self.pipe_width:
                self.score += 0.5
                pipe["passed"] = True
                reward += 0.5

            if self._collides(pipe):
                self.game_over = True
                return self.get_state(), -10.0, True

        while len(self.pipes) > 0 and self.pipes[0]["x"] + self.pipe_width < -self.pipe_width:
            self.pipes.pop(0)

        return self.get_state(), reward, False

    def _collides(self, pipe) -> bool:
        bird_right = self.bird_x + self.bird_width
        bird_bottom = self.bird_y + self.bird_height
        pipe_right = pipe["x"] + self.pipe_width
        pipe_bottom = pipe["y"] + self.pipe_height

        return (
            bird_right > pipe["x"]
            and self.bird_x < pipe_right
            and bird_bottom > pipe["y"]
            and self.bird_y < pipe_bottom
        )
    
    def _next_pipe_pair(self):
        for pipe in self.pipes:
            if pipe["kind"] == "top" and pipe["x"] + self.pipe_width >= self.bird_x:
                gap_top = pipe["y"] + self.pipe_height
                gap_bottom = gap_top + self.opening_space
                gap_center = (gap_top + gap_bottom) / 2.0
                return pipe["x"], gap_top, gap_bottom, gap_center
        return None
    
    def get_state(self):
        bird_center_y = self.bird_y + self.bird_height / 2.0
        next_pipe = self._next_pipe_pair()

        if next_pipe is None:
            horiz_dist = self.width - self.bird_x
            gap_top = self.height / 2.0 - self.opening_space / 2.0
            gap_bottom = self.height / 2.0 + self.opening_space / 2.0
            gap_center = self.height / 2.0
        else:
            pipe_x, gap_top, gap_bottom, gap_center = next_pipe
            horiz_dist = max(0.0, pipe_x - self.bird_x)

        # Position relative to gap boundaries (0.0 = at top edge, 1.0 = at bottom edge)
        rel_gap_pos = (bird_center_y - gap_top) / self.opening_space

        return [
            self.bird_y / self.height,               
            self.velocity_y / 10.0,                 
            horiz_dist / self.width,                 
            (bird_center_y - gap_center) / self.height,  
            rel_gap_pos,                             
        ]