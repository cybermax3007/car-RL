import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces


class CarEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 10}
    def __init__(self, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.radius = 16.0
        self.inner = 12.0
        self.outer = 20.0
        self.car_radius = 0.45
        self.sensor_range = 15.0
        self.sensor_angles = np.deg2rad([-90, -45, 0, 45, 90])
        self.max_speed = 9.0
        self.max_steering = 0.55
        self.wheelbase = 2.2
        self.dt = 0.15
        self.max_steps = 250

        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32),
            high=np.ones(7, dtype=np.float32),
            dtype=np.float32,
        )

        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        angle = self.np_random.uniform(-math.pi, math.pi)
        r = self.radius + self.np_random.uniform(-0.4, 0.4)
        self.x, self.y = r * math.cos(angle), r * math.sin(angle)
        self.heading = angle + math.pi / 2 + self.np_random.uniform(-0.025, 0.025)
        self.speed = 0.0
        self.previous_steering = 0.0
        self.progress = 0.0
        self.steps = 0
        self.collision = False
        self.completed = False
        return self._obs(), self._info()

    def ray_distance(self, angle):

        dx, dy = math.cos(angle), math.sin(angle)
        b = self.x * dx + self.y * dy
        r2 = self.x * self.x + self.y * self.y
        distance = self.sensor_range
        for boundary in (self.inner, self.outer):
            discriminant = b * b - (r2 - boundary * boundary)
            if discriminant >= 0:
                root = math.sqrt(discriminant)
                for t in (-b - root, -b + root):
                    if 0 <= t < distance:
                        distance = t
        return distance

    def _obs(self):
        rays = [self.ray_distance(self.heading + angle) / self.sensor_range
                for angle in self.sensor_angles]
        return np.array(rays + [self.speed / self.max_speed, self.previous_steering],
                        dtype=np.float32)

    def _info(self):
        return {"progress": float(self.progress),
                "track_progress": float(np.clip(self.progress / (2 * math.pi * self.radius), 0, 1)),
                "collision": bool(self.collision), "completed": bool(self.completed)}

    def step(self, action):
        steering, throttle = np.clip(np.asarray(action, dtype=np.float32), -1, 1)
        self.previous_steering = float(steering)
        old_angle = math.atan2(self.y, self.x)

        acceleration = (4.0 if throttle >= 0 else 6.0) * float(throttle) - 0.22 * self.speed
        self.speed = float(np.clip(self.speed + acceleration * self.dt, 0, self.max_speed))
        self.heading += (self.speed / self.wheelbase *
                         math.tan(self.max_steering * float(steering)) * self.dt)
        self.x += self.speed * math.cos(self.heading) * self.dt
        self.y += self.speed * math.sin(self.heading) * self.dt

        new_angle = math.atan2(self.y, self.x)

        angle_change = math.atan2(math.sin(new_angle - old_angle), math.cos(new_angle - old_angle))
        delta = self.radius * angle_change
        self.progress += delta
        self.steps += 1
        r = math.hypot(self.x, self.y)
        self.collision = bool(r - self.car_radius < self.inner or r + self.car_radius > self.outer)
        self.completed = self.progress >= 2 * math.pi * self.radius and not self.collision
        reward = delta - 0.02
        if self.collision:
            reward -= 20.0
        if self.completed:
            reward += 20.0
        terminated = self.collision or self.completed
        truncated = self.steps >= self.max_steps and not terminated
        return self._obs(), float(reward), bool(terminated), bool(truncated), self._info()

    def render(self):

        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.patches import Circle, Polygon
        fig = Figure(figsize=(5, 5), dpi=100)
        canvas = FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.add_patch(Circle((0, 0), self.outer, color="#62666c"))
        ax.add_patch(Circle((0, 0), self.inner, color="#ecf1e5"))
        ax.add_patch(Circle((0, 0), self.radius, fill=False, ls="--", color="white", alpha=.6))
        for a in self.sensor_angles:
            angle = self.heading + a
            d = self.ray_distance(angle)
            ax.plot([self.x, self.x+d*math.cos(angle)], [self.y, self.y+d*math.sin(angle)],
                    color="#ffb13b", lw=1.5)
        local = np.array([[0.9, 0], [-0.55, 0.44], [-0.55, -0.44]])
        c, s = math.cos(self.heading), math.sin(self.heading)
        points = local @ np.array([[c, s], [-s, c]]) + [self.x, self.y]
        ax.add_patch(Polygon(points, color="#195cda"))
        ax.set(xlim=(-22, 22), ylim=(-22, 22), aspect="equal",
               title=f"Progress: {100*self._info()['track_progress']:.1f}% | Speed: {self.speed:.1f} m/s")
        ax.axis("off")
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()


def run_episode(policy, seed, env=None):
    env = CarEnv() if env is None else env
    obs, info = env.reset(seed=int(seed))
    env.action_space.seed(int(seed))
    total = 0.0
    done = False
    length = 0
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total += reward
        length += 1
        done = terminated or truncated
    return {"seed": int(seed), "reward": total, "episode_length": length, **info}


def evaluate(policy, seeds):
    env = CarEnv()
    rows = [run_episode(policy, seed, env) for seed in seeds]
    env.close()
    return rows
