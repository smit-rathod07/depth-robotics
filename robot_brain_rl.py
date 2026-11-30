"""
Self-Learning Reinforcement Learning Robot Engine & Hardware Bridge
===================================================================
Implements an autonomous robot that learns to navigate a mapped environment
by failing and iterating over time:
  1. Environment (RobotGridWorldEnv):
     Continuous 2D physics map with outer boundaries, interior obstacle blocks,
     target goal objects, 8-directional rangefinder laser sensors, and collision physics.
  2. Reinforcement Learning Agent (RLNavigationAgent):
     Q-Learning / SARSA with Temporal Difference updates. Receives negative rewards
     on collisions (-60), positive rewards for progress (+15) and goal arrival (+150).
     Learns optimal collision avoidance and goal-seeking policies over repeated trials.
  3. Real-Time Hardware Bridge (RobotHardwareBridge):
     Bridges simulation and real-world execution. Converts learned steering actions
     (FORWARD, TURN_LEFT, TURN_RIGHT, REVERSE, STOP) into differential drive motor
     PWM signals and transmits them over Serial/WiFi/WebSocket to ESP32 or Raspberry Pi.
"""

from collections import deque
import json
import math
import os
import random
import threading
import time
import cv2
import numpy as np


ACTIONS = ["FORWARD", "TURN_LEFT", "TURN_RIGHT", "REVERSE", "FORWARD_LEFT", "FORWARD_RIGHT"]
ACTION_NAMES = {
    0: "FORWARD",
    1: "TURN_LEFT",
    2: "TURN_RIGHT",
    3: "REVERSE",
    4: "FORWARD_LEFT",
    5: "FORWARD_RIGHT",
}


class RobotGridWorldEnv:
    """2D Metric Continuous Environment with laser rangefinder and collision physics."""

    def __init__(self, width_m: float = 8.0, height_m: float = 8.0):
        self.width_m = width_m
        self.height_m = height_m
        self.robot_radius_m = 0.22

        # Robot State: (x, y, theta)
        self.robot_x = 1.0
        self.robot_y = 1.0
        self.robot_theta = 0.0  # radians (0 = along +Y)

        # Target Goal: (gx, gy)
        self.goal_x = 7.0
        self.goal_y = 7.0
        self.goal_radius_m = 0.45

        # Obstacles: list of axis-aligned boxes [x1, y1, x2, y2]
        self.obstacles = [
            [2.5, 0.0, 3.2, 4.5],   # Partition wall 1
            [4.8, 3.5, 5.5, 8.0],   # Partition wall 2
            [1.2, 5.0, 2.8, 6.0],   # Desk / block A
            [5.8, 1.2, 7.0, 2.4],   # Desk / block B
            [3.5, 6.2, 4.5, 7.2],   # Pillar C
        ]

        # Laser sensor directions (8 rays spanning 360° around robot)
        self.sensor_angles = [
            0.0,                    # 0: Front
            math.radians(45.0),     # 1: Front-Right
            math.radians(90.0),     # 2: Right
            math.radians(135.0),    # 3: Rear-Right
            math.radians(180.0),    # 4: Rear
            math.radians(-135.0),   # 5: Rear-Left
            math.radians(-90.0),    # 6: Left
            math.radians(-45.0),    # 7: Front-Left
        ]
        self.max_laser_range_m = 4.0

    def reset(self, random_spawn: bool = False) -> tuple[int, ...]:
        """Reset robot to start position (or random free spawn)."""
        if random_spawn:
            while True:
                sx = random.uniform(0.8, 2.5)
                sy = random.uniform(0.8, 2.5)
                if not self._check_collision(sx, sy):
                    self.robot_x = sx
                    self.robot_y = sy
                    self.robot_theta = random.uniform(0.0, 2 * math.pi)
                    break
        else:
            self.robot_x = 1.0
            self.robot_y = 1.0
            self.robot_theta = math.radians(45.0)

        return self.get_state()

    def _check_collision(self, x: float, y: float) -> bool:
        """Check if robot at (x, y) collides with boundaries or obstacles."""
        r = self.robot_radius_m
        if (x - r <= 0.0) or (x + r >= self.width_m) or (y - r <= 0.0) or (y + r >= self.height_m):
            return True

        for ox1, oy1, ox2, oy2 in self.obstacles:
            # Circle vs AABB collision
            nearest_x = max(ox1, min(x, ox2))
            nearest_y = max(oy1, min(y, oy2))
            dist_sq = (x - nearest_x) ** 2 + (y - nearest_y) ** 2
            if dist_sq < (r ** 2):
                return True
        return False

    def cast_laser_rays(self) -> list[float]:
        """Compute distance to nearest obstacle for each of the 8 rangefinder rays."""
        distances = []
        rx, ry = self.robot_x, self.robot_y
        step = 0.08  # 8 cm ray march

        for rel_ang in self.sensor_angles:
            global_ang = self.robot_theta + rel_ang
            cos_a = math.sin(global_ang)
            sin_a = math.cos(global_ang)

            ray_dist = self.max_laser_range_m
            d = 0.0
            while d < self.max_laser_range_m:
                d += step
                px = rx + d * cos_a
                py = ry + d * sin_a

                # Check world borders
                if px <= 0.0 or px >= self.width_m or py <= 0.0 or py >= self.height_m:
                    ray_dist = d
                    break

                # Check obstacles
                hit = False
                for ox1, oy1, ox2, oy2 in self.obstacles:
                    if ox1 <= px <= ox2 and oy1 <= py <= oy2:
                        hit = True
                        break
                if hit:
                    ray_dist = d
                    break

            distances.append(round(ray_dist, 2))

        return distances

    def get_state(self) -> tuple[int, ...]:
        """
        Discretize continuous perceptions into an RL state tuple:
          (front_zone, right_zone, rear_zone, left_zone, goal_bearing_sector)
        """
        rays = self.cast_laser_rays()
        # Discretize distance: 0 = DANGER (<0.45m), 1 = CAUTION (<1.1m), 2 = CLEAR (>1.1m)
        def disc(d: float) -> int:
            if d < 0.45:
                return 0
            if d < 1.10:
                return 1
            return 2

        # 4 cardinal sectors
        front_d = disc(min(rays[0], rays[1], rays[7]))
        right_d = disc(rays[2])
        rear_d = disc(min(rays[3], rays[4], rays[5]))
        left_d = disc(rays[6])

        # Goal bearing relative to robot heading
        dx = self.goal_x - self.robot_x
        dy = self.goal_y - self.robot_y
        goal_angle = math.atan2(dx, dy)  # 0 is along +Y
        rel_bearing = (goal_angle - self.robot_theta + math.pi) % (2 * math.pi) - math.pi

        # Discretize bearing into 8 angular sectors
        sector = int(round((rel_bearing + math.pi) / (math.pi / 4.0))) % 8

        return (front_d, right_d, rear_d, left_d, sector)

    def step(self, action_idx: int) -> tuple[tuple[int, ...], float, bool, dict]:
        """
        Execute an action and return (next_state, reward, done, info).
        """
        prev_dist = math.hypot(self.goal_x - self.robot_x, self.goal_y - self.robot_y)

        # Kinematic execution
        lin_speed = 0.25   # m per step
        ang_speed = math.radians(35.0)

        d_theta = 0.0
        d_fwd = 0.0

        if action_idx == 0:    # FORWARD
            d_fwd = lin_speed
        elif action_idx == 1:  # TURN_LEFT
            d_theta = -ang_speed
        elif action_idx == 2:  # TURN_RIGHT
            d_theta = ang_speed
        elif action_idx == 3:  # REVERSE
            d_fwd = -lin_speed * 0.6
        elif action_idx == 4:  # FORWARD_LEFT
            d_fwd = lin_speed * 0.75
            d_theta = -ang_speed * 0.5
        elif action_idx == 5:  # FORWARD_RIGHT
            d_fwd = lin_speed * 0.75
            d_theta = ang_speed * 0.5

        # Update pose
        new_theta = (self.robot_theta + d_theta) % (2 * math.pi)
        new_x = self.robot_x + d_fwd * math.sin(new_theta)
        new_y = self.robot_y + d_fwd * math.cos(new_theta)

        # Check collision
        collided = self._check_collision(new_x, new_y)
        if collided:
            # Robot hits wall / obstacle -> FAILURE & bounce
            reward = -65.0
            done = True
            info = {"outcome": "COLLISION_FAILURE", "pos": (self.robot_x, self.robot_y)}
            next_state = self.get_state()
            return next_state, reward, done, info

        # Move to new pose
        self.robot_x = new_x
        self.robot_y = new_y
        self.robot_theta = new_theta

        curr_dist = math.hypot(self.goal_x - self.robot_x, self.goal_y - self.robot_y)
        next_state = self.get_state()

        # Goal reached check
        if curr_dist <= self.goal_radius_m:
            reward = 160.0
            done = True
            info = {"outcome": "GOAL_REACHED", "pos": (self.robot_x, self.robot_y)}
            return next_state, reward, done, info

        # Reward shaping: reward moving closer, penalize moving away, step penalty
        progress_reward = (prev_dist - curr_dist) * 18.0
        step_penalty = -0.65
        
        # Danger proximity penalty if laser detects obstacle very close
        min_laser = min(self.cast_laser_rays())
        danger_penalty = -5.0 if min_laser < 0.35 else 0.0

        reward = progress_reward + step_penalty + danger_penalty
        done = False
        info = {"outcome": "STEP", "dist_to_goal": round(curr_dist, 2)}
        return next_state, reward, done, info


class RLNavigationAgent:
    """Q-Learning reinforcement learning agent that learns from trial-and-error."""

    def __init__(
        self,
        alpha: float = 0.20,       # Learning rate
        gamma: float = 0.94,       # Discount factor
        epsilon: float = 0.85,     # Exploration rate
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.05,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        # Q-table: state tuple -> list of float Q-values (length 6)
        self.q_table: dict[str, list[float]] = {}

        # Training metrics
        self.episode_count = 0
        self.total_steps = 0
        self.success_count = 0
        self.collision_count = 0
        self.reward_history: deque = deque(maxlen=100)
        self.episode_rewards: list[float] = []

    def _state_key(self, state: tuple[int, ...]) -> str:
        return ",".join(str(s) for s in state)

    def get_q_values(self, state: tuple[int, ...]) -> list[float]:
        key = self._state_key(state)
        if key not in self.q_table:
            # Initialize with small positive bias for forward actions
            self.q_table[key] = [0.15, 0.0, 0.0, -0.1, 0.05, 0.05]
        return self.q_table[key]

    def select_action(self, state: tuple[int, ...], explore: bool = True) -> int:
        """Choose action using epsilon-greedy policy."""
        if explore and random.random() < self.epsilon:
            return random.randint(0, len(ACTIONS) - 1)
        q_vals = self.get_q_values(state)
        max_q = max(q_vals)
        best_actions = [i for i, q in enumerate(q_vals) if q == max_q]
        return random.choice(best_actions)

    def update(
        self,
        state: tuple[int, ...],
        action: int,
        reward: float,
        next_state: tuple[int, ...],
        done: bool,
    ) -> None:
        """Bellman Q-Learning update."""
        key = self._state_key(state)
        q_vals = self.get_q_values(state)
        old_val = q_vals[action]

        if done:
            target = reward
        else:
            next_q = max(self.get_q_values(next_state))
            target = reward + self.gamma * next_q

        # Temporal difference update
        q_vals[action] = old_val + self.alpha * (target - old_val)
        self.q_table[key] = q_vals

    def end_episode(self, ep_reward: float, reached_goal: bool) -> None:
        """Update metrics and decay exploration rate."""
        self.episode_count += 1
        self.reward_history.append(ep_reward)
        self.episode_rewards.append(round(ep_reward, 1))
        if len(self.episode_rewards) > 300:
            self.episode_rewards = self.episode_rewards[-300:]

        if reached_goal:
            self.success_count += 1
        else:
            self.collision_count += 1

        # Decay epsilon
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)


class SelfLearningRobotManager:
    """Coordinates environment, RL agent, background learning, and live rendering."""

    def __init__(self):
        self.env = RobotGridWorldEnv()
        self.agent = RLNavigationAgent()
        self.is_training = False
        self.thread = None
        self.lock = threading.Lock()

        # Telemetry
        self.last_action_name = "IDLE"
        self.last_reward = 0.0
        self.current_ep_reward = 0.0
        self.ep_step = 0
        self.curr_state = self.env.reset()
        self.robot_trail: list[tuple[float, float]] = []

    def start_background_learning(self) -> None:
        if self.is_training:
            return
        self.is_training = True
        self.thread = threading.Thread(target=self._learning_loop, daemon=True)
        self.thread.start()

    def stop_learning(self) -> None:
        self.is_training = False

    def _learning_loop(self) -> None:
        """Background continuous trial-and-error training loop."""
        while self.is_training:
            with self.lock:
                action = self.agent.select_action(self.curr_state, explore=True)
                next_state, reward, done, info = self.env.step(action)
                self.agent.update(self.curr_state, action, reward, next_state, done)

                self.last_action_name = ACTION_NAMES.get(action, "UNKNOWN")
                self.last_reward = reward
                self.current_ep_reward += reward
                self.ep_step += 1
                self.robot_trail.append((round(self.env.robot_x, 2), round(self.env.robot_y, 2)))
                if len(self.robot_trail) > 120:
                    self.robot_trail = self.robot_trail[-120:]

                if done or self.ep_step >= 180:
                    reached = (info.get("outcome") == "GOAL_REACHED")
                    self.agent.end_episode(self.current_ep_reward, reached)
                    self.current_ep_reward = 0.0
                    self.ep_step = 0
                    self.robot_trail.clear()
                    self.curr_state = self.env.reset(random_spawn=True)
                else:
                    self.curr_state = next_state

            # Pace simulation for smooth viewing & CPU efficiency (~40 steps/sec)
            time.sleep(0.025)

    def get_status(self) -> dict:
        """Get live RL training telemetry."""
        with self.lock:
            total_eps = max(1, self.agent.episode_count)
            success_rate = (self.agent.success_count / total_eps) * 100.0
            avg_rew = (
                sum(self.agent.reward_history) / max(1, len(self.agent.reward_history))
                if self.agent.reward_history
                else 0.0
            )
            return {
                "is_training": self.is_training,
                "episodes": self.agent.episode_count,
                "success_count": self.agent.success_count,
                "collision_count": self.agent.collision_count,
                "success_rate_pct": round(success_rate, 1),
                "avg_reward": round(avg_rew, 1),
                "epsilon": round(self.agent.epsilon, 3),
                "last_action": self.last_action_name,
                "robot_pos": [round(self.env.robot_x, 2), round(self.env.robot_y, 2)],
                "goal_pos": [round(self.env.goal_x, 2), round(self.env.goal_y, 2)],
                "learned_states": len(self.agent.q_table),
                "reward_curve": list(self.agent.episode_rewards)[-40:],
            }

    def render_sim_bgr(self, size: int = 320) -> np.ndarray:
        """Render live simulation view of robot learning in map."""
        with self.lock:
            canvas = np.zeros((size, size, 3), dtype=np.uint8)
            # Background: dark slate #0b0e17
            canvas[:] = (23, 14, 11)

            def to_px(x: float, y: float) -> tuple[int, int]:
                px = int((x / self.env.width_m) * size)
                py = int(size - (y / self.env.height_m) * size)
                return max(0, min(size - 1, px)), max(0, min(size - 1, py))

            # Draw Obstacles (White blocks with red boundary)
            for ox1, oy1, ox2, oy2 in self.env.obstacles:
                p1 = to_px(ox1, oy2)
                p2 = to_px(ox2, oy1)
                cv2.rectangle(canvas, p1, p2, (55, 45, 38), -1)
                cv2.rectangle(canvas, p1, p2, (180, 80, 70), 2)

            # Draw Goal (Glowing Gold Target)
            gx, gy = to_px(self.env.goal_x, self.env.goal_y)
            cv2.circle(canvas, (gx, gy), 14, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (gx, gy), 16, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, "GOAL", (gx - 16, gy - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 215, 255), 1, cv2.LINE_AA)

            # Draw Robot Trail
            if len(self.robot_trail) >= 2:
                pts = [to_px(tx, ty) for tx, ty in self.robot_trail]
                for p1, p2 in zip(pts[:-1], pts[1:]):
                    cv2.line(canvas, p1, p2, (160, 90, 40), 1, cv2.LINE_AA)

            # Draw Laser Rays
            rx, ry = self.env.robot_x, self.env.robot_y
            rpx, rpy = to_px(rx, ry)
            rays = self.env.cast_laser_rays()
            for ang, d in zip(self.env.sensor_angles, rays):
                global_a = self.env.robot_theta + ang
                ex = rx + d * math.sin(global_a)
                ey = ry + d * math.cos(global_a)
                epx, epy = to_px(ex, ey)
                cv2.line(canvas, (rpx, rpy), (epx, epy), (40, 180, 100), 1, cv2.LINE_AA)

            # Draw Robot Body
            rad_px = int((self.env.robot_radius_m / self.env.width_m) * size)
            cv2.circle(canvas, (rpx, rpy), rad_px, (255, 200, 40), -1, cv2.LINE_AA)
            cv2.circle(canvas, (rpx, rpy), rad_px, (255, 255, 255), 1, cv2.LINE_AA)

            # Heading pointer
            hx = int(rpx + rad_px * 1.5 * math.sin(self.env.robot_theta))
            hy = int(rpy - rad_px * 1.5 * math.cos(self.env.robot_theta))
            cv2.line(canvas, (rpx, rpy), (hx, hy), (0, 0, 255), 2, cv2.LINE_AA)

            # HUD
            cv2.putText(
                canvas,
                f"EP:{self.agent.episode_count} | R:{self.last_reward:+.1f} | ACT:{self.last_action_name}",
                (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (74, 222, 128),
                1,
                cv2.LINE_AA,
            )
            return canvas


class RobotHardwareBridge:
    """Bridges high-level decisions to physical robot hardware (ESP32 / Arduino / RPi)."""

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 115200):
        self.port = port
        self.baudrate = baudrate
        self.serial_conn = None
        self.is_connected = False
        self.last_cmd = "STOP"

    def connect(self) -> bool:
        """Attempt connection to serial motor controller."""
        try:
            import serial
            self.serial_conn = serial.Serial(self.port, self.baudrate, timeout=0.1)
            self.is_connected = True
            print(f"[Hardware] Connected to robot on {self.port}!")
            return True
        except Exception as e:
            self.is_connected = False
            return False

    def send_action(self, action_name: str) -> dict:
        """Convert action into differential drive PWM speeds: left_pwm, right_pwm."""
        # Standard PWM values (-255 to +255)
        if action_name == "FORWARD":
            left_pwm, right_pwm = 200, 200
        elif action_name == "TURN_LEFT":
            left_pwm, right_pwm = -140, 140
        elif action_name == "TURN_RIGHT":
            left_pwm, right_pwm = 140, -140
        elif action_name == "FORWARD_LEFT":
            left_pwm, right_pwm = 120, 210
        elif action_name == "FORWARD_RIGHT":
            left_pwm, right_pwm = 210, 120
        elif action_name == "REVERSE":
            left_pwm, right_pwm = -160, -160
        else:
            left_pwm, right_pwm = 0, 0

        packet = f"{left_pwm},{right_pwm}\n"
        if self.is_connected and self.serial_conn is not None:
            try:
                self.serial_conn.write(packet.encode("ascii"))
            except Exception:
                self.is_connected = False

        self.last_cmd = action_name
        return {
            "action": action_name,
            "left_pwm": left_pwm,
            "right_pwm": right_pwm,
            "connected": self.is_connected,
        }
