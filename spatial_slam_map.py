"""
2D Metric SLAM Occupancy Grid, Semantic Landmark Memory & A* Navigation
=======================================================================
Gives the robot spatial awareness and navigation autonomy:
  1. 2D Metric Occupancy Grid Map: Maintains real-world coordinates (X, Y in meters)
     representing Free (0.0), Occupied (1.0), and Unknown (0.5) space.
  2. Semantic Landmark Anchoring: When an object is detected (e.g. "chair", "water bottle",
     "laptop", "dock/home"), its 3D world coordinate is anchored to the global map.
  3. A* Path Planning: Computes collision-free shortest paths with obstacle inflation.
  4. Point-to-Point Task Execution & Return-to-Home:
     Allows the robot to navigate to any recognized object, perform a task,
     and reliably return back to (0, 0) Home without getting lost.
"""

from dataclasses import dataclass, field
import heapq
import math
import time
import cv2
import numpy as np


@dataclass
class MapObject:
    name: str
    track_id: int
    x: float        # Metric X coordinate (meters, East/Right)
    y: float        # Metric Y coordinate (meters, North/Forward)
    last_seen: float
    confidence: float
    closeness: float
    count: int = 1


class SpatialSLAMMap:
    """Real-time 2D Metric Occupancy Grid SLAM & Semantic Spatial Memory."""

    def __init__(
        self,
        map_size_m: float = 12.0,      # 12x12 meter environment
        resolution_m: float = 0.06,    # 6 cm per grid cell (200x200 grid)
    ):
        self.map_size_m = map_size_m
        self.resolution_m = resolution_m
        self.grid_dim = int(map_size_m / resolution_m)
        self.origin_cell = self.grid_dim // 2  # (0, 0) in world is center cell

        # Grid cells: 0.5 = Unknown, 0.0 = Free, 1.0 = Occupied
        self.grid = np.full((self.grid_dim, self.grid_dim), 0.5, dtype=np.float32)

        # Robot Pose: x (m), y (m), theta (radians, 0 = forward along +Y)
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0

        # Odometry / Motion history
        self.trajectory: list[tuple[float, float]] = [(0.0, 0.0)]
        self.home_pose = (0.0, 0.0, 0.0)

        # Semantic Landmarks
        self.landmarks: dict[str, MapObject] = {}

        # Active Navigation Plan
        self.active_path: list[tuple[float, float]] = []
        self.nav_status: str = "IDLE"
        self.target_name: str = ""

        # Pre-clear initial home radius
        self._clear_disk(0.0, 0.0, radius_m=0.45)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        """Convert world coordinates (meters) to grid indices (col, row)."""
        gx = int(self.origin_cell + (x / self.resolution_m))
        gy = int(self.origin_cell - (y / self.resolution_m))  # Y goes up in world, down in image
        return (
            max(0, min(self.grid_dim - 1, gx)),
            max(0, min(self.grid_dim - 1, gy)),
        )

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        """Convert grid indices (col, row) to world coordinates (meters)."""
        x = (gx - self.origin_cell) * self.resolution_m
        y = (self.origin_cell - gy) * self.resolution_m
        return round(x, 3), round(y, 3)

    def _clear_disk(self, x: float, y: float, radius_m: float) -> None:
        gx, gy = self.world_to_grid(x, y)
        r_cells = int(radius_m / self.resolution_m)
        y_indices, x_indices = np.ogrid[:self.grid_dim, :self.grid_dim]
        dist_sq = (x_indices - gx) ** 2 + (y_indices - gy) ** 2
        mask = dist_sq <= (r_cells ** 2)
        self.grid[mask] = np.minimum(self.grid[mask], 0.05)

    def update_odometry(self, dx: float, dy: float, dtheta: float) -> None:
        """Update robot pose from wheel odometry or visual ego-motion."""
        # Rotate delta into global frame
        cos_t = math.cos(self.robot_theta)
        sin_t = math.sin(self.robot_theta)
        self.robot_x += (dx * cos_t - dy * sin_t)
        self.robot_y += (dx * sin_t + dy * cos_t)
        self.robot_theta = (self.robot_theta + dtheta) % (2 * math.pi)

        # Record trajectory
        if not self.trajectory or math.hypot(self.robot_x - self.trajectory[-1][0], self.robot_y - self.trajectory[-1][1]) > 0.05:
            self.trajectory.append((round(self.robot_x, 3), round(self.robot_y, 3)))
            if len(self.trajectory) > 500:
                self.trajectory = self.trajectory[-500:]

        # Mark current robot footprint as free space
        self._clear_disk(self.robot_x, self.robot_y, radius_m=0.20)

    def integrate_depth_scan(self, depth_map: np.ndarray, fov_deg: float = 70.0, num_rays: int = 28) -> None:
        """
        Project monocular/laser depth columns into 2D occupancy grid rays.
        Rays clear free space up to detected obstacles.
        """
        if depth_map is None or depth_map.size == 0:
            return

        dh, dw = depth_map.shape[:2]
        half_fov = math.radians(fov_deg * 0.5)
        angles = np.linspace(-half_fov, half_fov, num_rays)
        col_indices = np.linspace(0, dw - 1, num_rays, dtype=int)

        rx, ry = self.robot_x, self.robot_y
        rgx, rgy = self.world_to_grid(rx, ry)

        # Mid-band horizontal scan to avoid ceiling and floor plane
        band_y1 = int(dh * 0.40)
        band_y2 = int(dh * 0.65)

        for ang, col in zip(angles, col_indices):
            col_strip = depth_map[band_y1:band_y2, max(0, col - 2):min(dw, col + 3)]
            if col_strip.size == 0:
                continue

            raw_depth = float(np.percentile(col_strip, 65))
            # Convert raw Depth Anything V2 value to metric distance (m)
            dist_m = float(np.clip(2.45 / (max(0.12, raw_depth) + 0.15), 0.30, 4.5))

            # Ray endpoint in world frame
            ray_theta = self.robot_theta + ang
            end_x = rx + dist_m * math.sin(ray_theta)
            end_y = ry + dist_m * math.cos(ray_theta)
            egx, egy = self.world_to_grid(end_x, end_y)

            # Bresenham raycasting
            self._trace_ray(rgx, rgy, egx, egy, is_obstacle=(dist_m < 3.8))

    def _trace_ray(self, x0: int, y0: int, x1: int, y1: int, is_obstacle: bool) -> None:
        """Trace a ray on the grid clearing free space and marking obstacles at the end."""
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        curr_x, curr_y = x0, y0
        steps = 0
        max_steps = max(dx, dy)

        while True:
            if 0 <= curr_x < self.grid_dim and 0 <= curr_y < self.grid_dim:
                if steps < max_steps:
                    # Free space along the ray
                    self.grid[curr_y, curr_x] = max(0.0, self.grid[curr_y, curr_x] * 0.75)
                elif is_obstacle:
                    # Occupied obstacle at endpoint
                    self.grid[curr_y, curr_x] = min(1.0, self.grid[curr_y, curr_x] * 0.4 + 0.6)

            if curr_x == x1 and curr_y == y1:
                break

            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                curr_x += sx
            if e2 < dx:
                err += dx
                curr_y += sy
            steps += 1

    def update_landmarks(self, tracked_objects: list[dict], frame_w: int = 1280, fov_deg: float = 70.0) -> None:
        """Anchor detected objects to global metric world coordinates (X, Y)."""
        now = time.time()
        half_fov = math.radians(fov_deg * 0.5)

        for obj in tracked_objects:
            lbl = obj.get("label", "").lower().strip()
            if not lbl or lbl in ("clothing", "reflection", "photo_or_screen"):
                continue

            # Object bearing relative to camera optical axis
            bx1, by1, bx2, by2 = obj["box"]
            bcx = (bx1 + bx2) * 0.5
            norm_x = (bcx / max(1.0, float(frame_w))) * 2.0 - 1.0  # -1.0 to +1.0
            bearing = norm_x * half_fov

            # Distance in meters
            dist_m = float(obj.get("metric_dist_m", 1.5))
            if dist_m <= 0.15 or dist_m > 7.0:
                continue

            # Project into world frame
            global_angle = self.robot_theta + bearing
            obj_x = self.robot_x + dist_m * math.sin(global_angle)
            obj_y = self.robot_y + dist_m * math.cos(global_angle)

            key = f"{lbl}_{obj.get('track_id', 1)}"
            if key not in self.landmarks:
                self.landmarks[key] = MapObject(
                    name=lbl,
                    track_id=obj.get("track_id", 1),
                    x=round(obj_x, 3),
                    y=round(obj_y, 3),
                    last_seen=now,
                    confidence=float(obj.get("confidence", 0.5)),
                    closeness=float(obj.get("closeness", 50)),
                )
            else:
                lm = self.landmarks[key]
                # Smooth landmark position via running filter
                alpha = 0.25
                lm.x = round((1 - alpha) * lm.x + alpha * obj_x, 3)
                lm.y = round((1 - alpha) * lm.y + alpha * obj_y, 3)
                lm.last_seen = now
                lm.confidence = max(lm.confidence, float(obj.get("confidence", 0.5)))
                lm.closeness = float(obj.get("closeness", 50))
                lm.count += 1

    # ── A* Collision-Free Path Planning ─────────────────────────────────────
    def plan_path(
        self,
        start_world: tuple[float, float],
        goal_world: tuple[float, float],
        inflation_radius_m: float = 0.20,
    ) -> list[tuple[float, float]]:
        """
        A* algorithm with obstacle cost inflation.
        Returns ordered list of waypoints [(x, y), ...] from start to goal in meters.
        """
        sgx, sgy = self.world_to_grid(*start_world)
        ggx, ggy = self.world_to_grid(*goal_world)

        if sgx == ggx and sgy == ggy:
            return [goal_world]

        # Inflate obstacles using binary dilation
        obstacle_mask = (self.grid > 0.65).astype(np.uint8)
        kernel_size = max(3, int(inflation_radius_m / self.resolution_m) * 2 + 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        inflated = cv2.dilate(obstacle_mask, kernel)

        # Ensure start and goal cells are not considered impassable
        inflated[sgy, sgx] = 0
        inflated[ggy, ggx] = 0

        # 8-connected neighbors with costs
        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (-1, -1, 1.414), (1, -1, 1.414), (-1, 1, 1.414),
        ]

        open_set: list[tuple[float, int, int]] = []
        heapq.heappush(open_set, (0.0, sgx, sgy))

        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {(sgx, sgy): 0.0}

        def heuristic(ax: int, ay: int, bx: int, by: int) -> float:
            return math.hypot(ax - bx, ay - by)

        found = False
        iterations = 0
        max_iters = 8000

        while open_set and iterations < max_iters:
            iterations += 1
            _, cx, cy = heapq.heappop(open_set)

            if cx == ggx and cy == ggy:
                found = True
                break

            current_g = g_score.get((cx, cy), float("inf"))

            for dx, dy, cost in neighbors:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < self.grid_dim and 0 <= ny < self.grid_dim):
                    continue
                if inflated[ny, nx] == 1:
                    continue  # Blocked by obstacle or safety padding

                tentative_g = current_g + cost
                if tentative_g < g_score.get((nx, ny), float("inf")):
                    came_from[(nx, ny)] = (cx, cy)
                    g_score[(nx, ny)] = tentative_g
                    f_score = tentative_g + heuristic(nx, ny, ggx, ggy)
                    heapq.heappush(open_set, (f_score, nx, ny))

        if not found:
            return []

        # Reconstruct path and smooth waypoints
        path_cells: list[tuple[int, int]] = []
        curr = (ggx, ggy)
        while curr in came_from:
            path_cells.append(curr)
            curr = came_from[curr]
        path_cells.append((sgx, sgy))
        path_cells.reverse()

        # Subsample / smooth waypoints (every 3rd or 4th cell)
        stride = max(1, int(0.18 / self.resolution_m))
        waypoints: list[tuple[float, float]] = []
        for i in range(0, len(path_cells), stride):
            wx, wy = self.grid_to_world(*path_cells[i])
            waypoints.append((wx, wy))
        if path_cells:
            final_w = self.grid_to_world(*path_cells[-1])
            if not waypoints or waypoints[-1] != final_w:
                waypoints.append(final_w)

        return waypoints

    def navigate_to_object(self, object_label: str) -> bool:
        """Find the nearest instance of object_label and plan A* route."""
        matches = [
            (lm, math.hypot(lm.x - self.robot_x, lm.y - self.robot_y))
            for lm in self.landmarks.values()
            if object_label.lower() in lm.name.lower()
        ]
        if not matches:
            self.nav_status = f"FAILED: '{object_label}' not in memory"
            return False

        matches.sort(key=lambda item: item[1])
        target_lm, _ = matches[0]

        # Stop 0.45m in front of the object
        dx = self.robot_x - target_lm.x
        dy = self.robot_y - target_lm.y
        dist = math.hypot(dx, dy)
        if dist > 0.45:
            goal_x = target_lm.x + (dx / dist) * 0.40
            goal_y = target_lm.y + (dy / dist) * 0.40
        else:
            goal_x, goal_y = target_lm.x, target_lm.y

        path = self.plan_path((self.robot_x, self.robot_y), (goal_x, goal_y))
        if path:
            self.active_path = path
            self.target_name = target_lm.name
            self.nav_status = f"NAVIGATING to {target_lm.name} ({len(path)} waypoints)"
            return True
        else:
            self.nav_status = f"PATH BLOCKED to {target_lm.name}"
            return False

    def return_to_home(self) -> bool:
        """Plan A* path to safely return back to Home origin (0, 0)."""
        path = self.plan_path((self.robot_x, self.robot_y), (0.0, 0.0))
        if path:
            self.active_path = path
            self.target_name = "HOME_DOCK"
            self.nav_status = f"RETURNING HOME ({len(path)} waypoints)"
            return True
        else:
            self.nav_status = "PATH HOME BLOCKED"
            return False

    def step_navigation(self) -> dict:
        """
        Execute one controller step along the active A* path.
        Returns motor steering recommendation:
          {action, linear_v, angular_w, remaining_m, status}
        """
        if not self.active_path:
            return {"action": "STOP", "linear_v": 0.0, "angular_w": 0.0, "status": self.nav_status}

        gx, gy = self.active_path[0]
        dx = gx - self.robot_x
        dy = gy - self.robot_y
        dist = math.hypot(dx, dy)

        # Waypoint reached threshold (15 cm)
        if dist < 0.15:
            self.active_path.pop(0)
            if not self.active_path:
                self.nav_status = f"ARRIVED at {self.target_name}!"
                return {"action": "ARRIVED", "linear_v": 0.0, "angular_w": 0.0, "status": self.nav_status}

        # Desired heading to current waypoint
        # Convention: theta=0 along +Y (forward), +X is right (East)
        target_heading = math.atan2(dx, dy)
        heading_error = (target_heading - self.robot_theta + math.pi) % (2 * math.pi) - math.pi

        if abs(heading_error) > math.radians(25.0):
            # Rotate in place
            ang_v = 0.6 if heading_error > 0 else -0.6
            action = "TURN_RIGHT" if heading_error > 0 else "TURN_LEFT"
            lin_v = 0.0
        else:
            # Drive forward while gently steering
            lin_v = 0.22
            ang_v = float(np.clip(heading_error * 0.8, -0.4, 0.4))
            action = "FORWARD"

        return {
            "action": action,
            "linear_v": lin_v,
            "angular_w": ang_v,
            "heading_error_deg": round(math.degrees(heading_error), 1),
            "remaining_dist_m": round(dist, 2),
            "target": self.target_name,
            "status": self.nav_status,
        }

    # ── Map Visualizer ──────────────────────────────────────────────────────
    def render_map_bgr(self, output_size: int = 320) -> np.ndarray:
        """Render a clean 2D top-down tactical SLAM visualization."""
        # 1. Base occupancy: 0.5=dark slate, 0.0=free deep blue, 1.0=white walls
        grid_norm = np.clip(self.grid, 0.0, 1.0)
        # BGR Canvas
        canvas = np.zeros((self.grid_dim, self.grid_dim, 3), dtype=np.uint8)
        
        # Free space: dark navy (#111827)
        free_mask = grid_norm < 0.25
        canvas[free_mask] = (39, 24, 17)

        # Unknown space: medium slate (#1e293b)
        unknown_mask = (grid_norm >= 0.25) & (grid_norm < 0.65)
        canvas[unknown_mask] = (43, 31, 22)

        # Obstacles / Walls: crisp white-cyan (#f8fafc)
        wall_mask = grid_norm >= 0.65
        canvas[wall_mask] = (255, 255, 255)

        # 2. Draw Trajectory Trail
        if len(self.trajectory) >= 2:
            pts = [self.world_to_grid(tx, ty) for tx, ty in self.trajectory]
            for p1, p2 in zip(pts[:-1], pts[1:]):
                cv2.line(canvas, p1, p2, (180, 100, 30), 1, cv2.LINE_AA)

        # 3. Draw Home Dock (Blue Square)
        hgx, hgy = self.world_to_grid(0.0, 0.0)
        cv2.rectangle(canvas, (hgx - 4, hgy - 4), (hgx + 4, hgy + 4), (255, 120, 0), -1)

        # 4. Draw Active A* Path (Neon Green Polyline)
        if self.active_path:
            path_pts = [self.world_to_grid(self.robot_x, self.robot_y)] + [
                self.world_to_grid(px, py) for px, py in self.active_path
            ]
            for p1, p2 in zip(path_pts[:-1], path_pts[1:]):
                cv2.line(canvas, p1, p2, (50, 240, 70), 2, cv2.LINE_AA)

        # 5. Draw Discovered Semantic Landmarks (Gold / Yellow dots)
        for lm in self.landmarks.values():
            lgx, lgy = self.world_to_grid(lm.x, lm.y)
            cv2.circle(canvas, (lgx, lgy), 4, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.circle(canvas, (lgx, lgy), 6, (0, 180, 220), 1, cv2.LINE_AA)

        # 6. Draw Robot Triangle & Heading Cone
        rgx, rgy = self.world_to_grid(self.robot_x, self.robot_y)
        heading = self.robot_theta
        nose_len = 8.0
        wing_len = 6.0
        wing_ang = math.radians(140.0)

        # Nose tip
        nx = int(rgx + nose_len * math.sin(heading))
        ny = int(rgy - nose_len * math.cos(heading))
        # Left wing
        lx = int(rgx + wing_len * math.sin(heading - wing_ang))
        ly = int(rgy - wing_len * math.cos(heading - wing_ang))
        # Right wing
        rx = int(rgx + wing_len * math.sin(heading + wing_ang))
        ry = int(rgy - wing_len * math.cos(heading + wing_ang))

        triangle = np.array([[nx, ny], [lx, ly], [rx, ry]], dtype=np.int32)
        cv2.fillPoly(canvas, [triangle], (0, 240, 255))
        cv2.polylines(canvas, [triangle], True, (255, 255, 255), 1, cv2.LINE_AA)

        # Resize to clean output size
        resized = cv2.resize(canvas, (output_size, output_size), interpolation=cv2.INTER_NEAREST)

        # Add HUD overlay text
        cv2.putText(
            resized,
            f"POSE: ({self.robot_x:+.2f}m, {self.robot_y:+.2f}m) | OBJ: {len(self.landmarks)}",
            (8, output_size - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (200, 240, 255),
            1,
            cv2.LINE_AA,
        )
        return resized
