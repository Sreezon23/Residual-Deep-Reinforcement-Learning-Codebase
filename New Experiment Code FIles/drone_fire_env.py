import numpy as np
import gymnasium as gym
from gymnasium import spaces


class DynamicFireEnv(gym.Env):

    metadata = {"render.modes": []}

    def __init__(self, num_drones=2, num_obstacles=3, difficulty_level="easy", max_steps=600, 
                 world_size=15.0, max_drones=10, cluster_mode=False, cluster_prefer_three=True, 
                 formation_spacing=None, formation_gain=0.6, seed=None,
                 sensor_dropout_p=0.0, sensor_dropout_duration_range=(3, 8),
                 sensor_dropout_mode="stale",
                 apf_enabled=False, k_att=1.0, k_rep=0.5, apf_d_safe=None,
                 apf_include_drone_repulsion=True, apf_blend_weight=None,
                 formation_blend_weight=0.0, rl_action_scale=None,
                 eval_continue_after_quorum=False,
                 apf_respects_occlusion=True):
        super().__init__()
        assert 1 <= num_drones <= max_drones
        self.num_drones = int(num_drones)
        self.max_drones = int(max_drones)
        self.num_obstacles = int(num_obstacles)
        self.difficulty_level = difficulty_level
        self.max_steps = int(max_steps)
        self.world_size = float(world_size)
        self.eval_continue_after_quorum = bool(eval_continue_after_quorum)
        self.apf_respects_occlusion = bool(apf_respects_occlusion)
        self._quorum_achieved = False
        self._quorum_step = None
        self._strict_achieved = False
        
        # Telemetry tracking for collision types and timing
        self.last_collision_type = "none"
        self.last_collision_timing = "none"
        self.drone_drone_collisions_count = 0
        self.obstacle_collisions_count = 0
        
        self.fire_growth_rate = 0.003 * self.world_size / 15.0
        self.step_size = 0.08 * self.world_size / 15.0
        self.max_speed = 1.2 * self.world_size / 15.0
        
        base_collision = 0.6
        self.collision_threshold = base_collision * (1.0 + 0.15 * np.log(max(self.world_size / 15.0, 0.1)))
        
        self.safe_radius = 0.05 * self.world_size
        self.fire_proximity_threshold = 0.1 * self.world_size
        self.success_alt_min = 0.02 * self.world_size
        self.success_alt_max = 0.4 * self.world_size
        
        difficulty_noise_scale = {"easy": 0.5, "medium": 1.0, "hard": 1.5, "expert": 2.0}
        noise_scale = difficulty_noise_scale.get(difficulty_level, 1.0)
        self.obs_noise_std = 0.003 * self.world_size / 15.0 * noise_scale
        
        assert 0.0 <= sensor_dropout_p <= 1.0, "sensor_dropout_p must be in [0, 1]"
        assert sensor_dropout_mode in ("stale", "zero", "blackout"), "sensor_dropout_mode must be 'stale', 'zero', or 'blackout'"
        self.sensor_dropout_p = float(sensor_dropout_p)
        self.sensor_dropout_duration_range = sensor_dropout_duration_range
        self.sensor_dropout_mode = sensor_dropout_mode
        self.fire_occluded = bool(sensor_dropout_mode == "blackout" and sensor_dropout_p > 0.0)
        self._occlusion_steps_left = 0
        self._clear_steps_left = 0
        self.np_random = np.random.RandomState(seed if seed is not None else 42)
        self.dropout_random = np.random.RandomState((seed if seed is not None else 42) + 777777)

        self.apf_enabled = bool(apf_enabled)
        self.k_att = float(k_att)
        self.k_rep = float(k_rep)
        self.apf_d_safe = float(apf_d_safe) if apf_d_safe is not None else (0.05 * self.world_size)
        self.apf_include_drone_repulsion = bool(apf_include_drone_repulsion)
        self.apf_blend_weight = float(apf_blend_weight) if apf_blend_weight is not None else (1.0 if self.apf_enabled else 0.0)
        self.rl_action_scale = float(rl_action_scale) if rl_action_scale is not None else (0.25 if self.apf_enabled else 1.0)
        self.formation_blend_weight = float(formation_blend_weight)
        
        self.wind_strength = 2.0 * self.world_size / 15.0
        self.gust_steps = 0
        self.gust_duration_range = (int(40 * self.world_size / 15.0), int(80 * self.world_size / 15.0))
        
        self.cluster_mode = bool(cluster_mode)
        self.cluster_prefer_three = bool(cluster_prefer_three)
        self.formation_spacing = 0.08 * self.world_size if formation_spacing is None else float(formation_spacing)
        self.formation_gain = float(formation_gain)
        self.cluster_assignments = []
        self.cluster_leaders = []
        self.cluster_offsets = {}
        
        self._apply_difficulty_settings()
        self.np_random = np.random.RandomState(seed)
        
        obs_dim = 13 * self.max_drones + 1
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.max_drones * 3,), dtype=np.float32)
        self.reset(seed=seed)

    def _apply_difficulty_settings(self):
        scale = self.world_size / 15.0
        if self.difficulty_level == "easy":
            self.success_bonus = 60.0 * scale
            self.collision_penalty = -30.0 * scale
            self.time_penalty_per_step = -0.001 * scale
            self.progress_reward_scale = 1.0 * scale
            self.proximity_reward_scale = 0.6 * scale
        elif self.difficulty_level == "medium":
            self.success_bonus = 80.0 * scale
            self.collision_penalty = -35.0 * scale
            self.time_penalty_per_step = -0.0015 * scale
            self.progress_reward_scale = 1.2 * scale
            self.proximity_reward_scale = 0.8 * scale
        elif self.difficulty_level == "hard":
            self.success_bonus = 100.0 * scale
            self.collision_penalty = -40.0 * scale
            self.time_penalty_per_step = -0.002 * scale
            self.progress_reward_scale = 1.4 * scale
            self.proximity_reward_scale = 1.0 * scale
        else:
            self.success_bonus = 120.0 * scale
            self.collision_penalty = -50.0 * scale
            self.time_penalty_per_step = -0.002 * scale
            self.progress_reward_scale = 1.6 * scale
            self.proximity_reward_scale = 1.2 * scale
        
        self.reward_clip_min = -2.0 * scale
        self.reward_clip_max = 3.0 * scale
        self.final_clip_min = -250.0 * scale
        self.final_clip_max = 180.0 * scale
        self.obstacle_density = float(self.num_obstacles) / (max(1.0, self.world_size ** 2))

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random = np.random.RandomState(seed)
            self.dropout_random = np.random.RandomState(seed + 777777)
        self.step_count = 0
        self._quorum_achieved = False
        self._quorum_step = None
        self._strict_achieved = False
        self.fire_position = self.np_random.uniform(-1.5, 1.5, size=3) * (self.world_size / 15.0)
        self.fire_position[2] = max(0.0, self.fire_position[2])
        
        self.drone_positions = np.zeros((self.max_drones, 3), dtype=np.float32)
        self.drone_velocities = np.zeros((self.max_drones, 3), dtype=np.float32)
        
        min_distance = 0.35 * self.world_size + self.num_drones * 0.01 * self.world_size
        max_distance = 0.53 * self.world_size + self.num_drones * 0.01 * self.world_size
        
        for i in range(self.num_drones):
            angle = self.np_random.uniform(0.0, 2.0 * np.pi)
            distance = self.np_random.uniform(min_distance, max_distance)
            self.drone_positions[i, 0] = self.fire_position[0] + distance * np.cos(angle)
            self.drone_positions[i, 1] = self.fire_position[1] + distance * np.sin(angle)
            self.drone_positions[i, 2] = self.np_random.uniform(0.06 * self.world_size, 0.2 * self.world_size)
        
        self._ensure_drone_spacing()
        
        if self.cluster_mode:
            self._build_clusters()
            self._compute_cluster_offsets()
        
        self.fire_size = 1.0
        self.dynamic_obstacles = self._place_obstacles_safely().astype(np.float32)
        self.previous_positions = self.drone_positions.copy()
        self.previous_fire_distances = np.array(
            [np.linalg.norm(self.drone_positions[i] - self.fire_position) for i in range(self.num_drones)],
            dtype=np.float32
        )
        self.initial_avg_distance = float(np.mean(self.previous_fire_distances) if self.previous_fire_distances.size > 0 else 0.0)
        self.last_collision_type = "none"
        self.last_collision_timing = "none"
        self._reset_gust()

        if self.sensor_dropout_mode == "blackout" and self.sensor_dropout_p > 0.0:
            self.fire_occluded = True
            self._occlusion_steps_left = 999999
            self._clear_steps_left = 0
        else:
            self.fire_occluded = False
            self._occlusion_steps_left = 0
            self._clear_steps_left = 0
        self._last_rel_fire = np.zeros((self.max_drones, 3), dtype=np.float32)
        for i in range(self.num_drones):
            self._last_rel_fire[i] = ((self.fire_position - self.drone_positions[i]) / max(1.0, self.world_size)).astype(np.float32)

        obs = self._get_obs()
        return obs, {}

    def _update_sensor_occlusion(self):
        if self.sensor_dropout_p <= 0.0:
            self.fire_occluded = False
            return

        if self.sensor_dropout_mode == "blackout":
            self.fire_occluded = True
            return

        lo, hi = self.sensor_dropout_duration_range

        if self.fire_occluded:
            self._occlusion_steps_left -= 1
            if self._occlusion_steps_left <= 0:
                self.fire_occluded = False
                self._clear_steps_left = int(self.dropout_random.randint(lo, hi + 1))
        else:
            self._clear_steps_left -= 1
            if self._clear_steps_left <= 0:
                if self.dropout_random.uniform() < self.sensor_dropout_p:
                    self.fire_occluded = True
                    self._occlusion_steps_left = int(self.dropout_random.randint(lo, hi + 1))
                else:
                    self._clear_steps_left = int(self.dropout_random.randint(lo, hi + 1))

    def _ensure_drone_spacing(self):
        min_spacing = 2.5 * self.world_size / 15.0
        for i in range(self.num_drones):
            for j in range(i + 1, self.num_drones):
                vec = self.drone_positions[j] - self.drone_positions[i]
                dist = np.linalg.norm(vec)
                if dist < min_spacing and dist > 1e-6:
                    direction = vec / (dist + 1e-9)
                    self.drone_positions[j] = self.drone_positions[i] + direction * (min_spacing + 0.5)

    def _place_obstacles_safely(self):
        obstacles = np.zeros((self.num_obstacles, 3), dtype=np.float32)
        min_dist_from_fire = 0.2 * self.world_size
        for i in range(self.num_obstacles):
            attempts = 0
            while attempts < 100:
                pos = self.np_random.uniform(-self.world_size / 3.0, self.world_size / 3.0, size=3)
                pos[2] = abs(pos[2]) + 0.5
                if np.linalg.norm(pos - self.fire_position) > min_dist_from_fire:
                    obstacles[i] = pos
                    break
                attempts += 1
            else:
                pos = self.np_random.uniform(-self.world_size / 3.0, self.world_size / 3.0, size=3)
                pos[2] = abs(pos[2]) + 0.5
                obstacles[i] = pos
        return obstacles

    def _reset_gust(self):
        self.wind_speed = float(self.np_random.uniform(0.0, 0.6 * self.wind_strength))
        self.wind_direction = float(self.np_random.uniform(0.0, 360.0))
        self.gust_steps = int(self.np_random.randint(self.gust_duration_range[0], 
                                                      max(self.gust_duration_range[1], self.gust_duration_range[0] + 1)))

    def _advance_fire(self):
        if self.gust_steps <= 0:
            self._reset_gust()
        drift_xy = np.array([np.sin(np.radians(self.wind_direction)), np.cos(np.radians(self.wind_direction)), 0.0]) * self.wind_speed * 0.01
        jitter = self.np_random.uniform(-0.015, 0.015, size=3)
        self.fire_position += drift_xy + jitter
        self.fire_position[2] = max(0.0, self.fire_position[2])
        self.gust_steps -= 1

    def _build_clusters(self):
        ids = list(range(self.num_drones))
        clusters = []
        n = self.num_drones
        idx = 0
        while n > 0:
            if self.cluster_prefer_three and n >= 3:
                size = 3
            elif n >= 2:
                size = 2
            else:
                size = 1
            clusters.append(ids[idx: idx + size])
            idx += size
            n -= size
        self.cluster_assignments = clusters
        self.cluster_leaders = [c[0] for c in clusters]

    def _compute_cluster_offsets(self):
        self.cluster_offsets = {}
        sp = float(self.formation_spacing)
        for c in self.cluster_assignments:
            leader = c[0]
            self.cluster_offsets[leader] = np.zeros(3, dtype=np.float32)
            if len(c) >= 2:
                self.cluster_offsets[c[1]] = np.array([sp, 0.0, 0.0], dtype=np.float32)
            if len(c) >= 3:
                self.cluster_offsets[c[2]] = np.array([0.0, sp, 0.0], dtype=np.float32)

    def _apply_formation_forces(self):
        if not self.cluster_mode:
            return np.zeros((self.max_drones, 3), dtype=np.float32)
        
        formation_forces = np.zeros((self.max_drones, 3), dtype=np.float32)
        for cluster in self.cluster_assignments:
            leader_id = cluster[0]
            leader_pos = self.drone_positions[leader_id].copy()
            leader_to_fire = np.linalg.norm(leader_pos - self.fire_position) + 1e-8
            
            decay_distance = self.world_size * 0.8
            formation_strength = self.formation_gain * (0.3 + 0.7 * np.exp(-leader_to_fire / decay_distance))
            
            for drone_id in cluster:
                if drone_id == leader_id:
                    continue
                desired_offset = self.cluster_offsets.get(drone_id, np.zeros(3, dtype=np.float32))
                actual_offset = self.drone_positions[drone_id] - leader_pos
                error = desired_offset - actual_offset
                formation_forces[drone_id] = error * formation_strength
        return formation_forces

    def _compute_apf_forces(self):
        forces = np.zeros((self.max_drones, 3), dtype=np.float32)
        if not self.apf_enabled:
            return forces

        d_safe = self.apf_d_safe if self.apf_d_safe is not None else self.safe_radius
        d_safe = max(float(d_safe), 1e-6)

        for i in range(self.num_drones):
            pos = self.drone_positions[i]

            if self.apf_respects_occlusion and self.fire_occluded:
                if self.sensor_dropout_mode == "zero":
                    to_goal = np.zeros(3, dtype=np.float32)
                else:
                    to_goal = self._last_rel_fire[i] * max(1.0, self.world_size)
            else:
                to_goal = self.fire_position - pos

            dist_to_goal = float(np.linalg.norm(to_goal)) + 1e-8
            if dist_to_goal > 1e-6 and not (self.apf_respects_occlusion and self.fire_occluded and self.sensor_dropout_mode == "zero"):
                f_att = self.k_att * (to_goal / dist_to_goal)
            else:
                f_att = np.zeros(3, dtype=np.float32)

            f_rep = np.zeros(3, dtype=np.float32)

            if self.dynamic_obstacles is not None and len(self.dynamic_obstacles) > 0:
                diffs = pos - self.dynamic_obstacles
                dists = np.linalg.norm(diffs, axis=1)
                for j in np.where(dists < d_safe)[0]:
                    d = max(float(dists[j]), 1e-3)
                    direction = diffs[j] / d
                    magnitude = self.k_rep * (1.0 / d - 1.0 / d_safe) * (1.0 / (d ** 2))
                    f_rep += magnitude * direction

            if self.apf_include_drone_repulsion and self.num_drones > 1:
                for j in range(self.num_drones):
                    if j == i:
                        continue
                    diff = pos - self.drone_positions[j]
                    d = float(np.linalg.norm(diff))
                    if 1e-6 < d < d_safe:
                        direction = diff / d
                        magnitude = self.k_rep * (1.0 / d - 1.0 / d_safe) * (1.0 / (d ** 2))
                        f_rep += magnitude * direction

            total = f_att + f_rep
            norm = float(np.linalg.norm(total))
            if norm > 1.0:
                total = total / (norm + 1e-9)
            forces[i] = total.astype(np.float32)

        return forces

    def _nearest_obstacle_vectors(self):
        rel_vecs = np.zeros((self.max_drones, 3), dtype=np.float32)
        dists = np.full(self.max_drones, self.world_size * 2.0, dtype=np.float32)
        if self.dynamic_obstacles is None or len(self.dynamic_obstacles) == 0:
            return rel_vecs, dists
        for i in range(self.num_drones):
            diffs = self.dynamic_obstacles - self.drone_positions[i]
            ds = np.linalg.norm(diffs, axis=1)
            idx = int(np.argmin(ds))
            rel_vecs[i] = diffs[idx]
            dists[i] = ds[idx]
        return rel_vecs, dists

    def _get_obs(self):
        M = self.max_drones
        obs = np.zeros(13 * M + 1, dtype=np.float32)
        obs[0: M * 3] = (self.drone_positions.flatten() / max(1.0, self.world_size)).astype(np.float32)
        obs[M * 3: M * 6] = (self.drone_velocities.flatten() / max(1e-6, self.max_speed)).astype(np.float32)
        
        rel_fire = np.zeros(M * 3, dtype=np.float32)
        for i in range(self.num_drones):
            true_rel = ((self.fire_position - self.drone_positions[i]) / max(1.0, self.world_size)).astype(np.float32)
            if self.fire_occluded:
                if self.sensor_dropout_mode == "zero":
                    rel = np.zeros(3, dtype=np.float32)
                else:
                    rel = self._last_rel_fire[i]
            else:
                rel = true_rel
                self._last_rel_fire[i] = true_rel
            rel_fire[i * 3: (i + 1) * 3] = rel
        obs[M * 6: M * 9] = rel_fire
        obs[M * 9] = np.clip(self.fire_size / max(1.0, self.world_size), -1.0, 1.0)
        
        rel_obs_vecs, rel_obs_d = self._nearest_obstacle_vectors()
        obs[M * 9 + 1: M * 12 + 1] = (rel_obs_vecs.flatten() / max(1.0, self.world_size)).astype(np.float32)
        obs[M * 12 + 1:] = (rel_obs_d.flatten() / max(1.0, self.world_size)).astype(np.float32)
        
        if self.obs_noise_std and self.obs_noise_std > 0.0:
            obs += self.np_random.normal(0.0, self.obs_noise_std, size=obs.shape).astype(np.float32)
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def _reward_shaping(self, action):
        reward = 0.0
        reward += self.time_penalty_per_step
        
        current_dists = np.array([np.linalg.norm(self.drone_positions[i] - self.fire_position) 
                                   for i in range(self.num_drones)], dtype=np.float32)
        current_avg_distance = float(np.mean(current_dists) if current_dists.size > 0 else 0.0)
        prev_avg_distance = float(np.mean(self.previous_fire_distances) if self.previous_fire_distances.size > 0 else 0.0)
        distance_reduction = prev_avg_distance - current_avg_distance
        progress_reward = (distance_reduction / max(1.0, self.world_size)) * self.progress_reward_scale
        reward += progress_reward
        
        normalized_distance = current_avg_distance / (self.initial_avg_distance + 1e-8)
        proximity_bonus = self.proximity_reward_scale * max(0.0, 1.0 - normalized_distance)
        reward += proximity_bonus
        
        active_actions = np.asarray(action[: self.num_drones * 3], dtype=np.float32).flatten()
        reward -= 0.0001 * float(np.sum(np.square(active_actions)) / max(1.0, active_actions.size))
        
        if self.num_drones >= 2:
            positions = self.drone_positions[:self.num_drones]
            pairwise_dists = []
            for i in range(self.num_drones):
                for j in range(i+1, self.num_drones):
                    pairwise_dists.append(np.linalg.norm(positions[i] - positions[j]))
            if len(pairwise_dists) > 0:
                dist_variance = np.var(pairwise_dists)
                formation_reward = -0.01 * dist_variance / (self.world_size**2)
                reward += formation_reward
        
        rel_obs_vecs, nearest_obs_dists = self._nearest_obstacle_vectors()
        for i in range(self.num_drones):
            if nearest_obs_dists[i] < self.safe_radius:
                danger_level = 1.0 - (nearest_obs_dists[i] / self.safe_radius)
                reward -= 0.5 * danger_level
            elif nearest_obs_dists[i] < 2.0 * self.safe_radius:
                safety_bonus = 0.01 * (1.0 - (nearest_obs_dists[i] - self.safe_radius) / self.safe_radius)
                reward += safety_bonus
        
        for i in range(self.num_drones):
            self.previous_fire_distances[i] = np.linalg.norm(self.drone_positions[i] - self.fire_position)
        
        reward = float(np.clip(reward, self.reward_clip_min, self.reward_clip_max))
        return np.float32(reward), {
            "progress_reward": progress_reward, 
            "proximity_bonus": proximity_bonus, 
            "avg_distance": current_avg_distance
        }

    def step(self, action):
        self.step_count += 1
        self.fire_size += self.fire_growth_rate
        self._advance_fire()
        self._update_sensor_occlusion()
        
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        if a.size != self.max_drones * 3:
            padded = np.zeros(self.max_drones * 3, dtype=np.float32)
            padded[: min(a.size, self.max_drones * 3)] = a[: min(a.size, self.max_drones * 3)]
            a = padded
        a = a.reshape(self.max_drones, 3)
        
        for i in range(self.max_drones):
            norm = np.linalg.norm(a[i])
            if norm > 1.0:
                a[i] = a[i] / (norm + 1e-9)
        
        formation_forces = self._apply_formation_forces()
        apf_forces = self._compute_apf_forces()

        for i in range(self.num_drones):
            control_with_extras = (
                apf_forces[i] * self.apf_blend_weight
                + a[i] * self.rl_action_scale
                + formation_forces[i] * self.formation_blend_weight
            )
            mag = np.linalg.norm(control_with_extras)
            if mag > 1.0:
                control_with_extras = control_with_extras / (mag + 1e-9)
            self.drone_velocities[i] = 0.8 * control_with_extras * self.max_speed + 0.2 * self.drone_velocities[i]
            self.drone_positions[i] = self.drone_positions[i] + self.drone_velocities[i] * self.step_size
        
        per_step_reward, reward_components = self._reward_shaping(a)
        reward = float(per_step_reward)
        
        terminated = False
        truncated = bool(self.step_count >= self.max_steps)
        
        drones_at_fire = sum(1 for i in range(self.num_drones) 
                            if np.linalg.norm(self.drone_positions[i] - self.fire_position) < self.fire_proximity_threshold)
        success_threshold = max(1, int(np.ceil(self.num_drones * 0.6)))
        quorum_now = bool(drones_at_fire >= success_threshold)
        strict_now = bool(drones_at_fire == self.num_drones)
        
        collision = self._check_collisions()
        collision_timing = "none"
        if collision:
            reward += float(self.collision_penalty)
            terminated = True
            collision_timing = "after_quorum" if (self._quorum_achieved or quorum_now) else "before_quorum"
            self.last_collision_timing = collision_timing
        
        if not self.eval_continue_after_quorum:
            success = quorum_now
            if success and not collision:
                coordination_multiplier = 1.0 + (float(drones_at_fire) / max(1.0, self.num_drones)) * 0.3
                success_reward = float(self.success_bonus * coordination_multiplier)
                reward += success_reward
                terminated = True
        else:
            if quorum_now and not self._quorum_achieved:
                self._quorum_achieved = True
                self._quorum_step = int(self.step_count)
                coordination_multiplier = 1.0 + (float(drones_at_fire) / max(1.0, self.num_drones)) * 0.3
                reward += float(self.success_bonus * coordination_multiplier)
            
            if strict_now and not self._strict_achieved:
                self._strict_achieved = True
                reward += float(self.success_bonus * 0.3)
                if not collision:
                    terminated = True
            
            success = bool(self._quorum_achieved or strict_now)
        
        reward = float(np.clip(reward, self.final_clip_min, self.final_clip_max))
        
        info = {
            "success": bool(success),
            "quorum_success": bool(self._quorum_achieved if self.eval_continue_after_quorum else quorum_now),
            "strict_success": bool(self._strict_achieved if self.eval_continue_after_quorum else strict_now),
            "quorum_step": int(self._quorum_step) if self._quorum_step is not None else int(self.step_count),
            "collision": bool(collision), 
            "collision_type": str(self.last_collision_type),
            "collision_timing": str(self.last_collision_timing),
            "drone_drone_collision": bool(self.last_collision_type == "drone_drone"),
            "obstacle_collision": bool(self.last_collision_type == "obstacle"),
            "drones_at_fire": int(drones_at_fire),
            "success_threshold": success_threshold,
            "fire_size": float(self.fire_size), 
            "step_count": int(self.step_count), 
            "reward_components": reward_components,
            "fire_occluded": bool(self.fire_occluded),
            "apf_enabled": bool(self.apf_enabled),
            "apf_mean_force_magnitude": float(np.mean(np.linalg.norm(apf_forces[:self.num_drones], axis=1))) if self.apf_enabled else 0.0,
        }
        
        obs = self._get_obs()
        return obs, float(reward), bool(terminated), bool(truncated), info

    def _check_collisions(self):
        # 1. Drone-Drone collision check
        for i in range(self.num_drones):
            for j in range(i + 1, self.num_drones):
                if np.linalg.norm(self.drone_positions[i] - self.drone_positions[j]) < max(1e-8, self.collision_threshold):
                    self.last_collision_type = "drone_drone"
                    self.drone_drone_collisions_count += 1
                    return True
        
        # 2. Dynamic Obstacle collision check
        if self.dynamic_obstacles is not None and len(self.dynamic_obstacles) > 0:
            for i in range(self.num_drones):
                for o in self.dynamic_obstacles:
                    if np.linalg.norm(self.drone_positions[i] - o) < max(1e-8, self.collision_threshold):
                        self.last_collision_type = "obstacle"
                        self.obstacle_collisions_count += 1
                        return True
        
        self.last_collision_type = "none"
        return False

    def render(self, mode="human"):
        pass

    def close(self):
        pass
