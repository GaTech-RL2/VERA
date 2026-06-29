# Velocity-control PushT env.
#
# The released `pusht_runner.py` constructs the base env with
# `control_type="velocity"` / `render_action=...` and steps it with a *velocity*
# command (`env.step(actions_vel)`), but the pinned upstream `gym-pusht==0.1.5`
# `PushTEnv` only supports position PD control and has no such kwargs. This
# subclass adds velocity control without touching the installed package, so the
# runner's "hero" velocity path (actions_vel_scale=25 -> env-pixel-velocity
# units) works as written. control_type="position" reproduces stock behavior.
from pymunk.vec2d import Vec2d

from gym_pusht.envs.pusht import PushTEnv as _BasePushTEnv


class PushTEnv(_BasePushTEnv):
    def __init__(self, *args, control_type="position", render_action=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.control_type = control_type
        # default for renders that don't pass render_action explicitly
        self._render_action_default = render_action

    # ------------------------------------------------------------------ #
    def step(self, action):
        self.n_contact_points = 0
        n_steps = int(1 / (self.dt * self.control_hz))
        self._last_action = action

        if self.control_type == "velocity":
            # action is a per-control-step *displacement* in env pixels (PushT's
            # native action unit, what the IDM outputs). Convert to the velocity
            # pymunk integrates over this control step (n_steps*dt seconds) so
            # the agent travels exactly `action` px/step. Set it ONCE, then let
            # pymunk integrate: this way wall/block collisions apply their
            # impulses and actually stop the (dynamic) agent. Re-forcing the
            # velocity every substep would erase those impulses and let the agent
            # tunnel straight through the boundary walls.
            step_dt = n_steps * self.dt
            self.agent.velocity = Vec2d(
                float(action[0]) / step_dt, float(action[1]) / step_dt
            )
            for _ in range(n_steps):
                self.space.step(self.dt)
            # hard safety clamp so a fast command can never escape the arena
            self.agent.position = Vec2d(
                float(min(max(self.agent.position.x, 0.0), 512.0)),
                float(min(max(self.agent.position.y, 0.0), 512.0)),
            )
        else:
            # stock position PD control
            for _ in range(n_steps):
                acceleration = self.k_p * (action - self.agent.position) + self.k_v * (
                    Vec2d(0, 0) - self.agent.velocity
                )
                self.agent.velocity += acceleration * self.dt
                self.space.step(self.dt)

        coverage = self._get_coverage()
        reward = float(min(max(coverage / self.success_threshold, 0.0), 1.0))
        terminated = is_success = coverage > self.success_threshold

        observation = self.get_obs()
        info = self._get_info()
        info["is_success"] = is_success
        info["coverage"] = coverage

        truncated = False
        return observation, reward, terminated, truncated, info

    # ------------------------------------------------------------------ #
    def _render(self, visualize=False, render_action=None):
        # upstream signature is _render(self, visualize=False); accept and honor
        # the runner/wrapper's render_action kwarg.
        if render_action is None:
            render_action = self._render_action_default
        import pygame  # noqa: F401  (kept local; matches upstream import style)

        width, height = (
            (self.visualization_width, self.visualization_height)
            if visualize
            else (self.observation_width, self.observation_height)
        )
        screen = self._draw()
        if self.render_mode == "rgb_array":
            return self._get_img(screen, width=width, height=height, render_action=render_action)
        # human mode: defer to upstream behavior
        return super()._render(visualize=visualize)
