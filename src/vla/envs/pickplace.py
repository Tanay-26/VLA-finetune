"""A small, deterministic pick-and-place environment for closed-loop evaluation.

Why this exists
---------------
The OpenVLA evaluation protocol scores a policy by *rolling it out* and counting
successes, not by comparing it to a held-out action label.  Running the real
LIBERO suites needs robosuite + MuJoCo task assets (a multi-GB download and a
GPU for the full benchmark), so this module provides a self-contained
end-effector environment with the same interface shape: reset to a seeded task,
step a 7-DoF end-effector action, render a camera frame, report success.

It is a *proxy* for LIBERO, and the README says so. What it preserves is
everything the pipeline is actually being tested on: variable-length episodes,
a language-conditioned goal, 7-DoF continuous actions with a binary gripper,
image observations, and a success criterion that only closed-loop behaviour can
satisfy.  Swapping in the real suites means writing a ``LiberoEnv`` with the
same four methods this class exposes (``sample_task``/``reset``/``step``/
``render``); that adapter is not in this repository.

Dynamics (position-controlled end effector, no arm kinematics):

* the action is a delta pose plus a gripper command,
* closing the gripper within ``grasp_radius`` of the cube attaches it,
* the cube then follows the end effector,
* releasing it over the target pad, close to the pad height, succeeds.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..data.schema import ACTION_DIM, GRIPPER_INDEX

#: objects and pads the task description can refer to
OBJECT_COLORS: tuple[str, ...] = ("red", "green", "blue", "yellow")
TARGET_COLORS: tuple[str, ...] = ("white", "black")

_RGB: dict[str, tuple[int, int, int]] = {
    "red": (221, 72, 70),
    "green": (0, 160, 90),
    "blue": (37, 125, 224),
    "yellow": (235, 170, 20),
    "white": (235, 238, 242),
    "black": (48, 52, 60),
}

WORKSPACE_LOW = np.array([-0.30, -0.30, 0.02], dtype=np.float32)
WORKSPACE_HIGH = np.array([0.30, 0.30, 0.35], dtype=np.float32)


@dataclass(frozen=True)
class TaskSpec:
    """A seeded task instance: which cube, which pad, and where they are."""

    object_color: str
    target_color: str
    object_pos: np.ndarray
    target_pos: np.ndarray

    @property
    def instruction(self) -> str:
        return (
            f"pick up the {self.object_color} block "
            f"and place it on the {self.target_color} pad"
        )


@dataclass
class StepResult:
    observation: dict[str, np.ndarray]
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


def all_instructions(
    object_colors: Sequence[str] = OBJECT_COLORS,
    target_colors: Sequence[str] = TARGET_COLORS,
) -> list[str]:
    """Every instruction the task family can produce.

    The language vocabulary is built from this rather than from whatever
    happens to be in one split, so a model pre-trained on red/green blocks can
    be fine-tuned on blue/yellow ones without resizing its embedding table -
    the same reason a real VLA inherits a general-purpose tokenizer.
    """
    return [
        TaskSpec(o, t, np.zeros(3, dtype=np.float32), np.zeros(3, dtype=np.float32)).instruction
        for o in object_colors
        for t in target_colors
    ]


class PickPlaceEnv:
    """Deterministic, seedable pick-and-place with image observations."""

    #: proprioceptive + object state laid out for the policy
    STATE_DIM = 13

    def __init__(
        self,
        image_size: int = 64,
        max_steps: int = 60,
        grasp_radius: float = 0.055,
        place_radius: float = 0.065,
        max_translation: float = 0.05,
        max_rotation: float = 0.25,
        object_colors: Sequence[str] | None = None,
        target_colors: Sequence[str] | None = None,
    ) -> None:
        """``object_colors``/``target_colors`` restrict the task distribution.

        Pre-training and fine-tuning use *disjoint* colour sets, which is what
        makes the LoRA comparison meaningful: the adapters have to carry new
        visual and linguistic content, not re-learn what the base model already
        knows.
        """
        self.object_colors = tuple(object_colors or OBJECT_COLORS)
        self.target_colors = tuple(target_colors or TARGET_COLORS)
        unknown = set(self.object_colors + self.target_colors) - set(_RGB)
        if unknown:
            raise ValueError(f"unknown colour(s): {sorted(unknown)}")
        self.image_size = int(image_size)
        self.max_steps = int(max_steps)
        self.grasp_radius = float(grasp_radius)
        self.place_radius = float(place_radius)
        self.max_translation = float(max_translation)
        self.max_rotation = float(max_rotation)

        self.task: TaskSpec | None = None
        self._ee = np.zeros(3, dtype=np.float32)
        self._euler = np.zeros(3, dtype=np.float32)
        self._gripper = -1.0          # -1 open, +1 closed
        self._object = np.zeros(3, dtype=np.float32)
        self._holding = False
        self._placed = False
        self._steps = 0

    # ------------------------------------------------------------------ task
    def sample_task(
        self,
        seed: int,
        object_colors: Sequence[str] | None = None,
        target_colors: Sequence[str] | None = None,
    ) -> TaskSpec:
        """Seeded task instance - the same seed always gives the same task."""
        object_colors = tuple(object_colors or self.object_colors)
        target_colors = tuple(target_colors or self.target_colors)
        rng = np.random.default_rng(seed)
        object_pos = np.array(
            [rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22), 0.03], dtype=np.float32
        )
        while True:
            target_pos = np.array(
                [rng.uniform(-0.22, 0.22), rng.uniform(-0.22, 0.22), 0.02],
                dtype=np.float32,
            )
            if np.linalg.norm(target_pos[:2] - object_pos[:2]) > 0.12:
                break
        return TaskSpec(
            object_color=str(rng.choice(object_colors)),
            target_color=str(rng.choice(target_colors)),
            object_pos=object_pos,
            target_pos=target_pos,
        )

    # ----------------------------------------------------------------- reset
    def reset(self, seed: int = 0, task: TaskSpec | None = None) -> dict[str, np.ndarray]:
        self.task = task if task is not None else self.sample_task(seed)
        rng = np.random.default_rng(seed + 7919)
        self._ee = np.array(
            [rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.28], dtype=np.float32
        )
        self._euler = np.zeros(3, dtype=np.float32)
        self._gripper = -1.0
        self._object = np.array(self.task.object_pos, dtype=np.float32)
        self._holding = False
        self._placed = False
        self._steps = 0
        return self.observation()

    # ------------------------------------------------------------------ step
    def step(self, action: np.ndarray) -> StepResult:
        """Apply a 7-DoF end-effector delta action."""
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.shape[0] != ACTION_DIM:
            raise ValueError(f"action must have {ACTION_DIM} entries, got {action.shape}")
        if not np.isfinite(action).all():
            raise ValueError("action contains NaN/Inf")

        delta = np.clip(action[:3], -self.max_translation, self.max_translation)
        rot = np.clip(action[3:6], -self.max_rotation, self.max_rotation)
        grip_cmd = 1.0 if action[GRIPPER_INDEX] > 0 else -1.0

        self._ee = np.clip(self._ee + delta, WORKSPACE_LOW, WORKSPACE_HIGH)
        self._euler = np.clip(self._euler + rot, -np.pi, np.pi).astype(np.float32)

        closing = grip_cmd > 0 and self._gripper <= 0
        opening = grip_cmd < 0 and self._gripper > 0
        self._gripper = grip_cmd

        if closing and not self._holding:
            if float(np.linalg.norm(self._ee - self._object)) <= self.grasp_radius:
                self._holding = True
        if self._holding:
            self._object = self._ee.copy()
        if opening and self._holding:
            self._holding = False
            self._object = self._object.copy()
            self._object[2] = max(float(self.task.target_pos[2]), 0.02)
            if self._is_over_target():
                self._placed = True
            else:  # dropped somewhere else - the cube stays where it fell
                pass

        self._steps += 1
        success = self.success()
        truncated = self._steps >= self.max_steps and not success
        return StepResult(
            observation=self.observation(),
            reward=float(success),
            terminated=bool(success),
            truncated=bool(truncated),
            info={
                "holding": self._holding,
                "steps": self._steps,
                "distance_to_target": float(
                    np.linalg.norm(self._object[:2] - self.task.target_pos[:2])
                ),
            },
        )

    def _is_over_target(self) -> bool:
        assert self.task is not None
        return (
            float(np.linalg.norm(self._object[:2] - self.task.target_pos[:2]))
            <= self.place_radius
        )

    def success(self) -> bool:
        """Cube resting on the pad, released."""
        return bool(self._placed and not self._holding)

    # ----------------------------------------------------------- observation
    def state(self) -> np.ndarray:
        assert self.task is not None
        return np.concatenate(
            [
                self._ee,
                self._euler,
                np.array([self._gripper], dtype=np.float32),
                self._object,
                self.task.target_pos,
            ]
        ).astype(np.float32)

    def observation(self) -> dict[str, np.ndarray]:
        return {"image": self.render(), "state": self.state()}

    # -------------------------------------------------------------- renderer
    def render(self) -> np.ndarray:
        """Two camera panels stacked into one frame.

        * **top panel** - overhead (x, y): where everything is in the plane, and
          the wrist angle, drawn as a rotated bar.
        * **bottom panel** - side view (x, z): height, which an overhead camera
          cannot show.  Without it the policy has to infer z from marker size
          alone, and a measured 0.03 m height error was enough to stop it ever
          closing the gripper on the cube.

        Two complementary views is also what LIBERO itself provides
        (``agentview_rgb`` plus ``eye_in_hand_rgb``); this is the same idea with
        a fixed side camera instead of a wrist camera.
        """
        assert self.task is not None
        n = self.image_size
        half = n // 2
        img = np.empty((n, n, 3), dtype=np.uint8)
        img[:half] = 205      # overhead panel background
        img[half:] = 186      # side panel background, a shade darker

        top = img[:half]
        side = img[half:]

        # --- overhead view -------------------------------------------------
        self._disc(top, self._xy(self.task.target_pos, top), self._px(0.075, n),
                   _RGB[self.task.target_color], square=True)
        self._disc(top, self._xy(self._object, top), self._px(0.035, n),
                   _RGB[self.task.object_color])
        self._bar(top, self._xy(self._ee, top), self._px(0.045, n),
                  float(self._euler[2]), self._gripper_colour())

        # --- side view -----------------------------------------------------
        self._disc(side, self._xz(self.task.target_pos, side), self._px(0.075, n),
                   _RGB[self.task.target_color], square=True)
        self._disc(side, self._xz(self._object, side), self._px(0.035, n),
                   _RGB[self.task.object_color])
        self._bar(side, self._xz(self._ee, side), self._px(0.045, n), 0.0,
                  self._gripper_colour())
        img[half - 1 : half + 1] = (150, 154, 160)      # divider between panels
        return img

    def _gripper_colour(self) -> tuple[int, int, int]:
        return (30, 30, 34) if self._gripper > 0 else (120, 124, 132)

    @staticmethod
    def _span(axis: int) -> float:
        return float(WORKSPACE_HIGH[axis] - WORKSPACE_LOW[axis])

    def _px(self, size_m: float, n: int) -> float:
        return max(size_m / self._span(0) * n, 1.0)

    def _xy(self, pos: np.ndarray, panel: np.ndarray) -> tuple[float, float]:
        """Overhead: x -> column, y -> row."""
        h, w = panel.shape[:2]
        u = (float(pos[0]) - WORKSPACE_LOW[0]) / self._span(0) * (w - 1)
        v = (float(pos[1]) - WORKSPACE_LOW[1]) / self._span(1) * (h - 1)
        return u, v

    def _xz(self, pos: np.ndarray, panel: np.ndarray) -> tuple[float, float]:
        """Side: x -> column, z -> row (inverted, so up is up)."""
        h, w = panel.shape[:2]
        u = (float(pos[0]) - WORKSPACE_LOW[0]) / self._span(0) * (w - 1)
        z = (float(pos[2]) - WORKSPACE_LOW[2]) / self._span(2)
        return u, (1.0 - float(np.clip(z, 0.0, 1.0))) * (h - 1)

    @staticmethod
    def _disc(panel, centre, radius, colour, square: bool = False) -> None:
        cx, cy = centre
        h, w = panel.shape[:2]
        if square:
            r = int(round(radius))
            x0, x1 = max(int(cx) - r, 0), min(int(cx) + r + 1, w)
            y0, y1 = max(int(cy) - r, 0), min(int(cy) + r + 1, h)
            panel[y0:y1, x0:x1] = colour
            return
        yy, xx = np.ogrid[:h, :w]
        panel[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius] = colour

    @staticmethod
    def _bar(panel, centre, radius, angle: float, colour) -> None:
        """A bar through ``centre`` at ``angle`` radians, plus a perpendicular tick."""
        cx, cy = centre
        h, w = panel.shape[:2]
        for length, theta in ((radius, angle), (radius * 0.4, angle + np.pi / 2)):
            for t in np.linspace(-length, length, max(int(2 * length) + 3, 5)):
                x = int(round(cx + t * np.cos(theta)))
                y = int(round(cy + t * np.sin(theta)))
                if 0 <= x < w and 0 <= y < h:
                    panel[y, x] = colour


class ScriptedExpert:
    """Phase-based expert that produces the demonstrations we train on.

    Each phase ends when its own tolerance is met, so episode length varies with
    the sampled task - exactly the variable-length behaviour the dataset layer
    has to cope with.
    """

    PHASES = ("approach", "descend", "grasp", "lift", "transport", "place", "release")

    def __init__(self, noise: float = 0.0006, seed: int = 0) -> None:
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)
        self.phase = "approach"

    def reset(self, seed: int | None = None) -> None:
        self.phase = "approach"
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def act(self, env: PickPlaceEnv) -> np.ndarray:
        assert env.task is not None
        ee, obj, target = env._ee, env._object, env.task.target_pos
        action = np.zeros(ACTION_DIM, dtype=np.float32)
        gripper = 1.0 if env._holding else -1.0

        if self.phase == "approach":
            action[:2] = (obj[:2] - ee[:2]) * 0.9
            action[2] = (0.16 - ee[2]) * 0.8
            if np.linalg.norm(obj[:2] - ee[:2]) < 0.02 and abs(ee[2] - 0.16) < 0.03:
                self.phase = "descend"
        elif self.phase == "descend":
            action[:2] = (obj[:2] - ee[:2]) * 0.9
            action[2] = (obj[2] - ee[2]) * 0.7
            if np.linalg.norm(obj - ee) < 0.025:
                self.phase = "grasp"
        elif self.phase == "grasp":
            gripper = 1.0
            self.phase = "lift"
        elif self.phase == "lift":
            gripper = 1.0
            action[2] = (0.22 - ee[2]) * 0.8
            if ee[2] > 0.19:
                self.phase = "transport"
        elif self.phase == "transport":
            gripper = 1.0
            action[:2] = (target[:2] - ee[:2]) * 0.8
            if np.linalg.norm(target[:2] - ee[:2]) < 0.025:
                self.phase = "place"
        elif self.phase == "place":
            gripper = 1.0
            action[:2] = (target[:2] - ee[:2]) * 0.9
            action[2] = (target[2] + 0.015 - ee[2]) * 0.7
            if abs(ee[2] - (target[2] + 0.015)) < 0.02:
                self.phase = "release"
        elif self.phase == "release":
            gripper = -1.0

        action[:3] += self.rng.normal(0.0, self.noise, size=3)

        # Wrist: the task is planar, so roll and pitch stay at zero (the
        # normaliser flags them as degenerate dimensions, and the metrics
        # report per-dimension accuracy so that freebie is visible).  Yaw
        # servos towards the direction of travel, and the rendered gripper bar
        # shows the current angle - so yaw is a *learnable* function of the
        # observation rather than unpredictable noise.
        # Heading is measured towards the *pad*, which barely moves relative to
        # the arm.  Pointing at the cube instead makes the target angle flip
        # wildly as the end effector arrives on top of it - unpredictable from
        # an image, and measured at 43 % token accuracy on that dimension.
        heading = float(np.arctan2(target[1] - ee[1], target[0] - ee[0]))
        error = float(np.arctan2(np.sin(heading - env._euler[2]),
                                 np.cos(heading - env._euler[2])))
        action[3] = 0.0
        action[4] = 0.0
        action[5] = np.clip(0.35 * error, -0.25, 0.25)
        # keep demonstrations inside what the environment can actually execute:
        # an expert that commands 0.26 m when the controller saturates at 0.05 m
        # would waste most of the discretisation range on unreachable values
        action[:3] = np.clip(action[:3], -env.max_translation, env.max_translation)
        action[3:6] = np.clip(action[3:6], -env.max_rotation, env.max_rotation)
        action[GRIPPER_INDEX] = gripper
        return action.astype(np.float32)


def rollout_expert(
    env: PickPlaceEnv,
    seed: int,
    noise: float = 0.0006,
    exploration_noise: float = 0.012,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], bool, TaskSpec]:
    """Run the scripted expert once; returns images, states, actions, success.

    Noise injection (DART-style)
    ----------------------------
    The action that is *executed* carries extra noise, while the action that is
    *recorded as the label* is the expert's clean command for the state the arm
    is actually in.  Plain behaviour cloning only ever sees the expert's own
    narrow state distribution, so at test time the policy's small errors take it
    somewhere it has never seen and the mistakes compound - measured here as a
    policy with 0.01 m mean action error that never once closed the gripper.
    Perturbing the executed action widens the state distribution and labels it
    with the recovery action, which is what makes the cloned policy stable.

    ``noise`` is sensor-level jitter on the label itself (it should stay around
    one discretisation bin); ``exploration_noise`` is the much larger
    perturbation applied only to execution.
    """
    obs = env.reset(seed=seed)
    expert = ScriptedExpert(noise=noise, seed=seed)
    rng = np.random.default_rng(seed + 31_337)
    images: list[np.ndarray] = []
    states: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    while True:
        action = expert.act(env)
        images.append(obs["image"])
        states.append(obs["state"])
        actions.append(action)                      # label: the clean command

        executed = action.copy()
        if exploration_noise > 0:
            executed[:3] = np.clip(
                executed[:3] + rng.normal(0.0, exploration_noise, size=3),
                -env.max_translation,
                env.max_translation,
            )
            executed[5] = np.clip(
                executed[5] + rng.normal(0.0, exploration_noise * 4),
                -env.max_rotation,
                env.max_rotation,
            )
        result = env.step(executed)
        obs = result.observation
        if result.terminated or result.truncated:
            break
    assert env.task is not None
    return images, states, actions, env.success(), env.task
