from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Iterable, Optional, Sequence, Set

import mujoco
import numpy as np


DEFAULT_ROBOT_BODIES = (
    "link0",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "link7",
    "hand",
    "left_finger",
    "right_finger",
)


@dataclass(frozen=True)
class CollisionReport:
    valid: bool
    geom1: Optional[int] = None
    geom2: Optional[int] = None
    body1: Optional[str] = None
    body2: Optional[str] = None
    penetration: float = 0.0

    @property
    def reason(self) -> str:
        if self.valid:
            return "valid"
        return f"robot-env contact: {self.body1}/{self.geom1} <-> {self.body2}/{self.geom2}"


class CollisionPolicy:
    """
    MuJoCo contact policy for OMPL state validity.

    The planner treats named robot bodies as the robot and every other non-ignored
    body as environment. Contacts with movable non-obstacle objects are blocked
    unless that body is explicitly ignored for the current pick/place phase.
    Obstacle/vase/glass/ceramic contact uses a very small penetration tolerance:
    light near-contact is ignored, but meaningful penetration remains invalid.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        robot_body_names: Optional[Sequence[str]] = None,
        obstacle_penetration_tolerance: Optional[float] = None,
    ) -> None:
        self.model = model
        self.robot_body_names: Set[str] = set(robot_body_names or DEFAULT_ROBOT_BODIES)
        self.ignored_body_names: Set[str] = set()
        self.obstacle_penetration_tolerance = (
            float(os.getenv("OBSTACLE_CONTACT_TOLERANCE", "0.003"))
            if obstacle_penetration_tolerance is None
            else float(obstacle_penetration_tolerance)
        )
        self.finger_movable_penetration_tolerance = float(
            os.getenv("FINGER_MOVABLE_CONTACT_TOLERANCE", "0.018")
        )
        self.table_finger_penetration_tolerance = float(
            os.getenv("TABLE_FINGER_CONTACT_TOLERANCE", "0.005")
        )
        self.allow_movable_object_contact = (
            os.getenv("ALLOW_MOVABLE_OBJECT_CONTACT", "false").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        # A grasped object is part of the ROBOT, not the environment. See
        # set_carried_bodies() for why this is a third category and not just "ignored".
        self.carried_body_names: Set[str] = set()
        self.carried_penetration_tolerance = float(
            os.getenv("CARRIED_CONTACT_TOLERANCE", "0.004")
        )
        self.robot_geom_ids: Set[int] = set()
        self.env_geom_ids: Set[int] = set()
        self.env_body_ids: Set[int] = set()
        self.robot_body_ids: Set[int] = {
            self.model.body(name).id
            for name in self.robot_body_names
            if self._has_body(name)
        }
        self.refresh()

    def set_ignored_bodies(self, body_names: Optional[Iterable[str]]) -> None:
        self.ignored_body_names = set(body_names or [])
        self.refresh()

    def set_carried_bodies(self, body_names: Optional[Iterable[str]]) -> None:
        """Bodies held in the gripper: swept along with the arm, so they collide like it.

        Before this existed there were only two categories, and a grasped object had to be
        put in `ignored` -- because the gripper is *supposed* to overlap what it is holding,
        and calling that a collision rejects every candidate near the object. But "ignored"
        also meant the planner could not see the object hit anything ELSE: it routed a
        clamped cylinder straight through a shelf board and only found out afterwards, from
        contact detection on the driven path (see plan_execute's `carried_env_collision`).

        Carried is the missing third category. Its geoms join `robot_geom_ids`, so:
          carried <-> arm      robot vs robot   -- never checked, which is the intent
          carried <-> shelf    robot vs env     -- a real collision, now seen while PLANNING
          carried <-> another object            -- likewise

        The object still has to be MOVED with the gripper for this to mean anything; a
        kinematic mj_forward leaves it wherever physics last put it, since the carry is a
        solver constraint. The planner does that part (see _attach_carried)."""
        self.carried_body_names = set(body_names or [])
        self.refresh()

    def refresh(self) -> None:
        self.robot_geom_ids = set()
        self.env_geom_ids = set()
        self.env_body_ids = set()

        for geom_id in range(self.model.ngeom):
            body_id = int(self.model.geom_bodyid[geom_id])
            body_name = mujoco.mj_id2name(
                self.model,
                mujoco.mjtObj.mjOBJ_BODY,
                body_id,
            )
            if body_name is None:
                continue

            if body_name in self.robot_body_names or body_name in self.carried_body_names:
                self.robot_geom_ids.add(geom_id)
            elif body_name not in self.ignored_body_names:
                self.env_geom_ids.add(geom_id)
                self.env_body_ids.add(body_id)

    def check_contacts(self, data: mujoco.MjData) -> CollisionReport:
        for contact_index in range(data.ncon):
            contact = data.contact[contact_index]
            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            geom1_robot = geom1 in self.robot_geom_ids
            geom2_robot = geom2 in self.robot_geom_ids
            geom1_env = geom1 in self.env_geom_ids
            geom2_env = geom2 in self.env_geom_ids

            if (geom1_robot and geom2_env) or (geom2_robot and geom1_env):
                body1 = self._body_name_for_geom(geom1)
                body2 = self._body_name_for_geom(geom2)
                env_body = body2 if geom1_robot else body1
                robot_body = body1 if geom1_robot else body2
                penetration = max(0.0, -float(contact.dist))

                if env_body in self.ignored_body_names:
                    continue

                # A carried object is allowed to TOUCH what it is being set down on. The
                # last few millimetres of a place are contact by definition -- the cylinder
                # meets the tier, or is still resting on the table at the moment of grasp --
                # and rejecting that would make every placement goal unplannable. Driving
                # it THROUGH a board is a different quantity entirely (centimetres), so a
                # small tolerance separates the two cleanly without weakening transport,
                # where the object should be nowhere near anything.
                if (self._is_carried_body(robot_body)
                        and penetration <= self.carried_penetration_tolerance):
                    continue

                # Only explicitly ignored movable bodies, usually the current
                # pick target or held object, may be touched. Other cubes and
                # circles are treated as obstacles so transit paths do not bump
                # through unrelated objects.
                if env_body is not None and self._is_movable_object(env_body):
                    if self._is_finger_body(robot_body) and penetration <= self.finger_movable_penetration_tolerance:
                        continue
                    if self.allow_movable_object_contact:
                        continue

                if env_body is not None and self._is_table(env_body):
                    if self._is_finger_body(robot_body) and penetration <= self.table_finger_penetration_tolerance:
                        continue

                if env_body is not None and self._is_obstacle(env_body):
                    # FINGER-only, matching the table/movable-object tolerances above --
                    # a fingertip grazing a rigid obstacle at ~0 penetration is normal
                    # contact noise; a bigger structural link (gripper_base, a forearm)
                    # actually inside an obstacle is a real collision regardless of depth.
                    # Measured directly: without this gate, a gripper_base was found
                    # 2.6-2.9 mm into a shelf board, tolerated as if it were a graze --
                    # visually and physically a genuine "arm went into the shelf" stuck
                    # state, not a harmless touch.
                    if (self._is_finger_body(robot_body)
                            and penetration <= self.obstacle_penetration_tolerance):
                        continue

                return CollisionReport(
                    valid=False,
                    geom1=geom1,
                    geom2=geom2,
                    body1=body1,
                    body2=body2,
                    penetration=penetration,
                )

        return CollisionReport(valid=True)

    def minimum_body_center_clearance(self, data: mujoco.MjData) -> float:
        if not self.env_body_ids or not self.robot_body_ids:
            return 1.0

        best = float("inf")
        for robot_body_id in self.robot_body_ids:
            robot_pos = data.xpos[robot_body_id]
            for env_body_id in self.env_body_ids:
                distance = float(np.linalg.norm(robot_pos - data.xpos[env_body_id]))
                if distance < best:
                    best = distance

        if not np.isfinite(best):
            return 1.0
        return best

    def _body_name_for_geom(self, geom_id: int) -> Optional[str]:
        body_id = int(self.model.geom_bodyid[geom_id])
        return mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)

    def _has_body(self, name: str) -> bool:
        try:
            self.model.body(name)
            return True
        except KeyError:
            return False

    def _is_movable_object(self, body_name: str) -> bool:
        lower = body_name.lower()
        return lower.startswith(("cube", "circle")) and not self._is_obstacle(lower)

    def _is_carried_body(self, body_name: Optional[str]) -> bool:
        return bool(body_name) and body_name in self.carried_body_names

    def _is_finger_body(self, body_name: Optional[str]) -> bool:
        # "left_finger"/"right_finger" match the Panda tasks' own naming; ALOHA's fingers
        # are named "{side}/{side}_finger_link" (e.g. "left/left_finger_link") -- a
        # DIFFERENT convention this check never matched, so every finger-specific
        # tolerance below (table, movable-object) silently never applied to any ALOHA
        # task. Found as a side effect of the shelf obstacle-tolerance fix: without this,
        # that tolerance had no way to stay finger-only, and was accepting real (up to
        # ~3 mm) gripper_base-into-shelf-board penetration, not just a fingertip graze.
        return bool(body_name) and str(body_name).endswith(
            ("left_finger", "right_finger", "left_finger_link", "right_finger_link"))

    def _is_table(self, body_name: str) -> bool:
        return body_name.lower() == "table"

    def _is_obstacle(self, body_name: str) -> bool:
        lower = body_name.lower()
        # "shelf" covers the ALOHA shelf tasks' fixed side/roof/tier panels -- the same
        # static-furniture role "obstacle" plays for the original Panda tasks. Measured
        # directly: a shelf-side rejection during real OMPL execution had penetration
        # EXACTLY 0.00000 (a graze at/under MuJoCo's own contact margin, not real overlap)
        # -- the class's own stated intent ("light near-contact is ignored, but meaningful
        # penetration remains invalid") already covers this; the shelf just predates this
        # file's Panda-task vocabulary. No cross-task risk: no Panda scene has a body
        # named with "shelf".
        return any(token in lower for token in
                  ("obstacle", "vase", "glass", "ceramic", "shelf"))
