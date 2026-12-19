#!/usr/bin/env python3
"""Generate a LEFT-ARM-ONLY copy of the ALOHA scene, for the single-arm tasks.

The one-arm shelf and tidy-the-messy-shelf tasks only ever move the left arm, but the
shared scene ships both, so the right one stands there for the whole run doing nothing.
This produces a variant with it removed, leaving every dual-arm task untouched.

DERIVED, NOT HAND-COPIED. The generated files are written from the originals every time
this runs, so a change to the real scene (a new mesh, a moved base, a retuned actuator)
flows through instead of silently drifting out of sync. Re-run it after editing any of:
    models/aloha/aloha.xml
    models/aloha/joint_position_actuators.xml
    models/aloha/keyframe_ctrl.xml
    models/aloha/scene.xml

WHY THIS IS MORE THAN DELETING A BODY. MuJoCo sizes the keyframe against the model: with
both arms the neutral pose carries 16 qpos and 14 ctrl values, and removing an arm without
trimming those is a load error, not a silent mismatch. The right arm's joints occupy
qpos[8:16] and its actuators the last 7 ctrl slots, so both are cut at exactly those spans.
Object freejoints live after the arms and are addressed through mj_jnt_qposadr rather than
fixed offsets, so they simply shift down and nothing that reads them needs changing.

    python scripts/_gen_left_only_scene.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALOHA = ROOT / "models" / "aloha"

# arm joints per side: 6 arm + 2 finger = 8 qpos; actuators: 6 arm + 1 gripper = 7 ctrl
N_QPOS_PER_ARM = 8
N_CTRL_PER_ARM = 7


def _strip_right_body(xml: str) -> str:
    """Remove the whole <body name="right/base_link" ...> ... </body> subtree.

    Done by brace-matching on body tags rather than a regex over the whole subtree: the
    arm contains dozens of nested <body> elements, and a non-greedy regex would stop at
    the first </body> it met, silently amputating half the model instead of all of it.
    """
    start = xml.find('<body name="right/base_link"')
    if start == -1:
        raise SystemExit("right/base_link not found -- has aloha.xml changed?")
    depth, i = 0, start
    while i < len(xml):
        nxt_open = xml.find("<body", i)
        nxt_close = xml.find("</body>", i)
        if nxt_close == -1:
            raise SystemExit("unbalanced <body> tags around right/base_link")
        if nxt_open != -1 and nxt_open < nxt_close:
            depth += 1
            i = nxt_open + 5
        else:
            depth -= 1
            i = nxt_close + len("</body>")
            if depth == 0:
                return xml[:start] + xml[i:]
    raise SystemExit("could not find the end of the right arm body")


def main() -> int:
    # ---- actuators: drop every right/* position actuator ----------------------- #
    act = (ALOHA / "joint_position_actuators.xml").read_text()
    act_left = "\n".join(ln for ln in act.splitlines()
                         if 'name="right/' not in ln)
    (ALOHA / "joint_position_actuators_left.xml").write_text(act_left + "\n")

    # ---- keyframe: trim qpos[8:16] and the last 7 ctrl values ------------------ #
    key = (ALOHA / "keyframe_ctrl.xml").read_text()
    qpos = re.search(r'qpos="([^"]+)"', key).group(1).split()
    ctrl = re.search(r'ctrl="([^"]+)"', key).group(1).split()
    if len(qpos) != 2 * N_QPOS_PER_ARM or len(ctrl) != 2 * N_CTRL_PER_ARM:
        raise SystemExit(f"unexpected keyframe size: {len(qpos)} qpos, {len(ctrl)} ctrl "
                         f"-- expected {2*N_QPOS_PER_ARM} and {2*N_CTRL_PER_ARM}")
    key_left = (
        '<mujoco>\n  <keyframe>\n'
        f'    <key name="neutral_pose" qpos="{" ".join(qpos[:N_QPOS_PER_ARM])}"\n'
        f'      ctrl="{" ".join(ctrl[:N_CTRL_PER_ARM])}"/>\n'
        '  </keyframe>\n</mujoco>\n')
    (ALOHA / "keyframe_ctrl_left.xml").write_text(key_left)

    # ---- the arm model itself -------------------------------------------------- #
    aloha = (ALOHA / "aloha.xml").read_text()
    aloha_left = _strip_right_body(aloha)
    # Anything ELSE that still names the removed arm has to go too, and these do not fail
    # loudly in the same way: a dangling <equality> or contact <exclude> is a compile error,
    # while a <light mode="targetbodycom" target="right/..."> reports only
    # "unknown target body in light" with no line number. Dropped by reference rather than
    # by listing the element types, so a future scene that aims a camera or a sensor at the
    # right arm is handled without editing this script.
    aloha_left = "\n".join(ln for ln in aloha_left.splitlines()
                           if 'right/' not in ln)
    aloha_left = aloha_left.replace('<include file="joint_position_actuators.xml"/>',
                                    '<include file="joint_position_actuators_left.xml"/>')
    aloha_left = aloha_left.replace('<include file="keyframe_ctrl.xml"/>',
                                    '<include file="keyframe_ctrl_left.xml"/>')
    (ALOHA / "aloha_left_only.xml").write_text(aloha_left)

    # ---- the scene wrapper ------------------------------------------------------ #
    scene = (ALOHA / "scene.xml").read_text()
    scene_left = scene.replace('<include file="aloha.xml"/>',
                               '<include file="aloha_left_only.xml"/>')
    scene_left = scene_left.replace('<mujoco model="aloha_scene">',
                                    '<mujoco model="aloha_scene_left_only">')
    (ALOHA / "scene_left_only.xml").write_text(scene_left)

    # ---- prove it loads and has exactly one arm --------------------------------- #
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(ALOHA / "scene_left_only.xml"))
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "" for j in range(m.njnt)]
    left = [n for n in names if n.startswith("left/")]
    right = [n for n in names if n.startswith("right/")]
    print(f"generated scene_left_only.xml: nq={m.nq} nu={m.nu} nkey={m.nkey}")
    print(f"  left joints : {len(left)}  {left}")
    print(f"  right joints: {len(right)}")
    if right:
        raise SystemExit("FAILED: right-arm joints still present")
    if m.nu != N_CTRL_PER_ARM:
        raise SystemExit(f"FAILED: expected {N_CTRL_PER_ARM} actuators, got {m.nu}")
    print("OK -- single arm, keyframe and actuators consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
