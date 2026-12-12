import json
from xml.etree import ElementTree

import numpy as np
import pytest

from dollhouse_robots import get_robot


@pytest.mark.parametrize(
  ("robot_id", "expected_actuators"),
  [("g1_body23_head2", 25), ("g1_body25_head2", 27), ("dollhouse_g1_27dof_with_camera_mount", 25)],
)
def test_definition_contract(robot_id: str, expected_actuators: int) -> None:
  robot = get_robot(robot_id)
  root = ElementTree.parse(robot.mjcf_path).getroot()

  assert root.attrib["model"] == robot_id
  assert root.find("option") is None
  assert root.find(".//geom[@name='checkpoint_floor']") is None

  joint_default = root.find("./default/default[@class='g1']/joint")
  assert joint_default is not None
  assert joint_default.attrib == {
    "armature": "0.01",
    "damping": "0.05",
    "frictionloss": "0.2",
  }

  actuator_section = root.find("./actuator")
  assert actuator_section is not None
  actuators = list(actuator_section)
  assert len(actuators) == expected_actuators
  assert robot.total_dof == expected_actuators

  mesh_files = {mesh.attrib["file"] for mesh in root.findall("./asset/mesh")}
  assert mesh_files
  assert not [
    filename for filename in mesh_files if not (robot.assets_dir / filename).is_file()
  ]

  with robot.retarget_config_path.open(encoding="utf-8") as handle:
    retarget = json.load(handle)
  assert retarget["target_name"] == robot_id
  assert len(retarget["target_joint_names"]) == expected_actuators
  assert set(retarget["target_joint_names"]) == {
    actuator.attrib["joint"] for actuator in actuators
  }


@pytest.mark.parametrize("robot_id", ["g1_body23_head2", "g1_body25_head2"])
def test_ladderman_body_collision_meshes(robot_id: str) -> None:
  mujoco = pytest.importorskip("mujoco")
  model = mujoco.MjModel.from_xml_path(str(get_robot(robot_id).mjcf_path))

  def geom_id(name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)

  removed = (
    "torso_collision",
    "head_pan_collision",
    "left_wrist_hand_collision",
    "pelvis_collision",
    "torso_collision1",
    "torso_collision2",
    "torso_collision3",
    "head_collision",
    "left_hip_collision",
    "right_hip_collision",
    "left_thigh_collision",
    "right_thigh_collision",
    "left_shin_collision",
    "left_linkage_brace_collision",
    "right_shin_collision",
    "right_linkage_brace_collision",
    "left_elbow_yaw_collision",
    "right_elbow_yaw_collision",
    "left_wrist_collision",
    "right_wrist_collision",
    "left_hand_collision",
    "right_hand_collision",
  )
  for name in removed:
    assert geom_id(name) < 0, name
  assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_wrist_pitch_link") < 0

  expected_mesh_colliders = {
    "pelvis_mesh_collision": "pelvis",
    "torso_mesh_collision": "torso_link",
    "head_mesh_collision": "head_tilt_link",
    "left_hip_mesh_collision": "left_hip_roll_link",
    "right_hip_mesh_collision": "right_hip_roll_link",
    "left_thigh_mesh_collision": "left_hip_yaw_link",
    "right_thigh_mesh_collision": "right_hip_yaw_link",
    "left_shin_mesh_collision": "left_knee_link",
    "right_shin_mesh_collision": "right_knee_link",
    "left_elbow_mesh_collision": "left_elbow_link",
    "right_elbow_mesh_collision": "right_elbow_link",
    "left_hand_mesh_collision": "left_wrist_hand_link",
    "right_hand_mesh_collision": "right_wrist_hand_link",
  }
  for name, body_name in expected_mesh_colliders.items():
    gid = geom_id(name)
    assert gid >= 0, name
    assert int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH)
    assert int(model.geom_group[gid]) == 3
    assert int(model.geom_contype[gid]) == 1
    assert int(model.geom_conaffinity[gid]) == 1
    assert model.body(int(model.geom_bodyid[gid])).name == body_name
    mesh_id = int(model.geom_dataid[gid])
    graph_adr = int(model.mesh_graphadr[mesh_id])
    assert graph_adr >= 0
    hull_verts = int(model.mesh_graph[graph_adr])
    assert 4 <= hull_verts <= 64, (name, hull_verts)

  for side in ("left", "right"):
    shoulder_gid = geom_id(f"{side}_shoulder_yaw_collision")
    assert shoulder_gid >= 0
    assert int(model.geom_type[shoulder_gid]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
    for i in range(1, 8):
      foot_gid = geom_id(f"{side}_foot{i}_collision")
      assert foot_gid >= 0
      assert int(model.geom_type[foot_gid]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
      assert float(model.geom_size[foot_gid, 0]) == pytest.approx(0.01)

  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  assert data.ncon == 0


@pytest.mark.parametrize("robot_id", ["g1_body23_head2", "g1_body25_head2", "dollhouse_g1_27dof_with_camera_mount"])
def test_mjcf_compiles_with_mujoco(robot_id: str) -> None:
  mujoco = pytest.importorskip("mujoco")
  model = mujoco.MjModel.from_xml_path(str(get_robot(robot_id).mjcf_path))
  assert model.nu == get_robot(robot_id).total_dof


def test_25dof_fisheye_mounts_have_expected_world_poses() -> None:
  mujoco = pytest.importorskip("mujoco")
  model = mujoco.MjModel.from_xml_path(str(get_robot("g1_body25_head2").mjcf_path))
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)

  expected = {
    "fisheye_front": (
      np.array([0.048714, 0.008499, 1.160682]),
      np.array([1.0, 0.0, 0.0]),
    ),
    "fisheye_back": (
      np.array([-0.062882, 0.013141, 1.158913]),
      np.array([-1.0, 0.0, 0.0]),
    ),
  }
  for name, (position, forward) in expected.items():
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
    camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)

    assert body_id >= 0
    assert site_id >= 0
    assert camera_id >= 0
    np.testing.assert_allclose(data.site_xpos[site_id], position, atol=1e-9)
    np.testing.assert_allclose(data.cam_xpos[camera_id], position, atol=1e-9)
    camera_rotation = data.cam_xmat[camera_id].reshape(3, 3)
    np.testing.assert_allclose(-camera_rotation[:, 2], forward, atol=1e-9)


@pytest.mark.parametrize("waist_pose", [(0, 0, 0), (0.47, -0.23, 0.31)])
def test_fixed_cameras_follow_torso_without_head_actuators(waist_pose) -> None:
  mujoco = pytest.importorskip("mujoco")
  robot = get_robot("dollhouse_g1_27dof_with_camera_mount")
  model = mujoco.MjModel.from_xml_path(str(robot.mjcf_path))
  old = mujoco.MjModel.from_xml_path(str(get_robot("g1_body25_head2").mjcf_path))
  assert robot.head_dof == 0
  assert model.nu == 25
  assert model.nq == 32
  assert [model.actuator(i).name for i in range(model.nu)] == [
    old.actuator(i).name for i in range(25)
  ]
  for kind, names in (
    (mujoco.mjtObj.mjOBJ_JOINT, ("head_pan_joint", "head_tilt_joint")),
    (mujoco.mjtObj.mjOBJ_BODY, ("head_pan_link", "head_tilt_link")),
    (mujoco.mjtObj.mjOBJ_GEOM, ("head_collision", "head_mesh_collision")),
  ):
    for name in names:
      assert mujoco.mj_name2id(model, kind, name) == -1
  for name in (
    "pelvis_mesh_collision",
    "torso_mesh_collision",
    "left_shin_mesh_collision",
    "right_shin_mesh_collision",
    "left_hand_mesh_collision",
    "right_hand_mesh_collision",
  ):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0
    assert int(model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_MESH)

  data = mujoco.MjData(model)
  data.qpos[:3] = [0.8, -0.3, 1.1]
  data.qpos[3:7] = [np.cos(.19), 0, 0, np.sin(.19)]
  for axis, value in zip(("yaw", "roll", "pitch"), waist_pose):
    data.joint(f"waist_{axis}_joint").qpos[0] = value
  mujoco.mj_forward(model, data)
  torso = data.body("torso_link")
  rotation = torso.xmat.reshape(3, 3)
  # Independently specified nominal torso-relative pupil centers, in meters.
  for name, x, forward in (
    ("fisheye_front", .0766, [1, 0, 0]),
    ("fisheye_back", -.0496, [-1, 0, 0]),
  ):
    site = data.site(name)
    camera = data.camera(name)
    position = torso.xpos + rotation @ [x, 0, .367399]
    np.testing.assert_allclose(site.xpos, position, atol=1e-9)
    np.testing.assert_allclose(camera.xpos, position, atol=1e-9)
    np.testing.assert_allclose(camera.xmat, site.xmat, atol=1e-9)
    camera_rotation = camera.xmat.reshape(3, 3)
    np.testing.assert_allclose(-camera_rotation[:, 2], rotation @ forward, atol=1e-9)
    np.testing.assert_allclose(camera_rotation[:, 1], rotation @ [0, 0, 1], atol=1e-9)

  retarget = json.loads(robot.retarget_config_path.read_text())
  assert retarget["target_joint_names"] == [
    model.joint(model.actuator_trnid[i, 0]).name for i in range(model.nu)
  ]
  assert "Neck1" not in retarget["ik_map"]
  for mapping in retarget["ik_map"].values():
    for key in ("t_body", "r_body"):
      assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mapping[key]) >= 0
