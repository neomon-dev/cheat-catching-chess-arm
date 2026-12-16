"""Cyberwave adapter against a fake SDK. No network and no credits."""

import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from chess_arm.kinematics import so101_simulation_limits
from chess_arm.planner import Pose, Trajectory
from chess_arm.robot import CyberwaveRobotBackend


class _Calibration:
    def to_dict(self):
        return {
            "joint_calibration": {
                "_1": {"range_min": -2.0, "range_max": 2.0},
                "_2": {"range_min": -1.5, "range_max": 1.5},
                "_3": {"range_min": -1.7, "range_max": 1.7},
                "_4": {"range_min": -1.6, "range_max": 1.6},
                "_5": {"range_min": -2.5, "range_max": 2.5},
                "_6": {"range_min": 0.0, "range_max": 1.2},
            }
        }


class _DictJoints:
    """Tutorial shape: ``get()`` returns ``{sdk_name: radians}``."""

    def __init__(self):
        self.calls = []
        self.state = {}
        self.calibration = self

    def get(self, robot_type="follower"):
        if robot_type == "follower" and not self.state:
            return _Calibration()
        return dict(self.state)

    def set(self, name, position, degrees=True, **kwargs):
        self.calls.append({"name": name, "position": position, "degrees": degrees})
        radians = math.radians(position) if degrees else position
        self.state[name] = radians


class _PerJointJoints:
    """Uploaded JointController: ``get(name)`` and ``get_all()`` are radians."""

    def __init__(self):
        self.calls = []
        self.state = {}

    def set(self, name, position, degrees=True, **kwargs):
        self.calls.append({"name": name, "position": position, "degrees": degrees})
        self.state[name] = math.radians(position) if degrees else position

    def get(self, joint_name):
        if joint_name not in self.state:
            raise RuntimeError(f"no telemetry for {joint_name}")
        return self.state[joint_name]

    def get_all(self):
        return dict(self.state)


class _SilentJoints(_PerJointJoints):
    def get(self, joint_name):
        raise RuntimeError("no telemetry")

    def get_all(self):
        return {}


class _Alerts:
    def __init__(self):
        self.created = []

    def create(self, **kwargs):
        self.created.append(kwargs)
        return kwargs


class _Robot:
    def __init__(self, joints):
        self.joints = joints
        self.alerts = _Alerts()
        self.uuid = "robot-uuid"
        self.frames = 0

    def get_controllable_joint_names(self):
        return ["_1", "_2", "_3", "_4", "_5", "_6"]

    def get_calibration(self, robot_type="follower"):
        return _Calibration()

    def capture_frame(self, format="path", **kwargs):
        self.frames += 1
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        image[..., 0] = 10  # B
        image[..., 2] = 200  # R
        return image


class _Client:
    def __init__(self, robot):
        self.robot = robot
        self.modes = []
        self.twins = []

    def twin(self, **kwargs):
        self.twins.append(kwargs)
        return self.robot

    def affect(self, mode, **kwargs):
        self.modes.append(mode)
        return self


def _trajectory(angle=10.0):
    joints = {str(index): angle for index in range(1, 7)}
    pose = Pose(joints, 100.0, 0.0, 12.0, "hold", event="grasp")
    return Trajectory([pose], [pose], "hold")


def test_connect_affects_simulation_and_maps_joint_names():
    robot = _Robot(_DictJoints())
    client = _Client(robot)
    backend = CyberwaveRobotBackend(twin_id="twin-uuid", client=client, robot=None)
    backend.connect()
    assert client.modes == ["simulation"]
    assert client.twins == [{"twin_id": "twin-uuid"}]
    assert backend.name_map["1"] == "_1"
    assert backend.name_map["6"] == "_6"
    # Calibration ranges were radians. 2 rad is about 114.6°, then the margin.
    lower, upper = backend.limits.usable("1")
    assert lower == pytest.approx(math.degrees(-2.0) + 3.0)
    assert upper == pytest.approx(math.degrees(2.0) - 3.0)


def test_set_uses_degrees_and_sdk_names_and_readback_accepts_a_dict():
    joints = _DictJoints()
    # Seed a non-empty state so calibration get() is not confused with joint get().
    # The dict-shaped fake uses get() for both; connect reads calibration first,
    # while state is still empty, and execute reads joints after set().
    robot = _Robot(joints)
    client = _Client(robot)
    backend = CyberwaveRobotBackend(client=client, robot=robot, limits=so101_simulation_limits())
    backend.connect()
    backend.execute(_trajectory(20.0))
    assert joints.calls
    assert all(call["degrees"] is True for call in joints.calls)
    assert {call["name"] for call in joints.calls} == {"_1", "_2", "_3", "_4", "_5", "_6"}
    assert joints.calls[0]["position"] == pytest.approx(20.0)
    assert backend.joint_degrees()["1"] == pytest.approx(20.0, abs=1e-6)


def test_uploaded_joint_controller_shape_and_clamp():
    joints = _PerJointJoints()
    robot = _Robot(joints)
    robot.get_calibration = None
    client = _Client(robot)
    backend = CyberwaveRobotBackend(client=client, robot=robot)
    # No calibration handle and no get_calibration: keep the simulation window,
    # whose usable max on joint 2 is 177°.
    backend.connect()
    wild = {str(index): 0.0 for index in range(1, 7)}
    wild["2"] = 179.0  # usable max is 177° inside the ±180° simulation window
    pose = Pose(wild, 0, 0, 12, "clamp", event="grasp")
    backend.execute(Trajectory([pose], [pose], "clamp"))
    lift = next(call for call in joints.calls if call["name"] == "_2")
    assert lift["degrees"] is True
    # Catalog shoulder-lift stop is +100°. 179° is clamped onto that stop.
    assert lift["position"] == pytest.approx(100.0)


def test_missing_telemetry_raises_instead_of_passing():
    robot = _Robot(_SilentJoints())
    client = _Client(robot)
    backend = CyberwaveRobotBackend(client=client, robot=robot, limits=so101_simulation_limits())
    robot.joints_calibration_holder = _Calibration()
    backend.name_map = {str(index): f"_{index}" for index in range(1, 7)}
    backend._robot = robot
    backend.connected = True
    with pytest.raises(RuntimeError, match="no telemetry"):
        backend.execute(_trajectory())


def test_capture_converts_bgr_and_alert_uses_documented_fields():
    robot = _Robot(_PerJointJoints())
    client = _Client(robot)
    backend = CyberwaveRobotBackend(
        twin_id="arm",
        camera_twin_id="cam",
        client=client,
        robot=robot,
        limits=so101_simulation_limits(),
    )
    robot.joints.calibration = None
    backend.connect()
    assert {"twin_id": "cam"} in client.twins
    frame = backend.capture_frame()
    # Source B channel 10 became the RGB blue channel; source R 200 became red.
    assert frame[0, 0, 0] == 200
    assert frame[0, 0, 2] == 10
    backend.raise_alert(
        {
            "name": "Cheating detected: pawn e4 to c4",
            "description": "Illegal move. Restoring it from c4 to e4.",
            "alert_type": "cheating_detected",
            "severity": "warning",
            "category": "business",
            "source_type": "simulation",
        }
    )
    created = robot.alerts.created[0]
    assert created["alert_type"] == "cheating_detected"
    assert created["description"].startswith("Illegal move")
    assert "message" not in created
    assert created["source_type"] == "simulation"
    assert created["category"] == "business"


def test_capabilities_helper_is_preferred_when_it_imports(monkeypatch):
    module = types.ModuleType("cyberwave.twin.capabilities")

    def controllable_joint_names(robot):
        return ["j1", "j2", "j3", "j4", "j5", "j6"]

    module.controllable_joint_names = controllable_joint_names
    twin_pkg = types.ModuleType("cyberwave.twin")
    monkeypatch.setitem(sys.modules, "cyberwave.twin", twin_pkg)
    monkeypatch.setitem(sys.modules, "cyberwave.twin.capabilities", module)
    robot = _Robot(_PerJointJoints())
    client = _Client(robot)
    backend = CyberwaveRobotBackend(client=client, robot=robot, limits=so101_simulation_limits())
    robot.joints.calibration = None
    backend.connect()
    assert backend.name_map == {str(index): f"j{index}" for index in range(1, 7)}
    backend.execute(_trajectory(0.0))
    assert robot.joints.calls[0]["name"] == "j1"
    assert robot.joints.calls[0]["degrees"] is True


class _EmptyCalibration:
    def to_dict(self):
        return {"joint_calibration": {}}


class _FlakyCamera:
    def __init__(self):
        self.calls = 0

    def capture_frame(self, format="numpy", **kwargs):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("404 no frame available")
        image = np.zeros((360, 640, 3), dtype=np.uint8)
        image[..., 0] = 180
        image[..., 2] = 20
        return image


class _ActiveSimulation:
    def __init__(self):
        self.stops = 0

    def stop(self):
        self.stops += 1


def test_empty_follower_calibration_uses_catalog_stops():
    robot = _Robot(_PerJointJoints())
    robot.get_calibration = lambda robot_type="follower": _EmptyCalibration()
    backend = CyberwaveRobotBackend(client=_Client(robot), robot=robot)
    backend.connect()
    assert backend.limits.usable("1") == (-110.0, 110.0)
    assert backend.limits.usable("3") == (-100.0, 90.0)
    assert backend.limits.usable("4") == (-95.0, 95.0)
    assert backend.limits.usable("6") == (-10.0, 100.0)


def test_parked_capture_retries_a_404_and_accepts_640x360():
    joints = _PerJointJoints()
    robot = _Robot(joints)
    robot.get_calibration = None
    camera = _FlakyCamera()
    backend = CyberwaveRobotBackend(client=_Client(robot), robot=robot)
    backend.connect()
    backend._camera = camera
    backend.frame_retry_delay_s = 0.0
    frame = backend.capture_frame()
    assert camera.calls == 2
    assert frame.shape == (360, 640, 3)
    assert frame[0, 0, 0] == 20
    assert frame[0, 0, 2] == 180
    assert any(
        call["name"] == "_1" and call["position"] == pytest.approx(-90.0) and call["degrees"] is True
        for call in joints.calls
    )


def test_close_stops_the_mujoco_run_once():
    robot = _Robot(_PerJointJoints())
    robot.get_calibration = None
    client = _Client(robot)
    active = _ActiveSimulation()

    class _Sims:
        def get_active(self, env_id):
            assert env_id == "env-1"
            return active

    client.environments = types.SimpleNamespace(simulations=_Sims())
    client.config = types.SimpleNamespace(environment_id="env-1")
    backend = CyberwaveRobotBackend(client=client, robot=robot, runtime_mode="simulation")
    backend.connect()
    backend.close()
    backend.close()
    assert active.stops == 1


def test_open_client_does_not_pass_workspace_id(monkeypatch):
    import os

    captured: dict = {}

    class _FakeCyberwave:
        def __init__(self, *args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs

    package = types.ModuleType("cyberwave")
    package.Cyberwave = _FakeCyberwave
    monkeypatch.setitem(sys.modules, "cyberwave", package)
    monkeypatch.setenv("CYBERWAVE_WORKSPACE_ID", "do-not-pass")
    from chess_arm.robot import open_cyberwave_client

    open_cyberwave_client()
    assert captured["args"] == ()
    assert "workspace_id" not in captured["kwargs"]
    assert os.environ["CYBERWAVE_WORKSPACE_ID"] == "do-not-pass"


def test_live_runner_stops_before_connecting_when_the_key_is_missing():
    import os
    import subprocess

    env = os.environ.copy()
    env.pop("CYBERWAVE_API_KEY", None)
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_live_mujoco.py"
    completed = subprocess.run(
        [sys.executable, str(script), "--check-motion"],
        cwd=script.parents[1],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 1
    assert "CYBERWAVE_API_KEY" in completed.stderr


class _FakeTwin:
    def __init__(self, log, twin_id):
        self.log, self.twin_id = log, twin_id

    def edit_position(self, x, y, z):
        self.log.append(("edit", self.twin_id, round(x, 4), round(y, 4), round(z, 4)))


class _FakeTeleportApi:
    def __init__(self, log):
        self.log = log

    def src_app_api_twins_teleport_twin_in_simulation(self, twin_id, body):
        p = body["position"]
        self.log.append(("teleport", twin_id, round(p["x"], 4), round(p["y"], 4), round(p["z"], 4)))


class _FakeClient:
    def __init__(self):
        self.log = []
        self.twins = types.SimpleNamespace(api=_FakeTeleportApi(self.log))

    def twin(self, twin_id):
        return _FakeTwin(self.log, twin_id)


def _assist(client):
    from chess_arm.robot import SimGraspAssist

    return SimGraspAssist(
        client,
        {"pawn": (33.3, -140.6), "spare": (-101.2, -119.1)},
        on_board=lambda x, y: -79.2 <= x <= 120.8 and -303.1 <= y <= -103.1,
        board_z_m=0.0043,
        table_z_m=0.0018,
        settle_s=0.0,
    )


def test_grasp_assist_keeps_the_piece_in_place_at_grasp_and_places_it_only_once_the_arm_is_clear():
    client = _FakeClient()
    assist = _assist(client)
    assist.on_event("grasp", 34.0, -141.0)
    assert assist.held == "pawn"
    # Gripped: it stays on its square, never parked lying on the table.
    assert [e for e in client.log if e[0] == "teleport"] == []
    client.log.clear()
    assist.on_event("release", 33.3, -190.6)
    assert assist.held is None
    # Jaws just opened around the square: nothing is dropped into them.
    assert client.log == []
    assist.on_event("clear", 33.3, -190.6)
    assert [e for e in client.log if e[0] == "teleport"] == [("teleport", "pawn", 0.0333, -0.1906, 0.0043)]
    # No REST edit_position while the arm moves; it is written after parking.
    assert not [e for e in client.log if e[0] == "edit"]
    assert assist.positions["pawn"] == (33.3, -190.6)


def test_grasp_assist_uses_table_and_felt_heights_off_the_board_and_ignores_empty_grasps():
    from chess_arm.robot import SimGraspAssist

    client = _FakeClient()
    assist = SimGraspAssist(
        client,
        {"pawn": (33.3, -140.6), "spare": (-101.2, -119.1)},
        on_board=lambda x, y: -79.2 <= x <= 120.8 and -303.1 <= y <= -103.1,
        board_z_m=0.0043,
        table_z_m=0.0018,
        settle_s=0.0,
        felt_z_m=0.0024,
        felt_rects_mm=((131.8, 180.0, -273.0, -105.0),),
    )
    assist.on_event("grasp", 300.0, 0.0)
    assert assist.held is None
    assist.on_event("release", 0.0, 0.0)
    assist.on_event("clear", 0.0, 0.0)
    assert client.log == []
    assist.on_event("grasp", -101.0, -119.0)
    assist.on_event("release", 33.3, -190.6)
    assist.on_event("clear", 33.3, -190.6)
    assert any(e[0] == "teleport" and e[1] == "spare" and np.allclose(e[2:], (0.0333, -0.1906, 0.0043)) for e in client.log)
    assist.move("pawn", 142.8, -119.1)  # graveyard felt
    assert ("teleport", "pawn", 0.1428, -0.1191, 0.0024) in client.log
    assist.move("pawn", 300.0, -40.0)  # bare table
    assert ("teleport", "pawn", 0.3, -0.04, 0.0018) in client.log


def test_recover_gives_a_carried_piece_back_to_its_tracked_square():
    client = _FakeClient()
    assist = _assist(client)
    assist.on_event("grasp", 34.0, -141.0)
    client.log.clear()
    assist.recover()
    assert assist.held is None
    assert client.log == [("teleport", "pawn", 0.0333, -0.1406, 0.0043)]


class _RotationTeleportApi(_FakeTeleportApi):
    def src_app_api_twins_teleport_twin_in_simulation(self, twin_id, body):
        super().src_app_api_twins_teleport_twin_in_simulation(twin_id, body)
        r = body["rotation"]
        self.log.append(("rotation", twin_id, r["w"], r["x"], r["y"], r["z"]))


def test_settle_recent_stands_every_tracked_piece_upright_after_a_trajectory():
    client = _FakeClient()
    client.twins = types.SimpleNamespace(api=_RotationTeleportApi(client.log))
    assist = _assist(client)
    assist.begin_trajectory()
    assist.on_event("grasp", 34.0, -141.0)
    assist.on_event("release", 33.3, -190.6)
    assist.on_event("clear", 33.3, -190.6)
    client.log.clear()

    assist.settle_recent()

    teleports = [e for e in client.log if e[0] == "teleport"]
    assert sorted(e[1] for e in teleports) == ["pawn", "spare"]
    assert ("teleport", "pawn", 0.0333, -0.1906, 0.0043) in teleports
    assert ("teleport", "spare", -0.1012, -0.1191, 0.0018) in teleports
    rotations = [e for e in client.log if e[0] == "rotation"]
    assert len(rotations) == 2 and all(e[2:] == (1.0, 0.0, 0.0, 0.0) for e in rotations)
    # Only the piece the arm moved gets the stored-placement write.
    assert [e for e in client.log if e[0] == "edit"] == [("edit", "pawn", 0.0333, -0.1906, 0.0043)]
    assert assist.positions == {"pawn": (33.3, -190.6), "spare": (-101.2, -119.1)}

    # Nothing released since: no trajectory to settle after.
    client.log.clear()
    assist.settle_recent()
    assert client.log == []


class _BatchJoints(_DictJoints):
    """SDK 0.7 shape: ``set({joint: value}, degrees=True)`` is one message."""

    def set(self, values, position=None, degrees=False, **kwargs):
        if isinstance(values, dict):
            self.calls.append({"batch": dict(values), "degrees": degrees})
            for name, value in values.items():
                self.state[name] = math.radians(value) if degrees else value
        else:
            super().set(values, position, degrees=degrees)


def _two_pose_trajectory():
    a = Pose({str(i): 0.0 for i in range(1, 7)}, 0.0, 0.0, 10.0, "a", hold_s=0.2)
    b = Pose({str(i): 10.0 for i in range(1, 7)}, 0.0, 0.0, 10.0, "b", event="grasp")
    return Trajectory([a, b], [a, b], "two")


def test_execute_sends_one_batched_message_per_pose_and_paces_them(monkeypatch):
    joints = _BatchJoints()
    robot = _Robot(joints)
    robot.joints_calibration_holder = _Calibration()
    backend = CyberwaveRobotBackend(client=_Client(robot), robot=robot, step_s=0.05)
    sleeps = []
    monkeypatch.setattr("chess_arm.robot.time.sleep", sleeps.append)
    backend.execute(_two_pose_trajectory())
    batches = [call for call in joints.calls if "batch" in call]
    assert len(batches) == 2 and len(joints.calls) == 2
    assert set(batches[0]["batch"]) == {"_1", "_2", "_3", "_4", "_5", "_6"} or set(batches[0]["batch"]) == {"1", "2", "3", "4", "5", "6"}
    assert all(call["degrees"] is True for call in batches)
    # Paced on a fixed clock (never more than one tick) plus the first pose's dwell.
    assert 0.2 in sleeps
    assert all(0.0 <= s <= 0.05 + 1e-6 for s in sleeps if s != 0.2)


def test_execute_falls_back_to_per_joint_sets_for_an_sdk_without_the_mapping_form():
    joints = _PerJointJoints()
    robot = _Robot(joints)
    backend = CyberwaveRobotBackend(client=_Client(robot), robot=robot, step_s=0.0)
    backend.execute(_two_pose_trajectory())
    assert len(joints.calls) == 12
    assert backend._batch_joints is False


def test_move_glides_from_the_last_commanded_pose_in_small_steps(monkeypatch):
    joints = _BatchJoints()
    robot = _Robot(joints)
    backend = CyberwaveRobotBackend(client=_Client(robot), robot=robot, step_s=0.05)
    monkeypatch.setattr("chess_arm.robot.time.sleep", lambda s: None)
    backend._last_command = {str(i): 0.0 for i in range(1, 7)}
    backend.move_joints({str(i): 30.0 for i in range(1, 7)}, verify=False)
    values = [call["batch"][backend.name_map["1"]] for call in joints.calls]
    assert values[-1] == pytest.approx(30.0) and len(values) > 10
    assert all(0 <= b - a <= 3.5 + 1e-6 for a, b in zip([0.0] + values, values))


def test_require_encoders_waits_for_soft_servo_to_settle(monkeypatch) -> None:
    robot = object()
    backend = CyberwaveRobotBackend(
        twin_id="arm-twin",
        step_s=0.05,
        encoder_tolerance_deg=5.0,
        encoder_settle_s=1.0,
    )
    backend._robot = robot

    readings = iter(
        [
            {"1": 0.0, "2": 9.0, "3": 0.0, "4": -8.0, "5": 0.0, "6": 0.0},
            {"1": 0.0, "2": 1.2, "3": 0.0, "4": -0.8, "5": 0.0, "6": 0.0},
        ]
    )
    monkeypatch.setattr(backend, "joint_degrees", lambda: next(readings))
    sleeps: list[float] = []
    monkeypatch.setattr("chess_arm.robot.time.sleep", sleeps.append)

    backend._require_encoders({"1": 0.0, "2": 0.0, "3": 0.0, "4": 0.0, "5": 0.0, "6": 0.0})
    assert len(sleeps) == 1


def test_grasp_assist_carries_the_piece_under_the_jaws_without_edit_position():
    from chess_arm.robot import SimGraspAssist

    calls = []

    class _Api:
        def src_app_api_twins_teleport_twin_in_simulation(self, twin_id, body):
            calls.append(("teleport", twin_id, body["position"]["x"], body["position"]["y"], body["position"]["z"], body["rotation"]))

    class _Twins:
        api = _Api()

    class _Twin:
        def __init__(self, twin_id):
            self.twin_id = twin_id

        def edit_position(self, **kw):
            calls.append(("edit", self.twin_id, kw))

    class _Client:
        twins = _Twins()

        def twin(self, twin_id):
            return _Twin(twin_id)

    assist = SimGraspAssist(
        _Client(),
        {"pawn": (10.0, -150.0), "king": (60.0, -300.0)},
        on_board=lambda x, y: True,
        board_z_m=0.0043,
        table_z_m=0.0018,
        settle_s=0.0,
        piece_heights_m={"pawn": 0.0283, "king": 0.042},
        async_carry=True,
    )
    assist.on_event("grasp", 10.0, -150.0)
    assert assist.held == "pawn"
    for x, y in ((10.0, -150.0), (10.0, -175.0), (10.0, -200.0)):
        assist.on_event("carry", x, y)
    assist.flush_carry()
    assert [(c[1], c[2]) for c in assist.carry_log] == [(10.0, -150.0), (10.0, -175.0), (10.0, -200.0)]
    carry_z = assist.carry_z("pawn")
    assert abs(carry_z - (0.0043 + 0.060 - 0.0283)) < 1e-9
    assert 0.025 < carry_z - 0.0043 < 0.055  # visibly lifted, top below the fingertips
    assert assist.carry_z("king") - 0.0043 >= 0.015
    flights = [c for c in calls if c[0] == "teleport" and abs(c[4] - carry_z) < 1e-9]
    assert flights and all(c[5] == {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0} for c in flights)
    assert not any(c[0] == "edit" for c in calls)
    assist.on_event("release", 10.0, -200.0)
    assist.on_event("clear", 10.0, -200.0)
    last = calls[-1]
    assert last[0] == "teleport" and abs(last[4] - 0.0043) < 1e-9 and abs(last[3] + 0.2) < 1e-9
    assert not any(c[0] == "edit" for c in calls)
    assist.settle_recent()
    assert any(c[0] == "edit" and c[1] == "pawn" for c in calls)
    assert not any(c[0] == "edit" and c[1] == "king" for c in calls)


def test_carried_piece_follows_the_gripper_height():
    client = _FakeClient()
    assist = _assist(client)
    assist._executor = None  # send teleports in line so the log is in order
    assist.tip_locator = lambda joints: (joints["x"], joints["y"], joints["z"])
    assist.on_event("grasp", 34.0, -141.0)
    assist.on_event("carry", 34.0, -141.0)
    client.log.clear()
    assist.follow({"x": 34.0, "y": -160.0, "z": 55.0})
    assist.follow({"x": 34.0, "y": -190.0, "z": 15.0})
    zs = [e[4] for e in client.log if e[0] == "teleport"]
    # Lifted 40 mm while high, then back on the board as the jaws come down.
    assert zs == [pytest.approx(0.0043 + 0.040), pytest.approx(0.0043)]

