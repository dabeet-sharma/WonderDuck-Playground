"""The pick-up reaction: detector, moods, tantrum network, and one full pick-up."""

import json
import socket
import threading

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from mjlab_microduck.wonderduck.picked_up import reaction, tantrum
from mjlab_microduck.wonderduck.picked_up.evaluate import DETECTOR, episode

MODEL = json.loads(DETECTOR.read_text())
# One noise-free frame of the simulated robot standing still, as robot.state reports it.
STAND = {
    "joints": [-.109, -.096, -.372, -.061, .310, .344, .349, -.014, -.014, 0., -.016, .098, .382, .048, -.334],
    "targets": [-.089, -.294, -.433, -.148, .319, .316, .297, -.035, -.026, 0., -.004, .306, .370, .245, -.396],
    "velocities": [0.] * 15,
    "imu": {"gyro": [0., 0., 0.]},
    "safety": {"fallen": False, "limp": False, "gravity": [0., 0., -1.]},
}


def frame(t=0., policy="stand", fallen=False):
    return {**STAND, "t": t, "policy": policy, "safety": {**STAND["safety"], "fallen": fallen}}


class FixedDetector:
    lifted, score = False, 1.

    def update(self, state):
        return self.lifted

    def reset(self):
        self.lifted = False


@pytest.fixture
def duck():
    duck = reaction.AngryDuck(MODEL, seed=0)
    duck.detector = FixedDetector()
    return duck


@pytest.fixture(scope="module")
def skill(tmp_path_factory):
    path = tmp_path_factory.mktemp("skill") / "tantrum.onnx"
    onnx.save(tantrum.build(), path)
    return str(path)


def methods(commands):
    return [method for method, _ in commands]


def test_standing_still_is_not_lifted():
    detector = reaction.LiftDetector(MODEL)
    assert not any(detector.update(frame(i * .02)) for i in range(200))
    assert detector.score < -1.


def test_sitting_and_lying_never_start_a_tantrum():
    duck = reaction.AngryDuck(MODEL, seed=0)
    for policy, fallen in (("sit", False), ("rise", False), ("held", False), ("stand", True)):
        assert all(duck.update(frame(i * .02, policy, fallen)) == [] for i in range(100))


def test_missing_velocities_are_reported():
    with pytest.raises(ValueError, match="velocities"):
        reaction.LiftDetector(MODEL).update({**frame(), "velocities": []})


def test_shouts_before_kicking_and_calms_down(duck):
    duck.detector.lifted = True
    first = duck.update(frame(0.))
    assert "robot.sound" in methods(first) and "robot.do" not in methods(first)
    kicks = [("robot.do", {"skill": "tantrum"}) in duck.update(frame(i * .02, "tantrum")) for i in range(1, 100)]
    assert kicks.index(True) * .02 >= .3
    # The runtime drops a repeating skill unless it is asked again within 0.15 s.
    assert max(np.diff(np.flatnonzero(kicks))) * .02 < .15
    duck.detector.lifted = False
    assert duck.update(frame(2., "tantrum")) == [("robot.stop", {}), ("robot.mouth", {"open": 0.})]
    assert duck.update(frame(2.02)) == []


def test_does_not_stop_motion_it_did_not_start(duck):
    duck.detector.lifted = True
    duck.update(frame(0., "walk"))
    duck.detector.lifted = False
    assert "robot.stop" not in methods(duck.update(frame(.02, "walk")))


def test_sulks_instead_of_kicking_forever(duck):
    duck.detector.lifted = True
    late = [method for i in range(1500) for method in methods(duck.update(frame(i * .02, "tantrum"))) if i > 520]
    assert "robot.do" not in late and "robot.sound" in late


def test_gives_up_when_tipped_over(duck):
    duck.detector.lifted = True
    duck.update(frame(0.))
    for i in range(1, 80):
        commands = duck.update(frame(i * .02, fallen=True))
        assert "robot.do" not in methods(commands)
    assert duck.mood == "calm"


def rollout(skill, sag, steps=200, repeat=round(reaction.SKILL_SECONDS * 50)):
    """Kick with perfect servos whose knees give way by ``sag(step)`` radians."""
    session = ort.InferenceSession(skill, providers=["CPUExecutionProvider"])
    observation = np.zeros((1, 61), np.float32)
    observation[0, 5] = -1.
    # The last action of the policy that was running before the tantrum.
    observation[0, 34:48] = np.linspace(-.1, .1, 14)
    actions = []
    for step in range(steps):
        if step % repeat == 0:  # the runtime clears the state each time it repeats a skill
            state = {name: np.zeros((1, 1, 1), np.float32) for name in ("h_in", "c_in")}
        action, state["h_in"], state["c_in"] = session.run(None, {"obs": observation, **state})
        actions.append(action[0])
        observation[0, 34:48] = observation[0, 6:20] = action[0]
        observation[0, 6 + 3] += sag(step)
        observation[0, 6 + 12] -= sag(step)
    return np.array(actions)


def kicking(actions):
    return np.array([tantrum.is_kick(action) for action in actions])


def test_tantrum_matches_the_robot_contract(skill):
    model = onnx.load(skill)
    assert [i.name for i in model.graph.input] == ["obs", "h_in", "c_in"]
    assert [o.name for o in model.graph.output] == ["actions", "h_out", "c_out"]
    notes = {entry.key: entry.value for entry in model.metadata_props}
    assert tuple(notes["joint_names"].split(",")) == tantrum.JOINTS
    assert len(notes["default_joint_pos"].split(",")) == 14


def test_kicks_in_the_air_with_alternating_legs(skill):
    actions = rollout(skill, lambda step: 0.)[60:]
    knee = actions[:, 3]
    assert np.ptp(knee) == pytest.approx(2 * tantrum.KNEE, rel=.05)
    assert np.allclose(actions[:, 3], actions[:, 12]) and np.allclose(actions[:, 2], actions[:, 11])
    turns = np.sum((knee[:-1] < 0) & (knee[1:] >= 0)) / (len(knee) / 50.)
    assert turns == pytest.approx(tantrum.KICK_HZ, abs=.5)


def test_landing_hands_the_legs_to_the_standing_policy(skill):
    kicks = kicking(rollout(skill, lambda step: .1 if step >= 110 else 0.))
    assert kicks[40:110].all()
    assert not kicks[112:].any()


def test_one_light_step_on_the_floor_does_not_start_a_kick(skill):
    # Clearing the state right after a landing must not restart the kicking either.
    kicks = kicking(rollout(skill, lambda step: 0. if step < 117 or step % 5 == 0 else .1))
    assert not kicks[121:].any()


def test_kicks_again_when_lifted_again(skill):
    kicks = kicking(rollout(skill, lambda step: .1 if 110 <= step < 150 else 0.))
    assert not kicks[112:150].any() and kicks[190:].all()


def test_starts_kicking_even_if_flailing_legs_look_loaded(skill):
    # Before the lift is noticed, the standing policy can throw the legs about in the air.
    assert kicking(rollout(skill, lambda step: .3 if step < 10 else 0.)).all()


def test_client_speaks_the_robot_protocol(tmp_path):
    path = str(tmp_path / "robotd.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(2)
    heard = []

    def serve():
        commands, stream = server.accept()[0], server.accept()[0]
        request = json.loads(stream.makefile().readline())
        assert request["method"] == "robot.subscribe" and request["params"] == {"hz": 50}
        for message in ({"id": 1, "result": {"accepted": True}}, {"method": "robot.state", "params": frame(1.)}):
            stream.sendall((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())
        heard.append(json.loads(commands.makefile().readline()))
        stream.close()
        commands.close()

    thread = threading.Thread(target=serve)
    thread.start()
    robot = reaction.Robot(path)
    states = robot.states()
    assert next(states)["t"] == 1.
    robot.tell("robot.do", {"skill": "tantrum"})
    thread.join(5)
    server.close()
    assert heard == [{"jsonrpc": "2.0", "method": "robot.do", "params": {"skill": "tantrum"}}]


@pytest.mark.parametrize("seed", (100_000, 100_015))
def test_simulated_pick_up(skill, seed):
    result = episode((seed, skill, True, MODEL, True))
    assert result["noticed_s"] < 1.5 and result["kicking_share"] > .5
    assert result["calm_s"] is not None and not result["fell"] and result["on_its_feet"]
