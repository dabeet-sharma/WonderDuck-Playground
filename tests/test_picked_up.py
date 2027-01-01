"""The pick-up reaction: detector, moods, the two tantrum networks, and full trials."""

import json
import socket
import threading

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from mjlab_microduck.wonderduck.picked_up import reaction, safety, tantrum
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
def folder(tmp_path_factory):
    return str(tantrum.export(tmp_path_factory.mktemp("skills")))


@pytest.fixture(scope="module")
def skill(folder):
    return f"{folder}/tantrum.onnx"


@pytest.fixture(scope="module")
def careful(folder):
    return f"{folder}/tantrum_careful.onnx"


def stand_first(duck, seconds=2.):
    """Let the duck see itself standing on the floor, and return the time afterwards."""
    for i in range(round(seconds * 50)):
        assert duck.update(frame(i * .02)) == []
    return seconds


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
    start = stand_first(duck)
    duck.detector.lifted = True
    first = duck.update(frame(start))
    assert "robot.sound" in methods(first) and "robot.do" not in methods(first)
    kicks = [("robot.do", {"skill": "tantrum"}) in duck.update(frame(start + i * .02, "tantrum"))
             for i in range(1, 100)]
    assert kicks.index(True) * .02 >= .3
    # The runtime drops a repeating skill unless it is asked again within 0.15 s.
    assert max(np.diff(np.flatnonzero(kicks))) * .02 < .15
    duck.detector.lifted = False
    assert duck.update(frame(start + 2., "tantrum")) == [("robot.stop", {}), ("robot.mouth", {"open": 0.})]
    assert duck.update(frame(start + 2.02)) == []


@pytest.mark.parametrize("before", ("walk", "velstand", "stand"))
def test_asks_for_the_careful_skill_unless_it_stood_for_a_while(duck, before):
    # Half a second of standing is too little: it may still be stopping from a walk.
    for i in range(25):
        duck.update(frame(i * .02, before))
    duck.detector.lifted = True
    asked = [params["skill"] for i in range(25, 60) for method, params in duck.update(frame(i * .02, before))
             if method == "robot.do"]
    assert asked and set(asked) == {"tantrum_careful"}
    # While the careful skill opens, its still legs are not taken for a landing.
    duck.detector.lifted = False
    assert duck.update(frame(1.2, "tantrum_careful")) and duck.mood == "mad"
    duck.detector.lifted = False
    assert ("robot.stop", {}) in duck.update(frame(2., "tantrum_careful"))


def test_does_not_stop_motion_it_did_not_start(duck):
    duck.detector.lifted = True
    duck.update(frame(0., "walk"))
    duck.detector.lifted = False
    assert "robot.stop" not in methods(duck.update(frame(.02, "walk")))


def test_sulks_instead_of_kicking_forever(duck):
    duck.detector.lifted = True
    late = [method for i in range(1500) for method in methods(duck.update(frame(i * .02, "tantrum_careful")))
            if i > 520]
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


@pytest.mark.parametrize("name", reaction.SKILLS)
def test_tantrum_matches_the_robot_contract(folder, name):
    model = onnx.load(f"{folder}/{name}.onnx")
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


def test_starts_again_after_a_stop_cleared_the_last_action(skill, careful):
    # robot.stop leaves an all-zero previous action behind, which must not look like a kick.
    for path, first in ((skill, 0), (careful, round(tantrum.ARRIVE + tantrum.PROBE))):
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        observation = np.zeros((1, 61), np.float32)
        state = {name: np.full((1, 1, 1), 5., np.float32) for name in ("h_in", "c_in")}  # left by the last run
        kicks = []
        for _ in range(40):
            action, state["h_in"], state["c_in"] = session.run(None, {"obs": observation, **state})
            kicks.append(tantrum.is_kick(action[0]))
            observation[0, 34:48] = observation[0, 6:20] = action[0]
        assert kicks.index(True) == first and all(kicks[first:])


def test_careful_skill_stands_then_holds_still_then_kicks_in_the_air(careful):
    actions = rollout(careful, lambda step: 0.)
    stands, holds = round(tantrum.ARRIVE), round(tantrum.PROBE)
    legs = np.r_[0:5, 9:14]
    assert np.abs(actions[:stands, legs]).max() > .01          # the standing policy
    assert np.allclose(actions[stands:stands + holds, legs], 0.)  # the home pose
    kicks = kicking(actions)
    assert not kicks[:stands + holds].any() and kicks[stands + holds:].all()


def test_careful_skill_does_not_kick_on_the_floor(careful):
    assert not kicking(rollout(careful, lambda step: .1)).any()


def test_careful_skill_kicks_once_it_is_lifted_after_all(careful):
    kicks = kicking(rollout(careful, lambda step: .1 if step < 60 else 0.))
    assert not kicks[:60].any() and kicks[100:].all()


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
def test_simulated_pick_up(folder, seed):
    result = episode((seed, folder, True, MODEL, True))
    assert result["noticed_s"] < 1.5 and result["kicking_share"] > .5
    assert result["calm_s"] is not None and not result["fell"] and result["on_its_feet"]


def test_simulated_mistake_on_the_floor(folder):
    result = safety.trial(("stuck", 802_000, folder, MODEL))
    assert not result["fell"] and result["on_its_feet"] and result["sulked"]
