"""CPU checks for the skates, the scripted gait, racecraft and the training task."""

import math

import mujoco
import numpy as np
import pytest

from mjlab_microduck.wonderduck.skating.gait import HOME_ANKLE, JOINTS, GaitCfg, Skater, leg_angles
from mjlab_microduck.wonderduck.skating.race import RaceCfg, race
from mjlab_microduck.wonderduck.skating.racer import Racer, RacerCfg, Rival
from mjlab_microduck.wonderduck.skating.rink import CONTROL_DT, WHEEL_DRAG, Conditions, Rink
from mjlab_microduck.wonderduck.skating.skates import MAX_SPREAD, SkateCfg, wheel_names
from mjlab_microduck.wonderduck.skating.track import Oval
from mjlab_microduck.wonderduck.skating.tune import drive


@pytest.fixture(scope="module")
def rink():
    return Rink()


def test_track_coordinates_agree_both_ways():
    track = Oval()
    for s in np.linspace(0, track.length, 150, endpoint=False):
        for offset in (-.4, 0., .3):
            x, y, heading = track.point(s, offset)
            found, across = track.locate((x, y))
            assert abs(track.gap(s, found)) < 1e-6 and across == pytest.approx(offset, abs=1e-6)
            step = track.point(s + 1e-4, offset)[:2] - (x, y)
            assert abs(math.remainder(math.atan2(step[1], step[0]) - heading, 2 * math.pi)) < .01


def test_skates_carry_the_duck_level(rink):
    rink.reset([(0., 0., 0.)])
    data, cfg = rink.data, SkateCfg()
    for geom in rink.wheel_geoms[0]:
        assert data.geom_xpos[geom, 2] == pytest.approx(cfg.wheel_radius, abs=.002)
    for side in ("left", "right"):
        assert data.body(f"duck0_{side}_foot").xpos[2] == pytest.approx(cfg.sole_height, abs=.002)
        assert max(abs(rink.model.joint(f"duck0_{side}_hip_roll").range)) <= .7
    assert rink.model.joint("duck0_left_hip_roll").range[1] == MAX_SPREAD
    assert rink.model.joint("duck0_right_hip_roll").range[0] == -MAX_SPREAD
    assert len(wheel_names()) == 4 and rink.model.nu == 14


def test_leg_angles_put_the_ankle_where_asked(rink):
    model, data = rink.model, mujoco.MjData(rink.model)
    for forward, up in (HOME_ANKLE, (.01, -.06), (-.02, -.07)):
        hip, knee, ankle = leg_angles(forward, up, 0.)
        for side, sign in (("left", 1), ("right", -1)):
            for part, value in (("hip_yaw", 0), ("hip_roll", 0), ("hip_pitch", hip), ("knee", knee),
                                ("ankle", ankle)):
                data.qpos[model.joint(f"duck0_{side}_{part}").qposadr[0]] = sign * value
        mujoco.mj_forward(model, data)
        for side in ("left", "right"):
            offset = data.body(f"duck0_{side}_ankle").xpos - data.body(f"duck0_{side}_hip_pitch").xpos
            assert offset[[0, 2]] == pytest.approx((forward, up), abs=1e-4)


def test_left_and_right_turns_mirror_each_other():
    """Swapping the legs of a left turn gives the right turn."""
    order = [JOINTS.index(name.replace("left", "?").replace("right", "left").replace("?", "right"))
             for name in JOINTS]
    home = np.array([Skater().step((0, 0, 0), (0, 0, -1), np.zeros(14), 0, 0)])[0]
    left, right = Skater(), Skater()
    for _ in range(80):
        a = left.step((.1, .2, .3), (.02, .03, -1), home, 1., .7)
        b = right.step((-.1, .2, -.3), (.02, -.03, -1), home, 1., -.7)
    signs = np.array([1. if name in ("neck_pitch", "head_pitch") else -1. for name in JOINTS])
    np.testing.assert_allclose(b, signs * a[order], atol=1e-6)


def test_the_duck_skates_forward_and_turns(rink):
    turned = []
    for turn in (0., 1., -1.):
        rows, fell = drive(rink, GaitCfg(), np.random.default_rng(3), [(.6, 0., 0.), (3., 1., 0.), (3., 1., turn)])
        assert not fell
        if turn == 0:
            assert rows[-1, 0] > 1.5
        turned.append(np.unwrap(rows[:, 2])[-1])
    assert turned[1] > .6 and turned[2] < -.6 and abs(turned[0]) < .5


def _follow(racer, rivals, seconds, *, top=.7, start=(0., 0.)):
    """A simple skater: turns as told, and speeds up and slows down within a second."""
    track, pose = racer.track, np.array(racer.track.point(*start))
    racer.reset(start[1])
    closest, progress, previous, speed = math.inf, 0., start[0], .4
    for _ in range(round(seconds / CONTROL_DT)):
        for rival in rivals:
            rival.s = (rival.s + rival.speed * CONTROL_DT) % track.length
            away = track.point(rival.s, rival.offset)[:2] - pose[:2]
            closest = min(closest, float(np.linalg.norm(away)))
        s, offset = track.locate(pose[:2])
        along = speed / (1 - track.curve(s) * offset / track.radius)
        push, turn = racer.act(pose, along, rivals)
        pose[2] += turn * racer.cfg.full_turn * CONTROL_DT
        speed += (push * top - speed) * CONTROL_DT
        pose[:2] += speed * CONTROL_DT * np.array([math.cos(pose[2]), math.sin(pose[2])])
        s, offset = track.locate(pose[:2])
        assert abs(offset) < track.half_width
        progress += track.gap(previous, s)
        previous = s
    return progress, closest


def test_racer_passes_a_slower_duck_without_touching_it():
    racer = Racer()
    for offset in (-.2, 0., .2):
        slow = Rival(s=1., offset=offset, speed=.25)
        progress, closest = _follow(racer, [slow], 15.)
        assert progress > 1. + .25 * 15 + .5       # Clearly in front at the end...
        assert closest > .16                       # ...with a brush of the elbows at most.
    # Without looking at others it does run into one of them.
    alone = Racer(cfg=RacerCfg(aware=False))
    assert min(_follow(alone, [Rival(1., offset, .25)], 15.)[1] for offset in alone.lanes()) < .1


def test_racer_waits_when_there_is_no_way_past():
    wall = [Rival(1., offset, .25) for offset in (-.36, -.12, .12, .36)]
    progress, closest = _follow(Racer(cfg=RacerCfg(wait_push=0.)), wall, 12.)
    assert progress < 1. + .25 * 12 and closest > .15


def test_a_race_is_repeatable_and_ranks_everyone():
    pair = Rink(2)
    cfg = RaceCfg(laps=1, seconds=4.)
    results = [race(pair, 5, cfg) for _ in range(2)]
    assert results[0] == results[1]
    assert sorted(results[0]["ranking"]) == [0, 1] and max(results[0]["metres"]) > 0


def test_random_conditions_stay_within_the_stated_limits():
    rng = np.random.default_rng(0)
    for _ in range(200):
        c = Conditions.random(rng)
        assert WHEEL_DRAG[0] <= c.wheel_drag <= WHEEL_DRAG[1] and .6 <= c.grip <= 1.1 and 3 <= c.delay_steps <= 6


def test_training_task_uses_skates_and_keeps_the_policy_interface():
    from mjlab_microduck.wonderduck.robot.contact_profiles import training_contact_profile
    from mjlab_microduck.wonderduck.tasks.wonderduck_skating_env_cfg import make_skating_config

    cfg, agent = make_skating_config()
    robot = cfg.scene.entities["robot"]
    model = robot.spec_fn().compile()
    assert model.nu == 14 and all(model.joint(name).id >= 0 for name in wheel_names())
    assert training_contact_profile(robot.spec_fn) == "ground"
    for name in ("joint_pos", "joint_vel"):  # Real skates have no wheel sensors.
        pattern, = cfg.observations["actor"].terms[name].params["asset_cfg"].joint_names
        assert "passive_" in pattern
    assert "wheel_speeds" not in cfg.observations["actor"].terms
    assert "air_time" not in cfg.rewards and cfg.rewards["skating"].weight > 0
    assert cfg.rewards["fallen"].weight < 0 and "pose" not in cfg.rewards
    for name in JOINTS:  # The real robot stops every target at the joint's limits.
        assert cfg.actions["joint_pos"].clip[f"^{name}$"] == pytest.approx(tuple(model.joint(name).range))
    assert agent.experiment_name == "wonderduck_skating"


def test_many_ducks_at_once_skate_like_one():
    from mjlab_microduck.wonderduck.skating.gait import Skaters

    one, many = Skater(GaitCfg()), Skaters(2, GaitCfg())
    rng = np.random.default_rng(3)
    for step in range(100):
        gyro, gravity = rng.normal(0, .3, 3), np.array([.05, -.03, -1.])
        joints = rng.normal(0, .2, 14)
        push, turn = float(step > 10), .4
        expected = one.step(gyro, gravity, joints, push, turn)
        got = many.step(np.stack([gyro] * 2), np.stack([gravity] * 2), np.stack([joints] * 2),
                        np.full(2, push), np.full(2, turn))
        np.testing.assert_allclose(got, np.stack([expected] * 2), atol=1e-9)


def test_the_trained_policy_skates_in_place_of_the_written_gait():
    from pathlib import Path

    import onnx

    from mjlab_microduck.wonderduck.skating.policy import LearnedSkater, make_skater
    from mjlab_microduck.wonderduck.skating.tune import drive

    policy = Path(__file__).parents[1] / "policies/skating/policy.onnx"
    labels = {entry.key: entry.value for entry in onnx.load(str(policy)).metadata_props}
    assert labels["joint_names"].split(",") == list(JOINTS)
    assert labels["absolute_position_target_bounds"] == "public_hard_limits"
    rink = Rink(1)
    assert isinstance(make_skater(str(policy), rink.home), LearnedSkater)
    assert isinstance(make_skater(GaitCfg(), rink.home), Skater)
    rows, fell = drive(rink, str(policy), np.random.default_rng(4), [(.6, 0., 0.), (4., 1., 0.), (3., 0., 0.)])
    assert not fell
    assert rows[round(4.6 / CONTROL_DT) - 1, 3] > .6     # Skating forward at full push...
    assert abs(rows[-1, 3]) < .15                        # ...and stopped again when asked.
