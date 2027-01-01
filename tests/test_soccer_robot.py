"""Checks for the soccer program that runs on the robot, against a stand-in for its software."""

import json
import math
import sys
import threading
import time

import numpy as np
import pytest

from mjlab_microduck.wonderduck.soccer import robot
from mjlab_microduck.wonderduck.soccer.planner import to_odometry, to_robot
from mjlab_microduck.wonderduck.soccer.player import GoalTracker, SoccerPlayer
from mjlab_microduck.wonderduck.soccer.vision import (
    CameraModel, Colours, SoccerVision, View, find_blobs, learn_colour,
)
from soccer_stand_in import (
    HEIGHT, LENS, OPTICAL, ROTATE, WIDTH, KinematicWorld, StandIn, draw, turn,
)

CAMERA = CameraModel.from_video(dict(width=WIDTH, height=HEIGHT, rotate=ROTATE, intrinsics=LENS))


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    # A busy test machine can pause for longer than the robot is allowed to.
    monkeypatch.setattr(robot, "STATE_TIMEOUT", 10.)
    made = []

    def make(world=None):
        made.append(StandIn(tmp_path, world or KinematicWorld()))
        return made[-1]

    yield make
    for item in made:
        item.close()


def connect(stand_in):
    return robot.Senses(stand_in.robot_path, stand_in.media_path, Colours())


def arguments(stand_in, tmp_path, command, *more):
    return [command, "--colours", str(tmp_path / "colours.json"), "--robot-socket",
            str(stand_in.robot_path), "--media-socket", str(stand_in.media_path), *more]


def moved(log):
    return [entry for entry in log if np.any(entry[1])]


@pytest.mark.parametrize("ball, pitch, yaw", [
    ((.25, .05), .8, .2), ((.6, -.1), .4, 0.), ((1.2, .3), .2, 0.), ((1.6, 0.), .1, -.1)])
def test_ball_and_posts_are_placed_from_the_image(ball, pitch, yaw):
    view = View(turn("z", yaw) @ turn("y", pitch) @ OPTICAL, np.array([.08, 0., .24]))
    posts = ((1.4, -.25), (1.4, .25))
    image = draw(view.rotation, view.position, ball, posts, np.random.default_rng(0))
    seen_ball, seen_posts = SoccerVision(CAMERA).find(image, view)
    assert np.linalg.norm(seen_ball - ball) < .03
    if pitch < .3:
        assert len(seen_posts) == 2
    for post in seen_posts:  # The near face of a post is what the camera sees.
        assert min(np.linalg.norm(post - np.array(real)) for real in posts) < .06


def test_an_orange_thing_that_is_not_a_ball_on_the_floor_is_ignored():
    view = View(turn("y", .3) @ OPTICAL, np.array([.08, 0., .24]))
    image = draw(view.rotation, view.position, (.6, 0.), ())
    vision = SoccerVision(CAMERA)
    assert vision.find(image, view)[0] is not None
    # The same image from a much higher camera would mean a ball three times as large.
    assert vision.find(image, View(view.rotation, np.array([.08, 0., .72])))[0] is None


def test_blobs_join_across_rows():
    mask = np.array([[1, 0, 1, 0, 0], [1, 0, 1, 0, 1], [1, 1, 1, 0, 1], [0, 0, 0, 0, 1]], dtype=bool)
    blobs = find_blobs(mask, min_area=1)
    assert [(b.area, b.left, b.right, b.top, b.bottom) for b in blobs] == [(7, 0, 2, 0, 2), (3, 4, 4, 1, 3)]


def test_colour_is_learned_from_the_middle_of_the_image():
    rotation, position = turn("y", .3) @ OPTICAL, np.array([.08, 0., .24])
    straight_ahead = position + rotation @ [0., 0., .12]
    image = draw(rotation, position, (3., 3.), (straight_ahead[:2],))
    learned = learn_colour(SoccerVision(CAMERA), image)
    expected = Colours().post
    assert abs(math.atan2(learned.v, learned.u) - math.atan2(expected.v, expected.u)) < .05
    with pytest.raises(ValueError, match="grey"):
        learn_colour(SoccerVision(CAMERA), draw(rotation, position, (3., 3.), ()))


def test_goal_is_found_and_follows_odometry_drift():
    tracker = GoalTracker()
    stray, left, right = np.array([.8, .9]), np.array([1.5, .25]), np.array([1.5, -.25])
    for time_ in range(3):
        tracker.add_sighting(time_, [stray, left])
    assert tracker.posts is None       # Not a goal's width apart.
    for time_ in range(3, 6):
        tracker.add_sighting(time_, [right])
    np.testing.assert_allclose(tracker.centre, [1.5, 0.], atol=1e-9)
    drift = np.array([.1, .08])
    for time_ in range(6, 40):
        tracker.add_sighting(time_, [left + drift] if time_ % 2 else [right + drift, stray])
    np.testing.assert_allclose(tracker.centre, [1.6, .08], atol=.01)
    assert np.linalg.norm(tracker.posts[0] - tracker.posts[1]) == pytest.approx(.5)


@pytest.mark.parametrize("posts", [((1.5, -.25), (1.5, .25)), ((1.5, .25), (1.5, -.25))])
@pytest.mark.parametrize("y, result", [(.1, "goal"), (.4, "wide")])
def test_player_aims_past_the_line_and_notices_when_the_ball_crosses_it(posts, y, result):
    player = SoccerPlayer()
    player.goal.place(posts)
    pose = np.array([.5, 0., .3])
    for tick in range(60):
        now, ball = tick * .1, np.array([.8 + .02 * tick, y])
        player.add_pose(now, pose)
        player.add_ball(now, to_robot(ball, pose))
        player.act(now)
        np.testing.assert_allclose(player.normal, [1., 0.], atol=1e-9)
        if ball[0] < 1.5:
            assert player.result is None
    assert player.result == result
    np.testing.assert_allclose(to_odometry(to_robot(ball, pose), pose), ball)


def test_plays_a_whole_attempt_and_gives_control_back(stand_in, tmp_path, capsys):
    duck = stand_in()
    assert robot.main(arguments(duck, tmp_path, "play", "--seconds", "40")) is None
    assert "Goal!" in capsys.readouterr().out
    assert duck.world.ball[0] > 1.1 and abs(duck.world.ball[1]) < .25
    assert all(held for _, _, held in moved(duck.log))
    time.sleep(.1)
    assert duck.owner is None and not np.any(duck.log[-1][1])


def test_watching_moves_nothing(stand_in, tmp_path, capsys):
    duck = stand_in()
    robot.main(arguments(duck, tmp_path, "watch", "--seconds", "1.5"))
    assert "ball +0." in capsys.readouterr().out
    assert not moved(duck.log) and not any(held for _, _, held in duck.log)


def test_stop_button_ends_the_attempt_for_good(stand_in, tmp_path, capsys):
    duck = stand_in()
    threading.Timer(2., duck.stop_button).start()
    assert robot.main(arguments(duck, tmp_path, "play")) == 1
    assert "refused control" in capsys.readouterr().err
    assert moved(duck.log)
    time.sleep(.3)
    assert not moved(duck.log[-5:])


def test_stands_still_without_a_camera(stand_in, monkeypatch):
    monkeypatch.setattr(robot, "BLIND_LIMIT", 2.)
    duck = stand_in()
    senses = connect(duck)
    steering = robot.Steering(duck.robot_path)
    try:
        senses.wait()

        def lose_camera():
            duck.camera_works = False
            duck.lost_at = time.monotonic()

        threading.Timer(1., lose_camera).start()
        with pytest.raises(robot.Stop, match="camera"):
            robot.play(senses, steering, report=lambda _: None)
    finally:
        steering.close()
        senses.close()
    assert moved(duck.log)
    last_move = moved(duck.log)[-1][0]
    assert last_move < duck.lost_at + robot.BLIND_PAUSE + .3


def test_refuses_to_start_when_it_should_not_walk(stand_in, tmp_path, capsys):
    duck = stand_in()
    other = robot.Steering(duck.robot_path)
    assert robot.main(arguments(duck, tmp_path, "play")) == 1
    assert "in use by web" in capsys.readouterr().err
    other.close()
    duck.policy = "held"
    time.sleep(.1)
    assert robot.main(arguments(duck, tmp_path, "play")) == 1
    assert "stand the duck up" in capsys.readouterr().err
    duck.policy, duck.world.fallen = "walk", True
    time.sleep(.1)
    assert robot.main(arguments(duck, tmp_path, "play")) == 1
    assert "fallen" in capsys.readouterr().err
    assert not moved(duck.log)


def test_learned_colours_are_saved_and_used(stand_in, tmp_path, capsys):
    duck = stand_in(KinematicWorld(ball=(.51, 0.)))
    duck.head[:] = .35, 0.
    time.sleep(.5)                     # Until the head has turned to the ball.
    robot.main(arguments(duck, tmp_path, "learn-ball"))
    saved = json.loads((tmp_path / "colours.json").read_text())
    assert saved["ball"] != saved["post"]
    learned = robot.load_colours(tmp_path / "colours.json").ball
    reference = Colours().ball
    assert abs(math.atan2(learned.v, learned.u) - math.atan2(reference.v, reference.u)) < .1


def test_program_needs_only_numpy():
    """It is copied to the robot on its own, without the training packages."""
    import subprocess
    from pathlib import Path

    folder = Path(robot.__file__).parent
    code = ("import sys; import soccer.robot; "
            "print([m for m in ('mujoco', 'torch', 'scipy', 'mjlab_microduck') if m in sys.modules])")
    output = subprocess.run([sys.executable, "-c", code], cwd=folder.parent, env={"PATH": ""},
                            capture_output=True, text=True, check=True).stdout
    assert output.strip() == "[]"
