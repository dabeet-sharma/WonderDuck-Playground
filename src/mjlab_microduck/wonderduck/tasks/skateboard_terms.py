"""MDP terms for a whole skateboard session: get on, push off, ride, brake and step off.

Speeds are along the board and positive towards the robot's left, so a command
reads the same as walking to the left. Riding the other way round is the mirror
image, which lets training use the shared left-right symmetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul

from mjlab_microduck.wonderduck.skateboard import session
from mjlab_microduck.wonderduck.skateboard.board import DECK, DECK_TOP, WHEEL_RADIUS, add_skateboard

# From the board's frame origin, the middle of the deck, to its top and to the floor.
TOP = DECK[2] / 2
FLOOR = TOP - DECK_TOP
MOMENTS = Path(__file__).resolve().parents[4] / "experiments/skateboard/getting_on.npz"
HAND = 200., 20.  # Of the helping hand: turns the trunk upright, 1/s^2, and calms it, 1/s.
HAND_BRAKE = 20.  # And how hard it can brake the board, m/s^2.
HALF_SOLE = (.019, .023)  # Half a sole along the board and across it.
WAITING, GET_ON, RIDE, BRAKE, STEP_OFF, AFTER = range(len(session.STAGES))


def skateboard_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "skateboard"
    spec.compiler.degree = False
    add_skateboard(spec)
    return spec


def _finite(value: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(value, nan=0., posinf=0., neginf=0.)


def _in_board_frame(env, points: torch.Tensor) -> torch.Tensor:
    board = env.scene["board"].data
    offset = points - board.root_link_pos_w.unsqueeze(1)
    quat = board.root_link_quat_w.unsqueeze(1).expand(-1, points.shape[1], -1)
    return _finite(quat_apply_inverse(quat, offset))


def trunk_offset(env) -> torch.Tensor:
    return _in_board_frame(env, env.scene["robot"].data.root_link_pos_w.unsqueeze(1))[:, 0]


def ride_speed(env) -> torch.Tensor:
    return _finite(quat_apply_inverse(env.scene["board"].data.root_link_quat_w,
                                      env.scene["board"].data.root_link_lin_vel_w))[:, 0]


def feet_in_board_frame(env, asset_cfg) -> torch.Tensor:
    return _in_board_frame(env, env.scene["robot"].data.site_pos_w[:, asset_cfg.site_ids])


def board_up(env) -> torch.Tensor:
    """The board's own upward direction in the world."""
    quat = env.scene["board"].data.root_link_quat_w
    return _finite(quat_apply(quat, quat.new_tensor((0., 0., 1.)).expand(len(quat), 3)))


def board_state(env, asset_cfg) -> torch.Tensor:
    """What only the critic sees: trunk, feet, speed, turning and heading against the board, and the time."""
    board, plan = env.scene["board"].data, env.command_manager.get_term("twist")
    speed = quat_apply_inverse(board.root_link_quat_w, board.root_link_lin_vel_w)
    turning = quat_apply_inverse(board.root_link_quat_w, board.root_link_ang_vel_w)
    forward = quat_apply_inverse(board.root_link_quat_w, _forward(env.scene["robot"].data.root_link_quat_w))
    return torch.cat((
        5. * trunk_offset(env), 5. * feet_in_board_frame(env, asset_cfg).flatten(1), _finite(speed),
        .2 * _finite(turning), _finite(forward[:, :2]), torch.nn.functional.one_hot(plan.stage, len(session.STAGES)),
        .1 * (plan.end - plan.clock).unsqueeze(-1)), dim=-1).clamp(-10., 10.)


def _forward(quat: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), dim=-1)


# --- the session ------------------------------------------------------------


class SessionCommand(CommandTerm):
    """The clock of a session. The velocity slots are ``command``, the other ten are ``extra``."""

    cfg: "SessionCommandCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        zeros = lambda *shape: torch.zeros(self.num_envs, *shape, device=self.device)
        self.clock, self.ride_s, self.end = zeros(), zeros(), zeros()
        self.first, self.second = zeros(2), zeros(2)  # Speed and turn rate, and those of the second half.
        self.inputs = zeros(13)
        self.stage = zeros().long()
        self.help = cfg.help
        self.clear = zeros().bool()       # Off the board at the last look.
        self.from_floor = zeros().bool()  # This session began beside the board.
        # Good sessions and all, lately, of those that began beside the board.
        self.record = {name: [0., 0.] for name in ("got_on", "whole")}
        for name in ("help", "got_on", "whole"):
            self.metrics[name] = zeros()

    @property
    def command(self) -> torch.Tensor:
        return self.inputs[:, :3]

    @property
    def extra(self) -> torch.Tensor:
        return self.inputs[:, 3:]

    def wanted(self) -> torch.Tensor:
        """Speed and turn rate asked for now, also by how far through the ride it is."""
        early = self.clock < session.WAIT + session.GET_ON + self.ride_s / 2
        return torch.where(early[:, None], self.first, self.second)

    def share(self, name: str) -> float:
        good, total = self.record[name]
        return good / max(total, 1.)

    def _judge(self, env_ids) -> None:
        """Look at how the last session went, and take the hand away bit by bit when most go well."""
        ended = env_ids[self.from_floor[env_ids] & (self.clock[env_ids] > session.WAIT + session.ROUNDING)]
        if len(ended) == 0:
            return
        # On the board means still on it a second into the ride: until then it may just stand beside it.
        stayed = self.clock[ended] > session.WAIT + session.GET_ON + 1.
        whole = (self.clock[ended] > self.end[ended] - .1) & self.clear[ended]
        keep = math.exp(-2. * len(ended) / self.num_envs)
        for name, good in (("got_on", stayed), ("whole", whole)):
            score = self.record[name]
            score[0], score[1] = score[0] * keep + good.sum().item(), score[1] * keep + len(ended)
        if (self.help > 0. and self.record["got_on"][1] > .3 * self.num_envs
                and self.share("got_on") > .7 and self.share("whole") > .5):
            self.help = max(self.help - .03, 0.) if self.help > .03 else 0.
            for score in self.record.values():
                score[:] = [.5 * value for value in score]  # Look again before the next change.

    def begin(self, env_ids, first_stage: torch.Tensor, clock: torch.Tensor) -> None:
        """Called by the reset, which knows where it put the duck. ``clock`` counts while it gets on."""
        self._judge(env_ids)
        self.from_floor[env_ids] = first_stage == WAITING
        count, device = len(env_ids), self.device
        low, high = self.cfg.ride_s
        self.ride_s[env_ids] = low + (high - low) * torch.rand(count, device=device)

        def draw(sign):
            speed = session.LEAST_SPEED + (session.TOP_SPEED - session.LEAST_SPEED) * torch.rand(count, device=device)
            speed = sign * speed * (torch.rand(count, device=device) > self.cfg.stay_put)
            turn = self.cfg.max_curvature * speed * (2 * torch.rand(count, device=device) - 1)
            return torch.stack((speed, turn * (torch.rand(count, device=device) > .3)), dim=-1)

        # It never has to reverse within a session.
        sign = torch.where(torch.rand(count, device=device) < .5, -1., 1.)
        self.first[env_ids], self.second[env_ids] = draw(sign), draw(sign)
        ride = self.ride_s[env_ids]
        start = torch.where(first_stage == GET_ON, clock, torch.zeros(count, device=device))
        start = torch.where(first_stage == RIDE, start + session.WAIT + session.GET_ON, start)
        start = torch.where(first_stage == STEP_OFF, session.WAIT + session.GET_ON + ride + session.BRAKE, start)
        self.clock[env_ids] = start
        self.end[env_ids] = session.length(ride)
        self._refresh()

    def _refresh(self) -> None:
        """The same numbers as ``session.command``, for all robots at once."""
        since_on = self.clock - session.WAIT
        since_off = since_on - session.GET_ON - self.ride_s
        ends = torch.stack((since_on, since_on - session.GET_ON, since_off, since_off - session.BRAKE,
                            since_off - session.BRAKE - session.STEP_OFF), dim=-1)
        ends = ends + session.ROUNDING
        self.stage = (ends >= 0.).sum(-1)
        walking = ((ends[:, 0] >= 0.) & (ends[:, 0] < session.WALK_S)
                   | (ends[:, 3] >= 0.) & (ends[:, 3] < session.WALK_S))
        riding = (self.stage == RIDE).float()
        wanted = self.wanted()
        beat = 2 * math.pi * (since_on - session.GET_ON) / session.BEAT
        pushing = riding * (wanted[:, 0] != 0.)
        self.inputs[:] = 0.
        self.inputs[:, 0] = session.WALK_SPEED * walking
        self.inputs[:, 1:3] = wanted * riding[:, None]
        self.inputs[:, 3], self.inputs[:, 4] = beat.sin() * pushing, beat.cos() * pushing
        self.inputs[:, 7] = (since_on / session.GET_ON).clamp(0., 1.)
        self.inputs[:, 9] = (since_off / (session.BRAKE + session.STEP_OFF)).clamp(0., 1.)

    def _update_metrics(self) -> None:
        self.clear = off_the_board(self._env, self.cfg.feet) > .95
        self.metrics["help"][:] = self.help
        for name in self.record:
            self.metrics[name][:] = self.share(name)

    def _resample_command(self, env_ids) -> None:
        pass  # ``begin`` does it.

    def _update_command(self) -> None:
        self.clock += self._env.step_dt
        self._refresh()


@dataclass(kw_only=True)
class SessionCommandCfg(CommandTermCfg):
    feet: object = None
    ride_s: tuple[float, float] = (4., 8.)
    stay_put: float = .15       # Share of the time the duck only stands on the board.
    max_curvature: float = 1.   # Of the path, 1/m: turning slower when rolling slower.
    help: float = 1.            # How firmly a hand steadies duck and board at first.
    resampling_time_range: tuple[float, float] = field(default=(1.e9, 1.e9))

    def build(self, env) -> SessionCommand:
        self.feet.resolve(env.scene)
        return SessionCommand(self, env)


def session_inputs(env, first: int, size: int) -> torch.Tensor:
    return env.command_manager.get_term("twist").extra[:, first:first + size]


def _plan(env):
    return env.command_manager.get_term("twist")


def _during(env, *stages) -> torch.Tensor:
    now = _plan(env).stage
    return sum((now == stage).float() for stage in stages)


# --- rewards ----------------------------------------------------------------


def track_ride_speed(env, std: float) -> torch.Tensor:
    """Right speed while riding, and 0 while braking. Part of it grows evenly, so that a first push already pays."""
    wanted, speed = env.command_manager.get_command("twist")[:, 1], ride_speed(env)
    progress = (speed * wanted.sign() / wanted.abs().clamp(min=.05)).clamp(-1., 1.) * (wanted != 0.)
    close = torch.exp(-((speed - wanted) / std).square())
    return _during(env, RIDE, BRAKE) * (close + progress)


def track_ride_turn(env, std: float) -> torch.Tensor:
    turning = _finite(env.scene["board"].data.root_link_ang_vel_w[:, 2])
    wanted = env.command_manager.get_command("twist")[:, 2]
    return _during(env, RIDE, BRAKE) * torch.exp(-((turning - wanted) / std).square())


def _near(distance: torch.Tensor, std: float) -> torch.Tensor:
    """Sharp at the goal, but still felt from beside the board."""
    return .5 * torch.exp(-(distance / std).square()) + .5 * torch.exp(-distance / (2.5 * std))


def over_board(env, asset_cfg, std: float) -> torch.Tensor:
    """Leaning over the board with both feet on the floor does not count."""
    near = _near(trunk_offset(env)[:, :2].norm(dim=-1), std)
    return _during(env, GET_ON, RIDE, BRAKE) * near * (1. - off_the_board(env, asset_cfg))


def push_time(env) -> torch.Tensor:
    """1 while the rear foot should push: in its part of the beat, and only if the board is too slow."""
    plan = _plan(env)
    wanted = plan.command[:, 1]
    slow = ride_speed(env) * wanted.sign() < wanted.abs() - .04
    beat = torch.remainder(torch.atan2(plan.extra[:, 0], plan.extra[:, 1]) / (2 * math.pi), 1.)
    return ((wanted != 0.) & slow & (beat < session.PUSHING)).float()


def _rear(env) -> torch.Tensor:
    """Weight of the left and right foot as the rear one: rolling left, that is the right foot."""
    left = env.command_manager.get_command("twist")[:, 1] < 0.
    return torch.stack((left, ~left), dim=-1).float()


def feet_on_deck(env, asset_cfg, stance: float, std: float) -> torch.Tensor:
    """1 with both soles on their spots. A foot that should push is left out."""
    feet = feet_in_board_frame(env, asset_cfg)
    spots = feet.new_tensor(((stance, 0., TOP), (-stance, 0., TOP)))
    placed = _near((feet - spots).norm(dim=-1), std)
    pushing = push_time(env)[:, None] * _rear(env)
    return _during(env, GET_ON, RIDE, BRAKE) * (placed * (1. - pushing)).mean(-1)


def beside_deck(feet: torch.Tensor) -> torch.Tensor:
    """From 0 for a sole on the middle line of the deck to 1 for one that clears its edge."""
    outside = torch.maximum(feet[..., 0].abs() - DECK[0] / 2 - HALF_SOLE[0],
                            feet[..., 1].abs() - DECK[1] / 2 - HALF_SOLE[1])
    return (1. + outside / (DECK[1] / 2 + HALF_SOLE[1])).clamp(0., 1.)


def push_with_rear_foot(env, asset_cfg, speed: float) -> torch.Tensor:
    """The rear foot leaves the deck, reaches the floor and goes backwards against the board.

    Each of these pays a little by itself, so that the push can be found bit by bit.
    """
    feet = feet_in_board_frame(env, asset_cfg)
    down = (1. - (feet[..., 2] - FLOOR) / DECK_TOP).clamp(0., 1.)
    robot, board = env.scene["robot"].data, env.scene["board"].data
    moving = robot.site_lin_vel_w[:, asset_cfg.site_ids] - board.root_link_lin_vel_w.unsqueeze(1)
    along = quat_apply_inverse(board.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1), moving)[..., 0]
    backwards = -_finite(along) * env.command_manager.get_command("twist")[:, 1:2].sign()
    touching = down.square().square()
    stroke = beside_deck(feet) * (.2 + .3 * down + .5 * touching * (backwards / speed).clamp(0., 1.))
    return push_time(env) * (stroke * _rear(env)).sum(-1)


def off_the_board(env, asset_cfg) -> torch.Tensor:
    """1 with both soles flat on the floor and clear of the deck."""
    feet = feet_in_board_frame(env, asset_cfg)
    height = (env.scene["robot"].data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]).clamp(min=0.)
    return (beside_deck(feet) * torch.exp(-((_finite(height) - .004).clamp(min=0.) / .015).square())).amin(-1)


def feet_on_floor(env, asset_cfg) -> torch.Tensor:
    return _during(env, WAITING, STEP_OFF, AFTER) * off_the_board(env, asset_cfg)


def dawdling(env, asset_cfg, patience: float) -> torch.Tensor:
    """Still beside the board when asked to get on. Waiting has to cost more than trying and failing."""
    late = _plan(env).clock > session.WAIT + patience
    return _during(env, GET_ON) * late * off_the_board(env, asset_cfg)


def board_pushed_away(env) -> torch.Tensor:
    """The board should stay where it is while the duck gets on or off."""
    speed = _finite(env.scene["board"].data.root_link_lin_vel_w[:, :2]).norm(dim=-1)
    return _during(env, WAITING, GET_ON, STEP_OFF, AFTER) * speed.clamp(max=1.)


def restless(env) -> torch.Tensor:
    """Moving about before and after the session."""
    robot = env.scene["robot"].data
    speed = _finite(robot.root_link_lin_vel_w[:, :2]).norm(dim=-1) + .1 * _finite(robot.root_link_ang_vel_w).norm(dim=-1)
    return _during(env, WAITING, AFTER) * speed.clamp(max=1.)


def look_ahead(env, asset_cfg, angle: float, std: float) -> torch.Tensor:
    """Turn the head to where the board is going, as skaters do."""
    yaw = env.scene["robot"].data.joint_pos[:, asset_cfg.joint_ids].squeeze(-1)
    goal = angle * torch.tanh(env.command_manager.get_command("twist")[:, 1] / .1)
    return torch.exp(-((yaw - goal) / std).square())


# --- termination ------------------------------------------------------------


def fell(env, asset_cfg, max_tilt_deg: float, min_height: float, max_along: float, max_across: float) -> torch.Tensor:
    """Tipped over, sat down, flipped the board, or not on it when it should be."""
    robot = env.scene["robot"].data
    height = _finite(robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2])
    offset = trunk_offset(env).abs()
    beside = off_the_board(env, asset_cfg) > .5
    away = (offset[:, 0] > max_along) | (offset[:, 1] > max_across) | beside
    flipped = board_up(env)[:, 2] < math.cos(math.radians(session.FLIPPED))
    late = beside & (_plan(env).clock > session.WAIT + session.ONE_FOOT_BY)
    return ((-_finite(robot.projected_gravity_b)[:, 2] < math.cos(math.radians(max_tilt_deg)))
            | (height < min_height) | (away & (_during(env, RIDE, BRAKE) > 0.))
            | (flipped & (_during(env, GET_ON, RIDE, BRAKE, STEP_OFF) > 0.))
            | ((late | (offset[:, :2].amax(-1) > session.LOST)) & (_during(env, GET_ON) > 0.)))


def session_over(env) -> torch.Tensor:
    plan = _plan(env)
    return plan.clock >= plan.end


# --- the helping hand -------------------------------------------------------


def lend_a_hand(env, env_ids=None) -> None:
    """Hold the duck upright and the board still while it gets on or off. Fades out as it gets better.

    Without this it hardly ever finds out that being on the board is good: a foot that lands
    on the deck with any speed sends the board away. There is no hand during the ride, or
    the duck leans on it to roll instead of pushing off. Runs after every step.
    """
    plan = _plan(env)
    if plan.help <= 0.:
        return
    robot, board = env.scene["robot"], env.scene["board"]
    held = ((plan.stage == GET_ON) | (plan.stage == STEP_OFF)).nonzero()[:, 0]
    if len(held) == 0:
        return
    world_up = robot.data.root_link_pos_w.new_tensor((0., 0., 1.)).expand(len(held), 3)

    turning = _finite(robot.data.root_link_ang_vel_w[held])
    up = quat_apply(robot.data.root_link_quat_w[held], world_up)
    tipping = turning - (turning * up).sum(-1, keepdim=True) * up
    turning = turning + plan.help * env.step_dt * (HAND[0] * torch.cross(up, world_up, dim=-1) - HAND[1] * tipping)
    robot.write_root_link_velocity_to_sim(
        torch.cat((_finite(robot.data.root_link_lin_vel_w[held]), turning), -1), env_ids=held)

    velocity = torch.cat((_finite(board.data.root_link_lin_vel_w[held]),
                          _finite(board.data.root_link_ang_vel_w[held])), -1)
    speed = velocity[:, :2].norm(dim=-1)
    keep = (1. - HAND_BRAKE * plan.help * env.step_dt / speed.clamp(min=1e-6)).clamp(0., 1.)[:, None]
    velocity[:, [0, 1, 5]] *= keep
    level = torch.cross(board_up(env)[held], world_up, dim=-1)
    velocity[:, 3:5] += plan.help * env.step_dt * (HAND[0] * level - HAND[1] * velocity[:, 3:6])[:, :2]
    board.write_root_link_velocity_to_sim(velocity, env_ids=held)
    board.write_joint_state_to_sim(board.data.joint_pos[held], board.data.joint_vel[held] * keep, env_ids=held)


# --- reset ------------------------------------------------------------------


@lru_cache(maxsize=2)
def moments(device: str, path: Path = MOMENTS) -> dict[str, torch.Tensor]:
    """States in which the stair policy was getting on the board, seen from the board's own heading."""
    with np.load(path) as saved:
        return {name: torch.from_numpy(saved[name].astype(np.float32)).to(device) for name in saved.files}


def _put(env, env_ids, chosen, moment, heading) -> None:
    """Put robots ``env_ids[chosen]`` into the moments ``moment`` of the library."""
    library, ids = moments(str(env.device)), env_ids[chosen]
    pick = moment[chosen]
    zero = torch.zeros(len(ids), device=env.device)
    turn = quat_from_euler_xyz(zero, zero, heading[chosen])
    for name in ("robot", "board"):
        entity, pose, speed = env.scene[name], library[f"{name}_pose"][pick], library[f"{name}_velocity"][pick]
        place = quat_apply(turn, pose[:, :3]) + env.scene.env_origins[ids]
        quat = quat_mul(turn, pose[:, 3:])
        entity.write_root_link_pose_to_sim(torch.cat((place, quat / quat.norm(dim=-1, keepdim=True)), -1), env_ids=ids)
        entity.write_root_link_velocity_to_sim(
            torch.cat((quat_apply(turn, speed[:, :3]), quat_apply(turn, speed[:, 3:])), -1), env_ids=ids)
        entity.write_joint_state_to_sim(library[f"{name}_joints"][pick], library[f"{name}_joint_velocity"][pick], env_ids=ids)
    action = library["action"][pick]
    manager = getattr(env, "action_manager", None)
    if manager is not None:  # What the policy remembers asking for.
        for name in ("_action", "_prev_action", "_prev_prev_action"):
            getattr(manager, name)[ids] = action


def reset_session(env, env_ids, getting_on: float, riding: float, leaving: float, root_height: float, foot_forward: float,
                  xy_noise: float, beside_noise: float, yaw_noise: float, tilt_noise_deg: float,
                  joint_noise: float) -> None:
    """Start beside the board, or for a share of the robots later: ``getting_on``, ``riding`` or ``leaving``.

    The later starts let the later parts be practised before the first ones work. They get
    rarer as the helping hand goes away.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    count, device = len(env_ids), env.device

    def noise(*shape):
        return 2. * torch.rand(*shape, device=device) - 1.

    robot, board = env.scene["robot"], env.scene["board"]
    plan = _plan(env)
    draw = torch.rand(count, device=device) / (.4 + .6 * plan.help)
    first_stage = torch.full((count,), WAITING, device=device)
    first_stage[draw < riding + leaving + getting_on] = GET_ON
    first_stage[draw < riding + leaving] = STEP_OFF
    first_stage[draw < riding] = RIDE
    if getting_on > 0.:
        clock = moments(str(device))["clock"]
        moment = torch.randint(len(clock), (count,), device=device)
        clock = clock[moment]
    else:
        clock = torch.zeros(count, device=device)
    plan.begin(env_ids, first_stage, clock)

    origin = env.scene.env_origins[env_ids]
    heading = math.pi * noise(count)
    level = torch.zeros_like(heading)
    along = torch.stack((heading.cos(), heading.sin(), level), dim=-1)
    # Two in three riders already roll, some faster than asked. Before stepping off it only creeps.
    speed = 1.2 * plan.first[env_ids, 0] * torch.rand(count, device=device) * (torch.rand(count, device=device) > .33)
    speed = torch.where(first_stage == RIDE, speed, .04 * noise(count) * (first_stage == STEP_OFF))
    velocity = torch.cat((speed[:, None] * along, torch.zeros(count, 3, device=device)), dim=-1)

    position = origin + origin.new_tensor((0., 0., DECK_TOP - TOP + .0005))
    board.write_root_link_pose_to_sim(torch.cat((position, quat_from_euler_xyz(level, level, heading)), -1), env_ids=env_ids)
    board.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
    joints = torch.zeros(count, board.num_joints, device=device)
    spin = joints.clone()
    for index, name in enumerate(board.joint_names):
        if name.endswith("_wheel"):
            spin[:, index] = speed / WHEEL_RADIUS
    board.write_joint_state_to_sim(joints, spin, env_ids=env_ids)

    on_floor = first_stage == WAITING
    yaw = heading - math.pi / 2 + yaw_noise * noise(count)
    facing = torch.stack((yaw.cos(), yaw.sin(), level), dim=-1)
    behind = torch.where(on_floor, session.BESIDE + beside_noise * noise(count), level + foot_forward)
    place = origin - behind[:, None] * facing + origin.new_tensor((0., 0., root_height + .002))
    place[:, 2] += DECK_TOP * ~on_floor
    place += (torch.where(on_floor, beside_noise, xy_noise) * noise(count))[:, None] * along
    tilt = math.radians(tilt_noise_deg) * noise(count, 2)
    quat = quat_from_euler_xyz(tilt[:, 0], tilt[:, 1], yaw)
    robot.write_root_link_pose_to_sim(torch.cat((place, quat), -1), env_ids=env_ids)
    robot.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
    joints = robot.data.default_joint_pos[env_ids].clone()
    joints += joint_noise * noise(*joints.shape)
    limits = robot.data.soft_joint_pos_limits[env_ids]
    joints = joints.clamp(limits[..., 0], limits[..., 1])
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)
    half_way = first_stage == GET_ON
    if half_way.any():
        _put(env, env_ids, half_way, moment, heading)
