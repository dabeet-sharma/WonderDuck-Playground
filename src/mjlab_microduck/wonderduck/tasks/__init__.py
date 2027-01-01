"""Register the independent wonderduck-robot training tasks."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab_microduck.tasks.microduck_ground_pick_env_cfg import MicroduckGroundPickRlCfg
from copy import deepcopy
import sys

from ..runner import PatientOnPolicyRunner, WonderduckOnPolicyRunner
from ..kick_runner import LeftKickRunner, RightKickRunner
from ..velocity_runner import VelocityRunner
from ..velstand_runner import VelStandRunner
from .wonderduck_basketball_env_cfg import make_basketball_config
from .wonderduck_ball_kick_env_cfg import build_config as build_kick_config
from .wonderduck_ground_pick_env_cfg import make_ground_pick_env_cfg
from .wonderduck_standup_env_cfg import make_stand_config
from .wonderduck_sitstand_env_cfg import make_sitstand_config
from .action_exploration import SitStandRunner
from .wonderduck_velstand_env_cfg import make_velstand_config
from .wonderduck_velocity_env_cfg import make_velocity_config


_stand_env, _stand_agent = make_stand_config()
_stand_play_env, _ = make_stand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-StandUp-Flat-Wonderduck",
    env_cfg=_stand_env,
    play_env_cfg=_stand_play_env,
    rl_cfg=_stand_agent,
    runner_cls=WonderduckOnPolicyRunner,
)

_velocity_env, _velocity_agent = make_velocity_config()
_velocity_play_env, _ = make_velocity_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-Wonderduck",
    env_cfg=_velocity_env,
    play_env_cfg=_velocity_play_env,
    rl_cfg=_velocity_agent,
    runner_cls=VelocityRunner,
)

_sitstand_env, _sitstand_agent = make_sitstand_config()
_sitstand_play_env, _ = make_sitstand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-SitStand-Flat-Wonderduck",
    env_cfg=_sitstand_env,
    play_env_cfg=_sitstand_play_env,
    rl_cfg=_sitstand_agent,
    runner_cls=SitStandRunner,
)

_velstand_env, _velstand_agent = make_velstand_config()
_velstand_play_env, _ = make_velstand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-VelStand-Rough-Wonderduck",
    env_cfg=_velstand_env,
    play_env_cfg=_velstand_play_env,
    rl_cfg=_velstand_agent,
    runner_cls=VelStandRunner,
)

_pick_env = make_ground_pick_env_cfg()
_pick_play_env = make_ground_pick_env_cfg(play=True)
_pick_env.scene.num_envs = _pick_env.scene.terrain.num_envs = 4096
_pick_env.seed = 42
_pick_agent = deepcopy(MicroduckGroundPickRlCfg)
_pick_agent.seed = 42
_pick_agent.max_iterations = 20000
_pick_agent.save_interval = 250
_pick_agent.logger = "tensorboard"
_pick_agent.upload_model = False
_pick_agent.resume = False
_pick_agent.load_run = _pick_agent.load_checkpoint = ""
_pick_agent.experiment_name = "wonderduck_ground_pick"
_pick_agent.run_name = "ground_pick"
register_mjlab_task(
    task_id="Mjlab-GroundPick-Flat-Wonderduck",
    env_cfg=_pick_env,
    play_env_cfg=_pick_play_env,
    rl_cfg=_pick_agent,
    runner_cls=WonderduckOnPolicyRunner,
)

for _foot, _runner in (("left", LeftKickRunner), ("right", RightKickRunner)):
    _kick_env, _kick_agent = build_kick_config(_foot)
    _kick_play_env, _ = build_kick_config(_foot, num_envs=1, play=True)
    register_mjlab_task(
        task_id=f"Mjlab-BallKick-{_foot.capitalize()}-Flat-Wonderduck",
        env_cfg=_kick_env,
        play_env_cfg=_kick_play_env,
        rl_cfg=_kick_agent,
        runner_cls=_runner,
    )

# Stair climbing
from ..stair_runner import StairRunner, StairUpDownRunner
from .wonderduck_stairs_env_cfg import make_stairs_config

_stairs_env, _stairs_agent = make_stairs_config()
_stairs_play_env, _ = make_stairs_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Stairs-Wonderduck",
    env_cfg=_stairs_env,
    play_env_cfg=_stairs_play_env,
    rl_cfg=_stairs_agent,
    runner_cls=StairRunner,
)

# Up and down the stairs, ending in a stand; starts from the climbing policy.
_updown_env, _updown_agent = make_stairs_config(descend=True)
_updown_play_env, _ = make_stairs_config(play=True, descend=True)
register_mjlab_task(
    task_id="Mjlab-StairsUpDown-Wonderduck",
    env_cfg=_updown_env,
    play_env_cfg=_updown_play_env,
    rl_cfg=_updown_agent,
    runner_cls=StairUpDownRunner,
)

# Basketball balance. The blind policy is the one meant for the robot. The ball-state variant needs
# ball tracking and serves as an easier reference.
for _suffix, _blind, _steer in (("", True, False), ("-BallState", False, False), ("-Steer", True, True)):
    _basketball_env, _basketball_agent = make_basketball_config(blind=_blind, steer=_steer)
    _basketball_play_env, _ = make_basketball_config(play=True, blind=_blind, steer=_steer)
    register_mjlab_task(
        task_id=f"Mjlab-Basketball{_suffix}-Flat-Wonderduck",
        env_cfg=_basketball_env,
        play_env_cfg=_basketball_play_env,
        rl_cfg=_basketball_agent,
        runner_cls=WonderduckOnPolicyRunner,
    )

# Soccer
from .soccer_learning import SoccerRunner
from .wonderduck_soccer_env_cfg import make_soccer_config

_soccer_env, _soccer_agent = make_soccer_config()
_soccer_play_env, _ = make_soccer_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Soccer-Flat-Wonderduck",
    env_cfg=_soccer_env,
    play_env_cfg=_soccer_play_env,
    rl_cfg=_soccer_agent,
    runner_cls=SoccerRunner,
)

# Headstand
from ..headstand_runner import HeadstandRunner
from .wonderduck_headstand_env_cfg import make_headstand_config

_headstand_env, _headstand_agent = make_headstand_config()
_headstand_play_env, _ = make_headstand_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Headstand-Flat-Wonderduck",
    env_cfg=_headstand_env,
    play_env_cfg=_headstand_play_env,
    rl_cfg=_headstand_agent,
    runner_cls=HeadstandRunner,
)

# Carpet walking
from .wonderduck_carpet_env_cfg import make_carpet_v6_config

_carpet_env, _carpet_agent = make_carpet_v6_config()
_carpet_play_env, _ = make_carpet_v6_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Velocity-Carpet-V6-Wonderduck",
    env_cfg=_carpet_env,
    play_env_cfg=_carpet_play_env,
    rl_cfg=_carpet_agent,
    runner_cls=VelocityRunner,
)

# Dances: one task per keyframe file
from ..dance.choreography import list_dances, load_dance
from .wonderduck_dance_env_cfg import make_dance_config, task_name

for _path in list_dances():
    _dance = load_dance(_path)
    _dance_env, _dance_agent = make_dance_config(_dance)
    _dance_play_env, _ = make_dance_config(_dance, play=True)
    register_mjlab_task(
        task_id=task_name(_dance),
        env_cfg=_dance_env,
        play_env_cfg=_dance_play_env,
        rl_cfg=_dance_agent,
        runner_cls=WonderduckOnPolicyRunner,
    )

# Roller skating
from .wonderduck_skating_env_cfg import make_skating_config

_skating_env, _skating_agent = make_skating_config()
_skating_play_env, _ = make_skating_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Skating-Flat-Wonderduck",
    env_cfg=_skating_env,
    play_env_cfg=_skating_play_env,
    rl_cfg=_skating_agent,
    runner_cls=PatientOnPolicyRunner,
)

# Skateboard
from .wonderduck_skateboard_env_cfg import make_skateboard_config
from ..skateboard_runner import SkateboardRunner

_skateboard_env, _skateboard_agent = make_skateboard_config()
_skateboard_play_env, _ = make_skateboard_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Skateboard-Flat-Wonderduck",
    env_cfg=_skateboard_env,
    play_env_cfg=_skateboard_play_env,
    rl_cfg=_skateboard_agent,
    runner_cls=SkateboardRunner,
)

# Swing
from .wonderduck_swing_env_cfg import make_swing_config

_swing_env, _swing_agent = make_swing_config()
_swing_play_env, _ = make_swing_config(play=True)
register_mjlab_task(
    task_id="Mjlab-Swing-Wonderduck",
    env_cfg=_swing_env,
    play_env_cfg=_swing_play_env,
    rl_cfg=_swing_agent,
    runner_cls=WonderduckOnPolicyRunner,
)

if (any(arg.startswith('Mjlab-') and arg.endswith('-Wonderduck') for arg in sys.argv[1:])
        and any(arg.split('=', 1)[0] == '--init-checkpoint' for arg in sys.argv[1:])):
    # With ``python -m``, mjlab discovers plugins before argv[0] names train.py.
    # Reuse the upstream checkpoint hook for this native entry point.
    from mjlab_microduck.checkpoints import consume_init_flag, install_init_checkpoint_patch

    sys.argv[1:] = consume_init_flag(sys.argv[1:])
    install_init_checkpoint_patch()

if 'Mjlab-BallKick-Left-Flat-Wonderduck' in sys.argv[1:]:
    # mjlab's native CLI constructs its environment class before the runner.
    # Select the cold-entry implementation only in this task's process.
    import mjlab.envs
    from .kick_left_entry import ColdEntryEnv

    mjlab.envs.ManagerBasedRlEnv = ColdEntryEnv
