# WonderDuck Playground

---

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-yellow)](LICENSE)
[![Models: CC BY-NC-SA 4.0](https://img.shields.io/badge/Models-CC_BY--NC--SA_4.0-orange)](LICENSE-WONDERDUCK-MODELS.md)
[![Robot: WonderDuck](https://img.shields.io/badge/Robot-WonderDuck-blue)](https://github.com/Hiwonder/wonderduck)
[![Simulator: MuJoCo](https://img.shields.io/badge/Simulator-MuJoCo-teal)](https://mujoco.org)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://github.com/dabeet-sharma/WonderDuck-Playground/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dabeet-sharma/WonderDuck-Playground/actions/workflows/ci.yml)
[![GitHub stars](https://img.shields.io/github/stars/dabeet-sharma/WonderDuck-Playground?style=social)](https://github.com/dabeet-sharma/WonderDuck-Playground/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/dabeet-sharma/WonderDuck-Playground?style=social)](https://github.com/dabeet-sharma/WonderDuck-Playground/forks)

![Four WonderDucks on giant letters: one balances on a basketball, one stands on its head, one looks around and one juggles a ball, while a fifth rides past on a bicycle](media/wonderduck-playground.gif)

<a href="https://dabeet-sharma.github.io/WonderDuck-Playground/"><img src="media/button-play.png" width="49%" alt="Play with the duck in your browser"></a>
<a href="hardware/README.md"><img src="media/button-print.png" width="49%" alt="Print its gear: the kart, bike, board, pogo stick and more"></a>

---

**One duck. Zero chill.**

WonderDuck Playground teaches the [Hiwonder WonderDuck](https://github.com/Hiwonder/wonderduck),
a small two-legged robot duck, to flip, breakdance, race go-karts and throw tantrums. Here you'll
find the experiments, the trained policies and gear you can 3D print.

[**Try 21 of its skills in your browser**](https://dabeet-sharma.github.io/WonderDuck-Playground/):
tantrums, soccer, go-karts, flips, cartwheels, breakdance, a pogo stick, jump rope, limbo, a balance beam,
balancing on a basketball and more. It works on your phone or computer, no install needed. [See how it works](demo/README.md).

[Skills](#main-experiments) · [Use a skill](#use-a-skill) · [Community](#community-experiments) ·
[Getting started](#getting-started) · [Printable gear](hardware/README.md) ·
[Best trained policies](policies/README.md) · [Contributing](CONTRIBUTING.md)

This repository starts from a copy of
[`Hiwonder/wonderduck_rl`](https://github.com/Hiwonder/wonderduck_rl) at commit
[`df35901`](https://github.com/Hiwonder/wonderduck_rl/commit/df3590176f3f8a04c9e9f8626b9d01ae184bd7ae)
(December 15, 2026), which itself builds on Pollen Robotics'
[`microduck_rl`](https://github.com/pollen-robotics/microduck_rl). See those
projects for the original history and authors. The layout and the repo itself were
inspired by [Microduck Playground](https://github.com/Vottivott/microduck-playground).
[NOTICE](NOTICE) lists what was changed.

## Main experiments

These are made for this project. All results so far are from simulation; nothing
has run on a real robot yet.

| Skill | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;GIF&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | What works now | Best trained policy |
| --- | --- | --- | --- |
| [Stair climbing](experiments/stairs/README.md) | <img src="media/skills/stairs.gif" width="200" alt="WonderDuck climbing a flight of steps"> | <ul><li>Walks up straight flights of steps without seeing them</li><li>Up: 80 of 80 flights of six 30 mm steps, and 78 of 80 at 40 mm, over a third of its hip height</li><li>Down, with a second policy: 80 of 80 flights at 30 and at 40 mm, and stands still at the end</li><li>Has to be pointed at the stairs</li></ul> | [Trained](policies/stairs/README.md) |
| [Cartwheel](experiments/cartwheel/README.md) | <img src="media/skills/cartwheel.gif" width="200" alt="WonderDuck doing a cartwheel"> | <ul><li>Goes over its head sideways, to the right or the left, and lands on its feet</li><li>100 of 100 landed, and 98 of 100 on a slippery floor</li></ul> | [Trained](policies/cartwheel/README.md) |
| [Headstand](experiments/headstand/README.md) | <img src="media/skills/headstand.gif" width="200" alt="WonderDuck tipping onto its head, holding it, and coming back down onto its feet"> | <ul><li>Tips from standing onto its head in under a second and stays there: 100 of 100 held it for 20 s</li><li>Comes back down the same way on command and ends standing: 100 of 100, with a third of the knock of toppling</li></ul> | [Trained](policies/headstand/README.md) |
| [Getting mad when picked up](experiments/picked-up/README.md) | <img src="media/skills/picked-up.gif" width="200" alt="WonderDuck kicking while it is held in the air"> | <ul><li>Notices that it was picked up</li><li>Kicks</li><li>Calms down again</li></ul> | Not needed |
| [Moonwalk](experiments/moonwalk/README.md) | <img src="media/skills/moonwalk.gif" width="200" alt="WonderDuck moonwalking"> | <ul><li>Glides backward at 0.11 m/s while its legs seem to walk forward</li><li>73% of the way is sliding, against 9% for a normal backward walk</li><li>Upright in 100 of 100 runs, and 98 of 100 when shoved</li><li>Starts from and ends in a stand</li></ul> | [Trained](policies/moonwalk/README.md) |
| [Breakdance](experiments/breakdance/README.md) | <img src="media/skills/breakdance.gif" width="200" alt="WonderDuck doing windmills"> | <ul><li>Drops to the floor, does nearly four windmills with its legs in the air and gets up again</li><li>100 of 100 did at least two windmills, and 96 of 100 on a slippery floor</li></ul> | [Trained](policies/breakdance/README.md) |
| [Running](experiments/running/README.md) | <img src="media/skills/running.gif" width="200" alt="WonderDuck running"> | <ul><li>Runs at 1.09 m/s, 3.5 times the stock walk, with both feet leaving the ground</li><li>Starts from standing and stops to standing by itself, and turns</li><li>Upright in 499 of 500 runs</li></ul> | [Trained](policies/running/README.md) |
| [Soccer](experiments/soccer/README.md) | <img src="media/skills/soccer.gif" width="200" alt="WonderDuck dribbling a ball into a goal"> | <ul><li>A trained policy scores in 359 of 400 tries, typically in 8 seconds</li><li>The steering program it learned from scores in 307</li><li>The robot's software needs a small change before it can run the trained one</li></ul> | [Trained](policies/soccer/README.md) |
| [Limbo](experiments/limbo/README.md) | <img src="media/skills/limbo.gif" width="200" alt="WonderDuck folding up and walking under a low bar"> | <ul><li>Folds itself up, walks under a bar at 14 cm, less than half its height, and stands up again behind it</li><li>100 of 100 without a touch, and 98 of 100 when shoved</li><li>Has to be told how high the bar is and where</li></ul> | [Trained](policies/limbo/README.md) |
| [Pirouette](experiments/pirouette/README.md) | <img src="media/skills/pirouette.gif" width="200" alt="WonderDuck spinning on one foot"> | <ul><li>Spins once on one foot and stops facing the way it started</li><li>100 of 100 stayed up and ended within 15 degrees</li><li>319 of the 360 degrees are in one go on one foot</li></ul> | [Trained](policies/pirouette/README.md) |
| [Front flip](experiments/front-flip/README.md) | <img src="media/skills/front-flip.gif" width="200" alt="WonderDuck doing a front flip"> | <ul><li>Flips forward, springs off its head and lands on its feet</li><li>100 of 100 landed, with 311 of the 360 degrees turned in the air</li></ul> | [Trained](policies/front-flip/README.md) |
| [Balance beam](experiments/balance-beam/README.md) | <img src="media/skills/balance-beam.gif" width="200" alt="WonderDuck walking along a narrow beam"> | <ul><li>Walks along a beam as narrow as one of its feet, stops near the end and stands still</li><li>99 of 100 on a 50 mm beam and 100 of 100 on 60 mm; its normal walk needs 160 mm</li><li>79 of 100 on a slippery 60 mm beam</li><li>Has to be told where the beam is</li><li>A person puts it on</li></ul> | [Trained](policies/balance-beam/README.md) |
| [Swinging on a swing](experiments/swing/README.md) | <img src="media/skills/swing.gif" width="200" alt="WonderDuck swinging on a swing"> | <ul><li>Pumps itself up on a [printable swing](hardware/swing/README.md) from a standstill to about 48 degrees each way, cleanly in 100 of 100 runs</li><li>Brakes, and holds still until a person lifts it off</li><li>Back on the floor, it stands by itself again</li><li>Swing not built yet</li></ul> | None yet, ready to train |
| [Racing a go-kart](experiments/kart-racing/README.md) | <img src="media/skills/go-kart.gif" width="200" alt="Two WonderDucks racing go-karts"> | <ul><li>Drives a [printable go-kart](hardware/wonderkart/README.md) with its feet, one pedal for each side</li><li>Waits for a safe start, and brakes and parks at the end, so it can be lifted out: 30 of 30 runs of three laps</li><li>Overtook a slower duck in 30 of 30 races without contact (29 finished)</li><li>Kart not built yet</li></ul> | Not needed |
| [Self-charging dock](hardware/wonderdock/README.md) | <img src="media/skills/dock.gif" width="200" alt="WonderDuck backing into its charging dock"> | <ul><li>Finds the dock and parks itself in 200 of 200 simulated tries</li><li>Dock not built yet</li></ul> | Not needed |
| [Riding a bicycle](experiments/bicycle/README.md) | <img src="media/skills/bicycle.gif" width="200" alt="WonderDuck riding a bicycle"> | <ul><li>Pedals, balances and steers a [printable bicycle](hardware/bicycle/README.md)</li><li>Starts, stops, holds its line and rides a figure eight</li><li>Upright in 800 of 800 simulated rides with side wheels, and without them in 91 of 100 when shoved</li><li>A person straps it on</li><li>Bicycle not built yet</li></ul> | Not needed |
| [Balancing on a basketball](experiments/basketball/README.md) | <img src="media/skills/basketball.gif" width="200" alt="WonderDuck balancing on a basketball"> | <ul><li>Stands on a free-rolling basketball through small pushes: still up after 60 s in 95.9% of 3,072 tries</li><li>A second policy steers the ball at about half the requested speed and stays up in 91.8%</li><li>A third gets it off the ball with a dive and ends standing in 596 of 600 tries</li><li>Cannot get on by itself</li><li>Steering is set aside for now; more training planned</li></ul> | [Balance](policies/basketball/README.md), [steering](policies/basketball-steer/README.md) |
| [Long jump](experiments/long-jump/README.md) | <img src="media/skills/long-jump.gif" width="200" alt="WonderDuck leaping over a gap"> | <ul><li>Takes a running start and leaps about 23 cm, twice its hip height, then stops and stands</li><li>Cleared a 14 cm gap in 95 of 100 tries, and in 85 of 100 on a slippery floor</li><li>Has to be told where the gap is, to about 2 cm</li></ul> | [Trained](policies/long-jump/README.md) |
| [Pogo stick](experiments/pogo-stick/README.md) | <img src="media/skills/pogo-stick.gif" width="200" alt="WonderDuck standing on a pogo stick, bouncing, and stopping"> | <ul><li>Bounces in place on a [printable pogo stick](hardware/pogo-stick/README.md), three hops a second</li><li>96 of 100 kept it up for 20 s, 95 when shoved, 62 on a slippery floor</li><li>Stands still before and stops after: 87 of 100 whole rides</li><li>A person puts it on and lifts it off</li><li>Stick not built yet</li></ul> | [Trained](policies/pogo-stick/README.md) |
| [Roller skating and racing](experiments/skating/README.md) | <img src="media/skills/roller-skating.gif" width="200" alt="Four WonderDucks racing on roller skates"> | <ul><li>Skates on inline skates at about 1 m/s and races three other ducks</li><li>160 of 160 finish two laps and none falls, with 2.1 bumps per race</li><li>Skates not built yet</li></ul> | [Trained](policies/skating/README.md) |
| [Jump rope](experiments/jump-rope/README.md) | <img src="media/skills/jump-rope.gif" width="200" alt="WonderDuck hopping over a turning rope"> | <ul><li>Hops over a turning rope, and starts and ends standing still</li><li>Did ten skips without a touch in 100 of 100 runs, 58 when shoved</li><li>Needs a machine to turn the rope, which isn't built yet</li><li>Has to be told where the rope and the duck are</li></ul> | [Trained](policies/jump-rope/README.md) |
| [Flight jacket](hardware/flight-jacket/README.md) | <img src="media/skills/flight-jacket.gif" width="200" alt="WonderDuck walking into a winged rig, flying in it and walking away"> | <ul><li>Walks into a winged rig with three fans, gets locked in, flies, lands and walks away, all by itself</li><li>85 of 100 simulated trips went the whole way; the others ended on the ground before any fan started: 12 gave up getting in, 2 fell over getting in and 1 missed the lock</li><li>Simulation only: the rig isn't built, and how strong its wing fans are is assumed</li><li>It falls if one fan stops, so it would fly on a safety line</li><li>The duck is a passenger for now and can't steer</li></ul> | Not needed |
| [Skateboarding](experiments/skateboard/README.md) | <img src="media/skills/skateboard.gif" width="200" alt="WonderDuck riding a skateboard"> | <ul><li>Balances and steers a [printable board](hardware/skateboard/README.md) by leaning, once it rolls: upright in 63 of 100 rides carving down a gentle slope</li><li>An unfinished trained policy also pushes itself off and rides, in 80 of 100 tries, but can't steer and usually drops onto a leg when it brakes</li><li>A person puts it on</li><li>Board not built yet</li><li>Set aside for now; more training planned</li></ul> | [Trained, unfinished](policies/skateboard/README.md) |

[**Best trained policies**](policies/README.md) tracks the best score for each
skill and what a new policy has to beat.

The base already includes training tasks for walking, standing up, sitting and
standing, picking up from the ground, and kicking with either foot.

## Use a skill

Every trained skill is a single file, `policies/<skill>/policy.onnx`; the
headstand and the basketball have a second one, `down.onnx`, for getting down, and the
pogo stick has `still.onnx`, for standing still before and after the bounce. The
stairs have `updown.onnx`, which also walks back down. The
cartwheel has `policy-left.onnx`, for going to the left. You don't
need to train anything, or own a graphics card, to use one.

**Watch it in simulation.** After the [install](#getting-started) below, each
skill's page has a "Try it" section with its own commands. For example, this
lets you drive the running duck from your browser at `http://localhost:8765`:

```bash
uv run replay-policy velocity policies/running/policy.onnx --velocity-limits 1.6 0 1
```

**Put it on your duck.** Hiwonder's software loads `.onnx` files; their guide
shows [how to upload one](docs/hiwonder/README.md#deploy-to-real-wonderduck-sim2real).
None of these skills has run on a real robot yet, so treat the first try as an
experiment: read what the skill's page says about the real robot first, start
on something soft, and keep a hand near the duck. Some skills need more than the
file, such as a small change to the robot's software or a printed part, and
their pages say so.

**Train it further.** Each skill's page lists the commands that made its policy.
Several of them trained in one to three hours on an ordinary processor, with
no graphics card.

If you try one on a real WonderDuck, please
[open an issue](https://github.com/dabeet-sharma/WonderDuck-Playground/issues)
and say how it went. A video is even better.

## Community experiments

The best WonderDuck work by other people, tested here where possible. **None of
this is mine**, so please credit its authors.

| Project | &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;GIF&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | By | What it does |
| --- | --- | --- | --- |
| [Carpet walking](community/carpet-walking/README.md) | <img src="media/skills/carpet-walking.gif" width="200" alt="WonderDuck walking on carpet"> | [frankfeigit](https://github.com/frankfeigit/wonderduck-carpet-walk) | Trained policy that stays up on thick and deep carpet in 80 of 80 simulated walks; Hiwonder's walking policy managed 11 |
| [Dances and other skills](community/dances/README.md#released-dances) | <img src="media/skills/dances.gif" width="200" alt="WonderDuck dancing"> | [vplanes](https://huggingface.co/vplanes/wonderduck-policies) | 15 trained dances and clips, a forward roll and more, tried by the author on a real robot |
| [Squat-kick dance](community/dances/README.md#squat-kick-training-task) | <img src="media/skills/squat-kick.gif" width="200" alt="WonderDuck doing a squat and a kick"><br><sub>The target moves, not a trained policy</sub> | [Viam](https://github.com/viam-devrel/viam-wonderduck) | Training task for making your own dances |
| [Flight kit](https://github.com/ZecousJ/WonderDuck-Flight) | None yet | [ZecousJ](https://github.com/ZecousJ) | Printable backpack with two propellers; its author says it has not flown yet |

See the [**full community list**](community/README.md) with licenses, sources
and what was tested here.

## Getting started

Install [`uv`](https://docs.astral.sh/uv/). Full training needs an NVIDIA GPU
with CUDA; the tests and the short check below run on a CPU.

```bash
git clone https://github.com/dabeet-sharma/WonderDuck-Playground
cd WonderDuck-Playground
uv sync --frozen
uv run list-envs
```

Always run a short check before a full training run:

```bash
# On a CPU
uv run train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None

# On an NVIDIA GPU
uv run train Mjlab-Velocity-Flat-Wonderduck \
  --env.scene.num-envs 64 --agent.max-iterations 5
```

Then train in full. Lower `num-envs` if the GPU runs out of memory.

```bash
uv run train Mjlab-Velocity-Flat-Wonderduck --env.scene.num-envs 4096
```

Hiwonder's guide covers [replay, export and deployment to the
robot](docs/hiwonder/README.md).

## Repository layout

```text
experiments/                          one folder per skill: write-up, evaluation, media
policies/                             the best trained policy for each skill
hardware/                             one folder per printable add-on
community/                            work by other people, with credit and licenses
demo/                                 the browser demo
src/mjlab_microduck/wonderduck/       WonderDuck model, motor model and training tasks
src/mjlab_microduck/                  shared Microduck code that the WonderDuck tasks use
scripts/                              export, replay and evaluation tools
tests/                                tests that run on a CPU
media/                                the pictures on this page
docs/                                 Hiwonder's guide and other notes that came with the base code
```

The Python package keeps its original name, `mjlab_microduck`, so that it stays
easy to compare with Hiwonder's version. See [experiments](experiments/README.md) and
[hardware](hardware/README.md) for what each folder should contain.

## Tests

The tests run on a CPU and take about ten minutes. Run them in small
groups, as below: a single run can need more than 15 GB of memory.

```bash
ls tests/test_*.py | grep -vE 'community|stairs' | xargs -n 10 uv run --with pytest --with opencv-python-headless pytest -q
ls tests/test_*.py | grep -E 'community|stairs' | xargs -n 1 uv run --with pytest --with opencv-python-headless pytest -q
uv run python scripts/check_relative_links.py
python3 scripts/check_blocked_words.py
```

To test one skill, name its file, such as `tests/test_running.py`. All of this
also runs on GitHub for every push and pull request. To run the last check
automatically before each push from your computer, turn on the Git hook once per
clone:

```bash
git config core.hooksPath .githooks
```

## Contributing

New skills, fixes and reports from real robots are welcome. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## License and credit

The skills under [Main experiments](#main-experiments), with their trained
policies, printable gear and write-ups, and the browser demo are by
[dabeet-sharma](https://github.com/dabeet-sharma), apart from the parts by
others named below. If you copy or adapt them, please credit dabeet-sharma and
link to this repository. Keep the [NOTICE](NOTICE) file with any copy of the code.

The basketball task and the goals of the swing training task are adapted from
Microduck Playground, the running and basketball policies were trained from its
author's released weights,
and the base code and robot models are by Hiwonder and Pollen Robotics. Credit
them for those parts, and the authors in [Community](community/README.md) for theirs.

Code is licensed under [Apache-2.0](LICENSE). The
[WonderDuck models](LICENSE-WONDERDUCK-MODELS.md), the
[Microduck models](LICENSE-MODELS.md) and the
[hardware designs in this repository](LICENSE-HARDWARE) are licensed under
CC BY-NC-SA 4.0, which requires credit and does not allow commercial use.
The full list of projects this one builds on is in NOTICE.
