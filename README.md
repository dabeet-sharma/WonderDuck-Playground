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
<a href="hardware/README.md"><img src="media/button-print.png" width="49%" alt="Print its gear: the kart, bike, board, swing and dock"></a>

---

**One duck. Zero chill.**

WonderDuck Playground teaches the [Hiwonder WonderDuck](https://github.com/Hiwonder/wonderduck),
a small two-legged robot duck, to flip, breakdance, race go-karts and throw tantrums. Here you'll
find the experiments, the trained policies and gear you can 3D print.

[**Try ten of its skills in your browser**](https://dabeet-sharma.github.io/WonderDuck-Playground/):
tantrums, soccer, go-karts, front flips, cartwheels, running, a swing, a bicycle, a skateboard and
roller skates. It works on your phone or computer, no install needed. [See how it works](demo/README.md).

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
| [Self-charging dock](hardware/wonderdock/README.md) | <img src="media/skills/dock.gif" width="200" alt="WonderDuck backing into its charging dock"> | Finds the dock and parks itself in 98 of 100 tries; dock not built yet | Not needed |
| [Running](experiments/running/README.md) | <img src="media/skills/running.gif" width="200" alt="WonderDuck running"> | Runs at 1.09 m/s, 3.5 times the stock walk, with both feet leaving the ground; starts, stops and turns; upright in 399 of 400 runs | [Trained](policies/running/README.md) |
| [Front flip](experiments/front-flip/README.md) | <img src="media/skills/front-flip.gif" width="200" alt="WonderDuck doing a front flip"> | Flips forward, springs off its head and lands on its feet: 100 of 100 landed, with 311 of the 360 degrees turned in the air | [Trained](policies/front-flip/README.md) |
| [Cartwheel](experiments/cartwheel/README.md) | <img src="media/skills/cartwheel.gif" width="200" alt="WonderDuck doing a cartwheel"> | Goes over its head sideways and lands on its feet: 100 of 100 landed, and 97 of 100 on a slippery floor | [Trained](policies/cartwheel/README.md) |
| [Breakdance](experiments/breakdance/README.md) | <img src="media/skills/breakdance.gif" width="200" alt="WonderDuck doing windmills"> | Drops to the floor, does three windmills with its legs in the air and gets up again: 100 of 100 did at least two | [Trained](policies/breakdance/README.md) |
| [Moonwalk](experiments/moonwalk/README.md) | <img src="media/skills/moonwalk.gif" width="200" alt="WonderDuck moonwalking"> | Glides backward at 0.11 m/s while its legs seem to walk forward: 62% of the way is sliding, against 9% for a normal backward walk; upright in 100 of 100 runs, and 90 of 100 when shoved | [Trained](policies/moonwalk/README.md) |
| [Pirouette](experiments/pirouette/README.md) | <img src="media/skills/pirouette.gif" width="200" alt="WonderDuck spinning on one foot"> | Spins once on one foot and stops facing the way it started: 100 of 100 stayed up and ended within 15 degrees, with 319 of the 360 degrees in one go on one foot | [Trained](policies/pirouette/README.md) |
| [Pogo stick](experiments/pogo-stick/README.md) | <img src="media/skills/pogo-stick.gif" width="200" alt="WonderDuck bouncing on a pogo stick"> | Bounces in place on a [printable pogo stick](hardware/pogo-stick/README.md), three hops a second: 96 of 100 kept it up for 20 s, 95 when shoved, 62 on a slippery floor; stick not built yet | [Trained](policies/pogo-stick/README.md) |
| [Long jump](experiments/long-jump/README.md) | <img src="media/skills/long-jump.gif" width="200" alt="WonderDuck leaping over a gap"> | Takes a running start and leaps about 22 cm, twice its hip height: cleared a 14 cm gap in 96 of 100 tries and a 10 cm gap in all 100; has to be told where the gap is | [Trained](policies/long-jump/README.md) |
| [Balancing on a basketball](experiments/basketball/README.md) | <img src="media/skills/basketball.gif" width="200" alt="WonderDuck balancing on a basketball"> | Stands on a free-rolling basketball through small pushes: still up after 60 s in 95.9% of 3,072 tries; keeps turning and can't be steered yet | [Trained](policies/basketball/README.md) |
| [Soccer](experiments/soccer/README.md) | <img src="media/skills/soccer.gif" width="200" alt="WonderDuck walking a ball into a goal"> | Finds the goal and scores in 155 of 200 tries, with a steering program on Hiwonder's walking policy | None yet, ready to train |
| [Headstand](experiments/headstand/README.md) | <img src="media/skills/headstand.gif" width="200" alt="WonderDuck holding a headstand"> | Holds the pose for 10 s when started upside down | None yet, ready to train |
| [Stair climbing](experiments/stairs/README.md) | <img src="media/skills/stairs.gif" width="200" alt="WonderDuck climbing a flight of steps"> | Walks up straight flights of steps without seeing them: climbed 80 of 80 flights of six 30 mm steps and 78 of 80 at 40 mm, over a third of its hip height; has to be pointed at the stairs and can't climb down | [Trained](policies/stairs/README.md) |
| [Riding a bicycle](experiments/bicycle/README.md) | <img src="media/skills/bicycle.gif" width="200" alt="WonderDuck riding a bicycle"> | Pedals, balances and steers a [printable bicycle](hardware/bicycle/README.md): upright in 400 of 400 rides with side wheels; without them 99 of 100, but 46 of 100 when shoved; bicycle not built yet | Not needed |
| [Skateboarding](experiments/skateboard/README.md) | <img src="media/skills/skateboard.gif" width="200" alt="WonderDuck riding a skateboard"> | Balances and steers a [printable board](hardware/skateboard/README.md) by leaning, once it rolls: upright in 89 of 100 rides carving down a gentle slope; can't push off by itself yet; board not built yet | None yet, ready to train |
| [Roller skating and racing](experiments/skating/README.md) | <img src="media/skills/roller-skating.gif" width="200" alt="Four WonderDucks racing on roller skates"> | Skates on inline skates at about 0.7 m/s and races three other ducks: 148 of 160 finish two laps, with 1.4 bumps per race; skates not built yet | None yet, ready to train |
| [Racing a go-kart](experiments/kart-racing/README.md) | <img src="media/skills/go-kart.gif" width="200" alt="Two WonderDucks racing go-karts"> | Drives a [printable go-kart](hardware/wonderkart/README.md) with its feet, one pedal for each side: 30 of 30 runs of three laps finished, and a slower duck overtaken in 27 of 30 races, with contact in 9; kart not built yet | Not needed |
| [Getting mad when picked up](experiments/picked-up/README.md) | <img src="media/skills/picked-up.gif" width="200" alt="WonderDuck kicking while it is held in the air"> | Notices, kicks and calms down again | Not needed |
| [Swinging on a swing](experiments/swing/README.md) | <img src="media/skills/swing.gif" width="200" alt="WonderDuck swinging on a swing"> | Pumps itself up on a [printable swing](hardware/swing/README.md) from a standstill to about 48 degrees each way, cleanly in 100 of 100 runs, and brakes again; swing not built yet | None yet, ready to train |

[**Best trained policies**](policies/README.md) tracks the best score for each
skill and what a new policy has to beat.

The base already includes training tasks for walking, standing up, sitting and
standing, picking up from the ground, and kicking with either foot.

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
community/                            work by other people, with credit and licenses
hardware/                             one folder per printable add-on
policies/                             the best trained policy for each skill
src/mjlab_microduck/wonderduck/       WonderDuck model, motor model and training tasks
src/mjlab_microduck/                  shared Microduck code that the WonderDuck tasks use
scripts/                              export, replay and evaluation tools
tests/                                tests that run on a CPU
media/                                the pictures on this page
docs/hiwonder/                        Hiwonder's original README files
```

The Python package keeps its original name, `mjlab_microduck`, so that it stays
easy to compare with Hiwonder's version. See [experiments](experiments/README.md) and
[hardware](hardware/README.md) for what each folder should contain.

## Tests

```bash
uv run --with pytest pytest -q
uv run python scripts/check_relative_links.py
python3 scripts/check_blocked_words.py
```

The last check also runs on GitHub for every push and pull request. To run it
automatically before each push from your computer, turn on the Git hook once per
clone:

```bash
git config core.hooksPath .githooks
```

## License and credit

The dock, the bicycle, the go-kart, the soccer, headstand, stairs, picked-up,
skateboard, swing, running, front flip, cartwheel, breakdance, moonwalk, pirouette, pogo stick, long jump and roller skating projects are by
[dabeet-sharma](https://github.com/dabeet-sharma). If you copy or adapt them,
please credit dabeet-sharma and link to this repository. Keep the
[NOTICE](NOTICE) file with any copy of the code.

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
