# Browser demo

**[Open it](https://dabeet-sharma.github.io/WonderDuck-Playground/)**

A page where you play with a simulated WonderDuck. Everything runs in the visitor's browser: MuJoCo's own web build, the
robot's networks, and the programs from the experiments rewritten in JavaScript.

| Skill | What you do | How the duck does it |
|---|---|---|
| [Getting mad](../experiments/picked-up/README.md) | Pick it up | Lift detector and a scripted temper |
| [Soccer](../experiments/soccer/README.md) | Walk the ball into the goal, or watch | Scripted planner |
| [Go-kart race](../experiments/kart-racing/README.md) | Three laps against another duck | Scripted driver, real pedals |
| [Front flip](../experiments/front-flip/README.md) | Press the button | Trained network |
| [Cartwheel](../experiments/cartwheel/README.md) | Press the button | Trained network |
| [Running](../experiments/running/README.md) | Run and turn | Trained network |
| [Swing](../experiments/swing/README.md) | Start and stop it | Script that feels the swing with its gyroscope |
| [Bicycle](../experiments/bicycle/README.md) | Steer, and push it over | Script that balances by steering |
| [Skateboard](../experiments/skateboard/README.md) | Ride through six gates | Script that steers by leaning |
| [Roller skating race](../experiments/skating/README.md) | Two laps against two ducks | Scripted skating and racing |

A link such as `.../WonderDuck-Playground/#swing` opens a skill directly. The names are in `src/skills.js`.
To add a skill, follow the steps at the top of that file.

```bash
cd demo
npm ci
node build.mjs
python3 -m http.server -d site
```

`demo/site` is a plain static site. GitHub puts it online after every change to `demo/` on main. The files in `assets/` come from
the `export_*.py` scripts; the sounds are cut from the picked-up video.

## Checks

```bash
uv run python demo/tests/reference.py reference.json   # walk, get lifted, get put down, in Python
node demo/tests/compare.mjs reference.json             # the same in the browser code
node demo/tests/soccer.mjs 40 0                        # the autopilot, 40 random starts from seed 0
uv run python demo/tests/reference_kart.py kart.json   # two karts drive and touch, in Python
node demo/tests/compare-kart.mjs kart.json             # the same in the browser code
node demo/tests/race.mjs 0.75                          # a race against a simple driver on on/off keys
uv run python demo/tests/reference_skills.py skills.json   # swing, bicycle, skateboard and skates, in Python
node demo/tests/compare-skills.mjs skills.json         # the same in the browser code
node demo/tests/moves.mjs flip 40                      # or cartwheel, or run
node demo/tests/rides.mjs                              # pushes, gates and a skating race
```

Results on 2026-12-26, all in simulation: the browser code chose the same behaviour and mood as the Python version
in 550 of 550 control steps, and the autopilot scored in 110 of 160 attempts (seeds 0 to 159, median about 10 s).

The race, on 2026-12-27: after 9 s of driving and bumping, the karts were at most 7.5 cm from where the Python version
had them. The other duck drives with exact positions instead of its camera. It has four speeds, and the simple driver
beat the first two and lost to the last two.

The other skills, also on 2026-12-27 (the swing again on 2026-12-30). Distance between the duck here and in the Python version, after the same start and commands:

| | after 1 s | after 5 s |
|---|---|---|
| Swing | 0.0 cm | 0.6 cm |
| Bicycle | 0.1 cm | 0.2 cm |
| Skateboard | 0.4 cm | 3.1 cm |
| Roller skates | 0.0 cm | 2.2 cm |

They drift further apart later, but no duck fell in either version. The bicycle was compared again on 2026-12-30, after its
program changed, and stayed within 0.6 cm for 20 s.
In the browser code alone, the front flip and the cartwheel landed 40 of 40 times and running stayed up in 59 of 60 runs.
The other skaters use exact positions instead of their cameras.

## Credit

Demo by dabeet-sharma, Apache-2.0. The robot model in the `assets/*.xml` scenes and `assets/shell.*` is adapted (simplified)
from Hiwonder's and is under [CC BY-NC-SA 4.0](../LICENSE-WONDERDUCK-MODELS.md), so the page must stay
non-commercial and credit Hiwonder. The networks and duck sounds are Hiwonder's. See [NOTICE](../NOTICE).
