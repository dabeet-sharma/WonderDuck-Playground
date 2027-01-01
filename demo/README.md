# Browser demo

**[Open it](https://dabeet-sharma.github.io/WonderDuck-Playground/)**

A page where you play with a simulated WonderDuck. Everything runs in the visitor's browser: MuJoCo's own web build, the
robot's networks, and the programs from the experiments rewritten in JavaScript.

| Skill | What you do | How the duck does it |
|---|---|---|
| [Getting mad](../experiments/picked-up/README.md) | Pick it up | Lift detector and two scripted tantrums |
| [Soccer](../experiments/soccer/README.md) | Walk the ball into the goal, or watch | Scripted planner |
| [Go-kart race](../experiments/kart-racing/README.md) | Three laps against another duck | Scripted driver, real pedals |
| [Front flip](../experiments/front-flip/README.md) | Press the button | Trained network |
| [Cartwheel](../experiments/cartwheel/README.md) | Press the button, for either side in turn | Two trained networks |
| [Breakdance](../experiments/breakdance/README.md) | Press the button | Trained network |
| [Pirouette](../experiments/pirouette/README.md) | Press the button | Trained network |
| [Headstand](../experiments/headstand/README.md) | Send it up, and down again | Two trained networks |
| [Moonwalk](../experiments/moonwalk/README.md) | Hold backward | Trained network |
| [Running](../experiments/running/README.md) | Run and turn | Trained network |
| [Long jump](../experiments/long-jump/README.md) | Send it over a gap that grows | Running network, then a jump network |
| [Jump rope](../experiments/jump-rope/README.md) | Start the rope | Trained network |
| [Limbo](../experiments/limbo/README.md) | Watch the bar come down | Trained network |
| [Stairs](../experiments/stairs/README.md) | Walk it up eight steps | Trained network |
| [Balance beam](../experiments/balance-beam/README.md) | Walk and stop on a 5 cm beam | Trained network |
| [Pogo stick](../experiments/pogo-stick/README.md) | Bounce and stop | Two trained networks |
| [Basketball](../experiments/basketball/README.md) | Roll the ball, step down | Two trained networks, one with memory |
| [Swing](../experiments/swing/README.md) | Start and stop it | Script that feels the swing with its gyroscope |
| [Bicycle](../experiments/bicycle/README.md) | Steer, and push it over | Script that balances by steering |
| [Skateboard](../experiments/skateboard/README.md) | Ride through four gates | Script that steers by leaning |
| [Roller skating race](../experiments/skating/README.md) | Two laps against two ducks | Scripted skating and racing |

Soccer and roller skating also have trained networks in the repository. The page still plays the scripts.

A link such as `.../WonderDuck-Playground/#swing` opens a skill directly. The names are in `src/skills.js`.
To add a skill, follow the steps at the top of that file.

```bash
cd demo
npm ci
node build.mjs
python3 -m http.server -d site
```

`demo/site` is a plain static site. GitHub puts it online after every change to `demo/` on main. The files in `assets/` come from
the `export_*.py` scripts (`export_networks.py` turns each policy into a small file of its own); the sounds are cut from the picked-up video.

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
node demo/tests/networks.mjs                           # every network against the answers stored with it
node demo/tests/moves.mjs flip 40                      # or cartwheel, cartwheel-left, breakdance, pirouette, headstand, run, moonwalk
node demo/tests/stunts.mjs                             # jump rope, limbo, long jump, pogo stick, basketball, balance beam, stairs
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
The other skaters use exact positions instead of their cameras.

Update of 2026-12-31, all in simulation. The page now loads the policies from `policies/` as they are, the new tantrum
(same behaviour and mood as the Python version in 549 of 550 steps) and the skateboard with its weight in the right
places. That board only stays under the duck for about 10 s, here and in Python, so the course went from six gates to
four on a slightly steeper slope: 0 falls in 20 rides with a simple driver. After 5 s the skateboard here is 36 cm from
the Python one, more than before, because the corrected board amplifies small differences.

Every network gives the same numbers as the original to within 0.000004. In the browser code alone:

| Skill | Result |
|---|---|
| Front flip, cartwheel to either side, breakdance, pirouette | 40 of 40 each end standing |
| Headstand | 40 of 40 up, held and down again |
| Moonwalk | 40 of 40 stay up, 9 cm/s |
| Running | 39 of 40 stay up, 0.87 m/s |
| Jump rope | 20 of 20 skip ten times |
| Limbo | 20 of 20 under 14 cm, 16 of 20 under 13.5 cm, 0 under 13 cm |
| Long jump | 20 of 20 over 10, 14 and 18 cm |
| Stairs | 40 of 40 up eight steps of 3 cm |
| Balance beam | 20 of 20 along a 5 cm beam |
| Basketball | 20 of 20 stay on for 20 s while steered, 20 of 20 step down |
| Pogo stick | 15 of 20 bounce for 10 s, stop and stand still on the stick |

The pogo stick's own test in Python gets 87 of 100 for the whole ride, so some of those falls are the skill's.

## Credit

Demo by dabeet-sharma, Apache-2.0. The robot model in the `assets/*.xml` scenes and `assets/shell.*` is adapted (simplified)
from Hiwonder's and is under [CC BY-NC-SA 4.0](../LICENSE-WONDERDUCK-MODELS.md), so the page must stay
non-commercial and credit Hiwonder. The networks and duck sounds are Hiwonder's. See [NOTICE](../NOTICE).
