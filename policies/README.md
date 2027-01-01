# Best trained policies

This page tracks the best policy trained in this project for each skill. Only
policies trained here are listed. Work by other people is credited where it is
used.

## Using a policy file

Each policy is a `policy.onnx` file that any ONNX runtime can load. Fifty times
a second it takes 61 numbers (the motion sensor, the commands, the joints and
its own last action) and returns 14 joint targets. These are the same inputs and
outputs as Hiwonder's walking policy.
The exceptions are on each policy's page: basketball also carries a memory from
step to step, long jump uses four of the command inputs for the gap, jump rope
uses five for the rope and its own place, limbo uses one for how low to
stay, balance beam uses the sideways and turning commands for where the beam is,
skateboard uses two for the beat of its pushes, and headstand uses three of them to follow
how far it has got. The basketball's `down.onnx` uses the first one for the time since it took over.

The front page shows how to [watch one in simulation or put it on a
robot](../README.md#use-a-skill). None has run on a real robot yet.

## Scores

"To beat" is the best result so far without training for that skill, or the
current policy where there is one. All scores are measured in simulation.

| Skill | Best trained policy | Its score | To beat | Test |
| --- | --- | --- | --- | --- |
| [Running](../experiments/running/README.md) | [December 27, 2026](running/README.md) | 1.09 m/s, 499/500 upright | The same; the stock walk does 0.31 m/s | 10 s straight, shoved, halting and turning, and 12 s from standing to standing |
| [Front flip](../experiments/front-flip/README.md) | [December 27, 2026](front-flip/README.md) | 100/100 landed | The same, with the limp reflex quiet after the flip (100/100 now); then a landing on the feet alone, 2/100 now | One flip from standing, on random robots |
| [Cartwheel](../experiments/cartwheel/README.md) | [December 31, 2026](cartwheel/README.md) | 100/100 landed, 98/100 on a slippery floor | The same | One cartwheel from standing, on random robots |
| [Breakdance](../experiments/breakdance/README.md) | [December 31, 2026](breakdance/README.md) | 100/100 done, 3.9 windmills | The same; then 96/100 on a slippery floor | Windmills from standing and getting up, on random robots |
| [Moonwalk](../experiments/moonwalk/README.md) | [December 31, 2026](moonwalk/README.md) | 73% of the way slid, 100/100 upright | The same; then 98/100 upright when shoved | 10 s backward on random robots |
| [Pirouette](../experiments/pirouette/README.md) | [December 28, 2026](pirouette/README.md) | 100/100 standing and facing the start, 77/100 with 300° or more on one foot | The same; then 0/100 with 300° on a slippery floor | One pirouette from standing, on random robots |
| [Pogo stick](../experiments/pogo-stick/README.md) | [December 28, 2026](pogo-stick/README.md) | 96/100 kept bouncing; 87/100 whole rides with a stop | The same; then 62/100 on a slippery floor, and stops that tip less than 8 in 100 | 20 s in place, on random robots; a ride is standing, 20 s of bouncing, stopping and standing |
| [Long jump](../experiments/long-jump/README.md) | [December 30, 2026](long-jump/README.md) | 95/100 cleared a 14 cm gap | The same; then 85/100 on a slippery floor, where the first version cleared 60/100 | A running start and a leap over a trench, on random robots |
| [Jump rope](../experiments/jump-rope/README.md) | [December 31, 2026](jump-rope/README.md) | 100/100 did ten skips without a touch and ended standing | The same; then 58/100 when shoved, and sixty skips in a row, 12/20 now | Ten skips over a solid rope from standing to standing, on random robots |
| [Limbo](../experiments/limbo/README.md) | [December 31, 2026](limbo/README.md) | 100/100 under a 14 cm bar | The same; then 85/100 on a slippery floor, and 61/100 at 13.5 cm | From standing, under a solid bar and back to standing, on random robots |
| [Balance beam](../experiments/balance-beam/README.md) | [December 31, 2026](balance-beam/README.md) | 99/100 walked a 50 mm beam, stopped and stood still | The same; then 37/100 when that beam is slippery | Start to finish on a 1.6 m beam, on random robots |
| [Basketball](../experiments/basketball/README.md) | [December 29, 2026](basketball/README.md) | 95.9% still up after 60 s; 596/600 got off the ball and ended standing, with a knock of 44 N in the middle trial | The same; then getting on by itself and getting off feet first | 60 s on a free ball with pushes, 3,072 random robots |
| [Basketball, steering](../experiments/basketball/README.md#steering) | [December 30, 2026](basketball-steer/README.md) | Follows 46 to 49% of the requested speed, 91.8% still up after 60 s | The same; then 94.3% up, as the balance policy does on the same test | 60 s on a free ball with pushes and random requests, 3,072 random robots |
| [Stair climbing](../experiments/stairs/README.md) | [December 29, 2026](stairs/README.md) | 78/80 flights of 40 mm steps, 80/80 at 30 mm; a second file walks down 80/80 at 40 mm and climbs 73/80 | The same; then 73/80 at 50 mm, and one file that does both as well as each | Six steps, 120 and 90 mm deep, 40 trials each |
| [Soccer](../experiments/soccer/README.md) | [December 30, 2026](soccer/README.md) | 359/400 goals, 8.2 s to a goal | The same; the walking policy with a steering program scores 307/400 on the same starts | 60 s to score from a random start, told where the goal is, with camera limits |
| [Headstand](../experiments/headstand/README.md) | [December 30, 2026](headstand/README.md) | 100/100 got onto the head from standing and held it for 20 s; 100/100 came back down and ended standing, the same way they went up, with a knock of 19 N at worst | The same | From standing, on random robots, also with a weak battery and a slippery floor |
| [Skateboarding](../experiments/skateboard/README.md) | [January 1, 2027](skateboard/README.md), unfinished | 80/100 pushed off and rode at half the requested speed or more, but only 24/100 never fell and 3/100 were good from start to finish | The same; most falls are a leg on the floor while braking | Standing, pushing off, riding, braking and standing on a flat floor, on random robots |
| [Swing](../experiments/swing/README.md) | None yet | – | 48.4 degrees each way and 100/100 clean runs, by the pumping controller | 60 s from a standstill |
| [Roller skating](../experiments/skating/README.md) | [December 30, 2026](skating/README.md) | 160/160 ducks finish a two-lap race of four, 0.97 m/s alone | The same; then fewer than 2.1 bumps per race | `evaluate race --policy` on seeds 5000–5039, four random ducks per race |

The [dock](../hardware/wonderdock/README.md),
the [flight jacket](../hardware/flight-jacket/README.md),
[riding a bicycle](../experiments/bicycle/README.md),
[racing a go-kart](../experiments/kart-racing/README.md) and
[getting mad when picked up](../experiments/picked-up/README.md) run on written
programs and the policies the robot comes with, so there is nothing to train for
them.

## Adding a policy

1. Evaluate it with the skill's own test, using seeds that were not used to pick
   it.
2. Replace the entry above only if it beats it on the same test.
3. Save it as `policies/<skill>/policy.onnx`, with a `README.md` beside it that
   gives:
   - the date, the commit it was trained from and the exact training command
   - the graphics card, training time and number of steps
   - the score, the number of trials and the seeds
   - whether it has run on a real robot, and what happened
4. Move the old entry to the list below, with its score.

## Earlier bests

- Breakdance, December 27, 2026: 100/100 done, 3.0 windmills, 94/100 on a slippery floor.
- Moonwalk, December 27, 2026: 62% of the way slid, 100/100 upright, 90/100 when shoved.
- Long jump, December 28, 2026: 95/100 cleared a 14 cm gap, 60/100 on a slippery floor.
- Cartwheel, December 27, 2026: 100/100 landed, 97/100 on a slippery floor; 185/200 on a slippery floor on other robots, where the current one lands 200.
