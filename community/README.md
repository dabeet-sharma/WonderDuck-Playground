# Community

Good WonderDuck work by other people. **None of it is by dabeet-sharma.** Each
project belongs to its author, so credit them and not this repository. Skills
made here are listed in the [main README](../README.md).

This section only collects their work; nothing in it is being trained here.
Last searched on GitHub and Hugging Face: December 29, 2026.

### Skills and trained policies

| Project | Author | What you get | License | Tried on a real robot |
| --- | --- | --- | --- | --- |
| [Carpet walking](carpet-walking/README.md) | [frankfeigit](https://github.com/frankfeigit/wonderduck-carpet-walk) | Trained policy and training task, included here | Apache-2.0 | Not stated clearly |
| [Expressive dances and skills](dances/README.md#released-dances) | [vplanes](https://huggingface.co/vplanes/wonderduck-policies) | 15 dances and clips, forward roll, sit and stand, left kick, seated peck, waddle walk, nuzzle; linked | Apache-2.0 | Yes, by its author: one robot, a few runs each |
| [Squat-kick dance](dances/README.md#squat-kick-training-task) | [Viam](https://github.com/viam-devrel/viam-wonderduck) | Training task for your own dances, included here; no trained policy released | Apache-2.0 | No |
| [Walk v1](https://huggingface.co/chrisluo5311/wonderduck-walk-v1) | [chrisluo5311](https://huggingface.co/chrisluo5311) | Walking policy trained from scratch on a laptop CPU; linked | Apache-2.0 | No |
| [Simulation Lab](https://github.com/mumu-bird/duck-rl) | [mumu-bird](https://github.com/mumu-bird) | Fetching thrown objects, straight walking and a list of 48 tasks, 19 of them run in simulation; linked, in Chinese | None stated | No |

### Apps, control and sound

| Project | Author | What you get | License | Tried on a real robot |
| --- | --- | --- | --- | --- |
| [Duckomo](https://github.com/SykamVenkata/duckomo-realtime-lakehouse) | [Narendra Sykam](https://github.com/SykamVenkata) | Voice assistant that runs on the duck, and live robot data in dashboards; linked | MIT for the code | Voice: yes, by its author. Live data from the robot: not finished |
| [Duck Army System](https://github.com/mangostation/DuckArmySystem) | [mangostation](https://github.com/mangostation) | One web page that controls several ducks on a shared map; linked, in Chinese | None stated | Set up for one real duck; no results given |
| [RoboLab](https://github.com/veeramneni/RoboLab) | [veeramneni](https://github.com/veeramneni) | App for Mac, iOS and Android with driving, camera, sensors and voice commands; linked | None stated | Driving: yes, by its author |
| [Joy-Con and safety add-ons](https://github.com/valentinplanes/wonderduck/tree/wonderduck-alive) | [valentinplanes](https://github.com/valentinplanes) | Modified robot software: Joy-Con driving, a motor overheating guard, leg calibration, emotions, and the clock the vplanes dances need; linked | Apache-2.0 | Built for the author's own robot |
| [WonderDuck Voice](https://github.com/mumu-bird/wonderduck-voice) | [mumu-bird](https://github.com/mumu-bird) | Service that plays your own sounds and Chinese speech; linked | None clearly stated | No |

### Hardware

| Project | Author | What you get | License | Tried on a real robot |
| --- | --- | --- | --- | --- |
| [Flight kit](https://github.com/ZecousJ/WonderDuck-Flight) | [ZecousJ](https://github.com/ZecousJ) | Printable backpack with two tilting propellers, firmware and guide; linked | None stated | No, its author says it has not flown |

### Early work to watch

Training code without a released policy, all Apache-2.0:

- [Forward roll task](https://github.com/remarkabc/wonderduck_rl/tree/dev) by remarkabc.
- [Safer standing up from sitting](https://github.com/chrisluo5311/wonderduck_rl/tree/chrisluo5311/sit-stand-training-recipe)
  by chrisluo5311. The author reports that the first training run failed, and explains why.
- [Training on a Mac's graphics chip](https://github.com/valentinplanes/wonderduck_rl/tree/metal-backend) by valentinplanes.

"Included" means the files are in this repository. "Linked" means they are only
on the author's page. Work without a clear license is never copied here.

## Summaries

**Carpet walking** by frankfeigit. A walking policy that stays up on soft
carpet. Tested again here in simulation: it stayed up in 80 of 80 walks on
thick and deep carpet, and Hiwonder's walking policy in 11 of 80.
Source commit [`f37c03b`](https://github.com/frankfeigit/wonderduck-carpet-walk/commit/f37c03b).

**Expressive dances and skills** by vplanes. The largest set of trained
WonderDuck policies found so far, with honest notes on what each one did on a
real robot. The robot results are quoted from the author. Three of the
dances were tested again here in simulation: no falls in 60 trials, with
movements close to the author's robot measurements.
Source revision [`ec4be33`](https://huggingface.co/vplanes/wonderduck-policies/tree/ec4be3381d3c4d550039a10c026f637adb8066f6).

**Squat-kick dance** by Viam. Write a dance as a short list of poses and train
the robot to perform it. The task runs here, but it has not been trained here.
Viam's results are quoted. Source commit
[`86293c5`](https://github.com/viam-devrel/viam-wonderduck/commit/86293c5).

**Walk v1** by chrisluo5311. Walks slower than asked but steadily. Tested again
here on a hard floor in simulation: 40 of 40 walks without a fall, at 56% of the
requested speed forwards, close to the author's own 53% to 58%. Source revision
[`9153eff`](https://huggingface.co/chrisluo5311/wonderduck-walk-v1/tree/9153eff8a8158daa0973dd3a4d8b64c4012f2014).

**Flight kit** by ZecousJ. A twin-propeller backpack made of 33 printed parts,
with flight firmware. Its author says it is ready for trial prints and has not
flown. Nothing from it was tested here. Seen at commit
[`14edc85`](https://github.com/ZecousJ/WonderDuck-Flight/commit/14edc85).

**WonderDuck Voice** by mumu-bird. Plays custom sounds and reads Chinese text
aloud. Its author has tested it on a computer but not yet on the robot. Nothing
from it was tested here. Seen at commit
[`d1e0952`](https://github.com/mumu-bird/wonderduck-voice/commit/d1e0952).

**Simulation Lab** by mumu-bird. Experiments in simulation. The author reports
that a camera-guided duck fetched a small ball in 7 of 20 tries, and that
steering correction cut the sideways drift over 5 m from 108 cm to 1 cm. Quoted,
not tested here. Seen at commit
[`8cd9f15`](https://github.com/mumu-bird/duck-rl/commit/8cd9f15).

**Duckomo** by Narendra Sykam. The duck answers questions aloud, in English and
Telugu, using its own microphone and speaker and Microsoft's cloud. A separate
part streams its sensor data to dashboards; so far that runs on simulated data.
Quoted, not tested here. Seen at commit
[`236303a`](https://github.com/SykamVenkata/duckomo-realtime-lakehouse/commit/236303a).

**Duck Army System** by mangostation. Drives several real or virtual ducks from
one page, with a stop-all button. Not tested here. Seen at commit
[`ad2550e`](https://github.com/mangostation/DuckArmySystem/commit/ad2550e).

**RoboLab** by veeramneni. A phone and desktop remote for the duck. Its author
drove a real one with it; voice control is still being tested. Not tested here.
Seen at commit
[`0057693`](https://github.com/veeramneni/RoboLab/commit/0057693).

**Joy-Con and safety add-ons** by valentinplanes. A modified version of
Hiwonder's robot software, made for one robot, so read the changes before
installing it. Not tested here. Seen at commit
[`6ead606`](https://github.com/valentinplanes/wonderduck/commit/6ead606).

## Adding a project

- Name the author and link the exact version.
- Copy files only if a license allows it, and keep that license next to them.
- Say what was measured here and what is quoted from the author.
- Say whether it ran on a real robot.
- Add copied work to [NOTICE](../NOTICE).
