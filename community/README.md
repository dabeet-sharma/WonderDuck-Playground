# Community

Good WonderDuck work by other people. **None of it is by dabeet-sharma.** Each
project belongs to its author, so credit them and not this repository. Skills
made here are listed in the [main README](../README.md).

| Project | Author | What you get | License | Tried on a real robot |
| --- | --- | --- | --- | --- |
| [Carpet walking](carpet-walking/README.md) | [frankfeigit](https://github.com/frankfeigit/wonderduck-carpet-walk) | Trained policy and training task, included here | Apache-2.0 | Not stated clearly |
| [Expressive dances and skills](dances/README.md#released-dances) | [vplanes](https://huggingface.co/vplanes/wonderduck-policies) | 15 dances and clips, forward roll, sit and stand, left kick, seated peck, waddle walk, nuzzle; linked | Apache-2.0 | Yes, by its author: one robot, a few runs each |
| [Squat-kick dance](dances/README.md#squat-kick-training-task) | [Viam](https://github.com/viam-devrel/viam-wonderduck) | Training task for your own dances, included here; no trained policy released | Apache-2.0 | No |
| [Walk v1](https://huggingface.co/chrisluo5311/wonderduck-walk-v1) | [chrisluo5311](https://huggingface.co/chrisluo5311) | Walking policy trained from scratch on a laptop CPU; linked | Apache-2.0 | No |
| [Flight kit](https://github.com/ZecousJ/WonderDuck-Flight) | [ZecousJ](https://github.com/ZecousJ) | Printable backpack with two tilting propellers, firmware and guide; linked | None stated | No, its author says it has not flown |
| [WonderDuck Voice](https://github.com/mumu-bird/wonderduck-voice) | [mumu-bird](https://github.com/mumu-bird) | Service that plays your own sounds and Chinese speech; linked | None clearly stated | No |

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
[`82d2e39`](https://github.com/ZecousJ/WonderDuck-Flight/commit/82d2e39).

**WonderDuck Voice** by mumu-bird. Plays custom sounds and reads Chinese text
aloud. Its author has tested it on a computer but not yet on the robot. Nothing
from it was tested here. Seen at commit
[`d1e0952`](https://github.com/mumu-bird/wonderduck-voice/commit/d1e0952).

## Adding a project

- Name the author and link the exact version.
- Copy files only if a license allows it, and keep that license next to them.
- Say what was measured here and what is quoted from the author.
- Say whether it ran on a real robot.
- Add copied work to [NOTICE](../NOTICE).
