# Dances

Two separate projects by other people: trained dances you can play today, and a
training task for making your own.

## Released dances

By [vplanes](https://huggingface.co/vplanes/wonderduck-policies), at revision
[`ec4be33`](https://huggingface.co/vplanes/wonderduck-policies/tree/ec4be3381d3c4d550039a10c026f637adb8066f6),
under Apache-2.0. The motions were designed by Pollen Robotics for the Microduck.
The policies are downloaded, not stored here. [Watch one in simulation](media/tremendous.mp4).

| Dance | Length | Falls in simulation, tested here | Falls on the author's robot |
| --- | ---: | ---: | --- |
| `clip_tremendous` (a full dance) | 18.25 s | 0 of 20 | None in 1 run |
| `clip_excited` (quick bouncing) | 3 s | 0 of 20 | None in 1 run |
| `clip_sassy` (repeated knee bends) | 3.5 s | 0 of 20 | None in 1 run |

The simulated trials use seeds 0 to 19, each with its own floor friction, motor
delay and start tilt, and include two seconds of standing afterwards. The
simulation agrees with what the author measured on the robot:

| Dance | Knee movement, simulated here | On the robot | Largest tilt, simulated here | On the robot |
| --- | ---: | ---: | ---: | ---: |
| `clip_tremendous` | 66° | 63.7° | 32° | 32.4° |
| `clip_excited` | 31° | 29.7° | 2° | 1.6° |
| `clip_sassy` | 18° | 20.6° | 6° | 4.9° |

Simulated values are medians. The author's own wider simulation saw
`clip_tremendous` fall in 2 of 48 trials, and in 9 of 48 under a stickier
friction model. Every trial is in [`eval/released.json`](eval/released.json).

The same author also shares other short clips, a forward roll, a sit and stand,
a left kick, a seated peck, a waddle walk and a nuzzle. Read the
[author's notes](https://huggingface.co/vplanes/wonderduck-policies) before
using any of them.

```bash
uv run python community/dances/evaluate.py clip_tremendous
MUJOCO_GL=egl uv run python community/dances/evaluate.py clip_tremendous --video dance.mp4
```

**On the robot**, the clips need a changed version of the robot's software that
the author publishes, because Hiwonder's version has no clock input for skills.
The author warns that the motors heat up quickly and that a light push knocks
most clips over.

## Squat-kick training task

By [Viam](https://github.com/viam-devrel/viam-wonderduck), at commit
[`86293c5`](https://github.com/viam-devrel/viam-wonderduck/commit/86293c5),
under [Apache-2.0](../../LICENSE). Adapted here to run without Viam's cloud
service: the target motion comes straight from the pose file instead of a
recording. The files name their changes.

**Status: runs in short tests, not trained here.** Viam did not release a trained
policy, so there is nothing to play yet.

The dance is a six-second loop: a squat, a kick with each leg, and back to
standing. It is a list of poses in
[`squat-kick.json`](../../src/mjlab_microduck/wonderduck/dance/dances/squat-kick.json).
Add another file next to it and a training task appears for it, named after the
dance.

Viam's results after 2,000 training steps, about two hours on one A100 GPU, all
quoted and all from simulation:

| Run | Outcome |
| --- | --- |
| 2 | Kicks 2.2 to 2.7 cm high, but snaps the leg too fast for the motors |
| 5, the settings used here | Smooth, lifts the foot about 1 cm of the intended 3.5 cm |

Viam does not consider either ready for a real robot.

```bash
# Short check on a CPU
uv run train Mjlab-Dance-SquatKick-Flat-Wonderduck \
  --env.scene.num-envs 8 --agent.max-iterations 2 --gpu-ids None

# Full run, needs an NVIDIA GPU
uv run train Mjlab-Dance-SquatKick-Flat-Wonderduck --env.scene.num-envs 8192

# Play the result three times in a row
uv run python community/dances/evaluate.py path/to/policy.onnx --period 6 --loops 3
```
