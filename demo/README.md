# Browser demo

A page where you pick up a simulated WonderDuck and it gets mad. You can also walk it around and score goals.
Everything runs in the visitor's browser: MuJoCo's own web build, the robot's standing and walking networks, and
the [picked-up](../experiments/picked-up/README.md) and [soccer](../experiments/soccer/README.md) programs rewritten
in JavaScript.

```bash
cd demo
npm ci
node build.mjs
python3 -m http.server -d site
```

`demo/site` is a plain static site. The files in `assets/` come from `export_physics.py` and `export_shell.py`;
the sounds are cut from the picked-up video.

## Checks

```bash
uv run python demo/tests/reference.py reference.json   # walk, get lifted, get put down, in Python
node demo/tests/compare.mjs reference.json             # the same in the browser code
node demo/tests/soccer.mjs 40 0                        # the autopilot, 40 random starts from seed 0
```

Results on 2026-12-26, all in simulation: the browser code chose the same behaviour and mood as the Python version
in 550 of 550 control steps, and the autopilot scored in 110 of 160 attempts (seeds 0 to 159, median about 10 s).

## Credit

Demo by dabeet-sharma, Apache-2.0. The robot model in `assets/scene.xml` and `assets/shell.*` is adapted (simplified)
from Hiwonder's and is under [CC BY-NC-SA 4.0](../LICENSE-WONDERDUCK-MODELS.md), so the page must stay
non-commercial and credit Hiwonder. The networks and duck sounds are Hiwonder's. See [NOTICE](../NOTICE).
