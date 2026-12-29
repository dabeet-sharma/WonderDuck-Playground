# Contributing

Thanks for wanting to help. Ideas, bug reports, new skills and results from
real robots are all welcome.

## The most useful things right now

- **Try a skill on a real WonderDuck.** Nothing here has run on a real robot
  yet. [Open an issue](https://github.com/dabeet-sharma/WonderDuck-Playground/issues)
  with what you tried, what happened and, if you can, a video. A failure is as
  useful as a success.
- **Print a piece of [gear](hardware/README.md)** and say what fit and what didn't.
- **Train a skill that is marked "ready to train"** on the
  [front page](README.md#main-experiments), or beat a score in
  [Best trained policies](policies/README.md).

## Adding or changing a skill

1. Give the skill its own folder in `experiments/`. [experiments/README.md](experiments/README.md)
   says what goes in it. Printable parts go in [`hardware/`](hardware/README.md).
2. Say how every number was measured: how many trials, which random seeds, and
   whether it was in simulation or on a real robot. Don't use the seeds you
   chose the policy with for its score.
3. Add tests in `tests/` that run on a CPU, and run the checks in the
   [Tests](README.md#tests) section of the front page.
4. If you used someone else's code, weights or designs, check that their license
   allows it, and credit them in [NOTICE](NOTICE) and in the skill's write-up.
5. Open a pull request that says what changed and how you tested it.

## Sharing your own project

If you made something for the WonderDuck in your own repository, open an issue
with the link. It can be listed in [Community](community/README.md), credited to
you. Work without a clear license is linked, never copied.

## Licenses

By contributing you agree that your code is licensed under
[Apache-2.0](LICENSE) and your hardware designs under
[CC BY-NC-SA 4.0](LICENSE-HARDWARE), like the rest of the repository. The robot
models are Hiwonder's and stay under [their license](LICENSE-WONDERDUCK-MODELS.md).
