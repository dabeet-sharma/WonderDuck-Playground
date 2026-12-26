# Experiments

Each skill has its own folder, such as `experiments/soccer/`, containing:

- `README.md`: what the skill does, its measured results, and the exact
  commands to train, evaluate and export it
- `eval/`: evaluation results in a machine-readable format
- `media/`: videos and previews

Training tasks go in `src/mjlab_microduck/wonderduck/tasks/` and are registered
in that folder's `__init__.py`. Their tests go in `tests/`.

State the number of trials and the random seeds behind every result, and say
whether it comes from simulation or a real robot. Checkpoints (`.pt`) and
exported policies (`.onnx`) are ignored by Git, except the best one for each
skill, which goes in [`policies/`](../policies/README.md).
