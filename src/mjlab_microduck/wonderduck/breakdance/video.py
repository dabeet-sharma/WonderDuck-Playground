"""Film the windmill, at real speed and then slowed down.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.breakdance.video windmill.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

from ..flip.video import main
from .evaluate import POLICY, run

if __name__ == "__main__":
    main(__doc__, POLICY, run, azimuth=180, end=4., seconds=5.5, elevation=-24)
