"""Film the cartwheel from the front, at real speed and then slowed down.

    MUJOCO_GL=egl uv run python -m mjlab_microduck.wonderduck.cartwheel.video cartwheel.mp4

Without a GPU, use MUJOCO_GL=osmesa. Needs ffmpeg and about 3 GB of memory.
"""

from ..flip.video import main
from .evaluate import POLICY, run

if __name__ == "__main__":
    main(__doc__, POLICY, run, azimuth=180, end=2.9)
