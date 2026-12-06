"""Record detector and FFmpeg timings inside Data-Juicer worker processes."""

import os
from pathlib import Path

if os.environ.get("DJ_SCENE_PROFILE"):
    from replay import install_profile

    install_profile(Path(os.environ["DJ_SCENE_PROFILE"]))
