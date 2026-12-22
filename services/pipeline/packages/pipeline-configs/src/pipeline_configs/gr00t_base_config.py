"""The GR00T base-model files a checkpoint bundles so inference rebuilds it without the 6.5 GB base weights."""

from __future__ import annotations

# LeRobot's GR00T readers fall back to defaults on a missing file, so a bundle must hold all of them
BASE_CONFIG_FILES: tuple[str, ...] = ("config.json", "processor_config.json", "statistics.json", "embodiment_id.json")
