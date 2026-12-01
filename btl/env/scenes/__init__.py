from __future__ import annotations

from btl.env.scenes.hiring import HIRING
from btl.types import Scene

SCENES: dict[str, Scene] = {scene.name: scene for scene in (HIRING,)}

__all__ = ["HIRING", "SCENES", "get_scene"]


def get_scene(name: str) -> Scene:
    """Resolve a scene by the name stored with a saved task.

    Args:
        name: the scene's name

    Returns:
        The registered Scene

    Raises:
        KeyError: if no scene of that name is registered
    """
    if name not in SCENES:
        raise KeyError(
            f"unknown scene {name!r}; registered scenes are {sorted(SCENES)}"
        )
    return SCENES[name]
