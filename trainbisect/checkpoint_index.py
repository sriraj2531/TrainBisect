"""Sorted index for efficient checkpoint lookup."""

import re

from bisect import bisect_right, insort
from pathlib import Path


class CheckpointIndex:
    """Maintain a sorted index of persisted checkpoints."""

    PATTERN = re.compile(r"checkpoint_(\d+)\.pt")

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = Path(checkpoint_dir)

        self._steps: list[int] = []
        self._paths: dict[int, Path] = {}

        self.refresh()

    def refresh(self) -> None:
        """Rebuild the index from existing checkpoint files."""

        paths = {}

        for path in sorted(
            self.checkpoint_dir.glob("checkpoint_*.pt")
        ):
            if not path.is_file():
                continue

            match = self.PATTERN.fullmatch(path.name)

            if match is None:
                continue

            step = int(match.group(1))

            paths[step] = path

        self._paths = paths
        self._steps = sorted(paths)

    def register(self, step: int, path: Path) -> None:
        """Register a successfully persisted checkpoint."""

        if step < 0:
            raise ValueError(
                "Checkpoint step cannot be negative"
            )

        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(path)

        match = self.PATTERN.fullmatch(path.name)

        if match is None or int(match.group(1)) != step:
            raise ValueError(
                "Checkpoint filename and step differ"
            )

        if path.parent.resolve() != (
            self.checkpoint_dir.resolve()
        ):
            raise ValueError(
                "Checkpoint belongs to another directory"
            )

        if step not in self._paths:
            insort(self._steps, step)

        self._paths[step] = path

    def remove(self, step: int) -> None:
        """Remove a checkpoint from the index."""

        if step not in self._paths:
            return

        del self._paths[step]
        self._steps.remove(step)

    def nearest(self, target_step: int) -> Path:
        """Return the nearest checkpoint at or before target."""

        if target_step < 0:
            raise ValueError(
                "Target step cannot be negative"
            )

        while True:
            position = bisect_right(
                self._steps,
                target_step,
            ) - 1

            if position < 0:
                raise FileNotFoundError(
                    f"No checkpoint at or before step "
                    f"{target_step}"
                )

            step = self._steps[position]
            path = self._paths[step]

            if path.is_file():
                return path

            # Remove stale entries caused by deleted files.
            self.remove(step)

    @property
    def steps(self) -> tuple[int, ...]:
        """Return an immutable view of indexed steps."""

        return tuple(self._steps)

    def __len__(self) -> int:
        return len(self._steps)