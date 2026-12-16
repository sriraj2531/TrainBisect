"""Bounded buffering for complete metric records."""

from dataclasses import dataclass
from typing import TextIO


@dataclass(frozen=True)
class RunLogConfig:
    buffer_bytes: int = 64 * 1024
    status_interval: int = 50
    metrics_interval: int = 1

    def __post_init__(self) -> None:
        for name in ("buffer_bytes", "status_interval"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.metrics_interval) is not int or self.metrics_interval < 1:
            raise ValueError("metrics_interval must be a positive integer")


class BufferedMetrics:
    def __init__(self, stream: TextIO, capacity: int):
        self.stream = stream
        self.capacity = capacity
        self.records: list[str] = []
        self.pending_bytes = 0

    def write(self, line: str) -> None:
        size = len(line.encode("utf-8"))
        if self.pending_bytes + size > self.capacity:
            self.flush()
        if size >= self.capacity:
            self.stream.write(line)
        else:
            self.records.append(line)
            self.pending_bytes += size

    def flush(self) -> None:
        if self.records:
            self.stream.write("".join(self.records))
            self.records.clear()
            self.pending_bytes = 0
        self.stream.flush()
