"""Logical attempt budget; default development budget 8, supported maximum 32."""
from dataclasses import dataclass, field

MAX_RELAXATIONS = 8
MAX_SUPPORTED_RELAXATIONS = 32


@dataclass
class RelaxationBudget:
    limit: int
    _used: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if type(self.limit) is not int or not 0 <= self.limit <= MAX_SUPPORTED_RELAXATIONS:
            raise ValueError(f'relaxation budget must be an integer between 0 and {MAX_SUPPORTED_RELAXATIONS}')

    @property
    def remaining(self) -> int:
        return self.limit - self._used

    def spend_attempt(self) -> None:
        if self.remaining <= 0:
            raise RuntimeError('relaxation budget exhausted')
        self._used += 1
