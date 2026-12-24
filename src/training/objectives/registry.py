"""Small explicit registry for configurable training objectives."""

from __future__ import annotations

from typing import Any, Callable, Dict, Generic, TypeVar

T = TypeVar("T")
Factory = Callable[..., T]


class ObjectiveRegistry(Generic[T]):
    """Map stable config names to objective constructors.

    Registration is explicit and duplicate names fail loudly so configuration
    errors cannot silently replace a loss implementation.
    """

    def __init__(self) -> None:
        self._factories: Dict[str, Factory[T]] = {}

    def register(self, name: str, factory: Factory[T]) -> Factory[T]:
        key = name.strip().lower()
        if not key:
            raise ValueError("objective name must not be empty")
        if key in self._factories:
            raise KeyError(f"objective {key!r} is already registered")
        self._factories[key] = factory
        return factory

    def build(self, name: str, **kwargs: Any) -> T:
        key = name.strip().lower()
        try:
            factory = self._factories[key]
        except KeyError as exc:
            raise KeyError(
                f"unknown objective {name!r}; available: {', '.join(self.names)}"
            ) from exc
        return factory(**kwargs)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))
