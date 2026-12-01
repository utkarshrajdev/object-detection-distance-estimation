"""Navigation class registry: canonical classes, display names and size priors."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import yaml


def _norm(label: str) -> str:
    return re.sub(r"[\s_\-]+", " ", label.strip().lower())


@dataclass(frozen=True)
class ObjectPrior:
    key: str
    display: str
    height_m: Optional[float]
    width_m: Optional[float] = None
    size_rel_std: float = 0.2
    on_ground: bool = True
    aliases: Tuple[str, ...] = field(default_factory=tuple)


class ClassRegistry:
    """Maps arbitrary model/dataset labels onto the canonical navigation classes."""

    def __init__(self, priors: List[ObjectPrior]):
        self.priors = list(priors)
        self._by_alias: Dict[str, ObjectPrior] = {}
        for p in self.priors:
            for name in (p.key, p.display, *p.aliases):
                self._by_alias[_norm(name)] = p

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "ClassRegistry":
        cfg = yaml.safe_load(Path(path).read_text())
        priors = []
        for key, c in cfg["classes"].items():
            priors.append(
                ObjectPrior(
                    key=key,
                    display=c.get("display", key),
                    height_m=c.get("height_m"),
                    width_m=c.get("width_m"),
                    size_rel_std=float(c.get("size_rel_std", 0.2)),
                    on_ground=bool(c.get("on_ground", True)),
                    aliases=tuple(c.get("aliases", [])),
                )
            )
        return cls(priors)

    def resolve(self, label: str) -> Optional[ObjectPrior]:
        return self._by_alias.get(_norm(label))

    @property
    def keys(self) -> List[str]:
        return [p.key for p in self.priors]

    def index(self, key: str) -> int:
        return self.keys.index(key)

    def __len__(self) -> int:
        return len(self.priors)
