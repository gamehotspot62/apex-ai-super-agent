"""Configuration loading and path resolution for APEX."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List
import yaml

from apex.core.types import OperatingMode


def get_project_root() -> Path:
    """Resolve the APEX repository root directory."""
    env_root = os.getenv("APEX_ROOT")
    if env_root:
        return Path(env_root).resolve()
    return Path(__file__).resolve().parents[3]


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class ApexConfig:
    """Centralized configuration container combining global and per-asset YAML files."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or get_project_root()).resolve()
        self.global_cfg: Dict[str, Any] = load_yaml(self.root / "config" / "apex_config.yaml")
        self.assets: Dict[str, Dict[str, Any]] = {}
        for sym in self.enabled_assets:
            asset_path = self.root / "config" / "assets" / f"{sym.lower()}.yaml"
            if asset_path.exists():
                self.assets[sym] = load_yaml(asset_path)

    @property
    def enabled_assets(self) -> List[str]:
        return list(self.global_cfg.get("assets", {}).get("enabled", ["XAUUSD", "BTCUSD", "USOIL"]))

    @property
    def operating_mode(self) -> OperatingMode:
        env_mode = os.getenv("APEX_OPERATING_MODE")
        raw = env_mode or self.global_cfg.get("project", {}).get("default_operating_mode", "INTELLIGENCE")
        try:
            return OperatingMode(raw.upper())
        except ValueError:
            return OperatingMode.INTELLIGENCE

    @property
    def risk(self) -> Dict[str, Any]:
        return dict(self.global_cfg.get("risk", {}))

    @property
    def broker(self) -> Dict[str, Any]:
        return dict(self.global_cfg.get("broker", {}))

    def get_asset(self, symbol: str) -> Dict[str, Any]:
        key = symbol.upper()
        if key not in self.assets:
            raise KeyError(f"Asset configuration not found for {symbol}")
        return self.assets[key]

    def path(self, key: str) -> Path:
        storage = self.global_cfg.get("storage", {})
        rel = storage.get(key, key)
        p = self.root / rel
        if key.endswith("_dir"):
            p.mkdir(parents=True, exist_ok=True)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
        return p
