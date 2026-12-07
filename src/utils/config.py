"""Configuration loader and camera-profile helpers."""
from copy import deepcopy
from pathlib import Path
import yaml


class Config:
    """Loads YAML configuration and resolves camera-specific lane/phase profiles."""

    def __init__(self, config_path="config.yaml"):
        self.config_path = Path(config_path)
        with open(self.config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file) or {}

    def get(self, key, default=None):
        """Fetch a dot-separated configuration key with fallback default."""
        keys = key.split(".")
        value = self.config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def list_camera_profiles(self):
        """Return ordered dict of configured camera profiles."""
        profiles = self.config.get("camera_profiles") or {}
        if profiles:
            return deepcopy(profiles)
        fallback_lanes = self.get("lane_mapping.lanes", [])
        if fallback_lanes:
            return {
                "default": {
                    "name": "Default camera profile",
                    "description": "Fallback from lane_mapping.lanes",
                    "lanes": deepcopy(fallback_lanes),
                    "phases": deepcopy(self.get("optimization.phases", [])),
                }
            }
        return {}

    def get_camera_profile(self, profile_id=None):
        """Resolve a camera profile by ID (or configured default), returning (id, dict)."""
        profiles = self.list_camera_profiles()
        if not profiles:
            return "default", {"name": "Default", "description": "", "lanes": [], "phases": []}
        chosen = profile_id or self.config.get("default_camera_profile")
        if chosen is None or chosen not in profiles:
            if profile_id is not None and profile_id not in profiles:
                raise ValueError(
                    f"Unknown camera profile '{profile_id}'. Available profiles: {', '.join(profiles)}"
                )
            chosen = next(iter(profiles))
        profile = deepcopy(profiles[chosen])
        profile.setdefault("camera_motion_mode", "auto")
        profile.setdefault("keyframes", [])
        if "lanes" not in profile:
            profile["lanes"] = deepcopy(self.get("lane_mapping.lanes", []))
        if not profile.get("phases"):
            lane_ids = {lane["id"] for lane in profile["lanes"]}
            global_phases = deepcopy(self.get("optimization.phases", []))
            filtered = [
                {"id": p["id"], "lanes": [lid for lid in p.get("lanes", []) if lid in lane_ids]}
                for p in global_phases
            ]
            profile["phases"] = [p for p in filtered if p["lanes"]]
        return chosen, profile

    def save_camera_profile(self, profile_id, profile_data, set_default=False):
        """Persist or update a camera profile in config.yaml."""
        profiles = self.config.setdefault("camera_profiles", {})
        profiles[str(profile_id)] = deepcopy(profile_data)
        if set_default or "default_camera_profile" not in self.config:
            self.config["default_camera_profile"] = str(profile_id)
        if str(profile_id) == self.config.get("default_camera_profile"):
            self.config.setdefault("lane_mapping", {})["lanes"] = deepcopy(profile_data.get("lanes", []))
        with open(self.config_path, "w", encoding="utf-8") as file:
            yaml.safe_dump(self.config, file, sort_keys=False, default_flow_style=None)
