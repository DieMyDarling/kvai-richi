from dataclasses import asdict, dataclass, field


@dataclass
class SourceMedia:
    id: str
    source: str
    fingerprint: str
    type: str
    probe: dict


@dataclass
class NormalizedMedia:
    id: str
    source: str
    fingerprint: str
    type: str
    path: str
    duration: float = 0
    width: int = 1080
    height: int = 1920
    usable_start: float = 0
    usable_end: float = 0
    motion: dict = field(default_factory=dict)
    source_probe: dict = field(default_factory=dict)


@dataclass
class VideoAnalysis:
    usable_start: float
    usable_end: float
    motion: dict
    diagnostics: dict = field(default_factory=dict)


@dataclass
class PhotoAnalysis:
    width: int
    height: int
    orientation_applied: bool = True


@dataclass
class ReelItem:
    id: str
    type: str
    source: str
    normalized: str
    fingerprint: str
    start_frame: int
    frames: int
    motion: str = "static"
    source_probe: dict = field(default_factory=dict)
    normalized_offset_frame: int = 0


@dataclass
class Transition:
    type: str = "cut"
    frames: int = 0


@dataclass
class ReelPlan:
    seed: int
    requested_duration: float
    fps: int
    items: list[ReelItem]
    transitions: list[Transition]
    style: str
    config: dict
    history_snapshot: dict = field(default_factory=dict)
    schema_version: int = 1
    base_seed: int | None = None
    audio: dict = field(default_factory=dict)
    text_overlay: dict = field(default_factory=dict)

    @property
    def frames(self):
        return sum(i.frames for i in self.items) - sum(t.frames for t in self.transitions)

    def to_dict(self):
        result = asdict(self)
        result["duration"] = self.frames / self.fps
        result["total_frames"] = self.frames
        for item in result["items"]:
            item["start"] = item["start_frame"] / self.fps
            item["duration"] = item["frames"] / self.fps
        for transition in result["transitions"]:
            transition["duration"] = transition["frames"] / self.fps
        return result

    @classmethod
    def from_dict(cls, data):
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported EDL schema version")
        fields = cls.__dataclass_fields__
        values = {k: v for k, v in data.items() if k in fields}
        values["items"] = [ReelItem(**{k: v for k, v in i.items()
                                      if k in ReelItem.__dataclass_fields__}) for i in data["items"]]
        values["transitions"] = [Transition(**{k: v for k, v in t.items()
                                              if k in Transition.__dataclass_fields__})
                                 for t in data["transitions"]]
        return cls(**values)
