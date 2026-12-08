"""Validated, serializable acoustic model settings. Lengths are in metres."""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Vec3 = tuple[float, float, float]
Positive = Annotated[float, Field(gt=0)]
Nonnegative = Annotated[float, Field(ge=0)]
BoundaryName = Literal["left", "right", "front", "back", "bottom", "top"]
WALL_NAMES = ("left", "right", "front", "back", "bottom", "top")
SCAN_AXES = {
    "tube.x": ("tube", "start", 0), "tube.y": ("tube", "start", 1), "tube.z": ("tube", "start", 2),
    "speaker.x": ("speaker", "center", 0), "speaker.y": ("speaker", "center", 1),
    "speaker.z": ("speaker", "center", 2), "mic.x": ("mic", "position", 0),
    "mic.y": ("mic", "position", 1), "mic.z": ("mic", "position", 2),
}
SCAN_SCALARS = {
    "speaker.yaw": ("speaker", "yaw"), "speaker.pitch": ("speaker", "pitch"),
    "mic.radius": ("mic", "radius"), "mic.length": ("mic", "length"),
}


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Boundary(Settings):
    kind: Literal["rigid", "open", "impedance", "absorption"] = "rigid"
    z_re: Nonnegative = 413
    z_im: float = 0
    alpha: float = Field(default=0.12, ge=0, le=1)

    @model_validator(mode="after")
    def validate_impedance(self):
        if self.kind == "impedance" and self.z_re == 0 and self.z_im == 0:
            raise ValueError("声阻抗不能为零")
        return self


class Room(Settings):
    size: tuple[Positive, Positive, Positive] = (1.6, 1.2, 1.1)
    walls: dict[BoundaryName, Boundary] = Field(
        default_factory=lambda: {name: Boundary() for name in WALL_NAMES}
    )

    @model_validator(mode="after")
    def complete_walls(self):
        if any(bc.kind == "open" for bc in self.walls.values()):
            raise ValueError("房间壁面须设为刚性、声阻抗或吸声")
        self.walls = {name: self.walls.get(name, Boundary()) for name in WALL_NAMES}
        return self


class Air(Settings):
    mode: Literal["temperature", "manual"] = "temperature"
    temperature: float = Field(default=20, gt=-100, le=200)
    c: Positive = 343.2
    rho: Positive = 1.204
    alpha0: Nonnegative = 0.018
    alpha1: Nonnegative = 0.006


class Tube(Settings):
    enabled: bool = True
    start: Vec3 = (0.57, 0.61, 0.52)
    yaw: float = 0
    pitch: float = Field(default=0, ge=-90, le=90)
    radius: Positive = 0.063
    length: Positive = 0.72
    thickness: Positive = 0.004
    start_bc: Boundary = Field(default_factory=lambda: Boundary(kind="open"))
    end_bc: Boundary = Field(default_factory=Boundary)
    wall_bc: Boundary = Field(default_factory=Boundary)

    @model_validator(mode="after")
    def wall_is_solid(self):
        if self.wall_bc.kind == "open":
            raise ValueError("管壁须设为刚性、声阻抗或吸声")
        return self


class Speaker(Settings):
    center: Vec3 = (0.30, 0.59, 0.50)
    yaw: float = 0
    pitch: float = Field(default=0, ge=-90, le=90)
    auto_aim: bool = True
    aim_end: Literal["start", "end"] = "start"
    body: Literal["cylinder", "box"] = "cylinder"
    depth: Positive = 0.13
    width: Positive = 0.18
    height: Positive = 0.18
    radius: Positive = 0.068
    velocity: float = 0.01


class Mic(Settings):
    model: Literal["point", "disk", "solid"] = "point"
    position: Vec3 = (1.18, 0.61, 0.52)
    yaw: float = 180
    pitch: float = Field(default=0, ge=-90, le=90)
    radius: Positive = 0.014
    length: Positive = 0.065
    mount: Literal["free", "axial", "radial"] = "free"
    face_bc: Boundary = Field(default_factory=Boundary)

    @model_validator(mode="after")
    def face_is_solid(self):
        if self.face_bc.kind == "open":
            raise ValueError("麦克风感声端面须设为刚性、声阻抗或吸声")
        return self


class Mesh(Settings):
    preset: Literal["preview", "standard", "fine"] = "preview"
    order: Literal[1, 2] = 1
    solver: Literal["direct", "gmres", "bicgstab"] = "direct"
    max_size: Positive | None = None
    local_size: Positive | None = None


class Study(Settings):
    start: Positive = 72
    stop: Positive = 208
    count: int = Field(default=29, ge=2, le=1001)
    frequency: Positive = 111
    sweep_parameter: str = "room.absorption"
    sweep_values: list[float] = Field(default_factory=lambda: [0.35, 0.70, 0.99], min_length=1, max_length=16)
    field_resolution: Literal[1, 2] = 1

    @model_validator(mode="after")
    def validate_study(self):
        if self.stop <= self.start:
            raise ValueError("扫频终点须高于起点")
        if self.sweep_parameter not in (*SCAN_AXES, *SCAN_SCALARS, "room.absorption"):
            raise ValueError("未知的参数扫描变量")
        return self


class Project(Settings):
    room: Room = Field(default_factory=Room)
    air: Air = Field(default_factory=Air)
    tube: Tube = Field(default_factory=Tube)
    speaker: Speaker = Field(default_factory=Speaker)
    mic: Mic = Field(default_factory=Mic)
    references: list[Vec3] = Field(default_factory=lambda: [(0.35, 0.89, 0.60)], max_length=2)
    mesh: Mesh = Field(default_factory=Mesh)
    study: Study = Field(default_factory=Study)


def default_config():
    return Project().model_dump(mode="json", exclude_none=True)


def validate_config(value):
    return Project.model_validate(value).model_dump(mode="json", exclude_none=True)


def load_config(path):
    return validate_config(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def air_properties(cfg):
    air = cfg["air"]
    if air["mode"] == "manual":
        return air["c"], air["rho"]
    kelvin = 273.15 + air["temperature"]
    return (1.4 * 287.05 * kelvin) ** 0.5, 101325 / (287.05 * kelvin)
