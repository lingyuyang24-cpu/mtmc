from datetime import datetime
import re
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from modules.showroom.geometry import polygon_valid


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class StoreCreate(Strict):
    name: str = Field(min_length=1, max_length=80)
    timezone: str = "Asia/Shanghai"
    opens: str = "09:00"
    closes: str = "18:00"
    min_dwell: float = Field(default=10, ge=1, le=600)
    max_gap: float = Field(default=2, ge=0.1, le=10)
    revisit_gap: float = Field(default=15, ge=1, le=600)

    @field_validator("timezone")
    @classmethod
    def timezone_valid(cls, value):
        try:
            ZoneInfo(value)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("未知时区。") from None
        return value

    @field_validator("opens", "closes")
    @classmethod
    def valid_time(cls, value):
        if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value):
            raise ValueError("营业时间格式为 HH:MM。")
        return value

    @model_validator(mode="after")
    def hours(self):
        if self.opens >= self.closes:
            raise ValueError("本版营业时段需在同一天内，结束时间晚于开始时间。")
        return self


class Camera(Strict):
    camera_id: int = Field(ge=0, le=10000)
    width: int = Field(ge=16, le=16000)
    height: int = Field(ge=16, le=16000)
    points: list[tuple[float, float, float, float]] = Field(min_length=4, max_length=32)

    @model_validator(mode="after")
    def bounds(self):
        if any(
            not (0 <= p[0] <= self.width and 0 <= p[1] <= self.height)
            for p in self.points
        ):
            raise ValueError("摄像头标定点超出图像范围。")
        return self


class Vehicle(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")
    name: str = Field(min_length=1, max_length=80)
    model: str = Field(default="", max_length=80)
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=32)

    @field_validator("polygon")
    @classmethod
    def validate_polygon(cls, value):
        if not polygon_valid(value):
            raise ValueError("区域不能自交、重合或没有面积。")
        return value


class LayoutCreate(Strict):
    floorplan_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    width_m: float = Field(gt=0, le=2000)
    height_m: float = Field(gt=0, le=2000)
    effective_at: datetime
    cameras: list[Camera] = Field(min_length=1, max_length=128)
    vehicles: list[Vehicle] = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def valid(self):
        if self.effective_at.tzinfo is None:
            raise ValueError("生效时间必须带时区。")
        if len({c.camera_id for c in self.cameras}) != len(self.cameras) or len(
            {v.id for v in self.vehicles}
        ) != len(self.vehicles):
            raise ValueError("摄像头编号或车辆编号重复。")
        points = [p[2:] for c in self.cameras for p in c.points] + [
            p for v in self.vehicles for p in v.polygon
        ]
        if any(
            not (0 <= p[0] <= self.width_m and 0 <= p[1] <= self.height_m)
            for p in points
        ):
            raise ValueError("标定或车辆区域超出平面图实际尺寸。")
        return self


class BindingCreate(Strict):
    job_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class BindingPause(Strict):
    paused: bool


class RoleSet(Strict):
    run_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    global_id: int = Field(ge=1)
    role: str = Field(pattern=r"^(visitor|staff|unknown)$")


class TrajectoryCreate(Strict):
    job_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    layout_version: int | None = Field(default=None, ge=1)


class TrajectoryVideo(Strict):
    upload_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    camera_id: int = Field(ge=0, le=10000)


class VideoRegion(Strict):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,48}$")
    name: str = Field(min_length=1, max_length=80)
    camera_id: int = Field(ge=0, le=10000)
    color: str = Field(default="#0f766e", pattern=r"^#[0-9A-Fa-f]{6}$")
    polygon: list[tuple[float, float]] = Field(min_length=3, max_length=64)

    @field_validator("polygon")
    @classmethod
    def valid_normalized_polygon(cls, value):
        if any(not (0 <= point[0] <= 1 and 0 <= point[1] <= 1) for point in value):
            raise ValueError("区域坐标必须位于视频画面内。")
        if not polygon_valid(value):
            raise ValueError("区域不能自交、重合或没有面积。")
        return value


class RegionAnalysisCreate(Strict):
    min_visit_seconds: float = Field(default=1.0, ge=0.1, le=600)
    max_gap_seconds: float = Field(default=2.0, ge=0.1, le=10)
    regions: list[VideoRegion] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def unique_regions(self):
        if len({item.id for item in self.regions}) != len(self.regions):
            raise ValueError("区域编号不能重复。")
        return self


class TrajectoryWorkflowCreate(Strict):
    generate_trajectory: bool = True
    offline_output_size: Literal["720p", "1080p", "1440p", "source"] = "1080p"
    videos: list[TrajectoryVideo] = Field(min_length=1, max_length=128)
    region_min_visit_seconds: float = Field(default=1.0, ge=0.1, le=600)
    region_max_gap_seconds: float = Field(default=2.0, ge=0.1, le=10)
    regions: list[VideoRegion] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def unique_inputs(self):
        if len({item.upload_id for item in self.videos}) != len(self.videos):
            raise ValueError("同一个上传视频不能重复使用。")
        camera_ids = {item.camera_id for item in self.videos}
        if len(camera_ids) != len(self.videos):
            raise ValueError("摄像头编号不能重复。")
        if len({item.id for item in self.regions}) != len(self.regions):
            raise ValueError("区域编号不能重复。")
        if self.regions and not self.generate_trajectory:
            raise ValueError("区域统计需要同时生成轨迹 JSON。")
        if any(item.camera_id not in camera_ids for item in self.regions):
            raise ValueError("区域对应的摄像头不在本次上传视频中。")
        return self
