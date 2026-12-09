#!/usr/bin/env python3
"""MotionLab：合成 GPX 轨迹（400m 环形 / OU 随机过程）、多段隔离运动分析、离线图表与审计报告导出。"""

from __future__ import annotations

import bisect
import csv
import json
import math
import random
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

import matplotlib

matplotlib.use("Agg")  # 必须在 pyplot 导入前设置，保证无图形界面可渲染

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

import gpxpy
import gpxpy.gpx

PROJECT_DIR = Path(__file__).resolve().parent
SAMPLE_DATA_DIR = PROJECT_DIR / "sample_data"
DEFAULT_GPX_PATH = SAMPLE_DATA_DIR / "example.gpx"
OUTPUT_DIR = PROJECT_DIR / "output"
CHARTS_DIR = OUTPUT_DIR / "charts"
REPORTS_DIR = OUTPUT_DIR / "reports"
CSV_HEADER = ["序号", "时间戳", "分段距离 m", "时间差 s", "分段速度 km/h", "累计距离 km"]

TARGET_LOOP_M = 400.0
CALIBRATION_TOLERANCE_M = 0.05
LAPS = 3
SAMPLES_PER_LAP = 240
LAP_TIME_S = 120.0
EARTH_RADIUS_M = 6371008.8

DEFAULT_JUMP_SPEED_MPS = 15.0
DEFAULT_JUMP_SPEED_KMH = DEFAULT_JUMP_SPEED_MPS * 3.6  # 54.0 km/h
JUMP_SPEED_MPS = DEFAULT_JUMP_SPEED_MPS
JUMP_SPEED_KMH = DEFAULT_JUMP_SPEED_KMH
CONSECUTIVE_ANOMALY_WARN_THRESHOLD = 3

DEFAULT_OU_DISTANCE_KM = 2.0
DEFAULT_OU_BASE_PACE_MIN_PER_KM = 5.20

BASE_LAT = 31.2304
BASE_LON = 121.4737
START_TIME = datetime(2026, 5, 1, 8, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class TrackPoint:
    """统一后的轨迹点，时间已规范为 UTC。"""

    lat: float
    lon: float
    time: Optional[datetime]
    elevation: Optional[float]


@dataclass
class TrackSegmentData:
    """单个 <trkseg> 内的轨迹结构，按无效坐标点切分为互不跨连的连续有效片段。"""

    trkseg_index: int
    runs: list[list[TrackPoint]] = field(default_factory=list)

    @property
    def points(self) -> list[TrackPoint]:
        """仅用于点级统计或起终点标注，严禁用于分段连线或距离计算。"""
        return [pt for run in self.runs for pt in run]


@dataclass
class PointStats:
    """原始轨迹点的质量统计。"""

    trkseg_count: int = 0
    total_points: int = 0
    valid_coord_points: int = 0
    invalid_coord_points: int = 0
    missing_time_points: int = 0


@dataclass
class SegmentRecord:
    """清洗后的有效分段明细：同 trkseg 且无无效坐标隔断、时间差 > 0、非跳点。"""

    index: int
    segment_index: int
    trkseg_index: int
    end_time: datetime
    distance_m: float
    duration_s: float
    speed_kmh: float
    cumulative_distance_km: float

    @property
    def pace_min_per_km(self) -> Optional[float]:
        if self.speed_kmh <= 0:
            return None
        return 60.0 / self.speed_kmh


@dataclass
class AnomalyAuditRecord:
    """被排除异常分段的结构化审计明细。"""

    segment_index: int
    trkseg_index: int
    start_time: Optional[datetime]
    end_time: Optional[datetime]
    dt: Optional[float]
    distance: float
    speed: Optional[float]  # m/s
    reason: str

    def to_dict(self) -> dict:
        return {
            "segment_index": self.segment_index,
            "trkseg_index": self.trkseg_index,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "dt": None if self.dt is None else round(self.dt, 3),
            "distance": round(self.distance, 3),
            "speed": None if self.speed is None else round(self.speed, 3),
            "speed_kmh": (
                None if self.speed is None else round(self.speed * 3.6, 3)
            ),
            "reason": self.reason,
        }


@dataclass
class AnalysisResult:
    """一次 GPX 分析的结果、双口径指标与审计详情。"""

    stats: PointStats = field(default_factory=PointStats)
    trksegs: list[TrackSegmentData] = field(default_factory=list)
    jump_speed_mps: float = DEFAULT_JUMP_SPEED_MPS
    jump_speed_kmh: float = DEFAULT_JUMP_SPEED_KMH
    segment_count: int = 0
    timed_segment_count: int = 0
    missing_time_segments: int = 0
    non_positive_interval_segments: int = 0
    jump_segments: int = 0
    jump_distance_m: float = 0.0
    excluded_distance_m: float = 0.0
    raw_distance_m: float = 0.0
    distance_m: float = 0.0  # 清洗后总距离
    duration_s: Optional[float] = None  # 首末有效时间总时长（含段间间隔）
    retained_duration_s: Optional[float] = None  # 仅保留有效分段时长之和
    has_any_time: bool = False
    raw_max_segment_speed_kmh: Optional[float] = None
    raw_max_segment_index: Optional[int] = None
    raw_max_segment_trkseg_index: Optional[int] = None
    raw_max_segment_excluded: Optional[bool] = None
    max_segment_speed_kmh: Optional[float] = None  # 清洗后最高分段速度
    max_segment_index: Optional[int] = None
    max_segment_trkseg_index: Optional[int] = None
    warnings: list[str] = field(default_factory=list)
    points: list[TrackPoint] = field(default_factory=list)
    valid_segments: list[SegmentRecord] = field(default_factory=list)
    anomaly_audit: list[AnomalyAuditRecord] = field(default_factory=list)
    low_confidence_trksegs: list[dict[str, int]] = field(default_factory=list)
    is_ou_synthetic: bool = False

    @property
    def raw_distance_km(self) -> float:
        return self.raw_distance_m / 1000.0

    @property
    def cleaned_distance_m(self) -> float:
        return self.distance_m

    @property
    def cleaned_distance_km(self) -> float:
        return self.distance_m / 1000.0

    @property
    def distance_km(self) -> float:
        return self.distance_m / 1000.0

    @property
    def duration_min(self) -> Optional[float]:
        return None if self.duration_s is None else self.duration_s / 60.0

    @property
    def retained_duration_min(self) -> Optional[float]:
        return (
            None
            if self.retained_duration_s is None
            else self.retained_duration_s / 60.0
        )

    @property
    def avg_speed_kmh(self) -> Optional[float]:
        if self.duration_s is None:
            return None
        return compute_speed_kmh(self.distance_m, self.duration_s)

    @property
    def avg_pace_min_per_km(self) -> Optional[float]:
        """主平均配速：首末有效时间总时长 ÷ 清洗后距离（含段间间隔）。"""
        if self.duration_s is None:
            return None
        return compute_pace_min_per_km(self.duration_s, self.distance_m)

    @property
    def ref_pace_min_per_km(self) -> Optional[float]:
        """参考配速：仅保留分段时长之和 ÷ 清洗后距离。"""
        if self.retained_duration_s is None:
            return None
        return compute_pace_min_per_km(self.retained_duration_s, self.distance_m)


@dataclass
class GenerationReport:
    """400m 椭圆合成 GPX 生成与尺寸校准结果。"""

    path: Path
    points: int
    laps: int
    samples_per_lap: int
    duration_s: float
    initial_loop_length_m: float
    loop_length_m: float
    loop_error_m: float
    scale: float
    semi_major_m: float
    semi_minor_m: float
    elevation_min_m: float
    elevation_max_m: float
    start_time: datetime
    end_time: datetime


@dataclass
class OUGenerationReport:
    """OU 随机过程合成 GPX 生成结果。"""

    path: Path
    points: int
    target_distance_km: float
    actual_distance_km: float
    base_pace_min_per_km: float
    actual_avg_pace_min_per_km: float
    seed: int
    duration_s: float
    elevation_min_m: float
    elevation_max_m: float
    max_lateral_offset_m: float
    start_time: datetime
    end_time: datetime


@dataclass
class AppState:
    """菜单会话中当前使用的 GPX 文件。"""

    current_gpx: Path = DEFAULT_GPX_PATH


# ---------------------------------------------------------------------------
# 几何与基础指标
# ---------------------------------------------------------------------------


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """用 Haversine 公式计算两点球面大圆距离（米）。"""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    h = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, h)))


def polyline_length_m(coords: Sequence[tuple[float, float]]) -> float:
    """按顺序累加相邻坐标点的 Haversine 距离（米）。"""
    return sum(
        haversine_m(lat1, lon1, lat2, lon2)
        for (lat1, lon1), (lat2, lon2) in zip(coords, coords[1:])
    )


def compute_speed_kmh(distance_m: float, duration_s: float) -> Optional[float]:
    """距离/时间换算为 km/h；时间非正时返回 None，避免除零。"""
    if duration_s <= 0:
        return None
    return distance_m / duration_s * 3.6


def compute_pace_min_per_km(duration_s: float, distance_m: float) -> Optional[float]:
    """平均配速（min/km）；时长或距离非正时返回 None。"""
    if duration_s <= 0 or distance_m <= 0:
        return None
    return (duration_s / 60.0) / (distance_m / 1000.0)


def segment_speed_kmh(
    lat1: float,
    lon1: float,
    t1: Optional[datetime],
    lat2: float,
    lon2: float,
    t2: Optional[datetime],
) -> Optional[float]:
    """相邻采样点分段速度；缺失时间或时间差 <= 0 时返回 None。"""
    if t1 is None or t2 is None:
        return None
    dt = (t2 - t1).total_seconds()
    if dt <= 0:
        return None
    return compute_speed_kmh(haversine_m(lat1, lon1, lat2, lon2), dt)


# ---------------------------------------------------------------------------
# 合成轨迹生成（400m 校准基准 + OU 随机过程）
# ---------------------------------------------------------------------------


def _ellipse_local_coords(
    semi_major_m: float, semi_minor_m: float, samples: int
) -> list[tuple[float, float]]:
    """椭圆参数方程采样，返回以米为单位的局部 (x, y)。"""
    return [
        (
            semi_major_m * math.cos(2.0 * math.pi * i / samples),
            semi_minor_m * math.sin(2.0 * math.pi * i / samples),
        )
        for i in range(samples)
    ]


def _local_to_latlon(x_m: float, y_m: float) -> tuple[float, float]:
    """将局部东/北米坐标近似换算为经纬度。"""
    dlat = math.degrees(y_m / EARTH_RADIUS_M)
    dlon = math.degrees(x_m / (EARTH_RADIUS_M * math.cos(math.radians(BASE_LAT))))
    return BASE_LAT + dlat, BASE_LON + dlon


def _offset_latlon_m(
    lat: float, lon: float, dx_m: float, dy_m: float
) -> tuple[float, float]:
    """按参考纬度将局部位移 (dx_m 东向, dy_m 北向) 换算为经纬度增量。"""
    dlat = math.degrees(dy_m / EARTH_RADIUS_M)
    cos_lat = max(1e-6, math.cos(math.radians(lat)))
    dlon = math.degrees(dx_m / (EARTH_RADIUS_M * cos_lat))
    return lat + dlat, lon + dlon


def _ellipse_loop_length_m(
    semi_major_m: float, semi_minor_m: float, samples: int
) -> float:
    """闭合椭圆折线的 Haversine 长度（含回到起点的一段）。"""
    coords = [
        _local_to_latlon(x, y)
        for x, y in _ellipse_local_coords(semi_major_m, semi_minor_m, samples)
    ]
    return polyline_length_m(coords + [coords[0]])


def calibrate_loop_size(
    semi_major_m: float,
    semi_minor_m: float,
    samples: int,
    target_m: float = TARGET_LOOP_M,
    tolerance_m: float = CALIBRATION_TOLERANCE_M,
) -> tuple[float, float, float, float, float]:
    """按折线长度迭代缩放椭圆，使单圈 Haversine 长度贴近目标值。"""
    scale = 1.0
    initial_length: Optional[float] = None
    length = 0.0
    for _ in range(12):
        length = _ellipse_loop_length_m(
            semi_major_m * scale, semi_minor_m * scale, samples
        )
        if initial_length is None:
            initial_length = length
        if length <= 0 or abs(length - target_m) <= tolerance_m:
            break
        scale *= target_m / length
    return (
        semi_major_m * scale,
        semi_minor_m * scale,
        initial_length or 0.0,
        length,
        scale,
    )


def get_reference_400m_loop_latlon(
    samples: int = SAMPLES_PER_LAP,
) -> list[tuple[float, float]]:
    """返回校准后的 400m 闭合椭圆基准轨迹经纬度列表（含闭合末点）。"""
    semi_major, semi_minor, _, _, _ = calibrate_loop_size(70.0, 56.0, samples)
    coords = [
        _local_to_latlon(x, y)
        for x, y in _ellipse_local_coords(semi_major, semi_minor, samples)
    ]
    coords.append(coords[0])
    return coords


def _simulated_elevation(theta: float) -> float:
    """平滑的模拟海拔曲线（米）。"""
    return 10.0 + 1.5 * math.sin(theta) + 0.4 * math.sin(2.0 * theta + 0.5)


def generate_synthetic_gpx(path: Path = DEFAULT_GPX_PATH) -> GenerationReport:
    """生成 400 米椭圆环形、多圈连续时间戳的合成 GPX（菜单 1）。"""
    semi_major, semi_minor, initial_length, loop_length, scale = calibrate_loop_size(
        70.0, 56.0, SAMPLES_PER_LAP
    )
    total_points = LAPS * SAMPLES_PER_LAP + 1

    gpx = gpxpy.gpx.GPX()
    gpx.creator = "MotionLab P0"
    gpx.name = "SYNTHETIC 合成数据 · MotionLab 400m 环形测试轨迹"
    gpx.description = (
        "SYNTHETIC DATA / 合成数据：椭圆参数方程生成，3 圈连续时间戳，"
        "仅供软件测试，不代表真实运动。"
    )
    gpx.keywords = "SYNTHETIC,合成数据,MotionLab,P0"
    gpx.author_name = "MotionLab"
    gpx.time = START_TIME

    track = gpxpy.gpx.GPXTrack(name="SYNTHETIC 合成 400m × 3 圈")
    track.description = "SYNTHETIC / 合成数据，椭圆闭合轨迹，模拟海拔"
    gpx.tracks.append(track)
    segment = gpxpy.gpx.GPXTrackSegment()
    track.segments.append(segment)

    elevations: list[float] = []
    for i in range(total_points):
        theta = 2.0 * math.pi * i / SAMPLES_PER_LAP
        x_m, y_m = (
            semi_major * math.cos(theta),
            semi_minor * math.sin(theta),
        )
        lat, lon = _local_to_latlon(x_m, y_m)
        elevation = _simulated_elevation(theta)
        timestamp = START_TIME + timedelta(
            seconds=i * LAP_TIME_S / SAMPLES_PER_LAP
        )
        elevations.append(elevation)
        segment.points.append(
            gpxpy.gpx.GPXTrackPoint(
                latitude=lat,
                longitude=lon,
                elevation=round(elevation, 3),
                time=timestamp,
            )
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(gpx.to_xml(), encoding="utf-8")

    return GenerationReport(
        path=path,
        points=total_points,
        laps=LAPS,
        samples_per_lap=SAMPLES_PER_LAP,
        duration_s=LAPS * LAP_TIME_S,
        initial_loop_length_m=initial_length,
        loop_length_m=loop_length,
        loop_error_m=loop_length - TARGET_LOOP_M,
        scale=scale,
        semi_major_m=semi_major,
        semi_minor_m=semi_minor,
        elevation_min_m=min(elevations),
        elevation_max_m=max(elevations),
        start_time=START_TIME,
        end_time=START_TIME + timedelta(seconds=LAPS * LAP_TIME_S),
    )


def _build_ellipse_arc_table(
    semi_major_m: float, semi_minor_m: float, subdivisions: int = 2400
) -> tuple[list[float], list[float]]:
    """构建校准椭圆的弧长-角度查表，用于沿 400m 基准轨迹按真实距离步进。"""
    thetas = [2.0 * math.pi * i / subdivisions for i in range(subdivisions + 1)]
    latlons = [
        _local_to_latlon(semi_major_m * math.cos(t), semi_minor_m * math.sin(t))
        for t in thetas
    ]
    arc_s = [0.0]
    for (lat1, lon1), (lat2, lon2) in zip(latlons, latlons[1:]):
        arc_s.append(arc_s[-1] + haversine_m(lat1, lon1, lat2, lon2))
    return arc_s, thetas


def _theta_from_arc_s(
    s_m: float, arc_s: Sequence[float], thetas: Sequence[float]
) -> float:
    """由累计弧长线性插值对应椭圆参数角 theta。"""
    total = arc_s[-1]
    s_wrapped = s_m % total
    idx = bisect.bisect_right(arc_s, s_wrapped) - 1
    idx = max(0, min(idx, len(arc_s) - 2))
    s0, s1 = arc_s[idx], arc_s[idx + 1]
    frac = 0.0 if s1 <= s0 else (s_wrapped - s0) / (s1 - s0)
    return thetas[idx] + frac * (thetas[idx + 1] - thetas[idx])


def _ellipse_point_and_normal(
    semi_major_m: float, semi_minor_m: float, theta: float
) -> tuple[float, float, float, float]:
    """返回椭圆上的局部坐标 (x_m, y_m) 及单位外法向量 (nx, ny)。"""
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    x_m = semi_major_m * cos_t
    y_m = semi_minor_m * sin_t
    # 切向量 (-a*sin, b*cos)，对应外法向量 (b*cos, a*sin)
    raw_nx = semi_minor_m * cos_t
    raw_ny = semi_major_m * sin_t
    norm = math.hypot(raw_nx, raw_ny)
    if norm <= 1e-12:
        return x_m, y_m, 1.0, 0.0
    return x_m, y_m, raw_nx / norm, raw_ny / norm


def generate_ou_synthetic_gpx(
    target_distance_km: float = DEFAULT_OU_DISTANCE_KM,
    base_pace_min_per_km: float = DEFAULT_OU_BASE_PACE_MIN_PER_KM,
    seed: Optional[int] = None,
    output_dir: Path = REPORTS_DIR,
    path: Optional[Path] = None,
    start_time: Optional[datetime] = None,
) -> OUGenerationReport:
    """菜单 4：基于 400m 基准轨迹与离散 OU 随机过程生成拟真合成 GPX。"""
    if not math.isfinite(target_distance_km) or target_distance_km <= 0:
        raise ValueError("目标里程必须为正数（km）。")
    if not math.isfinite(base_pace_min_per_km) or base_pace_min_per_km <= 0:
        raise ValueError("基准配速必须为正数（min/km）。")

    used_seed = (
        int(seed)
        if seed is not None
        else random.SystemRandom().randint(1, 2_147_483_647)
    )
    rng = random.Random(used_seed)

    semi_major, semi_minor, _, _, _ = calibrate_loop_size(
        70.0, 56.0, SAMPLES_PER_LAP
    )
    arc_s, thetas = _build_ellipse_arc_table(semi_major, semi_minor)

    target_m = target_distance_km * 1000.0
    t0 = _ensure_utc(start_time) or START_TIME

    # 离散化 OU 均值回归参数（状态为相对基准配速的偏差，单位 min/km）
    kappa = 0.06
    sigma_stat_pace = min(0.24, max(0.08, base_pace_min_per_km * 0.04))
    sigma_ou = sigma_stat_pace * math.sqrt(2.0 * kappa)
    ou_x = rng.gauss(0.0, sigma_stat_pace * 0.4)

    # 法向高斯偏移（AR(1) 平滑横向漂移，单位 m）
    lat_rho = 0.88
    lat_stat_std_m = 1.05
    lat_step_std_m = lat_stat_std_m * math.sqrt(1.0 - lat_rho * lat_rho)
    lateral_m = max(-2.5, min(2.5, rng.gauss(0.0, 0.8)))

    # 微幅海拔扰动（AR(1)，单位 m）
    ele_noise_m = 0.0

    # 初始点
    theta0 = 0.0
    x0, y0, nx0, ny0 = _ellipse_point_and_normal(semi_major, semi_minor, theta0)
    base_lat0, base_lon0 = _local_to_latlon(x0, y0)
    cur_lat, cur_lon = _offset_latlon_m(
        base_lat0, base_lon0, lateral_m * nx0, lateral_m * ny0
    )
    cur_ele = _simulated_elevation(theta0) + ele_noise_m
    cur_time = t0

    gpx = gpxpy.gpx.GPX()
    gpx.creator = "MotionLab OU"
    gpx.name = (
        f"SYNTHETIC 合成数据 · OU 随机过程轨迹 ({target_distance_km:.2f} km)"
    )
    gpx.description = (
        f"SYNTHETIC DATA / 合成数据：基于 400m 校准基准轨迹与离散 "
        f"Ornstein-Uhlenbeck (OU) 均值回归过程生成，目标里程 {target_distance_km:.2f} km，"
        f"基准配速 {base_pace_min_per_km:.2f} min/km，seed={used_seed}，仅供软件测试。"
    )
    gpx.keywords = "SYNTHETIC,合成数据,MotionLab,OU,400m_ref"
    gpx.author_name = "MotionLab"
    gpx.time = t0

    track = gpxpy.gpx.GPXTrack(
        name=f"SYNTHETIC 合成 OU 轨迹 {target_distance_km:.2f} km"
    )
    track.description = (
        "SYNTHETIC / 合成数据：OU 均值回归配速波动 + 起步渐进/尾段提速 + "
        "400m 基准法向高斯横向偏移 + 毫秒时间抖动"
    )
    gpx.tracks.append(track)
    segment = gpxpy.gpx.GPXTrackSegment()
    track.segments.append(segment)

    segment.points.append(
        gpxpy.gpx.GPXTrackPoint(
            latitude=cur_lat,
            longitude=cur_lon,
            elevation=round(cur_ele, 3),
            time=cur_time,
        )
    )

    elevations = [cur_ele]
    max_abs_lateral = abs(lateral_m)
    actual_dist_m = 0.0
    arc_pos_m = 0.0
    min_pace = max(1.8, base_pace_min_per_km * 0.70)
    max_pace = base_pace_min_per_km * 1.45

    max_steps = max(200, int(target_m / 0.5) + 1000)
    for _ in range(max_steps):
        if actual_dist_m >= target_m - 1e-6:
            break

        # 1 s 标称采样 + 毫秒级随机时间抖动（±40 ms）
        jitter_s = round(rng.uniform(-0.040, 0.040), 3)
        dt = max(0.200, round(1.0 + jitter_s, 3))

        # 离散 OU 更新
        decay = math.exp(-kappa * dt)
        ou_step_std = sigma_ou * math.sqrt((1.0 - decay * decay) / (2.0 * kappa))
        ou_x = ou_x * decay + ou_step_std * rng.gauss(0.0, 1.0)

        # 起步渐进偏慢 + 尾段小幅提速趋势
        progress = min(1.0, actual_dist_m / target_m)
        warmup_delta = 0.35 * math.exp(-progress / 0.08)
        kick_delta = -0.25 * (max(0.0, (progress - 0.80) / 0.20) ** 1.5)
        pace_t = min(
            max(base_pace_min_per_km + warmup_delta + kick_delta + ou_x, min_pace),
            max_pace,
        )
        speed_mps = 1000.0 / (pace_t * 60.0)

        # 沿 400m 基准轨迹推进弧长并叠加法向高斯偏移
        arc_pos_m += speed_mps * dt
        theta = _theta_from_arc_s(arc_pos_m, arc_s, thetas)
        x_m, y_m, nx, ny = _ellipse_point_and_normal(
            semi_major, semi_minor, theta
        )

        lateral_m = lat_rho * lateral_m + lat_step_std_m * rng.gauss(0.0, 1.0)
        lateral_m = max(-3.2, min(3.2, lateral_m))
        max_abs_lateral = max(max_abs_lateral, abs(lateral_m))

        base_lat, base_lon = _local_to_latlon(x_m, y_m)
        next_lat, next_lon = _offset_latlon_m(
            base_lat, base_lon, lateral_m * nx, lateral_m * ny
        )

        ele_noise_m = 0.85 * ele_noise_m + 0.08 * rng.gauss(0.0, 1.0)
        next_ele = _simulated_elevation(theta) + ele_noise_m

        seg_d = haversine_m(cur_lat, cur_lon, next_lat, next_lon)
        if seg_d <= 0:
            continue

        remaining = target_m - actual_dist_m
        if seg_d > remaining:
            alpha = max(0.05, remaining / seg_d)
            dt_final = max(0.050, round(dt * alpha, 3))
            next_lat = cur_lat + (next_lat - cur_lat) * alpha
            next_lon = cur_lon + (next_lon - cur_lon) * alpha
            next_ele = cur_ele + (next_ele - cur_ele) * alpha
            seg_d = haversine_m(cur_lat, cur_lon, next_lat, next_lon)
            cur_time = cur_time + timedelta(seconds=dt_final)
        else:
            cur_time = cur_time + timedelta(seconds=dt)

        actual_dist_m += seg_d
        cur_lat, cur_lon, cur_ele = next_lat, next_lon, next_ele
        elevations.append(cur_ele)
        segment.points.append(
            gpxpy.gpx.GPXTrackPoint(
                latitude=cur_lat,
                longitude=cur_lon,
                elevation=round(cur_ele, 3),
                time=cur_time,
            )
        )

        if actual_dist_m >= target_m - 0.5:
            break

    out_path = path if path is not None else output_dir / f"synthetic_ou_{_new_timestamp()}.gpx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(gpx.to_xml(), encoding="utf-8")

    duration_s = (cur_time - t0).total_seconds()
    actual_distance_km = actual_dist_m / 1000.0
    actual_avg_pace = compute_pace_min_per_km(duration_s, actual_dist_m) or base_pace_min_per_km

    return OUGenerationReport(
        path=out_path,
        points=len(segment.points),
        target_distance_km=target_distance_km,
        actual_distance_km=actual_distance_km,
        base_pace_min_per_km=base_pace_min_per_km,
        actual_avg_pace_min_per_km=actual_avg_pace,
        seed=used_seed,
        duration_s=duration_s,
        elevation_min_m=min(elevations),
        elevation_max_m=max(elevations),
        max_lateral_offset_m=max_abs_lateral,
        start_time=t0,
        end_time=cur_time,
    )


# ---------------------------------------------------------------------------
# GPX 读取与分析
# ---------------------------------------------------------------------------


def load_gpx_file(path: Path) -> gpxpy.gpx.GPX:
    """读取并解析 GPX；空文件、损坏内容或缺失路径会抛出异常。"""
    if not path.exists():
        raise FileNotFoundError(f"文件不存在: {path}")
    if not path.is_file():
        raise ValueError(f"路径不是文件: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise ValueError("GPX 文件为空")
    return gpxpy.parse(text)


def _ensure_utc(value: Optional[datetime]) -> Optional[datetime]:
    """缺失时间保持 None；无时区时间按 UTC 处理。"""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _is_valid_coord(lat: Optional[float], lon: Optional[float]) -> bool:
    return (
        lat is not None
        and lon is not None
        and math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


def extract_points(
    gpx: gpxpy.gpx.GPX,
) -> tuple[list[TrackSegmentData], PointStats]:
    """按 <trkseg> 严格分组提取轨迹点；遇到无效坐标立即断开当前连续片段。"""
    stats = PointStats()
    trksegs: list[TrackSegmentData] = []
    trkseg_idx = 0

    for track in gpx.tracks:
        for segment in track.segments:
            trkseg_idx += 1
            stats.trkseg_count += 1
            runs: list[list[TrackPoint]] = []
            current_run: list[TrackPoint] = []

            for point in segment.points:
                stats.total_points += 1
                lat, lon = point.latitude, point.longitude
                if not _is_valid_coord(lat, lon):
                    stats.invalid_coord_points += 1
                    if current_run:
                        runs.append(current_run)
                        current_run = []
                    continue

                stats.valid_coord_points += 1
                if point.time is None:
                    stats.missing_time_points += 1
                current_run.append(
                    TrackPoint(
                        lat=float(lat),
                        lon=float(lon),
                        time=_ensure_utc(point.time),
                        elevation=point.elevation,
                    )
                )

            if current_run:
                runs.append(current_run)
            trksegs.append(TrackSegmentData(trkseg_index=trkseg_idx, runs=runs))

    return trksegs, stats


def _detect_ou_synthetic(gpx: gpxpy.gpx.GPX) -> bool:
    """判断 GPX 是否为菜单 4 生成的 OU 合成轨迹（用于绘图叠加 400m 基准对照）。"""
    parts = [gpx.creator or "", gpx.name or "", gpx.keywords or "", gpx.description or ""]
    combined = " ".join(parts).upper()
    return "SYNTHETIC" in combined and ("OU" in combined or "400M_REF" in combined)


def analyze_gpx(
    gpx: gpxpy.gpx.GPX, jump_speed_mps: float = DEFAULT_JUMP_SPEED_MPS
) -> AnalysisResult:
    """按 <trkseg> 严格隔离计算分析指标，记录双口径统计、审计明细与降级提示。"""
    if not math.isfinite(jump_speed_mps) or jump_speed_mps <= 0:
        raise ValueError("跳点速度阈值 jump_speed_mps 必须为正数。")

    jump_speed_kmh = jump_speed_mps * 3.6
    trksegs, stats = extract_points(gpx)
    all_points = [pt for seg in trksegs for pt in seg.points]

    result = AnalysisResult(
        stats=stats,
        trksegs=trksegs,
        jump_speed_mps=jump_speed_mps,
        jump_speed_kmh=jump_speed_kmh,
        points=all_points,
        is_ou_synthetic=_detect_ou_synthetic(gpx),
    )

    if not all_points:
        result.warnings.append("未找到有效轨迹点，无法分析。")
        return result

    times = [p.time for p in all_points if p.time is not None]
    result.has_any_time = len(times) > 0
    completely_untimed = stats.valid_coord_points > 0 and not result.has_any_time
    if len(times) >= 2:
        result.duration_s = max(0.0, (max(times) - min(times)).total_seconds())

    retained_duration_acc = 0.0
    for seg in trksegs:
        anomaly_streak = 0
        max_anomaly_streak = 0

        for run in seg.runs:
            for prev, cur in zip(run, run[1:]):
                result.segment_count += 1
                seg_idx = result.segment_count
                distance = haversine_m(prev.lat, prev.lon, cur.lat, cur.lon)
                result.raw_distance_m += distance

                if prev.time is None or cur.time is None:
                    result.missing_time_segments += 1
                    if completely_untimed:
                        result.distance_m += distance
                    else:
                        result.excluded_distance_m += distance
                        result.anomaly_audit.append(
                            AnomalyAuditRecord(
                                segment_index=seg_idx,
                                trkseg_index=seg.trkseg_index,
                                start_time=prev.time,
                                end_time=cur.time,
                                dt=None,
                                distance=distance,
                                speed=None,
                                reason="missing_time",
                            )
                        )
                        anomaly_streak += 1
                        max_anomaly_streak = max(max_anomaly_streak, anomaly_streak)
                    continue

                dt = (cur.time - prev.time).total_seconds()
                if dt <= 0:
                    result.non_positive_interval_segments += 1
                    result.excluded_distance_m += distance
                    result.anomaly_audit.append(
                        AnomalyAuditRecord(
                            segment_index=seg_idx,
                            trkseg_index=seg.trkseg_index,
                            start_time=prev.time,
                            end_time=cur.time,
                            dt=dt,
                            distance=distance,
                            speed=None,
                            reason="non_positive_dt",
                        )
                    )
                    anomaly_streak += 1
                    max_anomaly_streak = max(max_anomaly_streak, anomaly_streak)
                    continue

                speed_mps = distance / dt
                speed_kmh = speed_mps * 3.6
                is_jump = speed_mps > jump_speed_mps

                if (
                    result.raw_max_segment_speed_kmh is None
                    or speed_kmh > result.raw_max_segment_speed_kmh
                ):
                    result.raw_max_segment_speed_kmh = speed_kmh
                    result.raw_max_segment_index = seg_idx
                    result.raw_max_segment_trkseg_index = seg.trkseg_index
                    result.raw_max_segment_excluded = is_jump

                if is_jump:
                    result.jump_segments += 1
                    result.jump_distance_m += distance
                    result.excluded_distance_m += distance
                    result.anomaly_audit.append(
                        AnomalyAuditRecord(
                            segment_index=seg_idx,
                            trkseg_index=seg.trkseg_index,
                            start_time=prev.time,
                            end_time=cur.time,
                            dt=dt,
                            distance=distance,
                            speed=speed_mps,
                            reason="gps_jump",
                        )
                    )
                    anomaly_streak += 1
                    max_anomaly_streak = max(max_anomaly_streak, anomaly_streak)
                    continue

                anomaly_streak = 0
                result.distance_m += distance
                result.timed_segment_count += 1
                retained_duration_acc += dt

                if (
                    result.max_segment_speed_kmh is None
                    or speed_kmh > result.max_segment_speed_kmh
                ):
                    result.max_segment_speed_kmh = speed_kmh
                    result.max_segment_index = seg_idx
                    result.max_segment_trkseg_index = seg.trkseg_index

                result.valid_segments.append(
                    SegmentRecord(
                        index=len(result.valid_segments) + 1,
                        segment_index=seg_idx,
                        trkseg_index=seg.trkseg_index,
                        end_time=cur.time,
                        distance_m=distance,
                        duration_s=dt,
                        speed_kmh=speed_kmh,
                        cumulative_distance_km=result.distance_m / 1000.0,
                    )
                )

        if max_anomaly_streak >= CONSECUTIVE_ANOMALY_WARN_THRESHOLD:
            result.low_confidence_trksegs.append(
                {
                    "trkseg_index": seg.trkseg_index,
                    "max_consecutive_anomalies": max_anomaly_streak,
                }
            )
            result.warnings.append(
                f"低可信警告：trkseg #{seg.trkseg_index} 连续出现 "
                f"{max_anomaly_streak} 个异常分段（>={CONSECUTIVE_ANOMALY_WARN_THRESHOLD}），"
                "该轨迹段数据可信度较低。"
            )

    if result.valid_segments:
        result.retained_duration_s = retained_duration_acc

    if result.segment_count == 0:
        result.warnings.append("相邻有效点不足，未能构成可计算的分段。")

    if stats.trkseg_count > 1:
        result.warnings.append(
            f"检测到 {stats.trkseg_count} 个 <trkseg> 轨迹段，已按段严格隔离计算"
            "（不跨段连接首尾点）；首末有效时间总时长包含段间间隔。"
        )
    if stats.invalid_coord_points:
        result.warnings.append(
            f"已忽略 {stats.invalid_coord_points} 个无效经纬度点，并在无效点处断开分段（不跨点连接）。"
        )
    if completely_untimed:
        result.warnings.append(
            "轨迹完全缺少时间戳，已保留距离分析，时间/速度/配速指标降级显示为 N/A。"
        )
    elif stats.missing_time_points:
        result.warnings.append(
            f"{stats.missing_time_points} 个有效坐标点缺少时间戳，已剔除 "
            f"{result.missing_time_segments} 个缺时间分段并记入审计明细。"
        )
    if result.non_positive_interval_segments:
        result.warnings.append(
            f"剔除了 {result.non_positive_interval_segments} 个时间差 <= 0 的分段。"
        )
    if result.jump_segments:
        result.warnings.append(
            f"识别 {result.jump_segments} 个异常 GPS 跳点分段（>{jump_speed_mps:.1f} m/s / "
            f"{jump_speed_kmh:.1f} km/h），已从清洗后距离与最高速度统计中剔除"
            f"（跳点距离 {result.jump_distance_m:.1f} m）。"
        )

    return result


# ---------------------------------------------------------------------------
# 格式化输出
# ---------------------------------------------------------------------------


def display_path(path: Path) -> str:
    """项目内路径显示为相对路径。"""
    try:
        return str(path.resolve().relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def format_generation_report(report: GenerationReport) -> str:
    error_text = f"{report.loop_error_m:+.3f}"
    if abs(report.loop_error_m) < 0.0005:
        error_text = "0.000"
    return "\n".join(
        [
            "",
            "[OK] 已生成合成 GPX 文件: " + display_path(report.path),
            "数据标记: SYNTHETIC / 合成数据（metadata.name / description / keywords）",
            f"圈数: {report.laps}，每圈采样点: {report.samples_per_lap}，轨迹点总数: {report.points}",
            f"时间戳: 连续，{report.start_time.isoformat()} ~ {report.end_time.isoformat()}"
            f"（{report.duration_s:.1f} s）",
            f"模拟海拔: {report.elevation_min_m:.2f} ~ {report.elevation_max_m:.2f} m",
            f"单圈折线长度（Haversine 复核）: {report.loop_length_m:.3f} m，"
            f"与 {TARGET_LOOP_M:.0f} m 误差 {error_text} m",
            f"尺寸校准: 初始折线 {report.initial_loop_length_m:.3f} m -> "
            f"缩放系数 {report.scale:.6f}，椭圆半轴 "
            f"{report.semi_major_m:.2f} m × {report.semi_minor_m:.2f} m",
            f"采样说明: {report.samples_per_lap} 点/圈的弦线逼近存在离散误差，"
            "已通过尺寸校准使折线整圈达到 400 m。",
        ]
    )


def format_ou_generation_report(report: OUGenerationReport) -> str:
    return "\n".join(
        [
            "",
            "[OK] 已生成 OU 随机过程合成 GPX 文件: " + display_path(report.path),
            "数据标记: SYNTHETIC / 合成数据（metadata.name / description / keywords）",
            f"随机种子: {report.seed}，轨迹点总数: {report.points}",
            f"目标里程: {report.target_distance_km:.3f} km，实际生成里程: {report.actual_distance_km:.3f} km",
            f"基准配速: {report.base_pace_min_per_km:.2f} min/km，"
            f"实际平均配速: {report.actual_avg_pace_min_per_km:.2f} min/km",
            f"时间戳: {report.start_time.isoformat()} ~ {report.end_time.isoformat()}"
            f"（总时长 {report.duration_s:.2f} s，含毫秒级时间抖动）",
            f"法向横向偏移峰值: {report.max_lateral_offset_m:.2f} m，"
            f"模拟海拔: {report.elevation_min_m:.2f} ~ {report.elevation_max_m:.2f} m",
        ]
    )


def format_analysis(path_label: str, result: AnalysisResult) -> str:
    stats = result.stats
    lines = [
        "",
        "=============== 运动数据分析报告 ===============",
        f"文件: {path_label}",
        f"轨迹段 (<trkseg>): {stats.trkseg_count}",
        f"轨迹点: 总数 {stats.total_points}，有效坐标 {stats.valid_coord_points}，"
        f"无效坐标 {stats.invalid_coord_points}，缺失时间 {stats.missing_time_points}",
        f"分段: 总计 {result.segment_count}，有效保留 {result.timed_segment_count}，"
        f"缺时间 {result.missing_time_segments}，时间差<=0 {result.non_positive_interval_segments}，"
        f"GPS跳点 {result.jump_segments}",
        "-" * 48,
        f"原始总距离: {result.raw_distance_km:.3f} km（{result.raw_distance_m:.1f} m）",
        f"清洗后总距离: {result.distance_km:.3f} km（{result.distance_m:.1f} m，"
        f"剔除 {result.excluded_distance_m:.1f} m）",
    ]

    if result.duration_s is not None and result.duration_min is not None:
        gap_note = "包含段间间隔" if stats.trkseg_count > 1 else "单段首末差"
        lines.append(
            f"首末有效时间总时长: {result.duration_min:.2f} min（{result.duration_s:.1f} s，"
            f"口径：首末有效时间差，{gap_note}）"
        )
    else:
        lines.append("首末有效时间总时长: N/A（缺少两个及以上有效时间戳）")

    if (
        result.retained_duration_s is not None
        and result.retained_duration_min is not None
    ):
        lines.append(
            f"保留分段时长之和: {result.retained_duration_min:.2f} min（{result.retained_duration_s:.1f} s）"
        )
    else:
        lines.append("保留分段时长之和: N/A")

    speed = result.avg_speed_kmh
    lines.append(
        "平均速度: N/A"
        if speed is None
        else f"平均速度: {speed:.2f} km/h（口径：清洗后总距离 ÷ 首末有效时间总时长）"
    )

    pace = result.avg_pace_min_per_km
    if pace is None:
        lines.append("主平均配速: N/A")
    else:
        lines.append(
            f"主平均配速: {pace:.2f} min/km"
            "（口径：首末有效时间总时长 ÷ 清洗后距离，包含段间间隔）"
        )

    ref_pace = result.ref_pace_min_per_km
    if ref_pace is None:
        lines.append("参考配速: N/A")
    else:
        lines.append(
            f"参考配速: {ref_pace:.2f} min/km"
            "（口径：仅保留分段时长之和 ÷ 清洗后距离）"
        )

    raw_max = result.raw_max_segment_speed_kmh
    if raw_max is None:
        lines.append("原始最高分段速度: N/A")
    else:
        status_label = "已被剔除" if result.raw_max_segment_excluded else "已保留"
        lines.append(
            f"原始最高分段速度: {raw_max:.2f} km/h"
            f"（分段 #{result.raw_max_segment_index}, trkseg #{result.raw_max_segment_trkseg_index}, {status_label}）"
        )

    clean_max = result.max_segment_speed_kmh
    if clean_max is None:
        lines.append("清洗后最高分段速度: N/A")
    else:
        lines.append(
            f"清洗后最高分段速度: {clean_max:.2f} km/h"
            f"（分段 #{result.max_segment_index}, trkseg #{result.max_segment_trkseg_index}）"
        )

    if result.anomaly_audit:
        lines.append(f"异常审计记录: 共 {len(result.anomaly_audit)} 条（可在菜单 5 JSON 报告中查看 anomaly_audit）")

    if result.warnings:
        lines.append("数据质量提示:")
        lines.extend(f"  - {warning}" for warning in result.warnings)
    lines.append("=" * 48)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 图表绘制与数据导出
# ---------------------------------------------------------------------------


def _new_timestamp() -> str:
    """文件名时间戳（本地时间，精确到秒）。"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _configure_plot_fonts() -> None:
    """优先使用 Windows 常见中文字体，避免中文标签显示为方块。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def plot_track_analysis(
    result: AnalysisResult, output_dir: Path = CHARTS_DIR
) -> Path:
    """菜单 3：生成经纬度轨迹与速度/配速变化组合图 PNG（Agg 无界面渲染）。"""
    if not result.points:
        raise ValueError("未找到有效轨迹点，无法绘图。")
    _configure_plot_fonts()
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"track_analysis_{_new_timestamp()}.png"

    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], hspace=0.35, wspace=0.28)
    track_ax = fig.add_subplot(gs[:, 0])
    speed_ax = fig.add_subplot(gs[0, 1])
    pace_ax = fig.add_subplot(gs[1, 1], sharex=speed_ax)

    # 左图：合成 OU 轨迹叠加 400m 基准轨迹作对照
    if result.is_ou_synthetic:
        ref_coords = get_reference_400m_loop_latlon()
        ref_lats = [lat for lat, _ in ref_coords]
        ref_lons = [lon for _, lon in ref_coords]
        track_ax.plot(
            ref_lons,
            ref_lats,
            color="#9aa0a6",
            linestyle="--",
            linewidth=1.2,
            alpha=0.85,
            label="400m 基准轨迹",
            zorder=1,
        )

    # 严格按 trkseg 与连续片段绘图，不跨段连线
    plotted_label = False
    for seg in result.trksegs:
        for run in seg.runs:
            if not run:
                continue
            run_lons = [pt.lon for pt in run]
            run_lats = [pt.lat for pt in run]
            track_ax.plot(
                run_lons,
                run_lats,
                color="#2a6fdb",
                linewidth=1.25,
                label="轨迹" if not plotted_label else None,
                zorder=2,
            )
            plotted_label = True

    track_ax.plot(
        result.points[0].lon,
        result.points[0].lat,
        "o",
        color="green",
        markersize=8,
        label="起点",
        zorder=3,
    )
    track_ax.plot(
        result.points[-1].lon,
        result.points[-1].lat,
        "s",
        markerfacecolor="none",
        markeredgecolor="red",
        markeredgewidth=2.0,
        markersize=9,
        label="终点",
        zorder=3,
    )
    track_ax.ticklabel_format(useOffset=False, style="plain")
    plt.setp(track_ax.get_xticklabels(), rotation=20, ha="right")
    track_ax.set_xlabel("经度 (°)")
    track_ax.set_ylabel("纬度 (°)")
    track_ax.set_title("经纬度二维轨迹")
    track_ax.set_aspect("equal")
    track_ax.grid(True, linestyle=":", alpha=0.5)
    track_ax.legend(loc="best")

    # 右上：有效分段速度；右下：有效分段配速
    if result.valid_segments:
        seg_times = [seg.end_time for seg in result.valid_segments]
        seg_speeds = [seg.speed_kmh for seg in result.valid_segments]
        speed_ax.plot(
            seg_times,
            seg_speeds,
            color="#d9480f",
            linewidth=1.0,
            label="有效分段速度",
        )

        paced_pairs = [
            (seg.end_time, seg.pace_min_per_km)
            for seg in result.valid_segments
            if seg.pace_min_per_km is not None and seg.pace_min_per_km <= 60.0
        ]
        if paced_pairs:
            pace_ax.plot(
                [t for t, _ in paced_pairs],
                [p for _, p in paced_pairs],
                color="#2b8a3e",
                linewidth=1.0,
                label="有效分段配速",
            )
        else:
            pace_ax.text(
                0.5,
                0.5,
                "配速超出显示范围或无有效配速",
                transform=pace_ax.transAxes,
                ha="center",
                va="center",
            )

        pace_ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        pace_ax.xaxis.set_major_formatter(
            mdates.DateFormatter("%H:%M:%S", tz=timezone.utc)
        )
        plt.setp(speed_ax.get_xticklabels(), visible=False)
        plt.setp(pace_ax.get_xticklabels(), rotation=20, ha="right")
    else:
        for ax in (speed_ax, pace_ax):
            ax.text(
                0.5,
                0.5,
                "无有效时间分段 (N/A)",
                transform=ax.transAxes,
                ha="center",
                va="center",
            )

    average_speed = result.avg_speed_kmh
    if average_speed is not None:
        speed_ax.axhline(
            average_speed,
            color="#1c7ed6",
            linestyle="--",
            linewidth=1.4,
            label=f"平均速度 {average_speed:.2f} km/h",
        )
    speed_ax.set_ylabel("速度 (km/h)")
    speed_ax.set_title("时间 - 有效分段速度")
    speed_ax.grid(True, linestyle=":", alpha=0.5)
    if result.valid_segments or average_speed is not None:
        speed_ax.legend(loc="best")

    avg_pace = result.avg_pace_min_per_km
    if avg_pace is not None:
        pace_ax.axhline(
            avg_pace,
            color="#1c7ed6",
            linestyle="--",
            linewidth=1.3,
            label=f"主平均配速 {avg_pace:.2f} min/km",
        )
    ref_pace = result.ref_pace_min_per_km
    if ref_pace is not None and (avg_pace is None or abs(ref_pace - avg_pace) >= 0.005):
        pace_ax.axhline(
            ref_pace,
            color="#7048e8",
            linestyle=":",
            linewidth=1.3,
            label=f"参考配速 {ref_pace:.2f} min/km",
        )
    pace_ax.set_xlabel("时间 (UTC)")
    pace_ax.set_ylabel("配速 (min/km)")
    pace_ax.set_title("时间 - 有效分段配速")
    pace_ax.grid(True, linestyle=":", alpha=0.5)
    if result.valid_segments or avg_pace is not None or ref_pace is not None:
        pace_ax.legend(loc="best")

    try:
        fig.subplots_adjust(left=0.08, right=0.97, top=0.93, bottom=0.14)
        fig.savefig(png_path, dpi=150)
    finally:
        plt.close(fig)
    return png_path


def _rounded(value: Optional[float], digits: int) -> Optional[float]:
    return None if value is None else round(value, digits)


def build_report_payload(source: Path, result: AnalysisResult) -> dict:
    """汇总双口径指标、异常审计明细与计算口径说明，供 report_<时间戳>.json 使用。"""
    stats = result.stats
    return {
        "schema": "MotionLab report v2",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": display_path(source),
        "summary": {
            "trkseg_count": stats.trkseg_count,
            "total_points": stats.total_points,
            "valid_coord_points": stats.valid_coord_points,
            "invalid_coord_points": stats.invalid_coord_points,
            "missing_time_points": stats.missing_time_points,
            "segment_count": result.segment_count,
            "timed_segment_count": result.timed_segment_count,
            "valid_segment_count": len(result.valid_segments),
            "missing_time_segments": result.missing_time_segments,
            "non_positive_interval_segments": result.non_positive_interval_segments,
            "jump_segments": result.jump_segments,
            "jump_speed_threshold_mps": _rounded(result.jump_speed_mps, 3),
            "jump_speed_threshold_kmh": _rounded(result.jump_speed_kmh, 3),
            "jump_distance_m": _rounded(result.jump_distance_m, 3),
            "excluded_distance_m": _rounded(result.excluded_distance_m, 3),
            "raw_distance_m": _rounded(result.raw_distance_m, 3),
            "raw_distance_km": _rounded(result.raw_distance_km, 6),
            "cleaned_distance_m": _rounded(result.cleaned_distance_m, 3),
            "cleaned_distance_km": _rounded(result.cleaned_distance_km, 6),
            "distance_m": _rounded(result.distance_m, 3),
            "distance_km": _rounded(result.distance_km, 6),
            "duration_s": _rounded(result.duration_s, 3),
            "duration_min": _rounded(result.duration_min, 3),
            "retained_duration_s": _rounded(result.retained_duration_s, 3),
            "retained_duration_min": _rounded(result.retained_duration_min, 3),
            "avg_speed_kmh": _rounded(result.avg_speed_kmh, 3),
            "avg_pace_min_per_km": _rounded(result.avg_pace_min_per_km, 3),
            "ref_pace_min_per_km": _rounded(result.ref_pace_min_per_km, 3),
            "raw_max_segment_speed_kmh": _rounded(result.raw_max_segment_speed_kmh, 3),
            "raw_max_segment_index": result.raw_max_segment_index,
            "raw_max_segment_trkseg_index": result.raw_max_segment_trkseg_index,
            "raw_max_segment_excluded": result.raw_max_segment_excluded,
            "max_segment_speed_kmh": _rounded(result.max_segment_speed_kmh, 3),
            "max_segment_index": result.max_segment_index,
            "max_segment_trkseg_index": result.max_segment_trkseg_index,
            "low_confidence_trksegs": list(result.low_confidence_trksegs),
        },
        "anomaly_audit": [record.to_dict() for record in result.anomaly_audit],
        "warnings": list(result.warnings),
        "methodology": {
            "trkseg_isolation": "按 <trkseg> 轨迹段严格隔离计算，不跨段连接首尾点；遇到无效经纬度点直接断开当前连续片段。",
            "raw_distance": "同 <trkseg> 内连续有效坐标相邻分段 Haversine 距离总和（含后续被剔除的异常时间/跳点分段）。",
            "distance": "清洗后总距离：剔除跳点分段及局部时间缺失/dt<=0 异常分段后的距离总和；若全轨迹无任何时间戳则保留距离分析。",
            "duration": "首末有效时间戳之差（UTC，秒），包含多 <trkseg> 之间的段间间隔；有效时间点不足 2 个时为 null（显示 N/A）。",
            "retained_duration": "清洗后保留有效分段的时间差（dt）之和（秒）。",
            "avg_speed": "清洗后总距离 ÷ 首末有效时间总时长 × 3.6 = km/h。",
            "avg_pace": "主平均配速：首末有效时间总时长（min）÷ 清洗后总距离（km），包含段间间隔。",
            "ref_pace": "参考配速：仅保留分段时长之和（min）÷ 清洗后总距离（km）。",
            "raw_max_segment_speed": "所有 dt > 0 分段中的最高速度（km/h），并标注分段索引与是否被剔除。",
            "max_segment_speed": "清洗后有效保留分段速度的最大值（km/h）。",
            "jump_rule": (
                f"分段速度 > {result.jump_speed_mps:.1f} m/s（{result.jump_speed_kmh:.1f} km/h）"
                "判定为 GPS 跳点，从清洗后距离与最高速度统计中剔除并写入 anomaly_audit。"
            ),
            "anomaly_audit": "记录每个被排除分段的 segment_index、trkseg_index、start_time、end_time、dt(s)、distance(m)、speed(m/s)、reason。",
            "consecutive_anomaly_rule": f"同一 <trkseg> 内连续出现 >= {CONSECUTIVE_ANOMALY_WARN_THRESHOLD} 个异常分段时输出低可信警告。",
            "csv_timestamp": "时间戳为分段结束点时间（UTC，ISO 8601）。",
            "cumulative_distance": "累计距离为清洗后有效分段距离的逐步累加（km）。",
        },
    }


def export_report(
    source: Path, result: AnalysisResult, output_dir: Path = REPORTS_DIR
) -> tuple[Path, Path]:
    """菜单 5：导出 UTF-8 格式化 JSON 报告与 utf-8-sig 有效分段 CSV 至 output/reports/。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = _new_timestamp()
    json_path = output_dir / f"report_{stamp}.json"
    csv_path = output_dir / f"segments_{stamp}.csv"

    payload = build_report_payload(source, result)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_HEADER)
        for segment in result.valid_segments:
            writer.writerow(
                [
                    segment.index,
                    segment.end_time.isoformat(),
                    f"{segment.distance_m:.3f}",
                    f"{segment.duration_s:.3f}",
                    f"{segment.speed_kmh:.3f}",
                    f"{segment.cumulative_distance_km:.6f}",
                ]
            )
    return json_path, csv_path


# ---------------------------------------------------------------------------
# 交互菜单
# ---------------------------------------------------------------------------


def _read_input(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        print("\n输入结束，退出 MotionLab。")
        raise SystemExit(0) from None


def print_main_menu() -> None:
    print(
        "\n"
        "================ MotionLab ================\n"
        "1. 生成或导入 GPX 文件\n"
        "2. 分析运动数据\n"
        "3. 绘制运动轨迹与配速变化图\n"
        "4. 生成 OU 随机过程合成运动数据\n"
        "5. 导出 JSON / CSV 分析报告\n"
        "0. 退出程序"
    )


def handle_generate_or_import(state: AppState) -> None:
    print(
        "\n----- 生成或导入 GPX 文件 -----\n"
        "1) 生成 400 米合成测试轨迹（sample_data/example.gpx）\n"
        "2) 导入并校验已有 GPX 文件\n"
        "0) 返回主菜单"
    )
    choice = _read_input("请选择: ")
    if choice == "0":
        return
    if choice == "1":
        try:
            report = generate_synthetic_gpx()
        except Exception as exc:  # 生成失败不退出程序
            print(f"生成失败: {exc}")
            return
        state.current_gpx = DEFAULT_GPX_PATH
        print(format_generation_report(report))
        return
    if choice == "2":
        raw = _read_input("GPX 文件路径: ")
        if not raw:
            print("未输入路径，已取消。")
            return
        path = Path(raw).expanduser()
        try:
            gpx = load_gpx_file(path)
        except Exception as exc:
            print(f"导入失败: {exc}")
            return
        _, stats = extract_points(gpx)
        segment_total = sum(len(trk.segments) for trk in gpx.tracks)
        point_total = sum(
            len(seg.points) for trk in gpx.tracks for seg in trk.segments
        )
        print(
            f"导入成功: {display_path(path)}（轨迹 {len(gpx.tracks)}，"
            f"分段 {segment_total}，点 {point_total}，"
            f"有效坐标点 {stats.valid_coord_points}）"
        )
        state.current_gpx = path.resolve()
        return
    print("无效选项，已返回主菜单。")


def handle_analyze(state: AppState) -> None:
    print("\n----- 分析运动数据 -----")
    print(f"当前 GPX: {display_path(state.current_gpx)}")
    raw = _read_input("GPX 路径（回车使用当前文件）: ")
    path = Path(raw).expanduser() if raw else state.current_gpx
    try:
        gpx = load_gpx_file(path)
    except Exception as exc:
        print(f"分析失败: {exc}")
        return
    result = analyze_gpx(gpx)
    print(format_analysis(display_path(path), result))
    state.current_gpx = path.resolve()


def handle_plot(state: AppState) -> None:
    print("\n----- 绘制运动轨迹与配速变化图 -----")
    print(f"当前 GPX: {display_path(state.current_gpx)}")
    raw = _read_input("GPX 路径（回车使用当前文件）: ")
    path = Path(raw).expanduser() if raw else state.current_gpx
    try:
        gpx = load_gpx_file(path)
    except Exception as exc:
        print(f"绘图失败: {exc}")
        return
    result = analyze_gpx(gpx)
    try:
        png_path = plot_track_analysis(result)
    except Exception as exc:
        print(f"绘图失败: {exc}")
        return
    state.current_gpx = path.resolve()
    print(f"[OK] 已生成轨迹分析图: {display_path(png_path)}")
    extra = "（已叠加 400m 基准轨迹浅灰虚线对照）" if result.is_ou_synthetic else ""
    print(
        f"子图: 左=经纬度二维轨迹{extra}，右上=时间-有效分段速度，右下=时间-有效分段配速"
    )


def handle_generate_ou_synthetic(state: AppState) -> None:
    print("\n----- 生成 OU 随机过程合成运动数据 -----")
    raw_dist = _read_input(f"目标里程 km（回车默认 {DEFAULT_OU_DISTANCE_KM:.1f}）: ")
    raw_pace = _read_input(
        f"基准配速 min/km（回车默认 {DEFAULT_OU_BASE_PACE_MIN_PER_KM:.2f}）: "
    )
    raw_seed = _read_input("随机种子（可选整数，回车随机生成）: ")

    try:
        target_distance_km = (
            float(raw_dist) if raw_dist else DEFAULT_OU_DISTANCE_KM
        )
        base_pace = (
            float(raw_pace) if raw_pace else DEFAULT_OU_BASE_PACE_MIN_PER_KM
        )
        seed = int(raw_seed) if raw_seed else None
    except ValueError as exc:
        print(f"参数格式错误: {exc}")
        return

    try:
        report = generate_ou_synthetic_gpx(
            target_distance_km=target_distance_km,
            base_pace_min_per_km=base_pace,
            seed=seed,
        )
    except Exception as exc:
        print(f"生成失败: {exc}")
        return

    state.current_gpx = report.path.resolve()
    print(format_ou_generation_report(report))
    print(f"已自动将当前加载文件切换为: {display_path(state.current_gpx)}")


def handle_export(state: AppState) -> None:
    print("\n----- 导出 JSON / CSV 分析报告 -----")
    print(f"当前 GPX: {display_path(state.current_gpx)}")
    raw = _read_input("GPX 路径（回车使用当前文件）: ")
    path = Path(raw).expanduser() if raw else state.current_gpx
    try:
        gpx = load_gpx_file(path)
    except Exception as exc:
        print(f"导出失败: {exc}")
        return
    result = analyze_gpx(gpx)
    try:
        json_path, csv_path = export_report(path, result)
    except Exception as exc:
        print(f"导出失败: {exc}")
        return
    state.current_gpx = path.resolve()
    print(
        f"[OK] JSON 报告: {display_path(json_path)}"
        "（UTF-8 格式化，含双口径指标、计算口径与 anomaly_audit 审计明细）"
    )
    print(
        f"[OK] CSV 明细: {display_path(csv_path)}"
        f"（utf-8-sig 带 BOM，{len(result.valid_segments)} 条有效分段，Excel 可直接打开）"
    )


def run_menu() -> None:
    state = AppState()
    print(
        "\nMotionLab — GPX 合成轨迹（400m / OU）、多段隔离分析与离线图表/审计导出"
    )
    while True:
        print_main_menu()
        choice = _read_input("请选择操作: ")
        if choice == "0":
            print("已退出 MotionLab。")
            return
        if choice == "1":
            handle_generate_or_import(state)
        elif choice == "2":
            handle_analyze(state)
        elif choice == "3":
            handle_plot(state)
        elif choice == "4":
            handle_generate_ou_synthetic(state)
        elif choice == "5":
            handle_export(state)
        else:
            print("无效选项，请输入 0-5。")


# ---------------------------------------------------------------------------
# 自测
# ---------------------------------------------------------------------------


def _assert_close(
    actual: float, expected: float, tolerance: float, label: str
) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(
            f"{label}: 实际 {actual}，期望 {expected}（容差 {tolerance}）"
        )


def _make_gpx(
    points: Sequence[tuple[float, float, Optional[datetime], Optional[float]]]
) -> gpxpy.gpx.GPX:
    gpx = gpxpy.gpx.GPX()
    track = gpxpy.gpx.GPXTrack()
    segment = gpxpy.gpx.GPXTrackSegment()
    track.segments.append(segment)
    gpx.tracks.append(track)
    for lat, lon, timestamp, elevation in points:
        segment.points.append(
            gpxpy.gpx.GPXTrackPoint(
                latitude=lat,
                longitude=lon,
                time=timestamp,
                elevation=elevation,
            )
        )
    return gpx


def _make_multi_trkseg_gpx(
    segments_points: Sequence[
        Sequence[tuple[float, float, Optional[datetime], Optional[float]]]
    ],
) -> gpxpy.gpx.GPX:
    gpx = gpxpy.gpx.GPX()
    track = gpxpy.gpx.GPXTrack()
    gpx.tracks.append(track)
    for pts in segments_points:
        seg = gpxpy.gpx.GPXTrackSegment()
        for lat, lon, timestamp, elevation in pts:
            seg.points.append(
                gpxpy.gpx.GPXTrackPoint(
                    latitude=lat,
                    longitude=lon,
                    time=timestamp,
                    elevation=elevation,
                )
            )
        track.segments.append(seg)
    return gpx


def _point_at_east_distance(
    lat: float, lon: float, east_m: float
) -> tuple[float, float]:
    """在指定点正东方向生成精确接近 east_m 米的经纬度点。"""
    return _offset_latlon_m(lat, lon, east_m, 0.0)


def selftest_haversine() -> None:
    """Haversine：赤道 1° 经度、零距离与对称性。"""
    one_degree = math.pi * EARTH_RADIUS_M / 180.0
    _assert_close(haversine_m(0.0, 0.0, 0.0, 1.0), one_degree, 1.0, "赤道 1° 经度")
    _assert_close(haversine_m(31.23, 121.47, 31.23, 121.47), 0.0, 1e-9, "零距离")
    forward = haversine_m(31.2304, 121.4737, 31.2310, 121.4745)
    backward = haversine_m(31.2310, 121.4745, 31.2304, 121.4737)
    _assert_close(forward, backward, 1e-9, "距离对称性")


def selftest_pace_and_speed() -> None:
    """平均配速与平均速度，包括零时长/零距离保护。"""
    _assert_close(
        compute_pace_min_per_km(1800.0, 5000.0), 6.0, 1e-9, "30 分钟 5 km 配速"
    )
    _assert_close(
        compute_pace_min_per_km(120.0, 400.0), 5.0, 1e-9, "400 m/2 min 配速"
    )
    _assert_close(
        compute_speed_kmh(400.0, 120.0), 12.0, 1e-9, "400 m/120 s 速度"
    )
    if compute_pace_min_per_km(0.0, 5000.0) is not None:
        raise AssertionError("零时长配速应为 None")
    if compute_pace_min_per_km(1800.0, 0.0) is not None:
        raise AssertionError("零距离配速应为 None")
    if compute_speed_kmh(400.0, 0.0) is not None:
        raise AssertionError("零时长速度应为 None")


def selftest_abnormal_interval() -> None:
    """异常时间间隔：零间隔、负间隔均不参与速度计算。"""
    t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    if segment_speed_kmh(31.23, 121.47, t0, 31.24, 121.48, t0) is not None:
        raise AssertionError("时间差为 0 时应返回 None")
    earlier = t0 - timedelta(seconds=5)
    if segment_speed_kmh(31.23, 121.47, t0, 31.24, 121.48, earlier) is not None:
        raise AssertionError("时间差为负时应返回 None")
    later = t0 + timedelta(seconds=120)
    speed = segment_speed_kmh(31.23, 121.47, t0, 31.2310, 121.47, later)
    if speed is not None and not math.isfinite(speed):
        raise AssertionError("正常分段速度应为有限值")


def selftest_loop_calibration() -> None:
    """240 点椭圆折线经尺寸校准后单圈 Haversine 长度贴近 400 m。"""
    _, _, initial, length, scale = calibrate_loop_size(
        70.0, 56.0, SAMPLES_PER_LAP
    )
    if not 0.0 < initial < 500.0:
        raise AssertionError(f"初始折线长度异常: {initial}")
    _assert_close(length, TARGET_LOOP_M, CALIBRATION_TOLERANCE_M, "校准单圈长度")
    if not 0.9 < scale < 1.1:
        raise AssertionError(f"校准缩放系数异常: {scale}")


def selftest_gpx_generation() -> None:
    """合成 GPX：闭合、多圈点数、连续时间戳、模拟海拔与 SYNTHETIC 元数据。"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "example.gpx"
        report = generate_synthetic_gpx(path)
        gpx = load_gpx_file(path)
        points = [p for t in gpx.tracks for s in t.segments for p in s.points]

        if len(points) != LAPS * SAMPLES_PER_LAP + 1:
            raise AssertionError(f"点数错误: {len(points)}")
        _assert_close(report.loop_length_m, TARGET_LOOP_M, 0.05, "生成单圈长度")
        _assert_close(
            haversine_m(
                points[0].latitude,
                points[0].longitude,
                points[-1].latitude,
                points[-1].longitude,
            ),
            0.0,
            1e-6,
            "闭合首尾距离",
        )

        deltas = [
            (b.time - a.time).total_seconds()
            for a, b in zip(points, points[1:])
        ]
        if any(delta <= 0 for delta in deltas):
            raise AssertionError("存在非连续时间戳")
        _assert_close(sum(deltas), 360.0, 1e-6, "总时长")
        if any(p.elevation is None for p in points):
            raise AssertionError("存在缺失模拟海拔的点")

        blob = path.read_text(encoding="utf-8")
        for marker in ("SYNTHETIC", "合成数据"):
            if marker not in blob:
                raise AssertionError(f"GPX 缺少标记: {marker}")


def selftest_analysis_accuracy() -> None:
    """合成轨迹分析：3 圈 1.2 km、360 s、12 km/h、5 min/km。"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "example.gpx"
        generate_synthetic_gpx(path)
        result = analyze_gpx(load_gpx_file(path))

        _assert_close(result.distance_m, 1200.0, 0.5, "总距离")
        _assert_close(result.raw_distance_m, 1200.0, 0.5, "原始总距离")
        if result.duration_s is None:
            raise AssertionError("总时长不应为 None")
        _assert_close(result.duration_s, 360.0, 1e-6, "总时长")
        speed = result.avg_speed_kmh
        pace = result.avg_pace_min_per_km
        ref_pace = result.ref_pace_min_per_km
        if speed is None or pace is None or ref_pace is None:
            raise AssertionError("平均速度/配速不应为 None")
        _assert_close(speed, 12.0, 0.01, "平均速度")
        _assert_close(pace, 5.0, 0.01, "主平均配速")
        _assert_close(ref_pace, 5.0, 0.01, "参考配速")
        if result.max_segment_speed_kmh is None or not (
            11.0 < result.max_segment_speed_kmh < 16.0
        ):
            raise AssertionError(f"最高分段速度异常: {result.max_segment_speed_kmh}")
        if result.jump_segments or result.stats.invalid_coord_points:
            raise AssertionError("正常合成轨迹不应出现跳点或无效点")


def selftest_empty_and_corrupt() -> None:
    """空文件与损坏文件应抛出可捕获异常。"""
    with tempfile.TemporaryDirectory() as tmp:
        empty = Path(tmp) / "empty.gpx"
        empty.write_text("", encoding="utf-8")
        try:
            load_gpx_file(empty)
        except ValueError as exc:
            if "为空" not in str(exc):
                raise AssertionError(f"空文件异常信息异常: {exc}") from exc
        else:
            raise AssertionError("空文件应抛出 ValueError")

        broken = Path(tmp) / "broken.gpx"
        broken.write_text("<gpx><trk><trkseg>not closed", encoding="utf-8")
        try:
            load_gpx_file(broken)
        except Exception:
            pass
        else:
            raise AssertionError("损坏文件应抛出解析异常")


def selftest_non_positive_segments() -> None:
    """时间差 <= 0 的分段：跳过速度计算并记入审计明细。"""
    t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    gpx = _make_gpx(
        [
            (31.2300, 121.4700, t0, 10.0),
            (31.2301, 121.4701, t0, 10.0),
            (31.2302, 121.4702, t0 - timedelta(seconds=5), 10.0),
        ]
    )
    result = analyze_gpx(gpx)
    if result.non_positive_interval_segments != 2:
        raise AssertionError(
            f"时间差<=0 统计错误: {result.non_positive_interval_segments}"
        )
    if result.max_segment_speed_kmh is not None:
        raise AssertionError("异常时间分段不应产生最高速度")
    if len(result.anomaly_audit) != 2 or any(
        r.reason != "non_positive_dt" for r in result.anomaly_audit
    ):
        raise AssertionError("时间差<=0 审计明细错误")
    if not any("时间差 <= 0" in warning for warning in result.warnings):
        raise AssertionError("缺少时间差提示")


def selftest_no_points() -> None:
    """无轨迹点：返回提示而不是异常。"""
    result = analyze_gpx(gpxpy.gpx.GPX())
    if not result.warnings:
        raise AssertionError("空轨迹应返回提示")
    if result.distance_m != 0.0 or result.duration_s is not None:
        raise AssertionError("空轨迹距离应为 0、时长应为 None")


def selftest_multi_trkseg_isolation() -> None:
    """多 <trkseg> 严格隔离：禁止跨段连线，总时长含段间间隔，双配速体现差异。"""
    t0 = datetime(2026, 5, 1, 8, 0, 0, tzinfo=timezone.utc)
    # trkseg 1: A -> B (100m, 20s)
    lat_a, lon_a = 31.2304, 121.4737
    lat_b, lon_b = _point_at_east_distance(lat_a, lon_a, 100.0)
    # trkseg 2: 相距 ~5000m 的另一地点 C -> D (100m, 20s)，且间隔 60s 暂停
    lat_c, lon_c = _point_at_east_distance(lat_a, lon_a, 5000.0)
    lat_d, lon_d = _point_at_east_distance(lat_c, lon_c, 100.0)

    gpx = _make_multi_trkseg_gpx(
        [
            [
                (lat_a, lon_a, t0, 10.0),
                (lat_b, lon_b, t0 + timedelta(seconds=20), 10.0),
            ],
            [
                (lat_c, lon_c, t0 + timedelta(seconds=80), 10.0),
                (lat_d, lon_d, t0 + timedelta(seconds=100), 10.0),
            ],
        ]
    )
    result = analyze_gpx(gpx)
    if result.stats.trkseg_count != 2:
        raise AssertionError(f"trkseg 数量应为 2: {result.stats.trkseg_count}")
    if result.segment_count != 2 or len(result.valid_segments) != 2:
        raise AssertionError(
            f"严禁跨 trkseg 连线，分段数应为 2，实际 {result.segment_count}"
        )
    _assert_close(result.raw_distance_m, 200.0, 0.2, "多段隔离原始距离")
    _assert_close(result.distance_m, 200.0, 0.2, "多段隔离清洗距离")
    if result.duration_s is None or result.retained_duration_s is None:
        raise AssertionError("时长不应为 None")
    _assert_close(result.duration_s, 100.0, 1e-6, "总时长应包含段间间隔")
    _assert_close(result.retained_duration_s, 40.0, 1e-6, "保留分段时长之和")
    if result.avg_pace_min_per_km is None or result.ref_pace_min_per_km is None:
        raise AssertionError("双口径配速不应为 None")
    if not result.avg_pace_min_per_km > result.ref_pace_min_per_km:
        raise AssertionError("含段间间隔的主平均配速应大于参考配速")
    report_text = format_analysis("multi.gpx", result)
    if "包含段间间隔" not in report_text:
        raise AssertionError("分析报告应注明包含段间间隔")


def selftest_invalid_coord_no_bridge() -> None:
    """A -> 无效坐标 -> C 必须断开，严禁跨点连接。"""
    t0 = datetime(2026, 5, 1, 8, 0, 0, tzinfo=timezone.utc)
    lat_a, lon_a = 31.2304, 121.4737
    lat_b, lon_b = _point_at_east_distance(lat_a, lon_a, 50.0)
    lat_c, lon_c = _point_at_east_distance(lat_b, lon_b, 200.0)
    lat_d, lon_d = _point_at_east_distance(lat_c, lon_c, 60.0)

    # 用例 1：A -> invalid -> C
    gpx1 = _make_gpx(
        [
            (lat_a, lon_a, t0, 10.0),
            (95.0, 200.0, t0 + timedelta(seconds=1), 10.0),
            (lat_c, lon_c, t0 + timedelta(seconds=2), 10.0),
        ]
    )
    res1 = analyze_gpx(gpx1)
    if res1.stats.invalid_coord_points != 1 or res1.stats.valid_coord_points != 2:
        raise AssertionError("无效坐标点数统计错误")
    if res1.segment_count != 0 or res1.raw_distance_m != 0.0 or res1.distance_m != 0.0:
        raise AssertionError(
            f"A->无效->C 严禁跨点连线，期望分段=0 距离=0，实际 {res1.segment_count}, {res1.distance_m}"
        )

    # 用例 2：A -> B -> invalid -> C -> D
    gpx2 = _make_gpx(
        [
            (lat_a, lon_a, t0, 10.0),
            (lat_b, lon_b, t0 + timedelta(seconds=10), 10.0),
            (float("nan"), 121.47, t0 + timedelta(seconds=15), 10.0),
            (lat_c, lon_c, t0 + timedelta(seconds=30), 10.0),
            (lat_d, lon_d, t0 + timedelta(seconds=40), 10.0),
        ]
    )
    res2 = analyze_gpx(gpx2)
    if res2.segment_count != 2 or len(res2.valid_segments) != 2:
        raise AssertionError(f"A->B->无效->C->D 应仅构成 2 个分段，实际 {res2.segment_count}")
    _assert_close(res2.distance_m, 110.0, 0.2, "断开后有效距离之和")


def selftest_jump_threshold_15mps() -> None:
    """跳点粗筛阈值 15.0 m/s (54.0 km/h) 边界及可配置性校验。"""
    t0 = datetime(2026, 5, 1, 8, 0, 0, tzinfo=timezone.utc)
    p0 = (31.2304, 121.4737)
    # 分段1：14.5 m/s * 10 s = 145 m（低于 15.0 m/s，保留）
    p1 = _point_at_east_distance(p0[0], p0[1], 145.0)
    # 分段2：15.5 m/s * 10 s = 155 m（高于 15.0 m/s，剔除）
    p2 = _point_at_east_distance(p1[0], p1[1], 155.0)

    gpx = _make_gpx(
        [
            (p0[0], p0[1], t0, 10.0),
            (p1[0], p1[1], t0 + timedelta(seconds=10), 10.0),
            (p2[0], p2[1], t0 + timedelta(seconds=20), 10.0),
        ]
    )
    res = analyze_gpx(gpx)
    if res.jump_segments != 1 or len(res.valid_segments) != 1:
        raise AssertionError(
            f"15 m/s 阈值判定错误: jump={res.jump_segments}, valid={len(res.valid_segments)}"
        )
    _assert_close(res.distance_m, 145.0, 0.2, "清洗后保留 14.5 m/s 分段")
    _assert_close(res.raw_distance_m, 300.0, 0.3, "原始距离含跳点")
    if not res.raw_max_segment_excluded or res.raw_max_segment_index != 2:
        raise AssertionError("原始最高分段速度应标注分段 #2 且已剔除")
    _assert_close(res.raw_max_segment_speed_kmh or 0.0, 15.5 * 3.6, 0.2, "原始最高速度")
    _assert_close(res.max_segment_speed_kmh or 0.0, 14.5 * 3.6, 0.2, "清洗后最高速度")

    if len(res.anomaly_audit) != 1:
        raise AssertionError("应记录 1 条跳点审计明细")
    audit_dict = res.anomaly_audit[0].to_dict()
    for key in (
        "segment_index",
        "trkseg_index",
        "start_time",
        "end_time",
        "dt",
        "distance",
        "speed",
        "reason",
    ):
        if key not in audit_dict:
            raise AssertionError(f"审计明细缺少字段: {key}")
    if audit_dict["reason"] != "gps_jump":
        raise AssertionError(f"审计原因错误: {audit_dict['reason']}")

    # 验证可配置阈值（如设为 12.0 m/s，则两段均被剔除）
    res_strict = analyze_gpx(gpx, jump_speed_mps=12.0)
    if res_strict.jump_segments != 2 or res_strict.distance_m != 0.0:
        raise AssertionError("自定义 jump_speed_mps=12.0 未生效")


def selftest_consecutive_anomaly_warning() -> None:
    """同一 trkseg 内连续 >=3 个异常分段输出低可信警告；跨段或隔断不误报。"""
    t0 = datetime(2026, 5, 1, 8, 0, 0, tzinfo=timezone.utc)
    p0 = (31.2304, 121.4737)
    p1 = _point_at_east_distance(p0[0], p0[1], 100.0)
    p2 = _point_at_east_distance(p1[0], p1[1], 100.0)
    p3 = _point_at_east_distance(p2[0], p2[1], 100.0)
    p4 = _point_at_east_distance(p3[0], p3[1], 100.0)

    # 同一 trkseg 内连续 3 个异常分段（3 个 1s 100m 跳点）
    gpx_bad = _make_gpx(
        [
            (p0[0], p0[1], t0, 10.0),
            (p1[0], p1[1], t0 + timedelta(seconds=1), 10.0),
            (p2[0], p2[1], t0 + timedelta(seconds=2), 10.0),
            (p3[0], p3[1], t0 + timedelta(seconds=3), 10.0),
        ]
    )
    res_bad = analyze_gpx(gpx_bad)
    if not res_bad.low_confidence_trksegs or not any(
        "低可信警告" in w for w in res_bad.warnings
    ):
        raise AssertionError("连续 >=3 个异常分段应输出低可信警告")

    # 两个 trkseg 各 2 个异常分段（总计 4 个但不连续），不应误报低可信警告
    gpx_split = _make_multi_trkseg_gpx(
        [
            [
                (p0[0], p0[1], t0, 10.0),
                (p1[0], p1[1], t0 + timedelta(seconds=1), 10.0),
                (p2[0], p2[1], t0 + timedelta(seconds=2), 10.0),
            ],
            [
                (p2[0], p2[1], t0 + timedelta(seconds=20), 10.0),
                (p3[0], p3[1], t0 + timedelta(seconds=21), 10.0),
                (p4[0], p4[1], t0 + timedelta(seconds=22), 10.0),
            ],
        ]
    )
    res_split = analyze_gpx(gpx_split)
    if res_split.low_confidence_trksegs or any(
        "低可信警告" in w for w in res_split.warnings
    ):
        raise AssertionError("跨 trkseg 各 2 个异常不应误报低可信警告")


def selftest_time_degradation() -> None:
    """完全无时间保留距离且时间指标 N/A；部分时间缺失给出警告不中断。"""
    p0 = (31.2304, 121.4737)
    p1 = _point_at_east_distance(p0[0], p0[1], 120.0)
    p2 = _point_at_east_distance(p1[0], p1[1], 80.0)

    # 1. 完全无时间
    gpx_untimed = _make_gpx(
        [
            (p0[0], p0[1], None, 10.0),
            (p1[0], p1[1], None, 10.5),
            (p2[0], p2[1], None, 11.0),
        ]
    )
    res_untimed = analyze_gpx(gpx_untimed)
    _assert_close(res_untimed.distance_m, 200.0, 0.2, "无时间应保留距离分析")
    if (
        res_untimed.duration_s is not None
        or res_untimed.avg_speed_kmh is not None
        or res_untimed.avg_pace_min_per_km is not None
        or res_untimed.ref_pace_min_per_km is not None
        or res_untimed.max_segment_speed_kmh is not None
    ):
        raise AssertionError("无时间 GPX 的时间/速度/配速指标应为 None")
    text = format_analysis("untimed.gpx", res_untimed)
    if "N/A" not in text:
        raise AssertionError("无时间报告应显示 N/A")
    with tempfile.TemporaryDirectory() as tmp:
        png = plot_track_analysis(res_untimed, Path(tmp) / "charts")
        jp, cp = export_report(Path("untimed.gpx"), res_untimed, Path(tmp) / "reports")
        if not png.exists() or not jp.exists() or not cp.exists():
            raise AssertionError("无时间轨迹绘图或导出失败")

    # 2. 部分时间缺失
    t0 = datetime(2026, 5, 1, 8, 0, 0, tzinfo=timezone.utc)
    gpx_partial = _make_gpx(
        [
            (p0[0], p0[1], t0, 10.0),
            (p1[0], p1[1], None, 10.5),
            (p2[0], p2[1], t0 + timedelta(seconds=40), 11.0),
        ]
    )
    res_partial = analyze_gpx(gpx_partial)
    if res_partial.stats.missing_time_points != 1 or res_partial.missing_time_segments != 2:
        raise AssertionError("部分缺失时间统计错误")
    _assert_close(res_partial.duration_s or 0.0, 40.0, 1e-6, "部分缺失时间总时长")
    if not any("缺少时间戳" in w for w in res_partial.warnings):
        raise AssertionError("缺少部分缺失时间警告")


def selftest_dual_metric_consistency() -> None:
    """双口径一致性与 JSON 审计输出校验。"""
    t0 = datetime(2026, 5, 1, 8, 0, 0, tzinfo=timezone.utc)
    p0 = (31.2304, 121.4737)
    # trkseg 1: 正常段 100m / 25s (4 m/s = 14.4 km/h) + 跳点段 200m / 1s (200 m/s)
    p1 = _point_at_east_distance(p0[0], p0[1], 100.0)
    p2 = _point_at_east_distance(p1[0], p1[1], 200.0)
    # trkseg 2: 正常段 100m / 25s，距 t0+26s 有 49s 段间暂停（总时长 100s）
    p3 = _point_at_east_distance(p2[0], p2[1], 300.0)
    p4 = _point_at_east_distance(p3[0], p3[1], 100.0)

    gpx = _make_multi_trkseg_gpx(
        [
            [
                (p0[0], p0[1], t0, 10.0),
                (p1[0], p1[1], t0 + timedelta(seconds=25), 10.0),
                (p2[0], p2[1], t0 + timedelta(seconds=26), 10.0),
            ],
            [
                (p3[0], p3[1], t0 + timedelta(seconds=75), 10.0),
                (p4[0], p4[1], t0 + timedelta(seconds=100), 10.0),
            ],
        ]
    )
    res = analyze_gpx(gpx)
    _assert_close(res.raw_distance_m, 400.0, 0.3, "原始总距离")
    _assert_close(res.distance_m, 200.0, 0.2, "清洗后总距离")
    _assert_close(
        res.raw_distance_m,
        res.distance_m + res.excluded_distance_m,
        1e-6,
        "原始距离=清洗距离+剔除距离",
    )
    # 主平均配速 = (100/60) / 0.2 = 8.333 min/km；参考配速 = (50/60) / 0.2 = 4.167 min/km
    _assert_close(res.avg_pace_min_per_km or 0.0, 100.0 / 60.0 / 0.2, 0.02, "主平均配速")
    _assert_close(res.ref_pace_min_per_km or 0.0, 50.0 / 60.0 / 0.2, 0.02, "参考配速")

    with tempfile.TemporaryDirectory() as tmp:
        jp, _ = export_report(Path("dual.gpx"), res, Path(tmp))
        payload = json.loads(jp.read_text(encoding="utf-8"))
        s = payload["summary"]
        _assert_close(s["raw_distance_m"], res.raw_distance_m, 0.01, "JSON 原始距离")
        _assert_close(s["cleaned_distance_m"], res.distance_m, 0.01, "JSON 清洗距离")
        _assert_close(s["avg_pace_min_per_km"], res.avg_pace_min_per_km or 0.0, 0.01, "JSON 主配速")
        _assert_close(s["ref_pace_min_per_km"], res.ref_pace_min_per_km or 0.0, 0.01, "JSON 参考配速")
        if s["raw_max_segment_excluded"] is not True:
            raise AssertionError("JSON 原始最高速应标记为已剔除")
        if len(payload["anomaly_audit"]) != 1:
            raise AssertionError("JSON anomaly_audit 记录数错误")


def selftest_ou_synthetic_generation() -> None:
    """OU 随机过程合成轨迹：可复现性、里程配速精度、毫秒抖动、法向偏移与图表对照。"""
    with tempfile.TemporaryDirectory() as tmp:
        out_reports = Path(tmp) / "reports"
        out_charts = Path(tmp) / "charts"
        r1 = generate_ou_synthetic_gpx(
            target_distance_km=2.0,
            base_pace_min_per_km=5.20,
            seed=12345,
            output_dir=out_reports,
            path=out_reports / "synthetic_ou_test1.gpx",
        )
        r2 = generate_ou_synthetic_gpx(
            target_distance_km=2.0,
            base_pace_min_per_km=5.20,
            seed=12345,
            output_dir=out_reports,
            path=out_reports / "synthetic_ou_test2.gpx",
        )
        if r1.path.read_text(encoding="utf-8") != r2.path.read_text(encoding="utf-8"):
            raise AssertionError("相同随机种子应生成完全一致的 OU 合成轨迹")

        gpx = load_gpx_file(r1.path)
        blob = r1.path.read_text(encoding="utf-8")
        for marker in ("SYNTHETIC", "合成数据", "OU"):
            if marker not in blob:
                raise AssertionError(f"OU GPX 缺少标记: {marker}")

        res = analyze_gpx(gpx)
        if not res.is_ou_synthetic:
            raise AssertionError("未能识别 OU 合成轨迹标记")
        if res.jump_segments != 0 or res.non_positive_interval_segments != 0:
            raise AssertionError("OU 合成轨迹不应产生跳点或异常时间间隔")
        _assert_close(res.distance_km, 2.0, 0.02, "OU 目标里程")
        if not (4.4 <= (res.avg_pace_min_per_km or 0.0) <= 6.2):
            raise AssertionError(f"OU 实际配速偏离过大: {res.avg_pace_min_per_km}")

        # 校验存在毫秒级时间抖动与米级横向偏移
        pts = res.points
        dts = [
            round((b.time - a.time).total_seconds(), 3)
            for a, b in zip(pts, pts[1:-1])
            if a.time and b.time
        ]
        if not any(abs(dt - round(dt)) > 1e-4 for dt in dts):
            raise AssertionError("OU 轨迹缺少毫秒级时间抖动")
        if r1.max_lateral_offset_m <= 0.1:
            raise AssertionError("OU 轨迹缺少法向米级横向偏移")

        png = plot_track_analysis(res, out_charts)
        w, h = _png_size(png)
        if w < 1200 or h < 500:
            raise AssertionError(f"OU 合成图表尺寸异常: {w}x{h}")


def _png_size(path: Path) -> tuple[int, int]:
    """读取 PNG IHDR 宽高，同时校验 PNG 文件头。"""
    data = path.read_bytes()
    if len(data) < 24 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AssertionError(f"不是有效的 PNG 文件: {path}")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    return width, height


def selftest_p1_plot_generation() -> None:
    """菜单 3：PNG 组合图存在且非空，IHDR 尺寸有效。"""
    with tempfile.TemporaryDirectory() as tmp:
        gpx_path = Path(tmp) / "example.gpx"
        generate_synthetic_gpx(gpx_path)
        result = analyze_gpx(load_gpx_file(gpx_path))
        png_path = plot_track_analysis(result, Path(tmp) / "charts")

        if not png_path.exists() or png_path.stat().st_size <= 0:
            raise AssertionError("PNG 未生成或内容为空")
        if not png_path.name.startswith("track_analysis_") or png_path.suffix != ".png":
            raise AssertionError(f"PNG 文件名不符合规范: {png_path.name}")
        width, height = _png_size(png_path)
        if width < 1200 or height < 500:
            raise AssertionError(f"PNG 尺寸异常: {width}x{height}")


def selftest_p1_export() -> None:
    """菜单 5：JSON 可解析且含双口径指标与审计字段，CSV 带 BOM 与正确行数。"""
    with tempfile.TemporaryDirectory() as tmp:
        gpx_path = Path(tmp) / "example.gpx"
        generate_synthetic_gpx(gpx_path)
        result = analyze_gpx(load_gpx_file(gpx_path))
        json_path, csv_path = export_report(gpx_path, result, Path(tmp) / "reports")

        for file_path in (json_path, csv_path):
            if not file_path.exists() or file_path.stat().st_size <= 0:
                raise AssertionError(f"{file_path.name} 未生成或内容为空")
        if not json_path.name.startswith("report_") or not csv_path.name.startswith(
            "segments_"
        ):
            raise AssertionError("导出文件名不符合规范")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        summary = payload.get("summary", {})
        if summary.get("valid_segment_count") != len(result.valid_segments):
            raise AssertionError("JSON 有效分段数与分析结果不一致")
        _assert_close(summary["distance_km"], 1.2, 1e-4, "JSON 总距离")
        _assert_close(summary["avg_speed_kmh"], 12.0, 1e-3, "JSON 平均速度")
        if "anomaly_audit" not in payload or not payload.get("methodology"):
            raise AssertionError("JSON 缺少 anomaly_audit 或计算口径说明")

        raw = csv_path.read_bytes()
        if not raw.startswith(b"\xef\xbb\xbf"):
            raise AssertionError("CSV 缺少 UTF-8 BOM")
        rows = list(csv.reader(raw.decode("utf-8-sig").splitlines()))
        if rows[0] != CSV_HEADER:
            raise AssertionError(f"CSV 表头错误: {rows[0]}")
        expected_rows = len(result.valid_segments)
        if expected_rows != 720:
            raise AssertionError(f"样例有效分段数异常: {expected_rows}")
        if len(rows) - 1 != expected_rows:
            raise AssertionError(f"CSV 行数错误: {len(rows) - 1} != {expected_rows}")
        if rows[1][0] != "1" or rows[-1][0] != str(expected_rows):
            raise AssertionError("CSV 序号列不连续")
        _assert_close(float(rows[-1][5]), result.distance_km, 1e-6, "CSV 累计距离")


def selftest_p1_export_empty() -> None:
    """空数据导出：JSON 指标为 null、CSV 仅表头，不崩溃。"""
    result = analyze_gpx(gpxpy.gpx.GPX())
    with tempfile.TemporaryDirectory() as tmp:
        json_path, csv_path = export_report(Path("empty.gpx"), result, Path(tmp))
        if json_path.stat().st_size <= 0 or csv_path.stat().st_size <= 0:
            raise AssertionError("空数据导出文件为空")
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        if payload["summary"]["avg_speed_kmh"] is not None:
            raise AssertionError("空数据平均速度应为 null")
        if payload["anomaly_audit"] != []:
            raise AssertionError("空数据 anomaly_audit 应为空列表")
        rows = list(csv.reader(csv_path.read_text(encoding="utf-8-sig").splitlines()))
        if rows != [CSV_HEADER]:
            raise AssertionError(f"空数据 CSV 应仅含表头: {rows}")


def run_self_tests() -> int:
    """运行全部自测并输出 PASS/FAIL 汇总。"""
    tests: list[tuple[str, Callable[[], None]]] = [
        ("Haversine 距离计算", selftest_haversine),
        ("平均配速与速度及零值保护", selftest_pace_and_speed),
        ("异常时间间隔处理", selftest_abnormal_interval),
        ("400m 椭圆尺寸校准", selftest_loop_calibration),
        ("合成 GPX 生成与元数据", selftest_gpx_generation),
        ("合成轨迹分析精度", selftest_analysis_accuracy),
        ("空文件与损坏文件", selftest_empty_and_corrupt),
        ("时间差<=0 容错", selftest_non_positive_segments),
        ("无轨迹点容错", selftest_no_points),
        ("多 trkseg 严格隔离与段间间隔", selftest_multi_trkseg_isolation),
        ("A->无效坐标->C 不跨连", selftest_invalid_coord_no_bridge),
        ("15 m/s (54 km/h) 跳点阈值与审计", selftest_jump_threshold_15mps),
        ("连续 >=3 异常低可信警告", selftest_consecutive_anomaly_warning),
        ("无时间与部分缺时间降级", selftest_time_degradation),
        ("双口径一致性与 JSON 审计", selftest_dual_metric_consistency),
        ("OU 随机过程合成轨迹校验", selftest_ou_synthetic_generation),
        ("PNG 轨迹速度配速图生成", selftest_p1_plot_generation),
        ("JSON/CSV 报告导出", selftest_p1_export),
        ("空数据导出容错", selftest_p1_export_empty),
    ]

    passed = 0
    failed = 0
    print("MotionLab 自测开始")
    print(
        f"环境: Python {sys.version.split()[0]}, gpxpy {gpxpy.__version__}, "
        f"matplotlib {matplotlib.__version__}"
    )
    print("=" * 56)
    for name, test in tests:
        try:
            test()
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"[PASS] {name}")
    print("=" * 56)
    print(f"自测结果: {passed} 通过, {failed} 失败, 共 {len(tests)} 项")
    return 0 if failed == 0 else 1


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        if args in (["--self-test"], ["--selftest"]):
            return run_self_tests()
        print("用法: python MotionLab.py [--self-test]")
        return 2
    run_menu()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
