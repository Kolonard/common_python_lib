import math
import os

_ENABLED = os.environ.get("SIM_RERUN", "0") == "1"
_initialized = False
_timeline_name: str = "step"
_logged_paths: set[str] = set()
_styled_paths: set[str] = set()
_trajectories: dict[str, list[list[float]]] = {}
_traj_counters: dict[str, int] = {}
_ref_lat0 = None
_ref_lon0 = None

_TRAJ_LOG_EVERY = 5

_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)


def _wgs84_to_local_meters(
    lat_rad: float, lon_rad: float,
    lat0_rad: float, lon0_rad: float,
) -> tuple[float, float]:
    sin_lat0 = math.sin(lat0_rad)
    m = _A * (1 - _E2) / (1 - _E2 * sin_lat0 ** 2) ** 1.5
    n = _A / math.sqrt(1 - _E2 * sin_lat0 ** 2)
    north_m = (lat_rad - lat0_rad) * m
    east_m = (lon_rad - lon0_rad) * n * math.cos(lat0_rad)
    return east_m, north_m


def init(
    app_id: str = "sim_debug",
    spawn: bool = True,
    timeline: str = "step",
    grpc_path: str = "rerun+http://127.0.0.1:9876/proxy",
) -> None:
    global _initialized, _timeline_name
    if not _ENABLED or _initialized:
        return
    import rerun as rr

    rr.init(app_id, spawn=spawn)
    if not spawn:
        rr.connect_grpc(grpc_path)

    _timeline_name = timeline
    _initialized = True
    reset_trajectory()


def set_time(step: int) -> None:
    if not _ENABLED:
        return
    import rerun as rr
    rr.set_time(_timeline_name, sequence=step)


def log(entity_path: str, value) -> None:
    if not _ENABLED:
        return
    import rerun as rr
    import rerun.components as rrc

    if entity_path not in _styled_paths:
        rr.log(
            entity_path,
            rr.SeriesLines(aggregation_policy=rrc.AggregationPolicy.Off),
            static=True,
        )
        _styled_paths.add(entity_path)

    _logged_paths.add(entity_path)
    rr.log(entity_path, rr.Scalars(value))


def log_diff(
    entity_path: str,
    reference,
    value_1,
    name_1: str,
    value_2=None,
    name_2: str | None = None,
) -> None:
    log(entity_path + name_1, value_1 - reference)
    if value_2 is not None and name_2 is not None:
        log(entity_path + name_2, value_2 - reference)


def log_trajectory(*tracks: tuple[str, float, float]) -> None:
    """Траектория в географических координатах (lat/lon в радианах)."""
    global _ref_lat0, _ref_lon0
    if not _ENABLED:
        return
    import rerun as rr

    for entity_path, lat_rad, lon_rad in tracks:
        if _ref_lat0 is None:
            _ref_lat0, _ref_lon0 = lat_rad, lon_rad

        east_m, north_m = _wgs84_to_local_meters(lat_rad, lon_rad, _ref_lat0, _ref_lon0)

        history = _trajectories.setdefault(entity_path, [])
        history.append([-north_m, -east_m])
        _traj_counters[entity_path] = _traj_counters.get(entity_path, 0) + 1

        if _traj_counters[entity_path] % _TRAJ_LOG_EVERY == 0:
            rr.log(f"map/{entity_path}", rr.LineStrips2D([history]))


def log_start_frame(*tracks: tuple[str, float, float]) -> None:
    """Траектория в прямоугольной стартовой СК (x, y в метрах)."""
    if not _ENABLED:
        return
    import rerun as rr

    for entity_path, x, y in tracks:
        history = _trajectories.setdefault(entity_path, [])
        history.append([float(x), float(y)])
        _traj_counters[entity_path] = _traj_counters.get(entity_path, 0) + 1

        if _traj_counters[entity_path] % _TRAJ_LOG_EVERY == 0:
            rr.log(f"map/{entity_path}", rr.LineStrips2D([history]))


def reset_trajectory() -> None:
    global _ref_lat0, _ref_lon0
    _ref_lat0 = None
    _ref_lon0 = None
    _trajectories.clear()
    _traj_counters.clear()


def refresh_layout(columns: int = 2) -> None:
    if not _ENABLED or not _logged_paths:
        return
    import rerun as rr
    import rerun.blueprint as rrb

    groups = sorted({"/".join(p.split("/")[:2]) for p in _logged_paths})
    views = [
        rrb.TimeSeriesView(
            origin=f"/{g}",
            name=g,
            axis_x=rrb.TimeAxis(
                view_range=rr.TimeRange(
                    start=rrb.TimeRangeBoundary.infinite(),
                    end=rrb.TimeRangeBoundary.infinite(),
                ),
            ),
            plot_legend=rrb.PlotLegend(visible=True),
        )
        for g in groups
    ]
    if _trajectories:
        views.append(rrb.Spatial2DView(origin="/map", name="Lat vs Lon trajectory"))
    rr.send_blueprint(rrb.Blueprint(rrb.Grid(*views, grid_columns=columns)))


def shutdown(wait_seconds: float = 0.1, columns: int = 2) -> None:
    if not _ENABLED:
        return
    import time
    time.sleep(wait_seconds)
    refresh_layout(columns=columns)


if __name__ == "__main__":
    import time

    # Условие включения.
    _ENABLED = True

    init(app_id="rerun_wraper_demo", spawn=True, timeline="step")

    N = 60
    for step in range(N):
        set_time(step)

        t = step / N * 2 * math.pi

        # --- log: произвольный скаляр ----------------------------------
        log("signals/sin", math.sin(t))
        log("signals/cos", math.cos(t))

        # --- log_diff: отклонение двух оценок от эталона ---------------
        reference = math.sin(t)
        log_diff(
            "nav/angle",
            reference,
            reference + 0.05 * math.sin(3 * t),   # оценка 1
            "/est1",
            reference - 0.03 * math.cos(5 * t),   # оценка 2
            "/est2",
        )

        # --- log_trajectory: точки по кругу (в радианах) -----------
        lat_center = math.radians(55.75)
        lon_center = math.radians(37.62)
        r_deg = 0.01
        lat = lat_center + math.radians(r_deg * math.sin(t))
        lon = lon_center + math.radians(r_deg * math.cos(t))
        log_trajectory(("circle_geo", lat, lon))

        # --- log_start_frame: траектория в метрах (x/y) ----------------
        r_m = 100.0
        log_start_frame(("circle_xy", r_m * math.sin(t), r_m * math.cos(t)))

        if step == 2:
            refresh_layout()

        time.sleep(0.1)

    shutdown(wait_seconds=0.5, columns=2)
