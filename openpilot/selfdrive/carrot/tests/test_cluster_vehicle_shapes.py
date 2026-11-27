"""Vehicle shape selection: mode 0 is today's rendering, mode 1 draws generic car models."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "cluster"
sys.path.insert(0, str(CLUSTER))

from cluster_config import normalize_cluster_vehicle_model_mode
from cluster_live import standby_state
from cluster_renderer import CAR_MODEL_PATH, ClusterUiRenderer
from cluster_vehicle_models import (
  CAR_MODEL_LIMIT, VEHICLE_SHAPE_BOX, VEHICLE_SHAPE_CAR_MODEL, VEHICLE_SHAPE_MARKER, VEHICLE_SHAPE_MODEL,
  ego_model_name, other_vehicle_model_name, plan_vehicle_shapes, vehicle_shape,
)

SOURCES = ("", "radarState", "radarState+radar:R1", "radarPoint", "cornerRadar", "liveTracks", "carState",
           "modelV2.leadsV3", "route", "cutinReplay")


def old_predicate(source, primary, cut_in, has_model):
  source_marker = source.startswith("modelV2") or source in ("radarState", "radarPoint", "cornerRadar")
  use_model = has_model and not source_marker and (not source or primary or cut_in)
  if use_model:
    return VEHICLE_SHAPE_MODEL
  if source and (source_marker or (not primary and not cut_in)):
    return VEHICLE_SHAPE_MARKER
  return VEHICLE_SHAPE_BOX


def vehicle(source="radarState", primary=False, cut_in=False, longitudinal_m=None, y=0.0):
  return SimpleNamespace(source=source, primary=primary, cut_in=cut_in, longitudinal_m=longitudinal_m,
                         center=SimpleNamespace(y=y))


@pytest.mark.parametrize("source,primary,cut_in,has_model", list(product(SOURCES, (False, True), (False, True), (False, True))))
def test_mode_zero_matches_legacy_predicate(source, primary, cut_in, has_model):
  assert vehicle_shape(source, primary, cut_in, 0, has_model) == old_predicate(source, primary, cut_in, has_model)


@pytest.mark.parametrize("source,primary,cut_in", list(product(SOURCES, (False, True), (False, True))))
def test_mode_one_uses_car_model_except_ego(source, primary, cut_in):
  expected = old_predicate(source, primary, cut_in, True) if not source else VEHICLE_SHAPE_CAR_MODEL
  assert vehicle_shape(source, primary, cut_in, 1) == expected


@pytest.mark.parametrize("mode", [2, -1, 99])
def test_unknown_mode_behaves_like_mode_zero(mode):
  for source, primary, cut_in in product(SOURCES, (False, True), (False, True)):
    assert vehicle_shape(source, primary, cut_in, mode) == vehicle_shape(source, primary, cut_in, 0)


def test_cap_keeps_primary_and_cut_in_and_demotes_farthest():
  vehicles = [vehicle("liveTracks", longitudinal_m=float(d)) for d in (50, 40, 30, 20, 10, 60)]
  vehicles += [vehicle("radarState", primary=True, longitudinal_m=200.0),
               vehicle("radarState", cut_in=True, longitudinal_m=150.0),
               vehicle("cornerRadar", longitudinal_m=90.0)]
  shapes = plan_vehicle_shapes(vehicles, 1)
  assert len(shapes) == 9
  assert shapes.count(VEHICLE_SHAPE_CAR_MODEL) == CAR_MODEL_LIMIT == 6
  assert shapes[6] == VEHICLE_SHAPE_CAR_MODEL and shapes[7] == VEHICLE_SHAPE_CAR_MODEL
  # farthest non-primary vehicles (90 m, 60 m, 50 m) fall back to the mode 0 shape
  assert shapes[8] == shapes[0] == shapes[5] == VEHICLE_SHAPE_MARKER
  assert shapes[1:5] == (VEHICLE_SHAPE_CAR_MODEL,) * 4


def test_cap_falls_back_to_center_y_without_longitudinal():
  vehicles = [vehicle("liveTracks", y=float(i)) for i in range(8)]
  shapes = plan_vehicle_shapes(vehicles, 1, limit=3)
  assert shapes[:3] == (VEHICLE_SHAPE_CAR_MODEL,) * 3
  assert shapes[3:] == (VEHICLE_SHAPE_MARKER,) * 5


def test_cap_ranks_rear_tracks_by_distance_not_sign():
  vehicles = [vehicle("cornerRadar", longitudinal_m=-40.0), vehicle("cornerRadar", longitudinal_m=-5.0),
              vehicle("liveTracks", longitudinal_m=5.0), vehicle("liveTracks", longitudinal_m=30.0)]
  shapes = plan_vehicle_shapes(vehicles, 1, limit=2)
  assert shapes == (VEHICLE_SHAPE_MARKER, VEHICLE_SHAPE_CAR_MODEL, VEHICLE_SHAPE_CAR_MODEL, VEHICLE_SHAPE_MARKER)


def test_ego_never_counts_against_cap():
  vehicles = [vehicle("")] + [vehicle("liveTracks", longitudinal_m=float(i)) for i in range(6)]
  shapes = plan_vehicle_shapes(vehicles, 1)
  assert shapes[0] == VEHICLE_SHAPE_MODEL
  assert shapes[1:] == (VEHICLE_SHAPE_CAR_MODEL,) * 6


def test_model_names():
  assert ego_model_name("HYUNDAI_IONIQ_9") == "ev9"
  assert ego_model_name("SOMETHING_NEW") == "ev6"
  assert other_vehicle_model_name() == "generic_car"
  assert other_vehicle_model_name("truck") == "generic_car"
  assert CAR_MODEL_PATH.name == "generic_car_cluster.obj"
  assert CAR_MODEL_PATH.is_file()


@pytest.mark.parametrize("value,expected", [(0, 0), (1, 1), ("1", 1), (b"1", 1), ("garbage", 0), (None, 0), (2, 0)])
def test_normalize_vehicle_model_mode(value, expected):
  assert normalize_cluster_vehicle_model_mode(value) == expected


def make_renderer(monkeypatch, legacy_model=None):
  renderer = object.__new__(ClusterUiRenderer)
  renderer._vehicle_model = legacy_model
  calls = []
  monkeypatch.setattr(renderer, "_draw_vehicle", lambda v: calls.append(("legacy", v)))
  monkeypatch.setattr(renderer, "_draw_vehicle_car_model", lambda v, *_: calls.append(("car", v)))
  return renderer, calls


def test_dispatch_mode_zero_never_uses_car_model(monkeypatch):
  renderer, calls = make_renderer(monkeypatch)
  vehicles = [vehicle("radarState", primary=True), vehicle("liveTracks"), vehicle("")]
  renderer._draw_scene_vehicles(vehicles, 0)
  assert [kind for kind, _ in calls] == ["legacy"] * 3


def test_dispatch_mode_one_uses_car_model_for_radar_sources(monkeypatch):
  renderer, calls = make_renderer(monkeypatch, legacy_model=object())
  vehicles = [vehicle("radarState", primary=True), vehicle("cornerRadar"), vehicle("")]
  renderer._draw_scene_vehicles(vehicles, 1)
  assert [kind for kind, _ in calls] == ["car", "car", "legacy"]
  assert [v for _, v in calls] == vehicles


@pytest.mark.parametrize("mode,loads", [(0, 0), (1, 1), (7, 0)])
def test_prepare_loads_car_assets_only_when_enabled(monkeypatch, mode, loads):
  renderer = object.__new__(ClusterUiRenderer)
  loaded = []
  monkeypatch.setattr(renderer, "_load_car_model_assets", lambda: loaded.append(1))
  monkeypatch.setattr(renderer, "_ev6_park_screen_active", lambda state: False)
  monkeypatch.setattr(renderer, "_ev6_reverse_screen_active", lambda state: False)
  monkeypatch.setattr(renderer, "_effective_screen_mode", lambda state: -1)
  renderer._trip_report_cache_visible = True
  renderer._prepare_trip_report_cache(replace(standby_state(), vehicle_model_mode=mode))
  assert len(loaded) == loads


def car_box(**changes):
  from cluster_scene import Vec3, VehicleBox
  grey = (70, 78, 88, 255)
  box = VehicleBox(center=Vec3(0.0, 30.0, 0.7), right_x=1.0, right_y=0.0, forward_x=0.0, forward_y=1.0,
                   width_m=1.8, length_m=4.5, height_m=1.4, body_color=grey, side_color=grey, rear_color=grey,
                   top_highlight=grey, outline_color=grey, source="radarState")
  return replace(box, **changes)


@pytest.mark.parametrize("changes,source_colors,paint,tint", [
  ({"cut_in": True, "primary": True}, False, "cutin", "white"),
  ({"body_color": (222, 72, 64, 255)}, False, "red", "white"),
  ({"body_color": (244, 172, 54, 255)}, False, "amber", "white"),
  ({"primary": True}, False, None, "white"),
  ({"confidence": 0.3}, False, None, "ghost"),
  ({"body_color": (20, 188, 104, 255)}, True, "body", "white"),
  ({"cut_in": True, "body_color": (20, 188, 104, 255)}, True, "cutin", "white"),
  ({"primary": True, "body_color": (20, 188, 104, 255)}, True, None, "white"),
])
def test_car_model_keeps_warning_colours(monkeypatch, changes, source_colors, paint, tint):
  import cluster_renderer as module

  expected_paint = {"cutin": module.VEHICLE_CUTIN_TINT, "red": module.RED, "amber": module.AMBER,
                    "body": (20, 188, 104)}.get(paint)
  expected_tint = module.CLEAN_GHOST_TINT if tint == "ghost" else module.WHITE
  renderer = object.__new__(ClusterUiRenderer)
  renderer._car_model = object()
  renderer._car_model_paint = ("shader", 6)
  uniforms, draws = [], []
  monkeypatch.setattr(renderer, "_draw_vehicle_shadow", lambda v: None)
  monkeypatch.setattr(module.rl, "set_shader_value", lambda shader, loc, value, kind: uniforms.append(list(value)))
  monkeypatch.setattr(module.rl, "draw_model_ex", lambda model, pos, axis, yaw, scale, color: draws.append(color))
  monkeypatch.setattr(module.rl, "rl_disable_backface_culling", lambda: None)
  monkeypatch.setattr(module.rl, "rl_enable_backface_culling", lambda: None)
  renderer._draw_vehicle_car_model(car_box(**changes), source_colors)
  if expected_paint is None:
    assert uniforms == [[0.0, 0.0, 0.0, 0.0]]
  else:
    assert uniforms == [pytest.approx([c / 255.0 for c in expected_paint[:3]] + [1.0])]
  assert len(draws) == 1
  assert (draws[0].r, draws[0].g, draws[0].b) == tuple(expected_tint[:3])
