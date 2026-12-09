"""Tests for pure OMPL DiversePRM on OmplVampPlanner and MotionPlanner."""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("autolife_planning._ompl_vamp")
ca = pytest.importorskip("casadi")


@pytest.fixture(scope="module", autouse=True)
def _isolated_constraint_cache(tmp_path_factory):
    cache = tmp_path_factory.mktemp("diverse_prm_cache")
    old = os.environ.get("AUTOLIFE_CASADI_CACHE_DIR")
    os.environ["AUTOLIFE_CASADI_CACHE_DIR"] = str(cache)
    yield
    if old is None:
        os.environ.pop("AUTOLIFE_CASADI_CACHE_DIR", None)
    else:
        os.environ["AUTOLIFE_CASADI_CACHE_DIR"] = old


def _box_distance_grid(shape=(60, 40, 25), spacing=0.1, obstacle_slices=()):
    """Simple signed distance grid (positive free, negative obstacle) on a regular lattice."""
    from scipy.ndimage import distance_transform_edt

    occ = np.zeros(shape, dtype=bool)
    occ[0, :, :] = occ[-1, :, :] = True
    occ[:, 0, :] = occ[:, -1, :] = True
    occ[:, :, -1] = True
    for sl in obstacle_slices:
        occ[sl] = True
    free_dist = distance_transform_edt(~occ) * spacing
    in_dist = distance_transform_edt(occ) * spacing
    sdf = np.where(occ, -in_dist, free_dist).astype(np.float32)
    return sdf


def test_ompl_vamp_exposes_only_unified_interface():
    """DiversePRM adds no separate planner, config, result, or mimic classes."""
    from autolife_planning import _ompl_vamp

    assert hasattr(_ompl_vamp.OmplVampPlanner, "plan_diverse")
    for removed in (
        "DiversePrmPlanner",
        "DiversePrmConfig",
        "DiversePlanResult",
        "MimicRule",
    ):
        assert not hasattr(_ompl_vamp, removed)


def test_diverse_prm_single_and_multi_homotopy_via_motion_planner():
    """plan_diverse returns 1 path in open space and >=2 distinct paths around a central pillar."""
    from autolife_planning.autolife import HOME_JOINTS
    from autolife_planning.planning import create_planner
    from autolife_planning.types import PlannerConfig

    cfg = PlannerConfig(
        planner_name="diverse_prm",
        time_limit=4.0,
        joint_limits={
            "Joint_Virtual_X": (0.4, 5.5),
            "Joint_Virtual_Y": (0.4, 3.5),
            "Joint_Virtual_Theta": (-np.pi, np.pi),
        },
    )
    planner = create_planner("autolife_base", config=cfg, base_config=HOME_JOINTS)
    start = np.array([1.0, 2.0, 0.0], dtype=np.float64)
    goal = np.array([4.8, 2.0, 0.0], dtype=np.float64)

    # Open room -> single homotopy class, and standard plan(planner_name="diverse_prm") works.
    sdf_open = _box_distance_grid()
    planner.set_distance_grid(sdf_open, np.zeros(3), 0.1, without_floor=sdf_open)
    single = planner.plan(start, goal)
    assert single.success and single.path is not None
    open_paths = planner.plan_diverse(start, goal, max_paths=4)
    assert len(open_paths) == 1

    # Central pillar -> persistent roadmap revalidates and finds both sides (y > 2 and y < 2).
    sdf_pillar = _box_distance_grid(
        obstacle_slices=((slice(26, 33), slice(16, 24), slice(0, 24)),)
    )
    planner.set_distance_grid(sdf_pillar, np.zeros(3), 0.1, without_floor=sdf_pillar)
    pillar_paths = planner.plan_diverse(start, goal, max_paths=4)
    assert len(pillar_paths) >= 2
    mid_ys = [float(np.mean(r.path[:, 1])) for r in pillar_paths]
    assert min(mid_ys) < 1.9 and max(mid_ys) > 2.1
    for r in pillar_paths:
        assert r.success and r.path is not None
        np.testing.assert_allclose(r.path[0], start, atol=1e-6)
        np.testing.assert_allclose(r.path[-1], goal, atol=1e-6)
        assert all(planner.validate(q) for q in r.path)


def test_diverse_prm_with_compiled_constraints():
    """DiversePRM reuses CompiledConstraint + ProjectedStateSpace for arbitrary constraints."""
    from autolife_planning.autolife import HOME_JOINTS
    from autolife_planning.planning import Constraint, SymbolicContext, create_planner
    from autolife_planning.types import PlannerConfig

    # Base + torso + right arm with a linear joint constraint + end-effector height constraint.
    subgroup = "autolife_left_arm"
    ctx = SymbolicContext(subgroup)
    start = HOME_JOINTS[ctx.active_indices].copy()
    ee_z0 = float(ctx.evaluate_link_pose("Link_Left_Gripper", start)[2, 3])
    ee_z = ctx.link_translation("Link_Left_Gripper")[2]
    residual = ca.vertcat(ee_z - ee_z0)
    constraint = Constraint(residual=residual, q_sym=ctx.q, name="keep_z_diverse")
    res_fn = ca.Function("res_eval", [ctx.q], [residual])

    planner = create_planner(
        subgroup,
        config=PlannerConfig(planner_name="diverse_prm", time_limit=5.0),
        constraints=[constraint],
    )
    rng = np.random.default_rng(3)
    lo, hi = planner.bounds
    goal = None
    for _ in range(50):
        cand = start + rng.uniform(-0.5, 0.5, size=start.shape[0])
        try:
            proj = ctx.project(cand, residual)
        except RuntimeError:
            continue
        if np.all(proj >= lo) and np.all(proj <= hi) and planner.validate(proj):
            if np.linalg.norm(proj - start) > 0.4:
                goal = proj
                break
    assert goal is not None

    results = planner.plan_diverse(start, goal, max_paths=2)
    assert len(results) >= 1
    for r in results:
        assert r.success and r.path is not None
        max_err = max(abs(float(res_fn(q))) for q in r.path)
        assert max_err < 1e-2, f"Constraint residual {max_err:.3e} exceeded tolerance"
        assert all(planner.validate(q) for q in r.path)


def test_diverse_prm_constrained_cached_geodesic_revalidation():
    """Constrained DiversePRM caches geodesics and revalidates them accurately across ESDF updates."""
    from autolife_planning.autolife import HOME_JOINTS
    from autolife_planning.planning import Constraint, create_planner
    from autolife_planning.types import PlannerConfig

    q = ca.SX.sym("q", 3)
    res_expr = ca.vertcat(q[2] - 0.2 * ca.sin(q[0]))
    constraint = Constraint(residual=res_expr, q_sym=q, name="diverse_sin_theta")
    res_fn = ca.Function("diverse_sin_res", [q], [res_expr])

    cfg = PlannerConfig(
        planner_name="diverse_prm",
        time_limit=5.0,
        joint_limits={
            "Joint_Virtual_X": (0.4, 5.5),
            "Joint_Virtual_Y": (0.4, 3.5),
            "Joint_Virtual_Theta": (-np.pi, np.pi),
        },
    )
    planner = create_planner(
        "autolife_base",
        config=cfg,
        base_config=HOME_JOINTS,
        constraints=[constraint],
    )
    start = np.array([1.0, 2.0, 0.2 * np.sin(1.0)], dtype=np.float64)
    goal = np.array([4.8, 2.0, 0.2 * np.sin(4.8)], dtype=np.float64)

    # 1. Open room: solves and populates persistent roadmap + geodesic caches.
    sdf_open = _box_distance_grid()
    planner.set_distance_grid(sdf_open, np.zeros(3), 0.1, without_floor=sdf_open)
    open_paths = planner.plan_diverse(start, goal, max_paths=4)
    assert len(open_paths) == 1
    assert all(planner.validate(wp) for wp in open_paths[0].path)
    assert max(float(np.linalg.norm(res_fn(wp))) for wp in open_paths[0].path) < 1e-3

    # 2. Insert central pillar: cached geodesics must detect the new obstacle and find >=2 routes.
    sdf_pillar = _box_distance_grid(
        obstacle_slices=((slice(26, 33), slice(16, 24), slice(0, 24)),)
    )
    planner.set_distance_grid(sdf_pillar, np.zeros(3), 0.1, without_floor=sdf_pillar)
    pillar_paths = planner.plan_diverse(start, goal, max_paths=4)
    assert len(pillar_paths) >= 2
    mid_ys = [float(np.mean(r.path[:, 1])) for r in pillar_paths]
    assert min(mid_ys) < 1.9 and max(mid_ys) > 2.1
    for r in pillar_paths:
        assert r.success and r.path is not None
        np.testing.assert_allclose(r.path[0], start, atol=1e-6)
        np.testing.assert_allclose(r.path[-1], goal, atol=1e-6)
        assert all(planner.validate(wp) for wp in r.path)
        assert max(float(np.linalg.norm(res_fn(wp))) for wp in r.path) < 1e-3

    # 3. Remove pillar again: previously invalidated edges must become usable again.
    planner.set_distance_grid(sdf_open, np.zeros(3), 0.1, without_floor=sdf_open)
    reopened_paths = planner.plan_diverse(start, goal, max_paths=4)
    assert len(reopened_paths) == 1
    assert all(planner.validate(wp) for wp in reopened_paths[0].path)
    assert (
        max(float(np.linalg.norm(res_fn(wp))) for wp in reopened_paths[0].path) < 1e-3
    )


def test_diverse_prm_multi_baffle_lazy_on_pop_fallback():
    """Dense multi-baffle scene triggers Lazy-on-Pop A* fallback and returns valid constrained paths."""
    from autolife_planning.autolife import HOME_JOINTS
    from autolife_planning.planning import Constraint, create_planner
    from autolife_planning.types import PlannerConfig

    q = ca.SX.sym("q", 3)
    res_expr = ca.vertcat(q[2] - 0.15 * ca.sin(q[0]))
    constraint = Constraint(residual=res_expr, q_sym=q, name="baffle_sin_theta")
    res_fn = ca.Function("baffle_sin_res", [q], [res_expr])

    # Two overlapping baffle walls force dozens of PRM edges into collision.
    sdf_baffle = _box_distance_grid(
        shape=(80, 60, 26),
        obstacle_slices=(
            (slice(26, 30), slice(0, 40), slice(0, 24)),
            (slice(50, 54), slice(20, 60), slice(0, 24)),
        ),
    )
    cfg = PlannerConfig(
        planner_name="diverse_prm",
        time_limit=5.0,
        joint_limits={
            "Joint_Virtual_X": (0.5, 7.5),
            "Joint_Virtual_Y": (0.5, 5.5),
            "Joint_Virtual_Theta": (-np.pi, np.pi),
        },
    )
    planner = create_planner(
        "autolife_base",
        config=cfg,
        base_config=HOME_JOINTS,
        constraints=[constraint],
    )
    planner.set_distance_grid(sdf_baffle, np.zeros(3), 0.1, without_floor=sdf_baffle)
    start = np.array([1.2, 1.2, 0.15 * np.sin(1.2)], dtype=np.float64)
    goal = np.array([6.6, 4.6, 0.15 * np.sin(6.6)], dtype=np.float64)

    res = planner.plan_diverse(start, goal, max_paths=2)
    assert len(res) >= 1 and res[0].success and res[0].path is not None
    assert all(planner.validate(wp) for wp in res[0].path)
    assert max(float(np.linalg.norm(res_fn(wp))) for wp in res[0].path) < 1e-3
