"""Constraint-based (manifold) planning — mirrors ``examples/constrained_planning``.

Builds the same horizontal-line residual the gallery uses, hands it
to the planner, and verifies the planner accepts the manifold and
keeps validating the seed configuration.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytest.importorskip("autolife_planning._ompl_vamp")
ca = pytest.importorskip("casadi")
pytest.importorskip("pinocchio")


@pytest.fixture(scope="module", autouse=True)
def _isolated_constraint_cache(tmp_path_factory):
    """Use a fresh on-disk cache per test session.

    The default cache lives under ``~/.cache/autolife_planning/`` and
    pollutes the user's machine; CI runners get a clean dir.
    """
    cache = tmp_path_factory.mktemp("constraint_cache")
    old = os.environ.get("AUTOLIFE_CASADI_CACHE_DIR")
    os.environ["AUTOLIFE_CASADI_CACHE_DIR"] = str(cache)
    yield
    if old is None:
        os.environ.pop("AUTOLIFE_CASADI_CACHE_DIR", None)
    else:
        os.environ["AUTOLIFE_CASADI_CACHE_DIR"] = old


SUBGROUP = "autolife_left_arm"
EE_LINK = "Link_Left_Gripper"
LEFT_FINGER_LINK = "Link_Left_Gripper_Left_Finger"
RIGHT_FINGER_LINK = "Link_Left_Gripper_Right_Finger"


def _build_horizontal_line_constraint():
    from autolife_planning.autolife import HOME_JOINTS
    from autolife_planning.planning import Constraint, SymbolicContext

    ctx = SymbolicContext(SUBGROUP)
    start = HOME_JOINTS[ctx.active_indices].copy()

    tcp = 0.5 * (
        ctx.link_translation(LEFT_FINGER_LINK) + ctx.link_translation(RIGHT_FINGER_LINK)
    )
    R = ctx.evaluate_link_pose(EE_LINK, start)[:3, :3]
    p0 = 0.5 * (
        np.asarray(ctx.evaluate_link_pose(LEFT_FINGER_LINK, start))[:3, 3]
        + np.asarray(ctx.evaluate_link_pose(RIGHT_FINGER_LINK, start))[:3, 3]
    )
    left_rot = ctx.link_rotation(EE_LINK)

    residual = ca.vertcat(
        tcp[1] - float(p0[1]),
        tcp[2] - float(p0[2]),
        left_rot[:, 0] - ca.DM(R[:, 0].tolist()),
        left_rot[:, 1] - ca.DM(R[:, 1].tolist()),
    )
    constraint = Constraint(residual=residual, q_sym=ctx.q, name="line_h_test")
    return ctx, start, constraint


def test_symbolic_context_dimensions():
    from autolife_planning.planning import SymbolicContext

    ctx = SymbolicContext(SUBGROUP)
    assert len(ctx.active_indices) == 7
    assert ctx.q.numel() == 7


def test_constraint_compiles():
    _ctx, _start, c = _build_horizontal_line_constraint()
    assert c.so_path.exists(), "Constraint .so should be JIT-compiled and cached"
    assert c.ambient_dim == 7
    assert c.co_dim == 8  # 2 scalar + 2 columns of 3 = 8


def test_planner_accepts_constraint_and_validates_start():
    from autolife_planning.planning import create_planner
    from autolife_planning.types import PlannerConfig

    _ctx, start, constraint = _build_horizontal_line_constraint()
    planner = create_planner(
        SUBGROUP,
        config=PlannerConfig(planner_name="rrtc", time_limit=1.0),
        constraints=[constraint],
    )
    # The HOME pose is on the manifold by construction (the residual was
    # built from it), so validate must agree.
    assert planner.validate(start)


def test_constraint_rejects_non_sx_q_sym():
    from autolife_planning.planning import Constraint

    with pytest.raises(TypeError):
        Constraint(residual=ca.DM(0.0), q_sym="not a SX")


def test_planned_path_satisfies_constraint():
    """Real correctness: every waypoint in a constrained plan must lie on
    the manifold ``residual(q) ≈ 0`` to the planner's projection tolerance.

    Uses the horizontal-line residual.  Plans from HOME (which is on the
    manifold by construction) to a small projected goal.  Then evaluates
    the residual numerically at every interpolated waypoint.

    OMPL's ``ProjectedStateSpace`` uses a default projection tolerance
    of ~0.05; we pick 1e-2 as the assertion bound — projection should
    typically drive the residual below 1e-3, well inside that.
    """
    from autolife_planning.planning import create_planner
    from autolife_planning.types import PlannerConfig

    ctx, start, constraint = _build_horizontal_line_constraint()

    # Build the residual evaluator the same way the C++ planner builds
    # its projection target — straight from the CasADi expression.
    residual_expr = constraint.residual
    res_fn = ca.Function("res_eval", [ctx.q], [ca.reshape(residual_expr, -1, 1)])

    planner = create_planner(
        SUBGROUP,
        config=PlannerConfig(
            planner_name="rrtc",
            time_limit=5.0,
            simplify=False,  # leave the projected RRT path alone
            interpolate=True,
        ),
        constraints=[constraint],
    )

    # Find a small reachable goal on the manifold (project a perturbation).
    rng = np.random.default_rng(0)
    goal = None
    for _ in range(40):
        seed = start + rng.uniform(-0.3, 0.3, size=start.shape[0])
        try:
            candidate = ctx.project(seed, residual_expr)
        except RuntimeError:
            continue
        lo, hi = planner.bounds
        if np.any(candidate < lo) or np.any(candidate > hi):
            continue
        if planner.validate(candidate):
            goal = candidate
            break
    if goal is None:
        pytest.skip("could not find a reachable manifold goal")

    result = planner.plan(start, goal)
    if not result.success:
        pytest.skip(f"constrained plan did not solve ({result.status.value})")

    assert result.path is not None and result.path.shape[0] >= 2

    # The decisive check: every waypoint must satisfy the constraint.
    max_residual = 0.0
    for q in result.path:
        r = np.asarray(res_fn(q)).flatten()
        max_residual = max(max_residual, float(np.linalg.norm(r)))
    assert max_residual < 1e-2, f"max |residual| over path = {max_residual:.3e}"


def test_planned_path_endpoints_match_request():
    """Real correctness: path[0] == start and path[-1] == goal exactly."""
    from autolife_planning.planning import create_planner
    from autolife_planning.types import PlannerConfig

    ctx, start, constraint = _build_horizontal_line_constraint()
    planner = create_planner(
        SUBGROUP,
        config=PlannerConfig(planner_name="rrtc", time_limit=3.0, simplify=False),
        constraints=[constraint],
    )

    # Trivial start == goal — guarantees a path; endpoint equality is the
    # contract regardless of the constraint.
    result = planner.plan(start, start)
    if not result.success:
        pytest.skip(f"trivial plan failed ({result.status.value})")
    assert result.path is not None
    np.testing.assert_allclose(result.path[0], start, atol=1e-9)
    np.testing.assert_allclose(result.path[-1], start, atol=1e-9)


def _box_esdf(shape=(60, 40, 26), spacing=0.1, obstacle_slices=()):
    from scipy.ndimage import distance_transform_edt

    occ = np.zeros(shape, dtype=bool)
    occ[0, :, :] = occ[-1, :, :] = True
    occ[:, 0, :] = occ[:, -1, :] = True
    occ[:, :, -1] = True
    for sl in obstacle_slices:
        occ[sl] = True
    free_d = distance_transform_edt(~occ) * spacing
    in_d = distance_transform_edt(occ) * spacing
    return np.where(occ, -in_d, free_d).astype(np.float32)


def test_constrained_simd_avoids_obstacle_and_last_valid():
    """Constrained SIMD motion validator avoids mid-edge obstacles (2-arg and 3-arg)."""
    from autolife_planning.autolife import HOME_JOINTS
    from autolife_planning.planning import Constraint, create_planner
    from autolife_planning.types import PlannerConfig

    q = ca.SX.sym("q", 3)
    res_expr = ca.vertcat(q[2] - 0.25 * ca.sin(q[0]))
    constraint = Constraint(residual=res_expr, q_sym=q, name="base_sin_theta")
    res_fn = ca.Function("sin_res", [q], [res_expr])

    start = np.array([1.0, 2.0, 0.25 * np.sin(1.0)], dtype=np.float64)
    goal = np.array([4.8, 2.0, 0.25 * np.sin(4.8)], dtype=np.float64)
    sdf_pillar = _box_esdf(
        obstacle_slices=((slice(26, 33), slice(16, 24), slice(0, 24)),)
    )
    limits = {
        "Joint_Virtual_X": (0.4, 5.5),
        "Joint_Virtual_Y": (0.4, 3.5),
        "Joint_Virtual_Theta": (-np.pi, np.pi),
    }

    # Exercise both 2-arg checkMotion (rrtc) and 3-arg checkMotion with lastValid (bkpiece).
    for planner_name in ("rrtc", "bkpiece"):
        planner = create_planner(
            "autolife_base",
            config=PlannerConfig(
                planner_name=planner_name,
                time_limit=5.0,
                simplify=True,
                interpolate=True,
                resolution=64.0,
                joint_limits=limits,
            ),
            base_config=HOME_JOINTS,
            constraints=[constraint],
        )
        planner.set_distance_grid(
            sdf_pillar, np.zeros(3), 0.1, without_floor=sdf_pillar
        )
        result = planner.plan(start, goal)
        assert result.success and result.path is not None
        assert result.path.shape[0] >= 10
        np.testing.assert_allclose(result.path[0], start, atol=1e-6)
        np.testing.assert_allclose(result.path[-1], goal, atol=1e-6)
        # Must detour around the central pillar at y in [1.6, 2.4].
        assert np.max(np.abs(result.path[:, 1] - 2.0)) > 0.3
        assert all(planner.validate(wp) for wp in result.path)
        max_res = max(float(np.linalg.norm(res_fn(wp))) for wp in result.path)
        assert max_res < 1e-3, f"{planner_name} max |residual| = {max_res:.3e}"


def test_multiple_constraints_fast_intersection_and_densification():
    """FastConstraintIntersection + FastProjectedStateSpace::densifyEdge keep all residuals tiny."""
    from autolife_planning.autolife import HOME_JOINTS
    from autolife_planning.planning import Constraint, SymbolicContext, create_planner
    from autolife_planning.types import PlannerConfig

    subgroup = "autolife_leg_torso_dual_arm"
    ctx = SymbolicContext(subgroup)
    active = list(ctx.active_indices)
    ankle_col = active.index(3)
    knee_col = active.index(4)
    start = HOME_JOINTS[active].copy()
    start[ankle_col] = 0.2
    start[knee_col] = 0.4

    p0 = np.asarray(ctx.evaluate_link_pose("Link_Left_Gripper", start))[:3, 3]
    r0 = np.asarray(ctx.evaluate_link_pose("Link_Left_Gripper", start))[:3, :3]
    ee_p = ctx.link_translation("Link_Left_Gripper")
    ee_r = ctx.link_rotation("Link_Left_Gripper")

    res_leg = ca.vertcat(ctx.q[knee_col] - 2.0 * ctx.q[ankle_col])
    res_ee = ca.vertcat(ee_p[2] - float(p0[2]), ee_r[0, 2] - float(r0[0, 2]))
    c_leg = Constraint(residual=res_leg, q_sym=ctx.q, name="inter_leg")
    c_ee = Constraint(residual=res_ee, q_sym=ctx.q, name="inter_ee")
    combined_expr = ca.vertcat(res_leg, res_ee)
    combined_fn = ca.Function("inter_eval", [ctx.q], [combined_expr])

    planner = create_planner(
        subgroup,
        config=PlannerConfig(
            planner_name="rrtc",
            time_limit=5.0,
            simplify=True,
            interpolate=True,
            resolution=64.0,
        ),
        constraints=[c_leg, c_ee],
    )
    rng = np.random.default_rng(11)
    lo, hi = planner.bounds
    goal = None
    for _ in range(80):
        cand = start + rng.uniform(-0.4, 0.4, size=start.shape[0])
        try:
            proj = ctx.project(cand, combined_expr)
        except RuntimeError:
            continue
        if (
            np.all(proj >= lo)
            and np.all(proj <= hi)
            and planner.validate(proj)
            and np.linalg.norm(proj - start) > 0.5
        ):
            goal = proj
            break
    assert goal is not None

    result = planner.plan(start, goal)
    assert result.success and result.path is not None
    assert all(planner.validate(wp) for wp in result.path)
    max_res = max(float(np.linalg.norm(combined_fn(wp))) for wp in result.path)
    assert max_res < 1e-3, f"max combined |residual| = {max_res:.3e}"

    # Standalone interpolate_path also uses FastProjectedStateSpace::densifyEdge.
    dense = planner.interpolate_path(
        (
            result.path[[0, -1]]
            if len(result.path) == 2
            else result.path[:: max(1, len(result.path) // 4)]
        ),
        resolution=64.0,
    )
    dense_res = max(float(np.linalg.norm(combined_fn(wp))) for wp in dense)
    assert dense_res < 1e-3, f"standalone densified |residual| = {dense_res:.3e}"


def test_overconstrained_intersection_cod_fallback():
    """Multiple constraints with combined co_dim > ambient_dim use exact COD projection."""
    from autolife_planning.planning import Constraint, create_planner
    from autolife_planning.types import PlannerConfig

    ctx, start, full_c = _build_horizontal_line_constraint()
    # Split the 8-eq (k=8 > n=7) horizontal-line residual into two separate constraints
    # so FastConstraintIntersection exercises the rank-deficient/over-constrained COD path.
    r_pos = full_c.residual[:2]
    r_ori = full_c.residual[2:]
    c_pos = Constraint(residual=r_pos, q_sym=ctx.q, name="hline_pos")
    c_ori = Constraint(residual=r_ori, q_sym=ctx.q, name="hline_ori")
    res_fn = ca.Function("hline_eval", [ctx.q], [full_c.residual])

    planner = create_planner(
        SUBGROUP,
        config=PlannerConfig(
            planner_name="rrtc",
            time_limit=5.0,
            simplify=True,
            interpolate=True,
        ),
        constraints=[c_pos, c_ori],
    )
    rng = np.random.default_rng(0)
    lo, hi = planner.bounds
    goal = None
    for _ in range(50):
        cand = start + rng.uniform(-0.3, 0.3, size=start.shape[0])
        try:
            proj = ctx.project(cand, full_c.residual)
        except RuntimeError:
            continue
        if (
            np.all(proj >= lo)
            and np.all(proj <= hi)
            and planner.validate(proj)
            and np.linalg.norm(proj - start) > 0.2
        ):
            goal = proj
            break
    assert goal is not None

    result = planner.plan(start, goal)
    assert result.success and result.path is not None
    max_res = max(float(np.linalg.norm(res_fn(wp))) for wp in result.path)
    assert (
        max_res < 1e-3
    ), f"over-constrained intersection max |residual| = {max_res:.3e}"
