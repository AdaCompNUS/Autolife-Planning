/**
 * OMPL + VAMP Python extension — nanobind bindings.
 *
 * The actual planner, validity checkers, constraint primitives, and
 * persistent diverse PRM live in self-contained internal headers
 * under this directory.  This file is intentionally kept thin: it
 * only imports those headers and exposes the C++ API to Python via
 * nanobind.
 */

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "diverse_prm.hpp"
#include "planner.hpp"

namespace nb = nanobind;
using autolife::DiversePlanResult;
using autolife::DiversePrmConfig;
using autolife::DiversePrmPlanner;
using autolife::MimicRule;
using autolife::OmplVampPlanner;
using autolife::PlanResult;

/// A distance field from NumPy: float32, (X, Y, Z), C order.
using Field =
    nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>;

/// The field's values, read in place: the pointer holds a reference to the
/// array and drops it under the GIL.
static auto in_place(const Field& field) -> std::shared_ptr<const float> {
  auto* held = new Field(field);
  return std::shared_ptr<const float>(held->data(), [held](const float*) {
    nb::gil_scoped_acquire gil;
    delete held;
  });
}

NB_MODULE(_ompl_vamp, m) {
  m.doc() = "OMPL + VAMP C++ planning extension for Autolife robot";

  nb::class_<PlanResult>(m, "PlanResult")
      .def_ro("solved", &PlanResult::solved)
      .def_ro("path", &PlanResult::path)
      .def_ro("planning_time_ns", &PlanResult::planning_time_ns)
      .def_ro("path_cost", &PlanResult::path_cost);

  nb::class_<OmplVampPlanner>(m, "OmplVampPlanner")
      .def(nb::init<>(), "Create a full-body planner (24 DOF).")
      .def(nb::init<std::vector<int>, std::vector<double>>(),
           "Create a subgroup planner.", nb::arg("active_indices"),
           nb::arg("frozen_config"))
      .def("add_pointcloud", &OmplVampPlanner::add_pointcloud,
           nb::arg("points"), nb::arg("point_radius"))
      .def("remove_pointcloud", &OmplVampPlanner::remove_pointcloud)
      .def("has_pointcloud", &OmplVampPlanner::has_pointcloud)
      .def(
          "set_distance_grid",
          [](OmplVampPlanner& planner, const Field& distances,
             const std::array<float, 3>& origin,
             const std::array<float, 3>& spacing,
             std::optional<Field> without_floor) {
            if (without_floor)
              for (std::size_t axis = 0; axis < 3; ++axis)
                if (without_floor->shape(axis) != distances.shape(axis))
                  throw std::invalid_argument(
                      "set_distance_grid: without_floor must have the shape "
                      "of distances.");
            planner.set_distance_grid(
                in_place(distances),
                without_floor ? in_place(*without_floor) : nullptr,
                {distances.shape(0), distances.shape(1), distances.shape(2)},
                origin, spacing);
          },
          nb::arg("distances"), nb::arg("origin"), nb::arg("spacing"),
          nb::arg("without_floor") = nb::none())
      .def("remove_distance_grid", &OmplVampPlanner::remove_distance_grid)
      .def("has_distance_grid", &OmplVampPlanner::has_distance_grid)
      .def("add_sphere", &OmplVampPlanner::add_sphere, nb::arg("center"),
           nb::arg("radius"))
      .def("clear_environment", &OmplVampPlanner::clear_environment)
      .def("add_compiled_constraint", &OmplVampPlanner::add_compiled_constraint,
           nb::arg("so_path"), nb::arg("symbol_name"), nb::arg("ambient_dim"),
           nb::arg("co_dim"))
      .def("clear_constraints", &OmplVampPlanner::clear_constraints)
      .def("num_constraints", &OmplVampPlanner::num_constraints)
      .def("add_compiled_cost", &OmplVampPlanner::add_compiled_cost,
           nb::arg("so_path"), nb::arg("symbol_name"), nb::arg("ambient_dim"),
           nb::arg("weight") = 1.0)
      .def("clear_costs", &OmplVampPlanner::clear_costs)
      .def("num_costs", &OmplVampPlanner::num_costs)
      .def("plan", &OmplVampPlanner::plan, nb::arg("start"), nb::arg("goal"),
           nb::arg("planner_name") = "rrtc", nb::arg("time_limit") = 10.0,
           nb::arg("simplify") = true, nb::arg("interpolate") = true,
           nb::arg("resolution") = 64.0)
      .def("simplify_path", &OmplVampPlanner::simplify_path, nb::arg("path"),
           nb::arg("time_limit") = 1.0)
      .def("interpolate_path", &OmplVampPlanner::interpolate_path,
           nb::arg("path"), nb::arg("count") = 0, nb::arg("resolution") = 64.0)
      .def("validate", &OmplVampPlanner::validate, nb::arg("config"))
      .def("validate_batch", &OmplVampPlanner::validate_batch,
           nb::arg("configs"))
      .def("dimension", &OmplVampPlanner::dimension)
      .def("lower_bounds", &OmplVampPlanner::lower_bounds)
      .def("upper_bounds", &OmplVampPlanner::upper_bounds)
      .def_static("default_joint_limits",
                  &OmplVampPlanner::default_joint_limits)
      .def("joint_limits", &OmplVampPlanner::joint_limits)
      .def("set_joint_limits", &OmplVampPlanner::set_joint_limits,
           nb::arg("lower"), nb::arg("upper"))
      .def("filter_pointcloud", &OmplVampPlanner::filter_pointcloud,
           nb::arg("points"), nb::arg("min_dist"), nb::arg("max_range"),
           nb::arg("origin"), nb::arg("workspace_min"),
           nb::arg("workspace_max"), nb::arg("cull") = true)
      .def("filter_self_from_pointcloud",
           &OmplVampPlanner::filter_self_from_pointcloud, nb::arg("points"),
           nb::arg("point_radius"), nb::arg("config"))
      .def("set_subgroup", &OmplVampPlanner::set_subgroup,
           nb::arg("active_indices"), nb::arg("frozen_config"))
      .def("set_full_body", &OmplVampPlanner::set_full_body);

  nb::class_<MimicRule>(m, "MimicRule")
      .def(nb::init<>())
      .def(nb::init<int, int, float, float>(), nb::arg("follower_full_idx"),
           nb::arg("leader_active_idx"), nb::arg("multiplier") = 1.0f,
           nb::arg("offset") = 0.0f)
      .def_rw("follower_full_idx", &MimicRule::follower_full_idx)
      .def_rw("leader_active_idx", &MimicRule::leader_active_idx)
      .def_rw("multiplier", &MimicRule::multiplier)
      .def_rw("offset", &MimicRule::offset);

  nb::class_<DiversePrmConfig>(m, "DiversePrmConfig")
      .def(nb::init<>())
      .def_rw("num_samples", &DiversePrmConfig::num_samples)
      .def_rw("k_neighbors", &DiversePrmConfig::k_neighbors)
      .def_rw("max_paths", &DiversePrmConfig::max_paths)
      .def_rw("min_frechet_xy", &DiversePrmConfig::min_frechet_xy)
      .def_rw("min_frechet_body", &DiversePrmConfig::min_frechet_body)
      .def_rw("block_radius", &DiversePrmConfig::block_radius)
      .def_rw("max_detour_ratio", &DiversePrmConfig::max_detour_ratio)
      .def_rw("uvd_samples", &DiversePrmConfig::uvd_samples)
      .def_rw("shortcut_passes", &DiversePrmConfig::shortcut_passes)
      .def_rw("check_resolution", &DiversePrmConfig::check_resolution)
      .def_rw("max_block_attempts", &DiversePrmConfig::max_block_attempts)
      .def_rw("max_lazy_repairs", &DiversePrmConfig::max_lazy_repairs)
      .def_rw("num_threads", &DiversePrmConfig::num_threads)
      .def_rw("seed", &DiversePrmConfig::seed)
      .def_rw("require_uvd_distinct", &DiversePrmConfig::require_uvd_distinct)
      .def_rw("num_particles", &DiversePrmConfig::num_particles)
      .def_rw("clearance_margin", &DiversePrmConfig::clearance_margin)
      .def_rw("clearance_weight", &DiversePrmConfig::clearance_weight);

  nb::class_<DiversePlanResult>(m, "DiversePlanResult")
      .def_ro("solved", &DiversePlanResult::solved)
      .def_ro("paths", &DiversePlanResult::paths)
      .def_ro("path_costs", &DiversePlanResult::path_costs)
      .def_ro("particle_paths", &DiversePlanResult::particle_paths)
      .def_ro("particle_groups", &DiversePlanResult::particle_groups)
      .def_ro("planning_time_ns", &DiversePlanResult::planning_time_ns)
      .def_ro("roadmap_nodes", &DiversePlanResult::roadmap_nodes)
      .def_ro("valid_nodes", &DiversePlanResult::valid_nodes)
      .def_ro("edges_validated", &DiversePlanResult::edges_validated)
      .def_ro("lazy_iterations", &DiversePlanResult::lazy_iterations);

  nb::class_<DiversePrmPlanner>(m, "DiversePrmPlanner")
      .def(
          nb::init<>(),
          "Create a persistent lazy diverse PRM planner (Autolife, VAMP AVX2).")
      .def(
          "set_distance_grid",
          [](DiversePrmPlanner& planner, const Field& distances,
             const std::array<float, 3>& origin,
             const std::array<float, 3>& spacing,
             std::optional<Field> without_floor) {
            if (without_floor)
              for (std::size_t axis = 0; axis < 3; ++axis)
                if (without_floor->shape(axis) != distances.shape(axis))
                  throw std::invalid_argument(
                      "set_distance_grid: without_floor must have the shape "
                      "of distances.");
            planner.set_distance_grid(
                in_place(distances),
                without_floor ? in_place(*without_floor) : nullptr,
                {distances.shape(0), distances.shape(1), distances.shape(2)},
                origin, spacing);
          },
          nb::arg("distances"), nb::arg("origin"), nb::arg("spacing"),
          nb::arg("without_floor") = nb::none())
      .def("remove_distance_grid", &DiversePrmPlanner::remove_distance_grid)
      .def("has_distance_grid", &DiversePrmPlanner::has_distance_grid)
      .def("add_sphere", &DiversePrmPlanner::add_sphere, nb::arg("center"),
           nb::arg("radius"))
      .def("clear_environment", &DiversePrmPlanner::clear_environment)
      .def("dimension", &DiversePrmPlanner::dimension)
      .def_static("default_joint_limits",
                  &DiversePrmPlanner::default_joint_limits)
      .def("joint_limits", &DiversePrmPlanner::joint_limits)
      .def("set_joint_limits", &DiversePrmPlanner::set_joint_limits,
           nb::arg("lower"), nb::arg("upper"))
      .def("set_subgroup", &DiversePrmPlanner::set_subgroup,
           nb::arg("active_indices"), nb::arg("frozen_config"),
           nb::arg("mimic_rules") = std::vector<MimicRule>{},
           nb::arg("periodic_active_indices") = std::vector<int>{},
           nb::arg("joint_weights") = std::vector<double>{},
           nb::arg("base_xy_indices") = std::array<int, 2>{0, 1})
      .def("set_full_body", &DiversePrmPlanner::set_full_body,
           nb::arg("periodic_active_indices") = std::vector<int>{},
           nb::arg("joint_weights") = std::vector<double>{},
           nb::arg("base_xy_indices") = std::array<int, 2>{0, 1})
      .def("reset_roadmap", &DiversePrmPlanner::reset_roadmap)
      .def("validate", &DiversePrmPlanner::validate, nb::arg("config"))
      .def("validate_batch", &DiversePrmPlanner::validate_batch,
           nb::arg("configs"), nb::arg("num_threads") = 1,
           nb::call_guard<nb::gil_scoped_release>())
      .def("validate_edge", &DiversePrmPlanner::validate_edge_py, nb::arg("a"),
           nb::arg("b"), nb::arg("resolution") = 64,
           nb::call_guard<nb::gil_scoped_release>())
      .def("plan_diverse", &DiversePrmPlanner::plan_diverse, nb::arg("start"),
           nb::arg("goal"), nb::arg("config") = DiversePrmConfig{},
           nb::arg("home_config") = nb::none(),
           nb::call_guard<nb::gil_scoped_release>());
}
