/**
 * Persistent lazy PRM for diverse topologically distinct paths — VAMP AVX2 +
 * OpenMP.
 *
 * Operates directly on VAMP's compiled Autolife kinematics and collision checks
 * (``Robot::fkcc<kRake>``) against the scene ``DistanceGrid`` (including the
 * floor-free chassis field 1) and optional obstacle spheres, with no OMPL or
 * CasADi runtime overhead.
 *
 * Key design properties:
 *  - Plans directly in the active body DOF space while expanding exact linear
 *    mimic relations (e.g. Joint_Knee = 2.0 * Joint_Ankle) into the full 24-DOF
 *    VAMP configuration for every state and interpolated edge check.
 *  - Interpolates and measures periodic joints (e.g. Joint_Virtual_Theta) along
 *    the shortest arc in [-pi, pi].
 *  - Keeps one persistent roadmap across replans of an episode: each ESDF
 * update revalidates all roadmap vertices in one parallel AVX2 sweep and lazily
 *    validates edges on demand along A* candidate paths.
 *  - Extracts up to ``max_paths`` topologically distinct paths via Voss et al.
 *    (ICRA 2015) iterative path blocking, VAMP AVX2 shortcutting on the true
 *    unblocked ESDF, Zhou et al. (ICRA 2020) Uniform Visibility Deformation
 *    filtering, and discrete Fréchet separation.
 */

#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vamp/collision/environment.hh>
#include <vamp/collision/shapes.hh>
#include <vamp/collision/sphere_distance_grid.hh>
#include <vamp/planning/validate.hh>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "robot/autolife.hh"

namespace autolife {

/// (N, dof) waypoints, row-major so numpy arrays map without copies.
using PrmWaypoints =
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct MimicRule {
  int follower_full_idx = 0;  ///< Full-body VAMP joint index of the follower.
  int leader_active_idx = 0;  ///< Active-DOF index of the leader joint.
  float multiplier =
      1.0f;  ///< Linear scale: q_follower = mult * q_leader + offset.
  float offset = 0.0f;  ///< Constant offset.
};

struct DiversePrmConfig {
  int num_samples = 2048;  ///< Target valid persistent roadmap vertices.
  int k_neighbors = 24;    ///< k-NN degree per vertex in the roadmap.
  int max_paths = 4;       ///< Maximum topologically distinct paths to return.
  float min_frechet_xy =
      0.45f;  ///< Minimum base-XY discrete Fréchet separation (m).
  float min_frechet_body =
      1.2f;  ///< Alternative weighted body Fréchet threshold (non-XY classes).
  float block_radius =
      0.75f;  ///< Initial Voss et al. blocking ball radius in XY (m).
  float max_detour_ratio =
      2.5f;  ///< Drop candidate if cost > max_detour_ratio * best cost.
  int uvd_samples =
      16;  ///< Samples along each path for Uniform Visibility Deformation.
  int shortcut_passes =
      3;  ///< Number of parallel AVX2 shortcutting passes per path.
  int check_resolution =
      64;  ///< VAMP edge validation density (checks per unit full distance).
  int max_block_attempts =
      6;  ///< Maximum blocked-search attempts per extra path slot.
  int max_lazy_repairs =
      120;              ///< Maximum lazy A* edge-repair iterations per query.
  int num_threads = 4;  ///< OpenMP worker threads (1 = single-threaded).
  uint64_t seed = 0;    ///< Deterministic RNG seed for roadmap sampling.
  bool require_uvd_distinct =
      true;  ///< Enforce UVD non-deformability against accepted paths.
  int num_particles = 0;  ///< Number of diverse contact-free particle paths (0
                          ///< = canonical only).
  float clearance_margin =
      0.14f;  ///< Target static ESDF clearance margin (m) for clearance-aware
              ///< costs & shortcutting.
  float clearance_weight = 0.8f;  ///< Clearance penalty weight on canonical
                                  ///< paths (0 = pure shortest path).
};

struct DiversePlanResult {
  bool solved = false;
  std::vector<PrmWaypoints> paths;
  std::vector<double> path_costs;
  std::vector<PrmWaypoints> particle_paths;
  std::vector<int> particle_groups;
  int64_t planning_time_ns = 0;
  int roadmap_nodes = 0;
  int valid_nodes = 0;
  int edges_validated = 0;
  int lazy_iterations = 0;
};

class DiversePrmPlanner {
 public:
  using Robot = vamp::robots::Autolife;
  static constexpr std::size_t kDim = Robot::dimension;
  static constexpr std::size_t kRake = vamp::FloatVectorWidth;
  using VampEnv = vamp::collision::Environment<vamp::FloatVector<kRake>>;
  using FloatEnv = vamp::collision::Environment<float>;
  using JointLimits = std::pair<Eigen::VectorXd, Eigen::VectorXd>;

  DiversePrmPlanner()
      : active_dim_(static_cast<int>(kDim)),
        is_subgroup_(false),
        joint_limits_(default_joint_limits()) {
    reset_active_metadata_();
  }

  // ── Environment ───────────────────────────────────────────────────

  void set_distance_grid(std::shared_ptr<const float> distances,
                         std::shared_ptr<const float> without_floor,
                         const std::array<std::size_t, 3>& size,
                         const std::array<float, 3>& origin,
                         const std::array<float, 3>& spacing) {
    using Grid = vamp::collision::DistanceGrid<float>;
    Grid::Workspace lattice{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      lattice[axis] = origin[axis];
      lattice[axis + 3] =
          origin[axis] + spacing[axis] * static_cast<float>(size[axis] - 1);
    }
    std::vector<std::shared_ptr<const float>> fields{std::move(distances)};
    std::vector<Grid::Workspace> workspaces{lattice};
    if (without_floor) {
      fields.push_back(std::move(without_floor));
      auto open_below = lattice;
      open_below[2] = -std::numeric_limits<float>::infinity();
      workspaces.push_back(open_below);
    }
    Grid grid(origin[0], origin[1], origin[2], spacing[0], spacing[1],
              spacing[2], size[0], size[1], size[2], std::move(fields),
              std::move(workspaces));
    float_env_.distance_grids.clear();
    float_env_.distance_grids.emplace_back(std::move(grid));
    sync_env_();

    const bool geom_changed = !has_grid_box_ || grid_origin_ != origin ||
                              grid_spacing_ != spacing || grid_size_ != size;
    has_grid_box_ = true;
    grid_origin_ = origin;
    grid_spacing_ = spacing;
    grid_size_ = size;
    for (int a = 0; a < 3; ++a) {
      grid_upper_[a] = origin[a] + spacing[a] * static_cast<float>(size[a] - 1);
    }

    ++env_epoch_;
    if (geom_changed) {
      roadmap_built_ = false;
    } else {
      vertices_revalidated_epoch_ = 0;
    }
  }

  bool remove_distance_grid() {
    if (float_env_.distance_grids.empty()) return false;
    float_env_.distance_grids.clear();
    has_grid_box_ = false;
    sync_env_();
    ++env_epoch_;
    roadmap_built_ = false;
    return true;
  }

  bool has_distance_grid() const { return !float_env_.distance_grids.empty(); }

  void add_sphere(const std::array<float, 3>& center, float radius) {
    float_env_.spheres.emplace_back(vamp::collision::Sphere<float>{
        center[0], center[1], center[2], radius});
    float_env_.sort();
    sync_env_();
    ++env_epoch_;
    vertices_revalidated_epoch_ = 0;
  }

  void clear_environment() {
    float_env_ = FloatEnv{};
    env_ = VampEnv{};
    has_grid_box_ = false;
    ++env_epoch_;
    roadmap_built_ = false;
  }

  // ── Robot configuration & limits ──────────────────────────────────

  static auto default_joint_limits() -> JointLimits {
    Robot::Configuration lo, hi;
    alignas(Robot::Configuration::S::Alignment)
        std::array<float, Robot::Configuration::num_scalars_rounded>
            zeros{}, ones{};
    ones.fill(1.0f);
    lo = Robot::Configuration(zeros.data());
    hi = Robot::Configuration(ones.data());
    Robot::scale_configuration(lo);
    Robot::scale_configuration(hi);
    const auto lo_arr = lo.to_array();
    const auto hi_arr = hi.to_array();
    JointLimits limits{Eigen::VectorXd(kDim), Eigen::VectorXd(kDim)};
    for (std::size_t i = 0; i < kDim; ++i) {
      const auto k = static_cast<Eigen::Index>(i);
      limits.first[k] = std::min(lo_arr[i], hi_arr[i]);
      limits.second[k] = std::max(lo_arr[i], hi_arr[i]);
    }
    return limits;
  }

  auto dimension() const -> int { return active_dim_; }
  auto joint_limits() const -> JointLimits { return joint_limits_; }

  void set_joint_limits(const Eigen::VectorXd& lower,
                        const Eigen::VectorXd& upper) {
    if (lower.size() != static_cast<Eigen::Index>(kDim) ||
        upper.size() != static_cast<Eigen::Index>(kDim)) {
      throw std::invalid_argument(
          "set_joint_limits: lower and upper need 24 entries.");
    }
    for (Eigen::Index i = 0; i < lower.size(); ++i) {
      if (!std::isfinite(lower[i]) || !std::isfinite(upper[i]) ||
          !(lower[i] < upper[i])) {
        throw std::invalid_argument(
            "set_joint_limits: finite bounds with lower < upper required.");
      }
    }
    const bool changed = !(lower.isApprox(joint_limits_.first, 0.0) &&
                           upper.isApprox(joint_limits_.second, 0.0));
    joint_limits_ = {lower, upper};
    rebuild_active_bounds_();
    if (changed) roadmap_built_ = false;
  }

  void set_subgroup(std::vector<int> active_indices,
                    std::vector<double> frozen_config,
                    std::vector<MimicRule> mimic_rules = {},
                    std::vector<int> periodic_active_indices = {},
                    std::vector<double> joint_weights = {},
                    std::array<int, 2> base_xy_indices = {0, 1}) {
    if (frozen_config.size() != kDim) {
      throw std::invalid_argument(
          "set_subgroup: frozen_config needs 24 entries.");
    }
    for (int idx : active_indices) {
      if (idx < 0 || idx >= static_cast<int>(kDim))
        throw std::invalid_argument("set_subgroup: active index out of range.");
    }
    const int new_dim = static_cast<int>(active_indices.size());
    for (const auto& m : mimic_rules) {
      if (m.follower_full_idx < 0 ||
          m.follower_full_idx >= static_cast<int>(kDim) ||
          m.leader_active_idx < 0 || m.leader_active_idx >= new_dim) {
        throw std::invalid_argument("set_subgroup: invalid mimic rule index.");
      }
    }
    std::vector<float> new_frozen(kDim);
    for (std::size_t i = 0; i < kDim; ++i)
      new_frozen[i] = static_cast<float>(frozen_config[i]);

    std::vector<uint8_t> new_periodic(static_cast<std::size_t>(new_dim), 0);
    for (int p : periodic_active_indices) {
      if (p < 0 || p >= new_dim)
        throw std::invalid_argument(
            "set_subgroup: periodic index out of range.");
      new_periodic[static_cast<std::size_t>(p)] = 1;
    }

    std::vector<float> new_weights(static_cast<std::size_t>(new_dim), 1.0f);
    if (!joint_weights.empty()) {
      if (static_cast<int>(joint_weights.size()) != new_dim) {
        throw std::invalid_argument(
            "set_subgroup: joint_weights length must match active_indices.");
      }
      for (int i = 0; i < new_dim; ++i) {
        if (!std::isfinite(joint_weights[i]) || joint_weights[i] <= 0.0)
          throw std::invalid_argument(
              "set_subgroup: joint_weights must be finite and positive.");
        new_weights[static_cast<std::size_t>(i)] =
            static_cast<float>(joint_weights[i]);
      }
    }

    auto rules_equal = [&]() {
      if (mimic_rules.size() != mimic_rules_.size()) return false;
      for (std::size_t i = 0; i < mimic_rules.size(); ++i) {
        if (mimic_rules[i].follower_full_idx !=
                mimic_rules_[i].follower_full_idx ||
            mimic_rules[i].leader_active_idx !=
                mimic_rules_[i].leader_active_idx ||
            mimic_rules[i].multiplier != mimic_rules_[i].multiplier ||
            mimic_rules[i].offset != mimic_rules_[i].offset) {
          return false;
        }
      }
      return true;
    };

    for (int full_idx : active_indices) {
      new_frozen[static_cast<std::size_t>(full_idx)] = 0.0f;
    }
    for (const auto& rule : mimic_rules) {
      new_frozen[static_cast<std::size_t>(rule.follower_full_idx)] = 0.0f;
    }
    const bool changed = !is_subgroup_ || active_dim_ != new_dim ||
                         active_indices_ != active_indices ||
                         frozen_config_ != new_frozen || !rules_equal() ||
                         is_periodic_ != new_periodic ||
                         weights_ != new_weights || base_xy_ != base_xy_indices;

    is_subgroup_ = true;
    active_dim_ = new_dim;
    active_indices_ = std::move(active_indices);
    frozen_config_ = std::move(new_frozen);
    mimic_rules_ = std::move(mimic_rules);
    is_periodic_ = std::move(new_periodic);
    weights_ = std::move(new_weights);
    base_xy_ = base_xy_indices;
    rebuild_active_bounds_();
    if (changed) roadmap_built_ = false;
  }

  void set_full_body(std::vector<int> periodic_active_indices = {},
                     std::vector<double> joint_weights = {},
                     std::array<int, 2> base_xy_indices = {0, 1}) {
    is_subgroup_ = false;
    active_dim_ = static_cast<int>(kDim);
    active_indices_.resize(kDim);
    std::iota(active_indices_.begin(), active_indices_.end(), 0);
    frozen_config_.assign(kDim, 0.0f);
    mimic_rules_.clear();
    is_periodic_.assign(kDim, 0);
    for (int p : periodic_active_indices) {
      if (p < 0 || p >= active_dim_)
        throw std::invalid_argument(
            "set_full_body: periodic index out of range.");
      is_periodic_[static_cast<std::size_t>(p)] = 1;
    }
    weights_.assign(kDim, 1.0f);
    if (!joint_weights.empty()) {
      if (static_cast<int>(joint_weights.size()) != active_dim_)
        throw std::invalid_argument(
            "set_full_body: joint_weights length must match dimension.");
      for (int i = 0; i < active_dim_; ++i)
        weights_[static_cast<std::size_t>(i)] =
            static_cast<float>(joint_weights[i]);
    }
    base_xy_ = base_xy_indices;
    rebuild_active_bounds_();
    roadmap_built_ = false;
  }

  void reset_roadmap() {
    roadmap_built_ = false;
    vertices_.clear();
    vertex_valid_.clear();
    vertex_clearance_.clear();
    adj_.clear();
    edges_.clear();
    vertices_revalidated_epoch_ = 0;
    clearance_epoch_ = 0;
  }

  // ── Direct validation & simplification utilities ──────────────────

  auto validate(const Eigen::VectorXd& config) const -> bool {
    check_dim_(config.size(), "validate: config");
    std::array<float, kDim> full{};
    std::vector<float> act(static_cast<std::size_t>(active_dim_));
    for (int i = 0; i < active_dim_; ++i)
      act[i] = static_cast<float>(config[i]);
    expand_to_full_(act.data(), full.data());
    return validate_full_single_(full.data());
  }

  auto validate_batch(const Eigen::Ref<const PrmWaypoints>& configs,
                      int num_threads = 1) const
      -> Eigen::Matrix<bool, Eigen::Dynamic, 1> {
    const auto n = static_cast<std::size_t>(configs.rows());
    Eigen::Matrix<bool, Eigen::Dynamic, 1> result =
        Eigen::Matrix<bool, Eigen::Dynamic, 1>::Zero(configs.rows());
    if (n == 0) return result;
    check_dim_(configs.cols(), "validate_batch: configs");

    std::vector<float> flat(n * static_cast<std::size_t>(active_dim_));
    for (std::size_t i = 0; i < n; ++i) {
      for (int j = 0; j < active_dim_; ++j) {
        flat[i * static_cast<std::size_t>(active_dim_) +
             static_cast<std::size_t>(j)] =
            static_cast<float>(configs(static_cast<Eigen::Index>(i), j));
      }
    }
    std::vector<uint8_t> valid(n, 0);
    validate_active_batch_(flat.data(), n, valid.data(), num_threads);
    for (std::size_t i = 0; i < n; ++i)
      result[static_cast<Eigen::Index>(i)] = (valid[i] != 0);
    return result;
  }

  auto validate_edge_py(const Eigen::VectorXd& a, const Eigen::VectorXd& b,
                        int resolution = 64) const -> bool {
    check_dim_(a.size(), "validate_edge: a");
    check_dim_(b.size(), "validate_edge: b");
    std::vector<float> af(static_cast<std::size_t>(active_dim_));
    std::vector<float> bf(static_cast<std::size_t>(active_dim_));
    for (int i = 0; i < active_dim_; ++i) {
      af[i] = static_cast<float>(a[i]);
      bf[i] = static_cast<float>(b[i]);
    }
    return validate_edge_(af.data(), bf.data(), resolution);
  }

  // ── Main diverse planning entry point ─────────────────────────────

  auto plan_diverse(const Eigen::VectorXd& start, const Eigen::VectorXd& goal,
                    const DiversePrmConfig& cfg,
                    std::optional<Eigen::VectorXd> home_config = std::nullopt)
      -> DiversePlanResult {
    check_dim_(start.size(), "plan_diverse: start");
    check_dim_(goal.size(), "plan_diverse: goal");
    if (home_config) check_dim_(home_config->size(), "plan_diverse: home");
    if (cfg.max_paths < 1)
      throw std::invalid_argument("plan_diverse: max_paths must be >= 1.");
    if (cfg.check_resolution < 1)
      throw std::invalid_argument(
          "plan_diverse: check_resolution must be >= 1.");

    const auto t0 = std::chrono::steady_clock::now();
    DiversePlanResult res;

    const int threads = std::max(1, cfg.num_threads);
    std::vector<float> q_start(static_cast<std::size_t>(active_dim_));
    std::vector<float> q_goal(static_cast<std::size_t>(active_dim_));
    std::vector<float> q_home(static_cast<std::size_t>(active_dim_));
    for (int i = 0; i < active_dim_; ++i) {
      q_start[i] = wrap_if_periodic_(i, static_cast<float>(start[i]));
      q_goal[i] = wrap_if_periodic_(i, static_cast<float>(goal[i]));
      q_home[i] = home_config ? wrap_if_periodic_(
                                    i, static_cast<float>((*home_config)[i]))
                              : q_goal[i];
    }

    // Validate endpoints against current environment.
    {
      std::array<float, kDim> full_s{}, full_g{};
      expand_to_full_(q_start.data(), full_s.data());
      expand_to_full_(q_goal.data(), full_g.data());
      if (!validate_full_single_(full_s.data()) ||
          !validate_full_single_(full_g.data())) {
        res.planning_time_ns = elapsed_ns_(t0);
        return res;
      }
    }

    // Build or lazily revalidate the persistent roadmap for this episode.
    const bool goal_shifted =
        roadmap_built_ &&
        (last_goal_.size() != q_goal.size() ||
         weighted_dist_(last_goal_.data(), q_goal.data()) > 1.0f);
    if (!roadmap_built_ || goal_shifted ||
        static_cast<int>(vertex_valid_.size()) < cfg.num_samples / 2) {
      build_roadmap_(q_start, q_goal, q_home, cfg, threads);
      last_goal_ = q_goal;
    } else if (vertices_revalidated_epoch_ != env_epoch_) {
      revalidate_roadmap_vertices_(q_start, q_goal, q_home, cfg, threads);
    }
    ensure_vertex_clearances_(threads);

    const int n_road = static_cast<int>(vertex_valid_.size());
    int valid_cnt = 0;
    for (uint8_t v : vertex_valid_) valid_cnt += (v != 0);
    res.roadmap_nodes = n_road;
    res.valid_nodes = valid_cnt;

    int edges_checked_this_query = 0;
    int lazy_iters_this_query = 0;

    // 1) Check direct straight-line connection start -> goal first.
    const bool direct_valid =
        validate_edge_(q_start.data(), q_goal.data(), cfg.check_resolution);
    ++edges_checked_this_query;

    // Connect start and goal to their nearest valid roadmap vertices.
    QueryLinks start_links = connect_query_point_(
        q_start.data(), cfg.k_neighbors, cfg.check_resolution, threads,
        edges_checked_this_query);
    QueryLinks goal_links = connect_query_point_(q_goal.data(), cfg.k_neighbors,
                                                 cfg.check_resolution, threads,
                                                 edges_checked_this_query);

    // If either endpoint failed to attach to the roadmap (and no direct line),
    // inject focused bridge milestones around start, goal, and the corridor.
    if (!direct_valid && (start_links.empty() || goal_links.empty())) {
      add_bridge_samples_(q_start, q_goal, q_home, cfg, threads, 256);
      ensure_vertex_clearances_(threads);
      start_links = connect_query_point_(q_start.data(), cfg.k_neighbors + 8,
                                         cfg.check_resolution, threads,
                                         edges_checked_this_query);
      goal_links = connect_query_point_(q_goal.data(), cfg.k_neighbors + 8,
                                        cfg.check_resolution, threads,
                                        edges_checked_this_query);
    }

    // 2) Path 0: shortest clearance-aware valid path.
    using PathVec = std::vector<std::vector<float>>;
    std::vector<PathVec> accepted_paths;
    std::vector<double> accepted_costs;
    std::vector<std::vector<std::array<float, 2>>> accepted_xy_samples;
    std::vector<PathVec> accepted_body_samples;

    const float canon_clr_w = std::max(0.0f, cfg.clearance_weight);
    const float canon_clr_m = std::max(0.0f, cfg.clearance_margin);
    const float canon_short_clr =
        (canon_clr_w > 0.0f) ? canon_clr_m * 0.85f : 0.0f;

    PathVec p0;
    bool use_direct = direct_valid;
    if (direct_valid && canon_clr_w > 0.0f && !env_.distance_grids.empty() &&
        !start_links.empty() && !goal_links.empty()) {
      const float end_clr = std::min(eval_clearance_single_(q_start.data()),
                                     eval_clearance_single_(q_goal.data()));
      const float dir_clr =
          eval_edge_min_clearance_(q_start.data(), q_goal.data());
      if (dir_clr < std::min(end_clr, canon_clr_m * 0.75f)) {
        // Direct chord grazes an obstacle corner; try a clearance-safe detour.
        std::vector<uint8_t> no_vblock(vertex_valid_.size(), 0);
        std::vector<uint8_t> no_eblock(edges_.size(), 0);
        PathVec safe_p0;
        if (lazy_astar_(q_start, q_goal, start_links, goal_links, no_vblock,
                        no_eblock, cfg, threads, safe_p0,
                        edges_checked_this_query, lazy_iters_this_query,
                        canon_clr_w, canon_clr_m)) {
          shortcut_path_(safe_p0, cfg.shortcut_passes, cfg.check_resolution,
                         threads, edges_checked_this_query,
                         /*preserve_homotopy=*/false, canon_short_clr);
          const double dir_len = weighted_dist_(q_start.data(), q_goal.data());
          if (path_length_(safe_p0) <= 1.35 * std::max(dir_len, 0.25)) {
            p0 = std::move(safe_p0);
            use_direct = false;
          }
        }
      }
    }
    if (use_direct) {
      p0 = {q_start, q_goal};
    } else if (p0.empty()) {
      std::vector<uint8_t> no_vblock(vertex_valid_.size(), 0);
      std::vector<uint8_t> no_eblock(edges_.size(), 0);
      bool ok =
          lazy_astar_(q_start, q_goal, start_links, goal_links, no_vblock,
                      no_eblock, cfg, threads, p0, edges_checked_this_query,
                      lazy_iters_this_query, canon_clr_w, canon_clr_m);
      if (!ok) {
        // One replenishment pass biased along the corridor + blocked frontier.
        add_bridge_samples_(q_start, q_goal, q_home, cfg, threads, 512);
        ensure_vertex_clearances_(threads);
        start_links = connect_query_point_(q_start.data(), cfg.k_neighbors + 12,
                                           cfg.check_resolution, threads,
                                           edges_checked_this_query);
        goal_links = connect_query_point_(q_goal.data(), cfg.k_neighbors + 12,
                                          cfg.check_resolution, threads,
                                          edges_checked_this_query);
        no_vblock.assign(vertex_valid_.size(), 0);
        no_eblock.assign(edges_.size(), 0);
        ok = lazy_astar_(q_start, q_goal, start_links, goal_links, no_vblock,
                         no_eblock, cfg, threads, p0, edges_checked_this_query,
                         lazy_iters_this_query, canon_clr_w, canon_clr_m);
      }
      if (!ok) {
        res.roadmap_nodes = static_cast<int>(vertex_valid_.size());
        res.edges_validated = edges_checked_this_query;
        res.lazy_iterations = lazy_iters_this_query;
        res.planning_time_ns = elapsed_ns_(t0);
        return res;
      }
      shortcut_path_(p0, cfg.shortcut_passes, cfg.check_resolution, threads,
                     edges_checked_this_query, /*preserve_homotopy=*/false,
                     canon_short_clr);
    }

    // Ensure exact endpoints and no > 0.95*pi periodic jumps.
    clean_path_endpoints_(p0, q_start, q_goal);
    const double cost0 = path_length_(p0);
    accepted_paths.push_back(p0);
    accepted_costs.push_back(cost0);
    accepted_xy_samples.push_back(resample_xy_(p0, 24));
    accepted_body_samples.push_back(resample_body_(p0, cfg.uvd_samples));

    // 3) Paths 1 .. max_paths - 1 via localized Voss et al. blocking,
    //    farthest-point passage pinning, homotopy-preserving shortcutting,
    //    UVD non-deformability, and Fréchet separation.
    if (cfg.max_paths > 1 && !start_links.empty() && !goal_links.empty()) {
      const float base_sg_dist = xy_dist_(q_start.data(), q_goal.data());
      const float end_clear = std::min(0.65f, 0.25f * base_sg_dist);

      auto append_window_balls = [&](const PathVec& path, float f_lo,
                                     float f_hi, float radius,
                                     std::vector<Ball>& dst) {
        const auto pts = resample_xy_(path, 21);
        const std::size_t m = pts.size();
        for (std::size_t i = 0; i < m; ++i) {
          const float frac =
              (m > 1) ? static_cast<float>(i) / static_cast<float>(m - 1)
                      : 0.5f;
          if (frac < f_lo - 1e-4f || frac > f_hi + 1e-4f) continue;
          const float ds = std::hypot(pts[i][0] - q_start[base_xy_[0]],
                                      pts[i][1] - q_start[base_xy_[1]]);
          const float dg = std::hypot(pts[i][0] - q_goal[base_xy_[0]],
                                      pts[i][1] - q_goal[base_xy_[1]]);
          if (std::min(ds, dg) <= end_clear + 0.15f) continue;
          dst.push_back({pts[i][0], pts[i][1], radius});
        }
      };

      // Pin a narrow cluster of blocking balls around the point on `path` that
      // sits farthest from `other_xy` (its passage bottleneck / bifurcation
      // apex), leaving shared entrance/exit hallways open.
      auto pin_passage_balls =
          [&](const std::vector<std::array<float, 2>>& p_xy,
              const std::vector<std::array<float, 2>>& ref_xy, float radius,
              std::vector<Ball>& dst) {
            const std::size_t m = p_xy.size();
            std::size_t best_i = m / 2;
            float best_d2 = -1.0f;
            for (std::size_t i = 2; i + 2 < m; ++i) {
              const float ds = std::hypot(p_xy[i][0] - q_start[base_xy_[0]],
                                          p_xy[i][1] - q_start[base_xy_[1]]);
              const float dg = std::hypot(p_xy[i][0] - q_goal[base_xy_[0]],
                                          p_xy[i][1] - q_goal[base_xy_[1]]);
              if (std::min(ds, dg) <= end_clear + 0.20f) continue;
              float min_ref2 = std::numeric_limits<float>::infinity();
              for (const auto& rp : ref_xy) {
                const float dx = p_xy[i][0] - rp[0];
                const float dy = p_xy[i][1] - rp[1];
                min_ref2 = std::min(min_ref2, dx * dx + dy * dy);
              }
              if (min_ref2 > best_d2) {
                best_d2 = min_ref2;
                best_i = i;
              }
            }
            for (int delta : {-1, 0, 1}) {
              const int idx = std::clamp(static_cast<int>(best_i) + delta, 1,
                                         static_cast<int>(m) - 2);
              dst.push_back({p_xy[static_cast<std::size_t>(idx)][0],
                             p_xy[static_cast<std::size_t>(idx)][1], radius});
            }
          };

      // Helper to run one blocked lazy A* + homotopy-preserving shortcut + UVD
      // check. Returns: 1 = accepted new class, 0 = collapsed (cand_raw
      // filled), -1 = disconnected/too long.
      auto try_blocked_search = [&](const std::vector<Ball>& raw_balls,
                                    PathVec& out_cand_raw,
                                    int& collapsed_idx) -> int {
        collapsed_idx = -1;
        std::vector<Ball> active_balls;
        active_balls.reserve(raw_balls.size());
        for (const auto& b : raw_balls) {
          const float ds = std::hypot(b.x - q_start[base_xy_[0]],
                                      b.y - q_start[base_xy_[1]]);
          const float dg =
              std::hypot(b.x - q_goal[base_xy_[0]], b.y - q_goal[base_xy_[1]]);
          const float max_r = std::min(ds, dg) - end_clear;
          if (max_r >= 0.20f) {
            active_balls.push_back({b.x, b.y, std::min(b.r, max_r)});
          }
        }
        if (active_balls.empty()) return -1;

        const std::size_t nv = vertex_valid_.size();
        const std::size_t ne = edges_.size();
        std::vector<uint8_t> v_blocked(nv, 0);
        std::vector<uint8_t> e_blocked(ne, 0);

        for (std::size_t i = 0; i < nv; ++i) {
          if (!vertex_valid_[i]) continue;
          const float* q = vertex_ptr_(i);
          const float vx = q[base_xy_[0]];
          const float vy = q[base_xy_[1]];
          for (const auto& b : active_balls) {
            const float dx = vx - b.x;
            const float dy = vy - b.y;
            if (dx * dx + dy * dy < b.r * b.r) {
              v_blocked[i] = 1;
              break;
            }
          }
        }
        for (std::size_t e = 0; e < ne; ++e) {
          const auto& ed = edges_[e];
          if (v_blocked[ed.u] || v_blocked[ed.v]) {
            e_blocked[e] = 1;
            continue;
          }
          const float* qu = vertex_ptr_(ed.u);
          const float* qv = vertex_ptr_(ed.v);
          const float ux = qu[base_xy_[0]], uy = qu[base_xy_[1]];
          const float vx = qv[base_xy_[0]], vy = qv[base_xy_[1]];
          for (const auto& b : active_balls) {
            if (point_segment_dist_sq_2d_(b.x, b.y, ux, uy, vx, vy) <
                b.r * b.r) {
              e_blocked[e] = 1;
              break;
            }
          }
        }

        QueryLinks filtered_start;
        filtered_start.reserve(start_links.size());
        for (const auto& sl : start_links) {
          if (v_blocked[static_cast<std::size_t>(sl.node)]) continue;
          const float* qv = vertex_ptr_(static_cast<std::size_t>(sl.node));
          bool hit = false;
          for (const auto& b : active_balls) {
            if (point_segment_dist_sq_2d_(b.x, b.y, q_start[base_xy_[0]],
                                          q_start[base_xy_[1]], qv[base_xy_[0]],
                                          qv[base_xy_[1]]) < b.r * b.r) {
              hit = true;
              break;
            }
          }
          if (!hit) filtered_start.push_back(sl);
        }
        QueryLinks filtered_goal;
        filtered_goal.reserve(goal_links.size());
        for (const auto& gl : goal_links) {
          if (v_blocked[static_cast<std::size_t>(gl.node)]) continue;
          const float* qu = vertex_ptr_(static_cast<std::size_t>(gl.node));
          bool hit = false;
          for (const auto& b : active_balls) {
            if (point_segment_dist_sq_2d_(b.x, b.y, qu[base_xy_[0]],
                                          qu[base_xy_[1]], q_goal[base_xy_[0]],
                                          q_goal[base_xy_[1]]) < b.r * b.r) {
              hit = true;
              break;
            }
          }
          if (!hit) filtered_goal.push_back(gl);
        }

        PathVec cand;
        const bool ok =
            !filtered_start.empty() && !filtered_goal.empty() &&
            lazy_astar_(q_start, q_goal, filtered_start, filtered_goal,
                        v_blocked, e_blocked, cfg, threads, cand,
                        edges_checked_this_query, lazy_iters_this_query,
                        canon_clr_w, canon_clr_m);
        if (!ok) return -1;

        out_cand_raw = cand;
        shortcut_path_(cand, cfg.shortcut_passes, cfg.check_resolution, threads,
                       edges_checked_this_query,
                       /*preserve_homotopy=*/true, canon_short_clr);
        clean_path_endpoints_(cand, q_start, q_goal);

        const double cand_cost = path_length_(cand);
        if (cost0 > 1e-6 && cand_cost > cfg.max_detour_ratio * cost0) {
          return -1;
        }

        const auto cand_xy = resample_xy_(cand, 24);
        const auto cand_body = resample_body_(cand, cfg.uvd_samples);

        for (std::size_t k = 0; k < accepted_paths.size(); ++k) {
          const float f_xy =
              discrete_frechet_xy_(cand_xy, accepted_xy_samples[k]);
          const float f_body =
              discrete_frechet_body_(cand_body, accepted_body_samples[k]);
          if (f_xy < cfg.min_frechet_xy && f_body < cfg.min_frechet_body) {
            collapsed_idx = static_cast<int>(k);
            return 0;
          }
          if (cfg.require_uvd_distinct &&
              is_uvd_deformable_(cand_body, accepted_body_samples[k],
                                 cfg.check_resolution, threads,
                                 edges_checked_this_query)) {
            collapsed_idx = static_cast<int>(k);
            return 0;
          }
        }

        accepted_paths.push_back(std::move(cand));
        accepted_costs.push_back(cand_cost);
        accepted_xy_samples.push_back(std::move(cand_xy));
        accepted_body_samples.push_back(std::move(cand_body));
        return 1;
      };

      std::vector<Ball> pinned_balls;
      // Probe windows along p0 when searching for the first bifurcation (slot
      // 1): localized windows keep shared entrance/exit hallways open (e.g.
      // AP-2), while wider windows cover wide open-space obstacles.
      const std::array<std::array<float, 3>, 6> p0_probes = {{
          {0.40f, 0.60f, 1.00f},
          {0.28f, 0.44f, 1.05f},
          {0.56f, 0.72f, 1.05f},
          {0.22f, 0.78f, 1.25f},
          {0.20f, 0.30f, 1.00f},
          {0.70f, 0.80f, 1.00f},
      }};

      for (int slot = 1; slot < cfg.max_paths; ++slot) {
        bool found_slot = false;
        std::vector<Ball> temp_balls;

        if (slot == 1) {
          for (int probe = 0;
               probe < std::min<int>(cfg.max_block_attempts,
                                     static_cast<int>(p0_probes.size()));
               ++probe) {
            std::vector<Ball> balls;
            const auto& pr = p0_probes[static_cast<std::size_t>(probe)];
            append_window_balls(accepted_paths[0], pr[0], pr[1],
                                cfg.block_radius * pr[2], balls);
            for (const auto& tb : temp_balls) balls.push_back(tb);
            PathVec cand_raw;
            int collapsed = -1;
            const int status = try_blocked_search(balls, cand_raw, collapsed);
            if (status == 1) {
              // Pin both p0 and p1 at their respective points farthest from
              // each other.
              pin_passage_balls(accepted_xy_samples[0], accepted_xy_samples[1],
                                cfg.block_radius, pinned_balls);
              pin_passage_balls(accepted_xy_samples[1], accepted_xy_samples[0],
                                cfg.block_radius, pinned_balls);
              found_slot = true;
              break;
            }
            if (status == 0) {
              // Collapsed in open space: block the raw detour midpoint too.
              append_window_balls(cand_raw, 0.42f, 0.58f,
                                  cfg.block_radius * 1.15f, temp_balls);
            }
          }
        } else {
          float radius_scale = 1.0f;
          for (int attempt = 0; attempt < cfg.max_block_attempts; ++attempt) {
            std::vector<Ball> balls;
            balls.reserve(pinned_balls.size() + temp_balls.size());
            for (const auto& b : pinned_balls) {
              balls.push_back({b.x, b.y, b.r * radius_scale});
            }
            for (const auto& tb : temp_balls) balls.push_back(tb);
            PathVec cand_raw;
            int collapsed = -1;
            const int status = try_blocked_search(balls, cand_raw, collapsed);
            if (status == 1) {
              // Pin the newly accepted path at its point farthest from p0.
              pin_passage_balls(accepted_xy_samples.back(),
                                accepted_xy_samples[0], cfg.block_radius,
                                pinned_balls);
              found_slot = true;
              break;
            }
            if (status == -1) {
              if (radius_scale > 0.70f && attempt == 0) {
                radius_scale = 0.65f;
                continue;
              }
              break;
            }
            // Collapsed onto accepted_paths[collapsed]: block both the raw
            // detour and widen the collapsed class slightly.
            append_window_balls(cand_raw, 0.35f, 0.65f,
                                cfg.block_radius * radius_scale, temp_balls);
            if (collapsed >= 0 &&
                collapsed < static_cast<int>(accepted_paths.size())) {
              append_window_balls(
                  accepted_paths[static_cast<std::size_t>(collapsed)], 0.35f,
                  0.65f, cfg.block_radius * radius_scale * 1.15f, temp_balls);
            }
            radius_scale *= 1.35f;
            if (radius_scale > 2.8f) break;
          }
        }

        if (!found_slot) break;
      }
    }

    // Sort accepted paths by ascending path cost (shortest first).
    std::vector<std::size_t> order(accepted_paths.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return accepted_costs[a] < accepted_costs[b];
    });

    std::vector<PathVec> sorted_paths;
    std::vector<double> sorted_costs;
    std::vector<std::vector<std::array<float, 2>>> sorted_xy;
    sorted_paths.reserve(order.size());
    sorted_costs.reserve(order.size());
    sorted_xy.reserve(order.size());
    res.solved = true;
    res.paths.reserve(order.size());
    res.path_costs.reserve(order.size());
    for (std::size_t idx : order) {
      sorted_paths.push_back(accepted_paths[idx]);
      sorted_costs.push_back(accepted_costs[idx]);
      sorted_xy.push_back(accepted_xy_samples[idx]);
      res.paths.push_back(
          to_eigen_waypoints_(accepted_paths[idx], start, goal));
      res.path_costs.push_back(accepted_costs[idx]);
    }

    if (cfg.num_particles > 0) {
      std::vector<PathVec> p_paths;
      std::vector<int> p_groups;
      generate_particles_(q_start, q_goal, q_home, start_links, goal_links,
                          sorted_paths, sorted_costs, sorted_xy, cfg, threads,
                          edges_checked_this_query, lazy_iters_this_query,
                          p_paths, p_groups);
      res.particle_paths.reserve(p_paths.size());
      for (const auto& pp : p_paths) {
        res.particle_paths.push_back(to_eigen_waypoints_(pp, start, goal));
      }
      res.particle_groups = std::move(p_groups);
    }

    res.roadmap_nodes = static_cast<int>(vertex_valid_.size());
    int final_valid = 0;
    for (uint8_t v : vertex_valid_) final_valid += (v != 0);
    res.valid_nodes = final_valid;
    res.edges_validated = edges_checked_this_query;
    res.lazy_iterations = lazy_iters_this_query;
    res.planning_time_ns = elapsed_ns_(t0);
    return res;
  }

 private:
  struct Edge {
    int u = 0;
    int v = 0;
    float length = 0.0f;
    uint64_t validated_epoch = 0;
    uint8_t valid = 0;
  };

  struct AdjEntry {
    int neighbor = 0;
    int edge_id = 0;
    float length = 0.0f;
  };

  struct QueryLink {
    int node = 0;
    float length = 0.0f;
  };
  using QueryLinks = std::vector<QueryLink>;

  struct Ball {
    float x = 0.0f;
    float y = 0.0f;
    float r = 0.0f;
  };

  // Deterministic fast PRNG (SplitMix64 + Xoshiro256**).
  struct Rng {
    uint64_t s[4]{};
    explicit Rng(uint64_t seed) {
      uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
      for (int i = 0; i < 4; ++i) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s[i] = z ^ (z >> 31);
        z += 0x9e3779b97f4a7c15ULL;
      }
    }
    static uint64_t rotl(uint64_t x, int k) {
      return (x << k) | (x >> (64 - k));
    }
    uint64_t next_u64() {
      const uint64_t res = rotl(s[1] * 5, 7) * 9;
      const uint64_t t = s[1] << 17;
      s[2] ^= s[0];
      s[3] ^= s[1];
      s[1] ^= s[2];
      s[0] ^= s[3];
      s[2] ^= t;
      s[3] = rotl(s[3], 45);
      return res;
    }
    float uniform01() {
      return static_cast<float>((next_u64() >> 40) * (1.0 / 16777216.0));
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * uniform01(); }
    float normal() {
      const float u1 = std::max(1e-7f, uniform01());
      const float u2 = uniform01();
      return std::sqrt(-2.0f * std::log(u1)) *
             std::cos(6.28318530717958647692f * u2);
    }
  };

  static float halton_(uint32_t index, uint32_t base) {
    float f = 1.0f;
    float r = 0.0f;
    uint32_t i = index;
    while (i > 0) {
      f /= static_cast<float>(base);
      r += f * static_cast<float>(i % base);
      i /= base;
    }
    return r;
  }

  static constexpr float kPi = 3.14159265358979323846f;
  static constexpr float kTwoPi = 6.28318530717958647692f;

  static inline float wrap_angle_(float d) noexcept {
    if (d > kPi || d <= -kPi) {
      d -= kTwoPi * std::floor((d + kPi) * (1.0f / kTwoPi));
    }
    return d;
  }

  /// Fast angle difference when a and b are already in [-pi, pi].
  static inline float wrap_diff_(float d) noexcept {
    if (d > kPi)
      d -= kTwoPi;
    else if (d < -kPi)
      d += kTwoPi;
    return d;
  }

  float wrap_if_periodic_(int active_j, float val) const noexcept {
    return is_periodic_[static_cast<std::size_t>(active_j)] ? wrap_angle_(val)
                                                            : val;
  }

  static int64_t elapsed_ns_(
      const std::chrono::steady_clock::time_point& t0) noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now() - t0)
        .count();
  }

  void sync_env_() { env_ = VampEnv(float_env_); }

  void check_dim_(Eigen::Index n, const char* what) const {
    if (n != active_dim_) {
      throw std::invalid_argument(std::string(what) + " has " +
                                  std::to_string(n) + " entries, expected " +
                                  std::to_string(active_dim_) + ".");
    }
  }

  void reset_active_metadata_() {
    active_indices_.resize(kDim);
    std::iota(active_indices_.begin(), active_indices_.end(), 0);
    frozen_config_.assign(kDim, 0.0f);
    mimic_rules_.clear();
    is_periodic_.assign(kDim, 0);
    weights_.assign(kDim, 1.0f);
    base_xy_ = {0, 1};
    rebuild_active_bounds_();
  }

  void rebuild_active_bounds_() {
    active_lo_.resize(static_cast<std::size_t>(active_dim_));
    active_hi_.resize(static_cast<std::size_t>(active_dim_));
    for (int i = 0; i < active_dim_; ++i) {
      const int full_j = is_subgroup_ ? active_indices_[i] : i;
      active_lo_[static_cast<std::size_t>(i)] =
          static_cast<float>(joint_limits_.first[full_j]);
      active_hi_[static_cast<std::size_t>(i)] =
          static_cast<float>(joint_limits_.second[full_j]);
    }
  }

  void expand_to_full_(const float* active, float* full) const noexcept {
    if (is_subgroup_) {
      for (std::size_t d = 0; d < kDim; ++d) full[d] = frozen_config_[d];
      for (int i = 0; i < active_dim_; ++i)
        full[active_indices_[i]] = active[i];
      for (const auto& m : mimic_rules_) {
        full[m.follower_full_idx] =
            m.multiplier * active[m.leader_active_idx] + m.offset;
      }
    } else {
      for (std::size_t d = 0; d < kDim; ++d) full[d] = active[d];
    }
  }

  auto validate_full_single_(const float* full) const noexcept -> bool {
    alignas(vamp::FloatVectorAlignment) std::array<float, kDim * kRake> buf{};
    for (std::size_t d = 0; d < kDim; ++d) {
      const float v = full[d];
      for (std::size_t lane = 0; lane < kRake; ++lane)
        buf[d * kRake + lane] = v;
    }
    typename Robot::template ConfigurationBlock<kRake> block(buf.data());
    return env_.attachments ? Robot::template fkcc_attach<kRake>(env_, block)
                            : Robot::template fkcc<kRake>(env_, block);
  }

  void validate_active_batch_(const float* active_flat, std::size_t count,
                              uint8_t* out_valid, int num_threads) const {
    if (count == 0) return;
    const std::size_t n_blocks = (count + kRake - 1) / kRake;
    const int use_threads = (n_blocks >= 4) ? std::max(1, num_threads) : 1;

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) \
    num_threads(use_threads) if (use_threads > 1)
#endif
    for (std::size_t b = 0; b < n_blocks; ++b) {
      const std::size_t i0 = b * kRake;
      const std::size_t chunk = std::min(kRake, count - i0);
      alignas(vamp::FloatVectorAlignment) std::array<float, kDim * kRake> buf{};
      std::array<std::array<float, kDim>, kRake> fulls{};

      for (std::size_t lane = 0; lane < chunk; ++lane) {
        expand_to_full_(
            active_flat + (i0 + lane) * static_cast<std::size_t>(active_dim_),
            fulls[lane].data());
      }
      for (std::size_t lane = chunk; lane < kRake; ++lane) {
        fulls[lane] = fulls[0];
      }
      for (std::size_t d = 0; d < kDim; ++d) {
        for (std::size_t lane = 0; lane < kRake; ++lane) {
          buf[d * kRake + lane] = fulls[lane][d];
        }
      }
      typename Robot::template ConfigurationBlock<kRake> block(buf.data());
      const bool ok = env_.attachments
                          ? Robot::template fkcc_attach<kRake>(env_, block)
                          : Robot::template fkcc<kRake>(env_, block);
      if (ok) {
        for (std::size_t lane = 0; lane < chunk; ++lane)
          out_valid[i0 + lane] = 1;
      } else {
        for (std::size_t lane = 0; lane < chunk; ++lane) {
          out_valid[i0 + lane] =
              validate_full_single_(fulls[lane].data()) ? 1 : 0;
        }
      }
    }
  }

  /// VAMP 8-wide multi-resolution rake edge validator with exact linear mimic
  /// expansion and shortest-arc periodic interpolation.
  auto validate_edge_(const float* a, const float* b,
                      int resolution) const noexcept -> bool {
    std::array<float, kDim> start_full{};
    std::array<float, kDim> diff_full{};
    expand_to_full_(a, start_full.data());

    if (is_subgroup_) {
      for (int i = 0; i < active_dim_; ++i) {
        const float d = is_periodic_[static_cast<std::size_t>(i)]
                            ? wrap_angle_(b[i] - a[i])
                            : (b[i] - a[i]);
        diff_full[active_indices_[i]] = d;
      }
      for (const auto& m : mimic_rules_) {
        const float dl =
            is_periodic_[static_cast<std::size_t>(m.leader_active_idx)]
                ? wrap_angle_(b[m.leader_active_idx] - a[m.leader_active_idx])
                : (b[m.leader_active_idx] - a[m.leader_active_idx]);
        diff_full[m.follower_full_idx] = m.multiplier * dl;
      }
    } else {
      for (int i = 0; i < active_dim_; ++i) {
        diff_full[static_cast<std::size_t>(i)] =
            is_periodic_[static_cast<std::size_t>(i)] ? wrap_angle_(b[i] - a[i])
                                                      : (b[i] - a[i]);
      }
    }

    float dist_sq = 0.0f;
    for (std::size_t d = 0; d < kDim; ++d)
      dist_sq += diff_full[d] * diff_full[d];
    const float full_dist = std::sqrt(dist_sq);
    if (full_dist <= 1e-8f) return validate_full_single_(start_full.data());

    const auto percents =
        vamp::FloatVector<kRake>(vamp::planning::Percents<kRake>::percents);
    typename Robot::template ConfigurationBlock<kRake> block;
    for (std::size_t d = 0; d < kDim; ++d) {
      block[d] = vamp::FloatVector<kRake>(start_full[d]) +
                 vamp::FloatVector<kRake>(diff_full[d]) * percents;
    }

    const std::size_t n = static_cast<std::size_t>(
        std::max(std::ceil(full_dist / static_cast<float>(kRake) *
                           static_cast<float>(resolution)),
                 1.0f));
    bool valid = env_.attachments
                     ? Robot::template fkcc_attach<kRake>(env_, block)
                     : Robot::template fkcc<kRake>(env_, block);
    if (!valid || n == 1) return valid;

    const float inv = 1.0f / static_cast<float>(kRake * n);
    std::array<vamp::FloatVector<kRake>, kDim> backstep;
    for (std::size_t d = 0; d < kDim; ++d) {
      backstep[d] = vamp::FloatVector<kRake>(diff_full[d] * inv);
    }

    for (std::size_t i = 1; i < n; ++i) {
      for (std::size_t d = 0; d < kDim; ++d) {
        block[d] = block[d] - backstep[d];
      }
      valid = env_.attachments ? Robot::template fkcc_attach<kRake>(env_, block)
                               : Robot::template fkcc<kRake>(env_, block);
      if (!valid) return false;
    }
    return true;
  }

  /// Evaluate exact 149-sphere minimum ESDF clearance (m) for up to kRake full
  /// configurations in one AVX2 pass (matches VAMP field 1 floor-free chassis).
  void eval_clearance_block_(const float* full_configs, int count,
                             float* out_clearances) const noexcept {
    if (count <= 0) return;
    if (env_.distance_grids.empty() && float_env_.spheres.empty()) {
      for (int l = 0; l < count; ++l) out_clearances[l] = 1.0f;
      return;
    }
    alignas(vamp::FloatVectorAlignment) std::array<float, kDim * kRake> buf{};
    for (std::size_t d = 0; d < kDim; ++d) {
      for (int l = 0; l < static_cast<int>(kRake); ++l) {
        const int src = (l < count) ? l : (count - 1);
        buf[d * kRake + static_cast<std::size_t>(l)] =
            full_configs[static_cast<std::size_t>(src) * kDim + d];
      }
    }
    typename Robot::template ConfigurationBlock<kRake> block(buf.data());
    typename Robot::template Spheres<kRake> spheres;
    Robot::template sphere_fk<kRake>(block, spheres);

    vamp::FloatVector<kRake> min_clr(100.0f);
    if (!env_.distance_grids.empty()) {
      const auto& grid = env_.distance_grids[0];
      const std::size_t chassis_field = (grid.fields.size() > 1) ? 1 : 0;
      for (std::size_t s = 0; s < Robot::n_spheres; ++s) {
        const std::size_t fidx = (s < 3) ? chassis_field : 0;
        const auto clr = vamp::collision::sphere_distance_grid(
            grid, fidx, spheres.x[s], spheres.y[s], spheres.z[s], spheres.r[s]);
        min_clr = min_clr.blend(clr, clr < min_clr);
      }
    }
    const auto arr = min_clr.to_array();
    for (int l = 0; l < count; ++l) {
      out_clearances[l] = arr[static_cast<std::size_t>(l)];
    }
    if (!float_env_.spheres.empty()) {
      for (std::size_t s = 0; s < Robot::n_spheres; ++s) {
        const auto sx = spheres.x[s].to_array();
        const auto sy = spheres.y[s].to_array();
        const auto sz = spheres.z[s].to_array();
        const auto sr = spheres.r[s].to_array();
        for (int l = 0; l < count; ++l) {
          for (const auto& obs : float_env_.spheres) {
            const float dx = sx[static_cast<std::size_t>(l)] - obs.x;
            const float dy = sy[static_cast<std::size_t>(l)] - obs.y;
            const float dz = sz[static_cast<std::size_t>(l)] - obs.z;
            const float c = std::sqrt(dx * dx + dy * dy + dz * dz) -
                            sr[static_cast<std::size_t>(l)] - obs.r;
            if (c < out_clearances[l]) out_clearances[l] = c;
          }
        }
      }
    }
  }

  float eval_clearance_single_(const float* q_active) const noexcept {
    std::array<float, kDim> full{};
    expand_to_full_(q_active, full.data());
    float clr = 1.0f;
    eval_clearance_block_(full.data(), 1, &clr);
    return clr;
  }

  /// Evaluate minimum 149-sphere ESDF clearance across 8 evenly spaced interior
  /// points on segment a -> b in one single AVX2 batch.
  float eval_edge_min_clearance_(const float* a,
                                 const float* b) const noexcept {
    if (env_.distance_grids.empty() && float_env_.spheres.empty()) return 1.0f;
    std::array<float, kDim * kRake> fulls{};
    std::vector<float> q(static_cast<std::size_t>(active_dim_));
    for (std::size_t l = 0; l < kRake; ++l) {
      const float t = static_cast<float>(l + 1) / static_cast<float>(kRake + 1);
      interpolate_active_(a, b, t, q.data());
      expand_to_full_(q.data(), fulls.data() + l * kDim);
    }
    std::array<float, kRake> clrs{};
    eval_clearance_block_(fulls.data(), static_cast<int>(kRake), clrs.data());
    float m = clrs[0];
    for (std::size_t l = 1; l < kRake; ++l) m = std::min(m, clrs[l]);
    return m;
  }

  void ensure_vertex_clearances_(int threads) {
    const std::size_t nv = vertex_valid_.size();
    if (clearance_epoch_ == env_epoch_ && vertex_clearance_.size() == nv) {
      return;
    }
    vertex_clearance_.assign(nv, 0.0f);
    std::vector<std::size_t> valid_ids;
    valid_ids.reserve(nv);
    for (std::size_t i = 0; i < nv; ++i) {
      if (vertex_valid_[i]) valid_ids.push_back(i);
    }
    const std::size_t m = valid_ids.size();
    const std::size_t n_blocks = (m + kRake - 1) / kRake;
    const int use_threads = (threads > 1 && m >= 32) ? threads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) \
    num_threads(use_threads) if (use_threads > 1)
#endif
    for (std::size_t blk = 0; blk < n_blocks; ++blk) {
      const std::size_t i0 = blk * kRake;
      const int chunk = static_cast<int>(std::min(kRake, m - i0));
      std::array<float, kDim * kRake> fulls{};
      for (int l = 0; l < chunk; ++l) {
        expand_to_full_(
            vertex_ptr_(valid_ids[i0 + static_cast<std::size_t>(l)]),
            fulls.data() + static_cast<std::size_t>(l) * kDim);
      }
      std::array<float, kRake> clrs{};
      eval_clearance_block_(fulls.data(), chunk, clrs.data());
      for (int l = 0; l < chunk; ++l) {
        vertex_clearance_[valid_ids[i0 + static_cast<std::size_t>(l)]] =
            clrs[static_cast<std::size_t>(l)];
      }
    }
    clearance_epoch_ = env_epoch_;
  }

  static inline float clearance_mult_(float clr, float margin,
                                      float weight) noexcept {
    if (weight <= 0.0f || margin <= 1e-6f || clr >= margin) return 1.0f;
    const float deficit = std::clamp((margin - clr) / margin, 0.0f, 1.0f);
    return 1.0f + weight * deficit * deficit;
  }

  inline float weighted_dist_sq_(const float* a,
                                 const float* b) const noexcept {
    float sum = 0.0f;
    const int dim = active_dim_;
    const float* w = weights_.data();
    const uint8_t* per = is_periodic_.data();
    for (int i = 0; i < dim; ++i) {
      float d = b[i] - a[i];
      if (per[i]) d = wrap_diff_(d);
      const float wd = w[i] * d;
      sum += wd * wd;
    }
    return sum;
  }

  inline float weighted_dist_(const float* a, const float* b) const noexcept {
    return std::sqrt(weighted_dist_sq_(a, b));
  }

  /// Distance in base XY + non-periodic upper-body joints (excludes base
  /// heading theta so spatially adjacent narrow-aisle nodes connect regardless
  /// of heading).
  inline float xy_posture_dist_sq_(const float* a,
                                   const float* b) const noexcept {
    float sum = 0.0f;
    const int dim = active_dim_;
    const float* w = weights_.data();
    const uint8_t* per = is_periodic_.data();
    for (int i = 0; i < dim; ++i) {
      if (per[i]) continue;
      const float d = b[i] - a[i];
      const float wd = w[i] * d;
      sum += wd * wd;
    }
    return sum;
  }

  float xy_dist_(const float* a, const float* b) const noexcept {
    const float dx = b[base_xy_[0]] - a[base_xy_[0]];
    const float dy = b[base_xy_[1]] - a[base_xy_[1]];
    return std::hypot(dx, dy);
  }

  static float point_segment_dist_sq_2d_(float px, float py, float ax, float ay,
                                         float bx, float by) noexcept {
    const float abx = bx - ax;
    const float aby = by - ay;
    const float len_sq = abx * abx + aby * aby;
    if (len_sq <= 1e-12f) {
      const float dx = px - ax;
      const float dy = py - ay;
      return dx * dx + dy * dy;
    }
    const float t =
        std::clamp(((px - ax) * abx + (py - ay) * aby) / len_sq, 0.0f, 1.0f);
    const float cx = ax + t * abx;
    const float cy = ay + t * aby;
    const float dx = px - cx;
    const float dy = py - cy;
    return dx * dx + dy * dy;
  }

  void interpolate_active_(const float* a, const float* b, float t,
                           float* out) const noexcept {
    for (int i = 0; i < active_dim_; ++i) {
      const float d = is_periodic_[static_cast<std::size_t>(i)]
                          ? wrap_angle_(b[i] - a[i])
                          : (b[i] - a[i]);
      out[i] = wrap_if_periodic_(i, a[i] + t * d);
    }
  }

  const float* vertex_ptr_(std::size_t idx) const noexcept {
    return vertices_.data() + idx * static_cast<std::size_t>(active_dim_);
  }

  float* vertex_ptr_(std::size_t idx) noexcept {
    return vertices_.data() + idx * static_cast<std::size_t>(active_dim_);
  }

  /// Effective base XY sampling box (intersection of joint limits and ESDF
  /// box).
  void sampling_xy_box_(float& xlo, float& xhi, float& ylo,
                        float& yhi) const noexcept {
    xlo = active_lo_[static_cast<std::size_t>(base_xy_[0])];
    xhi = active_hi_[static_cast<std::size_t>(base_xy_[0])];
    ylo = active_lo_[static_cast<std::size_t>(base_xy_[1])];
    yhi = active_hi_[static_cast<std::size_t>(base_xy_[1])];
    if (has_grid_box_) {
      const float margin = 0.15f;
      xlo = std::max(xlo, grid_origin_[0] + margin);
      xhi = std::min(xhi, grid_upper_[0] - margin);
      ylo = std::max(ylo, grid_origin_[1] + margin);
      yhi = std::min(yhi, grid_upper_[1] - margin);
      if (xlo >= xhi) {
        xlo = grid_origin_[0];
        xhi = grid_upper_[0];
      }
      if (ylo >= yhi) {
        ylo = grid_origin_[1];
        yhi = grid_upper_[1];
      }
    }
  }

  /// Find active index corresponding to a full-body joint index (-1 if
  /// inactive).
  int active_index_of_full_(int full_j) const noexcept {
    if (!is_subgroup_)
      return (full_j >= 0 && full_j < active_dim_) ? full_j : -1;
    for (int i = 0; i < active_dim_; ++i) {
      if (active_indices_[i] == full_j) return i;
    }
    return -1;
  }

  /// Generate a stratified batch of candidate active configurations.
  void generate_candidates_(int count, const std::vector<float>& q_start,
                            const std::vector<float>& q_goal,
                            const std::vector<float>& q_home, bool bridge_mode,
                            uint32_t& halton_cursor, Rng& rng,
                            std::vector<float>& out) const {
    out.resize(static_cast<std::size_t>(count) *
               static_cast<std::size_t>(active_dim_));
    float xlo, xhi, ylo, yhi;
    sampling_xy_box_(xlo, xhi, ylo, yhi);

    // Special joint indices (Autolife: 2=theta, 3=ankle, 5=waist_pitch).
    const int idx_theta = active_index_of_full_(2);
    const int idx_ankle = active_index_of_full_(3);
    const int idx_wpitch = active_index_of_full_(5);

    const float sx = q_start[base_xy_[0]], sy = q_start[base_xy_[1]];
    const float gx = q_goal[base_xy_[0]], gy = q_goal[base_xy_[1]];
    const float cx = 0.5f * (sx + gx), cy = 0.5f * (sy + gy);
    const float half_span =
        std::max(1.5f, 0.75f * std::hypot(gx - sx, gy - sy));

    for (int i = 0; i < count; ++i) {
      float* q = out.data() + static_cast<std::size_t>(i) *
                                  static_cast<std::size_t>(active_dim_);
      const float mode = rng.uniform01();

      if (bridge_mode) {
        // Focused sampling around start, goal, and the corridor between them.
        float alpha = rng.uniform01();
        if (mode < 0.35f) {
          // Local ball around start
          for (int j = 0; j < active_dim_; ++j) {
            const float sig = (j == base_xy_[0] || j == base_xy_[1])
                                  ? 0.9f
                                  : (j == idx_theta ? 1.2f : 0.25f);
            q[j] = clamp_or_wrap_(j, q_start[j] + sig * rng.normal());
          }
        } else if (mode < 0.70f) {
          // Local ball around goal
          for (int j = 0; j < active_dim_; ++j) {
            const float sig = (j == base_xy_[0] || j == base_xy_[1])
                                  ? 0.9f
                                  : (j == idx_theta ? 1.2f : 0.25f);
            q[j] = clamp_or_wrap_(j, q_goal[j] + sig * rng.normal());
          }
        } else {
          // Corridor + crouched variants
          interpolate_active_(q_start.data(), q_goal.data(), alpha, q);
          q[base_xy_[0]] = std::clamp(
              q[base_xy_[0]] + half_span * 0.55f * rng.normal(), xlo, xhi);
          q[base_xy_[1]] = std::clamp(
              q[base_xy_[1]] + half_span * 0.55f * rng.normal(), ylo, yhi);
          if (idx_theta >= 0) q[idx_theta] = rng.uniform(-kPi, kPi);
          for (int j = 0; j < active_dim_; ++j) {
            if (j == base_xy_[0] || j == base_xy_[1] || j == idx_theta)
              continue;
            q[j] = clamp_or_wrap_(j, q[j] + 0.30f * rng.normal());
          }
          if (idx_ankle >= 0 && rng.uniform01() < 0.4f) {
            const float a_hi = std::min(active_hi_[idx_ankle], 1.25f);
            const float a_lo = std::max(active_lo_[idx_ankle], 0.15f);
            if (a_lo < a_hi) {
              q[idx_ankle] = rng.uniform(a_lo, a_hi);
              if (idx_wpitch >= 0) {
                q[idx_wpitch] = clamp_or_wrap_(
                    idx_wpitch, -q[idx_ankle] + 0.25f * rng.normal());
              }
            }
          }
        }
        continue;
      }

      if (mode < 0.60f) {
        // Transit-posture samples: Halton XY over the whole room, uniform
        // heading, posture blended among home / goal / start + crouched mode.
        ++halton_cursor;
        const float hx = halton_(halton_cursor, 2);
        const float hy = halton_(halton_cursor, 3);
        const float sub = rng.uniform01();
        const float alpha = rng.uniform01();
        if (sub < 0.35f) {
          for (int j = 0; j < active_dim_; ++j)
            q[j] = clamp_or_wrap_(j, q_home[j] + 0.08f * rng.normal());
        } else if (sub < 0.65f) {
          interpolate_active_(q_home.data(), q_goal.data(), alpha, q);
          for (int j = 0; j < active_dim_; ++j)
            q[j] = clamp_or_wrap_(j, q[j] + 0.12f * rng.normal());
        } else if (sub < 0.80f) {
          interpolate_active_(q_start.data(), q_goal.data(), alpha, q);
          for (int j = 0; j < active_dim_; ++j)
            q[j] = clamp_or_wrap_(j, q[j] + 0.14f * rng.normal());
        } else {
          // Crouched transit posture (for low beams and low doors).
          interpolate_active_(q_home.data(), q_goal.data(), alpha, q);
          for (int j = 0; j < active_dim_; ++j)
            q[j] = clamp_or_wrap_(j, q[j] + 0.12f * rng.normal());
          if (idx_ankle >= 0) {
            const float a_hi = std::min(active_hi_[idx_ankle], 1.25f);
            const float a_lo = std::max(active_lo_[idx_ankle], 0.15f);
            if (a_lo < a_hi) {
              q[idx_ankle] = rng.uniform(a_lo, a_hi);
              if (idx_wpitch >= 0) {
                q[idx_wpitch] = clamp_or_wrap_(
                    idx_wpitch, -q[idx_ankle] + 0.30f * rng.normal());
              }
            }
          }
        }
        q[base_xy_[0]] = xlo + (xhi - xlo) * hx;
        q[base_xy_[1]] = ylo + (yhi - ylo) * hy;
        if (idx_theta >= 0) {
          const float tm = rng.uniform01();
          if (tm < 0.25f) {
            q[idx_theta] =
                wrap_angle_(q_start[idx_theta] + 0.35f * rng.normal());
          } else if (tm < 0.45f) {
            q[idx_theta] =
                wrap_angle_(q_goal[idx_theta] + 0.35f * rng.normal());
          } else if (tm < 0.60f) {
            const float hdg = std::atan2(gy - sy, gx - sx);
            q[idx_theta] = wrap_angle_(hdg + 0.35f * rng.normal());
          } else {
            q[idx_theta] = rng.uniform(-kPi, kPi);
          }
        }
      } else if (mode < 0.85f) {
        // Corridor-focused samples (dense around start, goal, and bounding
        // ellipse).
        const float alpha = rng.uniform01();
        interpolate_active_(q_start.data(), q_goal.data(), alpha, q);
        for (int j = 0; j < active_dim_; ++j)
          q[j] = clamp_or_wrap_(j, q[j] + 0.22f * rng.normal());
        const float bx = cx + half_span * 0.65f * rng.normal();
        const float by = cy + half_span * 0.65f * rng.normal();
        q[base_xy_[0]] = std::clamp(bx, xlo, xhi);
        q[base_xy_[1]] = std::clamp(by, ylo, yhi);
        if (idx_theta >= 0) q[idx_theta] = rng.uniform(-kPi, kPi);
      } else {
        // Full uniform C-space samples (probabilistic completeness).
        for (int j = 0; j < active_dim_; ++j) {
          if (j == base_xy_[0])
            q[j] = rng.uniform(xlo, xhi);
          else if (j == base_xy_[1])
            q[j] = rng.uniform(ylo, yhi);
          else
            q[j] = rng.uniform(active_lo_[j], active_hi_[j]);
        }
      }
    }
  }

  float clamp_or_wrap_(int j, float v) const noexcept {
    if (is_periodic_[static_cast<std::size_t>(j)]) return wrap_angle_(v);
    return std::clamp(v, active_lo_[static_cast<std::size_t>(j)],
                      active_hi_[static_cast<std::size_t>(j)]);
  }

  /// Generate deterministic in-place arm-retraction and short local base
  /// back-off milestones around a query endpoint (start or goal).
  void append_endpoint_retraction_(const std::vector<float>& q_end,
                                   const std::vector<float>& q_home,
                                   std::vector<float>& out) const {
    const int idx_theta = (active_dim_ > 2 && is_periodic_[2]) ? 2 : -1;
    const float xlo = has_grid_box_ ? std::max(active_lo_[base_xy_[0]],
                                               grid_origin_[0] + 0.05f)
                                    : active_lo_[base_xy_[0]];
    const float xhi = has_grid_box_ ? std::min(active_hi_[base_xy_[0]],
                                               grid_upper_[0] - 0.05f)
                                    : active_hi_[base_xy_[0]];
    const float ylo = has_grid_box_ ? std::max(active_lo_[base_xy_[1]],
                                               grid_origin_[1] + 0.05f)
                                    : active_lo_[base_xy_[1]];
    const float yhi = has_grid_box_ ? std::min(active_hi_[base_xy_[1]],
                                               grid_upper_[1] - 0.05f)
                                    : active_hi_[base_xy_[1]];

    auto push_cfg = [&](const std::vector<float>& q) {
      out.insert(out.end(), q.begin(), q.end());
    };

    std::vector<float> q(static_cast<std::size_t>(active_dim_));
    // 1) Pure in-place posture blend toward home (retracts arms off
    // tables/counters).
    for (float alpha : {0.20f, 0.40f, 0.60f, 0.80f, 1.00f}) {
      interpolate_active_(q_end.data(), q_home.data(), alpha, q.data());
      q[base_xy_[0]] = q_end[base_xy_[0]];
      q[base_xy_[1]] = q_end[base_xy_[1]];
      if (idx_theta >= 0) q[idx_theta] = q_end[idx_theta];
      push_cfg(q);
    }
    // 2) In-place heading turns in home posture.
    if (idx_theta >= 0) {
      q = q_home;
      q[base_xy_[0]] = q_end[base_xy_[0]];
      q[base_xy_[1]] = q_end[base_xy_[1]];
      for (float dth : {-1.57f, -0.78f, 0.78f, 1.57f, 3.14f}) {
        q[idx_theta] = wrap_angle_(q_end[idx_theta] + dth);
        push_cfg(q);
      }
    }
    // 3) Local base back-off ring around q_end (starting straight backward
    // -theta).
    const float base_th = (idx_theta >= 0) ? q_end[idx_theta] : 0.0f;
    for (float dist : {0.15f, 0.35f, 0.60f, 0.90f}) {
      for (int k = 0; k < 8; ++k) {
        const float ang = base_th + kPi + static_cast<float>(k) * (kPi * 0.25f);
        const float nx =
            std::clamp(q_end[base_xy_[0]] + dist * std::cos(ang), xlo, xhi);
        const float ny =
            std::clamp(q_end[base_xy_[1]] + dist * std::sin(ang), ylo, yhi);
        for (float alpha : {0.50f, 1.00f}) {
          interpolate_active_(q_end.data(), q_home.data(), alpha, q.data());
          q[base_xy_[0]] = nx;
          q[base_xy_[1]] = ny;
          if (idx_theta >= 0) q[idx_theta] = q_end[idx_theta];
          push_cfg(q);
        }
      }
    }
  }

  void build_roadmap_(const std::vector<float>& q_start,
                      const std::vector<float>& q_goal,
                      const std::vector<float>& q_home,
                      const DiversePrmConfig& cfg, int threads) {
    const int target_n = std::max(64, cfg.num_samples);
    const int max_attempts = std::max(target_n * 8, 8192);
    Rng rng(cfg.seed ^ 0xA5A55A5A12345678ULL);
    halton_cursor_ = static_cast<uint32_t>((cfg.seed * 97ULL) % 1024ULL);

    vertices_.clear();
    vertices_.reserve(static_cast<std::size_t>(target_n) *
                      static_cast<std::size_t>(active_dim_));
    vertex_valid_.clear();
    vertex_valid_.reserve(static_cast<std::size_t>(target_n));

    // Seed deterministic arm-retraction & local base-backoff milestones around
    // start and goal so reaching/grasping postures (e.g.
    // counters/tables/cabinets) detach cleanly into the transit roadmap before
    // moving the base.
    {
      std::vector<float> retr;
      append_endpoint_retraction_(q_start, q_home, retr);
      append_endpoint_retraction_(q_goal, q_home, retr);
      const std::size_t nr =
          retr.size() / static_cast<std::size_t>(active_dim_);
      if (nr > 0) {
        std::vector<uint8_t> rok(nr, 0);
        validate_active_batch_(retr.data(), nr, rok.data(), threads);
        for (std::size_t i = 0; i < nr; ++i) {
          if (!rok[i]) continue;
          const float* src =
              retr.data() + i * static_cast<std::size_t>(active_dim_);
          vertices_.insert(vertices_.end(), src, src + active_dim_);
          vertex_valid_.push_back(1);
        }
      }
    }

    int tested = 0;
    const int batch_sz = std::max(512, target_n);
    std::vector<float> cands;
    std::vector<uint8_t> ok;

    while (static_cast<int>(vertex_valid_.size()) < target_n &&
           tested < max_attempts) {
      const int draw = std::min(batch_sz, max_attempts - tested);
      generate_candidates_(draw, q_start, q_goal, q_home, false, halton_cursor_,
                           rng, cands);
      ok.assign(static_cast<std::size_t>(draw), 0);
      validate_active_batch_(cands.data(), static_cast<std::size_t>(draw),
                             ok.data(), threads);
      tested += draw;
      for (int i = 0;
           i < draw && static_cast<int>(vertex_valid_.size()) < target_n; ++i) {
        if (!ok[static_cast<std::size_t>(i)]) continue;
        const float* src =
            cands.data() +
            static_cast<std::size_t>(i) * static_cast<std::size_t>(active_dim_);
        vertices_.insert(vertices_.end(), src, src + active_dim_);
        vertex_valid_.push_back(1);
      }
    }

    build_knn_graph_(cfg.k_neighbors, threads);
    roadmap_built_ = true;
    vertices_revalidated_epoch_ = env_epoch_;
    clearance_epoch_ = 0;
    rng_state_ = rng.next_u64();
  }

  void revalidate_roadmap_vertices_(const std::vector<float>& q_start,
                                    const std::vector<float>& q_goal,
                                    const std::vector<float>& q_home,
                                    const DiversePrmConfig& cfg, int threads) {
    const std::size_t nv = vertex_valid_.size();
    if (nv == 0) {
      build_roadmap_(q_start, q_goal, q_home, cfg, threads);
      return;
    }
    validate_active_batch_(vertices_.data(), nv, vertex_valid_.data(), threads);
    vertices_revalidated_epoch_ = env_epoch_;

    std::size_t valid_cnt = 0;
    for (uint8_t v : vertex_valid_) valid_cnt += (v != 0);
    // If more than 40% of milestones were swallowed by newly seen obstacles,
    // rebuild fresh valid milestones so graph density stays high.
    if (valid_cnt * 10 < nv * 6) {
      build_roadmap_(q_start, q_goal, q_home, cfg, threads);
    }
  }

  void add_bridge_samples_(const std::vector<float>& q_start,
                           const std::vector<float>& q_goal,
                           const std::vector<float>& q_home,
                           const DiversePrmConfig& cfg, int threads,
                           int target_new) {
    Rng rng(rng_state_ ^ (env_epoch_ * 0x9E3779B97F4A7C15ULL) ^ 0xBEEF);
    const int old_n = static_cast<int>(vertex_valid_.size());
    const int draw_limit = target_new * 8;
    int tested = 0;
    int added = 0;
    std::vector<float> cands;
    std::vector<uint8_t> ok;

    {
      std::vector<float> retr;
      append_endpoint_retraction_(q_start, q_home, retr);
      append_endpoint_retraction_(q_goal, q_home, retr);
      const std::size_t nr =
          retr.size() / static_cast<std::size_t>(active_dim_);
      if (nr > 0) {
        std::vector<uint8_t> rok(nr, 0);
        validate_active_batch_(retr.data(), nr, rok.data(), threads);
        for (std::size_t i = 0; i < nr; ++i) {
          if (!rok[i]) continue;
          const float* src =
              retr.data() + i * static_cast<std::size_t>(active_dim_);
          vertices_.insert(vertices_.end(), src, src + active_dim_);
          vertex_valid_.push_back(1);
          ++added;
        }
      }
    }

    while (added < target_new && tested < draw_limit) {
      const int draw = std::min(512, draw_limit - tested);
      generate_candidates_(draw, q_start, q_goal, q_home, true, halton_cursor_,
                           rng, cands);
      ok.assign(static_cast<std::size_t>(draw), 0);
      validate_active_batch_(cands.data(), static_cast<std::size_t>(draw),
                             ok.data(), threads);
      tested += draw;
      for (int i = 0; i < draw && added < target_new; ++i) {
        if (!ok[static_cast<std::size_t>(i)]) continue;
        const float* src =
            cands.data() +
            static_cast<std::size_t>(i) * static_cast<std::size_t>(active_dim_);
        vertices_.insert(vertices_.end(), src, src + active_dim_);
        vertex_valid_.push_back(1);
        ++added;
      }
    }
    rng_state_ = rng.next_u64();
    if (added == 0) return;
    clearance_epoch_ = 0;

    // Incrementally connect the new vertices into the existing k-NN graph.
    const int new_n = static_cast<int>(vertex_valid_.size());
    adj_.resize(static_cast<std::size_t>(new_n));
    const int k = std::min(cfg.k_neighbors, std::max(1, new_n - 1));
    std::vector<std::vector<std::pair<float, int>>> per_new(
        static_cast<std::size_t>(added));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) \
    num_threads(threads) if (threads > 1 && added >= 16)
#endif
    for (int idx = 0; idx < added; ++idx) {
      const int u = old_n + idx;
      const float* qu = vertex_ptr_(static_cast<std::size_t>(u));
      auto& top = per_new[static_cast<std::size_t>(idx)];
      top.reserve(static_cast<std::size_t>(new_n));
      for (int v = 0; v < new_n; ++v) {
        if (v == u || !vertex_valid_[static_cast<std::size_t>(v)]) continue;
        top.emplace_back(
            weighted_dist_sq_(qu, vertex_ptr_(static_cast<std::size_t>(v))), v);
      }
      if (static_cast<int>(top.size()) > k) {
        std::nth_element(top.begin(), top.begin() + k, top.end());
        top.resize(static_cast<std::size_t>(k));
      }
      for (auto& kv : top) kv.first = std::sqrt(kv.first);
    }

    for (int idx = 0; idx < added; ++idx) {
      const int u = old_n + idx;
      for (const auto& [dist, v] : per_new[static_cast<std::size_t>(idx)]) {
        if (v > u && v >= old_n) {
          // Avoid duplicating mutual edges among newly added nodes.
        }
        bool exists = false;
        for (const auto& ae : adj_[static_cast<std::size_t>(u)]) {
          if (ae.neighbor == v) {
            exists = true;
            break;
          }
        }
        if (exists) continue;
        const int eid = static_cast<int>(edges_.size());
        edges_.push_back(Edge{u, v, dist, 0, 0});
        adj_[static_cast<std::size_t>(u)].push_back(AdjEntry{v, eid, dist});
        adj_[static_cast<std::size_t>(v)].push_back(AdjEntry{u, eid, dist});
      }
    }
  }

  void build_knn_graph_(int k_neighbors, int threads) {
    const int n = static_cast<int>(vertex_valid_.size());
    adj_.assign(static_cast<std::size_t>(n), {});
    edges_.clear();
    if (n <= 1) return;

    const int k_full = std::min(std::max(1, (k_neighbors * 2) / 3), n - 1);
    const int k_xy = std::min(std::max(1, k_neighbors - k_full), n - 1);
    std::vector<std::vector<std::pair<float, int>>> knn(
        static_cast<std::size_t>(n));

#ifdef _OPENMP
#pragma omp parallel for schedule(static) \
    num_threads(threads) if (threads > 1 && n >= 64)
#endif
    for (int u = 0; u < n; ++u) {
      const float* qu = vertex_ptr_(static_cast<std::size_t>(u));
      std::vector<std::pair<float, int>> full_list(
          static_cast<std::size_t>(n - 1));
      std::vector<std::pair<float, int>> xy_list(
          static_cast<std::size_t>(n - 1));
      int pos = 0;
      for (int v = 0; v < n; ++v) {
        if (v == u) continue;
        const float* qv = vertex_ptr_(static_cast<std::size_t>(v));
        full_list[static_cast<std::size_t>(pos)] = {weighted_dist_sq_(qu, qv),
                                                    v};
        xy_list[static_cast<std::size_t>(pos)] = {xy_posture_dist_sq_(qu, qv),
                                                  v};
        ++pos;
      }
      std::nth_element(full_list.begin(), full_list.begin() + k_full,
                       full_list.end());
      full_list.resize(static_cast<std::size_t>(k_full));
      std::nth_element(xy_list.begin(), xy_list.begin() + k_xy, xy_list.end());
      xy_list.resize(static_cast<std::size_t>(k_xy));

      auto& out = knn[static_cast<std::size_t>(u)];
      out.reserve(static_cast<std::size_t>(k_full + k_xy));
      for (const auto& kv : full_list)
        out.emplace_back(std::sqrt(kv.first), kv.second);
      for (const auto& kv : xy_list) {
        const float d = weighted_dist_(
            qu, vertex_ptr_(static_cast<std::size_t>(kv.second)));
        out.emplace_back(d, kv.second);
      }
    }

    // Deduplicate undirected pairs (min(u,v), max(u,v)) deterministically.
    struct PairEdge {
      int u, v;
      float d;
    };
    std::vector<PairEdge> raw;
    raw.reserve(static_cast<std::size_t>(n) *
                static_cast<std::size_t>(k_full + k_xy));
    for (int u = 0; u < n; ++u) {
      for (const auto& [d, v] : knn[static_cast<std::size_t>(u)]) {
        raw.push_back({std::min(u, v), std::max(u, v), d});
      }
    }
    std::sort(raw.begin(), raw.end(), [](const PairEdge& a, const PairEdge& b) {
      return (a.u != b.u) ? (a.u < b.u) : (a.v < b.v);
    });

    edges_.reserve(raw.size());
    int prev_u = -1, prev_v = -1;
    for (const auto& pe : raw) {
      if (pe.u == prev_u && pe.v == prev_v) continue;
      prev_u = pe.u;
      prev_v = pe.v;
      const int eid = static_cast<int>(edges_.size());
      edges_.push_back(Edge{pe.u, pe.v, pe.d, 0, 0});
      adj_[static_cast<std::size_t>(pe.u)].push_back(AdjEntry{pe.v, eid, pe.d});
      adj_[static_cast<std::size_t>(pe.v)].push_back(AdjEntry{pe.u, eid, pe.d});
    }
  }

  /// Connect a query configuration (start or goal) to its K nearest valid
  /// roadmap milestones, validating those edges in parallel with AVX2.
  auto connect_query_point_(const float* q, int k_conn, int resolution,
                            int threads, int& edges_checked) const
      -> QueryLinks {
    const int n = static_cast<int>(vertex_valid_.size());
    std::vector<std::pair<float, int>> cands;
    cands.reserve(static_cast<std::size_t>(n));
    std::vector<std::pair<float, int>> xy_cands;
    xy_cands.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      if (!vertex_valid_[static_cast<std::size_t>(i)]) continue;
      const float* qi = vertex_ptr_(static_cast<std::size_t>(i));
      cands.emplace_back(weighted_dist_sq_(q, qi), i);
      xy_cands.emplace_back(xy_posture_dist_sq_(q, qi), i);
    }
    if (cands.empty()) return {};
    const int m_full = std::min(k_conn, static_cast<int>(cands.size()));
    const int m_xy =
        std::min(std::max(8, k_conn / 2), static_cast<int>(xy_cands.size()));
    std::nth_element(cands.begin(), cands.begin() + m_full, cands.end());
    cands.resize(static_cast<std::size_t>(m_full));
    std::nth_element(xy_cands.begin(), xy_cands.begin() + m_xy, xy_cands.end());
    xy_cands.resize(static_cast<std::size_t>(m_xy));
    for (const auto& [_, idx] : xy_cands) {
      bool dup = false;
      for (const auto& [__, existing] : cands) {
        if (existing == idx) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        cands.emplace_back(
            weighted_dist_sq_(q, vertex_ptr_(static_cast<std::size_t>(idx))),
            idx);
      }
    }
    std::sort(cands.begin(), cands.end());
    const int m = static_cast<int>(cands.size());

    QueryLinks links;
    links.reserve(static_cast<std::size_t>(m));
    const int target_links = std::min(20, m);
    const int chunk = std::max(8, threads * 2);
    for (int i0 = 0; i0 < m && static_cast<int>(links.size()) < target_links;
         i0 += chunk) {
      const int i1 = std::min(m, i0 + chunk);
      const int cnt = i1 - i0;
      std::vector<uint8_t> ok(static_cast<std::size_t>(cnt), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) \
    num_threads(threads) if (threads > 1 && cnt >= 4)
#endif
      for (int j = 0; j < cnt; ++j) {
        ok[static_cast<std::size_t>(j)] =
            validate_edge_(
                q, vertex_ptr_(static_cast<std::size_t>(cands[i0 + j].second)),
                resolution)
                ? 1
                : 0;
      }
      edges_checked += cnt;
      for (int j = 0; j < cnt; ++j) {
        if (ok[static_cast<std::size_t>(j)])
          links.push_back(
              QueryLink{cands[i0 + j].second, std::sqrt(cands[i0 + j].first)});
      }
    }
    return links;
  }

  /// Lazy A* with parallel AVX2 edge verification along each candidate path.
  auto lazy_astar_(const std::vector<float>& q_start,
                   const std::vector<float>& q_goal,
                   const QueryLinks& start_links, const QueryLinks& goal_links,
                   const std::vector<uint8_t>& v_blocked,
                   const std::vector<uint8_t>& e_blocked,
                   const DiversePrmConfig& cfg, int threads,
                   std::vector<std::vector<float>>& out_path,
                   int& edges_checked, int& lazy_iters, float clr_weight = 0.0f,
                   float clr_margin = 0.14f, int max_repairs_override = -1)
      -> bool {
    const int repair_budget = (max_repairs_override > 0) ? max_repairs_override
                                                         : cfg.max_lazy_repairs;
    const bool use_clr =
        (clr_weight > 0.0f && vertex_clearance_.size() == vertex_valid_.size());
    const int n = static_cast<int>(vertex_valid_.size());
    const int start_id = n;
    const int goal_id = n + 1;
    const int total_nodes = n + 2;

    // Fast lookup of goal links: node -> distance to goal (-1 if not linked).
    std::vector<float> goal_link_dist(static_cast<std::size_t>(n), -1.0f);
    for (const auto& gl : goal_links) {
      if (!v_blocked[static_cast<std::size_t>(gl.node)])
        goal_link_dist[static_cast<std::size_t>(gl.node)] = gl.length;
    }

    // Precompute admissible heuristic h(u) = weighted_dist(u, goal).
    std::vector<float> h(static_cast<std::size_t>(total_nodes), 0.0f);
    for (int i = 0; i < n; ++i) {
      if (vertex_valid_[static_cast<std::size_t>(i)]) {
        h[static_cast<std::size_t>(i)] = weighted_dist_(
            vertex_ptr_(static_cast<std::size_t>(i)), q_goal.data());
      }
    }
    h[static_cast<std::size_t>(start_id)] =
        weighted_dist_(q_start.data(), q_goal.data());

    std::vector<float> g_score(static_cast<std::size_t>(total_nodes));
    std::vector<int> parent(static_cast<std::size_t>(total_nodes));
    std::vector<int> parent_edge(static_cast<std::size_t>(total_nodes));
    std::vector<uint8_t> closed(static_cast<std::size_t>(total_nodes));

    using HeapItem = std::pair<float, int>;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>>
        pq;

    for (int repair = 0; repair < repair_budget; ++repair) {
      ++lazy_iters;
      std::fill(g_score.begin(), g_score.end(),
                std::numeric_limits<float>::infinity());
      std::fill(parent.begin(), parent.end(), -1);
      std::fill(parent_edge.begin(), parent_edge.end(), -1);
      std::fill(closed.begin(), closed.end(), 0);
      while (!pq.empty()) pq.pop();

      g_score[static_cast<std::size_t>(start_id)] = 0.0f;
      pq.push({h[static_cast<std::size_t>(start_id)], start_id});

      bool reached = false;
      while (!pq.empty()) {
        const auto [f_u, u] = pq.top();
        pq.pop();
        if (closed[static_cast<std::size_t>(u)]) continue;
        closed[static_cast<std::size_t>(u)] = 1;
        if (u == goal_id) {
          reached = true;
          break;
        }
        const float gu = g_score[static_cast<std::size_t>(u)];

        if (u == start_id) {
          for (const auto& sl : start_links) {
            const int v = sl.node;
            if (!vertex_valid_[static_cast<std::size_t>(v)] ||
                v_blocked[static_cast<std::size_t>(v)] ||
                closed[static_cast<std::size_t>(v)])
              continue;
            const float mult =
                use_clr ? clearance_mult_(
                              vertex_clearance_[static_cast<std::size_t>(v)],
                              clr_margin, clr_weight)
                        : 1.0f;
            const float ng = gu + sl.length * mult;
            if (ng < g_score[static_cast<std::size_t>(v)]) {
              g_score[static_cast<std::size_t>(v)] = ng;
              parent[static_cast<std::size_t>(v)] = start_id;
              parent_edge[static_cast<std::size_t>(v)] = -1;
              pq.push({ng + h[static_cast<std::size_t>(v)], v});
            }
          }
          continue;
        }

        // Check direct link to goal from roadmap vertex u.
        const float dg = goal_link_dist[static_cast<std::size_t>(u)];
        if (dg >= 0.0f) {
          const float mult =
              use_clr ? clearance_mult_(
                            vertex_clearance_[static_cast<std::size_t>(u)],
                            clr_margin, clr_weight)
                      : 1.0f;
          const float ng = gu + dg * mult;
          if (ng < g_score[static_cast<std::size_t>(goal_id)]) {
            g_score[static_cast<std::size_t>(goal_id)] = ng;
            parent[static_cast<std::size_t>(goal_id)] = u;
            parent_edge[static_cast<std::size_t>(goal_id)] = -1;
            pq.push({ng, goal_id});
          }
        }

        // Expand roadmap neighbors.
        for (const auto& ae : adj_[static_cast<std::size_t>(u)]) {
          const int v = ae.neighbor;
          if (!vertex_valid_[static_cast<std::size_t>(v)] ||
              v_blocked[static_cast<std::size_t>(v)] ||
              closed[static_cast<std::size_t>(v)])
            continue;
          const int eid = ae.edge_id;
          if (e_blocked[static_cast<std::size_t>(eid)]) continue;
          const auto& ed = edges_[static_cast<std::size_t>(eid)];
          if (ed.validated_epoch == env_epoch_ && !ed.valid) continue;

          const float c_uv =
              use_clr ? std::min(vertex_clearance_[static_cast<std::size_t>(u)],
                                 vertex_clearance_[static_cast<std::size_t>(v)])
                      : 1.0f;
          const float ng =
              gu + ae.length *
                       (use_clr ? clearance_mult_(c_uv, clr_margin, clr_weight)
                                : 1.0f);
          if (ng < g_score[static_cast<std::size_t>(v)]) {
            g_score[static_cast<std::size_t>(v)] = ng;
            parent[static_cast<std::size_t>(v)] = u;
            parent_edge[static_cast<std::size_t>(v)] = eid;
            pq.push({ng + h[static_cast<std::size_t>(v)], v});
          }
        }
      }

      if (!reached) return false;

      // Reconstruct candidate node & edge sequence.
      std::vector<int> node_seq;
      std::vector<int> unvalidated_edges;
      for (int cur = goal_id; cur != -1;
           cur = parent[static_cast<std::size_t>(cur)]) {
        node_seq.push_back(cur);
        const int eid = parent_edge[static_cast<std::size_t>(cur)];
        if (eid >= 0 && edges_[static_cast<std::size_t>(eid)].validated_epoch !=
                            env_epoch_) {
          unvalidated_edges.push_back(eid);
        }
      }
      std::reverse(node_seq.begin(), node_seq.end());

      if (unvalidated_edges.empty()) {
        // Every edge on the shortest candidate path is verified valid!
        out_path.clear();
        out_path.reserve(node_seq.size());
        for (int nid : node_seq) {
          if (nid == start_id) {
            out_path.push_back(q_start);
          } else if (nid == goal_id) {
            out_path.push_back(q_goal);
          } else {
            const float* q = vertex_ptr_(static_cast<std::size_t>(nid));
            out_path.emplace_back(q, q + active_dim_);
          }
        }
        return true;
      }

      // Validate all unvalidated edges on the candidate path in parallel.
      const int m = static_cast<int>(unvalidated_edges.size());
      std::vector<uint8_t> ok(static_cast<std::size_t>(m), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) \
    num_threads(threads) if (threads > 1 && m >= 2)
#endif
      for (int i = 0; i < m; ++i) {
        const auto& ed = edges_[static_cast<std::size_t>(unvalidated_edges[i])];
        ok[static_cast<std::size_t>(i)] =
            validate_edge_(vertex_ptr_(static_cast<std::size_t>(ed.u)),
                           vertex_ptr_(static_cast<std::size_t>(ed.v)),
                           cfg.check_resolution)
                ? 1
                : 0;
      }
      edges_checked += m;

      bool all_ok = true;
      for (int i = 0; i < m; ++i) {
        auto& ed = edges_[static_cast<std::size_t>(unvalidated_edges[i])];
        ed.validated_epoch = env_epoch_;
        ed.valid = ok[static_cast<std::size_t>(i)];
        if (!ed.valid) all_ok = false;
      }
      if (all_ok) {
        out_path.clear();
        out_path.reserve(node_seq.size());
        for (int nid : node_seq) {
          if (nid == start_id) {
            out_path.push_back(q_start);
          } else if (nid == goal_id) {
            out_path.push_back(q_goal);
          } else {
            const float* q = vertex_ptr_(static_cast<std::size_t>(nid));
            out_path.emplace_back(q, q + active_dim_);
          }
        }
        return true;
      }
    }
    return false;
  }

  /// Fast parallel AVX2 path shortcutting:
  ///   1) Exact greedy/DP chord reduction over existing vertices.
  ///   2) Midpoint subdivision + parallel chord checks to tighten corners.
  void shortcut_path_(std::vector<std::vector<float>>& path, int passes,
                      int resolution, int threads, int& edges_checked,
                      bool preserve_homotopy = false,
                      float target_clearance = 0.0f) const {
    if (path.size() <= 2) return;
    const bool check_clr =
        (target_clearance > 1e-4f && !env_.distance_grids.empty());

    // Check that chord p[i] -> p[j] is collision-free, preserves static
    // clearance up to target_clearance, and (when preserve_homotopy is true) is
    // UVD-deformable to the skipped sub-path p[i..j].
    auto chord_valid = [&](const std::vector<std::vector<float>>& p,
                           const std::vector<float>& cum,
                           const std::vector<float>& wp_clr, int i, int j,
                           int& local_checks) -> bool {
      ++local_checks;
      if (!validate_edge_(p[i].data(), p[j].data(), resolution)) return false;
      if (check_clr && !wp_clr.empty()) {
        const float req =
            std::min({wp_clr[static_cast<std::size_t>(i)],
                      wp_clr[static_cast<std::size_t>(j)], target_clearance});
        if (req > 0.005f) {
          const float c_min =
              eval_edge_min_clearance_(p[i].data(), p[j].data());
          if (c_min < req) return false;
        }
      }
      if (!preserve_homotopy || j <= i + 1) return true;
      const float span =
          cum[static_cast<std::size_t>(j)] - cum[static_cast<std::size_t>(i)];
      if (span <= 1e-6f) return true;
      // Pick up to 3 evenly spaced interior vertices between i and j.
      const int n_int = j - i - 1;
      int idxs[3];
      int cnt = 0;
      if (n_int <= 3) {
        for (int k = i + 1; k < j; ++k) idxs[cnt++] = k;
      } else {
        idxs[cnt++] = i + n_int / 2 + 1;
        idxs[cnt++] = i + n_int / 4 + 1;
        idxs[cnt++] = i + (3 * n_int) / 4 + 1;
      }
      std::vector<float> q_chord(static_cast<std::size_t>(active_dim_));
      for (int t_i = 0; t_i < cnt; ++t_i) {
        const int k = idxs[t_i];
        const float alpha = std::clamp((cum[static_cast<std::size_t>(k)] -
                                        cum[static_cast<std::size_t>(i)]) /
                                           span,
                                       0.0f, 1.0f);
        interpolate_active_(p[i].data(), p[j].data(), alpha, q_chord.data());
        ++local_checks;
        if (!validate_edge_(p[k].data(), q_chord.data(), resolution)) {
          return false;
        }
      }
      return true;
    };

    // Fast forward greedy-furthest jump: O(m) edge checks instead of O(m^2),
    // testing the furthest reachable vertex from i first (parallelized across
    // candidates from i when many remain).
    auto greedy_reduce = [&](std::vector<std::vector<float>>& p) {
      const int m = static_cast<int>(p.size());
      if (m <= 2) return;
      std::vector<float> cum(static_cast<std::size_t>(m), 0.0f);
      for (int idx = 1; idx < m; ++idx) {
        cum[static_cast<std::size_t>(idx)] =
            cum[static_cast<std::size_t>(idx - 1)] +
            weighted_dist_(p[idx - 1].data(), p[idx].data());
      }
      std::vector<float> wp_clr;
      if (check_clr) {
        wp_clr.resize(static_cast<std::size_t>(m), 1.0f);
        for (int idx = 0; idx < m; idx += static_cast<int>(kRake)) {
          const int chunk = std::min(static_cast<int>(kRake), m - idx);
          std::array<float, kDim * kRake> fulls{};
          for (int l = 0; l < chunk; ++l) {
            expand_to_full_(p[static_cast<std::size_t>(idx + l)].data(),
                            fulls.data() + static_cast<std::size_t>(l) * kDim);
          }
          std::array<float, kRake> clrs{};
          eval_clearance_block_(fulls.data(), chunk, clrs.data());
          for (int l = 0; l < chunk; ++l) {
            wp_clr[static_cast<std::size_t>(idx + l)] =
                clrs[static_cast<std::size_t>(l)];
          }
        }
      }
      std::vector<std::vector<float>> out;
      out.reserve(static_cast<std::size_t>(m));
      out.push_back(p[0]);
      int i = 0;
      while (i < m - 1) {
        if (i + 1 == m - 1) {
          out.push_back(p[m - 1]);
          break;
        }
        // Check from furthest j down to i + 2; first valid j wins.
        const int n_cand = (m - 1) - (i + 2) + 1;
        int best_j = i + 1;
        if (n_cand >= 4 && threads > 1) {
          std::vector<uint8_t> ok(static_cast<std::size_t>(n_cand), 0);
          std::vector<int> counts(static_cast<std::size_t>(n_cand), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
#endif
          for (int k = 0; k < n_cand; ++k) {
            const int j = m - 1 - k;
            int lc = 0;
            ok[static_cast<std::size_t>(k)] =
                chord_valid(p, cum, wp_clr, i, j, lc) ? 1 : 0;
            counts[static_cast<std::size_t>(k)] = lc;
          }
          for (int c_val : counts) edges_checked += c_val;
          for (int k = 0; k < n_cand; ++k) {
            if (ok[static_cast<std::size_t>(k)]) {
              best_j = m - 1 - k;
              break;
            }
          }
        } else {
          for (int j = m - 1; j >= i + 2; --j) {
            int lc = 0;
            const bool v = chord_valid(p, cum, wp_clr, i, j, lc);
            edges_checked += lc;
            if (v) {
              best_j = j;
              break;
            }
          }
        }
        out.push_back(p[best_j]);
        i = best_j;
      }
      p = std::move(out);
    };

    greedy_reduce(path);

    // Corner-tightening passes: insert midpoints on long edges and reduce
    // forward then backward (alternating directions eliminates corner bias).
    for (int pass = 0; pass < passes; ++pass) {
      if (path.size() <= 2) break;
      const double before = path_length_(path);
      std::vector<std::vector<float>> sub;
      sub.reserve(std::min<std::size_t>(path.size() * 2, 24));
      sub.push_back(path.front());
      for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        const float len = weighted_dist_(path[i].data(), path[i + 1].data());
        if (len > 0.45f && sub.size() < 20) {
          std::vector<float> mid(static_cast<std::size_t>(active_dim_));
          interpolate_active_(path[i].data(), path[i + 1].data(), 0.5f,
                              mid.data());
          sub.push_back(std::move(mid));
        }
        sub.push_back(path[i + 1]);
      }
      if (pass % 2 == 1) std::reverse(sub.begin(), sub.end());
      greedy_reduce(sub);
      if (pass % 2 == 1) std::reverse(sub.begin(), sub.end());
      const double after = path_length_(sub);
      if (after < before - 1e-3) {
        path = std::move(sub);
      } else {
        break;
      }
    }
  }

  /// Ensure exact endpoints and split any periodic step near pi so shortest-arc
  /// interpolation stays unambiguous.
  void clean_path_endpoints_(std::vector<std::vector<float>>& path,
                             const std::vector<float>& q_start,
                             const std::vector<float>& q_goal) const {
    if (path.size() < 2) return;
    path.front() = q_start;
    path.back() = q_goal;
    bool has_periodic = false;
    for (uint8_t p : is_periodic_) has_periodic |= (p != 0);
    if (!has_periodic) return;

    std::vector<std::vector<float>> out;
    out.reserve(path.size() + 4);
    out.push_back(path.front());
    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
      float max_p = 0.0f;
      for (int j = 0; j < active_dim_; ++j) {
        if (is_periodic_[static_cast<std::size_t>(j)]) {
          max_p = std::max(max_p,
                           std::abs(wrap_angle_(path[i + 1][j] - path[i][j])));
        }
      }
      if (max_p > 0.90f * kPi) {
        std::vector<float> mid(static_cast<std::size_t>(active_dim_));
        interpolate_active_(path[i].data(), path[i + 1].data(), 0.5f,
                            mid.data());
        out.push_back(std::move(mid));
      }
      out.push_back(path[i + 1]);
    }
    path = std::move(out);
  }

  double path_length_(const std::vector<std::vector<float>>& path) const {
    double total = 0.0;
    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
      total += static_cast<double>(
          weighted_dist_(path[i].data(), path[i + 1].data()));
    }
    return total;
  }

  auto resample_body_(const std::vector<std::vector<float>>& path,
                      int count) const -> std::vector<std::vector<float>> {
    std::vector<std::vector<float>> out(
        static_cast<std::size_t>(count),
        std::vector<float>(static_cast<std::size_t>(active_dim_)));
    if (path.size() < 2 || count < 2) {
      for (auto& v : out) v = path.front();
      return out;
    }
    std::vector<float> cum(path.size(), 0.0f);
    for (std::size_t i = 1; i < path.size(); ++i) {
      cum[i] = cum[i - 1] + weighted_dist_(path[i - 1].data(), path[i].data());
    }
    const float total = cum.back();
    if (total <= 1e-8f) {
      for (auto& v : out) v = path.front();
      return out;
    }
    std::size_t seg = 0;
    for (int k = 0; k < count; ++k) {
      const float s =
          total * static_cast<float>(k) / static_cast<float>(count - 1);
      while (seg + 2 < path.size() && cum[seg + 1] < s) ++seg;
      const float seg_len = cum[seg + 1] - cum[seg];
      const float t = (seg_len > 1e-8f)
                          ? std::clamp((s - cum[seg]) / seg_len, 0.0f, 1.0f)
                          : 0.0f;
      interpolate_active_(path[seg].data(), path[seg + 1].data(), t,
                          out[static_cast<std::size_t>(k)].data());
    }
    return out;
  }

  auto resample_xy_(const std::vector<std::vector<float>>& path,
                    int count) const -> std::vector<std::array<float, 2>> {
    const auto body = resample_body_(path, count);
    std::vector<std::array<float, 2>> xy(body.size());
    for (std::size_t i = 0; i < body.size(); ++i) {
      xy[i] = {body[i][base_xy_[0]], body[i][base_xy_[1]]};
    }
    return xy;
  }

  /// Zhou et al. (ICRA 2020) Uniform Visibility Deformation check: returns true
  /// if every straight connecting segment between aligned samples of ``a`` and
  /// ``b`` is collision-free in the true ESDF (same homotopy class).
  auto is_uvd_deformable_(const std::vector<std::vector<float>>& a,
                          const std::vector<std::vector<float>>& b,
                          int resolution, int threads, int& edges_checked) const
      -> bool {
    const int m = static_cast<int>(std::min(a.size(), b.size()));
    if (m <= 2) return true;
    // Check midpoint first: immediately separates obstacle-split pairs in 1
    // edge check.
    const int mid = m / 2;
    ++edges_checked;
    if (!validate_edge_(a[static_cast<std::size_t>(mid)].data(),
                        b[static_cast<std::size_t>(mid)].data(), resolution)) {
      return false;
    }
    // Check remaining interior segments in parallel.
    std::vector<int> rem;
    rem.reserve(static_cast<std::size_t>(m - 3));
    for (int idx = 1; idx < m - 1; ++idx) {
      if (idx != mid) rem.push_back(idx);
    }
    const int n_rem = static_cast<int>(rem.size());
    std::vector<uint8_t> ok(static_cast<std::size_t>(n_rem), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) \
    num_threads(threads) if (threads > 1 && n_rem >= 4)
#endif
    for (int i = 0; i < n_rem; ++i) {
      const int idx = rem[static_cast<std::size_t>(i)];
      ok[static_cast<std::size_t>(i)] =
          validate_edge_(a[static_cast<std::size_t>(idx)].data(),
                         b[static_cast<std::size_t>(idx)].data(), resolution)
              ? 1
              : 0;
    }
    edges_checked += n_rem;
    for (uint8_t v : ok) {
      if (!v) return false;
    }
    return true;
  }

  static float discrete_frechet_xy_(
      const std::vector<std::array<float, 2>>& p,
      const std::vector<std::array<float, 2>>& q) {
    const std::size_t n = p.size();
    const std::size_t m = q.size();
    std::vector<float> dp(n * m, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        const float d = std::hypot(p[i][0] - q[j][0], p[i][1] - q[j][1]);
        if (i == 0 && j == 0)
          dp[0] = d;
        else if (i == 0)
          dp[j] = std::max(dp[j - 1], d);
        else if (j == 0)
          dp[i * m] = std::max(dp[(i - 1) * m], d);
        else
          dp[i * m + j] = std::max(
              d, std::min({dp[(i - 1) * m + j], dp[(i - 1) * m + (j - 1)],
                           dp[i * m + (j - 1)]}));
      }
    }
    return dp[n * m - 1];
  }

  float discrete_frechet_body_(const std::vector<std::vector<float>>& p,
                               const std::vector<std::vector<float>>& q) const {
    const std::size_t n = p.size();
    const std::size_t m = q.size();
    std::vector<float> dp(n * m, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j < m; ++j) {
        const float d = weighted_dist_(p[i].data(), q[j].data());
        if (i == 0 && j == 0)
          dp[0] = d;
        else if (i == 0)
          dp[j] = std::max(dp[j - 1], d);
        else if (j == 0)
          dp[i * m] = std::max(dp[(i - 1) * m], d);
        else
          dp[i * m + j] = std::max(
              d, std::min({dp[(i - 1) * m + j], dp[(i - 1) * m + (j - 1)],
                           dp[i * m + (j - 1)]}));
      }
    }
    return dp[n * m - 1];
  }

  /// Single-source clearance-weighted Dijkstra on the unblocked persistent PRM.
  void dijkstra_from_endpoint_(const QueryLinks& end_links,
                               const std::vector<uint8_t>& v_blocked,
                               const std::vector<uint8_t>& e_blocked,
                               float clr_weight, float clr_margin,
                               std::vector<float>& dist,
                               std::vector<int>& parent,
                               std::vector<int>& parent_edge) const {
    const int n = static_cast<int>(vertex_valid_.size());
    const bool use_clr =
        (clr_weight > 0.0f && vertex_clearance_.size() == vertex_valid_.size());
    dist.assign(static_cast<std::size_t>(n),
                std::numeric_limits<float>::infinity());
    parent.assign(static_cast<std::size_t>(n), -1);
    parent_edge.assign(static_cast<std::size_t>(n), -1);
    std::vector<uint8_t> closed(static_cast<std::size_t>(n), 0);

    using HeapItem = std::pair<float, int>;
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>>
        pq;
    for (const auto& lk : end_links) {
      const int v = lk.node;
      if (v < 0 || v >= n || !vertex_valid_[static_cast<std::size_t>(v)] ||
          v_blocked[static_cast<std::size_t>(v)]) {
        continue;
      }
      const float mult =
          use_clr
              ? clearance_mult_(vertex_clearance_[static_cast<std::size_t>(v)],
                                clr_margin, clr_weight)
              : 1.0f;
      const float d0 = lk.length * mult;
      if (d0 < dist[static_cast<std::size_t>(v)]) {
        dist[static_cast<std::size_t>(v)] = d0;
        parent[static_cast<std::size_t>(v)] =
            -2;  // directly linked to endpoint
        parent_edge[static_cast<std::size_t>(v)] = -1;
        pq.push({d0, v});
      }
    }

    while (!pq.empty()) {
      const auto [du, u] = pq.top();
      pq.pop();
      if (closed[static_cast<std::size_t>(u)]) continue;
      closed[static_cast<std::size_t>(u)] = 1;
      for (const auto& ae : adj_[static_cast<std::size_t>(u)]) {
        const int v = ae.neighbor;
        if (!vertex_valid_[static_cast<std::size_t>(v)] ||
            v_blocked[static_cast<std::size_t>(v)] ||
            closed[static_cast<std::size_t>(v)]) {
          continue;
        }
        const int eid = ae.edge_id;
        if (e_blocked[static_cast<std::size_t>(eid)]) continue;
        const auto& ed = edges_[static_cast<std::size_t>(eid)];
        if (ed.validated_epoch == env_epoch_ && !ed.valid) continue;
        const float c_uv =
            use_clr ? std::min(vertex_clearance_[static_cast<std::size_t>(u)],
                               vertex_clearance_[static_cast<std::size_t>(v)])
                    : 1.0f;
        const float nd =
            du +
            ae.length * (use_clr ? clearance_mult_(c_uv, clr_margin, clr_weight)
                                 : 1.0f);
        if (nd < dist[static_cast<std::size_t>(v)]) {
          dist[static_cast<std::size_t>(v)] = nd;
          parent[static_cast<std::size_t>(v)] = u;
          parent_edge[static_cast<std::size_t>(v)] = eid;
          pq.push({nd, v});
        }
      }
    }
  }

  bool seg_hits_balls_(const float* a, const float* b,
                       const std::vector<Ball>& balls) const noexcept {
    if (balls.empty()) return false;
    const float ax = a[base_xy_[0]], ay = a[base_xy_[1]];
    const float bx = b[base_xy_[0]], by = b[base_xy_[1]];
    for (const auto& bl : balls) {
      if (point_segment_dist_sq_2d_(bl.x, bl.y, ax, ay, bx, by) < bl.r * bl.r) {
        return true;
      }
    }
    return false;
  }

  bool path_hits_balls_(const std::vector<std::vector<float>>& path,
                        const std::vector<Ball>& balls) const noexcept {
    if (balls.empty() || path.size() < 2) return false;
    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
      if (seg_hits_balls_(path[i].data(), path[i + 1].data(), balls)) {
        return true;
      }
    }
    return false;
  }

  /// Signed lateral XY offset of point (px, py) from polyline ref_xy.
  static float signed_lateral_offset_(
      float px, float py,
      const std::vector<std::array<float, 2>>& ref_xy) noexcept {
    if (ref_xy.size() < 2) return 0.0f;
    float best_d2 = std::numeric_limits<float>::infinity();
    float best_signed = 0.0f;
    for (std::size_t i = 0; i + 1 < ref_xy.size(); ++i) {
      const float ax = ref_xy[i][0], ay = ref_xy[i][1];
      const float bx = ref_xy[i + 1][0], by = ref_xy[i + 1][1];
      const float abx = bx - ax, aby = by - ay;
      const float len2 = abx * abx + aby * aby;
      const float t =
          (len2 > 1e-12f)
              ? std::clamp(((px - ax) * abx + (py - ay) * aby) / len2, 0.0f,
                           1.0f)
              : 0.0f;
      const float cx = ax + t * abx;
      const float cy = ay + t * aby;
      const float dx = px - cx, dy = py - cy;
      const float d2 = dx * dx + dy * dy;
      if (d2 < best_d2) {
        best_d2 = d2;
        const float cross = abx * (py - ay) - aby * (px - ax);
        const float sign = (cross >= 0.0f) ? 1.0f : -1.0f;
        best_signed = sign * std::sqrt(d2);
      }
    }
    return best_signed;
  }

  /// Generate cfg.num_particles diverse, 100% VAMP-validated whole-body paths
  /// evenly across the discovered canonical homotopy classes (zero blind
  /// noise).
  void generate_particles_(
      const std::vector<float>& q_start, const std::vector<float>& q_goal,
      const std::vector<float>& q_home, const QueryLinks& start_links,
      const QueryLinks& goal_links,
      const std::vector<std::vector<std::vector<float>>>& canonical_paths,
      const std::vector<double>& canonical_costs,
      const std::vector<std::vector<std::array<float, 2>>>& canonical_xy,
      const DiversePrmConfig& cfg, int threads, int& edges_checked,
      int& lazy_iters, std::vector<std::vector<std::vector<float>>>& out_paths,
      std::vector<int>& out_groups) {
    using PathVec = std::vector<std::vector<float>>;
    const int K = static_cast<int>(canonical_paths.size());
    const int N = cfg.num_particles;
    out_paths.clear();
    out_groups.clear();
    if (K <= 0 || N <= 0) return;
    out_paths.reserve(static_cast<std::size_t>(N));
    out_groups.reserve(static_cast<std::size_t>(N));

    const double cost0 = std::max(canonical_costs[0], 0.25);
    const float base_sg_dist = xy_dist_(q_start.data(), q_goal.data());
    const float end_clear = std::min(0.55f, 0.22f * base_sg_dist);

    // 1) Compute safe passage-pinning balls per homotopy class (when K > 1).
    //    Radius <= 0.42 * min_dist_to_other_classes so balls never invade
    //    another class.
    std::vector<std::vector<Ball>> class_pin_balls(static_cast<std::size_t>(K));
    if (K > 1) {
      for (int c = 0; c < K; ++c) {
        const auto& c_xy = canonical_xy[static_cast<std::size_t>(c)];
        const std::size_t m = c_xy.size();
        std::size_t best_i = m / 2;
        float best_d = -1.0f;
        for (std::size_t i = 2; i + 2 < m; ++i) {
          const float ds = std::hypot(c_xy[i][0] - q_start[base_xy_[0]],
                                      c_xy[i][1] - q_start[base_xy_[1]]);
          const float dg = std::hypot(c_xy[i][0] - q_goal[base_xy_[0]],
                                      c_xy[i][1] - q_goal[base_xy_[1]]);
          if (std::min(ds, dg) <= end_clear + 0.15f) continue;
          float min_other = std::numeric_limits<float>::infinity();
          for (int o = 0; o < K; ++o) {
            if (o == c) continue;
            for (const auto& op : canonical_xy[static_cast<std::size_t>(o)]) {
              const float d =
                  std::hypot(c_xy[i][0] - op[0], c_xy[i][1] - op[1]);
              if (d < min_other) min_other = d;
            }
          }
          if (min_other > best_d) {
            best_d = min_other;
            best_i = i;
          }
        }
        if (best_d > 0.35f) {
          const float rad = std::clamp(0.42f * best_d, 0.25f, cfg.block_radius);
          for (int delta : {-1, 0, 1}) {
            const int idx = std::clamp(static_cast<int>(best_i) + delta, 1,
                                       static_cast<int>(m) - 2);
            const float bx = c_xy[static_cast<std::size_t>(idx)][0];
            const float by = c_xy[static_cast<std::size_t>(idx)][1];
            const float ds = std::hypot(bx - q_start[base_xy_[0]],
                                        by - q_start[base_xy_[1]]);
            const float dg =
                std::hypot(bx - q_goal[base_xy_[0]], by - q_goal[base_xy_[1]]);
            const float max_r = std::min(ds, dg) - end_clear;
            if (max_r >= 0.20f) {
              class_pin_balls[static_cast<std::size_t>(c)].push_back(
                  {bx, by, std::min(rad, max_r)});
            }
          }
        }
      }
    }

    const int nv = static_cast<int>(vertex_valid_.size());
    const int ne = static_cast<int>(edges_.size());
    const int idx_theta = active_index_of_full_(2);
    const int idx_ankle = active_index_of_full_(3);
    const int idx_wpitch = active_index_of_full_(5);
    const int idx_wyaw = active_index_of_full_(6);

    const int base_quota = N / K;
    const int rem_quota = N % K;

    for (int c = 0; c < K; ++c) {
      const int quota = base_quota + ((c < rem_quota) ? 1 : 0);
      if (quota <= 0) continue;

      std::vector<PathVec> class_paths;
      std::vector<std::vector<std::array<float, 2>>> class_xy;
      std::vector<PathVec> class_body;
      class_paths.reserve(static_cast<std::size_t>(quota));
      class_xy.reserve(static_cast<std::size_t>(quota));
      class_body.reserve(static_cast<std::size_t>(quota));

      auto try_accept = [&](PathVec&& cand, float min_xy_sep,
                            float min_body_sep) -> bool {
        if (static_cast<int>(class_paths.size()) >= quota) return false;
        const auto c_xy = resample_xy_(cand, 16);
        const auto c_body = resample_body_(cand, 10);
        for (std::size_t k = 0; k < class_paths.size(); ++k) {
          if (discrete_frechet_xy_(c_xy, class_xy[k]) < min_xy_sep &&
              discrete_frechet_body_(c_body, class_body[k]) < min_body_sep) {
            return false;
          }
        }
        class_paths.push_back(std::move(cand));
        class_xy.push_back(std::move(c_xy));
        class_body.push_back(std::move(c_body));
        return true;
      };

      // Always keep canonical path c as the first particle of class c.
      {
        PathVec canon_copy = canonical_paths[static_cast<std::size_t>(c)];
        class_paths.push_back(std::move(canon_copy));
        class_xy.push_back(resample_xy_(class_paths[0], 16));
        class_body.push_back(resample_body_(class_paths[0], 10));
      }

      if (quota == 1) {
        out_paths.push_back(std::move(class_paths[0]));
        out_groups.push_back(c);
        continue;
      }

      // Build blocking masks for all OTHER homotopy classes (empty if K == 1).
      std::vector<Ball> other_balls;
      if (K > 1) {
        const auto& own_xy = canonical_xy[static_cast<std::size_t>(c)];
        for (int o = 0; o < K; ++o) {
          if (o == c) continue;
          for (const auto& b : class_pin_balls[static_cast<std::size_t>(o)]) {
            float min_own = std::numeric_limits<float>::infinity();
            for (const auto& p : own_xy) {
              min_own = std::min(min_own, std::hypot(b.x - p[0], b.y - p[1]));
            }
            const float safe_r = std::min(b.r, min_own - 0.25f);
            if (safe_r >= 0.18f) other_balls.push_back({b.x, b.y, safe_r});
          }
        }
      }

      std::vector<uint8_t> v_blocked(static_cast<std::size_t>(nv), 0);
      std::vector<uint8_t> e_blocked(static_cast<std::size_t>(ne), 0);
      QueryLinks f_start;
      QueryLinks f_goal;
      if (other_balls.empty()) {
        f_start = start_links;
        f_goal = goal_links;
      } else {
        for (int i = 0; i < nv; ++i) {
          if (!vertex_valid_[static_cast<std::size_t>(i)]) continue;
          const float* q = vertex_ptr_(static_cast<std::size_t>(i));
          for (const auto& b : other_balls) {
            const float dx = q[base_xy_[0]] - b.x;
            const float dy = q[base_xy_[1]] - b.y;
            if (dx * dx + dy * dy < b.r * b.r) {
              v_blocked[static_cast<std::size_t>(i)] = 1;
              break;
            }
          }
        }
        for (int e = 0; e < ne; ++e) {
          const auto& ed = edges_[static_cast<std::size_t>(e)];
          if (v_blocked[static_cast<std::size_t>(ed.u)] ||
              v_blocked[static_cast<std::size_t>(ed.v)] ||
              seg_hits_balls_(vertex_ptr_(static_cast<std::size_t>(ed.u)),
                              vertex_ptr_(static_cast<std::size_t>(ed.v)),
                              other_balls)) {
            e_blocked[static_cast<std::size_t>(e)] = 1;
          }
        }
        for (const auto& sl : start_links) {
          if (!v_blocked[static_cast<std::size_t>(sl.node)] &&
              !seg_hits_balls_(q_start.data(),
                               vertex_ptr_(static_cast<std::size_t>(sl.node)),
                               other_balls)) {
            f_start.push_back(sl);
          }
        }
        for (const auto& gl : goal_links) {
          if (!v_blocked[static_cast<std::size_t>(gl.node)] &&
              !seg_hits_balls_(vertex_ptr_(static_cast<std::size_t>(gl.node)),
                               q_goal.data(), other_balls)) {
            f_goal.push_back(gl);
          }
        }
      }

      // 2) High-clearance medial variant inside class c (canonical is already
      //    balanced; via-milestones below cover tight-to-wide clearance bands).
      if (quota >= 4 && !f_start.empty() && !f_goal.empty()) {
        PathVec cand;
        if (lazy_astar_(q_start, q_goal, f_start, f_goal, v_blocked, e_blocked,
                        cfg, threads, cand, edges_checked, lazy_iters, 3.5f,
                        std::max(cfg.clearance_margin, 0.20f),
                        /*max_repairs_override=*/25)) {
          shortcut_path_(cand, 1, cfg.check_resolution, threads, edges_checked,
                         /*preserve_homotopy=*/true, 0.18f);
          clean_path_endpoints_(cand, q_start, q_goal);
          if (path_length_(cand) <= cfg.max_detour_ratio * cost0 &&
              !path_hits_balls_(cand, other_balls)) {
            try_accept(std::move(cand), 0.06f, 0.16f);
          }
        }
      }

      // 3) Via-milestone bidirectional Dijkstra + FPS + 2-phase parallel
      // assembly.
      const double cost_c =
          std::max(canonical_costs[static_cast<std::size_t>(c)], 0.35);
      const auto& ref_xy = canonical_xy[static_cast<std::size_t>(c)];
      if (!f_start.empty() && !f_goal.empty() &&
          static_cast<int>(class_paths.size()) < quota) {
        std::vector<uint8_t> tried_via(static_cast<std::size_t>(nv), 0);
        for (int round = 0;
             round < 2 && static_cast<int>(class_paths.size()) < quota;
             ++round) {
          std::vector<float> dist_s, dist_g;
          std::vector<int> par_s, pe_s, par_g, pe_g;
          dijkstra_from_endpoint_(f_start, v_blocked, e_blocked, 0.35f,
                                  cfg.clearance_margin, dist_s, par_s, pe_s);
          dijkstra_from_endpoint_(f_goal, v_blocked, e_blocked, 0.35f,
                                  cfg.clearance_margin, dist_g, par_g, pe_g);

          const int needed = quota - static_cast<int>(class_paths.size());
          const float tight_cap = static_cast<float>(
              std::min(static_cast<double>(cfg.max_detour_ratio), 1.95) *
              cost_c);
          const float wide_cap =
              static_cast<float>(static_cast<double>(cfg.max_detour_ratio) *
                                 std::max(cost0, cost_c));

          std::vector<int> elig;
          elig.reserve(static_cast<std::size_t>(nv / 2));
          auto collect_elig = [&](float cap, float min_end_frac) {
            elig.clear();
            const float end_min = min_end_frac * static_cast<float>(cost_c);
            for (int v = 0; v < nv; ++v) {
              if (!vertex_valid_[static_cast<std::size_t>(v)] ||
                  v_blocked[static_cast<std::size_t>(v)] ||
                  tried_via[static_cast<std::size_t>(v)]) {
                continue;
              }
              const float ds = dist_s[static_cast<std::size_t>(v)];
              const float dg = dist_g[static_cast<std::size_t>(v)];
              if (!std::isfinite(ds) || !std::isfinite(dg)) continue;
              if (ds + dg > cap) continue;
              if (ds < end_min || dg < end_min) continue;
              elig.push_back(v);
            }
          };
          collect_elig(tight_cap, 0.10f);
          if (static_cast<int>(elig.size()) < needed * 2) {
            collect_elig(wide_cap, 0.04f);
          }
          if (elig.empty()) break;

          // Build normalized diversity features (XY, signed lateral offset,
          // heading, posture, clearance) for Farthest-Point Sampling.
          constexpr int kFeat = 10;
          const std::size_t n_elig = elig.size();
          std::vector<std::array<float, kFeat>> feats(n_elig);
          for (std::size_t i = 0; i < n_elig; ++i) {
            const int v = elig[i];
            const float* q = vertex_ptr_(static_cast<std::size_t>(v));
            const float vx = q[base_xy_[0]];
            const float vy = q[base_xy_[1]];
            float arm_l = 0.0f, arm_r = 0.0f;
            for (int j = 0; j < active_dim_; ++j) {
              const int fj = is_subgroup_
                                 ? active_indices_[static_cast<std::size_t>(j)]
                                 : j;
              const float dj = (q[j] - q_home[static_cast<std::size_t>(j)]) *
                               weights_[static_cast<std::size_t>(j)];
              if (fj >= 7 && fj <= 13) arm_l += dj * dj;
              if (fj >= 17 && fj <= 23) arm_r += dj * dj;
            }
            const float clr =
                (vertex_clearance_.size() == vertex_valid_.size())
                    ? std::min(vertex_clearance_[static_cast<std::size_t>(v)],
                               0.35f)
                    : 0.15f;
            feats[i] = {
                1.5f * vx,
                1.5f * vy,
                2.2f * signed_lateral_offset_(vx, vy, ref_xy),
                (idx_theta >= 0) ? 0.65f * std::cos(q[idx_theta]) : 0.0f,
                (idx_theta >= 0) ? 0.65f * std::sin(q[idx_theta]) : 0.0f,
                (idx_ankle >= 0) ? 0.8f * (q[idx_ankle] - q_home[idx_ankle])
                                 : 0.0f,
                (idx_wpitch >= 0) ? 0.6f * (q[idx_wpitch] - q_home[idx_wpitch])
                                  : 0.0f,
                (idx_wyaw >= 0) ? 0.6f * (q[idx_wyaw] - q_home[idx_wyaw])
                                : 0.0f,
                0.45f * std::sqrt(arm_l) - 0.45f * std::sqrt(arm_r),
                2.5f * clr,
            };
          }

          // Reference feature at canonical path midpoint for FPS seed.
          const auto& mid_xy = ref_xy[ref_xy.size() / 2];
          std::array<float, kFeat> ref_feat{};
          ref_feat[0] = 1.5f * mid_xy[0];
          ref_feat[1] = 1.5f * mid_xy[1];
          ref_feat[9] = 2.5f * 0.12f;

          auto feat_d2 = [](const std::array<float, kFeat>& a,
                            const std::array<float, kFeat>& b) noexcept {
            float s = 0.0f;
            for (int k = 0; k < kFeat; ++k) {
              const float d = a[k] - b[k];
              s += d * d;
            }
            return s;
          };

          const int n_pick = std::min<int>(
              static_cast<int>(n_elig),
              std::min<int>(std::max(needed * 2, needed + 12), 72));
          std::vector<int> picked_v;
          picked_v.reserve(static_cast<std::size_t>(n_pick));
          std::vector<float> min_d2(n_elig);
          for (std::size_t i = 0; i < n_elig; ++i) {
            min_d2[i] = feat_d2(feats[i], ref_feat);
          }
          std::vector<uint8_t> used(n_elig, 0);
          for (int p_i = 0; p_i < n_pick; ++p_i) {
            std::size_t best_i = 0;
            float best_val = -1.0f;
            for (std::size_t i = 0; i < n_elig; ++i) {
              if (used[i]) continue;
              if (min_d2[i] > best_val) {
                best_val = min_d2[i];
                best_i = i;
              }
            }
            used[best_i] = 1;
            const int v = elig[best_i];
            picked_v.push_back(v);
            tried_via[static_cast<std::size_t>(v)] = 1;
            for (std::size_t i = 0; i < n_elig; ++i) {
              if (used[i]) continue;
              const float d2 = feat_d2(feats[i], feats[best_i]);
              if (d2 < min_d2[i]) min_d2[i] = d2;
            }
          }

          // Phase 1: Deduplicate and batch-validate all unvalidated edges on
          // the picked forward/backward tree paths (race-free).
          std::vector<uint8_t> edge_queued(static_cast<std::size_t>(ne), 0);
          std::vector<int> to_validate;
          to_validate.reserve(256);
          auto queue_tree_edges = [&](int v, const std::vector<int>& par,
                                      const std::vector<int>& pe) {
            int cur = v;
            int guard = 0;
            while (cur >= 0 && guard < nv) {
              const int eid = pe[static_cast<std::size_t>(cur)];
              if (eid >= 0 &&
                  edges_[static_cast<std::size_t>(eid)].validated_epoch !=
                      env_epoch_ &&
                  !edge_queued[static_cast<std::size_t>(eid)]) {
                edge_queued[static_cast<std::size_t>(eid)] = 1;
                to_validate.push_back(eid);
              }
              cur = par[static_cast<std::size_t>(cur)];
              ++guard;
            }
          };
          for (int v : picked_v) {
            queue_tree_edges(v, par_s, pe_s);
            queue_tree_edges(v, par_g, pe_g);
          }

          int any_invalidated = 0;
          if (!to_validate.empty()) {
            const int m_val = static_cast<int>(to_validate.size());
            std::vector<uint8_t> ok_e(static_cast<std::size_t>(m_val), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) \
    num_threads(threads) if (threads > 1 && m_val >= 2)
#endif
            for (int i = 0; i < m_val; ++i) {
              const auto& ed = edges_[static_cast<std::size_t>(to_validate[i])];
              ok_e[static_cast<std::size_t>(i)] =
                  validate_edge_(vertex_ptr_(static_cast<std::size_t>(ed.u)),
                                 vertex_ptr_(static_cast<std::size_t>(ed.v)),
                                 cfg.check_resolution)
                      ? 1
                      : 0;
            }
            edges_checked += m_val;
            for (int i = 0; i < m_val; ++i) {
              auto& ed = edges_[static_cast<std::size_t>(to_validate[i])];
              ed.validated_epoch = env_epoch_;
              ed.valid = ok_e[static_cast<std::size_t>(i)];
              if (!ed.valid) ++any_invalidated;
            }
          }

          // Pre-filter to the first (needed + 8) FPS via-milestones whose
          // forward & backward tree paths are already valid (avoids wasting
          // shortcutting work on surplus candidates).
          auto tree_valid_fast = [&](int v, const std::vector<int>& par,
                                     const std::vector<int>& pe) -> bool {
            int cur = v;
            int guard = 0;
            while (cur >= 0 && guard < nv) {
              const int eid = pe[static_cast<std::size_t>(cur)];
              if (eid >= 0) {
                const auto& ed = edges_[static_cast<std::size_t>(eid)];
                if (ed.validated_epoch != env_epoch_ || !ed.valid) return false;
              }
              cur = par[static_cast<std::size_t>(cur)];
              ++guard;
            }
            return cur == -2;
          };
          std::vector<int> active_v;
          const int cap_eval =
              std::min<int>(static_cast<int>(picked_v.size()), needed + 8);
          active_v.reserve(static_cast<std::size_t>(cap_eval));
          for (int v : picked_v) {
            if (static_cast<int>(active_v.size()) >= cap_eval) break;
            if (tree_valid_fast(v, par_s, pe_s) &&
                tree_valid_fast(v, par_g, pe_g)) {
              active_v.push_back(v);
            }
          }
          // If fewer than needed had valid tree halves, include a few remaining
          // picked_v for direct-chord fallback.
          for (int v : picked_v) {
            if (static_cast<int>(active_v.size()) >= cap_eval) break;
            if (std::find(active_v.begin(), active_v.end(), v) ==
                active_v.end()) {
              active_v.push_back(v);
            }
          }

          // Phase 2: Parallel read-only path assembly + pinned-via
          // shortcutting.
          const int m_pick = static_cast<int>(active_v.size());
          std::vector<PathVec> cands(static_cast<std::size_t>(m_pick));
          std::vector<uint8_t> cand_ok(static_cast<std::size_t>(m_pick), 0);
          std::vector<int> local_checks(static_cast<std::size_t>(m_pick), 0);
          const std::array<float, 4> clr_targets = {0.0f, 0.08f, 0.14f, 0.20f};

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) \
    num_threads(threads) if (threads > 1 && m_pick >= 4)
#endif
          for (int idx = 0; idx < m_pick; ++idx) {
            const int v = active_v[static_cast<std::size_t>(idx)];
            int lc = 0;

            auto build_half =
                [&](bool from_start, const std::vector<float>& q_end,
                    const std::vector<int>& par, const std::vector<int>& pe,
                    PathVec& out_half) -> bool {
              std::vector<int> nodes;
              int cur = v;
              int guard = 0;
              bool tree_ok = true;
              while (cur >= 0 && guard < nv) {
                nodes.push_back(cur);
                const int eid = pe[static_cast<std::size_t>(cur)];
                if (eid >= 0) {
                  const auto& ed = edges_[static_cast<std::size_t>(eid)];
                  if (ed.validated_epoch != env_epoch_ || !ed.valid) {
                    tree_ok = false;
                    break;
                  }
                }
                cur = par[static_cast<std::size_t>(cur)];
                ++guard;
              }
              if (tree_ok && cur == -2 && !nodes.empty()) {
                out_half.clear();
                out_half.reserve(nodes.size() + 1);
                if (from_start) {
                  out_half.push_back(q_end);
                  for (int k = static_cast<int>(nodes.size()) - 1; k >= 0;
                       --k) {
                    const float* qp = vertex_ptr_(static_cast<std::size_t>(
                        nodes[static_cast<std::size_t>(k)]));
                    out_half.emplace_back(qp, qp + active_dim_);
                  }
                } else {
                  for (int nid : nodes) {
                    const float* qp =
                        vertex_ptr_(static_cast<std::size_t>(nid));
                    out_half.emplace_back(qp, qp + active_dim_);
                  }
                  out_half.push_back(q_end);
                }
                return true;
              }
              // Fallback: direct chord between endpoint and via-milestone v.
              const float* qv = vertex_ptr_(static_cast<std::size_t>(v));
              if (!seg_hits_balls_(from_start ? q_end.data() : qv,
                                   from_start ? qv : q_end.data(),
                                   other_balls)) {
                ++lc;
                if (validate_edge_(from_start ? q_end.data() : qv,
                                   from_start ? qv : q_end.data(),
                                   cfg.check_resolution)) {
                  out_half.clear();
                  if (from_start) {
                    out_half.push_back(q_end);
                    out_half.emplace_back(qv, qv + active_dim_);
                  } else {
                    out_half.emplace_back(qv, qv + active_dim_);
                    out_half.push_back(q_end);
                  }
                  return true;
                }
              }
              return false;
            };

            PathVec left, right;
            if (!build_half(true, q_start, par_s, pe_s, left) ||
                !build_half(false, q_goal, par_g, pe_g, right)) {
              local_checks[static_cast<std::size_t>(idx)] = lc;
              continue;
            }

            const float t_clr =
                clr_targets[static_cast<std::size_t>((idx + round) % 4)];
            shortcut_path_(left, 1, cfg.check_resolution, /*threads=*/1, lc,
                           /*preserve_homotopy=*/true, t_clr);
            shortcut_path_(right, 1, cfg.check_resolution, /*threads=*/1, lc,
                           /*preserve_homotopy=*/true, t_clr);

            PathVec full = std::move(left);
            full.insert(full.end(), right.begin() + 1, right.end());
            clean_path_endpoints_(full, q_start, q_goal);
            local_checks[static_cast<std::size_t>(idx)] = lc;

            if (path_length_(full) <=
                    cfg.max_detour_ratio * std::max(cost0, cost_c) &&
                !path_hits_balls_(full, other_balls)) {
              cands[static_cast<std::size_t>(idx)] = std::move(full);
              cand_ok[static_cast<std::size_t>(idx)] = 1;
            }
          }
          for (int lc : local_checks) edges_checked += lc;

          for (int idx = 0;
               idx < m_pick && static_cast<int>(class_paths.size()) < quota;
               ++idx) {
            if (!cand_ok[static_cast<std::size_t>(idx)]) continue;
            try_accept(std::move(cands[static_cast<std::size_t>(idx)]), 0.05f,
                       0.14f);
          }
          if (any_invalidated == 0) break;
        }
      }

      // 4) Contact-free VAMP-verified local via-milestone fallback (for short
      //    near-goal paths or narrow single-file passages).
      //    Subdivide class_paths[0] while preserving EVERY original corner
      //    vertex so every consecutive anchor segment stays strictly inside a
      //    validated edge!
      if (static_cast<int>(class_paths.size()) < quota) {
        const int needed = quota - static_cast<int>(class_paths.size());
        PathVec anchor;
        {
          const auto& base_p = class_paths[0];
          const double base_len = std::max(path_length_(base_p), 1e-4);
          anchor.push_back(base_p.front());
          for (std::size_t si = 0; si + 1 < base_p.size(); ++si) {
            const float slen =
                weighted_dist_(base_p[si].data(), base_p[si + 1].data());
            const int divs = std::clamp(
                static_cast<int>(std::ceil(8.0 * slen / base_len)), 1, 6);
            for (int d = 1; d <= divs; ++d) {
              if (d == divs) {
                anchor.push_back(base_p[si + 1]);
              } else {
                std::vector<float> pt(static_cast<std::size_t>(active_dim_));
                interpolate_active_(
                    base_p[si].data(), base_p[si + 1].data(),
                    static_cast<float>(d) / static_cast<float>(divs),
                    pt.data());
                anchor.push_back(std::move(pt));
              }
            }
          }
        }
        const int n_anc = static_cast<int>(anchor.size());
        const int anc_lo = std::min(1, std::max(0, n_anc - 2));
        const int anc_hi = std::max(anc_lo, n_anc - 2);
        const int anc_span = std::max(1, anc_hi - anc_lo + 1);
        const int n_try = std::min(std::max(needed * 4, 24), 128);
        std::vector<float> loc_cands(static_cast<std::size_t>(n_try) *
                                     static_cast<std::size_t>(active_dim_));
        std::vector<int> loc_anchor(static_cast<std::size_t>(n_try), anc_lo);
        Rng lrng(cfg.seed ^ (env_epoch_ * 0x517CC1B727220A95ULL) ^
                 static_cast<uint64_t>(c + 1) * 0x9E3779B9ULL);
        for (int i = 0; i < n_try; ++i) {
          const int a_idx = anc_lo + (i % anc_span);
          loc_anchor[static_cast<std::size_t>(i)] = a_idx;
          const auto& qa = anchor[static_cast<std::size_t>(a_idx)];
          const auto& qprev = anchor[static_cast<std::size_t>(a_idx - 1)];
          const auto& qnext = anchor[static_cast<std::size_t>(a_idx + 1)];
          float tx = qnext[base_xy_[0]] - qprev[base_xy_[0]];
          float ty = qnext[base_xy_[1]] - qprev[base_xy_[1]];
          const float tlen = std::hypot(tx, ty);
          float nx = (tlen > 1e-4f) ? (-ty / tlen) : 0.0f;
          float ny = (tlen > 1e-4f) ? (tx / tlen) : 1.0f;

          float* q =
              loc_cands.data() + static_cast<std::size_t>(i) *
                                     static_cast<std::size_t>(active_dim_);
          for (int j = 0; j < active_dim_; ++j) q[j] = qa[j];
          const float scale = 0.20f + 0.50f * lrng.uniform01();
          const float lat = (lrng.uniform01() * 2.0f - 1.0f) * scale;
          const float lon = (lrng.uniform01() * 2.0f - 1.0f) * 0.25f * scale;
          q[base_xy_[0]] =
              clamp_or_wrap_(base_xy_[0], qa[base_xy_[0]] + lat * nx +
                                              lon * tx / std::max(tlen, 1e-3f));
          q[base_xy_[1]] =
              clamp_or_wrap_(base_xy_[1], qa[base_xy_[1]] + lat * ny +
                                              lon * ty / std::max(tlen, 1e-3f));
          if (idx_theta >= 0) {
            q[idx_theta] = wrap_angle_(
                qa[idx_theta] + (lrng.uniform01() * 2.0f - 1.0f) * 0.65f);
          }
          if (idx_ankle >= 0) {
            q[idx_ankle] = clamp_or_wrap_(
                idx_ankle, qa[idx_ankle] + lrng.uniform(-0.10f, 0.30f));
          }
          if (idx_wpitch >= 0) {
            q[idx_wpitch] = clamp_or_wrap_(
                idx_wpitch, qa[idx_wpitch] + lrng.uniform(-0.20f, 0.30f));
          }
          if (idx_wyaw >= 0) {
            q[idx_wyaw] = clamp_or_wrap_(
                idx_wyaw, qa[idx_wyaw] + lrng.uniform(-0.35f, 0.35f));
          }
          for (int j = 0; j < active_dim_; ++j) {
            const int fj =
                is_subgroup_ ? active_indices_[static_cast<std::size_t>(j)] : j;
            if (fj >= 7 && fj != 14 && fj != 15 && fj != 16) {
              q[j] = clamp_or_wrap_(
                  j, qa[j] + (lrng.uniform01() * 2.0f - 1.0f) * 0.30f);
            }
          }
        }
        std::vector<uint8_t> loc_ok(static_cast<std::size_t>(n_try), 0);
        validate_active_batch_(loc_cands.data(),
                               static_cast<std::size_t>(n_try), loc_ok.data(),
                               threads);
        std::vector<int> valid_loc;
        for (int i = 0; i < n_try; ++i) {
          if (loc_ok[static_cast<std::size_t>(i)]) valid_loc.push_back(i);
        }
        const int nv_loc = static_cast<int>(valid_loc.size());
        std::vector<PathVec> loc_paths(static_cast<std::size_t>(nv_loc));
        std::vector<uint8_t> loc_path_ok(static_cast<std::size_t>(nv_loc), 0);
        std::vector<int> loc_checks(static_cast<std::size_t>(nv_loc), 0);

#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) \
    num_threads(threads) if (threads > 1 && nv_loc >= 4)
#endif
        for (int idx = 0; idx < nv_loc; ++idx) {
          const int ci = valid_loc[static_cast<std::size_t>(idx)];
          const float* qv =
              loc_cands.data() + static_cast<std::size_t>(ci) *
                                     static_cast<std::size_t>(active_dim_);
          int lc = 0;
          // Try direct 3-point start -> v -> goal first.
          if (!seg_hits_balls_(q_start.data(), qv, other_balls) &&
              !seg_hits_balls_(qv, q_goal.data(), other_balls)) {
            lc += 2;
            if (validate_edge_(q_start.data(), qv, cfg.check_resolution) &&
                validate_edge_(qv, q_goal.data(), cfg.check_resolution)) {
              PathVec p = {q_start, std::vector<float>(qv, qv + active_dim_),
                           q_goal};
              clean_path_endpoints_(p, q_start, q_goal);
              if (path_length_(p) <=
                  cfg.max_detour_ratio * std::max(cost0, cost_c)) {
                loc_paths[static_cast<std::size_t>(idx)] = std::move(p);
                loc_path_ok[static_cast<std::size_t>(idx)] = 1;
                loc_checks[static_cast<std::size_t>(idx)] = lc;
                continue;
              }
            }
          }
          // Otherwise splice into resampled canonical path around a_idx.
          const int a_idx = loc_anchor[static_cast<std::size_t>(ci)];
          const int lo_i = std::max(0, a_idx - 2);
          const int hi_i =
              std::min(static_cast<int>(anchor.size()) - 1, a_idx + 2);
          if (!seg_hits_balls_(anchor[static_cast<std::size_t>(lo_i)].data(),
                               qv, other_balls) &&
              !seg_hits_balls_(qv,
                               anchor[static_cast<std::size_t>(hi_i)].data(),
                               other_balls)) {
            lc += 2;
            if (validate_edge_(anchor[static_cast<std::size_t>(lo_i)].data(),
                               qv, cfg.check_resolution) &&
                validate_edge_(qv,
                               anchor[static_cast<std::size_t>(hi_i)].data(),
                               cfg.check_resolution)) {
              PathVec left(anchor.begin(), anchor.begin() + lo_i + 1);
              left.emplace_back(qv, qv + active_dim_);
              PathVec right;
              right.emplace_back(qv, qv + active_dim_);
              right.insert(right.end(), anchor.begin() + hi_i, anchor.end());
              shortcut_path_(left, 1, cfg.check_resolution, 1, lc, true, 0.0f);
              shortcut_path_(right, 1, cfg.check_resolution, 1, lc, true, 0.0f);
              left.insert(left.end(), right.begin() + 1, right.end());
              clean_path_endpoints_(left, q_start, q_goal);
              if (path_length_(left) <=
                      cfg.max_detour_ratio * std::max(cost0, cost_c) &&
                  !path_hits_balls_(left, other_balls)) {
                loc_paths[static_cast<std::size_t>(idx)] = std::move(left);
                loc_path_ok[static_cast<std::size_t>(idx)] = 1;
              }
            }
          }
          loc_checks[static_cast<std::size_t>(idx)] = lc;
        }
        for (int lc : loc_checks) edges_checked += lc;
        for (int idx = 0;
             idx < nv_loc && static_cast<int>(class_paths.size()) < quota;
             ++idx) {
          if (!loc_path_ok[static_cast<std::size_t>(idx)]) continue;
          try_accept(std::move(loc_paths[static_cast<std::size_t>(idx)]), 0.03f,
                     0.08f);
        }
      }

      // 5) Guaranteed fill to exact quota from validated class particles.
      const std::size_t unique_cnt = class_paths.size();
      for (int i = 0; i < quota; ++i) {
        out_paths.push_back(
            class_paths[static_cast<std::size_t>(i) % unique_cnt]);
        out_groups.push_back(c);
      }
    }
  }

  auto to_eigen_waypoints_(const std::vector<std::vector<float>>& path,
                           const Eigen::VectorXd& exact_start,
                           const Eigen::VectorXd& exact_goal) const
      -> PrmWaypoints {
    PrmWaypoints out(static_cast<Eigen::Index>(path.size()), active_dim_);
    for (std::size_t i = 0; i < path.size(); ++i) {
      for (int j = 0; j < active_dim_; ++j) {
        out(static_cast<Eigen::Index>(i), j) =
            static_cast<double>(path[i][static_cast<std::size_t>(j)]);
      }
    }
    if (out.rows() >= 2) {
      out.row(0) = exact_start.transpose();
      out.row(out.rows() - 1) = exact_goal.transpose();
    }
    return out;
  }

  // Robot state & limits
  int active_dim_;
  bool is_subgroup_;
  std::vector<int> active_indices_;
  std::vector<float> frozen_config_;
  std::vector<MimicRule> mimic_rules_;
  std::vector<uint8_t> is_periodic_;
  std::vector<float> weights_;
  std::array<int, 2> base_xy_{0, 1};
  JointLimits joint_limits_;
  std::vector<float> active_lo_;
  std::vector<float> active_hi_;

  // VAMP collision environment
  FloatEnv float_env_;
  VampEnv env_;
  bool has_grid_box_ = false;
  std::array<float, 3> grid_origin_{0.0f, 0.0f, 0.0f};
  std::array<float, 3> grid_upper_{0.0f, 0.0f, 0.0f};
  std::array<float, 3> grid_spacing_{0.1f, 0.1f, 0.1f};
  std::array<std::size_t, 3> grid_size_{0, 0, 0};

  // Persistent lazy roadmap state
  uint64_t env_epoch_ = 1;
  uint64_t vertices_revalidated_epoch_ = 0;
  uint64_t clearance_epoch_ = 0;
  bool roadmap_built_ = false;
  uint32_t halton_cursor_ = 0;
  uint64_t rng_state_ = 0x123456789ABCDEF0ULL;
  std::vector<float> last_goal_;
  std::vector<float> vertices_;
  std::vector<uint8_t> vertex_valid_;
  std::vector<float> vertex_clearance_;
  std::vector<std::vector<AdjEntry>> adj_;
  std::vector<Edge> edges_;
};

}  // namespace autolife
