/**
 * OMPL ↔ VAMP state validity and motion validators.
 *
 * Two pairs of classes for unconstrained Euclidean motion:
 *
 *  - ``AutolifeValidityChecker`` / ``AutolifeMotionValidator``
 *      Full-body planner: the OMPL state already has 24 DOFs, so we
 *      copy it straight into a VAMP ``Robot::Configuration``.
 *
 *  - ``SubgroupValidityChecker`` / ``SubgroupMotionValidator``
 *      Subgroup planner: the OMPL state is the reduced active subset.
 *      We expand it to a 24-DOF body via ``active_indices`` +
 *      ``frozen_config`` before calling VAMP.
 *
 * Both validity checkers inherit from ``VampBatchValidityChecker``
 * (``BatchStateValidityChecker``), exposing 8-wide SIMD ``fkcc<kRake>``
 * batch validation for roadmap construction and environment revalidation.
 *
 * For constrained manifold spaces (``ProjectedStateSpace``),
 * ``ConstrainedVampMotionValidator`` walks the exact discrete geodesic
 * recurrence without per-step heap allocations and validates projected
 * states in ``kRake``-wide SIMD blocks via ``fkcc<kRake>``.  It also
 * implements ``GeodesicMotionValidator`` so persistent roadmaps
 * (``DiversePRM``) can cache projected geodesic points and revalidate
 * them in pure SIMD batches across environment updates with zero
 * re-projection.
 */

#pragma once

#include <ompl/base/Constraint.h>
#include <ompl/base/MotionValidator.h>
#include <ompl/base/SpaceInformation.h>
#include <ompl/base/State.h>
#include <ompl/base/StateValidityChecker.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/base/spaces/WrapperStateSpace.h>
#include <ompl/base/spaces/constraint/ConstrainedStateSpace.h>
#include <ompl/base/spaces/constraint/ProjectedStateSpace.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vamp/collision/environment.hh>
#include <vamp/planning/validate.hh>
#include <vector>

#include "batch_interfaces.hpp"
// Our autolife FK/collision header lives in-tree so the vamp submodule
// stays a pure header-only third-party dep. ``ext/ompl_vamp`` is on the
// include path, which makes this resolve to
// ``ext/ompl_vamp/robot/autolife.hh``.
#include "robot/autolife.hh"

namespace autolife {

namespace ob = ompl::base;

using Robot = vamp::robots::Autolife;
inline constexpr std::size_t kRake = vamp::FloatVectorWidth;
using VampEnv = vamp::collision::Environment<vamp::FloatVector<kRake>>;
using FloatEnv = vamp::collision::Environment<float>;

// Unwrap a state for either a plain RealVectorStateSpace or a
// ConstrainedStateSpace (which inherits from WrapperStateSpace and
// holds the wrapped real-vector state internally).  Lets the same
// validity checker run in both planning modes.
inline auto extract_real_state(const ob::State* state)
    -> const ob::RealVectorStateSpace::StateType* {
  if (auto* wrapper =
          dynamic_cast<const ob::WrapperStateSpace::StateType*>(state)) {
    return wrapper->getState()->as<ob::RealVectorStateSpace::StateType>();
  }
  return state->as<ob::RealVectorStateSpace::StateType>();
}

// For a motion that failed its check: walks the states VAMP's
// ``validate_motion`` samples on the straight line (``t = k / n``,
// ``k = 1..n``) in order and reports the last valid one, as OMPL's
// ``checkMotion(s1, s2, last_valid)`` contract asks: its fraction in
// ``last_valid.second`` and, when ``last_valid.first`` is given, the state.
inline void find_last_valid(const ob::SpaceInformation* si, const ob::State* s1,
                            const ob::State* s2,
                            std::pair<ob::State*, double>& last_valid) {
  const auto& space = si->getStateSpace();
  const double steps =
      std::ceil(space->distance(s1, s2) / kRake * Robot::resolution);
  const int n = static_cast<int>(kRake * std::max(steps, 1.0));
  auto* s = space->allocState();
  int k = 1;
  for (; k <= n; ++k) {
    space->interpolate(s1, s2, static_cast<double>(k) / n, s);
    if (!si->isValid(s)) break;
  }
  space->freeState(s);
  last_valid.second = static_cast<double>(k - 1) / n;
  if (last_valid.first)
    space->interpolate(s1, s2, last_valid.second, last_valid.first);
}

// ─── Shared SIMD batch validity base ────────────────────────────────

class VampBatchValidityChecker : public ob::StateValidityChecker,
                                 public BatchStateValidityChecker {
 public:
  VampBatchValidityChecker(const ob::SpaceInformationPtr& si,
                           const VampEnv& env)
      : ob::StateValidityChecker(si),
        env_(env),
        is_wrapped_(dynamic_cast<const ob::WrapperStateSpace*>(
                        si->getStateSpace().get()) != nullptr) {}

  inline const double* stateValues(const ob::State* state) const {
    if (is_wrapped_) {
      return state->as<ob::WrapperStateSpace::StateType>()
          ->getState()
          ->as<ob::RealVectorStateSpace::StateType>()
          ->values;
    }
    return state->as<ob::RealVectorStateSpace::StateType>()->values;
  }

  auto batchWidth() const -> std::size_t override { return kRake; }

  virtual auto activeDim() const -> int = 0;

  virtual void packLaneDouble(const double* active_vals, std::size_t lane,
                              float* blk_buf) const = 0;

  virtual void packLaneFloat(const float* active_vals, std::size_t lane,
                             float* blk_buf) const = 0;

  /// Pad lanes ``[filled .. kRake - 1]`` by duplicating lane 0 so a partial
  /// SIMD block preserves exact validity semantics without false failures.
  static void padTailLanes(float* blk_buf, std::size_t filled) {
    for (std::size_t d = 0; d < Robot::dimension; ++d) {
      const float v0 = blk_buf[d * kRake];
      for (std::size_t lane = filled; lane < kRake; ++lane) {
        blk_buf[d * kRake + lane] = v0;
      }
    }
  }

  /// Evaluate a fully packed ``Robot::dimension * kRake`` SIMD block.
  auto validateBlock(const float* blk_buf) const -> bool {
    typename Robot::template ConfigurationBlock<kRake> block(blk_buf);
    return env_.attachments ? Robot::template fkcc_attach<kRake>(env_, block)
                            : Robot::template fkcc<kRake>(env_, block);
  }

  /// Evaluate one lane of a packed SIMD block (used only on failing blocks).
  auto validateSingleLane(const float* blk_buf, std::size_t lane) const
      -> bool {
    alignas(Robot::Configuration::S::Alignment)
        std::array<float, Robot::Configuration::num_scalars>
            cfg{};
    for (std::size_t d = 0; d < Robot::dimension; ++d) {
      cfg[d] = blk_buf[d * kRake + lane];
    }
    Robot::Configuration c(cfg.data());
    return vamp::planning::validate_motion<Robot, kRake, 1>(c, c, env_);
  }

  void validateBatch(const ob::State* const* states, std::size_t count,
                     std::uint8_t* out_valid) const override {
    if (count == 0) return;
    alignas(vamp::FloatVectorAlignment)
        std::array<float, Robot::dimension * kRake>
            blk_buf{};
    for (std::size_t i = 0; i < count; i += kRake) {
      const std::size_t chunk = std::min(kRake, count - i);
      for (std::size_t lane = 0; lane < chunk; ++lane) {
        packLaneDouble(stateValues(states[i + lane]), lane, blk_buf.data());
      }
      if (chunk < kRake) padTailLanes(blk_buf.data(), chunk);
      if (validateBlock(blk_buf.data())) {
        for (std::size_t lane = 0; lane < chunk; ++lane) {
          out_valid[i + lane] = 1;
        }
      } else {
        for (std::size_t lane = 0; lane < chunk; ++lane) {
          out_valid[i + lane] =
              validateSingleLane(blk_buf.data(), lane) ? 1 : 0;
        }
      }
    }
  }

  /// Validate ``count`` contiguous ``float`` active-space configurations
  /// (stride = ``activeDim()``) in ``kRake``-wide SIMD blocks with early exit.
  auto validateFlatFloats(const float* pts, std::size_t count) const -> bool {
    if (count == 0) return true;
    const std::size_t stride = static_cast<std::size_t>(activeDim());
    alignas(vamp::FloatVectorAlignment)
        std::array<float, Robot::dimension * kRake>
            blk_buf{};
    for (std::size_t i = 0; i < count; i += kRake) {
      const std::size_t chunk = std::min(kRake, count - i);
      for (std::size_t lane = 0; lane < chunk; ++lane) {
        packLaneFloat(pts + (i + lane) * stride, lane, blk_buf.data());
      }
      if (chunk < kRake) padTailLanes(blk_buf.data(), chunk);
      if (!validateBlock(blk_buf.data())) return false;
    }
    return true;
  }

 protected:
  const VampEnv& env_;
  bool is_wrapped_ = false;
};

// ─── Full-body checkers ─────────────────────────────────────────────

class AutolifeValidityChecker : public VampBatchValidityChecker {
 public:
  AutolifeValidityChecker(const ob::SpaceInformationPtr& si, const VampEnv& env)
      : VampBatchValidityChecker(si, env) {}

  auto isValid(const ob::State* state) const -> bool override {
    auto config = ompl_to_vamp(state);
    return vamp::planning::validate_motion<Robot, kRake, 1>(config, config,
                                                            env_);
  }

  auto activeDim() const -> int override {
    return static_cast<int>(Robot::dimension);
  }

  void packLaneDouble(const double* active_vals, std::size_t lane,
                      float* blk_buf) const override {
    for (std::size_t d = 0; d < Robot::dimension; ++d) {
      blk_buf[d * kRake + lane] = static_cast<float>(active_vals[d]);
    }
  }

  void packLaneFloat(const float* active_vals, std::size_t lane,
                     float* blk_buf) const override {
    for (std::size_t d = 0; d < Robot::dimension; ++d) {
      blk_buf[d * kRake + lane] = active_vals[d];
    }
  }

 private:
  auto ompl_to_vamp(const ob::State* state) const -> Robot::Configuration {
    alignas(Robot::Configuration::S::Alignment)
        std::array<float, Robot::Configuration::num_scalars>
            buf{};
    const double* vals = stateValues(state);
    for (std::size_t i = 0; i < Robot::dimension; ++i)
      buf[i] = static_cast<float>(vals[i]);
    return Robot::Configuration(buf.data());
  }
};

class AutolifeMotionValidator : public ob::MotionValidator {
 public:
  AutolifeMotionValidator(const ob::SpaceInformationPtr& si, const VampEnv& env)
      : ob::MotionValidator(si), env_(env) {}

  auto checkMotion(const ob::State* s1, const ob::State* s2) const
      -> bool override {
    return vamp::planning::validate_motion<Robot, kRake, Robot::resolution>(
        ompl_to_vamp(s1), ompl_to_vamp(s2), env_);
  }

  auto checkMotion(const ob::State* s1, const ob::State* s2,
                   std::pair<ob::State*, double>& last_valid) const
      -> bool override {
    if (checkMotion(s1, s2)) return true;
    find_last_valid(si_, s1, s2, last_valid);
    return false;
  }

 private:
  const VampEnv& env_;

  static auto ompl_to_vamp(const ob::State* state) -> Robot::Configuration {
    alignas(Robot::Configuration::S::Alignment)
        std::array<float, Robot::Configuration::num_scalars>
            buf{};
    const double* vals = extract_real_state(state)->values;
    for (std::size_t i = 0; i < Robot::dimension; ++i)
      buf[i] = static_cast<float>(vals[i]);
    return Robot::Configuration(buf.data());
  }
};

// ─── Subgroup checkers (reduced dim → full config → VAMP) ───────────

class SubgroupValidityChecker : public VampBatchValidityChecker {
 public:
  SubgroupValidityChecker(const ob::SpaceInformationPtr& si, const VampEnv& env,
                          std::vector<int> active_indices,
                          std::vector<float> frozen_config)
      : VampBatchValidityChecker(si, env),
        active_(std::move(active_indices)),
        frozen_(std::move(frozen_config)) {}

  auto isValid(const ob::State* state) const -> bool override {
    auto config = expand(state);
    return vamp::planning::validate_motion<Robot, kRake, 1>(config, config,
                                                            env_);
  }

  auto activeDim() const -> int override {
    return static_cast<int>(active_.size());
  }

  void packLaneDouble(const double* active_vals, std::size_t lane,
                      float* blk_buf) const override {
    for (std::size_t d = 0; d < Robot::dimension; ++d) {
      blk_buf[d * kRake + lane] = frozen_[d];
    }
    for (std::size_t k = 0; k < active_.size(); ++k) {
      blk_buf[static_cast<std::size_t>(active_[k]) * kRake + lane] =
          static_cast<float>(active_vals[k]);
    }
  }

  void packLaneFloat(const float* active_vals, std::size_t lane,
                     float* blk_buf) const override {
    for (std::size_t d = 0; d < Robot::dimension; ++d) {
      blk_buf[d * kRake + lane] = frozen_[d];
    }
    for (std::size_t k = 0; k < active_.size(); ++k) {
      blk_buf[static_cast<std::size_t>(active_[k]) * kRake + lane] =
          active_vals[k];
    }
  }

 private:
  std::vector<int> active_;
  std::vector<float> frozen_;

  auto expand(const ob::State* state) const -> Robot::Configuration {
    alignas(Robot::Configuration::S::Alignment)
        std::array<float, Robot::Configuration::num_scalars>
            buf{};
    std::copy(frozen_.begin(), frozen_.end(), buf.begin());
    const double* vals = stateValues(state);
    for (std::size_t i = 0; i < active_.size(); ++i)
      buf[active_[i]] = static_cast<float>(vals[i]);
    return Robot::Configuration(buf.data());
  }
};

class SubgroupMotionValidator : public ob::MotionValidator {
 public:
  SubgroupMotionValidator(const ob::SpaceInformationPtr& si, const VampEnv& env,
                          std::vector<int> active_indices,
                          std::vector<float> frozen_config)
      : ob::MotionValidator(si),
        env_(env),
        active_(std::move(active_indices)),
        frozen_(std::move(frozen_config)) {}

  auto checkMotion(const ob::State* s1, const ob::State* s2) const
      -> bool override {
    return vamp::planning::validate_motion<Robot, kRake, Robot::resolution>(
        expand(s1), expand(s2), env_);
  }

  auto checkMotion(const ob::State* s1, const ob::State* s2,
                   std::pair<ob::State*, double>& last_valid) const
      -> bool override {
    if (checkMotion(s1, s2)) return true;
    find_last_valid(si_, s1, s2, last_valid);
    return false;
  }

 private:
  const VampEnv& env_;
  std::vector<int> active_;
  std::vector<float> frozen_;

  auto expand(const ob::State* state) const -> Robot::Configuration {
    alignas(Robot::Configuration::S::Alignment)
        std::array<float, Robot::Configuration::num_scalars>
            buf{};
    std::copy(frozen_.begin(), frozen_.end(), buf.begin());
    const double* vals = extract_real_state(state)->values;
    for (std::size_t i = 0; i < active_.size(); ++i)
      buf[active_[i]] = static_cast<float>(vals[i]);
    return Robot::Configuration(buf.data());
  }
};

// ─── Fast zero-allocation ProjectedStateSpace ───────────────────────

/// Drop-in ``ompl::base::ProjectedStateSpace`` subclass that keeps exact
/// discrete-geodesic semantics while replacing per-step OMPL heap state
/// allocations and virtual dispatches with stack/thread-local flat buffers.
///
/// Also provides ``densifyEdge()`` so path densification computes each edge's
/// discrete geodesic once (O(N)) rather than re-marching it per output
/// waypoint (O(N^2)).
class FastProjectedStateSpace : public ob::ProjectedStateSpace {
 public:
  FastProjectedStateSpace(const ob::StateSpacePtr& ambient_space,
                          const ob::ConstraintPtr& constraint)
      : ob::ProjectedStateSpace(ambient_space, constraint),
        dim_(static_cast<int>(ambient_space->getDimension())),
        is_euclidean_(dynamic_cast<const ob::RealVectorStateSpace*>(
                          ambient_space.get()) != nullptr) {}

  auto distance(const ob::State* state1, const ob::State* state2) const
      -> double override {
    if (!is_euclidean_)
      return ob::ProjectedStateSpace::distance(state1, state2);
    const double* a =
        state1->as<ob::ConstrainedStateSpace::StateType>()->data();
    const double* b =
        state2->as<ob::ConstrainedStateSpace::StateType>()->data();
    double sum = 0.0;
    for (int i = 0; i < dim_; ++i) {
      const double diff = a[i] - b[i];
      sum += diff * diff;
    }
    return std::sqrt(sum);
  }

  void interpolate(const ob::State* from, const ob::State* to, double t,
                   ob::State* state) const override {
    if (t <= 0.0) {
      if (state != from) copyState(state, from);
      return;
    }
    const double* from_ptr =
        from->as<ob::ConstrainedStateSpace::StateType>()->data();
    const double* to_ptr =
        to->as<ob::ConstrainedStateSpace::StateType>()->data();
    double* dst_ptr = state->as<ob::ConstrainedStateSpace::StateType>()->data();

    const Eigen::Map<const Eigen::VectorXd> v_from(from_ptr, dim_);
    const Eigen::Map<const Eigen::VectorXd> v_to(to_ptr, dim_);
    Eigen::Map<Eigen::VectorXd> v_dst(dst_ptr, dim_);

    const double direct_dist = (v_to - v_from).norm();
    if (direct_dist <= delta_) {
      v_dst = (t >= 1.0) ? v_to : v_from;
      return;
    }

    thread_local std::vector<double> pts;
    thread_local std::vector<double> cum;
    if (!traceGeodesicFlat_(from_ptr, to_ptr, pts, cum)) {
      v_dst = v_from;
      return;
    }
    if (t >= 1.0) {
      v_dst = v_to;
      return;
    }

    const std::size_t n = cum.size();
    const double last = cum.back();
    if (n <= 1 || last <= std::numeric_limits<double>::epsilon()) {
      v_dst = v_from;
      return;
    }

    // Match ConstrainedStateSpace::geodesicInterpolate: find the first index
    // with cum[i] / last > t, then pick the closer of i and i + 1 (or i - 1
    // when strictly closer to target arc length).
    const double target = t * last;
    auto it = std::upper_bound(cum.begin(), cum.end(), target);
    std::size_t idx = static_cast<std::size_t>(it - cum.begin());
    if (idx >= n) {
      idx = n - 1;
    } else if (idx > 0) {
      if ((target - cum[idx - 1]) < (cum[idx] - target)) {
        --idx;
      }
    }
    std::copy_n(pts.data() + idx * static_cast<std::size_t>(dim_), dim_,
                dst_ptr);
  }

  /// Densify a single manifold edge ``(from, to)`` into ``n_segments`` equal
  /// arc-length segments, appending the ``n_segments - 1`` interior states to
  /// ``out_states``.  Computes the discrete geodesic once in O(d / delta)
  /// instead of calling ``interpolate`` O(n_segments) times.
  auto densifyEdge(const ob::State* from, const ob::State* to, int n_segments,
                   std::vector<ob::State*>& out_states) const -> bool {
    if (n_segments <= 1) return true;
    const double* from_ptr =
        from->as<ob::ConstrainedStateSpace::StateType>()->data();
    const double* to_ptr =
        to->as<ob::ConstrainedStateSpace::StateType>()->data();

    thread_local std::vector<double> pts;
    thread_local std::vector<double> cum;
    if (!traceGeodesicFlat_(from_ptr, to_ptr, pts, cum)) return false;

    const std::size_t d = static_cast<std::size_t>(dim_);
    const Eigen::Map<const Eigen::VectorXd> last_pt(
        pts.data() + (cum.size() - 1) * d, dim_);
    const Eigen::Map<const Eigen::VectorXd> v_to(to_ptr, dim_);
    const double tail_len = (v_to - last_pt).norm();
    if (tail_len > 1e-12) {
      const double new_cum = cum.back() + tail_len;
      pts.insert(pts.end(), to_ptr, to_ptr + d);
      cum.push_back(new_cum);
    }

    const std::size_t m = cum.size();
    const double total = cum.back();
    if (m < 2 || total <= 1e-12) {
      for (int k = 1; k < n_segments; ++k) {
        out_states.push_back(cloneState(from));
      }
      return true;
    }

    // Pick the nearest validated discrete-geodesic node for each target arc
    // length, matching OMPL ConstrainedStateSpace::geodesicInterpolate in O(N)
    // so every emitted waypoint lies on the exact checked geodesic (never
    // introducing unchecked sub-delta corner grazes).
    std::size_t seg = 0;
    for (int k = 1; k < n_segments; ++k) {
      const double target =
          total * static_cast<double>(k) / static_cast<double>(n_segments);
      while (seg + 2 < m && cum[seg + 1] < target) ++seg;
      const std::size_t pick =
          ((target - cum[seg]) <= (cum[seg + 1] - target)) ? seg : (seg + 1);

      ob::State* s = allocState();
      double* dst = s->as<ob::ConstrainedStateSpace::StateType>()->data();
      std::copy_n(pts.data() + pick * d, d, dst);
      out_states.push_back(s);
    }
    return true;
  }

 private:
  auto traceGeodesicFlat_(const double* from_ptr, const double* to_ptr,
                          std::vector<double>& pts,
                          std::vector<double>& cum) const -> bool {
    const std::size_t d = static_cast<std::size_t>(dim_);
    pts.clear();
    cum.clear();
    pts.insert(pts.end(), from_ptr, from_ptr + d);
    cum.push_back(0.0);

    const Eigen::Map<const Eigen::VectorXd> v_to(to_ptr, dim_);
    alignas(32) std::array<double, Robot::dimension> prev_buf{};
    alignas(32) std::array<double, Robot::dimension> scratch_buf{};
    Eigen::Map<Eigen::VectorXd> prev(prev_buf.data(), dim_);
    Eigen::Map<Eigen::VectorXd> scratch(scratch_buf.data(), dim_);
    std::copy_n(from_ptr, d, prev_buf.data());

    const double tolerance = delta_;
    double dist = (v_to - prev).norm();
    if (dist <= tolerance) return true;

    const double max_len = dist * lambda_;
    const double max_step = lambda_ * tolerance;
    double total = 0.0;

    const std::size_t est =
        static_cast<std::size_t>(std::ceil(dist / tolerance)) + 2;
    if (pts.capacity() < est * d) pts.reserve(est * d);
    if (cum.capacity() < est) cum.reserve(est);

    do {
      scratch.noalias() = prev + (tolerance / dist) * (v_to - prev);
      if (!constraint_->project(scratch)) return false;
      const double step = (scratch - prev).norm();
      if (step > max_step) return false;
      total += step;
      if (total > max_len) return false;
      const double new_dist = (v_to - scratch).norm();
      if (new_dist >= dist) return false;

      dist = new_dist;
      prev = scratch;
      pts.insert(pts.end(), scratch.data(), scratch.data() + d);
      cum.push_back(total);
    } while (dist >= tolerance);

    return dist <= tolerance;
  }

  int dim_;
  bool is_euclidean_ = false;
};

// ─── Constrained SIMD motion validator (ProjectedStateSpace + VAMP) ──

/// SIMD-batched motion validator for ``ompl::base::ProjectedStateSpace``.
///
/// Mirrors ``ProjectedStateSpace::discreteGeodesic`` step for step without
/// per-step heap allocations and packs projected states into ``kRake``-wide
/// VAMP SIMD blocks (``Robot::fkcc<kRake>``) instead of invoking scalar
/// ``isValid()`` at every step.
///
/// For 2-arg ``checkMotion(s1, s2)`` and ``checkAndRecordGeodesic``, the
/// endpoint ``s2`` is packed into lane 0 of the very first SIMD block so
/// motions toward an invalid target fail on block 0 (at zero extra ``fkcc``
/// cost on valid motions).  Cached geodesics are reordered into coarse-to-fine
/// interval-bisection order so subsequent environment revalidations catch
/// mid-edge collisions in the first SIMD block.
class ConstrainedVampMotionValidator : public ob::MotionValidator,
                                       public GeodesicMotionValidator {
 public:
  ConstrainedVampMotionValidator(const ob::SpaceInformationPtr& si,
                                 const ob::ConstrainedStateSpace& ss,
                                 const VampBatchValidityChecker* checker)
      : ob::MotionValidator(si),
        ss_(ss),
        constraint_(ss.getConstraint()),
        checker_(checker),
        dim_(static_cast<int>(ss.getDimension())) {}

  auto checkMotion(const ob::State* s1, const ob::State* s2) const
      -> bool override {
    const auto st = traverseAndValidate_(s1, s2, nullptr);
    if (st == GeodesicCheckStatus::kValid) {
      ++valid_;
      return true;
    }
    ++invalid_;
    return false;
  }

  auto checkMotion(const ob::State* s1, const ob::State* s2,
                   std::pair<ob::State*, double>& last_valid) const
      -> bool override {
    const Eigen::Map<const Eigen::VectorXd> from(
        s1->as<ob::ConstrainedStateSpace::StateType>()->data(), dim_);
    const Eigen::Map<const Eigen::VectorXd> to(
        s2->as<ob::ConstrainedStateSpace::StateType>()->data(), dim_);

    const double total_dist = (to - from).norm();
    const double tolerance = ss_.getDelta();
    const double lambda = ss_.getLambda();

    auto write_last_valid = [&](const Eigen::VectorXd& pt) {
      if (last_valid.first != nullptr) {
        double* dst =
            last_valid.first->as<ob::ConstrainedStateSpace::StateType>()
                ->data();
        for (int i = 0; i < dim_; ++i) dst[i] = pt[i];
      }
      if (total_dist <= 1e-12) {
        last_valid.second = 0.0;
      } else {
        const double rem = (to - pt).norm();
        last_valid.second = std::clamp(1.0 - rem / total_dist, 0.0, 1.0);
      }
    };

    if (total_dist <= tolerance) {
      if (constraint_->isSatisfied(to) && checker_->isValid(s2)) {
        ++valid_;
        return true;
      }
      write_last_valid(from);
      ++invalid_;
      return false;
    }

    alignas(32) std::array<double, Robot::dimension> prev_buf{};
    alignas(32) std::array<double, Robot::dimension> scratch_buf{};
    Eigen::Map<Eigen::VectorXd> prev(prev_buf.data(), dim_);
    Eigen::Map<Eigen::VectorXd> scratch(scratch_buf.data(), dim_);
    prev = from;

    double dist = total_dist;
    const double max_len = dist * lambda;
    double total = 0.0;

    // Buffer up to kRake projected double configs before SIMD checking.
    std::array<std::array<double, Robot::dimension>, kRake> block_pts{};
    alignas(vamp::FloatVectorAlignment)
        std::array<float, Robot::dimension * kRake>
            blk_buf{};
    std::size_t count = 0;
    alignas(32) std::array<double, Robot::dimension> last_ok_buf{};
    Eigen::Map<Eigen::VectorXd> last_ok(last_ok_buf.data(), dim_);
    last_ok = from;

    auto flush_block = [&]() -> bool {
      if (count == 0) return true;
      if (count < kRake)
        VampBatchValidityChecker::padTailLanes(blk_buf.data(), count);
      if (checker_->validateBlock(blk_buf.data())) {
        last_ok = Eigen::Map<const Eigen::VectorXd>(block_pts[count - 1].data(),
                                                    dim_);
        count = 0;
        return true;
      }
      // Block failed: find exact first failing lane sequentially.
      for (std::size_t lane = 0; lane < count; ++lane) {
        if (!checker_->validateSingleLane(blk_buf.data(), lane)) {
          write_last_valid(last_ok);
          return false;
        }
        last_ok =
            Eigen::Map<const Eigen::VectorXd>(block_pts[lane].data(), dim_);
      }
      count = 0;
      return true;
    };

    do {
      scratch.noalias() = prev + (tolerance / dist) * (to - prev);
      if (!constraint_->project(scratch)) {
        if (!flush_block()) {
          ++invalid_;
          return false;
        }
        write_last_valid(last_ok);
        ++invalid_;
        return false;
      }
      const double step = (scratch - prev).norm();
      if (step > lambda * tolerance) {
        if (!flush_block()) {
          ++invalid_;
          return false;
        }
        write_last_valid(last_ok);
        ++invalid_;
        return false;
      }
      total += step;
      if (total > max_len) {
        if (!flush_block()) {
          ++invalid_;
          return false;
        }
        write_last_valid(last_ok);
        ++invalid_;
        return false;
      }
      const double new_dist = (to - scratch).norm();
      if (new_dist >= dist) {
        if (!flush_block()) {
          ++invalid_;
          return false;
        }
        write_last_valid(last_ok);
        ++invalid_;
        return false;
      }

      for (int i = 0; i < dim_; ++i) block_pts[count][i] = scratch[i];
      checker_->packLaneDouble(scratch.data(), count, blk_buf.data());
      ++count;
      dist = new_dist;
      prev = scratch;

      if (count == kRake && !flush_block()) {
        ++invalid_;
        return false;
      }
    } while (dist >= tolerance);

    if (!flush_block()) {
      ++invalid_;
      return false;
    }

    // Validate endpoint s2 last (matching OMPL ConstrainedMotionValidator).
    if (!constraint_->isSatisfied(to) || !checker_->isValid(s2)) {
      write_last_valid(last_ok);
      ++invalid_;
      return false;
    }

    ++valid_;
    return true;
  }

  auto checkAndRecordGeodesic(const ob::State* s1, const ob::State* s2,
                              std::vector<float>& out_flat_pts) const
      -> GeodesicCheckStatus override {
    out_flat_pts.clear();
    const auto st = traverseAndValidate_(s1, s2, &out_flat_pts);
    if (st == GeodesicCheckStatus::kValid) {
      reorderCoarseToFine_(out_flat_pts, static_cast<std::size_t>(dim_));
      ++valid_;
    } else {
      out_flat_pts.clear();
      ++invalid_;
    }
    return st;
  }

  auto validateCachedGeodesic(const std::vector<float>& flat_pts) const
      -> bool override {
    const std::size_t n = flat_pts.size() / static_cast<std::size_t>(dim_);
    const bool ok = checker_->validateFlatFloats(flat_pts.data(), n);
    if (ok) {
      ++valid_;
    } else {
      ++invalid_;
    }
    return ok;
  }

 private:
  /// Permute ``m`` contiguous ``dim``-float points into interval-bisection
  /// coarse-to-fine order so the first ``kRake`` points span the entire edge.
  /// Every original point index ``0 .. m-1`` is emitted exactly once.
  static void reorderCoarseToFine_(std::vector<float>& flat_pts,
                                   std::size_t dim) {
    const std::size_t m = flat_pts.size() / dim;
    if (m <= kRake) return;

    std::vector<std::size_t> order;
    order.reserve(m);
    std::vector<std::pair<std::size_t, std::size_t>> queue;
    queue.reserve(m);

    order.push_back(0);
    order.push_back(m - 1);
    queue.emplace_back(0, m - 1);

    for (std::size_t head = 0; head < queue.size(); ++head) {
      const auto [lo, hi] = queue[head];
      if (lo + 1 >= hi) continue;
      const std::size_t mid = lo + (hi - lo) / 2;
      order.push_back(mid);
      if (lo + 1 < mid) queue.emplace_back(lo, mid);
      if (mid + 1 < hi) queue.emplace_back(mid, hi);
    }

    std::vector<float> reordered(flat_pts.size());
    for (std::size_t i = 0; i < m; ++i) {
      std::copy_n(flat_pts.data() + order[i] * dim, dim,
                  reordered.data() + i * dim);
    }
    flat_pts.swap(reordered);
  }

  auto traverseAndValidate_(const ob::State* s1, const ob::State* s2,
                            std::vector<float>* out_flat_pts) const
      -> GeodesicCheckStatus {
    const Eigen::Map<const Eigen::VectorXd> from(
        s1->as<ob::ConstrainedStateSpace::StateType>()->data(), dim_);
    const Eigen::Map<const Eigen::VectorXd> to(
        s2->as<ob::ConstrainedStateSpace::StateType>()->data(), dim_);

    if (!constraint_->isSatisfied(to)) {
      return GeodesicCheckStatus::kManifoldFailed;
    }

    const double tolerance = ss_.getDelta();
    const double lambda = ss_.getLambda();

    alignas(32) std::array<double, Robot::dimension> prev_buf{};
    alignas(32) std::array<double, Robot::dimension> scratch_buf{};
    Eigen::Map<Eigen::VectorXd> prev(prev_buf.data(), dim_);
    Eigen::Map<Eigen::VectorXd> scratch(scratch_buf.data(), dim_);
    prev = from;

    double dist = (to - prev).norm();
    if (dist <= tolerance) {
      if (!checker_->isValid(s2)) return GeodesicCheckStatus::kInvalid;
      if (out_flat_pts != nullptr) {
        out_flat_pts->reserve(static_cast<std::size_t>(dim_));
        for (int i = 0; i < dim_; ++i)
          out_flat_pts->push_back(static_cast<float>(to[i]));
      }
      return GeodesicCheckStatus::kValid;
    }

    if (out_flat_pts != nullptr) {
      const std::size_t est =
          static_cast<std::size_t>(std::ceil(dist / tolerance)) + 2;
      out_flat_pts->reserve(est * static_cast<std::size_t>(dim_));
    }

    const double max_len = dist * lambda;
    const double max_step = lambda * tolerance;
    double total = 0.0;

    alignas(vamp::FloatVectorAlignment)
        std::array<float, Robot::dimension * kRake>
            blk_buf{};
    // Pack endpoint s2 into lane 0 of Block 0: zero extra fkcc calls on valid
    // motions, and immediate rejection on Block 0 whenever s2 is in collision.
    checker_->packLaneDouble(to.data(), 0, blk_buf.data());
    std::size_t count = 1;

    do {
      scratch.noalias() = prev + (tolerance / dist) * (to - prev);
      if (!constraint_->project(scratch)) {
        return GeodesicCheckStatus::kManifoldFailed;
      }
      const double step = (scratch - prev).norm();
      if (step > max_step) {
        return GeodesicCheckStatus::kManifoldFailed;
      }
      total += step;
      if (total > max_len) {
        return GeodesicCheckStatus::kManifoldFailed;
      }
      const double new_dist = (to - scratch).norm();
      if (new_dist >= dist) {
        return GeodesicCheckStatus::kManifoldFailed;
      }

      checker_->packLaneDouble(scratch.data(), count, blk_buf.data());
      ++count;
      if (out_flat_pts != nullptr) {
        for (int i = 0; i < dim_; ++i)
          out_flat_pts->push_back(static_cast<float>(scratch[i]));
      }

      dist = new_dist;
      prev = scratch;

      if (count == kRake) {
        if (!checker_->validateBlock(blk_buf.data())) {
          return GeodesicCheckStatus::kInvalid;
        }
        count = 0;
      }
    } while (dist >= tolerance);

    if (out_flat_pts != nullptr) {
      for (int i = 0; i < dim_; ++i)
        out_flat_pts->push_back(static_cast<float>(to[i]));
    }
    if (count > 0) {
      if (count < kRake)
        VampBatchValidityChecker::padTailLanes(blk_buf.data(), count);
      if (!checker_->validateBlock(blk_buf.data())) {
        return GeodesicCheckStatus::kInvalid;
      }
    }
    return GeodesicCheckStatus::kValid;
  }

  const ob::ConstrainedStateSpace& ss_;
  ob::ConstraintPtr constraint_;
  const VampBatchValidityChecker* checker_;
  int dim_;
};

}  // namespace autolife
