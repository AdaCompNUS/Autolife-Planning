/**
 * Pure-OMPL optional interfaces for batch SIMD validity checking and
 * cached constrained-geodesic validation.
 *
 * Kept separate from VAMP headers so pure-OMPL planners such as
 * ``DiversePRM`` remain embodiment- and collision-backend-agnostic while
 * unlocking full SIMD batching whenever backed by VAMP.
 */

#pragma once

#include <ompl/base/State.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace autolife {

/// Optional mixin for an ``ompl::base::StateValidityChecker`` that can
/// evaluate a batch of states together (e.g., via SIMD FK/CC).
class BatchStateValidityChecker {
 public:
  virtual ~BatchStateValidityChecker() = default;

  /// Preferred batch width (e.g., ``vamp::FloatVectorWidth``).
  virtual auto batchWidth() const -> std::size_t = 0;

  /// Validate ``count`` states in ``states`` and write ``0`` or ``1`` to
  /// ``out_valid[0 .. count-1]``.
  virtual void validateBatch(const ompl::base::State* const* states,
                             std::size_t count,
                             std::uint8_t* out_valid) const = 0;
};

/// Outcome of traversing and validating a constrained discrete geodesic.
enum class GeodesicCheckStatus : std::uint8_t {
  /// Reached ``s2`` on the manifold and every checked state is valid.
  kValid = 0,
  /// Manifold traversal encountered a colliding state; unvisited segments
  /// are unknown.
  kInvalid = 1,
  /// Manifold projection or continuity failed regardless of obstacles.
  kManifoldFailed = 2,
};

/// Optional mixin for a constrained ``ompl::base::MotionValidator`` that
/// records projected geodesic points for zero-projection SIMD revalidation
/// across environment updates.
class GeodesicMotionValidator {
 public:
  virtual ~GeodesicMotionValidator() = default;

  /// Traverse the discrete geodesic from ``s1`` to ``s2`` and validate it in
  /// SIMD batches.  On ``kValid``, ``out_flat_pts`` stores the contiguous
  /// ``float`` coordinates (stride = active dimension) of every checked
  /// state along the edge.
  virtual auto checkAndRecordGeodesic(const ompl::base::State* s1,
                                      const ompl::base::State* s2,
                                      std::vector<float>& out_flat_pts) const
      -> GeodesicCheckStatus = 0;

  /// Revalidate a previously recorded geodesic point sequence against the
  /// current environment without re-projecting onto the manifold.
  virtual auto validateCachedGeodesic(const std::vector<float>& flat_pts) const
      -> bool = 0;
};

}  // namespace autolife
