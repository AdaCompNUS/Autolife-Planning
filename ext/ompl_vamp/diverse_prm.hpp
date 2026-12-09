/**
 * DiversePRM — a pure OMPL multi-path persistent lazy PRM planner.
 *
 * Operates exclusively through OMPL's ``SpaceInformation``,
 * ``StateSpace``, ``StateSampler``, ``StateValidityChecker``,
 * ``MotionValidator``, and ``OptimizationObjective`` interfaces.  It has
 * no knowledge of any specific robot, constraint type, or downstream
 * task: when ``SpaceInformation`` wraps a ``ProjectedStateSpace``
 * (built from ``CompiledConstraint`` / ``ConstraintIntersection``), all
 * vertex sampling, manifold projection, edge validation, interpolation,
 * and visibility deformation checks run on the constraint manifold
 * automatically.
 *
 * Algorithm:
 *  - Builds and keeps a persistent k-NN roadmap across queries.
 *    ``invalidateEnvironment()`` marks vertices and lazy edges for
 *    revalidation on the next query while preserving already-sampled
 *    (and projected) vertices and graph topology.
 *  - Extracts path 0 via lazy A* + manifold-safe shortcutting.
 *  - Extracts paths 1 .. max_paths - 1 via O(1) distance blocking
 *    (Voss et al., ICRA 2015), lazy A*, homotopy-preserving
 *    shortcutting, and Uniform Visibility Deformation filtering
 *    (UVD, Zhou et al., ICRA 2020).
 */

#pragma once

#include <ompl/base/OptimizationObjective.h>
#include <ompl/base/Planner.h>
#include <ompl/base/PlannerTerminationCondition.h>
#include <ompl/base/ProblemDefinition.h>
#include <ompl/base/SpaceInformation.h>
#include <ompl/base/State.h>
#include <ompl/base/StateSampler.h>
#include <ompl/base/objectives/PathLengthOptimizationObjective.h>
#include <ompl/base/spaces/RealVectorStateSpace.h>
#include <ompl/base/spaces/constraint/ConstrainedStateSpace.h>
#include <ompl/geometric/PathGeometric.h>
#include <ompl/util/RandomNumbers.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <tuple>
#include <utility>
#include <vector>

#include "batch_interfaces.hpp"

namespace autolife {

namespace ob = ompl::base;
namespace og = ompl::geometric;

class DiversePRM : public ob::Planner {
 public:
  explicit DiversePRM(const ob::SpaceInformationPtr& si)
      : ob::Planner(si, "DiversePRM"),
        css_(dynamic_cast<const ob::ConstrainedStateSpace*>(
            si->getStateSpace().get())) {
    specs_.approximateSolutions = false;
    specs_.optimizingPaths = false;
  }

  ~DiversePRM() override { clear(); }

  void setup() override {
    ob::Planner::setup();
    css_ = dynamic_cast<const ob::ConstrainedStateSpace*>(
        si_->getStateSpace().get());
  }

  /// Drop the persistent roadmap and free all stored states.
  void clear() override {
    ob::Planner::clear();
    clearRoadmap_();
  }

  /// Mark obstacles as changed so vertices and lazy edges revalidate on
  /// the next solve while preserving roadmap vertices and topology.
  void invalidateEnvironment() { ++env_epoch_; }

  ob::PlannerStatus solve(const ob::PlannerTerminationCondition& ptc) override {
    auto paths = solveDiverse(ptc, 1);
    if (paths.empty()) return ob::PlannerStatus::TIMEOUT;
    pdef_->addSolutionPath(std::make_shared<og::PathGeometric>(paths.front()),
                           false, 0.0, getName());
    return ob::PlannerStatus::EXACT_SOLUTION;
  }

  /// Find up to ``max_paths`` topologically distinct valid paths for
  /// ``pdef_`` (single start state and goal state).
  auto solveDiverse(const ob::PlannerTerminationCondition& ptc,
                    std::size_t max_paths) -> std::vector<og::PathGeometric> {
    if (!isSetup()) setup();
    std::vector<og::PathGeometric> results;
    if (max_paths == 0 || !pdef_) return results;

    pis_.clear();
    pis_.use(pdef_);
    const ob::State* start = pis_.nextStart();
    const ob::State* goal = pis_.nextGoal();
    if (start == nullptr || goal == nullptr) return results;
    if (!si_->isValid(start) || !si_->isValid(goal)) return results;

    // Trivial start == goal.
    if (si_->distance(start, goal) <= 1e-9) {
      og::PathGeometric trivial(si_);
      trivial.append(start);
      trivial.append(goal);
      results.push_back(std::move(trivial));
      return results;
    }

    const ob::OptimizationObjective* custom_obj = nullptr;
    if (pdef_->hasOptimizationObjective()) {
      const auto& obj = pdef_->getOptimizationObjective();
      if (dynamic_cast<const ob::PathLengthOptimizationObjective*>(obj.get()) ==
          nullptr) {
        custom_obj = obj.get();
      }
    }

    const bool direct_valid = si_->checkMotion(start, goal);
    if (max_paths == 1 && direct_valid && custom_obj == nullptr) {
      og::PathGeometric direct(si_);
      direct.append(start);
      direct.append(goal);
      results.push_back(std::move(direct));
      return results;
    }

    ensureRoadmap_(start, goal, ptc);

    std::vector<double> dist_start;
    std::vector<double> dist_goal;
    auto start_links = connectEndpoint_(start, kConnectLinks, ptc, dist_start);
    const std::size_t n_after_start = vertices_.size();
    auto goal_links = connectEndpoint_(goal, kConnectLinks, ptc, dist_goal);
    syncEndpointDists_(start, n_after_start, dist_start);

    // 1) Shortest valid path P0.
    StateVec p0(si_);
    double cost0 = std::numeric_limits<double>::infinity();
    std::vector<int> p0_nodes;

    if (direct_valid) {
      p0.pushClone(start);
      p0.pushClone(goal);
      cost0 = motionCost_(start, goal, custom_obj);
    }

    const bool need_p0_search = !(direct_valid && custom_obj == nullptr);
    bool rebuilt_for_p0 = false;
    while (need_p0_search && !ptc()) {
      if (!start_links.empty() && !goal_links.empty()) {
        std::vector<uint8_t> no_v(vertices_.size(), 0);
        std::vector<uint8_t> no_e(edges_.size(), 0);
        std::vector<int> nodes;
        if (lazyAStar_(start, goal, start_links, goal_links, dist_goal, no_v,
                       no_e, custom_obj,
                       std::numeric_limits<double>::infinity(), 0, ptc,
                       nodes)) {
          StateVec cand = nodesToStates_(start, goal, nodes);
          shortcutPath_(cand, 2, nullptr);
          partialShortcut_(cand, custom_obj, nullptr, ptc);
          const double cand_cost = pathCost_(cand.vec(), custom_obj);
          if (cand_cost < cost0) {
            p0 = std::move(cand);
            cost0 = cand_cost;
            p0_nodes = std::move(nodes);
          }
          break;
        }
      }
      if (p0.vec().size() >= 2 || ptc()) break;

      // Roadmap disconnected or endpoint unlinked: grow with uniform valid
      // milestones (matching OMPL LazyPRM / PRM) until connected or ptc().
      if (static_cast<int>(vertices_.size()) >= kMaxVertices) {
        if (rebuilt_for_p0) break;
        rebuilt_for_p0 = true;
        clearRoadmap_();
        ensureRoadmap_(start, goal, ptc);
        start_links = connectEndpoint_(start, kConnectLinks, ptc, dist_start);
        const std::size_t n_s = vertices_.size();
        goal_links = connectEndpoint_(goal, kConnectLinks, ptc, dist_goal);
        syncEndpointDists_(start, n_s, dist_start);
        continue;
      }

      const std::size_t old_n = vertices_.size();
      if (growRoadmap_(kGrowBatch, start, goal, ptc) == 0) break;
      connectRange_(start, old_n, kConnectLinks, ptc, dist_start, start_links);
      connectRange_(goal, old_n, kConnectLinks, ptc, dist_goal, goal_links);
    }

    if (p0.vec().size() < 2) return results;

    std::vector<StateVec> accepted_paths;
    std::vector<StateVec> accepted_samples;
    accepted_paths.reserve(max_paths);
    accepted_samples.reserve(max_paths);

    accepted_samples.push_back(resamplePath_(p0.vec(), kUvdSamples));
    accepted_paths.push_back(std::move(p0));

    // 2) Additional topologically distinct paths via iterative O(1)
    //    distance blocking + lazy A* + UVD filtering.
    if (max_paths > 1 && !start_links.empty() && !goal_links.empty()) {
      const std::size_t nv = vertices_.size();
      const double len0 = pathLength_(accepted_paths[0].vec());
      const double d_sg = si_->distance(start, goal);
      const double end_clear = 0.22 * d_sg;

      std::vector<uint8_t> end_protected(nv, 0);
      for (std::size_t i = 0; i < nv; ++i) {
        if (vertex_valid_[i] &&
            (dist_start[i] <= end_clear || dist_goal[i] <= end_clear)) {
          end_protected[i] = 1;
        }
      }

      // Incremental vertex-to-anchor distance cache: each new anchor
      // computes O(nv) distances once instead of O(ne) per attempt.
      std::vector<double> anchor_vdist;
      std::vector<double> min_anchor_dist(
          nv, std::numeric_limits<double>::infinity());
      std::size_t num_anchors = 0;

      auto add_anchor = [&](const ob::State* a) {
        const std::size_t base = num_anchors * nv;
        anchor_vdist.resize(base + nv, std::numeric_limits<double>::infinity());
        double* row = anchor_vdist.data() + base;
        for (std::size_t i = 0; i < nv; ++i) {
          if (!vertex_valid_[i]) continue;
          const double d = si_->distance(vertices_[i], a);
          row[i] = d;
          if (d < min_anchor_dist[i]) min_anchor_dist[i] = d;
        }
        ++num_anchors;
      };

      auto add_path_anchors = [&](const StateVec& samp) {
        const auto& sv = samp.vec();
        for (std::size_t idx = 1; idx + 1 < sv.size(); ++idx) {
          const ob::State* a = sv[idx];
          if (si_->distance(a, start) > end_clear &&
              si_->distance(a, goal) > end_clear) {
            add_anchor(a);
          }
        }
      };

      add_path_anchors(accepted_samples[0]);

      std::vector<int> visited_interior;
      for (int node : p0_nodes) {
        if (node >= 0 && static_cast<std::size_t>(node) < nv &&
            !end_protected[static_cast<std::size_t>(node)]) {
          visited_interior.push_back(node);
        }
      }

      auto pin_collapse_apex = [&](const StateVec& cand_samp,
                                   int collapsed_into) {
        const auto& cv = cand_samp.vec();
        const auto& av = accepted_samples[collapsed_into].vec();
        double best_d = -1.0;
        const ob::State* apex = nullptr;
        for (std::size_t i = 1; i + 1 < cv.size(); ++i) {
          if (si_->distance(cv[i], start) <= end_clear ||
              si_->distance(cv[i], goal) <= end_clear) {
            continue;
          }
          double min_d = std::numeric_limits<double>::infinity();
          for (const ob::State* a : av) {
            min_d = std::min(min_d, si_->distance(cv[i], a));
          }
          if (min_d > best_d) {
            best_d = min_d;
            apex = cv[i];
          }
        }
        if (apex != nullptr) add_anchor(apex);
      };

      std::vector<uint8_t> v_blocked(nv, 0);
      std::vector<uint8_t> e_blocked(edges_.size(), 0);

      for (std::size_t slot = 1; slot < max_paths && !ptc(); ++slot) {
        bool found_slot = false;
        std::vector<int> collapsed_nodes;

        for (int attempt = 0; attempt < kMaxBlockAttempts && !ptc();
             ++attempt) {
          const double radius = std::max(0.15, (0.18 + 0.08 * attempt) * len0);

          std::fill(v_blocked.begin(), v_blocked.end(), 0);
          std::fill(e_blocked.begin(), e_blocked.end(), 0);
          buildBlockMask_(end_protected, anchor_vdist, min_anchor_dist,
                          num_anchors, visited_interior, collapsed_nodes,
                          radius, v_blocked, e_blocked);

          auto filter_links = [&](const std::vector<QueryLink>& links) {
            std::vector<QueryLink> out;
            out.reserve(links.size());
            for (const auto& lk : links) {
              if (!v_blocked[lk.node]) out.push_back(lk);
            }
            if (out.empty() && !direct_valid &&
                (accepted_paths.size() == 1 || attempt < 2) && !links.empty()) {
              // If the blocking radius swallowed every endpoint link in
              // high-dimensional space, keep the farthest non-collapsed links
              // so A* can still exit start/goal toward other homotopy classes.
              std::vector<std::pair<double, QueryLink>> ranked;
              ranked.reserve(links.size());
              for (const auto& lk : links) {
                const bool hard_blocked =
                    std::find(visited_interior.begin(), visited_interior.end(),
                              lk.node) != visited_interior.end() ||
                    std::find(collapsed_nodes.begin(), collapsed_nodes.end(),
                              lk.node) != collapsed_nodes.end();
                if (!hard_blocked) {
                  ranked.emplace_back(min_anchor_dist[lk.node], lk);
                }
              }
              std::sort(ranked.begin(), ranked.end(),
                        [](const auto& a, const auto& b) {
                          return a.first > b.first;
                        });
              const std::size_t keep =
                  std::max<std::size_t>(1, ranked.size() / 2);
              for (std::size_t i = 0; i < std::min(keep, ranked.size()); ++i) {
                const int u = ranked[i].second.node;
                v_blocked[u] = 0;
                for (const auto& adj : adj_[u]) {
                  if (!v_blocked[adj.neighbor]) e_blocked[adj.edge_id] = 0;
                }
                out.push_back(ranked[i].second);
              }
            }
            return out;
          };

          auto f_start = filter_links(start_links);
          auto f_goal = filter_links(goal_links);
          if (f_start.empty() || f_goal.empty()) continue;

          const double astar_cap =
              (custom_obj == nullptr && len0 > 1e-6)
                  ? (1.5 * kMaxDetourRatio * len0)
                  : std::numeric_limits<double>::infinity();
          std::vector<int> cand_nodes;
          if (!lazyAStar_(start, goal, f_start, f_goal, dist_goal, v_blocked,
                          e_blocked, custom_obj, astar_cap, kMaxLazyRepairs,
                          ptc, cand_nodes)) {
            continue;
          }

          StateVec cand = nodesToStates_(start, goal, cand_nodes);

          auto mark_collapsed_nodes = [&]() {
            const std::size_t lo = (cand_nodes.size() >= 3) ? 1 : 0;
            const std::size_t hi = (cand_nodes.size() >= 3)
                                       ? (cand_nodes.size() - 1)
                                       : cand_nodes.size();
            for (std::size_t idx = lo; idx < hi; ++idx) {
              const int node = cand_nodes[idx];
              if (node >= 0 && static_cast<std::size_t>(node) < nv) {
                collapsed_nodes.push_back(node);
              }
            }
          };

          // Early UVD reject before shortcutting: if the raw candidate is
          // already visibility-deformable into an accepted path, homotopy-
          // preserving shortcutting cannot make it distinct.
          StateVec raw_samp = resamplePath_(cand.vec(), kUvdSamples);
          int collapsed_into = -1;
          for (std::size_t k = 0; k < accepted_samples.size(); ++k) {
            if (isUvdDeformable_(raw_samp.vec(), accepted_samples[k].vec())) {
              collapsed_into = static_cast<int>(k);
              break;
            }
          }
          if (collapsed_into >= 0) {
            pin_collapse_apex(raw_samp, collapsed_into);
            mark_collapsed_nodes();
            continue;
          }

          shortcutPath_(cand, 1, &accepted_samples);
          partialShortcut_(cand, custom_obj, &accepted_samples, ptc);
          const double cand_len = pathLength_(cand.vec());
          if (len0 > 1e-6 && cand_len > kMaxDetourRatio * len0) {
            continue;
          }

          StateVec cand_samp = resamplePath_(cand.vec(), kUvdSamples);
          collapsed_into = -1;
          for (std::size_t k = 0; k < accepted_samples.size(); ++k) {
            if (isUvdDeformable_(cand_samp.vec(), accepted_samples[k].vec())) {
              collapsed_into = static_cast<int>(k);
              break;
            }
          }
          if (collapsed_into >= 0) {
            pin_collapse_apex(cand_samp, collapsed_into);
            mark_collapsed_nodes();
            continue;
          }

          for (int node : cand_nodes) {
            if (node >= 0 && static_cast<std::size_t>(node) < nv &&
                !end_protected[static_cast<std::size_t>(node)]) {
              visited_interior.push_back(node);
            }
          }
          add_path_anchors(cand_samp);
          accepted_samples.push_back(std::move(cand_samp));
          accepted_paths.push_back(std::move(cand));
          found_slot = true;
          break;
        }

        if (!found_slot) break;
      }
    }

    results.reserve(accepted_paths.size());
    for (const auto& sp : accepted_paths) {
      og::PathGeometric geo(si_);
      for (const ob::State* s : sp.vec()) geo.append(s);
      results.push_back(std::move(geo));
    }
    return results;
  }

 private:
  static constexpr int kNumSamples = 1024;
  static constexpr int kGrowBatch = 256;
  static constexpr int kMaxVertices = 4096;
  static constexpr int kNeighbors = 24;
  static constexpr int kConnectLinks = 8;
  static constexpr int kUvdSamples = 8;
  static constexpr int kMaxBlockAttempts = 6;
  static constexpr int kMaxLazyRepairs = 60;
  static constexpr double kMaxDetourRatio = 3.0;

  /// RAII owner for a list of OMPL states allocated from ``si_``.
  class StateVec {
   public:
    explicit StateVec(ob::SpaceInformationPtr si) : si_(std::move(si)) {}
    ~StateVec() { clear(); }
    StateVec(const StateVec&) = delete;
    StateVec& operator=(const StateVec&) = delete;
    StateVec(StateVec&& other) noexcept
        : si_(std::move(other.si_)), states_(std::move(other.states_)) {
      other.states_.clear();
    }
    StateVec& operator=(StateVec&& other) noexcept {
      if (this != &other) {
        clear();
        si_ = std::move(other.si_);
        states_ = std::move(other.states_);
        other.states_.clear();
      }
      return *this;
    }
    void clear() {
      if (si_) {
        for (ob::State* s : states_) {
          if (s != nullptr) si_->freeState(s);
        }
      }
      states_.clear();
    }
    void pushClone(const ob::State* s) {
      states_.push_back(si_->cloneState(s));
    }
    void pushOwned(ob::State* s) { states_.push_back(s); }
    auto vec() -> std::vector<ob::State*>& { return states_; }
    auto vec() const -> const std::vector<ob::State*>& { return states_; }

   private:
    ob::SpaceInformationPtr si_;
    std::vector<ob::State*> states_;
  };

  struct Edge {
    int u = 0;
    int v = 0;
    double length = 0.0;
    uint64_t validated_epoch = 0;
    uint8_t valid = 0;
  };

  struct EdgeGeodesic {
    // 0 = uncomputed, 1 = complete projected points cached in ``pts``
    // (coarse-to-fine order), 2 = manifold disconnected (independent of
    // obstacles).
    uint8_t state = 0;
    std::vector<float> pts;
  };

  struct AdjEntry {
    int neighbor = 0;
    int edge_id = 0;
    double length = 0.0;
  };

  struct QueryLink {
    int node = 0;
    double length = 0.0;
  };

  const ob::RealVectorStateSpace* realSpace_() const {
    const ob::StateSpace* sp =
        css_ != nullptr ? css_->getSpace().get() : si_->getStateSpace().get();
    return dynamic_cast<const ob::RealVectorStateSpace*>(sp);
  }

  double* realValues_(ob::State* s) const {
    if (css_ != nullptr) {
      return s->as<ob::WrapperStateSpace::StateType>()
          ->getState()
          ->as<ob::RealVectorStateSpace::StateType>()
          ->values;
    }
    return s->as<ob::RealVectorStateSpace::StateType>()->values;
  }

  const double* realValues_(const ob::State* s) const {
    if (css_ != nullptr) {
      return s->as<ob::WrapperStateSpace::StateType>()
          ->getState()
          ->as<ob::RealVectorStateSpace::StateType>()
          ->values;
    }
    return s->as<ob::RealVectorStateSpace::StateType>()->values;
  }

  bool isOnManifold_(const ob::State* s) const {
    if (!si_->satisfiesBounds(s)) return false;
    if (css_ != nullptr && !css_->getConstraint()->isSatisfied(s)) return false;
    return true;
  }

  bool projectOnManifold_(ob::State* s) const {
    if (css_ != nullptr && !css_->getConstraint()->project(s)) return false;
    return isOnManifold_(s);
  }

  auto computeCoordWeights_(const ob::State* start, const ob::State* goal) const
      -> std::vector<double> {
    const ob::RealVectorStateSpace* rspace = realSpace_();
    if (rspace == nullptr) return {};
    const std::size_t dim = rspace->getDimension();
    const auto& bounds = rspace->getBounds();
    const double* s0 = realValues_(start);
    const double* s1 = realValues_(goal);
    std::vector<double> weights(dim, 1.0);
    for (std::size_t j = 0; j < dim; ++j) {
      const double span = std::max(0.0, bounds.high[j] - bounds.low[j]);
      const double w = span + 2.0 * std::abs(s1[j] - s0[j]);
      weights[j] = std::max(1e-6, w * w);
    }
    return weights;
  }

  bool sampleSparse_(const ob::State* start, const ob::State* goal,
                     const std::vector<double>& weights, ob::State* out) {
    const ob::RealVectorStateSpace* rspace = realSpace_();
    if (rspace == nullptr || weights.empty()) return false;
    const std::size_t dim = rspace->getDimension();
    const auto& bounds = rspace->getBounds();
    const double* s0 = realValues_(start);
    const double* s1 = realValues_(goal);
    double* dst = realValues_(out);

    const double t = rng_.uniform01();
    for (std::size_t j = 0; j < dim; ++j) {
      const double interp = s0[j] + t * (s1[j] - s0[j]);
      dst[j] = std::clamp(interp + rng_.gaussian(0.0, 0.12), bounds.low[j],
                          bounds.high[j]);
    }

    const int num_pick =
        std::min<int>(static_cast<int>(dim), rng_.uniform01() < 0.5 ? 2 : 3);
    int picked[3] = {-1, -1, -1};
    for (int p = 0; p < num_pick; ++p) {
      double total = 0.0;
      for (std::size_t j = 0; j < dim; ++j) {
        bool used = false;
        for (int q = 0; q < p; ++q) {
          if (picked[q] == static_cast<int>(j)) used = true;
        }
        if (!used) total += weights[j];
      }
      if (total <= 0.0) break;
      double r = rng_.uniform01() * total;
      std::size_t chosen = dim - 1;
      for (std::size_t j = 0; j < dim; ++j) {
        bool used = false;
        for (int q = 0; q < p; ++q) {
          if (picked[q] == static_cast<int>(j)) used = true;
        }
        if (used) continue;
        r -= weights[j];
        if (r <= 0.0) {
          chosen = j;
          break;
        }
      }
      picked[p] = static_cast<int>(chosen);
      dst[chosen] = rng_.uniformReal(bounds.low[chosen], bounds.high[chosen]);
    }
    return projectOnManifold_(out);
  }

  double motionCost_(const ob::State* a, const ob::State* b,
                     const ob::OptimizationObjective* custom_obj) const {
    if (custom_obj != nullptr) return custom_obj->motionCost(a, b).value();
    return si_->distance(a, b);
  }

  double pathLength_(const std::vector<ob::State*>& path) const {
    double total = 0.0;
    for (std::size_t i = 1; i < path.size(); ++i) {
      total += si_->distance(path[i - 1], path[i]);
    }
    return total;
  }

  double pathCost_(const std::vector<ob::State*>& path,
                   const ob::OptimizationObjective* custom_obj) const {
    double total = 0.0;
    for (std::size_t i = 1; i < path.size(); ++i) {
      total += motionCost_(path[i - 1], path[i], custom_obj);
    }
    return total;
  }

  void clearRoadmap_() {
    for (ob::State* s : vertices_) {
      if (s != nullptr) si_->freeState(s);
    }
    if (cached_goal_ != nullptr) {
      si_->freeState(cached_goal_);
      cached_goal_ = nullptr;
    }
    vertices_.clear();
    vertex_valid_.clear();
    edges_.clear();
    edge_invalid_epoch_.clear();
    edge_geodesics_.clear();
    adj_.clear();
    roadmap_built_ = false;
    vertices_epoch_ = 0;
  }

  void ensureRoadmap_(const ob::State* start, const ob::State* goal,
                      const ob::PlannerTerminationCondition& ptc) {
    if (roadmap_built_) {
      const bool goal_shifted =
          (cached_goal_ != nullptr && si_->distance(goal, cached_goal_) > 1.0);
      if (!goal_shifted) {
        revalidateVertices_();
        int valid_count = 0;
        for (uint8_t v : vertex_valid_) valid_count += v;
        if (valid_count * 2 >= kNumSamples) return;
      }
      clearRoadmap_();
    }

    auto sampler = si_->allocStateSampler();
    const auto* bsvc = dynamic_cast<const BatchStateValidityChecker*>(
        si_->getStateValidityChecker().get());
    const std::size_t batch_w = (bsvc != nullptr) ? bsvc->batchWidth() : 1;
    std::vector<ob::State*> pool(batch_w, nullptr);
    for (std::size_t i = 0; i < batch_w; ++i) pool[i] = si_->allocState();
    std::vector<uint8_t> batch_ok(batch_w, 0);

    const auto weights = computeCoordWeights_(start, goal);
    const int max_attempts = kNumSamples * 25;
    vertices_.reserve(static_cast<std::size_t>(kNumSamples));

    std::size_t queued = 0;
    auto flush_pool = [&]() {
      if (queued == 0) return;
      if (bsvc != nullptr) {
        bsvc->validateBatch(pool.data(), queued, batch_ok.data());
      } else {
        for (std::size_t i = 0; i < queued; ++i) {
          batch_ok[i] = si_->isValid(pool[i]) ? 1 : 0;
        }
      }
      for (std::size_t i = 0;
           i < queued && static_cast<int>(vertices_.size()) < kNumSamples;
           ++i) {
        if (batch_ok[i]) vertices_.push_back(si_->cloneState(pool[i]));
      }
      queued = 0;
    };

    for (int attempts = 0; static_cast<int>(vertices_.size()) < kNumSamples &&
                           attempts < max_attempts && !ptc();
         ++attempts) {
      ob::State* s = pool[queued];
      bool on_manifold = false;
      if (!weights.empty() && rng_.uniform01() < 0.6) {
        on_manifold = sampleSparse_(start, goal, weights, s);
      } else {
        sampler->sampleUniform(s);
        on_manifold = isOnManifold_(s);
      }
      if (on_manifold) {
        ++queued;
        if (queued == batch_w) flush_pool();
      }
    }
    flush_pool();
    for (ob::State* s : pool) si_->freeState(s);

    cached_goal_ = si_->cloneState(goal);
    vertex_valid_.assign(vertices_.size(), 1);
    vertices_epoch_ = env_epoch_;
    buildKnnGraph_();
    roadmap_built_ = true;
  }

  void revalidateVertices_() {
    if (vertices_epoch_ == env_epoch_) return;
    if (const auto* bsvc = dynamic_cast<const BatchStateValidityChecker*>(
            si_->getStateValidityChecker().get())) {
      vertex_valid_.resize(vertices_.size());
      bsvc->validateBatch(vertices_.data(), vertices_.size(),
                          vertex_valid_.data());
    } else {
      for (std::size_t i = 0; i < vertices_.size(); ++i) {
        vertex_valid_[i] = si_->isValid(vertices_[i]) ? 1 : 0;
      }
    }
    vertices_epoch_ = env_epoch_;
  }

  void buildKnnGraph_() {
    const std::size_t n = vertices_.size();
    edges_.clear();
    edge_invalid_epoch_.clear();
    edge_geodesics_.clear();
    adj_.assign(n, {});
    if (n < 2) return;

    const std::size_t k =
        std::min<std::size_t>(static_cast<std::size_t>(kNeighbors), n - 1);
    std::vector<std::tuple<int, int, double>> raw;
    raw.reserve(n * k);

    std::vector<double> dmat(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = i + 1; j < n; ++j) {
        const double d = si_->distance(vertices_[i], vertices_[j]);
        dmat[i * n + j] = d;
        dmat[j * n + i] = d;
      }
    }

    std::vector<std::pair<double, int>> dists;
    dists.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      dists.clear();
      const double* row = dmat.data() + i * n;
      for (std::size_t j = 0; j < n; ++j) {
        if (i == j) continue;
        dists.emplace_back(row[j], static_cast<int>(j));
      }
      if (dists.size() > k) {
        std::nth_element(dists.begin(), dists.begin() + k, dists.end());
        dists.resize(k);
      }
      for (const auto& [d, j] : dists) {
        const int u = std::min(static_cast<int>(i), j);
        const int v = std::max(static_cast<int>(i), j);
        raw.emplace_back(u, v, d);
      }
    }

    std::sort(raw.begin(), raw.end(), [](const auto& a, const auto& b) {
      if (std::get<0>(a) != std::get<0>(b))
        return std::get<0>(a) < std::get<0>(b);
      return std::get<1>(a) < std::get<1>(b);
    });

    edges_.reserve(raw.size());
    int prev_u = -1, prev_v = -1;
    for (const auto& [u, v, d] : raw) {
      if (u == prev_u && v == prev_v) continue;
      prev_u = u;
      prev_v = v;
      const int eid = static_cast<int>(edges_.size());
      edges_.push_back(Edge{u, v, d, 0, 0});
      edge_invalid_epoch_.push_back(0);
      edge_geodesics_.emplace_back();
      adj_[u].push_back(AdjEntry{v, eid, d});
      adj_[v].push_back(AdjEntry{u, eid, d});
    }
  }

  void appendVertex_(ob::State* s) {
    const int new_id = static_cast<int>(vertices_.size());
    vertices_.push_back(s);
    vertex_valid_.push_back(1);
    adj_.emplace_back();

    const std::size_t prev_n = static_cast<std::size_t>(new_id);
    if (prev_n == 0) return;
    std::vector<std::pair<double, int>> dists;
    dists.reserve(prev_n);
    for (std::size_t j = 0; j < prev_n; ++j) {
      if (!vertex_valid_[j]) continue;
      dists.emplace_back(si_->distance(s, vertices_[j]), static_cast<int>(j));
    }
    const std::size_t k = std::min<std::size_t>(
        static_cast<std::size_t>(kNeighbors), dists.size());
    if (dists.size() > k) {
      std::nth_element(dists.begin(), dists.begin() + k, dists.end());
      dists.resize(k);
    }
    for (const auto& [d, j] : dists) {
      const int eid = static_cast<int>(edges_.size());
      edges_.push_back(Edge{j, new_id, d, 0, 0});
      edge_invalid_epoch_.push_back(0);
      edge_geodesics_.emplace_back();
      adj_[j].push_back(AdjEntry{new_id, eid, d});
      adj_[new_id].push_back(AdjEntry{j, eid, d});
    }
  }

  auto growRoadmap_(int batch_size, const ob::State* start,
                    const ob::State* goal,
                    const ob::PlannerTerminationCondition& ptc) -> int {
    const int room = kMaxVertices - static_cast<int>(vertices_.size());
    const int target = std::min(batch_size, room);
    if (target <= 0) return 0;

    auto sampler = si_->allocStateSampler();
    const auto* bsvc = dynamic_cast<const BatchStateValidityChecker*>(
        si_->getStateValidityChecker().get());
    const std::size_t batch_w = (bsvc != nullptr) ? bsvc->batchWidth() : 1;
    std::vector<ob::State*> pool(batch_w, nullptr);
    for (std::size_t i = 0; i < batch_w; ++i) pool[i] = si_->allocState();
    std::vector<uint8_t> batch_ok(batch_w, 0);

    const auto weights = computeCoordWeights_(start, goal);
    const int max_attempts = target * 25;
    int added = 0;
    std::size_t queued = 0;

    auto flush_pool = [&]() {
      if (queued == 0) return;
      if (bsvc != nullptr) {
        bsvc->validateBatch(pool.data(), queued, batch_ok.data());
      } else {
        for (std::size_t i = 0; i < queued; ++i) {
          batch_ok[i] = si_->isValid(pool[i]) ? 1 : 0;
        }
      }
      for (std::size_t i = 0; i < queued && added < target; ++i) {
        if (batch_ok[i]) {
          appendVertex_(si_->cloneState(pool[i]));
          ++added;
        }
      }
      queued = 0;
    };

    for (int attempts = 0; added < target && attempts < max_attempts && !ptc();
         ++attempts) {
      ob::State* tmp = pool[queued];
      bool on_manifold = false;
      if (!weights.empty() && rng_.uniform01() < 0.6) {
        on_manifold = sampleSparse_(start, goal, weights, tmp);
      } else {
        sampler->sampleUniform(tmp);
        on_manifold = isOnManifold_(tmp);
      }
      if (on_manifold) {
        ++queued;
        if (queued == batch_w) flush_pool();
      }
    }
    flush_pool();
    for (ob::State* s : pool) si_->freeState(s);
    return added;
  }

  void syncEndpointDists_(const ob::State* end_state, std::size_t from_idx,
                          std::vector<double>& out_dists) const {
    const std::size_t n = vertices_.size();
    if (out_dists.size() < n) {
      out_dists.resize(n, std::numeric_limits<double>::infinity());
    }
    for (std::size_t i = from_idx; i < n; ++i) {
      if (vertex_valid_[i]) {
        out_dists[i] = si_->distance(end_state, vertices_[i]);
      }
    }
  }

  void connectRange_(const ob::State* end_state, std::size_t begin_idx,
                     int k_conn, const ob::PlannerTerminationCondition& ptc,
                     std::vector<double>& out_dists,
                     std::vector<QueryLink>& links) const {
    const std::size_t n = vertices_.size();
    if (out_dists.size() < n) {
      out_dists.resize(n, std::numeric_limits<double>::infinity());
    }
    if (begin_idx >= n) return;

    std::vector<std::pair<double, int>> cands;
    cands.reserve(n - begin_idx);
    for (std::size_t i = begin_idx; i < n; ++i) {
      if (!vertex_valid_[i]) continue;
      const double d = si_->distance(end_state, vertices_[i]);
      out_dists[i] = d;
      cands.emplace_back(d, static_cast<int>(i));
    }
    const std::size_t limit = std::min<std::size_t>(
        cands.size(), static_cast<std::size_t>(4 * k_conn));
    if (cands.size() > limit) {
      std::partial_sort(cands.begin(), cands.begin() + limit, cands.end());
      cands.resize(limit);
    } else {
      std::sort(cands.begin(), cands.end());
    }

    int added = 0;
    for (const auto& [d, v] : cands) {
      if (ptc() || added >= k_conn) break;
      if (si_->checkMotion(end_state, vertices_[v])) {
        links.push_back(QueryLink{v, d});
        ++added;
      }
    }
  }

  auto connectEndpoint_(const ob::State* end_state, int k_conn,
                        const ob::PlannerTerminationCondition& ptc,
                        std::vector<double>& out_dists)
      -> std::vector<QueryLink> {
    std::vector<QueryLink> links;
    out_dists.assign(vertices_.size(), std::numeric_limits<double>::infinity());
    connectRange_(end_state, 0, k_conn, ptc, out_dists, links);

    if (links.empty() && !ptc() &&
        static_cast<int>(vertices_.size()) < kMaxVertices) {
      auto sampler = si_->allocStateSampler();
      ob::State* tmp = si_->allocState();
      for (double sigma : {0.15, 0.35, 0.75}) {
        for (int tries = 0; tries < 24 && links.size() < 3 && !ptc(); ++tries) {
          sampler->sampleGaussian(tmp, end_state, sigma);
          if (!isOnManifold_(tmp) || !si_->isValid(tmp)) continue;
          if (!si_->checkMotion(end_state, tmp)) continue;
          const int bid = static_cast<int>(vertices_.size());
          const double d = si_->distance(end_state, tmp);
          appendVertex_(si_->cloneState(tmp));
          out_dists.push_back(d);
          links.push_back(QueryLink{bid, d});
        }
        if (!links.empty()) break;
      }
      si_->freeState(tmp);
    }
    return links;
  }

  bool validateEdge_(int eid, const GeodesicMotionValidator* gmv) {
    auto& ed = edges_[eid];
    if (ed.validated_epoch == env_epoch_) return ed.valid != 0;
    bool ok = false;
    if (gmv != nullptr) {
      auto& eg = edge_geodesics_[eid];
      if (eg.state == 1) {
        ok = gmv->validateCachedGeodesic(eg.pts);
      } else if (eg.state == 2) {
        ok = false;
      } else {
        const auto st = gmv->checkAndRecordGeodesic(vertices_[ed.u],
                                                    vertices_[ed.v], eg.pts);
        if (st == GeodesicCheckStatus::kValid) {
          eg.state = 1;
          ok = true;
        } else if (st == GeodesicCheckStatus::kManifoldFailed) {
          eg.state = 2;
          ok = false;
        } else {
          ok = false;
        }
      }
    } else {
      ok = si_->checkMotion(vertices_[ed.u], vertices_[ed.v]);
    }
    ed.validated_epoch = env_epoch_;
    ed.valid = ok ? 1 : 0;
    if (!ok) edge_invalid_epoch_[eid] = env_epoch_;
    return ok;
  }

  /// Exact Lazy-on-Pop A* (Cohen et al., SoCS 2014): finds the shortest valid
  /// path in a single graph pass, validating each candidate edge only when its
  /// destination vertex is popped at minimum f-value.  Used as an exact
  /// fallback when a dense obstacle barrier causes repeated LazySP restarts.
  bool lazyOnPopAStar_(const ob::State* start, const ob::State* goal,
                       const std::vector<QueryLink>& start_links,
                       const std::vector<double>& dist_goal,
                       const std::vector<uint8_t>& v_blocked,
                       const std::vector<uint8_t>& e_blocked,
                       const ob::OptimizationObjective* custom_obj,
                       double max_cost, int max_invalid,
                       const GeodesicMotionValidator* gmv,
                       const ob::PlannerTerminationCondition& ptc,
                       std::vector<int>& out_nodes) {
    const int n = static_cast<int>(vertices_.size());
    const int src = n;
    const int dst = n + 1;
    const bool use_heuristic = (custom_obj == nullptr);

    struct EdgeCand {
      double f;
      double g;
      int u;
      int v;
      int eid;
      bool operator>(const EdgeCand& o) const { return f > o.f; }
    };

    const std::size_t nv2 = static_cast<std::size_t>(n + 2);
    parent_.assign(nv2, -1);
    parent_edge_.assign(nv2, -1);
    closed_.assign(nv2, 0);

    std::vector<EdgeCand> heap;
    heap.reserve(static_cast<std::size_t>(n) * 4);
    std::priority_queue<EdgeCand, std::vector<EdgeCand>, std::greater<EdgeCand>>
        pq(std::greater<EdgeCand>(), std::move(heap));

    closed_[src] = 1;
    for (const auto& sl : start_links) {
      const int v = sl.node;
      if (v < 0 || v >= n || !vertex_valid_[v] || v_blocked[v]) continue;
      const double w = motionCost_(start, vertices_[v], custom_obj);
      const double f = w + (use_heuristic ? dist_goal[v] : 0.0);
      if (f <= max_cost) pq.push(EdgeCand{f, w, src, v, -1});
    }

    int invalid_used = 0;
    while (!pq.empty() && !ptc()) {
      const EdgeCand cur = pq.top();
      pq.pop();
      if (cur.f > max_cost) return false;
      if (closed_[cur.v]) continue;

      if (cur.eid >= 0) {
        const auto& ed = edges_[cur.eid];
        if (ed.validated_epoch == env_epoch_) {
          if (!ed.valid) continue;
        } else {
          if (!validateEdge_(cur.eid, gmv)) {
            ++invalid_used;
            if (max_invalid > 0 && invalid_used >= max_invalid) return false;
            continue;
          }
        }
      }

      closed_[cur.v] = 1;
      parent_[cur.v] = cur.u;
      parent_edge_[cur.v] = cur.eid;

      if (cur.v == dst) {
        std::vector<int> rev_nodes;
        for (int p = parent_[dst]; p != src && p >= 0; p = parent_[p]) {
          rev_nodes.push_back(p);
        }
        std::reverse(rev_nodes.begin(), rev_nodes.end());
        out_nodes = std::move(rev_nodes);
        return true;
      }

      const double g_edge = goal_link_cost_[cur.v];
      if (std::isfinite(g_edge)) {
        const double cand_g = cur.g + g_edge;
        if (cand_g <= max_cost) {
          pq.push(EdgeCand{cand_g, cand_g, cur.v, dst, -1});
        }
      }

      for (const auto& adj : adj_[cur.v]) {
        const int nb = adj.neighbor;
        const int neid = adj.edge_id;
        if (closed_[nb] || !vertex_valid_[nb] || v_blocked[nb] ||
            e_blocked[neid]) {
          continue;
        }
        if (edge_invalid_epoch_[neid] == env_epoch_) continue;
        const double w =
            (custom_obj != nullptr)
                ? custom_obj->motionCost(vertices_[cur.v], vertices_[nb])
                      .value()
                : adj.length;
        const double cand_g = cur.g + w;
        const double cand_f = cand_g + (use_heuristic ? dist_goal[nb] : 0.0);
        if (cand_f <= max_cost) {
          pq.push(EdgeCand{cand_f, cand_g, cur.v, nb, neid});
        }
      }
    }
    return false;
  }

  bool lazyAStar_(const ob::State* start, const ob::State* goal,
                  const std::vector<QueryLink>& start_links,
                  const std::vector<QueryLink>& goal_links,
                  const std::vector<double>& dist_goal,
                  const std::vector<uint8_t>& v_blocked,
                  const std::vector<uint8_t>& e_blocked,
                  const ob::OptimizationObjective* custom_obj, double max_cost,
                  int max_repairs, const ob::PlannerTerminationCondition& ptc,
                  std::vector<int>& out_nodes) {
    const int n = static_cast<int>(vertices_.size());
    const int src = n;
    const int dst = n + 1;
    const bool use_heuristic = (custom_obj == nullptr);

    goal_link_cost_.assign(static_cast<std::size_t>(n),
                           std::numeric_limits<double>::infinity());
    for (const auto& gl : goal_links) {
      if (gl.node >= 0 && gl.node < n && !v_blocked[gl.node]) {
        goal_link_cost_[gl.node] =
            motionCost_(vertices_[gl.node], goal, custom_obj);
      }
    }

    const auto* gmv = (css_ != nullptr)
                          ? dynamic_cast<const GeodesicMotionValidator*>(
                                si_->getMotionValidator().get())
                          : nullptr;

    using PqItem = std::pair<double, int>;
    const std::size_t nv2 = static_cast<std::size_t>(n + 2);
    g_score_.resize(nv2);
    parent_.resize(nv2);
    parent_edge_.resize(nv2);
    closed_.resize(nv2);
    seen_stamp_.resize(nv2, 0);

    std::vector<PqItem> pq_storage;
    pq_storage.reserve(nv2 * 2);

    // Phase 1: LazySP for up to kLazySpThreshold repairs (minimal edge checks
    // when the graph is mostly unobstructed).
    static constexpr int kLazySpThreshold = 12;
    const int sp_limit = (max_repairs > 0)
                             ? std::min(max_repairs, kLazySpThreshold)
                             : kLazySpThreshold;

    for (int repair = 0; repair < sp_limit && !ptc(); ++repair) {
      if (++search_stamp_ == 0) {
        std::fill(seen_stamp_.begin(), seen_stamp_.end(), 0);
        search_stamp_ = 1;
      }
      const uint32_t stamp = search_stamp_;

      pq_storage.clear();
      auto pq_cmp = std::greater<PqItem>{};
      auto pq_push = [&](double f, int node) {
        pq_storage.emplace_back(f, node);
        std::push_heap(pq_storage.begin(), pq_storage.end(), pq_cmp);
      };

      seen_stamp_[src] = stamp;
      g_score_[src] = 0.0;
      parent_[src] = -1;
      parent_edge_[src] = -1;
      closed_[src] = 0;
      pq_push(0.0, src);

      bool reached = false;
      while (!pq_storage.empty()) {
        std::pop_heap(pq_storage.begin(), pq_storage.end(), pq_cmp);
        const auto [f_cur, u] = pq_storage.back();
        pq_storage.pop_back();
        if (f_cur > max_cost) break;
        if (closed_[u]) continue;
        closed_[u] = 1;
        if (u == dst) {
          reached = true;
          break;
        }
        if (u == src) {
          for (const auto& sl : start_links) {
            const int v = sl.node;
            if (v < 0 || v >= n || !vertex_valid_[v] || v_blocked[v]) continue;
            const double w = motionCost_(start, vertices_[v], custom_obj);
            if (seen_stamp_[v] != stamp || w < g_score_[v]) {
              seen_stamp_[v] = stamp;
              g_score_[v] = w;
              parent_[v] = src;
              parent_edge_[v] = -1;
              closed_[v] = 0;
              const double h = use_heuristic ? dist_goal[v] : 0.0;
              pq_push(w + h, v);
            }
          }
          continue;
        }

        const double g_edge = goal_link_cost_[u];
        if (std::isfinite(g_edge)) {
          const double cand_g = g_score_[u] + g_edge;
          if (seen_stamp_[dst] != stamp || cand_g < g_score_[dst]) {
            seen_stamp_[dst] = stamp;
            g_score_[dst] = cand_g;
            parent_[dst] = u;
            parent_edge_[dst] = -1;
            closed_[dst] = 0;
            pq_push(cand_g, dst);
          }
        }

        for (const auto& adj : adj_[u]) {
          const int v = adj.neighbor;
          const int eid = adj.edge_id;
          if (!vertex_valid_[v] || v_blocked[v] || e_blocked[eid]) continue;
          if (edge_invalid_epoch_[eid] == env_epoch_) continue;
          const double w =
              (custom_obj != nullptr)
                  ? custom_obj->motionCost(vertices_[u], vertices_[v]).value()
                  : adj.length;
          const double cand_g = g_score_[u] + w;
          if (seen_stamp_[v] != stamp || cand_g < g_score_[v]) {
            seen_stamp_[v] = stamp;
            g_score_[v] = cand_g;
            parent_[v] = u;
            parent_edge_[v] = eid;
            closed_[v] = 0;
            const double h = use_heuristic ? dist_goal[v] : 0.0;
            pq_push(cand_g + h, v);
          }
        }
      }

      if (!reached) return false;

      std::vector<int> rev_nodes;
      std::vector<int> rev_edges;
      for (int cur = parent_[dst]; cur != src && cur >= 0; cur = parent_[cur]) {
        rev_nodes.push_back(cur);
        if (parent_edge_[cur] >= 0) rev_edges.push_back(parent_edge_[cur]);
      }

      bool all_ok = true;
      for (int eid : rev_edges) {
        if (!validateEdge_(eid, gmv)) {
          all_ok = false;
          break;
        }
      }

      if (all_ok) {
        std::reverse(rev_nodes.begin(), rev_nodes.end());
        out_nodes = std::move(rev_nodes);
        return true;
      }
    }

    if (ptc()) return false;
    if (max_repairs > 0 && max_repairs <= sp_limit) return false;

    // Phase 2: Exact Lazy-on-Pop A* avoids O(R * E) repeated graph restarts
    // when an obstacle wall invalidates dozens or hundreds of roadmap edges.
    const int rem_invalid = (max_repairs > 0) ? (max_repairs - sp_limit) : 0;
    return lazyOnPopAStar_(start, goal, start_links, dist_goal, v_blocked,
                           e_blocked, custom_obj, max_cost, rem_invalid, gmv,
                           ptc, out_nodes);
  }

  auto nodesToStates_(const ob::State* start, const ob::State* goal,
                      const std::vector<int>& nodes) const -> StateVec {
    StateVec out(si_);
    out.pushClone(start);
    for (int id : nodes) out.pushClone(vertices_[id]);
    out.pushClone(goal);
    return out;
  }

  auto resamplePath_(const std::vector<ob::State*>& states, int count) const
      -> StateVec {
    StateVec out(si_);
    if (states.empty()) return out;
    if (states.size() == 1 || count <= 1) {
      out.pushClone(states.front());
      return out;
    }

    std::vector<double> cum(states.size(), 0.0);
    for (std::size_t i = 1; i < states.size(); ++i) {
      cum[i] = cum[i - 1] + si_->distance(states[i - 1], states[i]);
    }
    const double total = cum.back();
    if (total <= 1e-12) {
      for (int k = 0; k < count; ++k) out.pushClone(states.front());
      return out;
    }

    const auto& space = si_->getStateSpace();
    std::size_t seg = 0;
    for (int k = 0; k < count; ++k) {
      if (k == 0) {
        out.pushClone(states.front());
        continue;
      }
      if (k == count - 1) {
        out.pushClone(states.back());
        continue;
      }
      const double target =
          total * static_cast<double>(k) / static_cast<double>(count - 1);
      while (seg + 2 < states.size() && cum[seg + 1] < target) ++seg;
      const double seg_len = cum[seg + 1] - cum[seg];
      const double local_t =
          (seg_len > 1e-12)
              ? std::clamp((target - cum[seg]) / seg_len, 0.0, 1.0)
              : 0.0;
      if (local_t <= 1e-4) {
        out.pushClone(states[seg]);
      } else if (local_t >= 1.0 - 1e-4) {
        out.pushClone(states[seg + 1]);
      } else {
        ob::State* interp = si_->allocState();
        space->interpolate(states[seg], states[seg + 1], local_t, interp);
        out.pushOwned(interp);
      }
    }
    return out;
  }

  bool isUvdDeformable_(const std::vector<ob::State*>& a,
                        const std::vector<ob::State*>& b) const {
    const std::size_t m = std::min(a.size(), b.size());
    if (m < 3) return true;
    const std::size_t mid = m / 2;
    for (std::size_t offset = 0; offset <= mid; ++offset) {
      const std::size_t hi = mid + offset;
      if (hi > 0 && hi + 1 < m) {
        if (!si_->checkMotion(a[hi], b[hi])) return false;
      }
      if (offset > 0 && mid >= offset) {
        const std::size_t lo = mid - offset;
        if (lo > 0 && lo + 1 < m) {
          if (!si_->checkMotion(a[lo], b[lo])) return false;
        }
      }
    }
    return true;
  }

  void shortcutPath_(StateVec& path, int passes,
                     const std::vector<StateVec>* accepted_samples) const {
    ob::State* mid =
        (accepted_samples != nullptr) ? si_->allocState() : nullptr;
    for (int pass = 0; pass < passes; ++pass) {
      const auto& cur = path.vec();
      if (cur.size() <= 2) break;
      bool changed = false;
      StateVec next(si_);
      std::size_t i = 0;
      next.pushClone(cur[0]);
      while (i + 1 < cur.size()) {
        std::size_t best_j = i + 1;
        for (std::size_t j = cur.size() - 1; j > i + 1; --j) {
          if (!si_->checkMotion(cur[i], cur[j])) continue;
          if (accepted_samples != nullptr) {
            // Fast midpoint-only check to prevent collapsing into an
            // already accepted homotopy class during shortcutting.
            si_->getStateSpace()->interpolate(cur[i], cur[j], 0.5, mid);
            bool collapsed = false;
            for (const auto& acc : *accepted_samples) {
              const auto& av = acc.vec();
              if (av.size() >= 3 && si_->checkMotion(mid, av[av.size() / 2])) {
                collapsed = true;
                break;
              }
            }
            if (collapsed) continue;
          }
          best_j = j;
          break;
        }
        if (best_j > i + 1) changed = true;
        next.pushClone(cur[best_j]);
        i = best_j;
      }
      path = std::move(next);
      if (!changed) break;
    }
    if (mid != nullptr) si_->freeState(mid);
  }

  /// Coordinate-wise partial shortcut (Geraerts & Overmars, IJRR 2007):
  /// recursively bisects coordinate ranges on each interior vertex to snap
  /// unobstructed DOFs onto the chord without moving DOFs bent around
  /// obstacles, preserving constraint satisfaction and homotopy class.
  void partialShortcut_(StateVec& path,
                        const ob::OptimizationObjective* custom_obj,
                        const std::vector<StateVec>* accepted_samples,
                        const ob::PlannerTerminationCondition& ptc) const {
    const ob::RealVectorStateSpace* rspace = realSpace_();
    if (rspace == nullptr || path.vec().size() < 3) return;
    const std::size_t dim = rspace->getDimension();
    if (dim < 2) return;

    ob::State* cand = si_->allocState();

    auto pull_vertex = [&](std::size_t idx, const std::vector<double>& target,
                           bool require_shorter) {
      auto& cur = path.vec();
      const ob::State* prev = cur[idx - 1];
      const ob::State* next = cur[idx + 1];

      auto try_block = [&](auto&& self, std::size_t lo,
                           std::size_t hi) -> void {
        if (lo >= hi || ptc()) return;
        const double* cur_v = realValues_(cur[idx]);
        double max_diff = 0.0;
        for (std::size_t j = lo; j < hi; ++j) {
          max_diff = std::max(max_diff, std::abs(target[j] - cur_v[j]));
        }
        if (max_diff <= 1e-3) return;

        si_->copyState(cand, cur[idx]);
        double* cv = realValues_(cand);
        for (std::size_t j = lo; j < hi; ++j) cv[j] = target[j];

        bool ok = projectOnManifold_(cand) && si_->isValid(cand);
        if (ok && (require_shorter || custom_obj != nullptr)) {
          const double old_c = motionCost_(prev, cur[idx], custom_obj) +
                               motionCost_(cur[idx], next, custom_obj);
          const double new_c = motionCost_(prev, cand, custom_obj) +
                               motionCost_(cand, next, custom_obj);
          if (require_shorter ? (new_c >= old_c - 1e-4)
                              : (new_c > old_c + 1e-4)) {
            ok = false;
          }
        }
        if (ok) {
          ok = si_->checkMotion(prev, cand) && si_->checkMotion(cand, next);
        }
        if (ok && accepted_samples != nullptr) {
          for (const auto& acc : *accepted_samples) {
            const auto& av = acc.vec();
            if (av.size() >= 3 && si_->checkMotion(cand, av[av.size() / 2])) {
              ok = false;
              break;
            }
          }
        }
        if (ok) {
          si_->copyState(cur[idx], cand);
          return;
        }
        if (hi - lo == 1) return;
        const std::size_t mid = lo + (hi - lo) / 2;
        self(self, lo, mid);
        self(self, mid, hi);
      };

      try_block(try_block, 0, dim);
    };

    // Pass 1: pull unobstructed coordinates onto the global start->goal chord.
    {
      const auto& cur = path.vec();
      std::vector<double> cum(cur.size(), 0.0);
      for (std::size_t i = 1; i < cur.size(); ++i) {
        cum[i] = cum[i - 1] + si_->distance(cur[i - 1], cur[i]);
      }
      const double total = cum.back();
      const double* s0 = realValues_(cur.front());
      const double* s1 = realValues_(cur.back());
      std::vector<double> target(dim);
      for (std::size_t idx = 1; idx + 1 < cur.size() && !ptc(); ++idx) {
        const double frac = (total > 1e-9)
                                ? (cum[idx] / total)
                                : static_cast<double>(idx) /
                                      static_cast<double>(cur.size() - 1);
        for (std::size_t j = 0; j < dim; ++j) {
          target[j] = s0[j] + frac * (s1[j] - s0[j]);
        }
        pull_vertex(idx, target, false);
      }
    }

    // Remove vertices that became redundant once unneeded DOFs straightened.
    if (!ptc()) shortcutPath_(path, 1, accepted_samples);

    // Pass 2: tighten remaining bends onto the neighbor chord.
    if (!ptc() && path.vec().size() >= 3) {
      std::vector<double> target(dim);
      for (std::size_t idx = 1; idx + 1 < path.vec().size() && !ptc(); ++idx) {
        const double* p_v = realValues_(path.vec()[idx - 1]);
        const double* n_v = realValues_(path.vec()[idx + 1]);
        for (std::size_t j = 0; j < dim; ++j) {
          target[j] = 0.5 * (p_v[j] + n_v[j]);
        }
        pull_vertex(idx, target, true);
      }
    }

    si_->freeState(cand);
  }

  /// Pure O(1)-per-pair distance blocking (Voss et al., ICRA 2015) over
  /// precomputed vertex-to-anchor distances — zero motion checks or
  /// virtual distance calls inside the edge loop.
  void buildBlockMask_(const std::vector<uint8_t>& end_protected,
                       const std::vector<double>& anchor_vdist,
                       const std::vector<double>& min_anchor_dist,
                       std::size_t num_anchors,
                       const std::vector<int>& visited_interior,
                       const std::vector<int>& collapsed_nodes, double radius,
                       std::vector<uint8_t>& v_blocked,
                       std::vector<uint8_t>& e_blocked) const {
    const std::size_t nv = vertices_.size();
    for (int node : visited_interior) {
      if (node >= 0 && static_cast<std::size_t>(node) < nv) {
        v_blocked[static_cast<std::size_t>(node)] = 1;
      }
    }
    for (int node : collapsed_nodes) {
      if (node >= 0 && static_cast<std::size_t>(node) < nv) {
        v_blocked[static_cast<std::size_t>(node)] = 1;
      }
    }

    for (std::size_t i = 0; i < nv; ++i) {
      if (!vertex_valid_[i] || v_blocked[i] || end_protected[i]) continue;
      if (min_anchor_dist[i] <= radius) v_blocked[i] = 1;
    }

    const double r_near = 1.5 * radius;
    const double r_slack = 0.5 * radius;
    const std::size_t ne = edges_.size();
    for (std::size_t e = 0; e < ne; ++e) {
      const auto& ed = edges_[e];
      if (v_blocked[ed.u] || v_blocked[ed.v]) {
        e_blocked[e] = 1;
        continue;
      }
      if (!vertex_valid_[ed.u] || !vertex_valid_[ed.v]) continue;
      if (min_anchor_dist[ed.u] > r_near && min_anchor_dist[ed.v] > r_near) {
        continue;
      }
      const double thresh = ed.length + r_slack;
      for (std::size_t a = 0; a < num_anchors; ++a) {
        const double* row = anchor_vdist.data() + a * nv;
        const double du = row[ed.u];
        const double dv = row[ed.v];
        if ((du <= r_near || dv <= r_near) && du + dv <= thresh) {
          e_blocked[e] = 1;
          break;
        }
      }
    }
  }

  const ob::ConstrainedStateSpace* css_ = nullptr;
  ob::State* cached_goal_ = nullptr;
  ompl::RNG rng_;
  bool roadmap_built_ = false;
  uint64_t env_epoch_ = 1;
  uint64_t vertices_epoch_ = 0;
  std::vector<ob::State*> vertices_;
  std::vector<uint8_t> vertex_valid_;
  std::vector<Edge> edges_;
  std::vector<uint64_t> edge_invalid_epoch_;
  std::vector<EdgeGeodesic> edge_geodesics_;
  std::vector<std::vector<AdjEntry>> adj_;
  std::vector<double> goal_link_cost_;
  std::vector<double> g_score_;
  std::vector<int> parent_;
  std::vector<int> parent_edge_;
  std::vector<uint8_t> closed_;
  std::vector<uint32_t> seen_stamp_;
  uint32_t search_stamp_ = 0;
};

}  // namespace autolife
