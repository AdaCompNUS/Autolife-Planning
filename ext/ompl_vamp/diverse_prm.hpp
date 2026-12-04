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
#include <ompl/base/spaces/constraint/ConstrainedStateSpace.h>
#include <ompl/geometric/PathGeometric.h>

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
    for (ob::State* s : vertices_) {
      if (s != nullptr) si_->freeState(s);
    }
    vertices_.clear();
    vertex_valid_.clear();
    edges_.clear();
    adj_.clear();
    roadmap_built_ = false;
    vertices_epoch_ = 0;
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
    const ob::State* goal = pis_.nextGoal(ptc);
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

    ensureRoadmap_(ptc);

    std::vector<double> dist_start;
    std::vector<double> dist_goal;
    auto start_links = connectEndpoint_(start, kConnectLinks, ptc, dist_start);
    const std::size_t n_after_start = vertices_.size();
    auto goal_links = connectEndpoint_(goal, kConnectLinks, ptc, dist_goal);
    if (vertices_.size() > n_after_start) {
      dist_start.resize(vertices_.size(),
                        std::numeric_limits<double>::infinity());
      for (std::size_t i = n_after_start; i < vertices_.size(); ++i) {
        if (vertex_valid_[i])
          dist_start[i] = si_->distance(start, vertices_[i]);
      }
    }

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
    if (need_p0_search && !start_links.empty() && !goal_links.empty() &&
        !ptc()) {
      std::vector<uint8_t> no_v(vertices_.size(), 0);
      std::vector<uint8_t> no_e(edges_.size(), 0);
      std::vector<int> nodes;
      if (lazyAStar_(start, goal, start_links, goal_links, dist_goal, no_v,
                     no_e, custom_obj, std::numeric_limits<double>::infinity(),
                     ptc, nodes)) {
        StateVec cand = nodesToStates_(start, goal, nodes);
        shortcutPath_(cand, 2, nullptr);
        const double cand_cost = pathCost_(cand.vec(), custom_obj);
        if (cand_cost < cost0) {
          p0 = std::move(cand);
          cost0 = cand_cost;
          p0_nodes = std::move(nodes);
        }
      }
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
                          e_blocked, custom_obj, astar_cap, ptc, cand_nodes)) {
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

          const std::size_t before_short = cand.vec().size();
          shortcutPath_(cand, 1, &accepted_samples);
          const double cand_len = pathLength_(cand.vec());
          if (len0 > 1e-6 && cand_len > kMaxDetourRatio * len0) {
            continue;
          }

          StateVec cand_samp = (cand.vec().size() == before_short)
                                   ? std::move(raw_samp)
                                   : resamplePath_(cand.vec(), kUvdSamples);
          if (cand.vec().size() != before_short) {
            collapsed_into = -1;
            for (std::size_t k = 0; k < accepted_samples.size(); ++k) {
              if (isUvdDeformable_(cand_samp.vec(),
                                   accepted_samples[k].vec())) {
                collapsed_into = static_cast<int>(k);
                break;
              }
            }
            if (collapsed_into >= 0) {
              pin_collapse_apex(cand_samp, collapsed_into);
              mark_collapsed_nodes();
              continue;
            }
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

  struct AdjEntry {
    int neighbor = 0;
    int edge_id = 0;
    double length = 0.0;
  };

  struct QueryLink {
    int node = 0;
    double length = 0.0;
  };

  bool isOnManifold_(const ob::State* s) const {
    if (!si_->satisfiesBounds(s)) return false;
    if (css_ != nullptr && !css_->getConstraint()->isSatisfied(s)) return false;
    return true;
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

  void ensureRoadmap_(const ob::PlannerTerminationCondition& ptc) {
    if (roadmap_built_) {
      revalidateVertices_();
      return;
    }

    auto sampler = si_->allocStateSampler();
    ob::State* s = si_->allocState();
    const int max_attempts = kNumSamples * 25;
    vertices_.reserve(static_cast<std::size_t>(kNumSamples));

    for (int attempts = 0; static_cast<int>(vertices_.size()) < kNumSamples &&
                           attempts < max_attempts && !ptc();
         ++attempts) {
      sampler->sampleUniform(s);
      if (isOnManifold_(s) && si_->isValid(s)) {
        vertices_.push_back(si_->cloneState(s));
      }
    }
    si_->freeState(s);

    vertex_valid_.assign(vertices_.size(), 1);
    vertices_epoch_ = env_epoch_;
    buildKnnGraph_();
    roadmap_built_ = true;
  }

  void revalidateVertices_() {
    if (vertices_epoch_ == env_epoch_) return;
    for (std::size_t i = 0; i < vertices_.size(); ++i) {
      vertex_valid_[i] = si_->isValid(vertices_[i]) ? 1 : 0;
    }
    vertices_epoch_ = env_epoch_;
  }

  void buildKnnGraph_() {
    const std::size_t n = vertices_.size();
    edges_.clear();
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
      adj_[u].push_back(AdjEntry{v, eid, d});
      adj_[v].push_back(AdjEntry{u, eid, d});
    }
  }

  void appendBridgeVertex_(ob::State* s) {
    const int new_id = static_cast<int>(vertices_.size());
    vertices_.push_back(s);
    vertex_valid_.push_back(1);
    adj_.emplace_back();

    const std::size_t prev_n = static_cast<std::size_t>(new_id);
    if (prev_n == 0) return;
    std::vector<std::pair<double, int>> dists;
    dists.reserve(prev_n);
    for (std::size_t j = 0; j < prev_n; ++j) {
      dists.emplace_back(si_->distance(s, vertices_[j]), static_cast<int>(j));
    }
    const std::size_t k =
        std::min<std::size_t>(static_cast<std::size_t>(kNeighbors), prev_n);
    if (dists.size() > k) {
      std::nth_element(dists.begin(), dists.begin() + k, dists.end());
      dists.resize(k);
    }
    for (const auto& [d, j] : dists) {
      const int eid = static_cast<int>(edges_.size());
      edges_.push_back(Edge{j, new_id, d, 0, 0});
      adj_[j].push_back(AdjEntry{new_id, eid, d});
      adj_[new_id].push_back(AdjEntry{j, eid, d});
    }
  }

  auto connectEndpoint_(const ob::State* end_state, int k_conn,
                        const ob::PlannerTerminationCondition& ptc,
                        std::vector<double>& out_dists)
      -> std::vector<QueryLink> {
    std::vector<QueryLink> links;
    const std::size_t n = vertices_.size();
    out_dists.assign(n, std::numeric_limits<double>::infinity());
    if (n == 0) return links;

    std::vector<std::pair<double, int>> cands;
    cands.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      if (!vertex_valid_[i]) continue;
      const double d = si_->distance(end_state, vertices_[i]);
      out_dists[i] = d;
      cands.emplace_back(d, static_cast<int>(i));
    }
    const std::size_t limit = std::min<std::size_t>(
        cands.size(), static_cast<std::size_t>(3 * k_conn));
    if (cands.size() > limit) {
      std::partial_sort(cands.begin(), cands.begin() + limit, cands.end());
      cands.resize(limit);
    } else {
      std::sort(cands.begin(), cands.end());
    }

    for (const auto& [d, v] : cands) {
      if (ptc() || static_cast<int>(links.size()) >= k_conn) break;
      if (si_->checkMotion(end_state, vertices_[v])) {
        links.push_back(QueryLink{v, d});
      }
    }

    if (links.empty() && !ptc() &&
        static_cast<int>(vertices_.size()) < kNumSamples + 128) {
      auto sampler = si_->allocStateSampler();
      ob::State* tmp = si_->allocState();
      for (double sigma : {0.15, 0.35, 0.75}) {
        for (int tries = 0; tries < 24 && links.size() < 3 && !ptc(); ++tries) {
          sampler->sampleGaussian(tmp, end_state, sigma);
          if (!isOnManifold_(tmp) || !si_->isValid(tmp)) continue;
          if (!si_->checkMotion(end_state, tmp)) continue;
          const int bid = static_cast<int>(vertices_.size());
          const double d = si_->distance(end_state, tmp);
          appendBridgeVertex_(si_->cloneState(tmp));
          out_dists.push_back(d);
          links.push_back(QueryLink{bid, d});
        }
        if (!links.empty()) break;
      }
      si_->freeState(tmp);
    }
    return links;
  }

  bool lazyAStar_(const ob::State* start, const ob::State* goal,
                  const std::vector<QueryLink>& start_links,
                  const std::vector<QueryLink>& goal_links,
                  const std::vector<double>& dist_goal,
                  const std::vector<uint8_t>& v_blocked,
                  const std::vector<uint8_t>& e_blocked,
                  const ob::OptimizationObjective* custom_obj, double max_cost,
                  const ob::PlannerTerminationCondition& ptc,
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

    using PqItem = std::pair<double, int>;
    g_score_.resize(static_cast<std::size_t>(n + 2));
    parent_.resize(static_cast<std::size_t>(n + 2));
    parent_edge_.resize(static_cast<std::size_t>(n + 2));
    closed_.resize(static_cast<std::size_t>(n + 2));

    for (int repair = 0; repair < kMaxLazyRepairs && !ptc(); ++repair) {
      std::fill(g_score_.begin(), g_score_.end(),
                std::numeric_limits<double>::infinity());
      std::fill(parent_.begin(), parent_.end(), -1);
      std::fill(parent_edge_.begin(), parent_edge_.end(), -1);
      std::fill(closed_.begin(), closed_.end(), 0);

      std::priority_queue<PqItem, std::vector<PqItem>, std::greater<PqItem>> pq;
      g_score_[src] = 0.0;
      pq.emplace(0.0, src);

      bool reached = false;
      while (!pq.empty()) {
        const auto [f_cur, u] = pq.top();
        pq.pop();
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
            if (w < g_score_[v]) {
              g_score_[v] = w;
              parent_[v] = src;
              parent_edge_[v] = -1;
              const double h = use_heuristic ? dist_goal[v] : 0.0;
              pq.emplace(w + h, v);
            }
          }
          continue;
        }

        const double g_edge = goal_link_cost_[u];
        if (std::isfinite(g_edge)) {
          const double cand_g = g_score_[u] + g_edge;
          if (cand_g < g_score_[dst]) {
            g_score_[dst] = cand_g;
            parent_[dst] = u;
            parent_edge_[dst] = -1;
            pq.emplace(cand_g, dst);
          }
        }

        for (const auto& adj : adj_[u]) {
          const int v = adj.neighbor;
          const int eid = adj.edge_id;
          if (!vertex_valid_[v] || v_blocked[v] || e_blocked[eid]) continue;
          const auto& ed = edges_[eid];
          if (ed.validated_epoch == env_epoch_ && ed.valid == 0) continue;
          const double w =
              (custom_obj != nullptr)
                  ? custom_obj->motionCost(vertices_[u], vertices_[v]).value()
                  : adj.length;
          const double cand_g = g_score_[u] + w;
          if (cand_g < g_score_[v]) {
            g_score_[v] = cand_g;
            parent_[v] = u;
            parent_edge_[v] = eid;
            const double h = use_heuristic ? dist_goal[v] : 0.0;
            pq.emplace(cand_g + h, v);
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
        auto& ed = edges_[eid];
        if (ed.validated_epoch == env_epoch_) continue;
        const bool ok = si_->checkMotion(vertices_[ed.u], vertices_[ed.v]);
        ed.validated_epoch = env_epoch_;
        ed.valid = ok ? 1 : 0;
        if (!ok) all_ok = false;
      }

      if (all_ok) {
        std::reverse(rev_nodes.begin(), rev_nodes.end());
        out_nodes = std::move(rev_nodes);
        return true;
      }
    }
    return false;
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
  bool roadmap_built_ = false;
  uint64_t env_epoch_ = 1;
  uint64_t vertices_epoch_ = 0;
  std::vector<ob::State*> vertices_;
  std::vector<uint8_t> vertex_valid_;
  std::vector<Edge> edges_;
  std::vector<std::vector<AdjEntry>> adj_;
  std::vector<double> goal_link_cost_;
  std::vector<double> g_score_;
  std::vector<int> parent_;
  std::vector<int> parent_edge_;
  std::vector<uint8_t> closed_;
};

}  // namespace autolife
