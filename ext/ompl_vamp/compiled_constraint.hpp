/**
 * CompiledConstraint — an ompl::base::Constraint subclass that
 * dispatches function() and jacobian() to a CasADi-generated C
 * function loaded at runtime via dlopen.
 *
 * The Python side (autolife_planning.planning.constraints.Constraint)
 * is responsible for codegen, compilation, and caching.  This class
 * just consumes the resulting .so file.
 *
 * Performance:
 *  - Because CasADi evaluates ``[residual, jacobian]`` in one call, a
 *    1-entry cache avoids double evaluation when OMPL calls
 *    ``function(q)`` followed by ``jacobian(q)`` or ``isSatisfied(q)``
 *    at the same configuration.
 *  - ``project()`` overrides OMPL's per-iteration ``JacobiSVD`` with a
 *    self-contained, zero-allocation minimum-norm solver (no extra Eigen
 *    decomposition headers, avoiding AVX2/SSE2 Eigen template ODR clashes
 *    with ``libompl``):
 *      * co_dim == 1: closed-form row projection ``(f[0] / ||J||^2) J^T``;
 *      * co_dim <= ambient_dim: in-place Cholesky on ``J J^T`` with an
 *        ``O(k^2)`` residual verification;
 *      * general fallback (rank-deficient, ill-conditioned, or ``k > n``):
 *        column-pivoted Householder QR + right Householder LQ (exact
 *        Complete Orthogonal Decomposition computing ``J^+ f``).
 */

#pragma once

#include <dlfcn.h>
#include <ompl/base/Constraint.h>

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace autolife {

namespace ob = ompl::base;

// CasADi C ABI — casadi_int is long long on 64-bit Linux.
using casadi_fn = int (*)(const double** arg, double** res, long long* iw,
                          double* w, int mem);
using casadi_work_fn = int (*)(long long* sz_arg, long long* sz_res,
                               long long* sz_iw, long long* sz_w);

namespace detail {

struct MinNormScratch {
  std::vector<double> a;       // k * k (J J^T / Cholesky L)
  std::vector<double> y;       // k
  std::vector<double> m;       // k * n (row-major copy of J for COD)
  std::vector<double> rhs;     // k
  std::vector<double> v;       // max(k, n)
  std::vector<double> u;       // n
  std::vector<double> r_refl;  // k * n (stored right Householder vectors)
  std::vector<double> r_beta;  // k
  std::vector<int> perm;       // n

  void resize(std::size_t k, std::size_t n) {
    a.resize(k * k);
    y.resize(k);
    m.resize(k * n);
    rhs.resize(k);
    v.resize(std::max(k, n));
    u.resize(n);
    r_refl.resize(k * n);
    r_beta.resize(k);
    perm.resize(n);
  }
};

/// Compute the exact minimum-norm Moore-Penrose step ``out_dx = J^+ f`` for
/// ``J`` (``k x n``) and ``f`` (``k``) using pre-allocated buffers in ``ws``.
inline bool solveMinNormStep(const Eigen::MatrixXd& J, const Eigen::VectorXd& f,
                             double norm_sq, MinNormScratch& ws,
                             Eigen::VectorXd& out_dx) {
  const std::size_t k = static_cast<std::size_t>(J.rows());
  const std::size_t n = static_cast<std::size_t>(J.cols());
  if (k == 0 || n == 0) return false;

  // Fast path 1: single scalar constraint (co_dim == 1).
  if (k == 1) {
    double denom = 0.0;
    for (std::size_t j = 0; j < n; ++j) {
      const double val = J(0, static_cast<Eigen::Index>(j));
      denom += val * val;
    }
    if (!(denom > 1e-18)) return false;
    const double scale = f[0] / denom;
    for (std::size_t j = 0; j < n; ++j) {
      out_dx[static_cast<Eigen::Index>(j)] =
          scale * J(0, static_cast<Eigen::Index>(j));
    }
    return out_dx.allFinite();
  }

  // Fast path 2: full-row-rank normal equations via in-place Cholesky on J J^T.
  if (k <= n) {
    double* L = ws.a.data();
    for (std::size_t i = 0; i < k; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        double sum = 0.0;
        for (std::size_t c = 0; c < n; ++c) {
          sum += J(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c)) *
                 J(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(c));
        }
        L[i * k + j] = sum;
        L[j * k + i] = sum;  // keep upper triangle for residual check
      }
    }

    bool spd = true;
    for (std::size_t j = 0; j < k; ++j) {
      double s = L[j * k + j];
      const double diag_orig = s;
      for (std::size_t p = 0; p < j; ++p) s -= L[j * k + p] * L[j * k + p];
      if (!(s > 1e-13 * std::max(diag_orig, 1.0))) {
        spd = false;
        break;
      }
      const double ljj = std::sqrt(s);
      L[j * k + j] = ljj;
      const double inv_ljj = 1.0 / ljj;
      for (std::size_t i = j + 1; i < k; ++i) {
        double t = L[i * k + j];
        for (std::size_t p = 0; p < j; ++p) t -= L[i * k + p] * L[j * k + p];
        L[i * k + j] = t * inv_ljj;
      }
    }

    if (spd) {
      double* y = ws.y.data();
      // Forward substitution: L z = f
      for (std::size_t i = 0; i < k; ++i) {
        double t = f[static_cast<Eigen::Index>(i)];
        for (std::size_t p = 0; p < i; ++p) t -= L[i * k + p] * y[p];
        y[i] = t / L[i * k + i];
      }
      // Backward substitution: L^T y = z
      for (std::size_t ii = k; ii-- > 0;) {
        double t = y[ii];
        for (std::size_t p = ii + 1; p < k; ++p) t -= L[p * k + ii] * y[p];
        y[ii] = t / L[ii * k + ii];
      }
      // Compute dx = J^T y and verify residual ||J dx - f||^2.
      bool finite = true;
      for (std::size_t c = 0; c < n; ++c) {
        double sum = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
          sum += J(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c)) *
                 y[i];
        }
        out_dx[static_cast<Eigen::Index>(c)] = sum;
        if (!std::isfinite(sum)) finite = false;
      }
      if (finite) {
        double err_sq = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
          double r = -f[static_cast<Eigen::Index>(i)];
          for (std::size_t c = 0; c < n; ++c) {
            r += J(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c)) *
                 out_dx[static_cast<Eigen::Index>(c)];
          }
          err_sq += r * r;
        }
        if (err_sq <= 1e-10 * norm_sq + 1e-24) return true;
      }
    }
  }

  // General exact fallback: Complete Orthogonal Decomposition (J^+ f).
  // Step 1: Column-pivoted Householder QR -> J P = Q [R11 R12; 0 0].
  double* M = ws.m.data();
  double* rhs = ws.rhs.data();
  double* v = ws.v.data();
  int* perm = ws.perm.data();
  for (std::size_t i = 0; i < k; ++i) {
    rhs[i] = f[static_cast<Eigen::Index>(i)];
    for (std::size_t j = 0; j < n; ++j) {
      M[i * n + j] =
          J(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
    }
  }
  for (std::size_t j = 0; j < n; ++j) perm[j] = static_cast<int>(j);

  const std::size_t max_r = std::min(k, n);
  std::size_t rank = 0;
  double rank_tol_sq = 0.0;

  for (std::size_t p = 0; p < max_r; ++p) {
    std::size_t piv = p;
    double best_sq = -1.0;
    for (std::size_t j = p; j < n; ++j) {
      double col_sq = 0.0;
      for (std::size_t i = p; i < k; ++i) {
        const double val = M[i * n + j];
        col_sq += val * val;
      }
      if (col_sq > best_sq) {
        best_sq = col_sq;
        piv = j;
      }
    }
    if (p == 0) {
      if (!(best_sq > 1e-24)) return false;
      rank_tol_sq = 1e-18 * best_sq;
    } else if (!(best_sq > rank_tol_sq)) {
      break;
    }

    if (piv != p) {
      std::swap(perm[p], perm[piv]);
      for (std::size_t i = 0; i < k; ++i) {
        std::swap(M[i * n + p], M[i * n + piv]);
      }
    }

    const double sigma = std::sqrt(best_sq);
    const double mpp = M[p * n + p];
    const double alpha = (mpp >= 0.0) ? -sigma : sigma;
    v[0] = mpp - alpha;
    double v_sq = v[0] * v[0];
    for (std::size_t i = p + 1; i < k; ++i) {
      v[i - p] = M[i * n + p];
      v_sq += v[i - p] * v[i - p];
    }
    M[p * n + p] = alpha;
    for (std::size_t i = p + 1; i < k; ++i) M[i * n + p] = 0.0;

    if (v_sq > 0.0) {
      const double beta = 2.0 / v_sq;
      for (std::size_t j = p + 1; j < n; ++j) {
        double dot = 0.0;
        for (std::size_t i = p; i < k; ++i) dot += v[i - p] * M[i * n + j];
        const double s = beta * dot;
        for (std::size_t i = p; i < k; ++i) M[i * n + j] -= s * v[i - p];
      }
      double dot_rhs = 0.0;
      for (std::size_t i = p; i < k; ++i) dot_rhs += v[i - p] * rhs[i];
      const double s_rhs = beta * dot_rhs;
      for (std::size_t i = p; i < k; ++i) rhs[i] -= s_rhs * v[i - p];
    }
    rank = p + 1;
  }

  if (rank == 0) return false;

  double* u = ws.u.data();
  std::fill(u, u + n, 0.0);

  if (rank == n) {
    // Full column rank: back-substitute R11 u = rhs[0..n-1].
    for (std::size_t ii = rank; ii-- > 0;) {
      double t = rhs[ii];
      for (std::size_t j = ii + 1; j < rank; ++j) t -= M[ii * n + j] * u[j];
      u[ii] = t / M[ii * n + ii];
    }
  } else {
    // Step 2: Right Householder LQ on R = [R11 R12] (rank x n) -> [T 0] Z^T.
    // For i = rank - 1 down to 0, zero M[i, rank..n-1] into M[i, i].
    const std::size_t tail = n - rank;
    double* r_refl = ws.r_refl.data();
    double* r_beta = ws.r_beta.data();
    for (std::size_t ii = rank; ii-- > 0;) {
      double row_sq = M[ii * n + ii] * M[ii * n + ii];
      for (std::size_t j = rank; j < n; ++j) {
        row_sq += M[ii * n + j] * M[ii * n + j];
      }
      const double sigma = std::sqrt(row_sq);
      const double mii = M[ii * n + ii];
      const double alpha = (mii >= 0.0) ? -sigma : sigma;
      double* rv = r_refl + ii * n;
      rv[0] = mii - alpha;
      double rv_sq = rv[0] * rv[0];
      for (std::size_t t = 0; t < tail; ++t) {
        rv[1 + t] = M[ii * n + rank + t];
        rv_sq += rv[1 + t] * rv[1 + t];
      }
      M[ii * n + ii] = alpha;
      for (std::size_t t = 0; t < tail; ++t) M[ii * n + rank + t] = 0.0;
      const double beta = (rv_sq > 0.0) ? (2.0 / rv_sq) : 0.0;
      r_beta[ii] = beta;
      if (beta > 0.0) {
        for (std::size_t row = 0; row < ii; ++row) {
          double dot = M[row * n + ii] * rv[0];
          for (std::size_t t = 0; t < tail; ++t) {
            dot += M[row * n + rank + t] * rv[1 + t];
          }
          const double s = beta * dot;
          M[row * n + ii] -= s * rv[0];
          for (std::size_t t = 0; t < tail; ++t) {
            M[row * n + rank + t] -= s * rv[1 + t];
          }
        }
      }
    }

    // Back-substitute T y = rhs[0..rank-1] into u[0..rank-1].
    for (std::size_t ii = rank; ii-- > 0;) {
      double t = rhs[ii];
      for (std::size_t j = ii + 1; j < rank; ++j) t -= M[ii * n + j] * u[j];
      u[ii] = t / M[ii * n + ii];
    }

    // Apply Z = H^(rank-1) ... H^(0) to [y; 0] in order i = 0 .. rank - 1.
    for (std::size_t ii = 0; ii < rank; ++ii) {
      const double beta = r_beta[ii];
      if (beta == 0.0) continue;
      const double* rv = r_refl + ii * n;
      double dot = u[ii] * rv[0];
      for (std::size_t t = 0; t < tail; ++t) dot += u[rank + t] * rv[1 + t];
      const double s = beta * dot;
      u[ii] -= s * rv[0];
      for (std::size_t t = 0; t < tail; ++t) u[rank + t] -= s * rv[1 + t];
    }
  }

  for (std::size_t j = 0; j < n; ++j) {
    out_dx[perm[j]] = u[j];
  }
  return out_dx.allFinite();
}

}  // namespace detail

class CompiledConstraint : public ob::Constraint {
 public:
  using ob::Constraint::function;
  using ob::Constraint::jacobian;
  using ob::Constraint::project;

  CompiledConstraint(unsigned int ambient_dim, unsigned int co_dim,
                     const std::string& so_path, const std::string& symbol_name)
      : ob::Constraint(ambient_dim, co_dim),
        so_path_(so_path),
        symbol_name_(symbol_name),
        last_q_(static_cast<Eigen::Index>(ambient_dim)),
        last_res_(static_cast<Eigen::Index>(co_dim)),
        last_jac_(static_cast<Eigen::Index>(co_dim),
                  static_cast<Eigen::Index>(ambient_dim)),
        proj_dx_(static_cast<Eigen::Index>(ambient_dim)) {
    ws_.resize(static_cast<std::size_t>(co_dim),
               static_cast<std::size_t>(ambient_dim));

    handle_ = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle_)
      throw std::runtime_error("CompiledConstraint: dlopen failed: " +
                               std::string(dlerror()));

    // Resolve the main entry and the work-size query.
    fn_ = reinterpret_cast<casadi_fn>(dlsym(handle_, symbol_name.c_str()));
    if (!fn_) {
      dlclose(handle_);
      throw std::runtime_error("CompiledConstraint: dlsym(\x27" + symbol_name +
                               "\x27) failed: " + std::string(dlerror()));
    }
    std::string work_name = symbol_name + "_work";
    work_fn_ =
        reinterpret_cast<casadi_work_fn>(dlsym(handle_, work_name.c_str()));
    if (!work_fn_) {
      dlclose(handle_);
      throw std::runtime_error("CompiledConstraint: dlsym(\x27" + work_name +
                               "\x27) failed: " + std::string(dlerror()));
    }

    // Query scratch sizes once and allocate buffers.
    long long sz_arg = 0, sz_res = 0, sz_iw = 0, sz_w = 0;
    work_fn_(&sz_arg, &sz_res, &sz_iw, &sz_w);
    iw_.resize(static_cast<std::size_t>(sz_iw));
    w_.resize(static_cast<std::size_t>(sz_w));

    // Sanity check: the generated function should have exactly one
    // input (q) and exactly two outputs (residual, jacobian).
    if (sz_arg != 1 || sz_res != 2) {
      dlclose(handle_);
      throw std::runtime_error(
          "CompiledConstraint: generated function has wrong signature "
          "(expected 1 input, 2 outputs; got " +
          std::to_string(sz_arg) + " in, " + std::to_string(sz_res) + " out)");
    }
  }

  ~CompiledConstraint() override {
    if (handle_) dlclose(handle_);
  }

  CompiledConstraint(const CompiledConstraint&) = delete;
  CompiledConstraint& operator=(const CompiledConstraint&) = delete;

  void function(const Eigen::Ref<const Eigen::VectorXd>& q,
                Eigen::Ref<Eigen::VectorXd> out) const override {
    evalCached_(q);
    out = last_res_;
  }

  void jacobian(const Eigen::Ref<const Eigen::VectorXd>& q,
                Eigen::Ref<Eigen::MatrixXd> out) const override {
    evalCached_(q);
    out = last_jac_;
  }

  bool project(Eigen::Ref<Eigen::VectorXd> x) const override {
    unsigned int iter = 0;
    const double sq_tol = tolerance_ * tolerance_;

    evalCached_(x);
    double norm_sq = last_res_.squaredNorm();
    if (!std::isfinite(norm_sq)) return false;

    while (norm_sq > sq_tol && iter++ < maxIterations_) {
      if (!detail::solveMinNormStep(last_jac_, last_res_, norm_sq, ws_,
                                    proj_dx_)) {
        return false;
      }
      x.noalias() -= proj_dx_;
      if (!x.allFinite()) return false;
      evalCached_(x);
      norm_sq = last_res_.squaredNorm();
      if (!std::isfinite(norm_sq)) return false;
    }

    return norm_sq <= sq_tol;
  }

 private:
  void evalCached_(const Eigen::Ref<const Eigen::VectorXd>& q) const {
    if (has_cache_ && q.size() == last_q_.size() && q == last_q_) return;
    const double* arg[1] = {q.data()};
    double* res[2] = {last_res_.data(), last_jac_.data()};
    fn_(arg, res, iw_.data(), w_.data(), 0);
    last_q_ = q;
    has_cache_ = true;
  }

  std::string so_path_;
  std::string symbol_name_;
  void* handle_ = nullptr;
  casadi_fn fn_ = nullptr;
  casadi_work_fn work_fn_ = nullptr;

  // Scratch buffers; mutable because function()/jacobian()/project() are const
  // and OMPL's Newton projection is single-threaded per constraint.
  mutable std::vector<long long> iw_;
  mutable std::vector<double> w_;
  mutable bool has_cache_ = false;
  mutable Eigen::VectorXd last_q_;
  mutable Eigen::VectorXd last_res_;
  mutable Eigen::MatrixXd last_jac_;
  mutable Eigen::VectorXd proj_dx_;
  mutable detail::MinNormScratch ws_;
};

/// ConstraintIntersection subclass that replaces OMPL's per-iteration
/// ``JacobiSVD`` projection with the same zero-allocation Cholesky + COD
/// minimum-norm solver (while each child ``CompiledConstraint`` hits its
/// 1-entry cache on the paired ``function`` + ``jacobian`` calls).
class FastConstraintIntersection : public ob::ConstraintIntersection {
 public:
  using ob::Constraint::project;

  FastConstraintIntersection(unsigned int ambient_dim,
                             std::vector<ob::ConstraintPtr> constraints)
      : ob::ConstraintIntersection(ambient_dim, std::move(constraints)),
        proj_f_(static_cast<Eigen::Index>(getCoDimension())),
        proj_j_(static_cast<Eigen::Index>(getCoDimension()),
                static_cast<Eigen::Index>(ambient_dim)),
        proj_dx_(static_cast<Eigen::Index>(ambient_dim)) {
    ws_.resize(static_cast<std::size_t>(getCoDimension()),
               static_cast<std::size_t>(ambient_dim));
  }

  bool project(Eigen::Ref<Eigen::VectorXd> x) const override {
    unsigned int iter = 0;
    const double sq_tol = tolerance_ * tolerance_;

    function(x, proj_f_);
    double norm_sq = proj_f_.squaredNorm();
    if (!std::isfinite(norm_sq)) return false;

    while (norm_sq > sq_tol && iter++ < maxIterations_) {
      jacobian(x, proj_j_);
      if (!detail::solveMinNormStep(proj_j_, proj_f_, norm_sq, ws_, proj_dx_)) {
        return false;
      }
      x.noalias() -= proj_dx_;
      if (!x.allFinite()) return false;
      function(x, proj_f_);
      norm_sq = proj_f_.squaredNorm();
      if (!std::isfinite(norm_sq)) return false;
    }

    return norm_sq <= sq_tol;
  }

 private:
  mutable Eigen::VectorXd proj_f_;
  mutable Eigen::MatrixXd proj_j_;
  mutable Eigen::VectorXd proj_dx_;
  mutable detail::MinNormScratch ws_;
};

}  // namespace autolife
