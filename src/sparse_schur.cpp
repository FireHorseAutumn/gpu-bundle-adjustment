// sparse_schur.cpp: see include/gba/sparse_schur.hpp for the design
// contract. Host-only: structure build, threaded assembly with privatized
// value arrays, and the sparse Cholesky solve.

#include "gba/sparse_schur.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>

namespace gba {

int SparseSchur::block_index(int r, int c) const {
    const int lo = row_ptr_[r], hi = row_ptr_[r + 1];
    const int* it = std::lower_bound(col_idx_.data() + lo, col_idx_.data() + hi, c);
    return (it != col_idx_.data() + hi && *it == c) ? static_cast<int>(it - col_idx_.data()) : -1;
}

SparseSchur::SparseSchur(int num_cameras, int num_points, const int* obs_camera,
                         const int* obs_point, int num_observations)
    : C_(num_cameras), P_(num_points), E_(num_observations),
      obs_cam_(obs_camera, obs_camera + num_observations) {
    // Point -> edges adjacency (CSR).
    pt_edge_ptr_.assign(P_ + 1, 0);
    for (int e = 0; e < E_; ++e) ++pt_edge_ptr_[obs_point[e] + 1];
    for (int k = 0; k < P_; ++k) pt_edge_ptr_[k + 1] += pt_edge_ptr_[k];
    pt_edge_.resize(E_);
    {
        std::vector<int> cursor = pt_edge_ptr_;
        for (int e = 0; e < E_; ++e) pt_edge_[cursor[obs_point[e]]++] = e;
    }

    // Block keys (r, c), r >= c: every camera pair co-observing a point,
    // plus every diagonal block (isolated cameras keep a damped diagonal).
    std::vector<uint64_t> keys;
    keys.reserve(C_);
    for (int c = 0; c < C_; ++c) keys.push_back((uint64_t(c) << 32) | uint32_t(c));
    for (int k = 0; k < P_; ++k) {
        const int b0 = pt_edge_ptr_[k], b1 = pt_edge_ptr_[k + 1];
        for (int a = b0; a < b1; ++a) {
            const int ca = obs_cam_[pt_edge_[a]];
            for (int b = b0; b < b1; ++b) {
                const int cb = obs_cam_[pt_edge_[b]];
                if (ca >= cb) keys.push_back((uint64_t(ca) << 32) | uint32_t(cb));
            }
        }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    nnz_blocks_ = static_cast<int>(keys.size());

    row_ptr_.assign(C_ + 1, 0);
    for (uint64_t key : keys) ++row_ptr_[int(key >> 32) + 1];
    for (int r = 0; r < C_; ++r) row_ptr_[r + 1] += row_ptr_[r];
    col_idx_.resize(nnz_blocks_);
    for (int b = 0; b < nnz_blocks_; ++b) col_idx_[b] = int(keys[b] & 0xffffffffu);
    diag_.resize(C_);
    for (int c = 0; c < C_; ++c) diag_[c] = block_index(c, c);

    // Per-point pair schedule: ordered edge pairs (e, f) with cam(e) >=
    // cam(f), each pre-mapped to its block. The assembly loop below then
    // carries no lookups.
    pt_pair_ptr_.assign(P_ + 1, 0);
    for (int k = 0; k < P_; ++k) {
        const int b0 = pt_edge_ptr_[k], b1 = pt_edge_ptr_[k + 1];
        int count = 0;
        for (int a = b0; a < b1; ++a) {
            const int ca = obs_cam_[pt_edge_[a]];
            for (int b = b0; b < b1; ++b)
                if (ca >= obs_cam_[pt_edge_[b]]) ++count;
        }
        pt_pair_ptr_[k + 1] = count;
    }
    for (int k = 0; k < P_; ++k) pt_pair_ptr_[k + 1] += pt_pair_ptr_[k];
    pairs_.resize(pt_pair_ptr_[P_]);
    {
        std::vector<int> cursor = pt_pair_ptr_;
        for (int k = 0; k < P_; ++k) {
            const int b0 = pt_edge_ptr_[k], b1 = pt_edge_ptr_[k + 1];
            for (int a = b0; a < b1; ++a) {
                const int ea = pt_edge_[a];
                const int ca = obs_cam_[ea];
                for (int b = b0; b < b1; ++b) {
                    const int eb = pt_edge_[b];
                    const int cb = obs_cam_[eb];
                    if (ca >= cb) pairs_[cursor[k]++] = {block_index(ca, cb), ea, eb};
                }
            }
        }
    }

    // Workspace. Privatized copies are capped at ~1 GB total; beyond that
    // the merge cost outgrows the assembly win.
    vals_.assign(size_t(nnz_blocks_) * 81, 0.0);
    tbuf_.resize(size_t(E_) * 27);
    rhs_.assign(size_t(C_) * 9, 0.0);
    const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const size_t per_worker = (vals_.size() + rhs_.size()) * sizeof(double);
    const int by_mem = std::max(1, static_cast<int>((size_t(1) << 30) / std::max(per_worker, size_t(1))));
    nworkers_ = std::max(1, std::min({hw, P_, by_mem}));
    vals_priv_.resize(size_t(nworkers_) * vals_.size());
    rhs_priv_.resize(size_t(nworkers_) * rhs_.size());

    // Scalar lower-triangle pattern for the sparse Cholesky: off-diagonal
    // blocks contribute all 81 entries, diagonal blocks the lower triangle.
    const int dim = 9 * C_;
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(size_t(nnz_blocks_) * 81);
    for (int r = 0; r < C_; ++r) {
        for (int idx = row_ptr_[r]; idx < row_ptr_[r + 1]; ++idx) {
            const int c = col_idx_[idx];
            for (int i = 0; i < 9; ++i) {
                const int jmax = (r == c) ? i : 8;
                for (int j = 0; j <= jmax; ++j)
                    triplets.emplace_back(9 * r + i, 9 * c + j, 0.0);
            }
        }
    }
    A_.resize(dim, dim);
    A_.setFromTriplets(triplets.begin(), triplets.end());
    ldlt_.analyzePattern(A_);

    // Slot map: position of every stored block entry in A_'s value array.
    slot_.assign(vals_.size(), -1);
    const int* outer = A_.outerIndexPtr();
    const int* inner = A_.innerIndexPtr();
    for (int x = 0; x < dim; ++x) {
        for (int p = outer[x]; p < outer[x + 1]; ++p) {
            const int r = inner[p];
            const int b = block_index(r / 9, x / 9);
            slot_[size_t(b) * 81 + (r % 9) * 9 + (x % 9)] = p;
        }
    }

#ifdef GBA_HAVE_CHOLMOD
    // CHOLMOD supernodal LL^T over the same CSC (storage copied verbatim,
    // so slot_ indexes A_cm_'s values too). useGPU stays off: the stock
    // build's GPU offload of the supernodal factorization segfaults on
    // this machine; the CPU supernodal path is the intended engine.
    cholmod_start(&cm_);
    cm_.useGPU = 0;
    // Errors stay loud; the non-positive-definite warning does not fire
    // per lambda escalation (the LM loop reports that event itself, by
    // escalating). Level 1: errors only.
    cm_.print = 1;
    A_cm_ = cholmod_allocate_sparse(dim, dim, A_.nonZeros(), /*sorted*/ 1,
                                    /*packed*/ 1, /*stype*/ -1,
                                    CHOLMOD_REAL + CHOLMOD_DOUBLE, &cm_);
    if (A_cm_) {
        std::memcpy(A_cm_->p, A_.outerIndexPtr(), (dim + 1) * sizeof(int));
        std::memcpy(A_cm_->i, A_.innerIndexPtr(), A_.nonZeros() * sizeof(int));
        L_cm_ = cholmod_analyze(A_cm_, &cm_);
        b_cm_ = cholmod_allocate_dense(dim, 1, dim, CHOLMOD_REAL + CHOLMOD_DOUBLE, &cm_);
    }
    if (!A_cm_ || !L_cm_ || !b_cm_ || cm_.status != CHOLMOD_OK)
        use_cholmod_ = false;  // fall back to the Eigen engine below
#endif
}

SparseSchur::~SparseSchur() {
#ifdef GBA_HAVE_CHOLMOD
    if (b_cm_) cholmod_free_dense(&b_cm_, &cm_);
    if (L_cm_) cholmod_free_factor(&L_cm_, &cm_);
    if (A_cm_) cholmod_free_sparse(&A_cm_, &cm_);
    cholmod_finish(&cm_);
#endif
}

void SparseSchur::assemble(const double* U, const double* Vinv, const double* W,
                           const double* bc, const double* bp, double lambda) {
    std::memset(vals_priv_.data(), 0, vals_priv_.size() * sizeof(double));
    std::memset(rhs_priv_.data(), 0, rhs_priv_.size() * sizeof(double));
    double* tbuf = tbuf_.data();
    const size_t nb81 = vals_.size();
    const int dim = 9 * C_;

    // Each worker owns a strided set of points: T_e = W_e V'^-1 for the
    // point's edges, rhs contribution T_e bp_k, then the (e, f) pair
    // blocks S(ce,cf) -= T_e W_f^T, all into private copies.
    {
        std::vector<std::thread> pool;
        for (int t = 0; t < nworkers_; ++t) {
            pool.emplace_back([&, t] {
                double* vp = vals_priv_.data() + size_t(t) * nb81;
                double* rp = rhs_priv_.data() + size_t(t) * dim;
                for (int k = t; k < P_; k += nworkers_) {
                    const double* Vi = Vinv + 9 * k;
                    const double bp0 = bp[3 * k], bp1 = bp[3 * k + 1], bp2 = bp[3 * k + 2];
                    for (int idx = pt_edge_ptr_[k]; idx < pt_edge_ptr_[k + 1]; ++idx) {
                        const int e = pt_edge_[idx];
                        const double* We = W + 27 * e;
                        double* Te = tbuf + 27 * e;
                        for (int i = 0; i < 9; ++i) {
                            const double w0 = We[3 * i], w1 = We[3 * i + 1], w2 = We[3 * i + 2];
                            Te[3 * i] = w0 * Vi[0] + w1 * Vi[3] + w2 * Vi[6];
                            Te[3 * i + 1] = w0 * Vi[1] + w1 * Vi[4] + w2 * Vi[7];
                            Te[3 * i + 2] = w0 * Vi[2] + w1 * Vi[5] + w2 * Vi[8];
                        }
                        double* rseg = rp + 9 * obs_cam_[e];
                        for (int i = 0; i < 9; ++i)
                            rseg[i] -= Te[3 * i] * bp0 + Te[3 * i + 1] * bp1 + Te[3 * i + 2] * bp2;
                    }
                    for (int idx = pt_pair_ptr_[k]; idx < pt_pair_ptr_[k + 1]; ++idx) {
                        const Pair& pr = pairs_[idx];
                        const double* Te = tbuf + 27 * pr.e;
                        const double* Wf = W + 27 * pr.f;
                        double* blk = vp + size_t(pr.off) * 81;
                        for (int i = 0; i < 9; ++i) {
                            const double t0 = Te[3 * i], t1 = Te[3 * i + 1], t2 = Te[3 * i + 2];
                            double* brow = blk + 9 * i;
                            for (int j = 0; j < 9; ++j)
                                brow[j] -= t0 * Wf[3 * j] + t1 * Wf[3 * j + 1] + t2 * Wf[3 * j + 2];
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();
    }

    // Merge: S = sum of private copies, rhs = bc + sum of private copies.
    {
        std::vector<std::thread> pool;
        const size_t chunk = (nb81 + nworkers_ - 1) / nworkers_;
        for (int t = 0; t < nworkers_; ++t) {
            const size_t i0 = size_t(t) * chunk, i1 = std::min(nb81, i0 + chunk);
            pool.emplace_back([&, i0, i1] {
                for (size_t i = i0; i < i1; ++i) {
                    double s = 0.0;
                    for (int w = 0; w < nworkers_; ++w) s += vals_priv_[size_t(w) * nb81 + i];
                    vals_[i] = s;
                }
            });
        }
        for (auto& th : pool) th.join();
    }
    for (int i = 0; i < dim; ++i) {
        double s = bc[i];
        for (int w = 0; w < nworkers_; ++w) s += rhs_priv_[size_t(w) * dim + i];
        rhs_[i] = s;
    }

    // Diagonal blocks get the damped U (lower triangle; the upper half of
    // diagonal blocks is never read downstream).
    for (int c = 0; c < C_; ++c) {
        double* blk = vals_.data() + size_t(diag_[c]) * 81;
        const double* Uc = U + 81 * c;
        for (int i = 0; i < 9; ++i) {
            const double d = Uc[i * 9 + i];
            const double damp = lambda * (d > 0.0 ? d : 1e-12);
            for (int j = 0; j <= i; ++j) blk[i * 9 + j] += Uc[i * 9 + j] + (i == j ? damp : 0.0);
        }
    }
}

bool SparseSchur::solve(double* dc) {
#ifdef GBA_HAVE_CHOLMOD
    if (use_cholmod_) {
        double* xcm = static_cast<double*>(A_cm_->x);
        for (size_t t = 0; t < vals_.size(); ++t) {
            const int s = slot_[t];
            if (s >= 0) xcm[s] = vals_[t];
        }
        // minor < n means a non-positive pivot stopped the factorization.
        if (!cholmod_factorize(A_cm_, L_cm_, &cm_) || cm_.status != CHOLMOD_OK ||
            L_cm_->minor < static_cast<size_t>(9 * C_))
            return false;
        std::memcpy(b_cm_->x, rhs_.data(), rhs_.size() * sizeof(double));
        cholmod_dense* d = cholmod_solve(CHOLMOD_A, L_cm_, b_cm_, &cm_);
        if (!d || cm_.status != CHOLMOD_OK) {
            if (d) cholmod_free_dense(&d, &cm_);
            return false;
        }
        const double* xv = static_cast<const double*>(d->x);
        bool finite = true;
        for (int i = 0; i < 9 * C_; ++i) finite = finite && std::isfinite(xv[i]);
        std::memcpy(dc, d->x, rhs_.size() * sizeof(double));
        cholmod_free_dense(&d, &cm_);
        return finite;
    }
#endif
    double* vp = A_.valuePtr();
    for (size_t t = 0; t < vals_.size(); ++t) {
        const int s = slot_[t];
        if (s >= 0) vp[s] = vals_[t];
    }
    ldlt_.factorize(A_);
    if (ldlt_.info() != Eigen::Success) return false;
    const auto& D = ldlt_.vectorD();
    for (int i = 0; i < D.size(); ++i)
        if (!(D[i] > 0.0)) return false;  // indefinite or NaN: escalate lambda
    Eigen::Map<const Eigen::VectorXd> b(rhs_.data(), 9 * C_);
    Eigen::Map<Eigen::VectorXd> x(dc, 9 * C_);
    x = ldlt_.solve(b);
    return ldlt_.info() == Eigen::Success;
}

void SparseSchur::to_dense(double* out) const {
    const int dim = 9 * C_;
    std::fill(out, out + size_t(dim) * dim, 0.0);
    for (int r = 0; r < C_; ++r) {
        for (int idx = row_ptr_[r]; idx < row_ptr_[r + 1]; ++idx) {
            const int c = col_idx_[idx];
            const double* blk = vals_.data() + size_t(idx) * 81;
            for (int i = 0; i < 9; ++i) {
                for (int j = 0; j < 9; ++j) {
                    out[(9 * c + j) * size_t(dim) + 9 * r + i] = blk[i * 9 + j];
                    if (r == c) {
                        if (j < i) out[(9 * c + i) * size_t(dim) + 9 * r + j] = blk[i * 9 + j];
                    } else {
                        out[(9 * r + i) * size_t(dim) + 9 * c + j] = blk[i * 9 + j];
                    }
                }
            }
        }
    }
}

}  // namespace gba
