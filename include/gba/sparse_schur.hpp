#pragma once

// Sparse reduced camera system in block CSR over the camera co-visibility
// graph. A stored 9x9 block (r, c), r >= c, exists for every camera pair
// that co-observes at least one point, plus every diagonal block (observed
// or not, so an isolated camera still gets its damped-U diagonal). This is
// the measured fix path for the dense 9C x 9C host assembly + LLT that
// dominates solver time from C=257 (scaling table, 2026-11-07).
//
// One structure build per problem; per LM trial:
//   assemble(): S(r,c) = (r==c ? U_r + lambda*diag(U_r) : 0)
//                        - sum_k T_e W_f^T    over ordered edge pairs
//                        (e,f) at point k with cam(e) >= cam(f), T_e = W_e V'_k^-1
//              rhs     = bc - sum_k T_e bp_k
//   solve():    sparse Cholesky with AMD fill reduction, symbolic
//               factorization computed once per problem and values
//               refreshed through a precomputed slot map. The engine is
//               CHOLMOD's supernodal LL^T (the same engine the Ceres
//               oracle's SPARSE_SCHUR uses) when SuiteSparse is found at
//               configure time, else Eigen's simplicial LDL^T. Returns
//               false when the system is not positive definite (a
//               non-positive pivot, a factorization failure, or a
//               non-finite step), the same contract the dense path's LLT
//               failure carries: the caller escalates lambda and retries.
//
// Engine note: on the BAL camera graphs measured here the Cholesky fill
// is 2 to 3x the matrix nnz (over 60% of dense at C=257), so a scalar
// simplicial factorization does dense-class work with no BLAS; the
// supernodal engine is the right class. Eigen's fallback stays correct,
// just slower.
//
// Threading mirrors the dense assembly it replaces: per-worker privatized
// value arrays over strided points (shared-S accumulation measured ~5x
// slower from cache-line ping-pong on the 9x9 block RMWs), merged over
// blocks. Host-only, no CUDA. Gated by tests/test_sparse_schur.cpp against
// a dense Eigen reference, including the non-SPD contract.

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#ifdef GBA_HAVE_CHOLMOD
#include <cholmod.h>
#endif

#include <vector>

namespace gba {

class SparseSchur {
  public:
    // Builds the block structure from the observation arrays (SoA, as in
    // BALProblem; num_points is explicit because a point with no
    // observations still owns a Vinv slot). Structure, the Eigen sparsity
    // pattern, the symbolic factorization, and the per-point assembly
    // schedule are all computed here and reused across every LM trial.
    SparseSchur(int num_cameras, int num_points, const int* obs_camera, const int* obs_point,
                int num_observations);
    ~SparseSchur();

    int num_cameras() const { return C_; }
    int num_blocks() const { return nnz_blocks_; }
    int scalar_nnz() const { return static_cast<int>(A_.nonZeros()); }

    // Assembles the damped reduced camera system. U is 81*C lower triangle,
    // Vinv is 9*P full (the damped point inverses from the device), W is
    // 27*E per-edge, bc 9*C, bp 3*P. lambda dampens the U diagonal blocks
    // exactly as the dense path does: lambda*max(U_ii, 1e-12).
    void assemble(const double* U, const double* Vinv, const double* W, const double* bc,
                  const double* bp, double lambda);

    // bc - W V'^-1 bp from the most recent assemble (9C).
    const std::vector<double>& rhs() const { return rhs_; }

    // Solves S dc = rhs() into dc (9C). False when the assembled system is
    // not positive definite (a non-positive pivot, a factorization failure,
    // or a non-finite step): escalate lambda and retry.
    bool solve(double* dc);

    // Test/debug hooks.
    void to_dense(double* out_col_major) const;  // full symmetric 9C x 9C
    double* values() { return vals_.data(); }    // nnz_blocks*81 raw blocks
    int diag_block(int c) const { return diag_[c]; }

  private:
    int block_index(int r, int c) const;  // binary search in row r for column c

    int C_ = 0, P_ = 0, E_ = 0;
    int nnz_blocks_ = 0;
    std::vector<int> obs_cam_;  // E_, camera of each edge
    std::vector<int> row_ptr_;  // C_+1, block rows ascending
    std::vector<int> col_idx_;  // nnz_blocks_, block columns ascending per row
    std::vector<int> diag_;     // C_, block index of the diagonal block (c,c)
    std::vector<double> vals_;  // nnz_blocks_*81, row-major 9x9 blocks

    // Per-point assembly schedule: edges and pre-mapped (block, e, f) pairs.
    std::vector<int> pt_edge_ptr_;  // P_+1
    std::vector<int> pt_edge_;      // E_
    std::vector<int> pt_pair_ptr_;  // P_+1
    struct Pair {
        int off, e, f;
    };
    std::vector<Pair> pairs_;  // sum over points of ordered cam(e) >= cam(f) pairs

    // Assembly workspace, sized once.
    std::vector<double> tbuf_;      // 27*E_, per-edge T_e = W_e V'^-1
    int nworkers_ = 1;
    std::vector<double> vals_priv_;  // nworkers_ * nnz_blocks_*81
    std::vector<double> rhs_priv_;   // nworkers_ * 9C
    std::vector<double> rhs_;        // 9C

    // Scalar lower-triangle expansion for the sparse Cholesky. The pattern
    // is fixed at construction; slot_ maps each stored block entry to its
    // position in the CSC value array (-1 for the unread upper triangle of
    // diagonal blocks). The same slot_ serves both engines: A_cm_ copies
    // A_'s CSC storage verbatim.
    Eigen::SparseMatrix<double> A_;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>>
        ldlt_;
    std::vector<int> slot_;

#ifdef GBA_HAVE_CHOLMOD
    // CHOLMOD supernodal LL^T. use_cholmod_ drops to false if any setup
    // step fails; solve() then uses the Eigen fallback above.
    bool use_cholmod_ = true;
    cholmod_common cm_;
    cholmod_sparse* A_cm_ = nullptr;
    cholmod_factor* L_cm_ = nullptr;
    cholmod_dense* b_cm_ = nullptr;
#else
    static constexpr bool use_cholmod_ = false;
#endif
};

}  // namespace gba
