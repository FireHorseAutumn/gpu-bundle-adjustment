// test_sparse_schur: the sparse block-CSR reduced camera system against a
// dense Eigen reference, on synthetic data. Gates:
//   (a) structure: a chain camera graph yields exactly 2C-1 blocks;
//   (b) assembly: S and rhs match the dense reference (U' - W V'^-1 W^T,
//       bc - W V'^-1 bp) built with Eigen from the same U/V/W;
//   (c) solve: dc matches the reference LLT;
//   (d) determinism: repeat assembly is bitwise identical;
//   (e) non-SPD contract: a negative-pivot system is rejected, so the LM
//       loop escalates lambda (the dense path's LLT-failure semantics);
//   (f) an unobserved camera keeps its damped diagonal block and solves
//       with an exactly-zero step.

#include <Eigen/Dense>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "gba/sparse_schur.hpp"

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::fprintf(stderr, "%s: %s\n", ok ? "  ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// U/V/W/bc/bp for a synthetic problem from random per-edge Jacobians and
// residuals, accumulated exactly as the device edge kernel does (U/V lower
// triangles, per-edge W, bc/bp = -J^T r).
struct SyntheticNormal {
    int C = 0, P = 0, E = 0;
    std::vector<int> obs_camera, obs_point;
    std::vector<double> U, V, W, bc, bp;
};

SyntheticNormal make_synthetic(int C, int P, std::vector<int> obs_camera,
                               std::vector<int> obs_point, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    SyntheticNormal s;
    s.C = C;
    s.P = P;
    s.obs_camera = std::move(obs_camera);
    s.obs_point = std::move(obs_point);
    s.E = static_cast<int>(s.obs_camera.size());
    s.U.assign(81 * C, 0.0);
    s.V.assign(9 * P, 0.0);
    s.bc.assign(9 * C, 0.0);
    s.bp.assign(3 * P, 0.0);
    s.W.resize(27 * s.E);
    for (int e = 0; e < s.E; ++e) {
        double Jc[18], Jp[6], r[2];
        for (double& v : Jc) v = gauss(rng);
        for (double& v : Jp) v = gauss(rng);
        for (double& v : r) v = gauss(rng);
        const int c = s.obs_camera[e], p = s.obs_point[e];
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 3; ++j)
                s.W[27 * e + i * 3 + j] = Jc[i] * Jp[j] + Jc[9 + i] * Jp[3 + j];
        for (int i = 0; i < 9; ++i) {
            for (int j = 0; j <= i; ++j)
                s.U[81 * c + i * 9 + j] += Jc[i] * Jc[j] + Jc[9 + i] * Jc[9 + j];
            s.bc[9 * c + i] -= Jc[i] * r[0] + Jc[9 + i] * r[1];
        }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j <= i; ++j)
                s.V[9 * p + i * 3 + j] += Jp[i] * Jp[j] + Jp[3 + i] * Jp[3 + j];
            s.bp[3 * p + i] -= Jp[i] * r[0] + Jp[3 + i] * r[1];
        }
    }
    return s;
}

SyntheticNormal random_incidence(int C, int P, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> cam_pick(0, C - 1), m_pick(2, 6);
    std::vector<int> oc, op;
    for (int k = 0; k < P; ++k) {
        std::set<int> cams;
        const int m = std::min(m_pick(rng), C);
        while (static_cast<int>(cams.size()) < m) cams.insert(cam_pick(rng));
        for (int c : cams) {
            oc.push_back(c);
            op.push_back(k);
        }
    }
    return make_synthetic(C, P, std::move(oc), std::move(op), seed + 1);
}

// Dense reference: damped V inverses (mirroring damp_invert_v_kernel),
// then S = U' - W V'^-1 W^T and rhs = bc - W V'^-1 bp with Eigen.
void reference(const SyntheticNormal& s, double lambda, std::vector<double>& Vinv,
               Eigen::MatrixXd& Sref, Eigen::VectorXd& rhsref) {
    Vinv.resize(9 * s.P);
    for (int k = 0; k < s.P; ++k) {
        Eigen::Matrix3d A;
        for (int i = 0; i < 3; ++i) {
            const double d = s.V[9 * k + i * 3 + i];
            for (int j = 0; j < 3; ++j) {
                const int lo = std::max(i, j), hi = std::min(i, j);
                A(i, j) = s.V[9 * k + lo * 3 + hi];
            }
            A(i, i) += lambda * (d > 0.0 ? d : 1e-12);
        }
        Eigen::Map<Eigen::Matrix3d> Vinv_k(&Vinv[9 * k]);
        Vinv_k = A.inverse();
    }
    const int dim = 9 * s.C;
    Sref.setZero(dim, dim);
    rhsref = Eigen::Map<const Eigen::VectorXd>(s.bc.data(), dim);
    std::vector<std::vector<int>> point_edges(s.P);
    for (int e = 0; e < s.E; ++e) point_edges[s.obs_point[e]].push_back(e);
    for (int k = 0; k < s.P; ++k) {
        const auto& edges = point_edges[k];
        const Eigen::Vector3d bpk(s.bp[3 * k], s.bp[3 * k + 1], s.bp[3 * k + 2]);
        const Eigen::Map<const Eigen::Matrix3d> Vi(&Vinv[9 * k]);
        for (int e : edges) {
            const Eigen::Map<const Eigen::Matrix<double, 9, 3, Eigen::RowMajor>> We(
                &s.W[27 * e]);
            const Eigen::Matrix<double, 9, 3> Te = We * Vi;
            const int ce = s.obs_camera[e];
            rhsref.segment(9 * ce, 9) -= Te * bpk;
            for (int f : edges) {
                const int cf = s.obs_camera[f];
                if (cf > ce) continue;
                const Eigen::Map<const Eigen::Matrix<double, 9, 3, Eigen::RowMajor>> Wf(
                    &s.W[27 * f]);
                Sref.block(9 * ce, 9 * cf, 9, 9) -= Te * Wf.transpose();
            }
        }
    }
    for (int c = 0; c < s.C; ++c)
        for (int i = 0; i < 9; ++i) {
            const double d = s.U[81 * c + i * 9 + i];
            for (int j = 0; j <= i; ++j)
                Sref(9 * c + i, 9 * c + j) +=
                    s.U[81 * c + i * 9 + j] +
                    (i == j ? lambda * (d > 0.0 ? d : 1e-12) : 0.0);
        }
}

}  // namespace

int main() {
    // (a) structure: point k seen by cameras {k, k+1} gives a chain graph.
    {
        const int C = 7;
        std::vector<int> oc, op;
        for (int c = 0; c + 1 < C; ++c) {
            oc.push_back(c);
            op.push_back(c);
            oc.push_back(c + 1);
            op.push_back(c);
        }
        gba::SparseSchur schur(C, C - 1, oc.data(), op.data(),
                               static_cast<int>(oc.size()));
        check(schur.num_blocks() == 2 * C - 1, "(a) chain graph: exactly 2C-1 blocks");
    }

    // (b) through (e) on a random-incidence problem.
    const double lambda = 1e-2;
    SyntheticNormal s = random_incidence(13, 211, 123);
    gba::SparseSchur schur(s.C, s.P, s.obs_camera.data(), s.obs_point.data(), s.E);

    std::vector<double> Vinv;
    Eigen::MatrixXd Sref;
    Eigen::VectorXd rhsref;
    reference(s, lambda, Vinv, Sref, rhsref);

    schur.assemble(s.U.data(), Vinv.data(), s.W.data(), s.bc.data(), s.bp.data(),
                   lambda);
    const int dim = 9 * s.C;
    std::vector<double> dense(static_cast<size_t>(dim) * dim);
    schur.to_dense(dense.data());
    // to_dense is full-symmetric; the reference fills the lower triangle
    // (the dense LLT path's convention), so symmetrize it for comparison.
    const Eigen::MatrixXd Ssym = Sref.selfadjointView<Eigen::Lower>();
    double max_err = 0.0;
    for (size_t i = 0; i < dense.size(); ++i)
        max_err = std::max(max_err, std::abs(dense[i] - Ssym.data()[i]));
    check(max_err < 1e-9,
          "(b) assembly matches the dense reference (max abs " + std::to_string(max_err) +
              ")");
    double rhs_err = 0.0;
    for (int i = 0; i < dim; ++i)
        rhs_err = std::max(rhs_err, std::abs(schur.rhs()[i] - rhsref[i]));
    check(rhs_err < 1e-9,
          "(b) rhs matches the dense reference (max abs " + std::to_string(rhs_err) + ")");

    std::vector<double> dc(dim);
    check(schur.solve(dc.data()), "(c) solve reports SPD");
    const Eigen::VectorXd dcref = Sref.llt().solve(rhsref);
    double dc_err = 0.0;
    for (int i = 0; i < dim; ++i) dc_err = std::max(dc_err, std::abs(dc[i] - dcref[i]));
    const double dc_scale = std::max(1.0, dcref.cwiseAbs().maxCoeff());
    check(dc_err / dc_scale < 1e-9,
          "(c) solve matches the dense LLT (rel " + std::to_string(dc_err / dc_scale) +
              ")");

    // (d) repeat assembly: same schedule, same worker partition, bitwise.
    schur.assemble(s.U.data(), Vinv.data(), s.W.data(), s.bc.data(), s.bp.data(),
                   lambda);
    std::vector<double> dense2(static_cast<size_t>(dim) * dim);
    schur.to_dense(dense2.data());
    check(dense == dense2, "(d) repeat assembly is bitwise identical");

    // (e) non-SPD contract: negative diagonal pivots must fail the solve.
    {
        double* vals = schur.values();
        std::fill(vals, vals + static_cast<size_t>(schur.num_blocks()) * 81, 0.0);
        for (int c = 0; c < s.C; ++c) {
            double* blk = vals + static_cast<size_t>(schur.diag_block(c)) * 81;
            for (int i = 0; i < 9; ++i) blk[i * 9 + i] = -1.0;
        }
        check(!schur.solve(dc.data()),
              "(e) indefinite system rejected (caller escalates lambda)");
    }

    // (e2) the engine recovers after a failed factorization: re-assemble
    // and the next solve succeeds and matches (the LM escalation loop
    // depends on it).
    schur.assemble(s.U.data(), Vinv.data(), s.W.data(), s.bc.data(), s.bp.data(),
                   lambda);
    check(schur.solve(dc.data()), "(e2) solve recovers after a failed factorization");
    double dc_err2 = 0.0;
    for (int i = 0; i < dim; ++i) dc_err2 = std::max(dc_err2, std::abs(dc[i] - dcref[i]));
    check(dc_err2 / dc_scale < 1e-9,
          "(e2) recovered solve matches the dense LLT (rel " +
              std::to_string(dc_err2 / dc_scale) + ")");

    // (f) isolated camera: present in the structure, damped, zero step.
    {
        SyntheticNormal iso = make_synthetic(4, 2, {0, 1, 1, 3}, {0, 0, 1, 1}, 7);
        gba::SparseSchur schur_iso(iso.C, iso.P, iso.obs_camera.data(),
                                   iso.obs_point.data(), iso.E);
        check(schur_iso.num_blocks() == 6,
              "(f) isolated camera keeps its diagonal block (4 diag + 2 off-diag)");
        std::vector<double> Vinv_iso;
        Eigen::MatrixXd Sref_iso;
        Eigen::VectorXd rhsref_iso;
        reference(iso, lambda, Vinv_iso, Sref_iso, rhsref_iso);
        schur_iso.assemble(iso.U.data(), Vinv_iso.data(), iso.W.data(), iso.bc.data(),
                           iso.bp.data(), lambda);
        std::vector<double> dc_iso(9 * iso.C);
        check(schur_iso.solve(dc_iso.data()), "(f) damped system with isolated camera solves");
        double iso_step = 0.0;
        for (int i = 0; i < 9; ++i) iso_step = std::max(iso_step, std::abs(dc_iso[18 + i]));
        check(iso_step < 1e-30, "(f) isolated camera's step is zero");
    }

    if (failures > 0) {
        std::fprintf(stderr, "%d gate(s) FAILED\n", failures);
        return 1;
    }
    std::printf("PASS\n");
    return 0;
}
