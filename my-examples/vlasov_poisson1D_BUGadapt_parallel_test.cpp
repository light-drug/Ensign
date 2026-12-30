#include <lr/lr.hpp>
#include <generic/matrix.hpp>
#include <mesh/mesh.hpp>
#include <generic/storage.hpp>
#include <lr/coefficients.hpp>
#include <generic/kernels.hpp>
#include <generic/timer.hpp>
#include <generic/fft.hpp>
#include <generic/netcdf.hpp>
#include <generic/kernels.hpp>
#include <generic/timer.hpp>

#include <generic/optparser.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <string>
#include <stdexcept>

bool CPU;

template<size_t d> using mind = array<Index,d>;
template<size_t d> using mfp  = array<double,d>; 
using mat  = Ensign::multi_array<double,2>;
using vec  = Ensign::multi_array<double,1>;
using cmat = Ensign::multi_array<complex<double>,2>;
using cvec = Ensign::multi_array<complex<double>,1>;

using Ensign::componentwise_vec_omp;
using Ensign::componentwise_mat_omp;

struct coeff_C {
coeff_C(stloc sl, Ensign::mesh<1> _mesh) :
        mesh(_mesh)
{
  weights_plus.resize({mesh.dvv_mult});
  weights_neg.resize({mesh.dvv_mult});
  dV_neg_wind.resize({mesh.dvv_mult, mesh.r});
  dV_plus_wind.resize({mesh.dvv_mult, mesh.r});

  // Initialize we
  vec v({mesh.dvv_mult}, sl);
  componentwise_vec_omp(mesh.N_vv, [this, &v](Index idx, mind<1> i) {
    v(idx) = mesh.v(0, i[0]);
  });

  #ifdef __OPENMP__
  #pragma omp parallel for
  #endif
  for(Index j = 0; j < mesh.dvv_mult; j++) {
    weights_plus(j) = (v(j) > 0) ? v(j) * mesh.h_vv[0] : 0;
    weights_neg(j) = (v(j) <= 0) ? v(j) * mesh.h_vv[0] : 0;
  };
};

void operator()(mat& V, mat& C1_plus_wind, mat& C1_neg_wind,
               mat& C2_plus_wind, mat& C2_neg_wind, 
               const Ensign::Matrix::blas_ops& blas) {
  
  // compute dV
  componentwise_mat_omp(
    mesh.N_vv,
    mesh.r,
    [this, &V](Index idx, mind<1> i, Index ri) {
      const Index n = mesh.dvv_mult;
      const double hv = mesh.h_vv[0];

      // 网格外的虚拟点取 0
      const double center = V(idx, ri);
      const double left  = (idx > 0)     ? V(idx - 1, ri) : 0.0;
      const double right = (idx + 1 < n) ? V(idx + 1, ri) : 0.0;

      dV_plus_wind(idx, ri) = (center - left) / hv;
      dV_neg_wind(idx, ri)  = (right - center) / hv;
  }); 

  project(V, V, C1_plus_wind, C1_neg_wind, C2_plus_wind, C2_neg_wind, blas);
};

// For (3.13) test the same differences against the new basis columns.
void project(const mat& V_test, const mat& V,
             mat& C1_plus_wind, mat& C1_neg_wind,
             mat& C2_plus_wind, mat& C2_neg_wind,
             const Ensign::Matrix::blas_ops& blas) const {
  coeff(V_test, V, weights_plus, C1_plus_wind, blas);
  coeff(V_test, V, weights_neg, C1_neg_wind, blas);
  coeff(V_test, dV_plus_wind, mesh.h_vv[0], C2_plus_wind, blas);
  coeff(V_test, dV_neg_wind, mesh.h_vv[0], C2_neg_wind, blas);
}

void update_info(Index nr){
  mesh.update_rank(nr);
  dV_plus_wind.resize({mesh.dvv_mult, nr});
  dV_neg_wind.resize({mesh.dvv_mult, nr});
}

private:

  Ensign::mesh<1> mesh;
  vec weights_plus;
  vec weights_neg;
  mat dV_plus_wind;
  mat dV_neg_wind;

};

struct coeff_D {
coeff_D(stloc sl, Ensign::mesh<1> _mesh) :
        mesh(_mesh)
{
  weights_plus.resize({mesh.dxx_mult});
  weights_neg.resize({mesh.dxx_mult});
  dX_neg_wind.resize({mesh.dxx_mult, mesh.r});
  dX_plus_wind.resize({mesh.dxx_mult, mesh.r});
};

void operator()(mat& X, const vec& E, 
                mat& D1_plus_wind, mat& D1_neg_wind, 
                mat& D2_plus_wind, mat& D2_neg_wind, 
                const Ensign::Matrix::blas_ops& blas) {
  // Initialize we
  vec x({mesh.dxx_mult});
  componentwise_vec_omp(mesh.N_xx, [this, &x](Index idx, mind<1> i) {
    x(idx) = mesh.x(0, i[0]);
  });

  #ifdef __OPENMP__
  #pragma omp parallel for
  #endif
  for(Index j = 0; j < mesh.dxx_mult; j++) {
    weights_plus(j) = (E(j) > 0) ? E(j) * mesh.h_xx[0] : 0;
    weights_neg(j) = (E(j) <= 0)? E(j) * mesh.h_xx[0] : 0;
  };

  // compute dX
  componentwise_mat_omp(
    mesh.N_xx,
    mesh.r,
    [this, &X](Index idx, mind<1> i, Index ri) {
      const Index n = mesh.dxx_mult;
      const double hx = mesh.h_xx[0];

      // X 取周期边界条件
      const double center = X(idx, ri);
      const double left  = (idx > 0)     ? X(idx - 1, ri) : X(n-1, ri);
      const double right = (idx + 1 < n) ? X(idx + 1, ri) : X(0, ri);

      dX_plus_wind(idx, ri) = (center - left) / hx;
      dX_neg_wind(idx, ri)  = (right - center) / hx;
  }); 

  project(X, X, D1_plus_wind, D1_neg_wind, D2_plus_wind, D2_neg_wind, blas);
};

// For (3.13) test the same differences against the new basis columns.
void project(const mat& X_test, const mat& X,
             mat& D1_plus_wind, mat& D1_neg_wind,
             mat& D2_plus_wind, mat& D2_neg_wind,
             const Ensign::Matrix::blas_ops& blas) const {
  coeff(X_test, X, weights_plus, D1_plus_wind, blas);
  coeff(X_test, X, weights_neg, D1_neg_wind, blas);
  coeff(X_test, dX_plus_wind, mesh.h_xx[0], D2_plus_wind, blas);
  coeff(X_test, dX_neg_wind, mesh.h_xx[0], D2_neg_wind, blas);
}

void update_info(Index nr){
  mesh.update_rank(nr);
  dX_neg_wind.resize({mesh.dxx_mult, nr});
  dX_plus_wind.resize({mesh.dxx_mult, nr});
}

private:

  Ensign::mesh<1> mesh;
  vec weights_plus;
  vec weights_neg;
  mat dX_plus_wind;
  mat dX_neg_wind;

};

struct electric_field {
electric_field(stloc sl, Ensign::mesh<1> _mesh)
  : mesh(_mesh), solver(mesh.dxx_mult), int_V({mesh.r}), phi({mesh.dxx_mult}) {
  const Index n = mesh.dxx_mult;
  const double hx = mesh.h_xx[0];
  const double inv_hx2 = 1.0 / (hx * hx);
  for (Index i = 0; i < n; ++i) {
    for (Index j = 0; j < n; ++j)
      solver.A(i, j) = 0.0;
    // -phi_xx with periodic neighbors. Use += because they coincide for n <= 2.
    solver.A(i, i) += 2.0 * inv_hx2;
    solver.A(i, (i + n - 1) % n) -= inv_hx2;
    solver.A(i, (i + 1) % n) -= inv_hx2;
  }
  // Add the discrete zero-integral constraint to the middle equation.
  for (Index j = 0; j < n; ++j)
    solver.A(n / 2, j) += 1.0 / hx;
  solver.lu();
}

void operator()(const mat& K, const mat& V, vec& E, const Ensign::Matrix::blas_ops& blas) {
  // -phi_xx = 1 - integral f dv, E = -phi_x.
  integrate(V, -mesh.h_vv[0], int_V, blas);
  blas.matvec(K, int_V, phi);
  phi += 1.0;

  // The periodic Poisson equation requires a zero-mean right-hand side.
  double mean = 0.0;
  const Index n = mesh.dxx_mult;
  for (Index i = 0; i < n; ++i)
    mean += phi(i);
  mean /= static_cast<double>(n);
  for (Index i = 0; i < n; ++i)
    phi(i) -= mean;

  solver.solve(phi);
  const double inv_2hx = 0.5 / mesh.h_xx[0];
  for (Index i = 0; i < n; ++i)
    E(i) = -(phi((i + 1) % n) - phi((i + n - 1) % n)) * inv_2hx;
}

void update_info(Index nr){
  mesh.update_rank(nr);
  int_V.resize({mesh.r});
};

private:
  Ensign::mesh<1> mesh;
  Ensign::Matrix::lu_solver<double> solver;
  vec int_V, phi;
};

double setdt(const Ensign::mesh<1>& mesh,
            const double& cfl,
            const vec& E)
{
  const double& hx = mesh.h_xx[0];
  const double& hv = mesh.h_vv[0];
  // Bound the transport speed by the velocity-domain endpoints.
  const double vmax = std::max(std::abs(mesh.lim_vv[0]), std::abs(mesh.lim_vv[1]));
  double emax = 0.0;
  for (Index i = 0; i < mesh.dxx_mult; ++i) {
    emax = std::max(emax, std::abs(E(i)));
  }

  // Combined CFL condition: dt * (|v|max / hx + |E|max / hv) <= cfl.
  const double rate = vmax / hx + emax / hv;
  return rate > 0.0 ? cfl / rate : std::numeric_limits<double>::infinity();
};

struct KSL_K_step {
KSL_K_step(stloc _sl, Ensign::mesh<1> _mesh, const Ensign::Matrix::blas_ops* _blas)
  : mesh(_mesh), blas(_blas),
    dK_plus_wind({mesh.dxx_mult, mesh.r}),
    dK_neg_wind({mesh.dxx_mult, mesh.r}),
    transport_neg({mesh.dxx_mult, mesh.r}), rhs({mesh.dxx_mult, mesh.r}) {
}

void operator()(double dt, mat& K, const vec& E, 
                const mat& C1_plus_wind, const mat& C1_neg_wind,
                const mat& C2_plus_wind, const mat& C2_neg_wind) {
  // Split the velocity integral before projection: v > 0 uses the
  // backward difference, and v <= 0 uses the forward difference.
  const double inv_hx = 1.0 / mesh.h_xx[0];
  componentwise_mat_omp(mesh.N_xx, mesh.r,
    [this, &K, inv_hx](Index i, mind<1>, Index j) {
      const Index left = (i + mesh.dxx_mult - 1) % mesh.dxx_mult;
      const Index right = (i + 1) % mesh.dxx_mult;
      dK_plus_wind(i, j) = (K(i, j) - K(left, j)) * inv_hx;
      dK_neg_wind(i, j) = (K(right, j) - K(i, j)) * inv_hx;
    });
  // K * C^T
  blas->matmul_transb(dK_plus_wind, C1_plus_wind, rhs);
  blas->matmul_transb(dK_neg_wind, C1_neg_wind, transport_neg);
  // componentwise_mat_omp(mesh.N_xx, mesh.r,
  //   [this](Index i, mind<1>, Index j) {
  //     rhs(i, j) = - rhs(i, j) - transport_neg(i, j);
  //   });
  rhs = rhs * (-1.e0) - transport_neg;

  // f_t + v f_x - E f_v = 0, so velocity advection has speed -E.
  // Positive E uses the forward derivative; negative E uses the backward one.
  componentwise_mat_omp(mesh.N_xx, mesh.r,
    [this, &K, &E, &C2_plus_wind, &C2_neg_wind](Index i, mind<1>, Index j) {
      const mat& C2 = E(i) >= 0.0 ? C2_neg_wind : C2_plus_wind;
      double source = 0.0;
      for (Index k = 0; k < mesh.r; ++k)
        source += K(i, k) * C2(j, k);
      rhs(i, j) += E(i) * source;
    });

  // Keep K unchanged until the complete right-hand side has been assembled.
  // componentwise_mat_omp(mesh.N_xx, mesh.r,
  //   [this, &K, dt](Index i, mind<1>, Index j) {
  //     K(i, j) += dt * rhs(i, j);
  //   });
  K += rhs * dt;
}

void update_info(Index nr) {
  mesh.update_rank(nr);
  dK_plus_wind.resize({mesh.dxx_mult, mesh.r});
  dK_neg_wind.resize({mesh.dxx_mult, mesh.r});
  transport_neg.resize({mesh.dxx_mult, mesh.r});
  rhs.resize({mesh.dxx_mult, mesh.r});
}

private:
  Ensign::mesh<1> mesh;
  const Ensign::Matrix::blas_ops* blas;
  mat dK_plus_wind, dK_neg_wind, transport_neg, rhs;
};

struct KSL_S_step {
KSL_S_step(stloc _sl, Ensign::mesh<1> _mesh, const Ensign::Matrix::blas_ops* _blas)
  : mesh(_mesh), blas(_blas),
    transport_v_plus({mesh.r, mesh.r}), 
    transport_v_neg({mesh.r, mesh.r}), 
    transport_E_plus({mesh.r, mesh.r}), 
    transport_E_neg({mesh.r, mesh.r}), 
    rhs({mesh.r, mesh.r}) {
}

void operator()(double dt, mat& S, const vec& E, 
                const mat& C1_plus_wind, const mat& C1_neg_wind,
                const mat& C2_plus_wind, const mat& C2_neg_wind,
                const mat& D1_plus_wind, const mat& D1_neg_wind,
                const mat& D2_plus_wind, const mat& D2_neg_wind) {    
  // The S substep is minus the projection of the Vlasov right-hand side.
  // D2+/- use backward/forward x differences and C1+/- contain v > 0 / v <= 0.
  auto product = [this, &S](const mat& D, const mat& C, mat& out) {
    // D * S * C^T
    blas->matmul_transb(S, C, rhs);
    blas->matmul(D, rhs, out);
  };
  product(D2_plus_wind, C1_plus_wind, transport_v_plus);
  product(D2_neg_wind, C1_neg_wind, transport_v_neg);
  // Velocity advection speed is -E: E > 0 uses forward v differences.
  product(D1_plus_wind, C2_neg_wind, transport_E_plus);
  product(D1_neg_wind, C2_plus_wind, transport_E_neg);

  S -= (transport_v_plus + transport_v_neg - transport_E_plus - transport_E_neg) * dt;
}

void update_info(Index nr){
  mesh.update_rank(nr);
  transport_v_plus.resize({mesh.r, mesh.r});
  transport_v_neg.resize({mesh.r, mesh.r});
  transport_E_plus.resize({mesh.r, mesh.r});
  transport_E_neg.resize({mesh.r, mesh.r});
  rhs.resize({mesh.r, mesh.r});
};

private:
  Ensign::mesh<1> mesh;
  const Ensign::Matrix::blas_ops* blas;
  mat transport_v_plus, transport_v_neg;
  mat transport_E_plus, transport_E_neg;
  mat rhs;
};

struct KSL_L_step {
KSL_L_step(stloc _sl, Ensign::mesh<1> _mesh, const Ensign::Matrix::blas_ops* _blas)
  : mesh(_mesh), blas(_blas),
    dL_plus_wind({mesh.dvv_mult, mesh.r}),
    dL_neg_wind({mesh.dvv_mult, mesh.r}),
    transport_neg({mesh.dvv_mult, mesh.r}), 
    rhs({mesh.dvv_mult, mesh.r}) {
}

void operator()(double dt, mat& L, 
                const mat& D1_plus_wind, const mat& D1_neg_wind,
                const mat& D2_plus_wind, const mat& D2_neg_wind) {
  // Split the velocity integral before projection: v > 0 uses the
  // backward difference, and v <= 0 uses the forward difference.
  const double inv_hv = 1.0 / mesh.h_vv[0];
  const Index n = mesh.dvv_mult;
  componentwise_mat_omp(mesh.N_vv, mesh.r,
    [this, &L, &n ,&inv_hv](Index i, mind<1>, Index j) {
      const double center = L(i, j);
      const double left  = (i > 0)     ? L(i - 1, j) : 0.0;
      const double right = (i + 1 < n) ? L(i + 1, j) : 0.0;

      dL_plus_wind(i, j) = (center - left) * inv_hv;
      dL_neg_wind(i, j) = (right - center) * inv_hv;
    });
  // L * D1^T
  blas->matmul_transb(dL_plus_wind, D1_neg_wind, rhs);
  blas->matmul_transb(dL_neg_wind, D1_plus_wind, transport_neg);
  rhs += transport_neg;

  // f_t + v f_x - E f_v = 0, so velocity advection has speed -E.
  // Positive E uses the forward derivative; negative E uses the backward one.
  componentwise_mat_omp(mesh.N_vv, mesh.r,
    [this, &L, &D2_plus_wind, &D2_neg_wind](Index i, mind<1>, Index j) {
      double v = mesh.v(0, i);
      const mat& D2 = mesh.v(0, i) >= 0.0 ? D2_plus_wind : D2_neg_wind;
      double source = 0.0;
      for (Index k = 0; k < mesh.r; ++k)
        source += L(i, k) * D2(j, k);
      rhs(i, j) -= v * source;
    });

  // Keep L unchanged until the complete right-hand side has been assembled.
  L += rhs * dt;
}

void update_info(Index nr) {
  mesh.update_rank(nr);
  dL_plus_wind.resize({mesh.dvv_mult, mesh.r});
  dL_neg_wind.resize({mesh.dvv_mult, mesh.r});
  transport_neg.resize({mesh.dvv_mult, mesh.r});
  rhs.resize({mesh.dvv_mult, mesh.r});
};

private:
  Ensign::mesh<1> mesh;
  const Ensign::Matrix::blas_ops* blas;
  mat dL_plus_wind, dL_neg_wind, transport_neg, rhs;
};

// Keep the old basis unchanged. Reorthogonalize the new columns twice and
// pad rank-deficient extensions with zeros, as required in (3.1)-(3.2).
void extend_basis(const mat& basis, const mat& candidate, double weight, mat& extra) {
  const Index n = basis.shape()[0], r = basis.shape()[1];
  const double cutoff = std::numeric_limits<double>::epsilon() * std::max(n, 2*r)
                      * cblas_dnrm2(candidate.num_elements(), candidate.data(), 1);
  Index added = 0;
  for(Index j = 0; j < r; ++j) {
    double* q = extra.extract({added});
    std::copy_n(candidate.extract({j}), n, q);
    for(int pass = 0; pass < 2; ++pass) {
      for(Index k = 0; k < r + added; ++k) {
        const double* p = k < r ? basis.extract({k}) : extra.extract({k-r});
        const double projection = weight * cblas_ddot(n, p, 1, q, 1);
        cblas_daxpy(n, -projection, p, 1, q, 1);
      }
    }
    const double norm = cblas_dnrm2(n, q, 1);
    if(norm > cutoff) {
      cblas_dscal(n, 1.0 / (std::sqrt(weight) * norm), q, 1);
      ++added;
    }
  }
  std::fill(extra.data() + n*added, extra.end(), 0.0);
}

/*
nohup ./vlasov_poisson1D_BUGadapt_parallel_test -nx 500 -nv 500 \
  -plot 1 -cfl 0.4e0 -delta 0.5e0 -problem "LandauDamping" \
  -omp_threads 50 -Tstop 50 -snapshots 50 -output 1 \
  -r_init 10 -r_max 80 -truncate_tol 1.e-4 \
  > /export/home/panliang/Ensign_PL/Ensign/build/my-examples/result/vlasov_poisson1D_BUGadapt_parallel_test/run_strong.log \
  2>&1 &

 nohup ./vlasov_poisson1D_BUGadapt_parallel_test -nx 500 -nv 500 \
  -plot 1 -cfl 0.4e0 -delta 0.01e0 -problem "LandauDamping" \
  -omp_threads 50 -Tstop 50 -snapshots 50 -output 1 \
  -r_init 10 -r_max 80 -truncate_tol 1.e-4 \
  > /export/home/panliang/Ensign_PL/Ensign/build/my-examples/result/vlasov_poisson1D_BUGadapt_parallel_test/run_weak.log \
  2>&1 & 

nohup ./vlasov_poisson1D_BUGadapt_parallel_test -nx 500 -nv 500 \
  -plot 1 -cfl 0.4e0 -delta 0.05e0 -problem "TwoStream"\
  -omp_threads 50 -Tstop 40 -snapshots 50 -output 1 \
  -r_init 10 -r_max 80 -truncate_tol 1.e-4 \
  > /export/home/panliang/Ensign_PL/Ensign/build/my-examples/result/vlasov_poisson1D_BUGadapt_parallel_test/run_two.log \
  2>&1 &

*/

int main(int argc, char** argv) {
  std::string OutputDir = "result/vlasov_poisson1D_BUGadapt_parallel_test";
  std::filesystem::create_directories(OutputDir);
  constexpr int dim = 1;
  constexpr int dim2 = 2 * dim;
  std::string device = "CPU";
  std::string problem = "LandauDamping";
  double cfl = 0.8e0;
  double x1 = 0.e0;
  double x2 = 4.e0 * M_PI;
  double v1 = -6.e0;
  double v2 = 6.e0;
  double delta = 0.05e0;
  int rank_init = 10;
  int rank_max = 60;
  int nx = 100;
  int nv = 100;
  int omp_threads = 5;
  double Tstop = 0.0;
  int snapshots = 2;
  int plot = 0;
  int output_gap = 10;
  int timing = 1;
  double truncate_tol = 1.e-8;
  double reject_c = 10.0;

  Ensign::OptionsParser options(argc, argv);
  options.AddOption(&device, "-device", "--device", "Simulation device only by <CPU> now");
  options.AddOption(&problem, "-problem", "--problem", "Initial condition (LandauDamping or TwoStream)");  options.AddOption(&cfl, "-cfl", "--cfl", "CFL condition numbers");
  options.AddOption(&delta, "-delta", "--delta", "delta for the initial distribution function");
  options.AddOption(&rank_init, "-r_init", "--rank_init", "Simulation rank initialization");
  options.AddOption(&rank_max, "-r_max", "--rank_max", "Simulation rank");
  options.AddOption(&nx, "-nx", "--nx", "Grid point counts in space as a quoted list");
  options.AddOption(&nv, "-nv", "--nv", "Grid point counts in velocity as a quoted list");
  options.AddOption(&omp_threads, "-omp_threads", "--omp_threads",
                    "OpenMP threads (-1 uses half the available processors)");
  options.AddOption(&Tstop, "-Tstop", "--Tstop", "Final simulation time");
  options.AddOption(&snapshots, "-snapshots", "--snapshots", "Number of equal subintervals in [0, Tstop]");
  options.AddOption(&plot, "-plot", "--plot", "whether to plot (>0 means plot while Tplot)");
  options.AddOption(&output_gap, "-output", "--outputgap", "Output interval in time steps.");
  options.AddOption(&timing, "-timing", "--timing", "Whether timing during each step.");
  options.AddOption(&truncate_tol, "-truncate_tol", "--truncate_tol", "Truncation tolerance for adaptive rank.");
  options.AddOption(&reject_c, "-reject_c", "--reject_c", "Step rejection factor in dt * eta > reject_c * truncate_tol.");
  options.ParseCheck();

  const Index rank_limit = std::min({rank_max/2, nx, nv});
  if (rank_init < 1 || rank_init > rank_limit) {
    std::cerr << "Require 1 <= r_init <= min(r_max/2, nx, nv)." << std::endl;
    return 1;
  }

  const Index last_snapshot = Tstop == 0.0 ? 0 : snapshots;
  vec Tplot({last_snapshot + 1});
  Tplot(0) = 0.0;
  for (Index i = 1; i <= last_snapshot; ++i) {
    Tplot(i) = Tstop * (static_cast<double>(i) / snapshots);
    if (Tplot(i) <= Tplot(i - 1)) {
      std::cerr << "Tstop and snapshots produce duplicate output times at double precision." << std::endl;
      return 1;
    }
  }
  const bool use_precise_snapshot_time = Tstop > 0.0 && Tstop / snapshots < 1.e-6;

  #ifdef __OPENMP__
  int num_threads = omp_threads;
  if(num_threads == -1)
    num_threads = omp_get_num_procs()/2;
  omp_set_num_threads(num_threads);
  #pragma omp parallel
  {
    if(omp_get_thread_num()==0){
      cout << "Number of threads: " << omp_get_num_threads() << endl;
    }
  }
  #endif

  if(timing > 0) { Ensign::gt::start("Total time"); };
  if(timing > 0) { Ensign::gt::start("Initialization"); };

  Ensign::Matrix::blas_ops blas(!CPU);

  mind<dim> N_xx = {nx};
  mind<dim> N_vv = {nv};  
  mfp<dim2> lim_xx = {x1, x2}; // Limits for box [x1,x2] {x1,x2}
  mfp<dim2> lim_vv = {v1, v2}; // Limits for box [v1,v2] {v1,v2}
  Index r_init = rank_init;
  Index r_max = rank_max;
  std::cout << "r_init = " << r_init << std::endl;
  Ensign::mesh<dim> mesh(r_init, r_max, N_xx, N_vv, lim_xx, lim_vv);

  vec fx({mesh.dxx_mult});
  vec fv({mesh.dvv_mult});
  std::string prefix;
  if (problem == "LandauDamping") {

    componentwise_vec_omp(mesh.N_xx, [&fx, &mesh, &delta](Index idx, mind<dim> i) {
      double kappa1 = 0.5;
      mfp<dim> x  = mesh.x(i);
      fx(idx) = 1.0 + delta * std::cos(kappa1*x[0]);
    });
    
    componentwise_vec_omp(mesh.N_vv, [&fv, &mesh](Index idx, mind<dim> i) {
      mfp<dim> v  = mesh.v(i);
      fv(idx) = (1.0/(sqrt(pow(2*M_PI, dim)))) * exp(-(std::pow(v[0], 2)) / 2.0);
    });
    prefix = "LandauDamping_";

  } else if (problem == "TwoStream") {

    componentwise_vec_omp(mesh.N_xx, [&fx, &mesh, &delta](Index idx, mind<dim> i) {
      double kappa1 = 0.5;
      mfp<dim> x  = mesh.x(i);
      fx(idx) = 1.0 + delta * std::cos(kappa1*x[0]);
    });
    
    componentwise_vec_omp(mesh.N_vv, [&fv, &mesh](Index idx, mind<dim> i) {
      mfp<dim> v  = mesh.v(i);
      fv(idx) = (1.0/(sqrt(pow(2*M_PI, dim)))) * std::pow(v[0],2) * exp(-(std::pow(v[0], 2)) / 2.0);
    });
    prefix = "TwoStream_";

  } else {
    cout << "ERROR: problem " << problem << " not found." << endl;
    exit(1);
  };

  std::vector<const double*> X0, V0;
  X0.push_back(fx.begin());
  V0.push_back(fv.begin());

  stloc sl = (device == "CPU") ? stloc::host : stloc::device;
  std::function<double(double*,double*)> ip_xx = 
    Ensign::inner_product_from_const_weight(mesh.h_xx[0], mesh.dxx_mult);
  std::function<double(double*,double*)> ip_vv = 
    Ensign::inner_product_from_const_weight(mesh.h_vv[0], mesh.dvv_mult);
  Ensign::lr2<double> low_rank_solver(mesh.r, mesh.r_max/2,
                          {mesh.dxx_mult,mesh.dvv_mult}, sl);
  Ensign::initialize(low_rank_solver, X0, V0, ip_xx, ip_vv, blas);


  // C1, C2 compute preparation
  coeff_C compute_C(sl, mesh);
  mat C1_plus_wind, C1_neg_wind;
  mat C2_plus_wind, C2_neg_wind;
  C1_plus_wind.resize({mesh.r, mesh.r});
  C1_neg_wind.resize({mesh.r, mesh.r});
  C2_plus_wind.resize({mesh.r, mesh.r});
  C2_neg_wind.resize({mesh.r, mesh.r});

  // E compute preparation
  vec E({mesh.dxx_mult});
  electric_field compute_E(sl, mesh);
  
  // D1(E), D2 preparation
  coeff_D compute_D(sl, mesh);
  mat D1_plus_wind, D1_neg_wind;
  mat D2_plus_wind, D2_neg_wind;
  D1_plus_wind.resize({mesh.r, mesh.r});
  D1_neg_wind.resize({mesh.r, mesh.r});
  D2_plus_wind.resize({mesh.r, mesh.r});
  D2_neg_wind.resize({mesh.r, mesh.r});

  // needed for error control of adaptive rank
  mat UUs({2*mesh.r,2*mesh.r}, sl);
  mat VVs({2*mesh.r,2*mesh.r}, sl);
  vec sigma({2*mesh.r}, sl);
  
  KSL_K_step K_step(sl, mesh, &blas);
  KSL_S_step S_step(sl, mesh, &blas);
  KSL_L_step L_step(sl, mesh, &blas);

  mat K_temp({mesh.dxx_mult, mesh.r_max}, {mesh.dxx_mult, mesh.r}, sl);
  mat L_temp({mesh.dvv_mult, mesh.r_max}, {mesh.dvv_mult, mesh.r}, sl);
  mat Stmp({mesh.r, mesh.r}, sl);
  mat Xtilde({mesh.dxx_mult, mesh.r}, sl);
  mat Vtilde({mesh.dvv_mult, mesh.r}, sl);
  mat Mhat({mesh.r, mesh.r}, sl);
  mat Nhat({mesh.r, mesh.r}, sl);
  mat Shat({2*mesh.r, 2*mesh.r}, sl);

  double trun = 0.e0;
  double dt = 0.e0;
  int step_count = 0;
  std::vector<double> E_energy_history;
  std::vector<double> T_history;
  std::vector<Index> rank_history;
  double E_energy = 0.e0;
  Index newr = r_init;
  Index oldr;
  bool retry = false;

  if(timing > 0) { Ensign::gt::stop("Initialization"); };

  if(timing > 0) { Ensign::gt::start("Simulation"); };
  for (Index idx = 0; idx < Tplot.shape()[0]; ++idx)
  {
    const double tstop = Tplot(idx);
    while (trun < tstop)
    {
      if(timing > 0) { Ensign::gt::start("Time integration"); };

      const double remaining = tstop - trun;
      blas.matmul(low_rank_solver.X, low_rank_solver.S, K_temp);
      if (!retry) {
        rank_history.push_back(mesh.r);
        // A rejected step keeps the old field, time and time step.
        compute_E(K_temp, low_rank_solver.V, E, blas);
        #ifdef __OPENMP__
        #pragma omp parallel for reduction(+:E_energy)
        #endif
        for(Index i = 0; i < mesh.dxx_mult; i++){
          E_energy += 0.5e0 * (pow(E(i),2)) * mesh.h_xx[0];
        };
        E_energy_history.push_back(E_energy);
        T_history.push_back(trun);
        E_energy = 0.e0;

        // setdt based on CFL condition number
        dt = std::min(setdt(mesh, cfl, E), remaining);
      }

      if(timing > 0) { Ensign::gt::start("Parallel K/L/S step"); };
      // Parallel BUG (3.1)-(3.3): all three steps use X^n, S^n, V^n.
      compute_C(low_rank_solver.V, C1_plus_wind, C1_neg_wind,
                C2_plus_wind, C2_neg_wind, blas);
      compute_D(low_rank_solver.X, E, D1_plus_wind, D1_neg_wind,
                D2_plus_wind, D2_neg_wind, blas);

      #ifdef __OPENMP__
      #pragma omp parallel sections num_threads(std::min(3, omp_get_max_threads()))
      #endif
      {
        #ifdef __OPENMP__
        #pragma omp section
        #endif
        {
          K_step(dt, K_temp, E,
                 C1_plus_wind, C1_neg_wind,
                 C2_plus_wind, C2_neg_wind);
          extend_basis(low_rank_solver.X, K_temp, mesh.h_xx[0], Xtilde);
          Ensign::coeff(Xtilde, K_temp, mesh.h_xx[0], Mhat, blas);
          K_temp.update_shape({mesh.dxx_mult, 2*mesh.r});
          std::copy(low_rank_solver.X.begin(), low_rank_solver.X.end(), K_temp.begin());
          std::copy(Xtilde.begin(), Xtilde.end(), K_temp.data() + Xtilde.num_elements());
        }

        #ifdef __OPENMP__
        #pragma omp section
        #endif
        {
          blas.matmul_transb(low_rank_solver.V, low_rank_solver.S, L_temp);
          L_step(dt, L_temp,
                 D1_plus_wind, D1_neg_wind,
                 D2_plus_wind, D2_neg_wind);
          extend_basis(low_rank_solver.V, L_temp, mesh.h_vv[0], Vtilde);
          Ensign::coeff(L_temp, Vtilde, mesh.h_vv[0], Nhat, blas);
          L_temp.update_shape({mesh.dvv_mult, 2*mesh.r});
          std::copy(low_rank_solver.V.begin(), low_rank_solver.V.end(), L_temp.begin());
          std::copy(Vtilde.begin(), Vtilde.end(), L_temp.data() + Vtilde.num_elements());
        }

        #ifdef __OPENMP__
        #pragma omp section
        #endif
        {
          Stmp = low_rank_solver.S;
          S_step(dt, Stmp, E,
                 C1_plus_wind, C1_neg_wind, C2_plus_wind, C2_neg_wind,
                 D1_plus_wind, D1_neg_wind, D2_plus_wind, D2_neg_wind);
        }
      }
      if(timing > 0) { Ensign::gt::stop("Parallel K/L/S step"); };

      // (3.4) Shat = [ Stmp, L^{n+1,T} Vtilde hv ; Xtilde^T K^{n+1} hx, 0 ].
      for(Index j = 0; j < mesh.r; j++) {
        for(Index i = 0; i < mesh.r; i++) {
          Shat(i, j) = Stmp(i, j);
          Shat(i, j + mesh.r) = Nhat(i, j);
          Shat(i + mesh.r, j) = Mhat(i, j);
          Shat(i + mesh.r, j + mesh.r) = 0.0;
        }
      }

      if(timing > 0) { Ensign::gt::start("SVD of Shat"); };
      Ensign::Matrix::svd(Shat, UUs, VVs, sigma, blas);
      if(timing > 0) { Ensign::gt::stop("SVD of Shat"); };

      if(timing > 0) { Ensign::gt::start("Choose new rank"); };
      // (3.5) Discard the smallest singular values up to the tolerance.
      newr = 2 * mesh.r;
      double psum = 0.0;
      while (newr > 1) {
        psum += sigma(newr-1) * sigma(newr-1);
        if (sqrt(psum) > truncate_tol) break;
        --newr;
      }

      // Section 3.3: retry if no singular value was discarded or if
      // dt * ||Xtilde^T F(X S V^T) Vtilde hx hv||_F exceeds c * tolerance.
      retry = (newr == 2 * mesh.r);
      if (!retry) {
        compute_C.project(Vtilde, low_rank_solver.V, C1_plus_wind, C1_neg_wind,
                          C2_plus_wind, C2_neg_wind, blas);
        compute_D.project(Xtilde, low_rank_solver.X, D1_plus_wind, D1_neg_wind,
                          D2_plus_wind, D2_neg_wind, blas);
        // For Euler, S_step(1, S) - S gives the projected RHS in (3.13).
        Stmp = low_rank_solver.S;
        S_step(1.0, Stmp, E,
               C1_plus_wind, C1_neg_wind, C2_plus_wind, C2_neg_wind,
               D1_plus_wind, D1_neg_wind, D2_plus_wind, D2_neg_wind);
        Stmp -= low_rank_solver.S;
        const double eta = cblas_dnrm2(Stmp.num_elements(), Stmp.data(), 1);
        retry = dt * eta > reject_c * truncate_tol;
      }
      if (retry && mesh.r < rank_limit) {
        newr = std::min(2 * mesh.r, rank_limit);
        Stmp = low_rank_solver.S;
      } else {
        if (retry || newr > rank_limit) {
          std::cout << "Rank limit reached, accepting step at rank "
                    << std::min(newr, rank_limit) << endl;
        }
        retry = false;
        newr = std::min(newr, rank_limit);
      }
      oldr = mesh.r;
      mesh.update_rank(newr);
      low_rank_solver.update_info(mesh.r);
      if(timing > 0) { Ensign::gt::stop("Choose new rank"); };

      if(timing > 0) { Ensign::gt::start("Truncate and updates"); };
      if (retry) {
        // Reuse [X^n, Xtilde], [V^n, Vtilde] and embed the old S in zeros.
        std::copy_n(K_temp.begin(), low_rank_solver.X.num_elements(), low_rank_solver.X.begin());
        std::copy_n(L_temp.begin(), low_rank_solver.V.num_elements(), low_rank_solver.V.begin());
        for(Index j = 0; j < oldr; j++)
          for(Index i = 0; i < oldr; i++)
            low_rank_solver.S(i, j) = Stmp(i, j);
      } else {
        for(Index i = 0; i < low_rank_solver.S.num_elements(); i++){
          Index idx_r = i % mesh.r;
          Index idx_c = i / mesh.r;
          if(idx_r == idx_c){
            low_rank_solver.S(idx_r, idx_c) = sigma(idx_r);
          } else {
            low_rank_solver.S(idx_r, idx_c) = 0.0;
          }
        }
        // truncate and update X and V
        UUs.update_shape({2 * oldr, mesh.r});
        VVs.update_shape({2 * oldr, mesh.r});
        blas.matmul(K_temp, UUs, low_rank_solver.X);
        blas.matmul(L_temp, VVs, low_rank_solver.V);
      }

      C1_plus_wind.resize({mesh.r, mesh.r});
      C1_neg_wind.resize({mesh.r, mesh.r});
      C2_plus_wind.resize({mesh.r, mesh.r});
      C2_neg_wind.resize({mesh.r, mesh.r});
      D1_plus_wind.resize({mesh.r, mesh.r});
      D1_neg_wind.resize({mesh.r, mesh.r});
      D2_plus_wind.resize({mesh.r, mesh.r});
      D2_neg_wind.resize({mesh.r, mesh.r});
      compute_C.update_info(mesh.r);
      compute_D.update_info(mesh.r);

      Stmp.resize({mesh.r, mesh.r});
      Xtilde.resize({mesh.dxx_mult, mesh.r});
      Vtilde.resize({mesh.dvv_mult, mesh.r});
      Mhat.resize({mesh.r, mesh.r});
      Nhat.resize({mesh.r, mesh.r});
      Shat.resize({2*mesh.r, 2*mesh.r});

      K_step.update_info(mesh.r);
      S_step.update_info(mesh.r);
      L_step.update_info(mesh.r);
      K_temp.update_shape({mesh.dxx_mult, mesh.r});
      L_temp.update_shape({mesh.dvv_mult, mesh.r});
      compute_E.update_info(mesh.r);

      UUs.resize({2*mesh.r, 2*mesh.r});
      VVs.resize({2*mesh.r, 2*mesh.r});
      sigma.resize({2*mesh.r});
      if(timing > 0) { Ensign::gt::stop("Truncate and updates"); };

      if (retry) {
        if(timing > 0) { Ensign::gt::stop("Time integration"); };
        continue;
      }
      trun = dt == remaining ? tstop : trun + dt;
      step_count++;
      if(timing > 0) { Ensign::gt::stop("Time integration"); };
      if (output_gap > 0 && step_count % output_gap == 0)
      {
        std::cout << "Trun = " << trun 
                  << ", dt = " << dt 
                  << ", rank = " << mesh.r 
                  << std::endl;
      }
    }

    if (plot > 0)
    {
      if(timing > 0) { Ensign::gt::start("Write f"); };
      std::string snapshot_time = std::to_string(tstop);
      if (use_precise_snapshot_time) {
        std::ostringstream time_stream;
        time_stream << std::scientific
                    << std::setprecision(std::numeric_limits<double>::max_digits10 - 1)
                    << tstop;
        snapshot_time = time_stream.str();
      }
      const std::string filename_f =
          prefix + "bc" + std::to_string(mesh.lim_xx[1]) +
          "_X" + std::to_string(mesh.dxx_mult) +
          "_V" + std::to_string(mesh.dvv_mult) +
          "_rinit" + std::to_string(r_init) +
          "_rmax" + std::to_string(r_max) +
          "_o" + std::to_string(1) +
          "_cfl" + std::to_string(cfl) +
          "_delta" + std::to_string(delta) +
          "_T" + snapshot_time + "_f.nc";

      const mat f_full = low_rank_solver.full(blas);
      vec x({nx}), v({nv});
      for (Index i = 0; i < nx; ++i) {
        x(i) = mesh.x(0, i);
      }
      for (Index j = 0; j < nv; ++j) {
        v(j) = mesh.v(0, j);
      }

      {
        Ensign::nc_writer ncw(OutputDir + "/" + filename_f, {nx, nv}, {"x", "v"});
        ncw.add_var("x", {"x"});
        ncw.add_var("v", {"v"});
        // f_full is column-major, so x is the fastest axis in the file.
        ncw.add_var("f", {"v", "x"});
        ncw.start_write_mode();
        ncw.write("x", x.data());
        ncw.write("v", v.data());
        ncw.write("f", f_full.data());
      }
      if(timing > 0) { Ensign::gt::stop("Write f"); };
    }
  }
  if (plot > 0)
  {
    if(timing > 0) { Ensign::gt::start("Write E"); };
    std::string filename_E = "X" + std::to_string(mesh.dxx_mult) +
                              "_V" + std::to_string(mesh.dvv_mult) +
                              "_rinit" + std::to_string(r_init) +
                              "_rmax" + std::to_string(r_max) +
                              "_o" + std::to_string(1) +
                              "_cfl" + std::to_string(cfl) +
                              "_delta" + std::to_string(delta) +
                              "_E.dat";
    filename_E = prefix + filename_E;
    std::ofstream outFile_E;
    outFile_E.open(OutputDir + "/" + filename_E);
    outFile_E << std::scientific  << std::setprecision(16);
    for (size_t i = 0; i < E_energy_history.size(); ++i)
      outFile_E << T_history[i] << " " 
                << E_energy_history[i] << "\n";
    outFile_E.close();
    if(timing > 0) { Ensign::gt::stop("Write E"); };
  }
  if (plot > 0)
  {
    if(timing > 0) { Ensign::gt::start("Write rank history"); };
    std::string filename_rank = "X" + std::to_string(mesh.dxx_mult) +
                              "_V" + std::to_string(mesh.dvv_mult) +
                              "_rinit" + std::to_string(r_init) +
                              "_rmax" + std::to_string(r_max) +
                              "_o" + std::to_string(1) +
                              "_cfl" + std::to_string(cfl) +
                              "_delta" + std::to_string(delta) +
                              "_Rank.dat";
    filename_rank = prefix + filename_rank;
    std::ofstream outFile_rank;
    outFile_rank.open(OutputDir + "/" + filename_rank);
    outFile_rank << std::scientific  << std::setprecision(16);
    for (size_t i = 0; i < rank_history.size(); ++i)
      outFile_rank << T_history[i] << " " 
                << rank_history[i] << "\n";
    outFile_rank.close();
    if(timing > 0) { Ensign::gt::stop("Write rank history"); };
  }
  if(timing > 0) { Ensign::gt::stop("Simulation"); };
  if(timing > 0) { Ensign::gt::stop("Total time"); };
  if(timing > 0) { Ensign::gt::print(); };

}
