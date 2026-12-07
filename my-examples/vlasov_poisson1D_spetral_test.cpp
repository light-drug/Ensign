#include <lr/lr.hpp>
#include <generic/matrix.hpp>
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
#include <sstream>
#include <string>
#include <stdexcept>

bool CPU;

template<size_t d> using mind = array<Index,d>;
template<size_t d> using mfp  = array<double,d>; 
using mat  = Ensign::multi_array<double,2>;
using vec  = Ensign::multi_array<double,1>;
using cmat = Ensign::multi_array<complex<double>,2>;
using cvec = Ensign::multi_array<complex<double>,1>;

template<class func>
void componentwise_vec_omp(const mind<1>& N, func F) {
  #ifdef __OPENMP__
  #pragma omp parallel for
  #endif
  for(Index i = 0; i < N[0]; i++){
    Index idx = i;
    F(idx, {i});
  }
};

template<class func>
void componentwise_mat_omp(const mind<1>& N, 
                          const Index& r,
                          func F) {
  #ifdef __OPENMP__
  #pragma omp parallel for
  #endif
  for(Index i = 0; i < N[0]; i++) {
    for (Index ri = 0; ri < r; ri++)
    {
      Index idx = i;
      F(idx, {i}, ri);
    };
  };
};

template<size_t d>
struct grid_info {
  Index r;
  mind<d> N_xx; // x维度网格点数量
  mind<d> N_vv; // v维度网格点数量
  mfp<2*d> lim_xx, lim_vv; // x维度和v维度的边界
  mfp<d>   h_xx, h_vv; // x维度和v维度的网格间距
  Index dxx_mult, dvv_mult; // x维度和v维度的网格点总数
  Index dxxh_mult, dvvh_mult; 

  grid_info(Index r_, mind<d> N_xx_, mind<d> N_vv_, 
            mfp<2*d> lim_xx_, mfp<2*d> lim_vv_)
    : r(r_), N_xx(N_xx_), N_vv(N_vv_), 
              lim_xx(lim_xx_), lim_vv(lim_vv_) 
  {

    // compute h_xx and h_vv
    dxx_mult = 1;
    dvv_mult = 1;
    for(size_t ii = 0; ii < d; ii++){
      Index jj = 2*ii;
      h_xx[ii] = (lim_xx[jj+1]-lim_xx[jj])/ N_xx[ii];
      h_vv[ii] = (lim_vv[jj+1]-lim_vv[jj])/ N_vv[ii];

      dxx_mult *= N_xx[ii];
      dvv_mult *= N_vv[ii];
    }
  
    dxxh_mult = (N_xx[0]/2 + 1);
    dvvh_mult = (N_vv[0]/2 + 1);
  }

  Index lin_idx_x(mind<d> i) const {
    Index idx=0, stride=1;
    for(size_t k=0;k<d;k++) {
      idx += stride*i[k];
      stride *= N_xx[k];
    }
    return idx;
  }
  
  Index lin_idx_v(mind<d> i) const {
    Index idx=0, stride=1;
    for(size_t k=0;k<d;k++) {
      idx += stride*i[k];
      stride *= N_vv[k];
    }
    return idx;
  }

  double x(size_t k, Index i) const {
    return lim_xx[2*k] + i*h_xx[k];
  }

  mfp<d> x(mind<d> i) const {
    mfp<d> out;
    for(size_t k=0;k<d;k++)
      out[k] = x(k, i[k]);
    return out;
  }

  double v(size_t k, Index i) const {
    return lim_vv[2*k] + i*h_vv[k];
  }

  mfp<d> v(mind<d> i) const {
    mfp<d> out;
    for(size_t k=0;k<d;k++)
      out[k] = v(k, i[k]);
    return out;
  }
};

void diagonalize_coeff(const mat& C, 
                      cmat& Tc, vec& diag, 
                      Ensign::Matrix::diagonalization& schur) 
{
  mat T(C.shape());
  schur(C, T, diag);
  T.to_cplx(Tc);
};

// The even-grid Nyquist mode has no representable real derivative.
double fourier_wave_number(Index k, Index n, double length) {
  return (n % 2 == 0 && k == n/2) ? 
      0.0 : 2.0*M_PI*k/length;
}

// Fourier collocation on a periodic one-dimensional grid. FFTW's inverse
// transform is unnormalized; include 1/n in the derivative multiplier.
struct spectral_derivative {
  spectral_derivative(Index n_, Index r, double length, stloc sl)
    : n(n_), length(length), 
      work({n, r}, sl),  plan(nullptr) 
    {
      hat.resize({(n/2 + 1), r});
    }

  void operator()(mat& input, mat& output) {
    if (!plan)
      plan = std::make_unique<Ensign::fft1d<2>>(mind<1>{n}, work, hat);
    work = input;
    plan->forward(work, hat);
    for (Index j = 0; j < input.shape()[1]; ++j)
      for (Index k = 0; k <= n/2; ++k) {
        hat(k, j) *= complex<double>(0.0, fourier_wave_number(k, n, length) / n);
      }
    plan->backward(hat, work);
    output = work;
  }
private:
  Index n;
  double length;
  mat work;
  cmat hat;
  std::unique_ptr<Ensign::fft1d<2>> plan;
};

struct coeff_C {
  coeff_C(stloc sl, grid_info<1> _mesh)
    : mesh(_mesh), weights({mesh.dvv_mult}, sl), dV({mesh.dvv_mult, mesh.r}, sl),
      derivative(mesh.dvv_mult, mesh.r, mesh.lim_vv[1] - mesh.lim_vv[0], sl) {
    for (Index i = 0; i < mesh.dvv_mult; ++i)
    {
      weights(i) = mesh.v(0, i) * mesh.h_vv[0];
    }
  }
  void operator()(mat& V, mat& C1, mat& C2, const Ensign::Matrix::blas_ops& blas) {
    coeff(V, V, weights, C1, blas);
    derivative(V, dV);
    coeff(V, dV, mesh.h_vv[0], C2, blas);
  }
private:
  grid_info<1> mesh;
  vec weights;
  mat dV;
  spectral_derivative derivative;
};

struct coeff_D {
  coeff_D(stloc sl, grid_info<1> _mesh)
    : mesh(_mesh), 
      weights({mesh.dxx_mult}, sl), 
      dX({mesh.dxx_mult, mesh.r}, sl),
      derivative(mesh.dxx_mult, mesh.r, mesh.lim_xx[1] - mesh.lim_xx[0], sl) {}
  void operator()(mat& X, const vec& E, mat& D1, mat& D2,
                  const Ensign::Matrix::blas_ops& blas) {
    for (Index i = 0; i < mesh.dxx_mult; ++i)
    {
      weights(i) = E(i) * mesh.h_xx[0];
    };
    coeff(X, X, weights, D1, blas);
    derivative(X, dX);
    coeff(X, dX, mesh.h_xx[0], D2, blas);
  }
private:
  grid_info<1> mesh;
  vec weights;
  mat dX;
  spectral_derivative derivative;
};

struct electric_field {
  electric_field(stloc sl, const grid_info<1>& _mesh)
    : mesh(_mesh), int_V({mesh.r}, sl), rho({mesh.dxx_mult}, sl),
      rhohat({mesh.dxx_mult/2 + 1}, sl),
      plan(nullptr) {
        length = mesh.lim_xx[1] - mesh.lim_xx[0];
      }
  void operator()(const mat& K, const mat& V, vec& E, const Ensign::Matrix::blas_ops& blas) {
    // -phi_xx = 1 - integral(f dv), E = -phi_x.
    Ensign::integrate(V, - mesh.h_vv[0], int_V, blas);
    blas.matvec(K, int_V, rho);
    rho += 1.0;
    if (!plan)
      plan = std::make_unique<Ensign::fft1d<1>>(mesh.N_xx, rho, rhohat);
    plan->forward(rho, rhohat);
    const Index n = mesh.dxx_mult;
    rhohat(0) = 0.0; // discard the incompatible mean and fix mean(E) = 0
    for (Index k = 1; k <= n/2; ++k) {
      if (n % 2 == 0 && k == n/2) {
        rhohat(k) = 0.0;
      } else {
        const double wave = 2.0*M_PI*k / length;
        rhohat(k) *= complex<double>(0.0, -1.0/(wave*n));
      }
    }
    // Reuse the planned real buffer so FFTW sees the same alignment.
    plan->backward(rhohat, rho);
    E = rho;
  }
private:
  const grid_info<1>& mesh;
  vec int_V, rho;
  cvec rhohat;
  std::unique_ptr<Ensign::fft1d<1>> plan;
  double length;
};

// Use the imaginary-argument functions away from zero and Taylor expansions
// near zero, where subtracting nearly equal trigonometric values loses accuracy.
complex<double> etd_phi1(complex<double> z) {
  if (std::abs(z.imag()) < 1e-3)
    return 1.0 + z*(0.5 + z*(1.0/6.0 + z/24.0));
  return Ensign::phi1_im(z);
}

complex<double> etd_phi2(complex<double> z) {
  if (std::abs(z.imag()) < 1e-3)
    return 0.5 + z*(1.0/6.0 + z*(1.0/24.0 + z/120.0));
  return Ensign::phi2_im(z);
}

struct spectral_etd_step {
  spectral_etd_step(stloc sl, Index n, Index r, double length,
                    double transport_sign, const Ensign::Matrix::blas_ops* blas)
    : n(n), 
      length(length), 
      transport_sign(transport_sign), 
      blas(blas),
      work({n, r}, sl),
      source_hat({n/2 + 1, r}, sl),
      source_coeff_complex({r, r}, sl),
      basis({r, r}, sl), 
      eigenvalues({r}, sl), schur(r) 
    {
      hat.resize({(n/2 + 1), r});
      state_hat.resize({(n/2 + 1), r});
      source_start.resize({(n/2 + 1), r});
      source_end.resize({(n/2 + 1), r});
    }

  void operator()(double dt, 
                  mat& state, 
                  const vec& multiplier,
                  const mat& transport_coeff, 
                  const mat& source_coeff) {
    if (!plan)
      plan = std::make_unique<Ensign::fft1d<2>>(mind<1>{n}, work, hat);
    diagonalize_coeff(transport_coeff, basis, eigenvalues, schur);

    source_coeff.to_cplx(source_coeff_complex);
    stage1(dt, state, multiplier);
    stage2(dt, state, multiplier);
  }

private:
  // The K equation uses a negative derivative and a positive source.
  // The L equation has the opposite signs.
  complex<double> exponent(double dt, Index k, double transport_vel) const {
    return {0.0, transport_sign * dt * fourier_wave_number(k, n, length) * transport_vel};
  }

  void compute_source(const mat& state, 
                      const vec& multiplier,
                      cmat& source) {
    Ensign::Matrix::ptw_mult_row(state, multiplier, work);
    plan->forward(work, hat);
    blas->matmul_transb(hat, source_coeff_complex, source_hat);
    blas->matmul(source_hat, basis, source);
  }

  void inverse_transform(mat& state) {
    blas->matmul_transb(state_hat, basis, hat);
    // Keep state_hat intact between stages and execute on the planned buffers.
    hat *= 1.e0 / double(n);
    plan->backward(hat, work);
    state = work;
  }

  void stage1(double dt, 
              mat& state, 
              const vec& multiplier) {
    work = state;
    plan->forward(work, hat);
    blas->matmul(hat, basis, state_hat);
    compute_source(state, multiplier, source_start);

    const double source_dt = -transport_sign * dt;
    for (Index j = 0; j < eigenvalues.shape()[0]; ++j)
      for (Index k = 0; k <= n/2; ++k) {
        const complex<double> z = exponent(dt, k, eigenvalues(j));
        state_hat(k,j) = std::exp(z) * state_hat(k,j) 
                        + source_dt * etd_phi1(z) * source_start(k,j);
      }
    inverse_transform(state);
  }

  void stage2(double dt, 
              mat& state, 
              const vec& multiplier) {
    compute_source(state, multiplier, source_end);

    const double source_dt = -transport_sign * dt;
    for (Index j = 0; j < eigenvalues.shape()[0]; ++j)
      for (Index k = 0; k <= n/2; ++k) {
        const complex<double> z = exponent(dt, k, eigenvalues(j));
        state_hat(k,j) += source_dt * etd_phi2(z) * (source_end(k,j) - source_start(k,j));
      }
    inverse_transform(state);
  }

  Index n;
  double length, transport_sign;
  const Ensign::Matrix::blas_ops* blas;
  mat work;
  cmat hat, state_hat, source_start, source_end, source_hat, source_coeff_complex, basis;
  vec eigenvalues;
  Ensign::Matrix::diagonalization schur;
  std::unique_ptr<Ensign::fft1d<2>> plan;
};

// Integrate the frozen-coefficient S equation with classical RK4.
template<class RHS>
void rk4_step(double dt, mat& y, RHS rhs) {
  const auto shape = y.shape();
  mat k1(shape), k2(shape), k3(shape), k4(shape), tmp(shape);
  rhs(y, k1);
  tmp = y + k1 * (0.5 * dt);
  rhs(tmp, k2);
  tmp = y + k2 * (0.5 * dt);
  rhs(tmp, k3);
  tmp = y + k3 * dt;
  rhs(tmp, k4);
  y += (k1 + k2 * 2.0 + k3 * 2.0 + k4) * (dt / 6.0);
}

// K_t = - K_x * C1^T + (EK) * C2^T, C1 = H(Diag(C1))H^T, M = K * H
// M_t = - M_x * Diag(C1) + (EK) * C2^T * H;
struct KSL_K_step {
  KSL_K_step(stloc sl, grid_info<1> mesh, const Ensign::Matrix::blas_ops* blas)
    : step(sl, 
          mesh.dxx_mult, mesh.r, 
          mesh.lim_xx[1] - mesh.lim_xx[0], 
          -1.0,  // transort_sign
          blas) {}

  void operator()(double dt, mat& K, const vec& E, const mat& C1, const mat& C2) {
    step(dt, K, E, C1, C2);
  }

private:
  spectral_etd_step step;
};

struct KSL_S_step {
  KSL_S_step(stloc sl, const grid_info<1>& _mesh, const Ensign::Matrix::blas_ops* _blas)
    : mesh(_mesh), blas(_blas), tmp({mesh.r, mesh.r}, sl), source({mesh.r, mesh.r}, sl) {}
  void operator()(double dt, mat& S, const mat& C1, const mat& C2,
                  const mat& D1, const mat& D2) {
    auto rhs = [&](mat& state, mat& out) {
      blas->matmul_transb(state, C1, tmp);
      blas->matmul(D2, tmp, out);
      blas->matmul_transb(state, C2, tmp);
      blas->matmul(D1, tmp, source);
      out -= source;
    };
    rk4_step(dt, S, rhs);
  }
private:
  const grid_info<1>& mesh;
  const Ensign::Matrix::blas_ops* blas;
  mat tmp, source;
};

// L_t = L_v * D1^T - (VL) * D2^T, D1 = H(Diag(D1))H^T, M = L * H
// M_t = M_v * Diag(D1) - (VL) * D2^T * H;
struct KSL_L_step {
  KSL_L_step(stloc sl, grid_info<1> mesh, const Ensign::Matrix::blas_ops* blas)
    : step(sl, 
          mesh.dvv_mult, mesh.r, 
          mesh.lim_vv[1] - mesh.lim_vv[0], 
          1.0, // transport_sign 
          blas),
      velocity({mesh.dvv_mult}, sl) 
  {
    for (Index i = 0; i < mesh.dvv_mult; ++i)
      velocity(i) = mesh.v(0, i);
  }

  void operator()(double dt, mat& L, const mat& D1, const mat& D2) {
    step(dt, L, velocity, D1, D2);
  }

private:
  spectral_etd_step step;
  vec velocity;
};

/*
nohup ./vlasov_poisson1D_spetral_test -nx 500 -nv 500 \
  -plot 1 -deltat 0.0001e0 -delta 0.5e0 \
  -omp_threads 50 -Tstop 50 -snapshots 4 -r 80 -output 100 \
  > /export/home/panliang/Ensign_PL/Ensign/build/my-examples/result/vlasov_poisson1D_spetral_test/run_strong.log \
  2>&1 &

 nohup ./vlasov_poisson1D_spetral_test -nx 500 -nv 500 \
  -plot 1 -deltat 0.0001e0 -delta 0.01e0 \
  -omp_threads 50 -Tstop 50 -snapshots 4 -r 80 -output 100 \
  > /export/home/panliang/Ensign_PL/Ensign/build/my-examples/result/vlasov_poisson1D_spetral_test/run_weak.log \
  2>&1 & 

nohup ./vlasov_poisson1D_spetral_test -nx 500 -nv 500 \
  -plot 1 -deltat 0.0001e0 -delta 0.05e0 -problem "TwoStream"\
  -omp_threads 50 -Tstop 40 -snapshots 5 -r 80 -output 100 \
  > /export/home/panliang/Ensign_PL/Ensign/build/my-examples/result/vlasov_poisson1D_spetral_test/run_two.log \
  2>&1 &
*/

int main(int argc, char** argv)
{
  std::string OutputDir = "result/vlasov_poisson1D_spetral_test";
  std::filesystem::create_directories(OutputDir);
  constexpr int dim = 1;
  constexpr int dim2 = 2 * dim;
  std::string device = "CPU";
  std::string problem = "LandauDamping";
  double deltat = 1e-2;
  double x1 = 0.e0;
  double x2 = 4.e0 * M_PI;
  double v1 = -6.e0;
  double v2 = 6.e0;
  double delta = 0.5e0;
  int rank = 10;
  int nx = 100;
  int nv = 100;
  int omp_threads = 5;
  double Tstop = 0.0;
  int snapshots = 1;
  int plot = 0;
  int output_gap = 10;
  int timing = 1;

  Ensign::OptionsParser options(argc, argv);
  options.AddOption(&device, "-device", "--device", "Simulation device only by <CPU> now");
  options.AddOption(&problem, "-problem", "--problem", "Initial condition (LandauDamping or TwoStream)");
  options.AddOption(&deltat, "-deltat", "--deltat", "Time step size");
  options.AddOption(&delta, "-delta", "--delta", "delta for the initial distribution function");
  options.AddOption(&rank, "-r", "--rank", "Simulation rank");
  options.AddOption(&nx, "-nx", "--nx", "Grid point counts in space as a quoted list");
  options.AddOption(&nv, "-nv", "--nv", "Grid point counts in velocity as a quoted list");
  options.AddOption(&omp_threads, "-omp_threads", "--omp_threads",
                    "OpenMP threads (-1 uses half the available processors)");
  options.AddOption(&Tstop, "-Tstop", "--Tstop", "Final simulation time");
  options.AddOption(&snapshots, "-snapshots", "--snapshots", "Number of equal subintervals in [0, Tstop]");
  options.AddOption(&plot, "-plot", "--plot", "Write snapshots at the scheduled times when positive");
  options.AddOption(&output_gap, "-output", "--outputgap", "Output interval in time steps.");
  options.AddOption(&timing, "-timing", "--timing", "Whether timing during each step.");
  options.ParseCheck();
  if (device != "CPU" || nx < 2 || nv < 2 || rank < 1 || rank > std::min(nx, nv) || !std::isfinite(deltat) || deltat <= 0.0) {
    std::cerr << "Require CPU, nx/nv >= 2, 1 <= rank <= min(nx,nv), and finite deltat > 0." << std::endl;
    return 1;
  }
  if (!std::isfinite(Tstop) || Tstop < 0.0 || snapshots < 1) {
    std::cerr << "Require finite Tstop >= 0 and snapshots >= 1." << std::endl;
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
  mind<dim> N_xx = {nx};
  mind<dim> N_vv = {nv};  
  mfp<dim2> lim_xx = {x1, x2}; // Limits for box [x1,x2] {x1,x2}
  mfp<dim2> lim_vv = {v1, v2}; // Limits for box [v1,v2] {v1,v2}
  Index r = rank;
  grid_info<dim> mesh(r, N_xx, N_vv, lim_xx, lim_vv);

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

  #ifndef __CUDA__
  CPU = true;
  #else
  if(device == "CPU")
    CPU = true;
  else if(device == "GPU")
    CPU = false;
  else {
    cout << "ERROR: device " << device << " not found." << endl;
    exit(1);
  }
  #endif

  Ensign::Matrix::blas_ops blas(!CPU);
  Ensign::orthogonalize QR(&blas);

  stloc sl = (device == "CPU") ? stloc::host : stloc::device;
  Ensign::lr2<double> low_rank_solver(mesh.r, {mesh.dxx_mult, mesh.dvv_mult}, sl);
  std::function<double(double*,double*)> ip_xx = 
    Ensign::inner_product_from_const_weight(mesh.h_xx[0], mesh.dxx_mult);
  std::function<double(double*,double*)> ip_vv = 
    Ensign::inner_product_from_const_weight(mesh.h_vv[0], mesh.dvv_mult);
  Ensign::initialize(low_rank_solver, X0, V0, ip_xx, ip_vv, blas);

  // Spectral coefficient and electric-field preparation.
  coeff_C compute_C(sl, mesh);
  coeff_D compute_D(sl, mesh);
  electric_field compute_E(sl, mesh);
  mat C1({mesh.r, mesh.r}), C2({mesh.r, mesh.r});
  mat D1({mesh.r, mesh.r}), D2({mesh.r, mesh.r});
  vec E({mesh.dxx_mult});

  // KSL step preparation
  KSL_K_step K_step(sl, mesh, &blas);
  KSL_S_step S_step(sl, mesh, &blas);
  KSL_L_step L_step(sl, mesh, &blas);

  double trun = 0.e0;
  int step_count = 0;
  std::vector<double> E_energy_history;
  std::vector<double> T_history;
  double E_energy = 0.e0;
  mat X_temp, V_temp;
  X_temp.resize({mesh.dxx_mult, mesh.r});
  V_temp.resize({mesh.dvv_mult, mesh.r});
  if(timing > 0) { Ensign::gt::stop("Initialization"); };

  if(timing > 0) { Ensign::gt::start("Simulation"); };
  for (Index idx = 0; idx < Tplot.shape()[0]; ++idx)
  {
    const double tstop = Tplot(idx);
    const double interval_start = trun;
    // Allow one rounding unit at the output time to avoid an extra tiny step.
    const double last_step_threshold = std::nextafter(tstop, interval_start);
    for (Index interval_step = 1; trun < tstop; ++interval_step)
    {
      const double nominal_end = std::fma(static_cast<double>(interval_step), deltat, interval_start);
      const double next_time = nominal_end >= last_step_threshold ? tstop : nominal_end;
      const double dt = next_time == tstop ? tstop - trun : deltat;
      if(timing > 0) { Ensign::gt::start("Time integration"); };
      if(timing > 0) { Ensign::gt::start("K step"); };
      // compute K and store it in low_rank_solver.X
      X_temp = low_rank_solver.X;
      blas.matmul(X_temp, low_rank_solver.S, low_rank_solver.X);

      // based on K and V to compute E
      compute_E(low_rank_solver.X, low_rank_solver.V, E, blas);
      #ifdef __OPENMP__
      #pragma omp parallel for reduction(+:E_energy)
      #endif
      for(Index i = 0; i < mesh.dxx_mult; i++){
        E_energy += 0.5e0 * (pow(E(i),2)) * mesh.h_xx[0];
      };
      E_energy_history.push_back(E_energy);
      T_history.push_back(trun);
      E_energy = 0.e0;

      // K_step, obtain X1, S1
      compute_C(low_rank_solver.V, C1, C2, blas);
      K_step(dt, low_rank_solver.X, E, C1, C2);
      QR(low_rank_solver.X, low_rank_solver.S, ip_xx);
      if(timing > 0) { Ensign::gt::stop("K step"); };

      // S_step, obtain S2
      if(timing > 0) { Ensign::gt::start("S step"); };
      compute_D(low_rank_solver.X, E, D1, D2, blas);
      S_step(dt, low_rank_solver.S, C1, C2, D1, D2);
      if(timing > 0) { Ensign::gt::stop("S step"); };

      // L_step, obtain S3, V1
      if(timing > 0) { Ensign::gt::start("L step"); };
      V_temp = low_rank_solver.V;
      blas.matmul_transb(V_temp, low_rank_solver.S, low_rank_solver.V);
      L_step(dt, low_rank_solver.V, D1, D2);
      QR(low_rank_solver.V, low_rank_solver.S, ip_vv);
      Ensign::Matrix::transpose_inplace(low_rank_solver.S);
      if(timing > 0) { Ensign::gt::stop("L step"); };

      trun = next_time;
      step_count++;
      if(timing > 0) { Ensign::gt::stop("Time integration"); };
      if (output_gap > 0 && step_count % output_gap == 0)
      {
        std::cout << "Trun = " << trun << ", dt = " << dt << std::endl;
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
          "_r" + std::to_string(mesh.r) +
          "_o" + std::to_string(1) +
          "_dt" + std::to_string(deltat) +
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
                              "_r" + std::to_string(mesh.r) +
                              "_o" + std::to_string(1) +
                              "_dt" + std::to_string(deltat) +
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
  if(timing > 0) { Ensign::gt::stop("Simulation"); };
  if(timing > 0) { Ensign::gt::stop("Total time"); };
  if(timing > 0) { Ensign::gt::print(); };
  
  return 0;
};

