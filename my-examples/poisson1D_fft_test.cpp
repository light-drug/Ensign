#include <generic/fft.hpp>
#include <generic/optparser.hpp>
#include <generic/storage.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <system_error>

namespace {

using vec = Ensign::multi_array<double,1>;
using cvec = Ensign::multi_array<std::complex<double>,1>;

const double two_pi = 2.0 * M_PI;

// Overwrite the RHS with the zero-mean periodic potential and return the
// removed RHS mean. Use the same FFT buffers for planning and execution.
double solve_poisson_fft(vec& phi, double length) {
  const Index n = phi.shape()[0];
  for (Index i = 0; i < n; ++i)
  {
    phi(i) -= std::accumulate(phi.begin(), phi.end(), 0.0) / n;
  };
  cvec phihat({n / 2 + 1});
  Ensign::fft1d<1> plan({n}, phi, phihat);

  plan.forward(phi, phihat);
  const double rhs_mean = phihat(0).real() / n;
  phihat(0) = 0.0;

  // The potential's second derivative also retains the even-grid Nyquist mode.
  // Include 1/n for FFTW's unnormalized inverse.
  for (Index k = 1; k <= n / 2; ++k) {
    const double wave = two_pi * k / length;
    phihat(k) *= 1.0 / (n * wave * wave);
  }
  plan.backward(phihat, phi);
  return rhs_mean;
}

} // namespace

namespace {

struct PoissonValues {
  double rhs;
  double unit_potential;
};

constexpr double step_width = 1.0 / 8.0;
constexpr double step_start = 1.0 / 4.0 - step_width / 2.0;

// Second antiderivative of the clamped quintic smoothstep.
double integrated_smoothstep(double z) {
  if (z <= 0.0)
    return 0.0;
  if (z >= 1.0) {
    const double dz = z - 1.0;
    return 1.0 / 7.0 + dz * (0.5 + 0.5 * dz);
  }
  return std::pow(z, 5) * (0.5 + z * (-0.5 + z / 7.0));
}

double integrated_step(double distance) {
  const double z = (distance - step_start) / step_width;
  return 0.5 * distance * distance -
         2.0 * step_width * step_width * integrated_smoothstep(z);
}

// Work in the unit-period coordinate. The exact potential on the physical
// interval is length squared times the unit potential.
PoissonValues nontrigonometric_case(double t, int case_number) {
  t -= std::floor(t);
  if (case_number == 2) {
    const double q = t * (1.0 - t);
    const double offset = t - 0.5;
    return {6.0 * offset * q * (7.0 * q - 1.0), offset * q * q * q};
  }
  if (case_number == 3) {
    constexpr double half_width = 1.0 / 8.0;
    const bool first_half = t < 0.5;
    const double center = first_half ? 0.25 : 0.75;
    const double sign = first_half ? 1.0 : -1.0;
    const double u = (t - center) / half_width;
    const double q = std::max(0.0, 1.0 - u * u);
    const double q2 = q * q;
    return {sign * 8.0 * q2 * (1.0 - 7.0 * u * u),
            sign * half_width * half_width * q2 * q2};
  }

  if (case_number == 5) {
    // All derivatives of the exponential bump vanish at the periodic seam.
    // The odd factor about t = 1/2 gives the exact potential zero mean.
    const double q = t * (1.0 - t);
    if (q == 0.0)
      return {0.0, 0.0};

    const double potential = (t - 0.5) * std::exp(4.0 - 1.0 / q);
    const double q2 = q * q;
    const double rhs = potential * (6.0 * q - 2.0 * q2 - 1.0) / (q2 * q2);
    return {rhs, potential};  // rhs = -d²(potential)/dt²
  }

  // Case 4. Fold around the center of the positive plateau to join the
  // two periodic transitions. The potential is zero at the step midpoint.
  const double distance = std::abs(std::remainder(t - 0.25, 1.0));
  const double z = std::clamp((distance - step_start) / step_width, 0.0, 1.0);
  const double ramp = z * z * z * (10.0 + z * (-15.0 + 6.0 * z));
  return {1.0 - 2.0 * ramp, integrated_step(0.25) - integrated_step(distance)};
}

} // namespace

double rhs_hand_side(double xmin, double xmax, double x, int case_number) {
  const double length = xmax - xmin;
  if (case_number == 1) {
    const double wave = two_pi / length;
    return std::cos((x + length / 3.0) * wave);
  }
  return nontrigonometric_case((x - xmin) / length, case_number).rhs;
}

double phi_exact(double xmin, double xmax, double x, int case_number) {
  const double length = xmax - xmin;
  if (case_number == 1) {
    const double wave = two_pi / length;
    return std::cos((x + length / 3.0) * wave) / (wave * wave);
  }
  return length * length *
         nontrigonometric_case((x - xmin) / length, case_number).unit_potential;
}

int main(int argc, char** argv) {
  int nx = 100;
  double xmin = 0.0;
  double xmax = two_pi;
  int case_number = 1;

  Ensign::OptionsParser options(argc, argv);
  options.AddOption(&nx, "-nx", "--nx", "Number of periodic grid points.");
  options.AddOption(&xmin, "-xmin", "--xmin", "Left endpoint of the interval.");
  options.AddOption(&xmax, "-xmax", "--xmax", "Right endpoint of the interval.");
  options.AddOption(&case_number, "-case", "--case", "Periodic case (1 cosine, 2 polynomial, 3 compact bumps, 4 smooth step, 5 C-infinity exponential bump).");
  options.ParseCheck();

  const double length = xmax - xmin;
  if (nx < 2 || !std::isfinite(length) || length <= 0.0) {
    std::cerr << "Require nx >= 2 and a finite interval with xmin < xmax.\n";
    return 1;
  }

  if (case_number < 1 || case_number > 5) {
    std::cerr << "Require a case number from 1 to 5.\n";
    return 1;
  }

  const double dx = length / nx;
  vec phi_numerical({nx});
  for (Index i = 0; i < nx; ++i) {
    const double x = xmin + i * dx;
    phi_numerical(i) = rhs_hand_side(xmin, xmax, x, case_number);
  }

  const double rhs_mean = solve_poisson_fft(phi_numerical, length);
  if (!std::isfinite(rhs_mean)) {
    std::cerr << "The FFT solve produced nonfinite values.\n";
    return 1;
  }

  std::string output_dir = "result/poisson1D_fft_test";
  std::filesystem::create_directories(output_dir);
  std::string filename = "poisson1D_fft_Nx" + std::to_string(nx) + 
                      "_case" +std::to_string(case_number) + ".dat";

  std::ofstream outFile_f(output_dir + "/" + filename);

  outFile_f << "# x phi_numerical phi_exact abs_error\n"
            << std::scientific << std::setprecision(16);
  double Linf_error = 0.e0;
  for (Index i = 0; i < nx; ++i) {
    const double x = xmin + i * dx;
    const double exact = phi_exact(xmin, xmax, x, case_number);
    double error = std::abs(phi_numerical(i) - exact);
    outFile_f << x << ' ' << phi_numerical(i) << ' ' << exact << ' '
              << error << '\n';
    Linf_error = std::max(Linf_error, error);
  };
  outFile_f.close();
  std::cout << "Nx = " << nx
            << "Linf_error = " << Linf_error << std::endl;

  return 0;
}
