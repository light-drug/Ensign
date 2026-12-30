/**
 * \file mesh.hpp
 * \brief Uniform phase-space grids for fixed- and adaptive-rank DLR methods.
 * \ingroup dynamical_low_rank_matrix
 */
#pragma once

#include <generic/index.hpp>
#include <generic/utility.hpp>

namespace Ensign {

/** Each axis uses [lower, upper) with consecutive lower/upper pairs in lim_xx
 *  and lim_vv. Axis 0 varies fastest, as in multi_array.
 */
template<size_t d>
struct mesh {
  static_assert(d > 0, "A mesh needs at least one axis");

  Index r, r_max;
  array<Index,d> N_xx, N_vv;
  array<double,2*d> lim_xx, lim_vv;
  array<double,d> h_xx, h_vv;
  Index dxx_mult, dvv_mult;   // Number of grid points in x and v.
  Index dxxh_mult, dvvh_mult; // Number of complex entries per real FFT.

  mesh(Index r_, Index r_max_, array<Index,d> N_xx_, array<Index,d> N_vv_,
       array<double,2*d> lim_xx_, array<double,2*d> lim_vv_)
    : r(r_), r_max(r_max_), N_xx(N_xx_), N_vv(N_vv_),
      lim_xx(lim_xx_), lim_vv(lim_vv_),
      dxx_mult(prod(N_xx)), dvv_mult(prod(N_vv)),
      dxxh_mult(fourier_size(N_xx)), dvvh_mult(fourier_size(N_vv)) {
    for(size_t k = 0; k < d; ++k) {
      h_xx[k] = (lim_xx[2*k+1] - lim_xx[2*k]) / N_xx[k];
      h_vv[k] = (lim_vv[2*k+1] - lim_vv[2*k]) / N_vv[k];
    }
  }

  mesh(Index r_, array<Index,d> N_xx_, array<Index,d> N_vv_,
       array<double,2*d> lim_xx_, array<double,2*d> lim_vv_)
    : mesh(r_, r_, N_xx_, N_vv_, lim_xx_, lim_vv_) {}

  Index lin_idx_x(array<Index,d> i) const {
    return IndexFunction::vec_index_to_comb_index(i.begin(), i.end(), N_xx.begin());
  }

  Index lin_idx_v(array<Index,d> i) const {
    return IndexFunction::vec_index_to_comb_index(i.begin(), i.end(), N_vv.begin());
  }

  double x(size_t k, Index i) const {
    return lim_xx[2*k] + i*h_xx[k];
  }

  array<double,d> x(array<Index,d> i) const {
    array<double,d> out;
    for(size_t k = 0; k < d; ++k)
      out[k] = x(k, i[k]);
    return out;
  }

  double v(size_t k, Index i) const {
    return lim_vv[2*k] + i*h_vv[k];
  }

  array<double,d> v(array<Index,d> i) const {
    array<double,d> out;
    for(size_t k = 0; k < d; ++k)
      out[k] = v(k, i[k]);
    return out;
  }

  void update_rank(Index new_r) {
    r = new_r;
  }

private:
  static Index fourier_size(array<Index,d> N) {
    // Ensign's real-to-complex FFT stores the half spectrum along axis 0.
    N[0] = N[0]/2 + 1;
    return prod(N);
  }
};

} // namespace Ensign
