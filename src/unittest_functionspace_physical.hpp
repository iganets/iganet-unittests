// SPDX-License-Identifier: MPL-2.0

#pragma once
#include "unittest_functionspace_operators.hpp"

namespace iganet::unittests {
template <class Field, class Geometry, std::size_t D>
class PhysicalTest : public QuadraticTest<Field, D> {
protected:
  S<Geometry> map{this->counts, init::greville, this->options};
  void checkAffine() {
    // Translation, unequal axis scales and (in D >= 2) a shear.
    // X_0=1+2*x_0+x_1, X_j=1+(j+2)*x_j. B is dx/dX.
    std::array<std::array<real_t, D>, D> B{};
    auto g = map.space().greville();
    for (std::size_t j = 0; j < D; ++j) {
      map.space().coeffs(j).copy_(1 + static_cast<real_t>(j + 2) * g[j]);
      B[j][j] = real_t(1) / (j + 2);
    }
    if constexpr (D > 1) {
      map.space().coeffs(0).add_(g[1]);
      B[0][1] = -real_t(1) / 6;
    }
    auto grad = this->space.igrad(map, this->x);
    auto jac = this->space.ijac(map, this->x);
    auto hess = this->space.ihess(map, this->x);
    auto lapl = this->space.ilapl(map, this->x);
    real_t trace = 0;
    for (std::size_t j = 0; j < D; ++j) {
      auto derivative = torch::zeros_like(this->x[0]);
      for (std::size_t r = 0; r < D; ++r)
        derivative += B[r][j] * this->first(r);
      expectField(*grad[j], derivative);
      expectField(*jac[j], derivative);
      for (std::size_t k = 0; k < D; ++k) {
        real_t h = 0;
        for (std::size_t r = 0; r < D; ++r)
          for (std::size_t s = 0; s < D; ++s)
            h += B[r][j] * this->second(r, s) * B[s][k];
        expectField(*hess[j * D + k], torch::full_like(this->x[0], h));
        if (j == k)
          trace += h;
      }
    }
    expectField(*lapl[0], torch::full_like(this->x[0], trace));
  }
};
} // namespace iganet::unittests
