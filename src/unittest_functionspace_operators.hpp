// SPDX-License-Identifier: MPL-2.0

#pragma once
#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
// One quadratic Bernstein element per axis. The control coefficients
// of x^2 are 0,0,1 at the three Greville abscissae 0,1/2,1.
template <class Spline, std::size_t D>
class QuadraticTest : public FunctionSpaceTest {
protected:
  static constexpr auto counts = [] {
    std::array<int64_t, D> c;
    c.fill(3);
    return c;
  }();
  S<Spline> space{counts, init::zeros, options};
  utils::TensorArray<D> x = evaluationPoints<D>(options);

  void SetUp() override {
    auto g = space.space().greville();
    auto c = space.space().coeffs(0);
    for (std::size_t j = 0; j < D; ++j)
      c += static_cast<real_t>(j + 1) * g[j] * (2 * g[j] - 1);
    if constexpr (D > 1)
      c += 3 * g[0] * g[1];
  }

  torch::Tensor first(std::size_t j) const {
    auto value = static_cast<real_t>(2 * (j + 1)) * x[j];
    if constexpr (D > 1)
      if (j < 2)
        value += 3 * x[1 - j];
    return value;
  }
  static int second(std::size_t j, std::size_t k) {
    return j == k ? 2 * (j + 1) : (j + k == 1 ? 3 : 0);
  }

  void checkScalar() {
    auto grad = space.grad(x);
    auto jac = space.jac(x);
    auto hess = space.hess(x);
    auto value = torch::zeros_like(x[0]);
    for (std::size_t j = 0; j < D; ++j) {
      value += static_cast<real_t>(j + 1) * x[j].square();
      expectField(*grad[j], first(j));
      expectField(*jac[j], first(j));
      for (std::size_t k = 0; k < D; ++k)
        expectField(*hess[j * D + k], torch::full_like(x[0], second(j, k)));
    }
    if constexpr (D > 1)
      value += 3 * x[0] * x[1];
    expectField(*space.eval(x)[0], value);
    expectField(*space.lapl(x)[0],
                torch::full_like(x[0], static_cast<real_t>(D * (D + 1))));
  }

  template <std::size_t... I> void checkVector(std::index_sequence<I...>) {
    auto fields =
        std::make_tuple((static_cast<void>(I), space.space().clone())...);
    ((std::get<I>(fields).coeffs(0).mul_(static_cast<real_t>(I + 1))), ...);
    FunctionSpace<decltype(fields)> v(fields);
    auto jac = v.jac(x);
    auto grad = v.grad(x);
    auto hess = v.hess(x);
    auto div = torch::zeros_like(x[0]);
    int lapl = 0;
    for (std::size_t i = 0; i < D; ++i) {
      div += static_cast<real_t>(i + 1) * first(i);
      lapl += (i + 1) * second(i, i);
      expectField(*grad[i], static_cast<real_t>(i + 1) * first(i));
      for (std::size_t j = 0; j < D; ++j) {
        expectField(*jac[i * D + j], static_cast<real_t>(i + 1) * first(j));
        for (std::size_t k = 0; k < D; ++k)
          expectField(*hess[(i * D + j) * D + k],
                      torch::full_like(
                          x[0], static_cast<real_t>((i + 1) * second(j, k))));
      }
    }
    expectField(*v.div(x)[0], div);
    expectField(*v.lapl(x)[0], torch::full_like(x[0], lapl));
  }
};
} // namespace iganet::unittests
