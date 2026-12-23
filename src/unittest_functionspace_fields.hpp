// SPDX-License-Identifier: MPL-2.0

#pragma once

#include "unittest_functionspace.hpp"

#include <limits>
#include <vector>

namespace iganet::unittests {

// A different multi-affine field on each component. Sampling at the Greville
// points gives its exact control coefficients, including on nonuniform grids.
// f_i(x) = i+1 + sum_d (2i+1+d) x_d + (i+1) x_0 x_1 (last term for D >= 2).
template <std::size_t D>
torch::Tensor field(std::size_t i, const utils::TensorArray<D> &x) {
  auto value = torch::full_like(x[0], static_cast<real_t>(i + 1));
  for (std::size_t d = 0; d < D; ++d)
    value += static_cast<real_t>(2 * i + 1 + d) * x[d];
  if constexpr (D >= 2)
    value += static_cast<real_t>(i + 1) * x[0] * x[1];
  return value;
}

template <std::size_t D>
torch::Tensor partial(std::size_t i, std::size_t d,
                      const utils::TensorArray<D> &x) {
  auto value = torch::full_like(x[0], static_cast<real_t>(2 * i + 1 + d));
  if constexpr (D >= 2)
    if (d < 2)
      value += static_cast<real_t>(i + 1) * x[1 - d];
  return value;
}

template <class Space> void assignFields(Space &space) {
  forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
    auto &spline = space.template space<I>();
    spline.coeffs(0).copy_(field(I, spline.greville()));
  });
}

inline constexpr double fieldTolerance =
    512 * std::numeric_limits<real_t>::epsilon();

inline void expectField(const torch::Tensor &actual,
                        const torch::Tensor &expected,
                        double atol = fieldTolerance) {
  ASSERT_EQ(actual.sizes(), expected.sizes());
  EXPECT_TRUE(torch::allclose(actual, expected, fieldTolerance, atol))
      << "actual " << actual << " expected " << expected;
}

template <class Space, std::size_t D>
class PolynomialSpaceTest : public FunctionSpaceTest {
  static auto knots() {
    std::array<std::vector<real_t>, D> grid;
    for (std::size_t d = 0; d < D; ++d)
      grid[d] = {0, 0, real_t(0.31 + 0.1 * d), 1, 1};
    return grid;
  }

protected:
  Space space{knots(), init::zeros, options};
  utils::TensorArray<D> points = evaluationPoints<D>(options);
  decltype(perComponent<Space>(points)) xi = perComponent<Space>(points);

  void SetUp() override { assignFields(space); }

  // Verify a separate polynomial on every component for each evaluation path.
  template <deriv Order, class Expected> void check(Expected expected) {
    auto direct = space.template eval<functionspace::interior, Order>(xi);
    auto k = space.find_knot_indices(xi);
    auto basis =
        space.template eval_basfunc<functionspace::interior, Order>(xi, k);
    auto cached =
        space.eval_from_precomputed(basis, space.find_coeff_indices(k), xi);
    forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
      SCOPED_TRACE(::testing::Message() << "component " << I << ", derivative "
                                        << static_cast<int>(Order));
      auto value = expected(I);
      expectField(*std::get<I>(direct)[0], value);
      expectField(*std::get<I>(cached)[0], value);
    });
  }

  void checkValues() {
    check<deriv::func>([&](auto i) { return field(i, points); });
  }

  void checkOperators() {
    auto grad = space.grad_all(xi);
    auto jac = space.jac_all(xi);
    auto hess = space.hess_all(xi);
    auto lapl = space.lapl_all(xi);
    forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
      SCOPED_TRACE(::testing::Message() << "component " << I);
      for (std::size_t j = 0; j < D; ++j) {
        expectField(*std::get<I>(grad)[j], partial(I, j, points));
        expectField(*std::get<I>(jac)[j], partial(I, j, points));
        for (std::size_t k = 0; k < D; ++k)
          expectField(*std::get<I>(hess)[j * D + k],
                      torch::full_like(points[0], static_cast<real_t>(
                                                      j + k == 1 ? I + 1 : 0)));
      }
      // The Laplacian sums D diagonal Hessian entries, each subject to roundoff.
      expectField(*std::get<I>(lapl)[0], torch::zeros_like(points[0]),
                  D * fieldTolerance);
    });
  }

  void checkDerivatives() {
    forEachIndex<D>([&]<std::size_t J>() {
      check<axes[J]>([&](auto i) { return partial(i, J, points); });
    });
    if constexpr (D >= 2)
      check<deriv::dx + deriv::dy>([&](auto i) {
        return torch::full_like(points[0], static_cast<real_t>(i + 1));
      });
  }
};
} // namespace iganet::unittests
