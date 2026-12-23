// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_physical.hpp"

namespace iganet::unittests {
namespace {
using Physical2D = PhysicalTest<UniformBSpline<real_t, 1, 2, 2>,
                                UniformBSpline<real_t, 2, 2, 2>, 2>;
TEST_F(Physical2D, AffineChainRule) { checkAffine(); }
TEST_F(Physical2D, SharedGeometryOnMixedComponents) {
  using Mixed = RT<NonUniformBSpline<real_t, 1, 1, 1>>;
  Mixed mixed({4, 3}, init::zeros, options);
  assignFields(mixed);
  auto xi = perComponent<Mixed>(x);
  map.space().coeffs(0).mul_(2);
  map.space().coeffs(1).mul_(3);
  auto grad = mixed.igrad_all(map, xi);
  auto jac = mixed.ijac_all(map, xi);
  auto hess = mixed.ihess_all(map, xi);
  auto lapl = mixed.ilapl_all(map, xi);
  forEachIndex<Mixed::nspaces()>([&]<std::size_t I>() {
    for (std::size_t j = 0; j < 2; ++j) {
      auto expected = partial(I, j, x) / static_cast<real_t>(2 + j);
      expectField(*std::get<I>(grad)[j], expected);
      expectField(*std::get<I>(jac)[j], expected);
      for (std::size_t k = 0; k < 2; ++k)
        expectField(*std::get<I>(hess)[2 * j + k],
                    torch::full_like(x[0], j == k ? 0.0 : (I + 1) / 6.0));
    }
    expectField(*std::get<I>(lapl)[0], torch::zeros_like(x[0]));
  });
}
} // namespace
} // namespace iganet::unittests
