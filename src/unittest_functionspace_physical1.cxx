// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_physical.hpp"

namespace iganet::unittests {
namespace {
using Physical1D =
    PhysicalTest<UniformBSpline<real_t, 1, 2>, UniformBSpline<real_t, 1, 2>, 1>;
TEST_F(Physical1D, AffineChainRule) { checkAffine(); }
TEST_F(Physical1D, CurvedChainRule) {
  // X=x+x^2/2, u=x^2. The physical Hessian includes curvature of X.
  map.space().coeffs(0).copy_(torch::tensor({0.0_r, 0.5_r, 1.5_r}, options));
  auto du = 2 * x[0] / (1 + x[0]);
  auto ddu = 2 / (1 + x[0]).pow(3);
  expectField(*space.igrad(map, x)[0], du);
  expectField(*space.ijac(map, x)[0], du);
  expectField(*space.ihess(map, x)[0], ddu);
  expectField(*space.ilapl(map, x)[0], ddu);
}
} // namespace
} // namespace iganet::unittests
