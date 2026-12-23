// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1>;
using HCurl3D = PolynomialSpaceTest<Hcurl<Spline>, 3>;

TEST_F(HCurl3D, Values) { checkValues(); }
TEST_F(HCurl3D, Derivatives) { checkDerivatives(); }
TEST_F(HCurl3D, Operators) { checkOperators(); }

TEST_F(HCurl3D, Curl) {
  auto curl = space.curl(points);
  expectField(*curl[0], 1 + 3 * points[0]);
  expectField(*curl[1], -2 - 3 * points[1]);
  expectField(*curl[2], 1 + 2 * points[1] - points[0]);
}

TEST_F(HCurl3D, Divergence) {
  auto div = space.div(points);
  expectField(*div[0], 12 + points[1] + 2 * points[0]);
}
} // namespace
} // namespace iganet::unittests
