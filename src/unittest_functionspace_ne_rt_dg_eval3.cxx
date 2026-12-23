// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1>;
using Mixed3D = PolynomialSpaceTest<NE_RT_DG<Spline>, 3>;

TEST_F(Mixed3D, Values) { checkValues(); }
TEST_F(Mixed3D, Derivatives) { checkDerivatives(); }
TEST_F(Mixed3D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
