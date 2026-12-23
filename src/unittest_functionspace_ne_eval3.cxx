// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1>;
using Nedelec3D = PolynomialSpaceTest<NE<Spline>, 3>;

TEST_F(Nedelec3D, Values) { checkValues(); }
TEST_F(Nedelec3D, Derivatives) { checkDerivatives(); }
TEST_F(Nedelec3D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
