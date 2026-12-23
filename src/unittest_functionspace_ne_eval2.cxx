// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1>;
using Nedelec2D = PolynomialSpaceTest<NE<Spline>, 2>;

TEST_F(Nedelec2D, Values) { checkValues(); }
TEST_F(Nedelec2D, Derivatives) { checkDerivatives(); }
TEST_F(Nedelec2D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
