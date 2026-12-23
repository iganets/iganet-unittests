// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1, 1>;
using Nedelec4D = PolynomialSpaceTest<NE<Spline>, 4>;

TEST_F(Nedelec4D, Values) { checkValues(); }
TEST_F(Nedelec4D, Derivatives) { checkDerivatives(); }
TEST_F(Nedelec4D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
