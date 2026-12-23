// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1>;
using Nedelec1D = PolynomialSpaceTest<NE<Spline>, 1>;

TEST_F(Nedelec1D, Values) { checkValues(); }
TEST_F(Nedelec1D, Derivatives) { checkDerivatives(); }
TEST_F(Nedelec1D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
