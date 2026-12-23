// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1, 1>;
using TaylorHood4D = PolynomialSpaceTest<TH<Spline>, 4>;

TEST_F(TaylorHood4D, Values) { checkValues(); }
TEST_F(TaylorHood4D, Derivatives) { checkDerivatives(); }
TEST_F(TaylorHood4D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
