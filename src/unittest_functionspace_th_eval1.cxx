// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1>;
using TaylorHood1D = PolynomialSpaceTest<TH<Spline>, 1>;

TEST_F(TaylorHood1D, Values) { checkValues(); }
TEST_F(TaylorHood1D, Derivatives) { checkDerivatives(); }
TEST_F(TaylorHood1D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
