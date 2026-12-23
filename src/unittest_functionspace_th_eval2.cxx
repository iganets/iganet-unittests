// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1>;
using TaylorHood2D = PolynomialSpaceTest<TH<Spline>, 2>;

TEST_F(TaylorHood2D, Values) { checkValues(); }
TEST_F(TaylorHood2D, Derivatives) { checkDerivatives(); }
TEST_F(TaylorHood2D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
