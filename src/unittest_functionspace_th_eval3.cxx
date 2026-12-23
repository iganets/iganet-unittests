// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1>;
using TaylorHood3D = PolynomialSpaceTest<TH<Spline>, 3>;

TEST_F(TaylorHood3D, Values) { checkValues(); }
TEST_F(TaylorHood3D, Derivatives) { checkDerivatives(); }
TEST_F(TaylorHood3D, Operators) { checkOperators(); }
} // namespace
} // namespace iganet::unittests
