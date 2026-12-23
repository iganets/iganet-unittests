// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1>;
using RT2DBoundary = TraceTest<RT<Spline>, 2>;

TEST_F(RT2DBoundary, Values) { checkValues(); }
TEST_F(RT2DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
