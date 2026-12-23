// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1>;
using RT3DBoundary = TraceTest<RT<Spline>, 3>;

TEST_F(RT3DBoundary, Values) { checkValues(); }
TEST_F(RT3DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
