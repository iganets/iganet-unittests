// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1>;
using NE1DBoundary = TraceTest<NE<Spline>, 1>;

TEST_F(NE1DBoundary, Values) { checkValues(); }
TEST_F(NE1DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
