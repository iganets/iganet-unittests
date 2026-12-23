// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = UniformBSpline<real_t, 1, 1>;
using S1DBoundary = TraceTest<S<Spline>, 1>;

TEST_F(S1DBoundary, Values) { checkValues(); }
TEST_F(S1DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
