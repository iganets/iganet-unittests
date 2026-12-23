// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = UniformBSpline<real_t, 1, 1, 1>;
using S2DBoundary = TraceTest<S<Spline>, 2>;

TEST_F(S2DBoundary, Values) { checkValues(); }
TEST_F(S2DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
