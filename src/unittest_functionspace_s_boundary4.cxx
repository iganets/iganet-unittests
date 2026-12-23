// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = UniformBSpline<real_t, 1, 1, 1, 1, 1>;
using S4DBoundary = TraceTest<S<Spline>, 4>;

TEST_F(S4DBoundary, Values) { checkValues(); }
TEST_F(S4DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
