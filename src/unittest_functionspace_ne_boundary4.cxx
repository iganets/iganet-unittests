// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1, 1>;
using NE4DBoundary = TraceTest<NE<Spline>, 4>;

TEST_F(NE4DBoundary, KnotRestrictions) { checkKnotRestrictions(); }
TEST_F(NE4DBoundary, Values) { checkValues(); }
TEST_F(NE4DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
