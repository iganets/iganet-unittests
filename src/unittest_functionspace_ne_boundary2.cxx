// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1>;
using NE2DBoundary = TraceTest<NE<Spline>, 2>;

TEST_F(NE2DBoundary, KnotRestrictions) { checkKnotRestrictions(); }
TEST_F(NE2DBoundary, Values) { checkValues(); }
TEST_F(NE2DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
