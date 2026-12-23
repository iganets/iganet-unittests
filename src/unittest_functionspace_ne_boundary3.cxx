// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1>;
using NE3DBoundary = TraceTest<NE<Spline>, 3>;

TEST_F(NE3DBoundary, KnotRestrictions) { checkKnotRestrictions(); }
TEST_F(NE3DBoundary, Values) { checkValues(); }
TEST_F(NE3DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
