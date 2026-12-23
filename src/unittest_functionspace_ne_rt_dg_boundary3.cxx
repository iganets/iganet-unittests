// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1>;
using NERTDG3DBoundary = TraceTest<NE_RT_DG<Spline>, 3>;

TEST_F(NERTDG3DBoundary, KnotRestrictions) { checkKnotRestrictions(); }
TEST_F(NERTDG3DBoundary, Values) { checkValues(); }
TEST_F(NERTDG3DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
