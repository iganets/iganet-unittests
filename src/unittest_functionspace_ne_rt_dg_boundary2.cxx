// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1>;
using NERTDG2DBoundary = TraceTest<NE_RT_DG<Spline>, 2>;

TEST_F(NERTDG2DBoundary, KnotRestrictions) { checkKnotRestrictions(); }
TEST_F(NERTDG2DBoundary, Values) { checkValues(); }
TEST_F(NERTDG2DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
