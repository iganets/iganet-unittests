// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1>;
using TH3DBoundary = TraceTest<TH<Spline>, 3>;

TEST_F(TH3DBoundary, KnotRestrictions) { checkKnotRestrictions(); }
TEST_F(TH3DBoundary, Values) { checkValues(); }
TEST_F(TH3DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
