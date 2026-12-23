// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1>;
using TH2DBoundary = TraceTest<TH<Spline>, 2>;

TEST_F(TH2DBoundary, KnotRestrictions) { checkKnotRestrictions(); }
TEST_F(TH2DBoundary, Values) { checkValues(); }
TEST_F(TH2DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
