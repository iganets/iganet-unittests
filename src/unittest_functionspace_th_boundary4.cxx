// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1, 1>;
using TH4DBoundary = TraceTest<TH<Spline>, 4>;

TEST_F(TH4DBoundary, KnotRestrictions) { checkKnotRestrictions(); }
TEST_F(TH4DBoundary, Values) { checkValues(); }
TEST_F(TH4DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
