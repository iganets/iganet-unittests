// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Spline = UniformBSpline<real_t, 1, 1, 1, 1>;
using S3DBoundary = TraceTest<S<Spline>, 3>;

TEST_F(S3DBoundary, Values) { checkValues(); }
TEST_F(S3DBoundary, Derivatives) { checkDerivatives(); }
} // namespace
} // namespace iganet::unittests
