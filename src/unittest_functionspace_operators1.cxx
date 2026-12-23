// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_operators.hpp"
namespace iganet::unittests {
namespace {
using Quadratic1D = QuadraticTest<UniformBSpline<real_t, 1, 2>, 1>;
TEST_F(Quadratic1D, ScalarOperators) { checkScalar(); }

} // namespace
} // namespace iganet::unittests
