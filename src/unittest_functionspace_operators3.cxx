// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_operators.hpp"
namespace iganet::unittests {
namespace {
using Quadratic3D = QuadraticTest<UniformBSpline<real_t, 1, 2, 2, 2>, 3>;
TEST_F(Quadratic3D, ScalarOperators) { checkScalar(); }
TEST_F(Quadratic3D, VectorOperators) {
  checkVector(std::make_index_sequence<3>{});
}
} // namespace
} // namespace iganet::unittests
