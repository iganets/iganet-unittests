// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_operators.hpp"
namespace iganet::unittests {
namespace {
using Quadratic4D = QuadraticTest<UniformBSpline<real_t, 1, 2, 2, 2, 2>, 4>;
TEST_F(Quadratic4D, ScalarOperators) { checkScalar(); }
TEST_F(Quadratic4D, VectorOperators) {
  checkVector(std::make_index_sequence<4>{});
}
} // namespace
} // namespace iganet::unittests
