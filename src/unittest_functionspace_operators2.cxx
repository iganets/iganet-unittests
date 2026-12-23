// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_operators.hpp"
namespace iganet::unittests {
namespace {
using Quadratic2D = QuadraticTest<UniformBSpline<real_t, 1, 2, 2>, 2>;
TEST_F(Quadratic2D, ScalarOperators) { checkScalar(); }
TEST_F(Quadratic2D, VectorOperators) {
  checkVector(std::make_index_sequence<2>{});
}
} // namespace
} // namespace iganet::unittests
