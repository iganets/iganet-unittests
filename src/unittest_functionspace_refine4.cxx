// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Refine4D = TraceTest<S<UniformBSpline<real_t, 1, 1, 1, 1, 1>>, 4>;
TEST_F(Refine4D, DirectionalRefinementPreservesFieldsAndTraces) {
  checkRefinement();
}
} // namespace
} // namespace iganet::unittests
