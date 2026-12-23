// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Refine2D = TraceTest<TH<NonUniformBSpline<real_t, 1, 1, 1>>, 2>;
TEST_F(Refine2D, DirectionalRefinementPreservesFieldsAndTraces) {
  checkRefinement();
}
} // namespace
} // namespace iganet::unittests
