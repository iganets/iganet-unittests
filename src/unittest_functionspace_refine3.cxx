// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_boundary.hpp"

namespace iganet::unittests {
namespace {
using Refine3D = TraceTest<RT<NonUniformBSpline<real_t, 1, 1, 1, 1>>, 3>;
TEST_F(Refine3D, DirectionalRefinementPreservesFieldsAndTraces) {
  checkRefinement();
}
} // namespace
} // namespace iganet::unittests
