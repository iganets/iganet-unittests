// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_optimized.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1>;
TEST_F(FunctionSpaceTest, OptimizedScalar2D) {
  std::array<std::vector<real_t>, 2> grid;
  grid.fill({0, 0, .125, .75, 1, 1});
  S<Spline> space(grid, init::zeros, options);
  checkOptimized<S<Spline>, 2>(space, options);
}
TEST_F(FunctionSpaceTest, OptimizedRaviartThomas2D) {
  RT<Spline> space({3, 4}, init::zeros, options);
  checkOptimized<RT<Spline>, 2>(space, options);
}
} // namespace
} // namespace iganet::unittests
