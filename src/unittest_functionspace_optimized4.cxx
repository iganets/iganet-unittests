// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_optimized.hpp"

namespace iganet::unittests {
namespace {
using Spline = NonUniformBSpline<real_t, 1, 1, 1, 1, 1>;
TEST_F(FunctionSpaceTest, OptimizedScalar4D) {
  std::array<std::vector<real_t>, 4> grid;
  grid.fill({0, 0, .125, .75, 1, 1});
  S<Spline> space(grid, init::zeros, options);
  checkOptimized<S<Spline>, 4>(space, options);
}
TEST_F(FunctionSpaceTest, OptimizedRaviartThomas4D) {
  RT<Spline> space({3, 4, 5, 3}, init::zeros, options);
  checkOptimized<RT<Spline>, 4>(space, options);
}
} // namespace
} // namespace iganet::unittests
