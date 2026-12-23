// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>


namespace {
using Geometry = iganet::S<iganet::UniformBSpline<double, 2, 2, 2>>;
using Field = iganet::S<iganet::UniformBSpline<double, 1, 2, 2>>;
using Point = std::array<torch::Tensor, 2>;
using Value = std::array<torch::Tensor, 1>;
Value affine(const Point &x) { return {1 + 2 * x[0] - 3 * x[1]}; }
Value poissonData(const Point &x) {
  auto boundary = (x[0] == 0) | (x[1] == 0) | (x[0] == 1) | (x[1] == 1);
  // The system uses the Laplacian in the interior and Dirichlet values on the
  // edges.
  return {torch::where(boundary, x[0].square() + x[1].square(), 4.)};
}
TEST(EZSolver, InterpolatesAffineFieldOffGrid) {
  Geometry g({3, 3});
  Field v({4, 3});
  iganet::EZInterpolation<Geometry, Field> interp(g, v, affine);
  interp.init();
  interp.assemble();
  const auto &view = interp;
  EXPECT_EQ(view.collPts().first[0].numel(), 12);
  EXPECT_EQ(view.G().as_tensor_size(), 18);
  EXPECT_EQ(view.u().as_tensor_size(), 12);
  EXPECT_TRUE(view.lhs().is_sparse_csr());
  auto coefficients = iganet::ezinterp(g, v, affine);
  EXPECT_TRUE(
      torch::allclose(view.lhs().mv(coefficients), view.rhs(), 1e-8, 1e-9));
  v.from_tensor(coefficients);
  Point x{torch::tensor({0.1, 0.7}, torch::kDouble),
          torch::tensor({0.2, 0.4}, torch::kDouble)};
  EXPECT_TRUE(torch::allclose(*v.eval(x)[0], affine(x)[0], 1e-8, 1e-9));
}
TEST(EZSolver, ReproducesQuadraticPoissonSolution) {
  Geometry g({3, 3});
  Field v({3, 3});
  iganet::EZSolver<Geometry, Field> solver(g, v, poissonData);
  solver.init();
  solver.assemble();
  auto x = iganet::ezpoisson(g, v, poissonData);
  EXPECT_TRUE(torch::allclose(solver.lhs().mv(x), solver.rhs(), 1e-8, 1e-9));
  solver.u().from_tensor(x);
  auto points = solver.collPts().first;
  EXPECT_TRUE(torch::allclose(*solver.u().eval(points)[0],
                              points[0].square() + points[1].square(), 1e-8,
                              1e-9));
}
} // namespace
