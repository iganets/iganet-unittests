// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Grid = UniformBSpline<real_t, 1, 1, 1, 1>;
using Vector = FunctionSpace<std::tuple<Grid, Grid, Grid>>;

TEST_F(FunctionSpaceTest, CurlOfGradientAndDivergenceOfCurl) {
  S<Grid> scalar({3, 3, 3});
  Vector v({3, 3, 3}, {3, 3, 3}, {3, 3, 3});
  auto g = scalar.space().greville();
  auto xyz = g[0] * g[1] * g[2];
  scalar.space().coeffs(0).copy_(xyz);
  forEachIndex<3>([&]<std::size_t I>() {
    v.space<I>().coeffs(0).copy_(static_cast<real_t>(I + 1) * xyz);
  });

  // Each derivative is multi-affine and hence represented exactly
  // by its values at the Greville points of this trilinear grid.
  auto grad = scalar.grad(g);
  auto curl = v.curl(g);
  Vector gradient({3, 3, 3}, {3, 3, 3}, {3, 3, 3});
  Vector rotation({3, 3, 3}, {3, 3, 3}, {3, 3, 3});
  forEachIndex<3>([&]<std::size_t I>() {
    gradient.space<I>().coeffs(0).copy_(*grad[I]);
    rotation.space<I>().coeffs(0).copy_(*curl[I]);
  });
  auto x = evaluationPoints<3>(options);
  auto zero = torch::zeros_like(x[0]);
  auto curlGrad = gradient.curl(x);
  for (std::size_t i = 0; i < 3; ++i)
    expectField(*curlGrad[i], zero);
  expectField(*rotation.div(x)[0], zero);
  auto jac = v.jac(x);
  expectField(*v.div(x)[0], *jac[0] + *jac[4] + *jac[8]);
}

TEST_F(FunctionSpaceTest, HessianSymmetryAndLaplacianTrace) {
  S<UniformBSpline<real_t, 1, 2, 2>> space({5, 4});
  auto x = evaluationPoints<2>(options);
  space.from_tensor(torch::arange(space.as_tensor_size(), options).sin());
  auto h = space.hess(x);
  expectField(*h[1], *h[2]);
  expectField(*space.lapl(x)[0], *h[0] + *h[3]);
}
} // namespace
} // namespace iganet::unittests
