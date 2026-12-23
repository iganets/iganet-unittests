// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>

namespace {
using iganet::deriv;
constexpr double h = 1e-5;
TEST(SplineGradients, NonUniformCoordinatesAndControlPoints) {
  iganet::NonUniformBSpline<double, 1, 3> c(
      {{{0, 0, 0, 0, .25, .7, 1, 1, 1, 1}}});
  auto &p = c.coeffs(0);
  p.copy_(torch::tensor({.2, -1., 2., .5, .7, -.3}, p.options()));
  auto x = torch::tensor({.1, .4, .6, .91}, p.options()).requires_grad_(true);
  p.requires_grad_(true);
  auto y = c.eval(x);
  auto grads = torch::autograd::grad({y(0).sum()}, {x, p});
  torch::NoGradGuard guard;
  auto analytical = c.eval<deriv::dx>(x);
  auto difference = (c.eval(x + h)(0) - c.eval(x - h)(0)) / (2 * h);
  EXPECT_TRUE(torch::allclose(grads[0], analytical(0), 1e-8, 1e-8));
  EXPECT_TRUE(torch::allclose(difference, analytical(0), 1e-7, 1e-7));
  for (int i = 0; i < p.numel(); ++i) {
    double saved = p[i].item<double>();
    p[i] = saved + h;
    double plus = c.eval(x)(0).sum().item<double>();
    p[i] = saved - h;
    double minus = c.eval(x)(0).sum().item<double>();
    p[i] = saved;
    EXPECT_NEAR(grads[1][i].item<double>(), (plus - minus) / (2 * h), 1e-8);
  }
}
TEST(SplineGradients, SurfaceHessianAndMixedPartials) {
  iganet::UniformBSpline<double, 1, 2, 2> s({3, 3});
  // Tensor-product Bernstein coefficients of u^2 + 3uv - 2v^2.
  s.transform([](auto p) {
    return std::array<double, 1>{double(p[0] == 1) + 3 * p[0] * p[1] -
                                 2 * double(p[1] == 1)};
  });
  auto u = torch::tensor({.17, .43, .86}, s.coeffs(0).options())
               .requires_grad_(true);
  auto v = torch::tensor({.25, .55, .72}, s.coeffs(0).options())
               .requires_grad_(true);
  iganet::utils::TensorArray2 x{u, v};
  auto f = s.eval(x);
  auto gradient = torch::autograd::grad({f(0).sum()}, {u, v}, {}, true, true);
  auto second = torch::autograd::grad({gradient[0].sum()}, {u, v});
  torch::NoGradGuard guard;
  EXPECT_TRUE(torch::allclose(gradient[0], 2 * u + 3 * v));
  EXPECT_TRUE(torch::allclose(gradient[1], 3 * u - 4 * v));
  EXPECT_TRUE(torch::allclose(second[0], s.eval<deriv::dx + deriv::dx>(x)(0)));
  EXPECT_TRUE(torch::allclose(second[1], s.eval<deriv::dx + deriv::dy>(x)(0)));
  auto du = [&](auto y) {
    return s.eval<deriv::dx>(iganet::utils::TensorArray2{u, y})(0);
  };
  EXPECT_TRUE(torch::allclose((du(v + h) - du(v - h)) / (2 * h),
                              torch::full_like(u, 3), 1e-8, 1e-8));
}
} // namespace
