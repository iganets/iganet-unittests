// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>

#include <random>
namespace {
using T = iganet::unittests::real_t;
using iganet::deriv;
constexpr double tol = 128 * std::numeric_limits<T>::epsilon();
template <class Curve> void checkCurve(Curve &c) {
  auto x = torch::cat({torch::linspace(0, 1, 2, c.coeffs(0).options()),
                       torch::rand({19}, c.coeffs(0).options())});
  iganet::utils::TensorArray1 points{x};
  auto k = c.find_knot_indices(points);
  auto b = c.eval_basfunc(points);
  EXPECT_TRUE(b.ge(-tol).all().template item<bool>());
  EXPECT_TRUE(torch::allclose(b.sum(0), torch::ones_like(x), 0, tol));
  auto d = c.template eval_basfunc<deriv::dx>(points);
  EXPECT_TRUE(torch::allclose(d.sum(0), torch::zeros_like(x), 0, 4 * tol));
  EXPECT_TRUE(torch::allclose(c.eval_basfunc_tr(x), b.t(), tol, tol));
  c.coeffs(0).uniform_(-2, 2);
  auto y = c.eval(x);
  auto indexed = c.eval(points, k, c.find_coeff_indices(k));
  auto fast = c.template eval<deriv::func, true>(points);
  EXPECT_TRUE(torch::allclose(y(0), indexed(0), tol, tol));
  EXPECT_TRUE(torch::allclose(y(0), fast(0), tol, tol));
  auto refined = c.clone();
  refined.uniform_refine();
  EXPECT_TRUE(torch::allclose(y(0), refined.eval(x)(0), tol, tol));
  auto original = c.coeffs(0).clone();
  refined.coeffs(0).fill_(10);
  EXPECT_TRUE(torch::equal(c.coeffs(0), original));
  if constexpr (Curve::is_nonuniform()) {
    c.insert_knots({torch::tensor({.375, .75}, x.options())});
    EXPECT_TRUE(torch::allclose(y(0), c.eval(x)(0), tol, tol));
  }
}
template <int Degree> void generatedCurves() {
  std::mt19937 rng(279 + Degree);
  std::uniform_real_distribution<T> jitter(-.04, .04);
  for (int i = 0; i < 6; ++i) {
    SCOPED_TRACE(::testing::Message()
                 << "degree " << Degree << " iteration " << i);
    iganet::UniformBSpline<T, 1, Degree> uniform({Degree + 2 + i});
    checkCurve(uniform);
    std::vector<T> knots(Degree + 1, 0);
    for (T location : {T(.2), T(.5), T(.85)})
      knots.push_back(location + jitter(rng));
    knots.insert(knots.end(), Degree + 1, 1);
    iganet::NonUniformBSpline<T, 1, Degree> nonuniform(std::array{knots});
    checkCurve(nonuniform);
  }
}
TEST(BSplineProperties, RandomizedKnotSpansAndControlPoints) {
  torch::manual_seed(279);
  generatedCurves<1>();
  generatedCurves<2>();
  generatedCurves<3>();
}
TEST(BSplineProperties, TensorProductPartitionAndDerivatives) {
  torch::manual_seed(280);
  iganet::UniformBSpline<T, 2, 2, 3> surface({5, 7});
  auto opts = surface.coeffs(0).options();
  iganet::utils::TensorArray2 x{torch::rand({29}, opts),
                                torch::rand({29}, opts)};
  auto basis = surface.eval_basfunc(x);
  EXPECT_TRUE(basis.ge(-tol).all().item<bool>());
  EXPECT_TRUE(torch::allclose(basis.sum(0), torch::ones_like(x[0]), 0, tol));
  auto zeros = torch::zeros_like(x[0]);
  EXPECT_TRUE(torch::allclose(surface.eval_basfunc<deriv::dx>(x).sum(0), zeros,
                              0, tol));
  EXPECT_TRUE(torch::allclose(surface.eval_basfunc<deriv::dy>(x).sum(0), zeros,
                              0, tol));
}
} // namespace
