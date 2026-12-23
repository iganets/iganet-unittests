// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>

namespace {
template <class T> void verifyPrecision() {
  constexpr double tol = 64 * std::numeric_limits<T>::epsilon();
  using Curve = iganet::NonUniformBSpline<T, 1, 2>;
  Curve curve({{{0, 0, 0, .25, 1, 1, 1}}});
  auto opts = curve.coeffs(0).options();
  // Blossom coefficients for f(t) = t^2 - t + 1 at adjacent knots.
  curve.coeffs(0).copy_(torch::tensor({1., .875, .625, 1.}, opts));
  auto t = torch::linspace(0, 1, 33, opts);
  auto y = curve.eval(t);
  auto d = curve.template eval<iganet::deriv::dx>(t);
  EXPECT_EQ(y(0).scalar_type(), iganet::dtype_v<T>);
  EXPECT_TRUE(torch::allclose(y(0), t.square() - t + 1, tol, tol));
  EXPECT_TRUE(torch::allclose(d(0), 2 * t - 1, tol, tol));
  auto refined = curve.clone();
  refined.uniform_refine();
  EXPECT_TRUE(torch::allclose(refined.eval(t)(0), y(0), tol, tol));
  auto doc = refined.to_xml();
  Curve loaded;
  loaded.from_xml(doc);
  EXPECT_EQ(loaded.dtype(), iganet::dtype_v<T>);
  EXPECT_TRUE(torch::equal(loaded.coeffs(0), refined.coeffs(0)));
  EXPECT_TRUE(torch::equal(loaded.knots(0), refined.knots(0)));
}
TEST(Precision, FloatSpline) { verifyPrecision<float>(); }
TEST(Precision, DoubleSpline) { verifyPrecision<double>(); }
TEST(Precision, CoefficientConversion) {
  iganet::UniformBSpline<double, 1, 2> original({4});
  original.coeffs(0).copy_(torch::tensor({.1, .2, -.3, 1.1}, torch::kDouble));
  auto single = original.to<float>();
  auto restored = single.to<double>();
  EXPECT_EQ(single.dtype(), torch::kFloat);
  EXPECT_EQ(restored.dtype(), torch::kDouble);
  EXPECT_TRUE(
      torch::equal(restored.coeffs(0),
                   original.coeffs(0).to(torch::kFloat).to(torch::kDouble)));
  auto x = torch::linspace(0, 1, 31, original.coeffs(0).options());
  EXPECT_TRUE(torch::allclose(
      original.eval(x)(0),
      single.eval(x.to(torch::kFloat))(0).to(torch::kDouble), 1e-6, 1e-6));
}
} // namespace
