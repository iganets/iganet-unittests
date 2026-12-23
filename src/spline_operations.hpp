// SPDX-License-Identifier: MPL-2.0
#pragma once
#include <gtest/gtest.h>
#include <iganet/iganet.h>
#include <numbers>

namespace iganet::unittests {
template <class Curve> void checkCurveOperations(Curve &curve) {
  using T = typename Curve::value_type;
  using Pair = std::array<T, 2>;
  curve.template transform<1>(
      [](auto p) { return std::array<T, 1>{2 * p[0] + 1}; }, {1});
  // transform samples the control grid uniformly, even for uneven knots.
  EXPECT_TRUE(torch::allclose(
      curve.coeffs(1),
      torch::linspace(1, 3, curve.ncoeffs(0), curve.coeffs(0).options())));
  if (curve.is_nonuniform())
    curve.coeffs(1).detach().copy_(2 * curve.coeffs(0) + 1);
  auto x = curve.coeffs(0).clone(), y = curve.coeffs(1).clone();
  EXPECT_TRUE(torch::allclose(y, 2 * x + 1));
  auto [lo, hi] = curve.boundingBox();
  EXPECT_TRUE(torch::equal(lo, torch::tensor({0., 1.}, x.options())));
  EXPECT_TRUE(torch::equal(hi, torch::tensor({1., 3.}, x.options())));
  auto moved = curve.translate({-1, 2});
  auto delta = curve.diff(moved);
  EXPECT_TRUE(torch::equal(delta.coeffs(0), torch::ones_like(x)));
  EXPECT_TRUE(torch::equal(delta.coeffs(1), torch::full_like(y, -2)));
  EXPECT_TRUE(
      torch::equal(curve.abs_diff(moved).coeffs(1), torch::full_like(y, 2)));
  auto partial = curve.diff(moved, 1);
  EXPECT_TRUE(torch::equal(partial.coeffs(0), x));
  auto scaled = curve.scale(2, 0);
  EXPECT_TRUE(torch::equal(scaled.coeffs(0), 2 * x));
  EXPECT_TRUE(torch::equal(scaled.coeffs(1), y));
  EXPECT_TRUE(torch::equal(curve.scale(Pair{2, 3}).coeffs(1), 3 * y));
  auto rotated = curve.rotate(std::numbers::pi_v<T> / 2);
  EXPECT_TRUE(torch::allclose(rotated.coeffs(0), -y, 1e-5, 1e-6));
  EXPECT_TRUE(torch::allclose(rotated.coeffs(1), x, 1e-5, 1e-6));
  EXPECT_TRUE(torch::equal(curve.coeffs(0), x));
  EXPECT_TRUE(torch::equal(curve.coeffs(1), y));
  auto work = curve.clone();
  EXPECT_EQ(&(work += moved), &work);
  EXPECT_TRUE(torch::equal(work.coeffs(1), 2 * y + 2));
  work -= moved;
  work *= T(2);
  work *= Pair{3, 4};
  EXPECT_TRUE(torch::allclose(work.coeffs(0), 6 * x));
  EXPECT_TRUE(torch::allclose(work.coeffs(1), 8 * y));
  work /= T(2);
  work /= Pair{3, 4};
  EXPECT_TRUE(torch::allclose(work.as_tensor(), curve.as_tensor()));
  auto t = torch::tensor({0.125, 0.875}, x.options());
  auto n = curve.nv(t);
  EXPECT_TRUE(torch::allclose(*n[0], torch::full_like(t, 2)));
  EXPECT_TRUE(torch::allclose(*n[1], -torch::ones_like(t)));
  auto k = curve.find_knot_indices(utils::TensorArray1{t});
  auto indexed =
      curve.nv(utils::TensorArray1{t}, k, curve.find_coeff_indices(k));
  EXPECT_TRUE(torch::equal(*indexed[0], *n[0]));
}
} // namespace iganet::unittests
