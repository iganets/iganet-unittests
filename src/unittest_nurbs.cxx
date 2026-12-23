/**
   @file unittests/src/unittest_nurbs.cxx

   @brief NURBS unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <iganet/iganet.h>
#include <gtest/gtest.h>

#include <sstream>

TEST(Nurbs, UniformConstructionInitializesHomogeneousWeights) {
  using Nurbs = iganet::UniformNurbs<double, 2, 2>;
  Nurbs nurbs({3});
  EXPECT_EQ(Nurbs::parDim(), 1);
  EXPECT_EQ(Nurbs::geoDim(), 2);
  EXPECT_TRUE(Nurbs::is_uniform());
  EXPECT_FALSE(Nurbs::is_nonuniform());
  EXPECT_EQ(nurbs.weights().numel(), 3);
  const auto weights = nurbs.weights();
  EXPECT_TRUE(torch::equal(
      weights, torch::ones({3}, weights.options())));
  EXPECT_TRUE(torch::equal(nurbs.weights(), nurbs.coeffs(2)));

  nurbs.weights().index_put_({1}, 2.0);
  EXPECT_DOUBLE_EQ(nurbs.coeffs(2)[1].item<double>(), 2.0);

  std::ostringstream stream;
  stream << nurbs;
  EXPECT_FALSE(stream.str().empty());
}

TEST(Nurbs, UniformConstructionSupportsExplicitHomogeneousCoefficients) {
  iganet::utils::TensorArray3 coeffs{
      torch::tensor({0., 2.}, torch::kFloat64),
      torch::tensor({1., 3.}, torch::kFloat64),
      torch::tensor({1., 4.}, torch::kFloat64)};
  iganet::UniformNurbs<double, 2, 1> nurbs({2}, coeffs, true);
  EXPECT_TRUE(torch::equal(nurbs.coeffs(0).cpu(), coeffs[0]));
  EXPECT_TRUE(torch::equal(nurbs.coeffs(1).cpu(), coeffs[1]));
  EXPECT_TRUE(torch::equal(nurbs.weights().cpu(), coeffs[2]));

  coeffs[2].fill_(9.0);
  EXPECT_FALSE(torch::equal(nurbs.weights().cpu(), coeffs[2]));
}

TEST(Nurbs, NonUniformTypeTraitsReportKnotLayout) {
  using Nurbs = iganet::NonUniformNurbs<double, 2, 1>;
  static_assert(Nurbs::geoDim() == 2);
  static_assert(Nurbs::parDim() == 1);
  EXPECT_FALSE(Nurbs::is_uniform());
  EXPECT_TRUE(Nurbs::is_nonuniform());
}


TEST(Nurbs, RationalQuarterCircleSurvivesRefinement) {
  const double w = std::sqrt(.5);
  iganet::utils::TensorArray3 coeffs{
      torch::tensor({1., w, 0.}, torch::kDouble),
      torch::tensor({0., w, 1.}, torch::kDouble),
      torch::tensor({1., w, 1.}, torch::kDouble)};
  iganet::UniformNurbs<double, 2, 2> circle({3}, coeffs, true);
  auto t = torch::linspace(0, 1, 9, circle.weights().options());
  // NURBS coefficients and evaluations are homogeneous. Project onto the plane.
  auto checkCircle = [&](const auto &curve) {
    auto h = curve.eval(t);
    auto x = *h[0] / *h[2], y = *h[1] / *h[2];
    EXPECT_TRUE(torch::allclose(x.square() + y.square(), torch::ones_like(t)));
    EXPECT_NEAR(x[4].template item<double>(), w, 1e-12);
    EXPECT_NEAR(y[4].template item<double>(), w, 1e-12);
    EXPECT_TRUE(torch::allclose(*h[2], 1 - 2 * (1 - w) * t * (1 - t)));
    return torch::stack({x, y});
  };
  auto original = checkCircle(circle);
  auto copy = circle.clone();
  copy.uniform_refine();
  EXPECT_GT(copy.weights().numel(), 3);
  EXPECT_TRUE(torch::allclose(checkCircle(copy), original));
  EXPECT_TRUE(torch::equal(circle.weights(), coeffs[2]));
}
TEST(Nurbs, WeightsAndRationalLinearValuesSurviveArchive) {
  using Curve = iganet::UniformNurbs<double, 1, 1>;
  Curve c({2});
  c.coeffs(0).copy_(torch::tensor({0., 3.}));
  c.weights().copy_(torch::tensor({1., 3.}));
  torch::serialize::OutputArchive archive;
  std::stringstream bytes;
  c.write(archive, "curve").save_to(bytes);
  torch::serialize::InputArchive input;
  input.load_from(bytes);
  Curve loaded;
  loaded.read(input, "curve");
  ASSERT_TRUE(torch::equal(loaded.weights(), c.weights()));
  auto t = torch::linspace(0, 1, 5, c.weights().options());
  auto h = loaded.eval(t);
  EXPECT_TRUE(torch::allclose(*h[0] / *h[1], 3 * t / (1 + 2 * t)));
  loaded.weights().fill_(1.);
  EXPECT_DOUBLE_EQ(c.weights()[1].item<double>(), 3.);
}
