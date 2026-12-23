/**
   @file unittests/src/unittest_creator.cxx

   @brief Geometry creator unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <iganet/iganet.h>
#include <gtest/gtest.h>

#include <sstream>

TEST(Creator, IntervalMapsControlPointsIntoRequestedBounds) {
  iganet::UniformBSpline<double, 1, 1> spline({2});
  iganet::IntervalCreator<double> creator(2.0, 2.0, 5.0, 5.0);
  EXPECT_EQ(&creator.next(spline), &spline);
  const auto coeffs = spline.coeffs(0);
EXPECT_TRUE(torch::allclose(
    coeffs,
    torch::tensor({2., 5.}, coeffs.options())));
  std::ostringstream stream;
  stream << creator;
  EXPECT_NE(stream.str().find("x0min = 2"), std::string::npos);
}

TEST(Creator, RectangleMapsEachCoordinateIndependently) {
  iganet::UniformBSpline<double, 2, 1, 1> spline({2, 2});
  iganet::RectangleCreator<double> creator(1., 1., 3., 3., -2., -2., 4., 4.);
  creator.next(spline);
  EXPECT_DOUBLE_EQ(spline.coeffs(0).min().item<double>(), 1.0);
  EXPECT_DOUBLE_EQ(spline.coeffs(0).max().item<double>(), 3.0);
  EXPECT_DOUBLE_EQ(spline.coeffs(1).min().item<double>(), -2.0);
  EXPECT_DOUBLE_EQ(spline.coeffs(1).max().item<double>(), 4.0);
}

TEST(Creator, CuboidMapsEachCoordinateIndependently) {
  iganet::UniformBSpline<double, 3, 1, 1, 1> spline({2, 2, 2});
  iganet::CuboidCreator<double> creator(1., 1., 2., 2., 3., 3., 4., 4.,
                                        5., 5., 6., 6.);
  creator.next(spline);
  EXPECT_DOUBLE_EQ(spline.coeffs(0).min().item<double>(), 1.0);
  EXPECT_DOUBLE_EQ(spline.coeffs(0).max().item<double>(), 2.0);
  EXPECT_DOUBLE_EQ(spline.coeffs(1).min().item<double>(), 3.0);
  EXPECT_DOUBLE_EQ(spline.coeffs(1).max().item<double>(), 4.0);
  EXPECT_DOUBLE_EQ(spline.coeffs(2).min().item<double>(), 5.0);
  EXPECT_DOUBLE_EQ(spline.coeffs(2).max().item<double>(), 6.0);
}


namespace {
template <class Creator, class Spline>
void checkRanges(Creator &creator, Spline &spline) {
  std::srand(17);
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(&creator.next(spline), &spline);
    for (int d = 0; d < spline.geoDim(); ++d) {
      auto c = spline.coeffs(d);
      EXPECT_GE(c.min().template item<double>(), 0.);
      EXPECT_LE(c.min().template item<double>(), .1);
      EXPECT_GE(c.max().template item<double>(), .9 - 1e-14);
      EXPECT_LE(c.max().template item<double>(), 1. + 1e-14);
    }
  }
  std::ostringstream a, b;
  creator.pretty_print(a);
  b << creator;
  EXPECT_EQ(a.str(), b.str());
  EXPECT_NE(b.str().find("x1max = 1"), std::string::npos);
}
TEST(Creator, DefaultsStayInSamplingRanges) {
  iganet::IntervalCreator<double> interval;
  iganet::RectangleCreator<double> rectangle;
  iganet::CuboidCreator<double> cuboid;
  iganet::UniformBSpline<double, 1, 1> line({3});
  iganet::UniformBSpline<double, 2, 1, 1> plane({3, 2});
  iganet::UniformBSpline<double, 3, 1, 1, 1> volume({2, 3, 2});
  checkRanges(interval, line);
  checkRanges(rectangle, plane);
  checkRanges(cuboid, volume);
}
TEST(Creator, ReversedAndDegenerateEndpoints) {
  iganet::RectangleCreator<double> rectangle(4, 4, -2, -2, 3, 3, 3, 3);
  iganet::UniformBSpline<double, 2, 1, 1> plane({3, 2});
  rectangle.next(plane);
  auto x = plane.coeffs(0);
  EXPECT_TRUE(
      torch::equal(x, torch::tensor({-2., 1., 4., -2., 1., 4.}, x.options())));
  EXPECT_TRUE(torch::equal(plane.coeffs(1), torch::full_like(x, 3)));
}
TEST(Creator, RejectsNonfiniteBounds) {
  auto bad = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(iganet::IntervalCreator<double>(0, 0, 1, bad),
               std::invalid_argument);
  EXPECT_THROW(iganet::RectangleCreator<double>(0, 0, 1, 1, bad, 0, 1, 1),
               std::invalid_argument);
  EXPECT_THROW(
      iganet::CuboidCreator<double>(0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1,
                                    std::numeric_limits<double>::infinity()),
      std::invalid_argument);
}
} // namespace
