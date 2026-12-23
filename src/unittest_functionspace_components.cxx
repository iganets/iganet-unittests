// SPDX-License-Identifier: MPL-2.0

#include <gtest/gtest.h>
#include <iganet/iganet.h>
#include <unittest_config.hpp>

namespace {
using T = iganet::unittests::real_t;
using Line = iganet::NonUniformBSpline<T, 1, 1>;
using Plane = iganet::NonUniformBSpline<T, 1, 1, 1>;
using Volume = iganet::NonUniformBSpline<T, 1, 1, 1, 1>;
using Hypervolume = iganet::NonUniformBSpline<T, 1, 1, 1, 1, 1>;
template <class Space, size_t D, size_t N>
void checkComponents(const int (&expected)[N][D]) {
  static_assert(Space::nspaces() == N);
  std::array<int64_t, D> counts;
  counts.fill(3);
  std::array<std::vector<T>, D> knots;
  knots.fill({0, 0, .5, 1, 1});
  Space byCount(counts), byKnots(knots);
  auto check = [&]<size_t I>() {
    auto &a = byCount.template space<I>();
    auto &b = byKnots.template space<I>();
    for (size_t d = 0; d < D; ++d) {
      SCOPED_TRACE(::testing::Message() << "Component " << I << " axis " << d);
      EXPECT_EQ(a.ncoeffs(d), expected[I][d]);
      EXPECT_EQ(a.degree(d), expected[I][d] == 3 ? 1 : 2);
      EXPECT_TRUE(torch::equal(a.knots(d), b.knots(d)));
    }
  };
  [&]<size_t... I>(std::index_sequence<I...>) {
    (check.template operator()<I>(), ...);
  }(std::make_index_sequence<N>{});
}
TEST(SpecializedSpace, TaylorHood) {
  checkComponents<iganet::TH<Line>>({{5}, {3}});
  checkComponents<iganet::TH<Plane>>({{5, 5}, {5, 5}, {3, 3}});
  checkComponents<iganet::TH<Volume>>(
      {{5, 5, 5}, {5, 5, 5}, {5, 5, 5}, {3, 3, 3}});
  checkComponents<iganet::TH<Hypervolume>>(
      {{5, 5, 5, 5}, {5, 5, 5, 5}, {5, 5, 5, 5}, {5, 5, 5, 5}, {3, 3, 3, 3}});
}
TEST(SpecializedSpace, Nedelec) {
  checkComponents<iganet::NE<Line>>({{4}, {3}});
  checkComponents<iganet::NE<Plane>>({{4, 5}, {5, 4}, {3, 3}});
  checkComponents<iganet::NE<Volume>>(
      {{4, 5, 5}, {5, 4, 5}, {5, 5, 4}, {3, 3, 3}});
  checkComponents<iganet::NE<Hypervolume>>(
      {{4, 5, 5, 5}, {5, 4, 5, 5}, {5, 5, 4, 5}, {5, 5, 5, 4}, {3, 3, 3, 3}});
}
TEST(SpecializedSpace, RaviartThomas) {
  checkComponents<iganet::RT<Line>>({{4}, {3}});
  checkComponents<iganet::RT<Plane>>({{4, 3}, {3, 4}, {3, 3}});
  checkComponents<iganet::RT<Volume>>(
      {{4, 3, 3}, {3, 4, 3}, {3, 3, 4}, {3, 3, 3}});
  checkComponents<iganet::RT<Hypervolume>>(
      {{4, 3, 3, 3}, {3, 4, 3, 3}, {3, 3, 4, 3}, {3, 3, 3, 4}, {3, 3, 3, 3}});
}
TEST(SpecializedSpace, HCurl) {
  checkComponents<iganet::Hcurl<Volume>>({{3, 4, 4}, {4, 3, 4}, {4, 4, 3}});
}
TEST(SpecializedSpace, Mixed) {
  checkComponents<iganet::NE_RT_DG<Plane>>({{4, 4}, {4, 3}, {3, 4}, {3, 3}});
  checkComponents<iganet::NE_RT_DG<Volume>>(
      {{4, 4, 4}, {4, 3, 3}, {3, 4, 3}, {3, 3, 4}, {3, 3, 3}});
}
TEST(SpecializedSpace, TracesOfExistingSplines) {
  std::array<std::vector<T>, 2> knots{
      {{0, 0, .25, 1, 1}, {0, 0, .125, .75, 1, 1}}};
  Plane a(knots);
  std::swap(knots[0], knots[1]);
  Plane b(knots);
  iganet::S<Plane> single(a);
  iganet::FunctionSpace<std::tuple<Plane, Plane>> pair(std::make_tuple(a, b));
  EXPECT_TRUE(torch::equal(single.boundary().side<iganet::west>().knots(0),
                           a.knots(1)));
  EXPECT_TRUE(torch::equal(pair.boundary<0>().side<iganet::west>().knots(0),
                           a.knots(1)));
  EXPECT_TRUE(torch::equal(pair.boundary<1>().side<iganet::west>().knots(0),
                           b.knots(1)));
  EXPECT_TRUE(torch::equal(single.boundary_as_tensor(),
                           pair.boundary<0>().as_tensor()));
}
} // namespace
