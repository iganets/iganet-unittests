// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace.hpp"

namespace {
using Curve = iganet::UniformBSpline<iganet::unittests::real_t, 1, 1>;
using Pair = iganet::FunctionSpace<std::tuple<Curve, Curve>>;

TEST_F(FunctionSpaceTest, CloneOwnsEachInteriorAndBoundary) {
  Pair source({3}, {4});
  auto before = source.to_json();
  auto copy = source.clone();
  EXPECT_EQ(copy.to_json(), before);
  copy.space<0>().coeffs(0).fill_(42);
  copy.boundary<1>().side<iganet::west>().coeffs(0).fill_(23);
  EXPECT_EQ(source.to_json(), before);
}

TEST_F(FunctionSpaceTest, SelectedAndReorderedClonesAreIndependent) {
  Pair source({3}, {4});
  auto before = source.to_json();
  auto part = source.clone<1>();
  auto swapped = source.clone<1, 0>();
  EXPECT_EQ(swapped.space<0>().ncoeffs(0), 4);
  EXPECT_EQ(swapped.space<1>().ncoeffs(0), 3);
  part.space<0>().coeffs(0).fill_(99);
  swapped.boundary<0>().side<iganet::east>().coeffs(0).zero_();
  EXPECT_EQ(source.to_json(), before);
  iganet::S<Curve> s({3});
  auto single = s.clone<0>();
  single.space().coeffs(0).zero_();
  EXPECT_FALSE(torch::equal(s.as_tensor(), single.as_tensor()));
}
} // namespace
