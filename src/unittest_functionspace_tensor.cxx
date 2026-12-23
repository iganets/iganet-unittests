// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace.hpp"

TEST_F(FunctionSpaceTest, BoundarySettersUseSuppliedTensor) {
  using Curve = iganet::UniformBSpline<real_t, 1, 1>;
  iganet::FunctionSpace<std::tuple<Curve, Curve>> space({3}, {4});
  auto before = space.as_tensor().clone();
  auto data = torch::arange(10, 17, before.options());
  space.boundary_from_full_tensor(data);
  EXPECT_TRUE(torch::equal(space.boundary_as_tensor(),
                           torch::tensor({10, 12, 13, 16}, before.options())));
  auto edges = torch::arange(20, 24, before.options());
  space.boundary_from_tensor(edges);
  EXPECT_TRUE(torch::equal(space.boundary_as_tensor(), edges));
  EXPECT_TRUE(torch::equal(space.as_tensor(), before));
}

TEST_F(FunctionSpaceTest, BatchedCoefficientsKeepComponentAndBatchOrder) {
  using Curve = iganet::UniformBSpline<real_t, 1, 1>;
  iganet::FunctionSpace<std::tuple<Curve, Curve>> pair({3}, {5});
  auto data = torch::arange(24, options).view({8, 3});
  pair.from_tensor(data);
  EXPECT_EQ(pair.as_tensor_size(), 8);
  EXPECT_EQ(pair.boundary_as_tensor_size(), 4);
  EXPECT_TRUE(torch::equal(pair.as_tensor(), data));
  EXPECT_TRUE(torch::equal(pair.space<0>().coeffs(0), data.narrow(0, 0, 3)));
  EXPECT_TRUE(torch::equal(pair.space<1>().coeffs(0), data.narrow(0, 3, 5)));
  auto edges = torch::stack({data[0], data[2], data[3], data[7]});
  EXPECT_TRUE(torch::equal(pair.boundary_as_tensor(), edges));
  pair.boundary_from_tensor(edges + 1);
  EXPECT_TRUE(torch::equal(pair.boundary_as_tensor(), edges + 1));
  EXPECT_TRUE(torch::equal(pair.as_tensor(), data));
  iganet::S<Curve> single({8});
  single.from_tensor(data);
  EXPECT_TRUE(torch::equal(single.as_tensor(), data));
  EXPECT_TRUE(torch::equal(single.boundary_as_tensor(),
                           torch::stack({data[0], data[7]})));
}
