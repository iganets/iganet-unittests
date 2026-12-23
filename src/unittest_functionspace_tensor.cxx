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
