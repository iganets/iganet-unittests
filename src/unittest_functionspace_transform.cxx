// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace.hpp"

TEST_F(FunctionSpaceTest, TransformUpdatesEndpoints) {
  iganet::S<iganet::UniformBSpline<real_t, 1, 1>> space({3});
  space.transform([](const std::array<real_t, 1> x) {
    return std::array<real_t, 1>{x[0] + 4};
  });
  auto opts = space.as_tensor().options();
  EXPECT_TRUE(
      torch::equal(space.as_tensor(), torch::tensor({4., 4.5, 5.}, opts)));
  EXPECT_TRUE(
      torch::equal(space.boundary_as_tensor(), torch::tensor({4., 5.}, opts)));
}
