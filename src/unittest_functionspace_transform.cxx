// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"
#include <numbers>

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

namespace iganet::unittests {
namespace {
template <class Space> void checkPlanarTransforms(Space &space) {
  space.scale(2, 0)
      .scale(std::array<real_t, 2>{3, 4})
      .translate(std::array<real_t, 2>{1, 2});
  space.rotate(std::numbers::pi_v<real_t> / 2);
  forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
    auto &s = space.template space<I>();
    auto x = s.greville();
    expectField(s.coeffs(0), -4 * x[1] - 2);
    expectField(s.coeffs(1), 6 * x[0] + 1);
    auto &face = space.template boundary<I>().template side<west>();
    expectField(face.coeffs(0), -4 * face.greville()[0] - 2);
    expectField(face.coeffs(1), torch::ones_like(face.coeffs(1)));
  });
}

TEST_F(FunctionSpaceTest, PlanarTransformsUpdateEveryTraceGrid) {
  using Grid = UniformBSpline<real_t, 2, 1, 1>;
  S<Grid> single({3, 4});
  FunctionSpace<std::tuple<Grid, Grid>> pair({3, 4}, {4, 5});
  checkPlanarTransforms(single);
  checkPlanarTransforms(pair);
}

TEST_F(FunctionSpaceTest, RotationAboutFirstAxis) {
  S<UniformBSpline<real_t, 3, 1, 1, 1>> space({3, 3, 3});
  space.rotate({std::numbers::pi_v<real_t> / 2, 0, 0});
  auto &s = space.space();
  auto x = s.greville();
  expectField(s.coeffs(0), x[0]);
  expectField(s.coeffs(1), -x[2]);
  expectField(s.coeffs(2), x[1]);
  auto &face = space.boundary().side<west>();
  expectField(face.coeffs(1), -face.greville()[1]);
  expectField(face.coeffs(2), face.greville()[0]);
}
} // namespace
} // namespace iganet::unittests
