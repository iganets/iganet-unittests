// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace.hpp"

namespace iganet::unittests {
namespace {
using Curve = UniformBSpline<real_t, 1, 1>;
template <class Space> void checkInvalidCoefficients(Space &s) {
  auto original = s.to_json();
  auto opts = s.as_tensor().options();
  auto n = s.spaces_as_tensor_size();
  auto b = s.boundary_as_tensor_size();
  for (auto size : {n - 1, n + 1}) {
    auto bad = torch::zeros({size}, opts);
    EXPECT_THROW(s.spaces_from_tensor(bad), std::invalid_argument);
    EXPECT_THROW(s.boundary_from_full_tensor(bad), std::invalid_argument);
    EXPECT_THROW(s.from_tensor(bad), std::invalid_argument);
    EXPECT_EQ(s.to_json(), original);
  }
  for (auto size : {b - 1, b + 1})
    EXPECT_THROW(s.boundary_from_tensor(torch::zeros({size}, opts)),
                 std::invalid_argument);
  EXPECT_THROW(s.from_tensor(torch::Tensor{}), std::invalid_argument);
  EXPECT_THROW(s.from_tensor(torch::zeros({}, opts)), std::invalid_argument);
  EXPECT_THROW(s.from_tensor(torch::zeros({n, 0}, opts)), std::invalid_argument);
  EXPECT_THROW(s.from_tensor(torch::zeros({n, 2, 2}, opts)),
               std::invalid_argument);
  EXPECT_EQ(s.to_json(), original);
}
TEST_F(FunctionSpaceTest, InvalidSizesLeaveComponentsIntact) {
  FunctionSpace<std::tuple<Curve, Curve>> pair({3}, {5});
  checkInvalidCoefficients(pair);
  S<Curve> single({4});
  checkInvalidCoefficients(single);
}

TEST_F(FunctionSpaceTest, RejectMismatchedPointsAndIndices) {
  S<UniformBSpline<real_t, 1, 1, 1>> s({3, 4});
  auto x = evaluationPoints<2>(options);
  auto k = s.find_knot_indices(x);
  k[1] = k[1].narrow(0, 0, 3);
  EXPECT_THROW(s.eval(x, k), std::invalid_argument);
  x[1] = x[1].narrow(0, 0, 3);
  EXPECT_THROW(s.eval(x, k), std::invalid_argument);
}
TEST_F(FunctionSpaceTest, OptimizedEvaluationRejectsBatchedCoefficients) {
  S<Curve> s({3});
  s.from_tensor(torch::ones({3, 2}, options));
  auto x = evaluationPoints<1>(options);
  EXPECT_THROW((s.eval<functionspace::interior, deriv::func, true>(x)),
               std::runtime_error);
}
TEST_F(FunctionSpaceTest, RejectUnsupportedCurlDimension) {
  using Grid = UniformBSpline<real_t, 1, 1, 1, 1, 1>;
  FunctionSpace<std::tuple<Grid, Grid, Grid, Grid>> v(
      {2, 2, 2, 2}, {2, 2, 2, 2}, {2, 2, 2, 2}, {2, 2, 2, 2});
  EXPECT_THROW(v.curl(evaluationPoints<4>(options)), std::runtime_error);
}
} // namespace
} // namespace iganet::unittests
