// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>

namespace {
TEST(InvalidInputs, RejectsMalformedNetworkDescriptions) {
  using G = iganet::IgANetGeneratorImpl<double>;
  using A = iganet::activation;
  EXPECT_THROW(G({}, {}), std::invalid_argument);
  EXPECT_THROW(G({2, 3, 1}, {{A::relu}}), std::invalid_argument);
  EXPECT_THROW(G({2, 0}, {{A::none}}), std::invalid_argument);
  EXPECT_THROW(G({2, 1}, {{}}), std::invalid_argument);
  EXPECT_THROW(G({2, 1}, {{"relu"}}), std::invalid_argument);
}
TEST(InvalidInputs, InvalidKnotSequencesAndCoefficients) {
  using Curve = iganet::NonUniformBSpline<double, 1, 1>;
  using Grid = std::array<std::vector<double>, 1>;
  for (auto &knots : std::vector<std::vector<double>>{{}, {0}, {0, 0, 1}}) {
    EXPECT_THROW((void)Curve(Grid{knots}), std::runtime_error);
  }
  for (auto &knots : std::vector<std::vector<double>>{
           {0, 0, .7, .2, 1, 1},
           {0, 0, 0, 0},
           {0, 0, std::numeric_limits<double>::quiet_NaN(), 1, 1}}) {
    EXPECT_THROW((void)Curve(Grid{knots}), std::invalid_argument);
  }
  const Grid grid{{{0, 0, .5, 1, 1}}};
  iganet::utils::TensorArray1 bad{torch::ones({2}, torch::kDouble)};
  EXPECT_THROW(Curve(grid, bad), std::invalid_argument);
  using Uniform = iganet::UniformBSpline<double, 1, 1>;
  EXPECT_THROW(Uniform({3}, std::move(bad)), std::invalid_argument);
}
TEST(InvalidInputs, MismatchedCoordinateAndKnotIndexShapes) {
  iganet::UniformBSpline<double, 2, 1, 1> surface({2, 2});
  auto x = torch::linspace(0, 1, 3, surface.coeffs(0).options());
  iganet::utils::TensorArray2 points{x, x}, wrong{x, x.reshape({3, 1})};
  auto k = surface.find_knot_indices(points);
  EXPECT_THROW(surface.eval_basfunc(wrong, k), std::invalid_argument);
  EXPECT_THROW(surface.eval_basfunc_tr(wrong, k), std::invalid_argument);
  EXPECT_THROW(surface.eval(wrong, k, surface.find_coeff_indices(k)),
               std::invalid_argument);
  EXPECT_THROW(surface.eval_tr(wrong, k, surface.find_coeff_indices(k)),
               std::invalid_argument);
  EXPECT_THROW(surface.eval_basfunc(wrong), std::invalid_argument);
}
} // namespace
