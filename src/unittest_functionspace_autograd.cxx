// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
using Curve = UniformBSpline<real_t, 1, 1>;

TEST_F(FunctionSpaceTest, BackpropagateValuesAndDerivatives) {
  S<UniformBSpline<real_t, 1, 2>> s({3});
  auto c = torch::tensor({1.0_r, 2.0_r, 5.0_r}, options).requires_grad_();
  s.from_tensor(c);
  auto t = torch::tensor({0.125_r, 0.25_r, 0.625_r}, options).requires_grad_();
  utils::TensorArray1 x{t};
  auto value = s.eval(x);
  auto derivative = s.grad(x);
  (*value[0] + 2 * *derivative[0]).sum().backward();
  ASSERT_TRUE(c.grad().defined());
  ASSERT_TRUE(t.grad().defined());
  // u(t)=1+2t+2t^2. The loss is the sum of u+2u'.
  expectField(t.grad(), 10 + 4 * t);
  auto basis = torch::stack({(1 - t).square(), 2 * t * (1 - t), t.square()});
  auto dBasis = torch::stack({2 * t - 2, 2 - 4 * t, 2 * t});
  expectField(c.grad(), (basis + 2 * dBasis).sum(1));
}

TEST_F(FunctionSpaceTest, ComponentGradientsRespectOffsets) {
  FunctionSpace<std::tuple<Curve, Curve>> pair({2}, {3});
  auto c = torch::arange(5, options).requires_grad_();
  pair.from_tensor(c);
  utils::TensorArray1 x{torch::tensor({0.25_r}, options)};
  auto xi = std::make_tuple(x, x);
  auto k = pair.find_knot_indices(xi);
  auto basis = pair.eval_basfunc(xi, k);
  auto value =
      pair.eval_from_precomputed(basis, pair.find_coeff_indices(k), xi);
  (*std::get<0>(value)[0] + 3 * *std::get<1>(value)[0]).sum().backward();
  ASSERT_TRUE(c.grad().defined());
  expectField(c.grad(),
              torch::tensor({0.75_r, 0.25_r, 1.5_r, 1.5_r, 0.0_r}, options));
}

TEST_F(FunctionSpaceTest, TraceGradientOnlyReachesFaceCoefficients) {
  S<UniformBSpline<real_t, 1, 1, 1>> s({3, 2});
  auto c = torch::arange(6, options).requires_grad_();
  s.from_tensor(c);
  utils::TensorArray1 t{torch::tensor({0.25_r}, options)};
  auto faces = s.eval<functionspace::boundary>(std::make_tuple(t, t, t, t));
  std::get<0>(faces)[0]->sum().backward();
  ASSERT_TRUE(c.grad().defined());
  expectField(
      c.grad(),
      torch::tensor({0.75_r, 0.0_r, 0.0_r, 0.25_r, 0.0_r, 0.0_r}, options));
}
} // namespace
} // namespace iganet::unittests
