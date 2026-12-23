// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

namespace iganet::unittests {
namespace {
TEST_F(FunctionSpaceTest, MixedPrecisionValuesDerivativesAndTraces) {
  using Space = RT<NonUniformBSpline<double, 1, 1, 1>>;
  Space original({4, 5});
  assignFields(original);
  original.boundary_from_full_tensor(original.as_tensor());
  auto converted = original.to<float>();
  auto restored = converted.to<double>();
  utils::TensorArray2 x{
      torch::tensor({0., 0.125, 0.5, 0.875, 1.}, Options<double>{}),
      torch::tensor({1., 0.875, 0.5, 0.125, 0.}, Options<double>{})};
  utils::TensorArray2 xf{x[0].to(torch::kFloat), x[1].to(torch::kFloat)};
  auto xi = perComponent<Space>(xf);
  auto values = converted.eval(xi);
  auto derivatives = converted.grad_all(xi);
  auto compare = [](const torch::Tensor &actual,
                    const torch::Tensor &expected) {
    constexpr double tol = 256 * std::numeric_limits<float>::epsilon();
    ASSERT_EQ(actual.scalar_type(), torch::kFloat);
    ASSERT_EQ(actual.sizes(), expected.sizes());
    EXPECT_TRUE(torch::allclose(actual.to(torch::kDouble), expected, tol, tol));
  };
  forEachIndex<Space::nspaces()>([&]<std::size_t I>() {
    compare(*std::get<I>(values)[0], field(I, x));
    for (std::size_t d = 0; d < 2; ++d)
      compare(*std::get<I>(derivatives)[d], partial(I, d, x));
  });
  compare(converted.boundary_as_tensor(), original.boundary_as_tensor());
  EXPECT_EQ(restored.as_tensor().scalar_type(), torch::kDouble);
  EXPECT_TRUE(
      torch::allclose(restored.as_tensor(), original.as_tensor(), 1e-6, 1e-6));
}
} // namespace
} // namespace iganet::unittests
