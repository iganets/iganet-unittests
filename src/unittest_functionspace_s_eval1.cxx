// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct S1D {
  static constexpr std::array<int64_t, 1> counts{5};
  template <short_t G> using Space = S<UniformBSpline<real_t, G, 2>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{
        UniformBSpline<real_t, G, 2>({5}, init::greville, options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(S1D, Interior, S1D);
} // namespace
} // namespace iganet::unittests

// clang-format off
  // { // Boundary

  //   auto xi = std::tuple{std::array<torch::Tensor, 0>{},
  //                        std::array<torch::Tensor, 0>{}};

  //   // Evaluation
  //   auto eval =
  //       functionspace.eval<functionspace::boundary, deriv::func, false>(xi);

  //   EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(eval)[0],
  //                            torch::zeros(1, options)));
  //   EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(eval)[0],
  //                            torch::ones(1, options)));

  //   eval = functionspace.eval<functionspace::boundary, deriv::dx, false>(xi);

  //   EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(eval)[0],
  //                            torch::zeros(1, options)));
  //   EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(eval)[0],
  //                            torch::zeros(1, options)));

  //   eval =
  //       functionspace.eval<functionspace::boundary, deriv::dx ^ 2,
  //       false>(xi);

  //   EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(eval)[0],
  //                            torch::zeros(1, options)));
  //   EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(eval)[0],
  //                            torch::zeros(1, options)));

  //   // Evaluation from precomputed coefficients and basis functions
  //   auto knot_indices =
  //       functionspace.template
  //       find_knot_indices<functionspace::boundary>(xi);
  //   auto coeff_indices =
  //       functionspace.template find_coeff_indices<functionspace::boundary>(
  //           knot_indices);

  //   auto numel = [](const auto &xi) {
  //     return std::tuple<int64_t, int64_t>{1, 1};
  //   };
  //   auto sizes = [](const auto &xi) {
  //     return std::tuple{torch::IntArrayRef{}, torch::IntArrayRef{}};
  //   };

  //   auto basfunc =
  //       functionspace
  //           .template eval_basfunc<functionspace::boundary, deriv::func,
  //           false>(
  //               xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::allclose(*std::get<side::left - 1>(eval)[0],
  //                               torch::zeros(1, options)));
  //   EXPECT_TRUE(torch::allclose(*std::get<side::right - 1>(eval)[0],
  //                               torch::ones(1, options)));

  //   basfunc =
  //       functionspace
  //           .template eval_basfunc<functionspace::boundary, deriv::dx,
  //           false>(
  //               xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(eval)[0],
  //                            torch::zeros({}, options)));
  //   EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(eval)[0],
  //                            torch::zeros({}, options)));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dx ^ 2, false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(eval)[0],
  //                            torch::zeros({}, options)));
  //   EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(eval)[0],
  //                            torch::zeros({}, options)));

  //   /// Evaluation of gradient (in parametric domain)
  //   auto grad = functionspace.template grad<functionspace::boundary,
  //   false>(xi);

  //   for (std::size_t i = 0; i < std::get<0>(grad).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(grad)[i],
  //                              torch::zeros({1}, options)));
  //     EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(grad)[i],
  //                              torch::zeros({1}, options)));
  //   }

  //   /// Evaluation of gradient (in physical domain)
  //   auto igrad = functionspace.template igrad<functionspace::boundary,
  //   false>(
  //       functionspace, xi);

  //   for (std::size_t i = 0; i < std::get<0>(igrad).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(igrad)[i],
  //                              torch::zeros({1}, options)));
  //     EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(igrad)[i],
  //                              torch::zeros({1}, options)));
  //   }

  //   /// Evaluation of Jacobian (in parametric domain)
  //   auto jac = functionspace.template jac<functionspace::boundary,
  //   false>(xi);

  //   for (std::size_t i = 0; i < std::get<0>(jac).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(jac)[i],
  //                              torch::zeros({1}, options)));
  //     EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(jac)[i],
  //                              torch::zeros({1}, options)));
  //   }

  //   /// Evaluation of Jacobian (in physical domain)
  //   auto ijac = functionspace.template ijac<functionspace::boundary, false>(
  //       functionspace, xi);

  //   for (std::size_t i = 0; i < std::get<0>(ijac).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(ijac)[i],
  //                              torch::zeros({1}, options)));
  //     EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(ijac)[i],
  //                              torch::zeros({1}, options)));
  //   }

  //   /// Evaluation of Hessian (in parametric domain)
  //   auto hess = functionspace.template hess<functionspace::boundary,
  //   false>(xi);

  //   for (std::size_t i = 0; i < std::get<0>(hess).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(hess)[i],
  //                              torch::zeros({1}, options)));
  //     EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(hess)[i],
  //                              torch::zeros({1}, options)));
  //   }

  //   /// Evaluation of Hessian (in physical domain)
  //   auto ihess = functionspace.template ihess<functionspace::boundary,
  //   false>(
  //       functionspace, xi);

  //   for (std::size_t i = 0; i < std::get<0>(ihess).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(*std::get<side::left - 1>(ihess)[i],
  //                              torch::zeros({1}, options)));
  //     EXPECT_TRUE(torch::equal(*std::get<side::right - 1>(ihess)[i],
  //                              torch::zeros({1}, options)));
  //   }
  // }
// clang-format on
