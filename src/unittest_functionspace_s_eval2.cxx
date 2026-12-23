// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct S2D {
  static constexpr std::array<int64_t, 2> counts{5, 4};
  template <short_t G> using Space = S<UniformBSpline<real_t, G, 2, 3>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{
        UniformBSpline<real_t, G, 2, 3>({5, 4}, init::greville, options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(S2D, Interior, S2D);
} // namespace
} // namespace iganet::unittests

// clang-format off
  // { // Boundary

  //   iganet::UniformBSpline<real_t, 1, 2> bspline_bdrNS(
  //       {5}, iganet::init::greville, options);
  //   iganet::UniformBSpline<real_t, 1, 3> bspline_bdrEW(
  //       {4}, iganet::init::greville, options);

  //   auto xi =
  //       std::tuple{iganet::utils::to_tensorArray(options, {1.0_r, 0.2_r,
  //       0.1_r,
  //                                                          0.5_r, 0.9_r,
  //                                                          0.75_r, 0.0_r}) /*
  //                                                          west  */,
  //                  iganet::utils::to_tensorArray(options, {1.0_r, 0.2_r,
  //                  0.1_r,
  //                                                          0.5_r, 0.9_r,
  //                                                          0.75_r, 0.0_r}) /*
  //                                                          east  */,
  //                  iganet::utils::to_tensorArray(options, {0.0_r, 0.1_r,
  //                  0.2_r,
  //                                                          0.5_r, 0.75_r,
  //                                                          0.9_r, 1.0_r}) /*
  //                                                          south */,
  //                  iganet::utils::to_tensorArray(options, {0.0_r, 0.1_r,
  //                  0.2_r,
  //                                                          0.5_r, 0.75_r,
  //                                                          0.9_r, 1.0_r}) /*
  //                                                          north */};

  //   // Evaluation
  //   auto eval =
  //       functionspace.eval<functionspace::boundary, deriv::func, false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::func, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::func, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::east - 1>(eval)[0]),
  //                               torch::ones(7, options)));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::west - 1>(eval)[0]),
  //                               torch::zeros(7, options)));

  //   eval = functionspace.eval<functionspace::boundary, deriv::dx, false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::east - 1>(eval)[0]),
  //                               torch::zeros(7, options)));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::west - 1>(eval)[0]),
  //                               torch::zeros(7, options)));

  //   eval =
  //       functionspace.eval<functionspace::boundary, deriv::dx ^ 2,
  //       false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::east - 1>(eval)[0]),
  //                               torch::zeros(7, options)));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::west - 1>(eval)[0]),
  //                               torch::zeros(7, options)));

  //   eval = functionspace.eval<functionspace::boundary, deriv::dy, false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::east - 1>(eval)[0]),
  //                               torch::zeros(7, options)));

  //   EXPECT_TRUE(torch::allclose(*(std::get<side::west - 1>(eval)[0]),
  //                               torch::zeros(7, options)));

  //   eval =
  //       functionspace.eval<functionspace::boundary, deriv::dy ^ 2,
  //       false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::east - 1>(eval)[0]),
  //                               torch::zeros(7, options)));

  //   EXPECT_TRUE(torch::allclose(*(std::get<side::west - 1>(eval)[0]),
  //                               torch::zeros(7, options)));

  //   eval = functionspace
  //              .eval<functionspace::boundary, deriv::dx + deriv::dy,
  //              false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::east - 1>(eval)[0]),
  //                               torch::zeros(7, options)));
  //   EXPECT_TRUE(torch::allclose(*(std::get<side::west - 1>(eval)[0]),
  //                               torch::zeros(7, options)));

  //   // Evaluation from precomputed coefficients and basis functions
  //   auto knot_indices =
  //       functionspace.template
  //       find_knot_indices<functionspace::boundary>(xi);
  //   auto coeff_indices =
  //       functionspace.template find_coeff_indices<functionspace::boundary>(
  //           knot_indices);

  //   auto numel = [](const auto &xi) {
  //     return std::tuple{std::get<0>(xi)[0].numel(),
  //     std::get<1>(xi)[0].numel(),
  //                       std::get<2>(xi)[0].numel(),
  //                       std::get<3>(xi)[0].numel()};
  //   };
  //   auto sizes = [](const auto &xi) {
  //     return std::tuple{std::get<0>(xi)[0].sizes(),
  //     std::get<1>(xi)[0].sizes(),
  //                       std::get<2>(xi)[0].sizes(),
  //                       std::get<3>(xi)[0].sizes()};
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

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::func, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::func, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::func, false>(
  //                                std::get<side::east - 1>(xi))[0])));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::func, false>(
  //                                std::get<side::west - 1>(xi))[0])));

  //   basfunc =
  //       functionspace
  //           .template eval_basfunc<functionspace::boundary, deriv::dx,
  //           false>(
  //               xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx, false>(
  //                                std::get<side::west - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dx ^ 2, false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::west - 1>(xi))[0])));

  //   basfunc =
  //       functionspace
  //           .template eval_basfunc<functionspace::boundary, deriv::dy,
  //           false>(
  //               xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy, false>(
  //                                std::get<side::west - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dy ^ 2, false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::west - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dx + deriv::dy,
  //                                                 false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));

  //   /// Evaluation of gradient (in parametric domain)
  //   auto grad = functionspace.template grad<functionspace::boundary,
  //   false>(xi);

  //   for (std::size_t i = 0; i < std::get<0>(grad).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::north - 1>(grad)[i]),
  //         *(bspline_bdrNS.grad<false>(std::get<side::north - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::south - 1>(grad)[i]),
  //         *(bspline_bdrNS.grad<false>(std::get<side::south - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::east - 1>(grad)[i]),
  //         *(bspline_bdrEW.grad<false>(std::get<side::east - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::west - 1>(grad)[i]),
  //         *(bspline_bdrEW.grad<false>(std::get<side::west - 1>(xi))[i])));
  //   }

  //   /// Evaluation of gradient (in physical domain)
  //   auto igrad = functionspace.template igrad<functionspace::boundary,
  //   false>(
  //       functionspace, xi);

  //   for (std::size_t i = 0; i < std::get<0>(igrad).entries(); ++i) {
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::north - 1>(igrad)[i]),
  //                      *(bspline_bdrNS.igrad<false>(
  //                          bspline_bdrNS, std::get<side::north -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::south - 1>(igrad)[i]),
  //                      *(bspline_bdrNS.igrad<false>(
  //                          bspline_bdrNS, std::get<side::south -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::east - 1>(igrad)[i]),
  //                      *(bspline_bdrEW.igrad<false>(
  //                          bspline_bdrEW, std::get<side::east -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::west - 1>(igrad)[i]),
  //                      *(bspline_bdrEW.igrad<false>(
  //                          bspline_bdrEW, std::get<side::west -
  //                          1>(xi))[i])));
  //   }

  //   /// Evaluation of Jacobian (in parametric domain)
  //   auto jac = functionspace.template jac<functionspace::boundary,
  //   false>(xi);

  //   for (std::size_t i = 0; i < std::get<0>(jac).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::north - 1>(jac)[i]),
  //         *(bspline_bdrNS.jac<false>(std::get<side::north - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::south - 1>(jac)[i]),
  //         *(bspline_bdrNS.jac<false>(std::get<side::south - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::east - 1>(jac)[i]),
  //         *(bspline_bdrEW.jac<false>(std::get<side::east - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::west - 1>(jac)[i]),
  //         *(bspline_bdrEW.jac<false>(std::get<side::west - 1>(xi))[i])));
  //   }

  //   /// Evaluation of Jacobian (in physical domain)
  //   auto ijac = functionspace.template ijac<functionspace::boundary, false>(
  //       functionspace, xi);

  //   for (std::size_t i = 0; i < std::get<0>(ijac).entries(); ++i) {
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::north - 1>(ijac)[i]),
  //                      *(bspline_bdrNS.ijac<false>(
  //                          bspline_bdrNS, std::get<side::north -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::south - 1>(ijac)[i]),
  //                      *(bspline_bdrNS.ijac<false>(
  //                          bspline_bdrNS, std::get<side::south -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::east - 1>(ijac)[i]),
  //                      *(bspline_bdrEW.ijac<false>(
  //                          bspline_bdrEW, std::get<side::east -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::west - 1>(ijac)[i]),
  //                      *(bspline_bdrEW.ijac<false>(
  //                          bspline_bdrEW, std::get<side::west -
  //                          1>(xi))[i])));
  //   }

  //   /// Evaluation of Hessian (in parametric domain)
  //   auto hess = functionspace.template hess<functionspace::boundary>(xi);

  //   for (std::size_t i = 0; i < std::get<0>(hess).entries(); ++i) {
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::north - 1>(hess)[i]),
  //         *(bspline_bdrNS.hess<false>(std::get<side::north - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::south - 1>(hess)[i]),
  //         *(bspline_bdrNS.hess<false>(std::get<side::south - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::east - 1>(hess)[i]),
  //         *(bspline_bdrEW.hess<false>(std::get<side::east - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::west - 1>(hess)[i]),
  //         *(bspline_bdrEW.hess<false>(std::get<side::west - 1>(xi))[i])));
  //   }

  //   /// Evaluation of Hessian (in physical domain)
  //   auto ihess = functionspace.template ihess<functionspace::boundary,
  //   false>(
  //       functionspace, xi);

  //   for (std::size_t i = 0; i < std::get<0>(ihess).entries(); ++i) {
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::north - 1>(ihess)[i]),
  //                      *(bspline_bdrNS.ihess<false>(
  //                          bspline_bdrNS, std::get<side::north -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::south - 1>(ihess)[i]),
  //                      *(bspline_bdrNS.ihess<false>(
  //                          bspline_bdrNS, std::get<side::south -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::east - 1>(ihess)[i]),
  //                      *(bspline_bdrEW.ihess<false>(
  //                          bspline_bdrEW, std::get<side::east -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::west - 1>(ihess)[i]),
  //                      *(bspline_bdrEW.ihess<false>(
  //                          bspline_bdrEW, std::get<side::west -
  //                          1>(xi))[i])));
  //   }
  // }
// clang-format on
