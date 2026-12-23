// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace.hpp"

TEST_F(FunctionSpaceTest, S_geoDim1_degrees2) {
  using iganet::deriv;
  using iganet::functionspace;
  using iganet::side;
  using BSpline = iganet::UniformBSpline<real_t, 1, 2>;
  iganet::S<BSpline> functionspace({5}, iganet::init::greville, options);
  BSpline bspline({5}, iganet::init::greville, options);

  { // Interior

    auto xi = iganet::utils::to_tensorArray(
        options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r});

    // Evaluation
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::func, false>(
            xi)[0]),
        *(bspline.eval<deriv::func, false>(xi)[0])));

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::dx, false>(xi)[0]),
        *(bspline.eval<deriv::dx, false>(xi)[0])));

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::dx ^ 2, false>(
            xi)[0]),
        *(bspline.eval<deriv::dx ^ 2, false>(xi)[0])));

    // Evaluation from precomputed coefficients and basis functions
    auto knot_indices =
        functionspace.template find_knot_indices<functionspace::interior>(xi);
    auto coeff_indices =
        functionspace.template find_coeff_indices<functionspace::interior>(
            knot_indices);

    auto basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::func, false>(
                xi, knot_indices);

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::func, false>(xi)[0])));

    basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::dx, false>(
                xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dx, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dx ^ 2, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dx ^ 2, false>(xi)[0])));

    /// Evaluation of gradient (in parametric domain)
    auto grad = functionspace.template grad<functionspace::interior, false>(xi);
    auto grad_ref = bspline.grad(xi);

    for (std::size_t i = 0; i < grad.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(grad)[i], *(grad_ref)[i]));

    /// Evaluation of gradient (in physical domain)
    auto igrad = functionspace.template igrad<functionspace::interior, false>(
        functionspace, xi);
    auto igrad_ref = bspline.igrad(bspline, xi);

    for (std::size_t i = 0; i < igrad.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(igrad)[i], *(igrad_ref)[i]));

    /// Evaluation of Jacobian (in parametric domain)
    auto jac = functionspace.template jac<functionspace::interior, false>(xi);
    auto jac_ref = bspline.jac(xi);

    for (std::size_t i = 0; i < jac.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(jac)[i], *(jac_ref)[i]));

    /// Evaluation of Jacobian (in physical domain)
    auto ijac = functionspace.template ijac<functionspace::interior, false>(
        functionspace, xi);
    auto ijac_ref = bspline.ijac(bspline, xi);

    for (std::size_t i = 0; i < ijac.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(ijac)[i], *(ijac_ref)[i]));

    /// Evaluation of Hessian (in parametric domain)
    auto hess = functionspace.template hess<functionspace::interior, false>(xi);
    auto hess_ref = bspline.hess(xi);

    for (std::size_t i = 0; i < hess.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(hess)[i], *(hess_ref)[i]));

    /// Evaluation of Hessian (in physical domain)
    auto ihess = functionspace.template ihess<functionspace::interior, false>(
        functionspace, xi);
    auto ihess_ref = bspline.ihess(bspline, xi);

    for (std::size_t i = 0; i < ihess.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(ihess)[i], *(ihess_ref)[i]));
  }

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
}
