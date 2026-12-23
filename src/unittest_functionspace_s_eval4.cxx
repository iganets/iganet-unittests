// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace.hpp"

TEST_F(FunctionSpaceTest, S_geoDim1_degrees2341) {
  using iganet::deriv;
  using iganet::functionspace;
  using iganet::side;
  using BSpline = iganet::UniformBSpline<real_t, 1, 2, 3, 4, 1>;
  using Geometry = iganet::UniformBSpline<real_t, 4, 2, 3, 4, 1>;
  iganet::S<BSpline> functionspace({5, 4, 7, 3}, iganet::init::greville,
                                   options);
  iganet::S<Geometry> S_geometry({5, 4, 7, 3}, iganet::init::greville, options);
  BSpline bspline({5, 4, 7, 3}, iganet::init::greville, options);
  Geometry geometry({5, 4, 7, 3}, iganet::init::greville, options);

  { // Interior

    auto xi = iganet::utils::to_tensorArray(
        options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r} /* u */,
        {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r} /* v */,
        {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r, 0.1_r} /* w */,
        {0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r, 0.1_r} /* t */);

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

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::dy, false>(xi)[0]),
        *(bspline.eval<deriv::dy, false>(xi)[0])));

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::dy ^ 2, false>(
            xi)[0]),
        *(bspline.eval<deriv::dy ^ 2, false>(xi)[0])));

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::dz, false>(xi)[0]),
        *(bspline.eval<deriv::dz, false>(xi)[0])));

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::dz ^ 2, false>(
            xi)[0]),
        *(bspline.eval<deriv::dz ^ 2, false>(xi)[0])));

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::dt, false>(xi)[0]),
        *(bspline.eval<deriv::dt, false>(xi)[0])));

    EXPECT_TRUE(torch::equal(
        *(functionspace.eval<functionspace::interior, deriv::dt ^ 2, false>(
            xi)[0]),
        *(bspline.eval<deriv::dt ^ 2, false>(xi)[0])));

    EXPECT_TRUE(
        torch::equal(*(functionspace.eval<functionspace::interior,
                                          deriv::dx + deriv::dy, false>(xi)[0]),
                     *(bspline.eval<deriv::dx + deriv::dy, false>(xi)[0])));

    EXPECT_TRUE(
        torch::equal(*(functionspace.eval<functionspace::interior,
                                          deriv::dx + deriv::dz, false>(xi)[0]),
                     *(bspline.eval<deriv::dx + deriv::dz, false>(xi)[0])));

    EXPECT_TRUE(
        torch::equal(*(functionspace.eval<functionspace::interior,
                                          deriv::dx + deriv::dt, false>(xi)[0]),
                     *(bspline.eval<deriv::dx + deriv::dt, false>(xi)[0])));

    EXPECT_TRUE(
        torch::equal(*(functionspace.eval<functionspace::interior,
                                          deriv::dy + deriv::dz, false>(xi)[0]),
                     *(bspline.eval<deriv::dy + deriv::dz, false>(xi)[0])));

    EXPECT_TRUE(
        torch::equal(*(functionspace.eval<functionspace::interior,
                                          deriv::dy + deriv::dt, false>(xi)[0]),
                     *(bspline.eval<deriv::dy + deriv::dt, false>(xi)[0])));

    EXPECT_TRUE(
        torch::equal(*(functionspace.eval<functionspace::interior,
                                          deriv::dz + deriv::dt, false>(xi)[0]),
                     *(bspline.eval<deriv::dz + deriv::dt, false>(xi)[0])));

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

    basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::dy, false>(
                xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dy, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dy ^ 2, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dy ^ 2, false>(xi)[0])));

    basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::dz, false>(
                xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dz, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dz ^ 2, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dz ^ 2, false>(xi)[0])));

    basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::dt, false>(
                xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dt, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dt ^ 2, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dt ^ 2, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dx + deriv::dy, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dx + deriv::dy, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dx + deriv::dz, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dx + deriv::dz, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dx + deriv::dt, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dx + deriv::dt, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dy + deriv::dz, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dy + deriv::dz, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dy + deriv::dt, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dy + deriv::dt, false>(xi)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dz + deriv::dt, false>(
        xi, knot_indices);
    EXPECT_TRUE(torch::equal(
        *(functionspace.eval_from_precomputed<functionspace::interior>(
            basfunc, coeff_indices, xi[0].numel(), xi[0].sizes())[0]),
        *(bspline.eval<deriv::dz + deriv::dt, false>(xi)[0])));

    /// Evaluation of gradient (in parametric domain)
    auto grad = functionspace.template grad<functionspace::interior, false>(xi);
    auto grad_ref = bspline.grad(xi);

    for (std::size_t i = 0; i < grad.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(grad)[i], *(grad_ref)[i]));

    /// Evaluation of gradient (in physical domain)
    auto igrad = functionspace.template igrad<functionspace::interior, false>(
        S_geometry, xi);
    auto igrad_ref = bspline.igrad(geometry, xi);

    for (std::size_t i = 0; i < igrad.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(igrad)[i], *(igrad_ref)[i]));

    /// Evaluation of Jacobian (in parametric domain)
    auto jac = functionspace.template jac<functionspace::interior, false>(xi);
    auto jac_ref = bspline.jac(xi);

    for (std::size_t i = 0; i < jac.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(jac)[i], *(jac_ref)[i]));

    /// Evaluation of Jacobian (in physical domain)
    auto ijac = functionspace.template ijac<functionspace::interior, false>(
        S_geometry, xi);
    auto ijac_ref = bspline.ijac(geometry, xi);

    for (std::size_t i = 0; i < ijac.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(ijac)[i], *(ijac_ref)[i]));

    /// Evaluation of Hessian (in parametric domain)
    auto hess = functionspace.template hess<functionspace::interior, false>(xi);
    auto hess_ref = bspline.hess(xi);

    for (std::size_t i = 0; i < hess.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(hess)[i], *(hess_ref)[i]));

    /// Evaluation of Hessian (in physical domain)
    auto ihess = functionspace.template ihess<functionspace::interior, false>(
        S_geometry, xi);
    auto ihess_ref = bspline.ihess(geometry, xi);

    for (std::size_t i = 0; i < ihess.entries(); ++i)
      EXPECT_TRUE(torch::equal(*(ihess)[i], *(ihess_ref)[i]));
  }

  // { // Boundary

  //   iganet::UniformBSpline<real_t, 1, 2, 4, 1> bspline_bdrNS(
  //       {5, 7, 3}, iganet::init::greville, options);
  //   iganet::UniformBSpline<real_t, 1, 3, 4, 1> bspline_bdrEW(
  //       {4, 7, 3}, iganet::init::greville, options);
  //   iganet::UniformBSpline<real_t, 1, 2, 3, 1> bspline_bdrFB(
  //       {5, 4, 3}, iganet::init::greville, options);
  //   iganet::UniformBSpline<real_t, 1, 2, 3, 4> bspline_bdrSE(
  //       {5, 4, 7}, iganet::init::greville, options);
  //   iganet::UniformBSpline<real_t, 4, 2, 4, 1> geometry_bdrNS(
  //       {5, 7, 3}, iganet::init::greville, options);
  //   iganet::UniformBSpline<real_t, 4, 3, 4, 1> geometry_bdrEW(
  //       {4, 7, 3}, iganet::init::greville, options);
  //   iganet::UniformBSpline<real_t, 4, 2, 3, 1> geometry_bdrFB(
  //       {5, 4, 3}, iganet::init::greville, options);
  //   iganet::UniformBSpline<real_t, 4, 2, 3, 4> geometry_bdrSE(
  //       {5, 4, 7}, iganet::init::greville, options);

  //   auto xi = std::tuple{
  //       iganet::utils::to_tensorArray(
  //           options, {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r} /* v
  //           */, {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r, 0.1_r} /* w */,
  //           {0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r,
  //            0.1_r} /* t */) /* west  */,
  //       iganet::utils::to_tensorArray(
  //           options, {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r} /* v
  //           */, {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r, 0.1_r} /* w */,
  //           {0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r,
  //            0.1_r} /* t */) /* east  */,
  //       iganet::utils::to_tensorArray(
  //           options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r} /* u
  //           */, {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r, 0.1_r} /* w */,
  //           {0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r,
  //            0.1_r} /* t */) /* south */,
  //       iganet::utils::to_tensorArray(
  //           options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r} /* u
  //           */, {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r, 0.1_r} /* w */,
  //           {0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r,
  //            0.1_r} /* t */) /* north */,
  //       iganet::utils::to_tensorArray(
  //           options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r} /* u
  //           */, {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r} /* v */,
  //           {0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r,
  //            0.1_r} /* t */) /* front */,
  //       iganet::utils::to_tensorArray(
  //           options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r} /* u
  //           */, {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r} /* v */,
  //           {0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r,
  //            0.1_r} /* t */) /* back  */,
  //       iganet::utils::to_tensorArray(
  //           options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r} /* u
  //           */, {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r} /* v */,
  //           {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r,
  //            0.1_r} /* w */) /* stime */,
  //       iganet::utils::to_tensorArray(
  //           options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r} /* u
  //           */, {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r} /* v */,
  //           {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r,
  //            0.1_r} /* w */) /* etime */};

  //   // Evaluation
  //   auto eval =
  //       functionspace.eval<functionspace::boundary, deriv::func, false>(xi);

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::func, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::func, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::func, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::func, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace.eval<functionspace::boundary, deriv::dx, false>(xi);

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval =
  //       functionspace.eval<functionspace::boundary, deriv::dx ^ 2,
  //       false>(xi);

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace.eval<functionspace::boundary, deriv::dy, false>(xi);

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval =
  //       functionspace.eval<functionspace::boundary, deriv::dy ^ 2,
  //       false>(xi);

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace.eval<functionspace::boundary, deriv::dz, false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz, false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval =
  //       functionspace.eval<functionspace::boundary, deriv::dz ^ 2,
  //       false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace.eval<functionspace::boundary, deriv::dt, false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dt, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dt, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dt, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dt, false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dt, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dt, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dt, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dt, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval =
  //       functionspace.eval<functionspace::boundary, deriv::dt ^ 2,
  //       false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace
  //              .eval<functionspace::boundary, deriv::dx + deriv::dz,
  //              false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace
  //              .eval<functionspace::boundary, deriv::dx + deriv::dt,
  //              false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace
  //              .eval<functionspace::boundary, deriv::dy + deriv::dz,
  //              false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace
  //              .eval<functionspace::boundary, deriv::dy + deriv::dt,
  //              false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   eval = functionspace
  //              .eval<functionspace::boundary, deriv::dz + deriv::dt,
  //              false>(xi);

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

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
  //                       std::get<3>(xi)[0].numel(),
  //                       std::get<4>(xi)[0].numel(),
  //                       std::get<5>(xi)[0].numel(),
  //                       std::get<6>(xi)[0].numel(),
  //                       std::get<7>(xi)[0].numel()};
  //   };
  //   auto sizes = [](const auto &xi) {
  //     return std::tuple{std::get<0>(xi)[0].sizes(),
  //     std::get<1>(xi)[0].sizes(),
  //                       std::get<2>(xi)[0].sizes(),
  //                       std::get<3>(xi)[0].sizes(),
  //                       std::get<4>(xi)[0].sizes(),
  //                       std::get<5>(xi)[0].sizes(),
  //                       std::get<6>(xi)[0].sizes(),
  //                       std::get<7>(xi)[0].sizes()};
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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::func, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::func, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::func, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::func, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx ^ 2, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy ^ 2, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc =
  //       functionspace
  //           .template eval_basfunc<functionspace::boundary, deriv::dz,
  //           false>(
  //               xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz, false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dz ^ 2, false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz ^ 2, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc =
  //       functionspace
  //           .template eval_basfunc<functionspace::boundary, deriv::dt,
  //           false>(
  //               xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dt, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dt, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dt, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dt, false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dt, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dt, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dt, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dt, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dt ^ 2, false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dt ^ 2, false>(
  //                                std::get<side::etime - 1>(xi))[0])));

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
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dy,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dx + deriv::dz,
  //                                                 false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dz,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dx + deriv::dt,
  //                                                 false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dx + deriv::dt,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dy + deriv::dz,
  //                                                 false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy + deriv::dz,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dy + deriv::dt,
  //                                                 false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dy + deriv::dt,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

  //   basfunc = functionspace.template eval_basfunc<functionspace::boundary,
  //                                                 deriv::dz + deriv::dt,
  //                                                 false>(
  //       xi, knot_indices);
  //   eval =
  //       functionspace.template
  //       eval_from_precomputed<functionspace::boundary>(
  //           basfunc, coeff_indices, numel(xi), sizes(xi));

  //   EXPECT_TRUE(torch::equal(*(std::get<side::north - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::north - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::south - 1>(eval)[0]),
  //                            *(bspline_bdrNS.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::south - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::east - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::east - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::west - 1>(eval)[0]),
  //                            *(bspline_bdrEW.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::west - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::front - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::front - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::back - 1>(eval)[0]),
  //                            *(bspline_bdrFB.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::back - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::stime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::stime - 1>(xi))[0])));
  //   EXPECT_TRUE(torch::equal(*(std::get<side::etime - 1>(eval)[0]),
  //                            *(bspline_bdrSE.eval<deriv::dz + deriv::dt,
  //                            false>(
  //                                std::get<side::etime - 1>(xi))[0])));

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
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::front - 1>(grad)[i]),
  //         *(bspline_bdrFB.grad<false>(std::get<side::front - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::back - 1>(grad)[i]),
  //         *(bspline_bdrFB.grad<false>(std::get<side::back - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::stime - 1>(grad)[i]),
  //         *(bspline_bdrSE.grad<false>(std::get<side::stime - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::etime - 1>(grad)[i]),
  //         *(bspline_bdrSE.grad<false>(std::get<side::etime - 1>(xi))[i])));
  //   }

  //   /// Evaluation of gradient (in physical domain)
  //   auto igrad = functionspace.template igrad<functionspace::boundary,
  //   false>(
  //       S_geometry, xi);

  //   for (std::size_t i = 0; i < std::get<0>(igrad).entries(); ++i) {
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::north - 1>(igrad)[i]),
  //                      *(bspline_bdrNS.igrad<false>(
  //                          geometry_bdrNS, std::get<side::north -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::south - 1>(igrad)[i]),
  //                      *(bspline_bdrNS.igrad<false>(
  //                          geometry_bdrNS, std::get<side::south -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::east - 1>(igrad)[i]),
  //                      *(bspline_bdrEW.igrad<false>(
  //                          geometry_bdrEW, std::get<side::east -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::west - 1>(igrad)[i]),
  //                      *(bspline_bdrEW.igrad<false>(
  //                          geometry_bdrEW, std::get<side::west -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::front - 1>(igrad)[i]),
  //                      *(bspline_bdrFB.igrad<false>(
  //                          geometry_bdrFB, std::get<side::front -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::back - 1>(igrad)[i]),
  //                      *(bspline_bdrFB.igrad<false>(
  //                          geometry_bdrFB, std::get<side::back -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::stime - 1>(igrad)[i]),
  //                      *(bspline_bdrSE.igrad<false>(
  //                          geometry_bdrSE, std::get<side::stime -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::etime - 1>(igrad)[i]),
  //                      *(bspline_bdrSE.igrad<false>(
  //                          geometry_bdrSE, std::get<side::etime -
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
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::front - 1>(jac)[i]),
  //         *(bspline_bdrFB.jac<false>(std::get<side::front - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::back - 1>(jac)[i]),
  //         *(bspline_bdrFB.jac<false>(std::get<side::back - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::stime - 1>(jac)[i]),
  //         *(bspline_bdrSE.jac<false>(std::get<side::stime - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::etime - 1>(jac)[i]),
  //         *(bspline_bdrSE.jac<false>(std::get<side::etime - 1>(xi))[i])));
  //   }

  //   /// Evaluation of Jacobian (in physical domain)
  //   auto ijac = functionspace.template ijac<functionspace::boundary, false>(
  //       S_geometry, xi);

  //   for (std::size_t i = 0; i < std::get<0>(ijac).entries(); ++i) {
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::north - 1>(ijac)[i]),
  //                      *(bspline_bdrNS.ijac<false>(
  //                          geometry_bdrNS, std::get<side::north -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::south - 1>(ijac)[i]),
  //                      *(bspline_bdrNS.ijac<false>(
  //                          geometry_bdrNS, std::get<side::south -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::east - 1>(ijac)[i]),
  //                      *(bspline_bdrEW.ijac<false>(
  //                          geometry_bdrEW, std::get<side::east -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::west - 1>(ijac)[i]),
  //                      *(bspline_bdrEW.ijac<false>(
  //                          geometry_bdrEW, std::get<side::west -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::front - 1>(ijac)[i]),
  //                      *(bspline_bdrFB.ijac<false>(
  //                          geometry_bdrFB, std::get<side::front -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::back - 1>(ijac)[i]),
  //                      *(bspline_bdrFB.ijac<false>(
  //                          geometry_bdrFB, std::get<side::back -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::stime - 1>(ijac)[i]),
  //                      *(bspline_bdrSE.ijac<false>(
  //                          geometry_bdrSE, std::get<side::stime -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::etime - 1>(ijac)[i]),
  //                      *(bspline_bdrSE.ijac<false>(
  //                          geometry_bdrSE, std::get<side::etime -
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
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::front - 1>(hess)[i]),
  //         *(bspline_bdrFB.hess<false>(std::get<side::front - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::back - 1>(hess)[i]),
  //         *(bspline_bdrFB.hess<false>(std::get<side::back - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::stime - 1>(hess)[i]),
  //         *(bspline_bdrSE.hess<false>(std::get<side::stime - 1>(xi))[i])));
  //     EXPECT_TRUE(torch::equal(
  //         *(std::get<side::etime - 1>(hess)[i]),
  //         *(bspline_bdrSE.hess<false>(std::get<side::etime - 1>(xi))[i])));
  //   }

  //   /// Evaluation of Hessian (in physical domain)
  //   auto ihess =
  //       functionspace.template ihess<functionspace::boundary>(S_geometry,
  //       xi);

  //   for (std::size_t i = 0; i < std::get<0>(ihess).entries(); ++i) {
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::north - 1>(ihess)[i]),
  //                      *(bspline_bdrNS.ihess<false>(
  //                          geometry_bdrNS, std::get<side::north -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::south - 1>(ihess)[i]),
  //                      *(bspline_bdrNS.ihess<false>(
  //                          geometry_bdrNS, std::get<side::south -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::east - 1>(ihess)[i]),
  //                      *(bspline_bdrEW.ihess<false>(
  //                          geometry_bdrEW, std::get<side::east -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::west - 1>(ihess)[i]),
  //                      *(bspline_bdrEW.ihess<false>(
  //                          geometry_bdrEW, std::get<side::west -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::front - 1>(ihess)[i]),
  //                      *(bspline_bdrFB.ihess<false>(
  //                          geometry_bdrFB, std::get<side::front -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::back - 1>(ihess)[i]),
  //                      *(bspline_bdrFB.ihess<false>(
  //                          geometry_bdrFB, std::get<side::back -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::stime - 1>(ihess)[i]),
  //                      *(bspline_bdrSE.ihess<false>(
  //                          geometry_bdrSE, std::get<side::stime -
  //                          1>(xi))[i])));
  //     EXPECT_TRUE(
  //         torch::equal(*(std::get<side::etime - 1>(ihess)[i]),
  //                      *(bspline_bdrSE.ihess<false>(
  //                          geometry_bdrSE, std::get<side::etime -
  //                          1>(xi))[i])));
  //   }
  // }
}
