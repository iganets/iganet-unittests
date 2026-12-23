// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace.hpp"

TEST_F(FunctionSpaceTest, RT_geoDim1_degrees2341) {
  using iganet::deriv;
  using iganet::functionspace;
  using iganet::side;
  using BSpline = iganet::NonUniformBSpline<real_t, 1, 2, 3, 4, 1>;
  using Geometry = iganet::NonUniformBSpline<real_t, 4, 2, 3, 4, 1>;
  iganet::RT<BSpline> functionspace({5, 6, 7, 4}, iganet::init::greville,
                                    options);
  iganet::RT<Geometry> RT_geometry({5, 6, 7, 4}, iganet::init::greville,
                                   options);

  iganet::NonUniformBSpline<real_t, 1, 3, 3, 4, 1> bspline0(
      {5 + 1, 6, 7, 4}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 1, 2, 4, 4, 1> bspline1(
      {5, 6 + 1, 7, 4}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 1, 2, 3, 5, 1> bspline2(
      {5, 6, 7 + 1, 4}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 1, 2, 3, 4, 2> bspline3(
      {5, 6, 7, 4 + 1}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 1, 2, 3, 4, 1> bspline4(
      {5, 6, 7, 4}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 4, 3, 3, 4, 1> geometry0(
      {5 + 1, 6, 7, 4}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 4, 2, 4, 4, 1> geometry1(
      {5, 6 + 1, 7, 4}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 4, 2, 3, 5, 1> geometry2(
      {5, 6, 7 + 1, 4}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 4, 2, 3, 4, 2> geometry3(
      {5, 6, 7, 4 + 1}, iganet::init::greville, options);
  iganet::NonUniformBSpline<real_t, 4, 2, 3, 4, 1> geometry4(
      {5, 6, 7, 4}, iganet::init::greville, options);

  { // Interior

    auto xi_ = iganet::utils::to_tensorArray(
        options, {0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r} /* u */,
        {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r} /* v */,
        {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r, 0.1_r} /* w */,
        {0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r, 0.1_r} /* t */);
    auto xi = std::tuple{xi_, xi_, xi_, xi_, xi_};

    // Evaluation
    auto eval =
        functionspace.eval<functionspace::interior, deriv::func, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::func, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::func, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::func, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::func, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::func, false>(xi_)[0])));

    eval = functionspace.eval<functionspace::interior, deriv::dx, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dx, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dx, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dx, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dx, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dx, false>(xi_)[0])));

    eval =
        functionspace.eval<functionspace::interior, deriv::dx ^ 2, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dx ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dx ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dx ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dx ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dx ^ 2, false>(xi_)[0])));

    eval = functionspace.eval<functionspace::interior, deriv::dy, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dy, false>(xi_)[0])));

    eval =
        functionspace.eval<functionspace::interior, deriv::dy ^ 2, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dy ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dy ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dy ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dy ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dy ^ 2, false>(xi_)[0])));

    eval = functionspace.eval<functionspace::interior, deriv::dz, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dz, false>(xi_)[0])));

    eval =
        functionspace.eval<functionspace::interior, deriv::dz ^ 2, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dz ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dz ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dz ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dz ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dz ^ 2, false>(xi_)[0])));

    eval = functionspace.eval<functionspace::interior, deriv::dt, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dt, false>(xi_)[0])));

    eval =
        functionspace.eval<functionspace::interior, deriv::dt ^ 2, false>(xi);

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dt ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dt ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dt ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dt ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dt ^ 2, false>(xi_)[0])));

    eval = functionspace
               .eval<functionspace::interior, deriv::dx + deriv::dy, false>(xi);

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dx + deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dx + deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dx + deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dx + deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dx + deriv::dy, false>(xi_)[0])));

    eval = functionspace
               .eval<functionspace::interior, deriv::dx + deriv::dz, false>(xi);

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dx + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dx + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dx + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dx + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dx + deriv::dz, false>(xi_)[0])));

    eval = functionspace
               .eval<functionspace::interior, deriv::dx + deriv::dt, false>(xi);

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dx + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dx + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dx + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dx + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dx + deriv::dt, false>(xi_)[0])));

    eval = functionspace
               .eval<functionspace::interior, deriv::dy + deriv::dz, false>(xi);

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dy + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dy + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dy + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dy + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dy + deriv::dz, false>(xi_)[0])));

    eval = functionspace
               .eval<functionspace::interior, deriv::dy + deriv::dt, false>(xi);

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dy + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dy + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dy + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dy + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dy + deriv::dt, false>(xi_)[0])));

    eval = functionspace
               .eval<functionspace::interior, deriv::dz + deriv::dt, false>(xi);

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dz + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dz + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dz + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dz + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dz + deriv::dt, false>(xi_)[0])));

    // Evaluation from precomputed coefficients and basis functions
    auto knot_indices =
        functionspace.template find_knot_indices<functionspace::interior>(xi);
    auto coeff_indices =
        functionspace.template find_coeff_indices<functionspace::interior>(
            knot_indices);

    auto numel = [](const auto &xi) {
      return std::tuple{std::get<0>(xi)[0].numel(), std::get<1>(xi)[0].numel(),
                        std::get<2>(xi)[0].numel(), std::get<3>(xi)[0].numel(),
                        std::get<4>(xi)[0].numel()};
    };
    auto sizes = [](const auto &xi) {
      return std::tuple{std::get<0>(xi)[0].sizes(), std::get<1>(xi)[0].sizes(),
                        std::get<2>(xi)[0].sizes(), std::get<3>(xi)[0].sizes(),
                        std::get<4>(xi)[0].sizes()};
    };

    auto basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::func, false>(
                xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::func, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::func, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::func, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::func, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::func, false>(xi_)[0])));

    basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::dx, false>(
                xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dx, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dx, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dx, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dx, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dx, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dx ^ 2, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dx ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dx ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dx ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dx ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dx ^ 2, false>(xi_)[0])));

    basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::dy, false>(
                xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dy, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dy ^ 2, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dy ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dy ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dy ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dy ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dy ^ 2, false>(xi_)[0])));

    basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::dz, false>(
                xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dz, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dz ^ 2, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dz ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dz ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dz ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dz ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dz ^ 2, false>(xi_)[0])));

    basfunc =
        functionspace
            .template eval_basfunc<functionspace::interior, deriv::dt, false>(
                xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dt, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dt ^ 2, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(torch::equal(*(std::get<0>(eval)[0]),
                             *(bspline0.eval<deriv::dt ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<1>(eval)[0]),
                             *(bspline1.eval<deriv::dt ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<2>(eval)[0]),
                             *(bspline2.eval<deriv::dt ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<3>(eval)[0]),
                             *(bspline3.eval<deriv::dt ^ 2, false>(xi_)[0])));
    EXPECT_TRUE(torch::equal(*(std::get<4>(eval)[0]),
                             *(bspline4.eval<deriv::dt ^ 2, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dx + deriv::dy, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dx + deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dx + deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dx + deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dx + deriv::dy, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dx + deriv::dy, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dx + deriv::dz, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dx + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dx + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dx + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dx + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dx + deriv::dz, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dx + deriv::dt, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dx + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dx + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dx + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dx + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dx + deriv::dt, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dy + deriv::dz, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dy + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dy + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dy + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dy + deriv::dz, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dy + deriv::dz, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dy + deriv::dt, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dy + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dy + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dy + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dy + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dy + deriv::dt, false>(xi_)[0])));

    basfunc = functionspace.template eval_basfunc<functionspace::interior,
                                                  deriv::dz + deriv::dt, false>(
        xi, knot_indices);
    eval = functionspace.eval_from_precomputed<functionspace::interior>(
        basfunc, coeff_indices, numel(xi), sizes(xi));

    EXPECT_TRUE(
        torch::equal(*(std::get<0>(eval)[0]),
                     *(bspline0.eval<deriv::dz + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<1>(eval)[0]),
                     *(bspline1.eval<deriv::dz + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<2>(eval)[0]),
                     *(bspline2.eval<deriv::dz + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<3>(eval)[0]),
                     *(bspline3.eval<deriv::dz + deriv::dt, false>(xi_)[0])));
    EXPECT_TRUE(
        torch::equal(*(std::get<4>(eval)[0]),
                     *(bspline4.eval<deriv::dz + deriv::dt, false>(xi_)[0])));

    /// Evaluation of gradient (in parametric domain)
    auto grad =
        functionspace.template grad_all<functionspace::interior, false>(xi);
    auto grad_ref0 = bspline0.grad(xi_);
    auto grad_ref1 = bspline1.grad(xi_);
    auto grad_ref2 = bspline2.grad(xi_);
    auto grad_ref3 = bspline3.grad(xi_);
    auto grad_ref4 = bspline4.grad(xi_);

    for (std::size_t i = 0; i < grad_ref0.entries(); ++i) {
      EXPECT_TRUE(torch::equal(*(std::get<0>(grad)[i]), *(grad_ref0)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<1>(grad)[i]), *(grad_ref1)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<2>(grad)[i]), *(grad_ref2)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<3>(grad)[i]), *(grad_ref3)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<4>(grad)[i]), *(grad_ref4)[i]));
    }

    /// Evaluation of gradient (in physical domain)
    auto igrad =
        functionspace.template igrad_all<functionspace::interior, false>(
            RT_geometry, xi);
    auto igrad_ref0 = bspline0.igrad(geometry0, xi_);
    auto igrad_ref1 = bspline1.igrad(geometry1, xi_);
    auto igrad_ref2 = bspline2.igrad(geometry2, xi_);
    auto igrad_ref3 = bspline3.igrad(geometry3, xi_);
    auto igrad_ref4 = bspline4.igrad(geometry4, xi_);

    for (std::size_t i = 0; i < igrad_ref0.entries(); ++i) {
      EXPECT_TRUE(torch::equal(*(std::get<0>(igrad)[i]), *(igrad_ref0)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<1>(igrad)[i]), *(igrad_ref1)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<2>(igrad)[i]), *(igrad_ref2)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<3>(igrad)[i]), *(igrad_ref3)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<4>(igrad)[i]), *(igrad_ref4)[i]));
    }

    /// Evaluation of Jacobian (in parametric domain)
    auto jac =
        functionspace.template jac_all<functionspace::interior, false>(xi);
    auto jac_ref0 = bspline0.jac(xi_);
    auto jac_ref1 = bspline1.jac(xi_);
    auto jac_ref2 = bspline2.jac(xi_);
    auto jac_ref3 = bspline3.jac(xi_);
    auto jac_ref4 = bspline4.jac(xi_);

    for (std::size_t i = 0; i < jac_ref0.entries(); ++i) {
      EXPECT_TRUE(torch::equal(*(std::get<0>(jac)[i]), *(jac_ref0)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<1>(jac)[i]), *(jac_ref1)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<2>(jac)[i]), *(jac_ref2)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<3>(jac)[i]), *(jac_ref3)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<4>(jac)[i]), *(jac_ref4)[i]));
    }

    /// Evaluation of Jacobian (in physical domain)
    auto ijac = functionspace.template ijac_all<functionspace::interior, false>(
        RT_geometry, xi);
    auto ijac_ref0 = bspline0.ijac(geometry0, xi_);
    auto ijac_ref1 = bspline1.ijac(geometry1, xi_);
    auto ijac_ref2 = bspline2.ijac(geometry2, xi_);
    auto ijac_ref3 = bspline3.ijac(geometry3, xi_);
    auto ijac_ref4 = bspline4.ijac(geometry4, xi_);

    for (std::size_t i = 0; i < ijac_ref0.entries(); ++i) {
      EXPECT_TRUE(torch::equal(*(std::get<0>(ijac)[i]), *(ijac_ref0)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<1>(ijac)[i]), *(ijac_ref1)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<2>(ijac)[i]), *(ijac_ref2)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<3>(ijac)[i]), *(ijac_ref3)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<4>(ijac)[i]), *(ijac_ref4)[i]));
    }

    /// Evaluation of Hessian (in parametric domain)
    auto hess =
        functionspace.template hess_all<functionspace::interior, false>(xi);
    auto hess_ref0 = bspline0.hess(xi_);
    auto hess_ref1 = bspline1.hess(xi_);
    auto hess_ref2 = bspline2.hess(xi_);
    auto hess_ref3 = bspline3.hess(xi_);
    auto hess_ref4 = bspline4.hess(xi_);

    for (std::size_t i = 0; i < hess_ref0.entries(); ++i) {
      EXPECT_TRUE(torch::equal(*(std::get<0>(hess)[i]), *(hess_ref0)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<1>(hess)[i]), *(hess_ref1)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<2>(hess)[i]), *(hess_ref2)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<3>(hess)[i]), *(hess_ref3)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<4>(hess)[i]), *(hess_ref4)[i]));
    }

    /// Evaluation of Hessian (in physical domain)
    auto ihess =
        functionspace.template ihess_all<functionspace::interior, false>(
            RT_geometry, xi);
    auto ihess_ref0 = bspline0.ihess(geometry0, xi_);
    auto ihess_ref1 = bspline1.ihess(geometry1, xi_);
    auto ihess_ref2 = bspline2.ihess(geometry2, xi_);
    auto ihess_ref3 = bspline3.ihess(geometry3, xi_);
    auto ihess_ref4 = bspline4.ihess(geometry4, xi_);

    for (std::size_t i = 0; i < ihess_ref0.entries(); ++i) {
      EXPECT_TRUE(torch::equal(*(std::get<0>(ihess)[i]), *(ihess_ref0)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<1>(ihess)[i]), *(ihess_ref1)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<2>(ihess)[i]), *(ihess_ref2)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<3>(ihess)[i]), *(ihess_ref3)[i]));
      EXPECT_TRUE(torch::equal(*(std::get<4>(ihess)[i]), *(ihess_ref4)[i]));
    }
  }
}
