// SPDX-License-Identifier: MPL-2.0

#include <gtest/gtest.h>
#include <iganet/iganet.h>
#include <unittest_config.hpp>

namespace {
using T = iganet::unittests::real_t;
using iganet::deriv;
TEST(TransposedEvaluation, LinearCurve) {
  iganet::UniformBSpline<T, 1, 1> c({3}, iganet::init::greville);
  auto t = torch::linspace(0, 1, 5, c.coeffs(0).options());
  iganet::utils::TensorArray1 points{t};
  auto k = c.find_knot_indices(points);
  auto basis = c.eval_basfunc_tr(t);
  EXPECT_EQ(basis.size(0), 5);
  EXPECT_EQ(basis.size(1), 2);
  EXPECT_TRUE(torch::allclose(basis, c.eval_basfunc(t).t()));
  EXPECT_TRUE(torch::equal(basis, c.eval_basfunc_tr(t, k[0])));
  EXPECT_TRUE(torch::allclose(*c.eval_tr(t)[0], t));
  EXPECT_TRUE(torch::allclose(*c.eval_tr<deriv::dx>(points, k)[0],
                              torch::ones_like(t)));
  EXPECT_TRUE(torch::allclose(*c.eval_tr<deriv::func, true>(t)[0], t));
}
TEST(TransposedEvaluation, NonUniformTensorProduct) {
  iganet::NonUniformBSpline<T, 2, 1, 2> s(
      {{{0, 0, .25, 1, 1}, {0, 0, 0, 1, 1, 1}}}, iganet::init::greville);
  auto t = torch::linspace(.1, .9, 4, s.coeffs(0).options()).view({2, 2});
  iganet::utils::TensorArray2 x{t, 1 - t};
  auto k = s.find_knot_indices(x);
  auto basis = s.eval_basfunc_tr(x, k);
  EXPECT_TRUE(torch::allclose(basis, s.eval_basfunc(x).t()));
  EXPECT_TRUE(torch::allclose(basis, s.eval_basfunc_tr(x)));
  EXPECT_TRUE(torch::allclose(*s.eval_tr(x)[0], t));
  EXPECT_TRUE(torch::allclose(basis.sum(1), torch::ones_like(t.flatten())));
  auto v = s.eval_tr(x, k, s.find_coeff_indices(k));
  auto fast = s.eval_tr<deriv::func, true>(x, k, s.find_coeff_indices<true>(k));
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(torch::allclose(*v[i], x[i]));
    EXPECT_TRUE(torch::allclose(*fast[i], x[i]));
  }
  EXPECT_THROW(s.eval_tr(t), std::runtime_error);
}
} // namespace
