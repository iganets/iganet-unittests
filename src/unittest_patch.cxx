// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>

namespace {
using T = iganet::unittests::real_t;
using Patch = iganet::BSplinePatch<T, 2, 1>;
template <class Curve> void checkPatch(Curve &curve) {
  Patch &patch = curve;
  const auto opts = curve.coeffs(0).options();
  EXPECT_EQ(patch.device(), opts.device());
  EXPECT_EQ(patch.device_index(), opts.device_index());
  EXPECT_EQ(patch.dtype(), curve.coeffs(0).scalar_type());
  EXPECT_EQ(patch.layout(), curve.coeffs(0).layout());
  EXPECT_EQ(patch.pinned_memory(), curve.coeffs(0).is_pinned());
  EXPECT_FALSE(patch.is_sparse());
  patch.set_requires_grad(true);
  EXPECT_TRUE(patch.requires_grad());
  EXPECT_TRUE(curve.coeffs(1).requires_grad());
  patch.set_requires_grad(false);
  EXPECT_FALSE(patch.requires_grad());
  ASSERT_EQ(patch.as_tensor_size(), 6);
  auto values = torch::arange(6, opts);
  EXPECT_EQ(&patch.from_tensor(values), &patch);
  EXPECT_TRUE(torch::equal(patch.as_tensor(), values));
  auto t = torch::linspace(.1, .9, 4, opts).view({2, 2});
  iganet::utils::TensorArray1 points{t};
  auto k = curve.find_knot_indices(points);
  auto dense = patch.eval_from_precomputed(curve.eval_basfunc(points, k),
                                           curve.find_coeff_indices(k),
                                           t.numel(), t.sizes());
  auto factored = patch.eval_from_precomputed(
      curve.template eval_basfunc<iganet::deriv::func, true>(points, k),
      curve.template find_coeff_indices<true>(k), t.numel(), t.sizes());
  auto reference = curve.eval(points);
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(torch::allclose(dense(i), reference(i)));
    EXPECT_TRUE(torch::allclose(factored(i), reference(i)));
  }
  std::unique_ptr<Patch> copy = std::make_unique<Curve>();
  copy->from_json(patch.to_json());
  EXPECT_TRUE(torch::equal(copy->as_tensor(), values));
  auto doc = patch.to_xml(3, "curve", 1);
  copy->from_tensor(torch::zeros_like(values));
  copy->from_xml(doc, 3, "curve", 1);
  EXPECT_TRUE(torch::equal(copy->as_tensor(), values));
  pugi::xml_document nested;
  auto root = nested.append_child("xml");
  patch.to_xml(root, 4, "other", 2);
  copy->from_tensor(torch::zeros_like(values));
  copy->from_xml(root, 4, "other", 2);
  EXPECT_TRUE(torch::equal(copy->as_tensor(), values));
  std::ostringstream stream;
  stream << *copy;
  EXPECT_FALSE(stream.str().empty());
}
TEST(Patch, UniformDispatch) {
  iganet::UniformBSpline<T, 2, 1> c({3});
  checkPatch(c);
}
TEST(Patch, NonUniformDispatch) {
  iganet::NonUniformBSpline<T, 2, 1> c({{{0, 0, .25, 1, 1}}});
  checkPatch(c);
}
} // namespace
