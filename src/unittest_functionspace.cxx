// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace.hpp"

#include <sstream>

namespace {
using Curve = iganet::UniformBSpline<iganet::unittests::real_t, 1, 1>;
using Space = iganet::S<Curve>;
using Pair = iganet::FunctionSpace<std::tuple<Curve, Curve>>;

template <class T> void checkArchive(const T &source) {
  torch::serialize::OutputArchive out;
  source.write(out, "sample");
  std::stringstream buffer;
  out.save_to(buffer);
  torch::serialize::InputArchive in;
  in.load_from(buffer);
  T loaded;
  loaded.read(in, "sample");
  EXPECT_EQ(loaded.to_json(), source.to_json());
}
} // namespace

TEST_F(FunctionSpaceTest, FunctionSpace_init) {
  Space s({3}, iganet::init::greville, options);
  EXPECT_TRUE(
      torch::allclose(s.as_tensor().flatten(),
                      torch::tensor({0., 0.5, 1.}, s.as_tensor().options())));
  EXPECT_TRUE(torch::equal(s.boundary_as_tensor().flatten(),
                           torch::tensor({0., 1.}, s.as_tensor().options())));
  Pair p({3}, {4});
  EXPECT_EQ(p.spaces_as_tensor_size(), 7);
  EXPECT_EQ(p.boundary_as_tensor_size(), 4);
  auto data = torch::arange(7, p.as_tensor().options());
  p.from_tensor(data);
  EXPECT_TRUE(torch::equal(p.as_tensor().flatten(), data));
  EXPECT_TRUE(torch::equal(p.boundary_as_tensor().flatten(),
                           torch::tensor({0., 2., 3., 6.}, data.options())));
}
TEST_F(FunctionSpaceTest, FunctionSpace_refine) {
  Space s({3});
  s.uniform_refine();
  EXPECT_EQ(s.space().ncoeffs(0), 5);
  EXPECT_TRUE(torch::allclose(s.as_tensor(), Space({5}).as_tensor()));
  Pair p({3}, {4});
  p.uniform_refine();
  EXPECT_EQ(p.space<0>().ncoeffs(0), 5);
  EXPECT_EQ(p.space<1>().ncoeffs(0), 7);
}
TEST_F(FunctionSpaceTest, FunctionSpace_copy_constructor) {
  Space s({4});
  Space copy(s);
  EXPECT_TRUE(copy == s);
  EXPECT_EQ(copy.space().coeffs(0).data_ptr(), s.space().coeffs(0).data_ptr());
}
TEST_F(FunctionSpaceTest, FunctionSpace_clone_constructor) {
  Space s({3});
  auto copy = s.clone();
  EXPECT_TRUE(copy == s);
  copy.space().coeffs(0).fill_(4);
  EXPECT_FALSE(torch::equal(s.as_tensor(), copy.as_tensor()));
  Pair p({3}, {4});
  auto selected = p.clone<1>();
  EXPECT_EQ(selected.space<0>().ncoeffs(0), 4);
}
TEST_F(FunctionSpaceTest, FunctionSpace_move_constructor) {
  Space s({3});
  auto before = s.to_json();
  auto ptr = s.space().coeffs(0).data_ptr();
  Space moved(std::move(s));
  EXPECT_EQ(moved.to_json(), before);
  EXPECT_EQ(moved.space().coeffs(0).data_ptr(), ptr);
}
TEST_F(FunctionSpaceTest, FunctionSpace_read_write) {
  checkArchive(Space({4}));
  checkArchive(Pair({3}, {5}));
}
TEST_F(FunctionSpaceTest, FunctionSpace_to_from_xml) {
  Space s({4}), restored;
  auto doc = s.to_xml(7, "curve");
  restored.from_xml(doc, 7, "curve");
  EXPECT_EQ(restored.to_json(), s.to_json());
  EXPECT_THROW(restored.from_xml(doc, 8, "curve"), std::runtime_error);
}
TEST_F(FunctionSpaceTest, FunctionSpace_load_from_xml) {
  Pair source({3}, {5}), restored;
  std::ostringstream stream;
  source.to_xml(3, "pair").save(stream);
  pugi::xml_document doc;
  ASSERT_TRUE(doc.load_string(stream.str().c_str()));
  restored.from_xml(doc.child("xml"), 3, "pair");
  EXPECT_EQ(restored.to_json(), source.to_json());
}
TEST_F(FunctionSpaceTest, FunctionSpace_to_from_json) {
  Space s({4});
  auto json = nlohmann::json::parse(s.to_json().dump());
  ASSERT_EQ(json.size(), 2);
  Space restored;
  restored.space().from_json(json.at(0));
  restored.boundary().from_json(json.at(1));
  EXPECT_TRUE(restored == s);
  Pair p({3}, {5});
  EXPECT_EQ(p.to_json().at(1).at(0), p.space<1>().to_json());
}
TEST_F(FunctionSpaceTest, FunctionSpace_query_property) {
  EXPECT_EQ(Space::nspaces(), 1);
  EXPECT_EQ(Pair::nboundaries(), 2);
  EXPECT_EQ(Pair::parDim<1>(), 1);
  EXPECT_EQ(Space::geoDim(), 1);
  EXPECT_EQ(Pair::degree<0>(0), 1);
  EXPECT_EQ(Space::degrees()[0], 1);
}
TEST_F(FunctionSpaceTest, FunctionSpace_requires_grad) {
  Space s({4}, iganet::init::greville, options.requires_grad(true));
  EXPECT_TRUE(s.space().requires_grad());
  auto loss = s.as_tensor().square().sum();
  loss.backward();
  auto coeffs = s.space().coeffs(0);
  ASSERT_TRUE(coeffs.grad().defined());
  EXPECT_TRUE(torch::allclose(coeffs.grad(), 2 * coeffs));
}
TEST_F(FunctionSpaceTest, FunctionSpace_to_dtype) {
  using Other =
      std::conditional_t<std::is_same_v<real_t, double>, float, double>;
  Space s({4});
  Pair p({3}, {4});
  for (auto &converted : {s.to<Other>(), s.to(iganet::Options<Other>{})}) {
    EXPECT_EQ(converted.space().dtype(), iganet::Options<Other>::dtype());
    EXPECT_EQ(converted.boundary_as_tensor().scalar_type(),
              iganet::Options<Other>::dtype());
    EXPECT_TRUE(
        torch::allclose(converted.as_tensor(),
                        s.as_tensor().to(iganet::Options<Other>::dtype())));
  }
  EXPECT_EQ(p.to<Other>().space<1>().dtype(), iganet::Options<Other>::dtype());
  EXPECT_EQ(p.to(iganet::Options<Other>{}).boundary_as_tensor().scalar_type(),
            iganet::Options<Other>::dtype());
}
TEST_F(FunctionSpaceTest, FunctionSpace_to_device) {
  Space s({3});
  Pair p({3}, {4});
  auto cpu = s.to(torch::kCPU);
  EXPECT_TRUE(cpu.as_tensor().is_cpu());
  EXPECT_TRUE(cpu.boundary_as_tensor().is_cpu());
  EXPECT_TRUE(torch::equal(cpu.as_tensor(), s.as_tensor().cpu()));
  EXPECT_TRUE(torch::equal(p.to(torch::kCPU).boundary_as_tensor(),
                           p.boundary_as_tensor().cpu()));
}

TEST_F(FunctionSpaceTest, FunctionSpace_curl_parDim2) {
  using BSpline = iganet::UniformBSpline<real_t, 1, 1, 1>;
  iganet::FunctionSpace<std::tuple<BSpline, BSpline>> functionspace(
      {3, 3}, {3, 3}, iganet::init::greville, options);
  // u = (2x + 3y, 5x + 7y)  =>  du_y/dx - du_x/dy = 5 - 3
  functionspace.space<0>().transform([](const std::array<real_t, 2> xi) {
    return std::array<real_t, 1>{2.0_r * xi[0] + 3.0_r * xi[1]};
  });
  functionspace.space<1>().transform([](const std::array<real_t, 2> xi) {
    return std::array<real_t, 1>{5.0_r * xi[0] + 7.0_r * xi[1]};
  });
  auto xi = iganet::utils::to_tensorArray(options, {0.1_r, 0.3_r, 0.7_r},
                                          {0.2_r, 0.6_r, 0.9_r});
  auto curl = functionspace.curl(xi);
  EXPECT_TRUE(
      torch::allclose(*curl[0], torch::full_like(xi[0], 2.0), 1e-4, 1e-5));
}
