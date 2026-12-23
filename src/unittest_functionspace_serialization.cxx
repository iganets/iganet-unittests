// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_fields.hpp"

#include <sstream>

namespace iganet::unittests {
namespace {
using Plane = NonUniformBSpline<real_t, 1, 1, 1>;
using Mixed = NE_RT_DG<Plane>;

class MixedSerialization : public FunctionSpaceTest {
protected:
  std::array<std::vector<real_t>, 2> grid{
      {{0, 0, .25, 1, 1}, {0, 0, .125, .75, 1, 1}}};
  Mixed source{grid, init::zeros, options};
  Mixed restored;

  void SetUp() override {
    assignFields(source);
    source.boundary_from_full_tensor(source.as_tensor());
  }

  void check() {
    ASSERT_EQ(restored.to_json(), source.to_json());
    auto x = evaluationPoints<2>(options);
    auto values = restored.eval(perComponent<Mixed>(x));
    forEachIndex<Mixed::nspaces()>([&]<std::size_t I>() {
      expectField(*std::get<I>(values)[0], field(I, x));
      const auto &face = restored.boundary<I>().template side<west>();
      auto edge = x;
      edge[0] = torch::zeros_like(x[0]);
      expectField(*face.eval(utils::TensorArray1{x[1]})[0], field(I, edge));
    });
  }
};

TEST_F(MixedSerialization, Xml) {
  auto doc = source.to_xml(3, "mixed");
  restored.from_xml(doc, 3, "mixed");
  check();
  EXPECT_THROW(restored.from_xml(doc, 3, "another"), std::runtime_error);
  doc.child("xml").remove_child("Boundary");
  EXPECT_THROW(restored.from_xml(doc, 3, "mixed"), std::runtime_error);
}

TEST_F(MixedSerialization, ComponentJson) {
  auto json = nlohmann::json::parse(source.to_json().dump());
  ASSERT_EQ(json.size(), Mixed::nspaces());
  forEachIndex<Mixed::nspaces()>([&]<std::size_t I>() {
    restored.space<I>().from_json(json.at(I).at(0));
    restored.boundary<I>().from_json(json.at(I).at(1));
  });
  check();
}

TEST_F(MixedSerialization, TorchArchive) {
  torch::serialize::OutputArchive out;
  source.write(out, "mixed");
  std::stringstream buffer;
  out.save_to(buffer);
  torch::serialize::InputArchive in;
  in.load_from(buffer);
  restored.read(in, "mixed");
  check();
}

TEST_F(MixedSerialization, LegacyXmlRebuildsTraces) {
  auto doc = source.to_xml(7, "old");
  auto root = doc.child("xml");
  for (std::size_t i = 0; i < Mixed::nboundaries(); ++i)
    ASSERT_TRUE(root.remove_child("Boundary"));
  ASSERT_FALSE(root.child("Boundary"));
  restored.from_xml(doc, 7, "old");
  check();
}

TEST_F(FunctionSpaceTest, LegacyScalarXmlReplacesExistingTraces) {
  S<Plane> source({4, 5}, init::zeros, options), restored({3, 3});
  assignFields(source);
  source.boundary_from_full_tensor(source.as_tensor());
  restored.from_xml(source.space().to_xml(4, "old"), 4, "old");
  EXPECT_EQ(restored.to_json(), source.to_json());
}
} // namespace
} // namespace iganet::unittests
