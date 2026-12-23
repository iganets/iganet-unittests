/**
   @file unittests/src/unittest_igabase.cxx

   @brief Isogeometric dataset base unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <iganet/utils/uuid.hpp>
#include <filesystem>

namespace {

class TensorObject {
public:
  explicit TensorObject(torch::Tensor value) : value_(std::move(value)) {}

  template <typename Function> TensorObject &transform(Function &&function) {
    value_ = function(value_);
    return *this;
  }

  torch::Tensor as_tensor() const { return value_; }

  TensorObject &from_xml(const pugi::xml_node &, int = 0,
                         std::string = "") {
    return *this;
  }

private:
  torch::Tensor value_;
};

} // namespace

TEST(IgADataset, EmptyDatasetsRejectElementAccess) {
  iganet::IgADataset<false> inputs;
  EXPECT_EQ(*inputs.size(), 1);
  EXPECT_THROW((void)inputs.get(0), std::runtime_error);

  iganet::IgADataset<true> supervised;
  EXPECT_EQ(*supervised.size(), 1);
  EXPECT_THROW((void)supervised.get(0), std::runtime_error);
}

TEST(IgADataset, ReferenceOnlyDatasetReturnsTransformedSamples) {
  iganet::IgADataset<false> dataset;
  TensorObject first(torch::tensor({1., 2.}));
  TensorObject second(torch::tensor({3., 4.}));
  dataset.add_referenceData(first,
                            [](const auto &value) { return value * 2.; });
  dataset.add_referenceData(second,
                            [](const auto &value) { return value + 1.; });
  EXPECT_EQ(*dataset.size(), 2);
  EXPECT_TRUE(torch::equal(dataset.get(0).data, torch::tensor({2., 4.})));
  EXPECT_TRUE(torch::equal(dataset.get(1).data, torch::tensor({4., 5.})));
}

TEST(IgADataset, SupervisedDatasetReturnsDataAndTargets) {
  iganet::IgADataset<true> dataset;
  TensorObject data(torch::tensor({1., 2.}));
  TensorObject target(torch::tensor({5.}));
  dataset.add_referenceData(data, [](const auto &value) { return value; });
  pugi::xml_document document;
  document.append_child("xml");
  dataset.add_solution(target, document);
  auto example = dataset.get(0);
  EXPECT_TRUE(torch::equal(example.data, torch::tensor({1., 2.})));
  EXPECT_TRUE(torch::equal(example.target, torch::tensor({5.})));
}

TEST(IgADataset, MissingFilesystemInputIsRejected) {
  iganet::IgADataset<false> dataset;
  iganet::UniformBSpline<double, 1, 1> spline({2});
  EXPECT_THROW(dataset.add_referenceData(
                   spline,
                   std::string("/path/that/does/not/exist/iganet.xml")),
               std::runtime_error);
}


namespace {
using Curve = iganet::UniformBSpline<double, 1, 1>;
template <bool supervised, class Source>
void checkLoad(const Source &source, const torch::Tensor &values) {
  iganet::IgADataset<supervised> dataset;
  Curve scratch({2}, iganet::init::zeros);
  dataset.add_geometryMap(scratch, source);
  dataset.add_geometryMap(Curve{}, source);
  ASSERT_EQ(*dataset.size(), 2);
  dataset.add_referenceData(scratch, source);
  dataset.add_referenceData(Curve{}, source);
  dataset.add_referenceData(TensorObject(values), [](auto x) { return x + 2; });
  ASSERT_EQ(*dataset.size(), 6);
  if constexpr (supervised)
    for (int i = 0; i < 3; ++i) {
      dataset.add_solution(scratch, source);
      dataset.add_solution(Curve{}, source);
    }
  for (size_t i = 0; i < 6; ++i) {
    auto sample = dataset.get(i);
    EXPECT_TRUE(torch::equal(
        sample.data, torch::cat({values, i % 3 == 2 ? values + 2 : values})));
    if constexpr (supervised)
      EXPECT_TRUE(torch::equal(sample.target, values));
  }
}
TEST(IgADataset, LoadSplineSamplesFromDocumentNodeFileAndDirectory) {
  Curve spline({3}, iganet::init::greville);
  auto doc = spline.to_xml();
  auto folder =
      std::filesystem::temp_directory_path() / iganet::utils::uuid::create();
  ASSERT_TRUE(std::filesystem::create_directory(folder));
  struct Cleanup {
    std::filesystem::path p;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } cleanup{folder};
  auto file = folder / "sample.xml";
  ASSERT_TRUE(doc.save_file(file.c_str()));
  ASSERT_TRUE(doc.save_file((folder / "ignored.txt").c_str()));
  auto verify = [&](const auto &source) {
    checkLoad<false>(source, spline.as_tensor());
    checkLoad<true>(source, spline.as_tensor());
  };
  verify(doc);
  verify(doc.child("xml"));
  verify(file.string());
  verify(folder.string());
}
TEST(IgADataset, SelectLabelledSpline) {
  Curve spline({3}, iganet::init::greville);
  auto doc = spline.to_xml(7, "geometry");
  iganet::IgADataset<false> dataset;
  dataset.add_geometryMap(Curve{}, doc, 7, "geometry");
  EXPECT_TRUE(torch::equal(dataset.get(0).data, spline.as_tensor()));
}
} // namespace
