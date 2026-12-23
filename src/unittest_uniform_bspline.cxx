/**
   @file unittests/src/unittest_uniform_bspline.cxx

   @brief B-Spline unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <common.hpp>
#include <xml_charconv.hpp>
#include "spline_operations.hpp"
#include <filesystem>
#include <iganet/iganet.h>
#include <iostream>

#include <gtest/gtest.h>
#include <unittest_config.hpp>

using namespace iganet::unittests::literals;

class BSplineTest : public ::testing::Test {
public:
  BSplineTest() { std::srand(std::time(nullptr)); }

protected:
  using real_t = iganet::unittests::real_t;
  iganet::Options<real_t> options;
};

TEST_F(BSplineTest, CreateUniformBSplineFromXmlAndJson) {
  using bspline_type = iganet::UniformBSpline<real_t, 2, 2, 3>;
  const auto factoryOptions =
      iganet::Options<real_t>{}.device(torch::kCPU).requires_grad(false);
  bspline_type expected({4, 5}, iganet::init::greville, factoryOptions);
  const auto document = expected.to_xml(5, "factory", 2);

  const auto fromDocument = iganet::createUniformBSpline<real_t, 2, 2>(
      document, 5, "factory", 2, factoryOptions);
  const auto fromNode = iganet::createUniformBSpline<real_t, 2, 2>(
      document.child("xml"), 5, "factory", 2, factoryOptions);
  const auto fromJson = iganet::createUniformBSpline<real_t, 2, 2>(
      expected.to_json(), factoryOptions);

  for (const auto &created : {fromDocument, fromNode, fromJson}) {
    EXPECT_TRUE(torch::allclose(created->as_tensor(), expected.as_tensor(),
                                1e-5, 1e-6));
    EXPECT_EQ(created->to_json()["degrees"], expected.to_json()["degrees"]);
    EXPECT_EQ(created->to_json()["knots"], expected.to_json()["knots"]);
    EXPECT_EQ(created->device(), factoryOptions.device());
    EXPECT_EQ(created->device_index(), factoryOptions.device_index());
    EXPECT_EQ(created->dtype(), factoryOptions.dtype());
    EXPECT_EQ(created->layout(), factoryOptions.layout());
    EXPECT_EQ(created->requires_grad(), factoryOptions.requires_grad());
    EXPECT_EQ(created->pinned_memory(), factoryOptions.pinned_memory());
    EXPECT_EQ(created->is_sparse(), factoryOptions.is_sparse());
  }
}

TEST_F(BSplineTest, CreateUniformBSplineRejectsNonUniformData) {
  using bspline_type = iganet::NonUniformBSpline<real_t, 2, 2, 3>;
  bspline_type nonuniform(
      {{{0.0_r, 0.0_r, 0.0_r, 0.4_r, 1.0_r, 1.0_r, 1.0_r},
        {0.0_r, 0.0_r, 0.0_r, 0.0_r, 0.5_r, 1.0_r, 1.0_r, 1.0_r, 1.0_r}}});

  const auto document = nonuniform.to_xml();
  EXPECT_THROW((iganet::createUniformBSpline<real_t, 2, 2>(document)),
               std::runtime_error);
  EXPECT_THROW(
      (iganet::createUniformBSpline<real_t, 2, 2>(nonuniform.to_json())),
      std::runtime_error);
}

TEST_F(BSplineTest, CreateUniformBSplineJitLifetimeAndRecovery) {
  using patch_type = iganet::BSplinePatch<real_t, 2, 2>;
  using first_type = iganet::UniformBSpline<real_t, 2, 2, 3>;
  using second_type = iganet::UniformBSpline<real_t, 2, 1, 2>;
  first_type first({4, 5}, iganet::init::greville, options);
  second_type second({3, 4}, iganet::init::greville, options);
  const auto firstXml = first.to_xml(7, "first", 1);
  const auto secondXml = second.to_xml(8, "second", 2);

  std::vector<std::shared_ptr<patch_type>> patches;
  patches.push_back(iganet::createUniformBSpline<real_t, 2, 2>(
      firstXml, 7, "first", 1, options));
  patches.push_back(
      iganet::createUniformBSpline<real_t, 2, 2>(second.to_json(), options));
  patches.push_back(
      iganet::createUniformBSpline<real_t, 2, 2>(first.to_json(), options));
  patches.push_back(iganet::createUniformBSpline<real_t, 2, 2>(
      secondXml.child("xml"), 8, "second", 2, options));

  EXPECT_TRUE(
      torch::allclose(patches[0]->as_tensor(), first.as_tensor(), 1e-5, 1e-6));
  EXPECT_TRUE(
      torch::allclose(patches[1]->as_tensor(), second.as_tensor(), 1e-5, 1e-6));
  EXPECT_TRUE(
      torch::allclose(patches[2]->as_tensor(), first.as_tensor(), 1e-5, 1e-6));
  EXPECT_TRUE(
      torch::allclose(patches[3]->as_tensor(), second.as_tensor(), 1e-5, 1e-6));

  // Destroy patches backed by the two cached JIT libraries out of order.
  patches.erase(patches.begin() + 1);
  EXPECT_TRUE(torch::allclose(patches.back()->as_tensor(), second.as_tensor(),
                              1e-5, 1e-6));
  patches.erase(patches.begin());
  EXPECT_EQ(patches.front()->to_json(), first.to_json());
  patches.clear();

  pugi::xml_document malformedXml;
  ASSERT_TRUE(malformedXml.load_string("<xml><Geometry/></xml>"));
  EXPECT_THROW((iganet::createUniformBSpline<real_t, 2, 2>(malformedXml)),
               std::runtime_error);
  auto malformedJson = first.to_json();
  malformedJson["ncoeffs"][0] = 0;
  EXPECT_THROW((iganet::createUniformBSpline<real_t, 2, 2>(malformedJson)),
               std::runtime_error);

  // A failed load must not poison the cached library or later creations.
  const auto recovered =
      iganet::createUniformBSpline<real_t, 2, 2>(first.to_json(), options);
  EXPECT_EQ(recovered->to_json(), first.to_json());
}

TEST_F(BSplineTest, UniformBSpline_parDim1_geoDim1_degrees1) {
  for (iganet::short_t n0 = 0; n0 < 2; n0++)
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 1>({n0})),
                 std::runtime_error);

  iganet::UniformBSpline<real_t, 1, 1> bspline({2});
  EXPECT_EQ(bspline.parDim(), 1);
  EXPECT_EQ(bspline.geoDim(), 1);
  EXPECT_EQ(bspline.degree(0), 1);
  EXPECT_EQ(bspline.nknots(0), 4);
  EXPECT_EQ(bspline.ncoeffs(0), 2);
  EXPECT_EQ(bspline.ncumcoeffs(), 2);
}

TEST_F(BSplineTest, UniformBSpline_parDim1_geoDim1_degrees2) {
  for (iganet::short_t n0 = 0; n0 < 3; n0++)
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 2>({n0})),
                 std::runtime_error);

  iganet::UniformBSpline<real_t, 1, 2> bspline({3});
  EXPECT_EQ(bspline.parDim(), 1);
  EXPECT_EQ(bspline.geoDim(), 1);
  EXPECT_EQ(bspline.degree(0), 2);
  EXPECT_EQ(bspline.nknots(0), 6);
  EXPECT_EQ(bspline.ncoeffs(0), 3);
  EXPECT_EQ(bspline.ncumcoeffs(), 3);
}

TEST_F(BSplineTest, UniformBSpline_parDim1_geoDim1_degrees3) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>({n0})),
                 std::runtime_error);

  iganet::UniformBSpline<real_t, 1, 3> bspline({4});
  EXPECT_EQ(bspline.parDim(), 1);
  EXPECT_EQ(bspline.geoDim(), 1);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncumcoeffs(), 4);
}

TEST_F(BSplineTest, UniformBSpline_parDim1_geoDim2_degrees4) {
  for (iganet::short_t n0 = 0; n0 < 5; n0++)
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 4>({n0})),
                 std::runtime_error);

  iganet::UniformBSpline<real_t, 2, 4> bspline({5});
  EXPECT_EQ(bspline.parDim(), 1);
  EXPECT_EQ(bspline.geoDim(), 2);
  EXPECT_EQ(bspline.degree(0), 4);
  EXPECT_EQ(bspline.nknots(0), 10);
  EXPECT_EQ(bspline.ncoeffs(0), 5);
  EXPECT_EQ(bspline.ncumcoeffs(), 5);
}

TEST_F(BSplineTest, UniformBSpline_parDim1_geoDim3_degrees5) {
  for (iganet::short_t n0 = 0; n0 < 6; n0++)
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 5>({n0})),
                 std::runtime_error);

  iganet::UniformBSpline<real_t, 3, 5> bspline({6});
  EXPECT_EQ(bspline.parDim(), 1);
  EXPECT_EQ(bspline.geoDim(), 3);
  EXPECT_EQ(bspline.degree(0), 5);
  EXPECT_EQ(bspline.nknots(0), 12);
  EXPECT_EQ(bspline.ncoeffs(0), 6);
  EXPECT_EQ(bspline.ncumcoeffs(), 6);
}

TEST_F(BSplineTest, UniformBSpline_parDim1_geoDim4_degrees6) {
  for (iganet::short_t n0 = 0; n0 < 7; n0++)
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 6>({n0})),
                 std::runtime_error);

  iganet::UniformBSpline<real_t, 4, 6> bspline({7});
  EXPECT_EQ(bspline.parDim(), 1);
  EXPECT_EQ(bspline.geoDim(), 4);
  EXPECT_EQ(bspline.degree(0), 6);
  EXPECT_EQ(bspline.nknots(0), 14);
  EXPECT_EQ(bspline.ncoeffs(0), 7);
  EXPECT_EQ(bspline.ncumcoeffs(), 7);
}

TEST_F(BSplineTest, UniformBSpline_parDim2_geoDim1_degrees34) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>({n0, n1})),
                   std::runtime_error);

  iganet::UniformBSpline<real_t, 1, 3, 4> bspline({4, 5});
  EXPECT_EQ(bspline.parDim(), 2);
  EXPECT_EQ(bspline.geoDim(), 1);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncumcoeffs(), 20);
}

TEST_F(BSplineTest, UniformBSpline_parDim2_geoDim2_degrees34) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>({n0, n1})),
                   std::runtime_error);

  iganet::UniformBSpline<real_t, 2, 3, 4> bspline({4, 5});
  EXPECT_EQ(bspline.parDim(), 2);
  EXPECT_EQ(bspline.geoDim(), 2);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncumcoeffs(), 20);
}

TEST_F(BSplineTest, UniformBSpline_parDim2_geoDim3_degrees34) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>({n0, n1})),
                   std::runtime_error);

  iganet::UniformBSpline<real_t, 3, 3, 4> bspline({4, 5});
  EXPECT_EQ(bspline.parDim(), 2);
  EXPECT_EQ(bspline.geoDim(), 3);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncumcoeffs(), 20);
}

TEST_F(BSplineTest, UniformBSpline_parDim2_geoDim4_degrees34) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>({n0, n1})),
                   std::runtime_error);

  iganet::UniformBSpline<real_t, 4, 3, 4> bspline({4, 5});
  EXPECT_EQ(bspline.parDim(), 2);
  EXPECT_EQ(bspline.geoDim(), 4);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncumcoeffs(), 20);
}

TEST_F(BSplineTest, UniformBSpline_parDim3_geoDim1_degrees342) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      for (iganet::short_t n2 = 0; n2 < 3; n2++)
        EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4, 2>({n0, n1, n2})),
                     std::runtime_error);

  iganet::UniformBSpline<real_t, 1, 3, 4, 2> bspline({4, 5, 3});
  EXPECT_EQ(bspline.parDim(), 3);
  EXPECT_EQ(bspline.geoDim(), 1);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.degree(2), 2);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.nknots(2), 6);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncoeffs(2), 3);
  EXPECT_EQ(bspline.ncumcoeffs(), 60);
}

TEST_F(BSplineTest, UniformBSpline_parDim2_geoDim3_degrees342) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      for (iganet::short_t n2 = 0; n2 < 3; n2++)
        EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4, 2>({n0, n1, n2})),
                     std::runtime_error);

  iganet::UniformBSpline<real_t, 2, 3, 4, 2> bspline({4, 5, 3});
  EXPECT_EQ(bspline.parDim(), 3);
  EXPECT_EQ(bspline.geoDim(), 2);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.degree(2), 2);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.nknots(2), 6);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncoeffs(2), 3);
  EXPECT_EQ(bspline.ncumcoeffs(), 60);
}

TEST_F(BSplineTest, UniformBSpline_parDim3_geoDim3_degrees342) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      for (iganet::short_t n2 = 0; n2 < 3; n2++)
        EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4, 2>({n0, n1, n2})),
                     std::runtime_error);

  iganet::UniformBSpline<real_t, 3, 3, 4, 2> bspline({4, 5, 3});
  EXPECT_EQ(bspline.parDim(), 3);
  EXPECT_EQ(bspline.geoDim(), 3);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.degree(2), 2);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.nknots(2), 6);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncoeffs(2), 3);
  EXPECT_EQ(bspline.ncumcoeffs(), 60);
}

TEST_F(BSplineTest, UniformBSpline_parDim3_geoDim4_degrees342) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      for (iganet::short_t n2 = 0; n2 < 3; n2++)
        EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4, 2>({n0, n1, n2})),
                     std::runtime_error);

  iganet::UniformBSpline<real_t, 4, 3, 4, 2> bspline({4, 5, 3});
  EXPECT_EQ(bspline.parDim(), 3);
  EXPECT_EQ(bspline.geoDim(), 4);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.degree(2), 2);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.nknots(2), 6);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncoeffs(2), 3);
  EXPECT_EQ(bspline.ncumcoeffs(), 60);
}

TEST_F(BSplineTest, UniformBSpline_parDim4_geoDim1_degrees3421) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      for (iganet::short_t n2 = 0; n2 < 3; n2++)
        for (iganet::short_t n3 = 0; n3 < 2; n3++)
          EXPECT_THROW(
              (iganet::UniformBSpline<real_t, 1, 3, 4, 2, 1>({n0, n1, n2, n3})),
              std::runtime_error);

  iganet::UniformBSpline<real_t, 1, 3, 4, 2, 1> bspline({4, 5, 3, 2});
  EXPECT_EQ(bspline.parDim(), 4);
  EXPECT_EQ(bspline.geoDim(), 1);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.degree(2), 2);
  EXPECT_EQ(bspline.degree(3), 1);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.nknots(2), 6);
  EXPECT_EQ(bspline.nknots(3), 4);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncoeffs(2), 3);
  EXPECT_EQ(bspline.ncoeffs(3), 2);
  EXPECT_EQ(bspline.ncumcoeffs(), 120);
}

TEST_F(BSplineTest, UniformBSpline_parDim4_geoDim2_degrees3421) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      for (iganet::short_t n2 = 0; n2 < 3; n2++)
        for (iganet::short_t n3 = 0; n3 < 2; n3++)
          EXPECT_THROW(
              (iganet::UniformBSpline<real_t, 2, 3, 4, 2, 1>({n0, n1, n2, n3})),
              std::runtime_error);

  iganet::UniformBSpline<real_t, 2, 3, 4, 2, 1> bspline({4, 5, 3, 2});
  EXPECT_EQ(bspline.parDim(), 4);
  EXPECT_EQ(bspline.geoDim(), 2);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.degree(2), 2);
  EXPECT_EQ(bspline.degree(3), 1);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.nknots(2), 6);
  EXPECT_EQ(bspline.nknots(3), 4);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncoeffs(2), 3);
  EXPECT_EQ(bspline.ncoeffs(3), 2);
  EXPECT_EQ(bspline.ncumcoeffs(), 120);
}

TEST_F(BSplineTest, UniformBSpline_parDim4_geoDim3_degrees3421) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      for (iganet::short_t n2 = 0; n2 < 3; n2++)
        for (iganet::short_t n3 = 0; n3 < 2; n3++)
          EXPECT_THROW(
              (iganet::UniformBSpline<real_t, 3, 3, 4, 2, 1>({n0, n1, n2, n3})),
              std::runtime_error);

  iganet::UniformBSpline<real_t, 3, 3, 4, 2, 1> bspline({4, 5, 3, 2});
  EXPECT_EQ(bspline.parDim(), 4);
  EXPECT_EQ(bspline.geoDim(), 3);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.degree(2), 2);
  EXPECT_EQ(bspline.degree(3), 1);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.nknots(2), 6);
  EXPECT_EQ(bspline.nknots(3), 4);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncoeffs(2), 3);
  EXPECT_EQ(bspline.ncoeffs(3), 2);
  EXPECT_EQ(bspline.ncumcoeffs(), 120);
}

TEST_F(BSplineTest, UniformBSpline_parDim4_geoDim4_degrees3421) {
  for (iganet::short_t n0 = 0; n0 < 4; n0++)
    for (iganet::short_t n1 = 0; n1 < 5; n1++)
      for (iganet::short_t n2 = 0; n2 < 3; n2++)
        for (iganet::short_t n3 = 0; n3 < 2; n3++)
          EXPECT_THROW(
              (iganet::UniformBSpline<real_t, 4, 3, 4, 2, 1>({n0, n1, n2, n3})),
              std::runtime_error);

  iganet::UniformBSpline<real_t, 4, 3, 4, 2, 1> bspline({4, 5, 3, 2});
  EXPECT_EQ(bspline.parDim(), 4);
  EXPECT_EQ(bspline.geoDim(), 4);
  EXPECT_EQ(bspline.degree(0), 3);
  EXPECT_EQ(bspline.degree(1), 4);
  EXPECT_EQ(bspline.degree(2), 2);
  EXPECT_EQ(bspline.degree(3), 1);
  EXPECT_EQ(bspline.nknots(0), 8);
  EXPECT_EQ(bspline.nknots(1), 10);
  EXPECT_EQ(bspline.nknots(2), 6);
  EXPECT_EQ(bspline.nknots(3), 4);
  EXPECT_EQ(bspline.ncoeffs(0), 4);
  EXPECT_EQ(bspline.ncoeffs(1), 5);
  EXPECT_EQ(bspline.ncoeffs(2), 3);
  EXPECT_EQ(bspline.ncoeffs(3), 2);
  EXPECT_EQ(bspline.ncumcoeffs(), 120);
}

TEST_F(BSplineTest, UniformBSpline_init) {
  {
    iganet::UniformBSpline<real_t, 1, 1> bspline({5}, iganet::init::zeros,
                                                 options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::zeros(5, options)));
  }

  {
    iganet::UniformBSpline<real_t, 1, 1> bspline({5}, iganet::init::ones,
                                                 options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::ones(5, options)));
  }

  {
    iganet::UniformBSpline<real_t, 1, 1> bspline({5}, iganet::init::linear,
                                                 options);
    EXPECT_TRUE(
        torch::equal(bspline.coeffs(0), torch::linspace(0, 1, 5, options)));
  }

  {
    iganet::UniformBSpline<real_t, 1, 1> bspline({5}, iganet::init::greville,
                                                 options);
    EXPECT_TRUE(
        torch::equal(bspline.coeffs(0), torch::linspace(0, 1, 5, options)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 1> bspline({5}, iganet::init::zeros,
                                                 options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::zeros(5, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::zeros(5, options)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 1> bspline({5}, iganet::init::ones,
                                                 options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::ones(5, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::ones(5, options)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 1> bspline({5}, iganet::init::linear,
                                                 options);
    EXPECT_TRUE(
        torch::equal(bspline.coeffs(0), torch::linspace(0, 1, 5, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::ones(5, options)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 1> bspline({5}, iganet::init::greville,
                                                 options);
    EXPECT_TRUE(
        torch::equal(bspline.coeffs(0), torch::linspace(0, 1, 5, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::ones(5, options)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 2, 2> bspline({5, 8}, iganet::init::zeros,
                                                    options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::zeros(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::zeros(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 2, 2> bspline({5, 8}, iganet::init::ones,
                                                    options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::ones(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::ones(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 2, 2> bspline(
        {5, 8}, iganet::init::linear, options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0),
                             torch::linspace(0, 1, 5, options).repeat(8)));
    EXPECT_TRUE(
        torch::equal(bspline.coeffs(1),
                     torch::linspace(0, 1, 8, options).repeat_interleave(5)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 1, 1> bspline(
        {5, 8}, iganet::init::greville, options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0),
                             torch::linspace(0, 1, 5, options).repeat(8)));
    EXPECT_TRUE(torch::allclose(
        bspline.coeffs(1),
        torch::linspace(0, 1, 8, options).repeat_interleave(5)));
  }

  {
    iganet::UniformBSpline<real_t, 3, 2, 2> bspline({5, 8}, iganet::init::zeros,
                                                    options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::zeros(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::zeros(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(2), torch::zeros(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 3, 2, 2> bspline({5, 8}, iganet::init::ones,
                                                    options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::ones(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::ones(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(2), torch::ones(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 3, 2, 2> bspline(
        {5, 8}, iganet::init::linear, options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0),
                             torch::linspace(0, 1, 5, options).repeat(8)));
    EXPECT_TRUE(
        torch::equal(bspline.coeffs(1),
                     torch::linspace(0, 1, 8, options).repeat_interleave(5)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(2), torch::ones(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 3, 1, 1> bspline(
        {5, 8}, iganet::init::greville, options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0),
                             torch::linspace(0, 1, 5, options).repeat(8)));
    EXPECT_TRUE(torch::allclose(
        bspline.coeffs(1),
        torch::linspace(0, 1, 8, options).repeat_interleave(5)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(2), torch::ones(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 4, 2, 2> bspline({5, 8}, iganet::init::zeros,
                                                    options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::zeros(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::zeros(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(2), torch::zeros(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(3), torch::zeros(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 4, 2, 2> bspline({5, 8}, iganet::init::ones,
                                                    options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0), torch::ones(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(1), torch::ones(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(2), torch::ones(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(3), torch::ones(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 4, 2, 2> bspline(
        {5, 8}, iganet::init::linear, options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0),
                             torch::linspace(0, 1, 5, options).repeat(8)));
    EXPECT_TRUE(
        torch::equal(bspline.coeffs(1),
                     torch::linspace(0, 1, 8, options).repeat_interleave(5)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(2), torch::ones(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(3), torch::ones(40, options)));
  }

  {
    iganet::UniformBSpline<real_t, 4, 1, 1> bspline(
        {5, 8}, iganet::init::greville, options);
    EXPECT_TRUE(torch::equal(bspline.coeffs(0),
                             torch::linspace(0, 1, 5, options).repeat(8)));
    EXPECT_TRUE(torch::allclose(
        bspline.coeffs(1),
        torch::linspace(0, 1, 8, options).repeat_interleave(5)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(2), torch::ones(40, options)));
    EXPECT_TRUE(torch::equal(bspline.coeffs(3), torch::ones(40, options)));
  }
}

TEST_F(BSplineTest, UniformBSpline_uniform_refine) {
  {
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline({4, 5});
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline_ref({5, 6});
    bspline.uniform_refine();

    EXPECT_TRUE(bspline.isclose(bspline_ref));
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline({4, 5});
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline_ref({7, 8});
    bspline.uniform_refine(2);

    EXPECT_TRUE(bspline.isclose(bspline_ref));
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline({4, 5});
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline_ref({5, 5});
    bspline.uniform_refine(1, 0);

    EXPECT_TRUE(bspline.isclose(bspline_ref));
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline({4, 5});
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline_ref({5, 8});
    bspline.uniform_refine(1, 0).uniform_refine(2, 1);

    EXPECT_TRUE(bspline.isclose(bspline_ref));
  }
}

TEST_F(BSplineTest, UniformBSpline_copy_constructor) {
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_orig(
      {4, 5}, iganet::init::greville, options);
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_copy(bspline_orig);

  bspline_orig.transform([](const std::array<real_t, 2> xi) {
    return std::array<real_t, 3>{0.0_r, 1.0_r, 2.0_r};
  });

  EXPECT_TRUE(bspline_orig == bspline_copy);
}

TEST_F(BSplineTest, UniformBSpline_clone_constructor) {
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_ref(
      {4, 5}, iganet::init::greville, options);
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_orig(
      {4, 5}, iganet::init::greville, options);
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_clone(bspline_orig, true);

  bspline_orig.transform([](const std::array<real_t, 2> xi) {
    return std::array<real_t, 3>{0.0_r, 1.0_r, 2.0_r};
  });

  EXPECT_TRUE(bspline_ref == bspline_clone);
}

TEST_F(BSplineTest, UniformBSpline_move_constructor) {
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_ref(
      {7, 8}, iganet::init::greville, options);
  auto bspline(iganet::UniformBSpline<real_t, 3, 3, 4>(
                   {4, 5}, iganet::init::greville, options)
                   .uniform_refine(2));

  EXPECT_TRUE(bspline.isclose(bspline_ref));
}

TEST_F(BSplineTest, UniformBSpline_copy_coeffs_constructor) {
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_orig(
      {4, 5}, iganet::init::greville, options);
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_copy(bspline_orig,
                                                       bspline_orig.coeffs());

  bspline_orig.transform([](const std::array<real_t, 2> xi) {
    return std::array<real_t, 3>{0.0_r, 1.0_r, 2.0_r};
  });

  EXPECT_TRUE(bspline_orig == bspline_copy);
}

TEST_F(BSplineTest, UniformBSpline_clone_coeffs_constructor) {
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_ref(
      {4, 5}, iganet::init::greville, options);
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_orig(
      {4, 5}, iganet::init::greville, options);
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_clone(
      bspline_orig, bspline_orig.coeffs(), true);

  bspline_orig.transform([](const std::array<real_t, 2> xi) {
    return std::array<real_t, 3>{0.0_r, 1.0_r, 2.0_r};
  });

  EXPECT_TRUE(bspline_ref == bspline_clone);
}

TEST_F(BSplineTest, UniformBSpline_read_write) {
  std::filesystem::path filename =
      std::filesystem::temp_directory_path() / iganet::utils::uuid::create();
  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_out(
      {4, 5}, iganet::init::greville, options);
  bspline_out.save(filename.c_str());

  iganet::UniformBSpline<real_t, 3, 3, 4> bspline_in(options);
  bspline_in.load(filename.c_str());
  std::filesystem::remove(filename);

  EXPECT_TRUE(bspline_in == bspline_out);
  EXPECT_FALSE(bspline_in != bspline_out);
}

TEST_F(BSplineTest, UniformBSpline_to_from_xml) {
  {
    iganet::UniformBSpline<real_t, 1, 3> bspline_out({4}, iganet::init::zeros,
                                                     options);

    bspline_out.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 1>{static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 1, 3> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 2>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching id
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_xml(doc, 1)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3> bspline_out({4}, iganet::init::zeros,
                                                     options);

    bspline_out.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 2>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 2, 3> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 2>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching id
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_xml(doc, 1)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 3, 3> bspline_out({4}, iganet::init::zeros,
                                                     options);

    bspline_out.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 3>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 3, 3> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 2>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching id
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_xml(doc, 1)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 4, 3> bspline_out({4}, iganet::init::zeros,
                                                     options);

    bspline_out.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 4>{
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand()),
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 4, 3> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 2>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching id
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_xml(doc, 1)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 1, 3, 4> bspline_out(
        {4, 5}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 2> xi) {
      return std::array<real_t, 1>{static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 1, 3, 4> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 3>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching id
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_xml(doc, 1)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3, 4> bspline_out(
        {4, 5}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 2> xi) {
      return std::array<real_t, 2>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 2, 3, 4> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 3>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching id
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_xml(doc, 1)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline_out(
        {4, 5}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 2> xi) {
      return std::array<real_t, 3>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 3, 3, 4> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 3>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching id
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_xml(doc, 1)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 4, 3, 4> bspline_out(
        {4, 5}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 2> xi) {
      return std::array<real_t, 4>{
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand()),
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 4, 3, 4> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 3>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);

    // non-matching id
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_xml(doc, 1)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 1, 3, 4, 5> bspline_out(
        {4, 5, 6}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 3> xi) {
      return std::array<real_t, 1>{static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 1, 3, 4, 5> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching id
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_xml(doc, 1)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3, 4, 5> bspline_out(
        {4, 5, 6}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 3> xi) {
      return std::array<real_t, 2>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 2, 3, 4, 5> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching id
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_xml(doc, 1)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4, 5> bspline_out(
        {4, 5, 6}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 3> xi) {
      return std::array<real_t, 3>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 3, 3, 4, 5> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching id
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_xml(doc, 1)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 4, 3, 4, 5> bspline_out(
        {4, 5, 6}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 3> xi) {
      return std::array<real_t, 4>{
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand()),
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 4, 3, 4, 5> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 3, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 3>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching id
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_xml(doc, 1)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1> bspline_out(
        {4, 5, 6, 2}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 4> xi) {
      return std::array<real_t, 1>{static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 2>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching id
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1>{}.from_xml(doc, 1)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1> bspline_out(
        {4, 5, 6, 2}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 4> xi) {
      return std::array<real_t, 2>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 2>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching id
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1>{}.from_xml(doc, 1)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1> bspline_out(
        {4, 5, 6, 2}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 4> xi) {
      return std::array<real_t, 3>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 2>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching id
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1>{}.from_xml(doc, 1)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1> bspline_out(
        {4, 5, 6, 2}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 4> xi) {
      return std::array<real_t, 4>{
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand()),
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand())};
    });

    pugi::xml_document doc = bspline_out.to_xml();

    iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1> bspline_in(options);
    bspline_in.from_xml(doc);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 2>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_xml(doc, 0)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1>{}.from_xml(doc, 0)),
        std::runtime_error);

    // non-matching id
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1>{}.from_xml(doc, 1)),
        std::runtime_error);
  }
}

TEST_F(BSplineTest, UniformBSpline_load_from_xml) {
  {
    pugi::xml_document doc;
    pugi::xml_parse_result result =
        doc.load_file(iganet::getDataPath("domain1d/line.xml").c_str());

    iganet::UniformBSpline<real_t, 3, 2> bspline_in(options);
    bspline_in.from_xml(doc);

    iganet::UniformBSpline<real_t, 3, 2> bspline_ref({3}, iganet::init::zeros,
                                                     options);

    bspline_ref.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 3>{xi[0], 0.0_r, 0.0_r};
    });

    EXPECT_TRUE(bspline_in == bspline_ref);
  }

  {
    pugi::xml_document doc;
    pugi::xml_parse_result result =
        doc.load_file(iganet::getDataPath("domain2d/square.xml").c_str());

    iganet::UniformBSpline<real_t, 2, 1, 1> bspline_in(options);
    bspline_in.from_xml(doc, 1);

    iganet::UniformBSpline<real_t, 2, 1, 1> bspline_ref(
        {2, 2}, iganet::init::greville, options);

    EXPECT_TRUE(bspline_in == bspline_ref);
  }

  {
    pugi::xml_document doc;
    pugi::xml_parse_result result = doc.load_file(
        iganet::getDataPath("domain3d/GshapedVolume.xml").c_str());

    iganet::UniformBSpline<real_t, 3, 2, 2, 2> bspline_in(options);
    bspline_in.from_xml(doc);
  }

  {
    pugi::xml_document doc;
    pugi::xml_parse_result result = doc.load_file(
        iganet::getDataPath("surfaces/g_plus_s_surf.xml").c_str());

    iganet::UniformBSpline<real_t, 3, 3, 3> bspline_in0(options);
    iganet::UniformBSpline<real_t, 3, 3, 1> bspline_in1(options);

    for (int i = 0; i < 126; ++i) {
      try {
        bspline_in0.from_xml(doc, i);
      } catch (...) {
        bspline_in1.from_xml(doc, i);
      }
    }
  }
}

TEST_F(BSplineTest, UniformBSpline_to_from_json) {
  {
    iganet::UniformBSpline<real_t, 1, 3> bspline_out({4}, iganet::init::zeros,
                                                     options);

    bspline_out.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 1>{static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 1, 3> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 2>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 3, 3, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3> bspline_out({4}, iganet::init::zeros,
                                                     options);

    bspline_out.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 2>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 2, 3> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 2>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 3, 3, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 3, 3> bspline_out({4}, iganet::init::zeros,
                                                     options);

    bspline_out.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 3>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 3, 3> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 2>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 3, 3, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 4, 3> bspline_out({4}, iganet::init::zeros,
                                                     options);

    bspline_out.transform([](const std::array<real_t, 1> xi) {
      return std::array<real_t, 4>{
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand()),
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 4, 3> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 2>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 3, 3, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 1, 3, 4> bspline_out(
        {4, 5}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 2> xi) {
      return std::array<real_t, 1>{static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 1, 3, 4> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 3>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 3, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3, 4> bspline_out(
        {4, 5}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 2> xi) {
      return std::array<real_t, 2>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 2, 3, 4> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 3>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 3, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4> bspline_out(
        {4, 5}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 2> xi) {
      return std::array<real_t, 3>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 3, 3, 4> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 3, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 4, 3, 4> bspline_out(
        {4, 5}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 2> xi) {
      return std::array<real_t, 4>{
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand()),
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 4, 3, 4> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 3>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 3, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 1, 3, 4, 5> bspline_out(
        {4, 5, 6}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 3> xi) {
      return std::array<real_t, 1>{static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 1, 3, 4, 5> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3, 4, 5> bspline_out(
        {4, 5, 6}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 3> xi) {
      return std::array<real_t, 2>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 2, 3, 4, 5> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4, 5> bspline_out(
        {4, 5, 6}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 3> xi) {
      return std::array<real_t, 3>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 3, 3, 4, 5> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 4, 3, 4, 5> bspline_out(
        {4, 5, 6}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 3> xi) {
      return std::array<real_t, 4>{
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand()),
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 4, 3, 4, 5> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 3, 3>{}.from_json(json)),
                 std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 3>{}.from_json(json)),
        std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1> bspline_out(
        {4, 5, 6, 2}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 4> xi) {
      return std::array<real_t, 1>{static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 2>{}.from_json(json)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 1, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1> bspline_out(
        {4, 5, 6, 2}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 4> xi) {
      return std::array<real_t, 2>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 2>{}.from_json(json)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 2, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1> bspline_out(
        {4, 5, 6, 2}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 4> xi) {
      return std::array<real_t, 3>{static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand()),
                                   static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 2>{}.from_json(json)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 3, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
  }

  {
    iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1> bspline_out(
        {4, 5, 6, 2}, iganet::init::zeros, options);

    bspline_out.transform([](const std::array<real_t, 4> xi) {
      return std::array<real_t, 4>{
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand()),
          static_cast<real_t>(std::rand()), static_cast<real_t>(std::rand())};
    });

    nlohmann::json json = bspline_out.to_json();

    iganet::UniformBSpline<real_t, 4, 3, 4, 5, 1> bspline_in(options);
    bspline_in.from_json(json);

    EXPECT_TRUE(bspline_in == bspline_out);

    // non-matching degree
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 4, 3, 4, 5, 2>{}.from_json(json)),
        std::runtime_error);

    // non-matching parametric dimension
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4>{}.from_json(json)),
                 std::runtime_error);
    EXPECT_THROW((iganet::UniformBSpline<real_t, 4, 3, 4, 5>{}.from_json(json)),
                 std::runtime_error);

    // non-matching geometric dimension
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 1, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 2, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
    EXPECT_THROW(
        (iganet::UniformBSpline<real_t, 3, 3, 4, 5, 1>{}.from_json(json)),
        std::runtime_error);
  }
}

TEST_F(BSplineTest, UniformBSpline_query_property) {
  iganet::UniformBSpline<real_t, 2, 3, 4> bspline(
      {4, 5}, iganet::init::greville, options);

  EXPECT_TRUE(bspline.is_uniform());
  EXPECT_FALSE(bspline.is_nonuniform());

  EXPECT_EQ(bspline.device(), options.device());
  EXPECT_EQ(bspline.device_index(), options.device_index());
  EXPECT_EQ(bspline.dtype(), options.dtype());
  EXPECT_EQ(bspline.is_sparse(), options.is_sparse());
  EXPECT_EQ(bspline.layout(), options.layout());
  EXPECT_EQ(bspline.pinned_memory(), options.pinned_memory());
}

TEST_F(BSplineTest, UniformBSpline_requires_grad) {
  {
    iganet::UniformBSpline<real_t, 2, 3, 4> bspline(
        {4, 5}, iganet::init::greville, options);

    EXPECT_FALSE(bspline.requires_grad());

    for (iganet::short_t i = 0; i < bspline.parDim(); ++i)
      EXPECT_FALSE(bspline.knots(i).requires_grad());

    for (iganet::short_t i = 0; i < bspline.geoDim(); ++i)
      EXPECT_FALSE(bspline.coeffs(i).requires_grad());

    auto xi = iganet::utils::to_tensorArray(options, {0.5_r}, {0.5_r});
    auto values = bspline.eval(xi);

    // We expect an error when calling backward() because no tensor
    // has requires_grad = true
    EXPECT_THROW(values[0]->backward(), c10::Error);

    xi = iganet::utils::to_tensorArray(options.requires_grad(true), {0.5_r},
                                       {0.5_r});
    values = bspline.eval(xi);
    values[0]->backward();
    EXPECT_TRUE(torch::allclose(xi[0].grad(),
                                iganet::utils::to_tensor({1.0_r}, options)));
  }

  {
    iganet::UniformBSpline<real_t, 2, 3, 4> bspline(
        {4, 5}, iganet::init::linear, options.requires_grad(true));

    EXPECT_TRUE(bspline.requires_grad());

    for (iganet::short_t i = 0; i < bspline.parDim(); ++i)
      EXPECT_TRUE(bspline.knots(i).requires_grad());

    for (iganet::short_t i = 0; i < bspline.geoDim(); ++i)
      EXPECT_TRUE(bspline.coeffs(i).requires_grad());

    auto xi = iganet::utils::to_tensorArray(options, {0.5_r}, {0.5_r});
    auto values = bspline.eval(xi);
    values[0]->backward(
        {}, true); // otherwise we cannot run backward() a second time

    // We expect an error because xi[0].grad() is an undefined tensor
    EXPECT_THROW(torch::allclose(xi[0].grad(), torch::empty({})), c10::Error);

    xi = iganet::utils::to_tensorArray(options.requires_grad(true), {0.5_r},
                                       {0.5_r});
    values = bspline.eval(xi);
    values[0]->backward();
    EXPECT_TRUE(torch::allclose(xi[0].grad(),
                                iganet::utils::to_tensor({1.0_r}, options)));

    EXPECT_TRUE(torch::allclose(
        bspline.coeffs(0).grad(),
        iganet::utils::to_tensor(
            {0.015625_r, 0.046875_r, 0.046875_r, 0.015625_r, 0.0625_r,
             0.1875_r,   0.1875_r,   0.0625_r,   0.09375_r,  0.28125_r,
             0.28125_r,  0.09375_r,  0.0625_r,   0.1875_r,   0.1875_r,
             0.0625_r,   0.015625_r, 0.046875_r, 0.046875_r, 0.015625_r},
            options)));
  }
}

TEST_F(BSplineTest, UniformBSpline_to_dtype) {
  {
    iganet::UniformBSpline<real_t, 2, 3, 4> bspline(
        {4, 5}, iganet::init::greville, options);

    auto bspline_double = bspline.to<double>();
    auto bspline_float = bspline.to<float>();

    if constexpr (std::is_same<real_t, double>::value)
      EXPECT_TRUE(bspline == bspline_double);
    else
      EXPECT_TRUE(bspline != bspline_double);

    if constexpr (std::is_same<real_t, float>::value)
      EXPECT_TRUE(bspline == bspline_float);
    else
      EXPECT_TRUE(bspline != bspline_float);
  }

  {
    iganet::UniformBSpline<real_t, 2, 3, 4> bspline(
        {4, 5}, iganet::init::greville, options);

    auto bspline_double = bspline.to(iganet::Options<double>{});
    auto bspline_float = bspline.to(iganet::Options<float>{});

    if constexpr (std::is_same<real_t, double>::value)
      EXPECT_TRUE(bspline == bspline_double);
    else
      EXPECT_TRUE(bspline != bspline_double);

    if constexpr (std::is_same<real_t, float>::value)
      EXPECT_TRUE(bspline == bspline_float);
    else
      EXPECT_TRUE(bspline != bspline_float);
  }
}

TEST_F(BSplineTest, UniformBSpline_to_device) {
  {
    iganet::Options<real_t> options =
        iganet::Options<real_t>{}.device(torch::kCPU);
    iganet::UniformBSpline<real_t, 2, 3, 4> bspline(
        {4, 5}, iganet::init::greville, options);

    auto bspline_cpu = bspline.to(torch::kCPU);
    EXPECT_TRUE(bspline == bspline_cpu);

    if (torch::cuda::is_available()) {
      auto bspline_cuda = bspline.to(torch::kCUDA);
      EXPECT_THROW((void)(bspline == bspline_cuda), c10::Error);
    } else
      EXPECT_THROW(bspline.to(torch::kCUDA), c10::Error);

    if (at::hasHIP()) {
      auto bspline_hip = bspline.to(torch::kHIP);
      EXPECT_THROW((void)(bspline == bspline_hip), c10::Error);
    } else
      EXPECT_THROW(bspline.to(torch::kHIP), c10::Error);

    if (at::hasMPS() && // will become torch::mps::is_available()
        (options.dtype() != iganet::dtype_v<double>)) {
      auto bspline_mps = bspline.to(torch::kMPS);
      EXPECT_THROW((void)(bspline == bspline_mps), c10::Error);
    } else
      EXPECT_THROW(bspline.to(torch::kMPS), c10::Error);
  }
}

TEST_F(BSplineTest, UniformBSpline_arithmetic_operators_keep_operands) {
  using bspline_type = iganet::UniformBSpline<real_t, 3, 3, 4>;
  bspline_type a({4, 5}, iganet::init::greville, options);
  bspline_type a_ref({4, 5}, iganet::init::greville, options);
  bspline_type b({4, 5}, iganet::init::greville, options);
  auto one = [](const std::array<real_t, 2> xi) {
    return std::array<real_t, 3>{1.0_r, 2.0_r, 3.0_r};
  };
  a.transform(one);
  a_ref.transform(one);
  b.transform([](const std::array<real_t, 2> xi) {
    return std::array<real_t, 3>{10.0_r, 20.0_r, 30.0_r};
  });

  auto expect = [&](const auto &result, std::array<double, 3> v) {
    for (iganet::short_t i = 0; i < 3; ++i)
      EXPECT_TRUE(torch::allclose(result.coeffs(i),
                                  torch::full_like(a_ref.coeffs(i), v[i])));
    EXPECT_TRUE(a == a_ref);
  };

  expect(a + b, {11.0, 22.0, 33.0});
  expect(a - b, {-9.0, -18.0, -27.0});
  expect(a * 2.0_r, {2.0, 4.0, 6.0});
  expect(a * std::array<real_t, 3>{2.0_r, 3.0_r, 4.0_r}, {2.0, 6.0, 12.0});
  expect(a / 2.0_r, {0.5, 1.0, 1.5});
  expect(a / std::array<real_t, 3>{2.0_r, 4.0_r, 8.0_r}, {0.5, 0.5, 0.375});
}

TEST_F(BSplineTest, UniformBSpline_curl_parDim3_geoDim3) {
  iganet::UniformBSpline<real_t, 3, 1, 1, 1> bspline(
      {3, 3, 3}, iganet::init::greville, options);
  // u = (2y + 3z, 5x + 7z, 11x + 13y)  =>  curl u = (13-7, 3-11, 5-2)
  bspline.transform([](const std::array<real_t, 3> xi) {
    return std::array<real_t, 3>{2.0_r * xi[1] + 3.0_r * xi[2],
                                 5.0_r * xi[0] + 7.0_r * xi[2],
                                 11.0_r * xi[0] + 13.0_r * xi[1]};
  });
  auto xi = iganet::utils::to_tensorArray(options, {0.1_r, 0.3_r, 0.7_r},
                                          {0.2_r, 0.6_r, 0.9_r},
                                          {0.8_r, 0.4_r, 0.3_r});
  auto curl = bspline.curl(xi);
  EXPECT_TRUE(
      torch::allclose(*curl[0], torch::full_like(xi[0], 6.0), 1e-4, 1e-5));
  EXPECT_TRUE(
      torch::allclose(*curl[1], torch::full_like(xi[0], -8.0), 1e-4, 1e-5));
  EXPECT_TRUE(
      torch::allclose(*curl[2], torch::full_like(xi[0], 3.0), 1e-4, 1e-5));
}

TEST_F(BSplineTest, UniformBSpline_to_from_xml_precision) {
  iganet::UniformBSpline<real_t, 2, 2, 3> bspline_out({4, 5},
                                                      iganet::init::greville,
                                                      options);
  bspline_out.transform([](const std::array<real_t, 2> xi) {
    return std::array<real_t, 2>{
        static_cast<real_t>(0.123456789012345) + xi[0],
        static_cast<real_t>(1e-9) * (1.0_r + xi[1])};
  });

  pugi::xml_document doc = bspline_out.to_xml();

  iganet::UniformBSpline<real_t, 2, 2, 3> bspline_in(options);
  bspline_in.from_xml(doc);

  for (iganet::short_t g = 0; g < 2; ++g)
    EXPECT_TRUE(torch::equal(bspline_in.coeffs(g), bspline_out.coeffs(g)));
}

namespace {

/// Extreme values as the two components of a degree 1 B-spline with 7
/// coefficients.
template <typename real_t>
iganet::UniformBSpline<real_t, 2, 1>
make_extreme_uniform(const iganet::Options<real_t> &options) {
  const auto values = iganet::unittests::xml::extreme_values<real_t>();
  const std::vector<real_t> reversed(values.rbegin(), values.rend());

  iganet::UniformBSpline<real_t, 2, 1> bspline({7}, iganet::init::zeros,
                                               options);
  bspline.coeffs(0) = iganet::utils::to_tensor(values, options);
  bspline.coeffs(1) = iganet::utils::to_tensor(reversed, options);
  return bspline;
}

} // namespace

TEST_F(BSplineTest, UniformBSpline_to_from_xml_charconv_roundtrip) {
  auto bspline_out = make_extreme_uniform<real_t>(options);

  pugi::xml_document doc = bspline_out.to_xml();

  iganet::UniformBSpline<real_t, 2, 1> bspline_in(options);
  bspline_in.from_xml(doc);

  for (iganet::short_t g = 0; g < 2; ++g) {
    EXPECT_TRUE(torch::equal(bspline_in.coeffs(g), bspline_out.coeffs(g)));
    EXPECT_TRUE(iganet::unittests::xml::bit_equal<real_t>(
        bspline_in.coeffs(g), bspline_out.coeffs(g)));
  }
  EXPECT_TRUE(iganet::unittests::xml::bit_equal<real_t>(
      bspline_in.knots(0), bspline_out.knots(0)));
}

TEST_F(BSplineTest, UniformBSpline_to_from_xml_whitespace) {
  auto bspline_out = make_extreme_uniform<real_t>(options);
  const auto knots = iganet::unittests::xml::to_vector<real_t>(
      bspline_out.knots(0));
  const auto first =
      iganet::unittests::xml::to_vector<real_t>(bspline_out.coeffs(0));
  const auto second =
      iganet::unittests::xml::to_vector<real_t>(bspline_out.coeffs(1));
  std::vector<real_t> interleaved;
  for (std::size_t i = 0; i < first.size(); ++i) {
    interleaved.push_back(first[i]);
    interleaved.push_back(second[i]);
  }

  for (const auto &[name, separators] :
       iganet::unittests::xml::whitespace_forms()) {
    SCOPED_TRACE(name);

    pugi::xml_document doc = bspline_out.to_xml();
    auto geometry = doc.child("xml").child("Geometry");
    geometry.child("Basis")
        .child("KnotVector")
        .text()
        .set(iganet::unittests::xml::join(knots, separators, "  ", "\n  ")
                 .c_str());
    geometry.child("coefs")
        .text()
        .set(iganet::unittests::xml::join(interleaved, separators, "\n\t",
                                          " \r\n")
                 .c_str());

    iganet::UniformBSpline<real_t, 2, 1> bspline_in(options);
    ASSERT_NO_THROW(bspline_in.from_xml(doc));

    for (iganet::short_t g = 0; g < 2; ++g)
      EXPECT_TRUE(iganet::unittests::xml::bit_equal<real_t>(
          bspline_in.coeffs(g), bspline_out.coeffs(g)));
    EXPECT_TRUE(iganet::unittests::xml::bit_equal<real_t>(
        bspline_in.knots(0), bspline_out.knots(0)));
  }
}

TEST_F(BSplineTest, UniformBSpline_to_from_xml_rejects_malformed_coefficients) {
  auto bspline_out = make_extreme_uniform<real_t>(options);

  const auto import = [&](const std::string &coefficients) {
    pugi::xml_document doc = bspline_out.to_xml();
    doc.child("xml").child("Geometry").child("coefs").text().set(
        coefficients.c_str());
    iganet::UniformBSpline<real_t, 2, 1> bspline_in(options);
    bspline_in.from_xml(doc);
  };

  // The offending value follows "0.5 " and so starts at offset 4.
  for (const std::string bad :
       {"1.5abc", "abc", "1,5", "1e", "0x10", "--1", "1e999"}) {
    SCOPED_TRACE(bad);
    const auto message = iganet::unittests::xml::runtime_error_message(
        [&] { import("0.5 " + bad + " 0.5"); });
    EXPECT_NE(message.find("offset 4"), std::string::npos) << message;
    EXPECT_NE(message.find("\"" + bad + "\""), std::string::npos) << message;
  }

  // empty coefficient list
  for (const std::string empty : {"", "  \n\t\r\n"})
    EXPECT_EQ(iganet::unittests::xml::runtime_error_message(
                  [&] { import(empty); }),
              "XML object does not provide enough coefficients");

  // too many coefficients
  const auto values = iganet::unittests::xml::extreme_values<real_t>();
  EXPECT_EQ(iganet::unittests::xml::runtime_error_message([&] {
              import(iganet::unittests::xml::join(
                         std::vector<real_t>(values.begin(), values.end()),
                         {" "}) +
                     " 1 2 3 4 5 6 7 8");
            }),
            "XML object provides too many coefficients");
}

TEST_F(BSplineTest, UniformBSpline_to_from_xml_locale) {
  iganet::unittests::xml::DecimalCommaLocale german;
  if (!german.active())
    GTEST_SKIP() << "locale de_DE.UTF-8 with a decimal comma is not installed";

  // The locale is in effect: std::to_string follows it.
  ASSERT_EQ(std::to_string(1.5), "1,500000");

  auto bspline_out = make_extreme_uniform<real_t>(options);
  pugi::xml_document doc = bspline_out.to_xml();

  const std::string coefficients =
      doc.child("xml").child("Geometry").child("coefs").text().get();
  EXPECT_EQ(coefficients.find(','), std::string::npos) << coefficients;

  iganet::UniformBSpline<real_t, 2, 1> bspline_in(options);
  bspline_in.from_xml(doc);

  for (iganet::short_t g = 0; g < 2; ++g)
    EXPECT_TRUE(iganet::unittests::xml::bit_equal<real_t>(
        bspline_in.coeffs(g), bspline_out.coeffs(g)));
}


TEST_F(BSplineTest, UniformCurveOperations) {
  using Curve = iganet::UniformBSpline<real_t, 2, 1>;
  auto curve = Curve::make_shared({3}, iganet::init::greville, options);
  iganet::unittests::checkCurveOperations(*curve);
  auto other = Curve::make_unique({4}, iganet::init::zeros, options);
  EXPECT_THROW(curve->diff(*other), std::runtime_error);
  EXPECT_THROW(curve->abs_diff(*other), std::runtime_error);
  iganet::UniformBSpline<real_t, 1, 1> scalar({3}, iganet::init::greville,
                                              options);
  EXPECT_NEAR(scalar.norm().item<double>(), 5. / 12., 1e-6);
}
TEST_F(BSplineTest, UniformSurfaceNormalAndSpatialRotation) {
  using Surface = iganet::UniformBSpline<real_t, 3, 1, 1>;
  Surface s({2, 2}, iganet::init::zeros, options);
  s.transform([](auto p) { return std::array<real_t, 3>{p[0], p[1], 0}; });
  auto x = iganet::utils::to_tensorArray(options, {0.3_r}, {0.6_r});
  auto n = s.nv(x);
  EXPECT_NEAR(n[0]->item<double>(), 0, 1e-6);
  EXPECT_NEAR(n[1]->item<double>(), 0, 1e-6);
  EXPECT_NEAR(n[2]->item<double>(), 1, 1e-6);
  auto rotated = s.rotate({0, 0, std::numbers::pi_v<real_t> / 2});
  EXPECT_TRUE(torch::allclose(rotated.coeffs(0), -s.coeffs(1), 1e-5, 1e-6));
  EXPECT_TRUE(torch::allclose(rotated.coeffs(1), s.coeffs(0), 1e-5, 1e-6));
}

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  iganet::init();
  int result = RUN_ALL_TESTS();
  iganet::finalize();
  return result;
}
