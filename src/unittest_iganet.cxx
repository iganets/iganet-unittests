/**
   @file unittests/src/unittest_iganet.cxx

   @brief IgANet unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <iganet/iganet.h>
#include <iostream>
#include <filesystem>
#include <iganet/utils/uuid.hpp>

#include <gtest/gtest.h>
#include <unittest_config.hpp>

template <typename Optimizer, typename GeometryMap, typename Variable>
class IgANet : public iganet::v1::IgANet<Optimizer, GeometryMap, Variable> {
private:
  using Base = iganet::v1::IgANet<Optimizer, GeometryMap, Variable>;

  typename Base::variable_collPts_type collPts_;

public:
  using iganet::v1::IgANet<Optimizer, GeometryMap, Variable>::IgANet;

  bool epoch(int64_t epoch) override { return false; }

  torch::Tensor loss(const torch::Tensor &outputs, int64_t epoch) override {
    return torch::zeros({1});
  }
};

TEST(BSpline, IgANet_v1_UniformBSpline_1d) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;

  using GeometryMap = iganet::S<iganet::UniformBSpline<real_t, 1, 5>>;
  using Variable = iganet::S<iganet::UniformBSpline<real_t, 1, 5>>;

  IgANet<Optimizer, GeometryMap, Variable> net( // Number of neurons per layers
      {50, 30, 70},
      // Activation functions
      {{iganet::activation::tanh},
       {iganet::activation::relu},
       {iganet::activation::sigmoid},
       {iganet::activation::none}},
      // Number of B-spline coefficients
      std::tuple(iganet::utils::to_array(6_i64)));

  EXPECT_EQ(net.G().space().parDim(), 1);
  EXPECT_EQ(net.f().space().parDim(), 1);
  EXPECT_EQ(net.u().space().parDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::left>().parDim(), 0);
  EXPECT_EQ(net.f().boundary().side<iganet::side::right>().parDim(), 0);

  EXPECT_EQ(net.G().space().geoDim(), 1);
  EXPECT_EQ(net.f().space().geoDim(), 1);
  EXPECT_EQ(net.u().space().geoDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::left>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::right>().geoDim(), 1);

  EXPECT_EQ(net.G().space().degree(0), 5);
  EXPECT_EQ(net.f().space().degree(0), 5);
  EXPECT_EQ(net.u().space().degree(0), 5);

  EXPECT_EQ(net.G().space().ncoeffs(0), 6);
  EXPECT_EQ(net.f().space().ncoeffs(0), 6);
  EXPECT_EQ(net.u().space().ncoeffs(0), 6);
}

TEST(BSpline, IgANet_v1_UniformBSpline_2d) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;

  using GeometryMap = iganet::S<iganet::UniformBSpline<real_t, 2, 3, 5>>;
  using Variable = iganet::S<iganet::UniformBSpline<real_t, 1, 3, 5>>;

  IgANet<Optimizer, GeometryMap, Variable> net( // Number of neurons per layers
      {50, 30, 70},
      // Activation functions
      {{iganet::activation::tanh},
       {iganet::activation::relu},
       {iganet::activation::sigmoid},
       {iganet::activation::none}},
      // Number of B-spline coefficients
      std::tuple(iganet::utils::to_array(4_i64, 6_i64)));

  EXPECT_EQ(net.G().space().parDim(), 2);
  EXPECT_EQ(net.f().space().parDim(), 2);
  EXPECT_EQ(net.u().space().parDim(), 2);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().parDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().parDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().parDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().parDim(), 1);

  EXPECT_EQ(net.G().space().geoDim(), 2);
  EXPECT_EQ(net.f().space().geoDim(), 1);
  EXPECT_EQ(net.u().space().geoDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().geoDim(), 1);

  EXPECT_EQ(net.G().space().degree(0), 3);
  EXPECT_EQ(net.f().space().degree(0), 3);
  EXPECT_EQ(net.u().space().degree(0), 3);

  EXPECT_EQ(net.G().space().degree(1), 5);
  EXPECT_EQ(net.f().space().degree(1), 5);
  EXPECT_EQ(net.u().space().degree(1), 5);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(0), 3);

  EXPECT_EQ(net.G().space().ncoeffs(0), 4);
  EXPECT_EQ(net.f().space().ncoeffs(0), 4);
  EXPECT_EQ(net.u().space().ncoeffs(0), 4);

  EXPECT_EQ(net.G().space().ncoeffs(1), 6);
  EXPECT_EQ(net.f().space().ncoeffs(1), 6);
  EXPECT_EQ(net.u().space().ncoeffs(1), 6);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(0), 4);
}

TEST(BSpline, IgANet_v1_UniformBSpline_3d) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;

  using GeometryMap = iganet::S<iganet::UniformBSpline<real_t, 3, 3, 5, 1>>;
  using Variable = iganet::S<iganet::UniformBSpline<real_t, 1, 3, 5, 1>>;

  IgANet<Optimizer, GeometryMap, Variable> net( // Number of neurons per layers
      {50, 30, 70},
      // Activation functions
      {{iganet::activation::tanh},
       {iganet::activation::relu},
       {iganet::activation::sigmoid},
       {iganet::activation::none}},
      // Number of B-spline coefficients
      std::tuple(iganet::utils::to_array(4_i64, 6_i64, 3_i64)));

  EXPECT_EQ(net.G().space().parDim(), 3);
  EXPECT_EQ(net.f().space().parDim(), 3);
  EXPECT_EQ(net.u().space().parDim(), 3);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().parDim(), 2);

  EXPECT_EQ(net.G().space().geoDim(), 3);
  EXPECT_EQ(net.f().space().geoDim(), 1);
  EXPECT_EQ(net.u().space().geoDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().geoDim(), 1);

  EXPECT_EQ(net.G().space().degree(0), 3);
  EXPECT_EQ(net.f().space().degree(0), 3);
  EXPECT_EQ(net.u().space().degree(0), 3);

  EXPECT_EQ(net.G().space().degree(1), 5);
  EXPECT_EQ(net.f().space().degree(1), 5);
  EXPECT_EQ(net.u().space().degree(1), 5);

  EXPECT_EQ(net.G().space().degree(2), 1);
  EXPECT_EQ(net.f().space().degree(2), 1);
  EXPECT_EQ(net.u().space().degree(2), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(0), 3);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(1), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(1), 5);

  EXPECT_EQ(net.G().space().ncoeffs(0), 4);
  EXPECT_EQ(net.f().space().ncoeffs(0), 4);
  EXPECT_EQ(net.u().space().ncoeffs(0), 4);

  EXPECT_EQ(net.G().space().ncoeffs(1), 6);
  EXPECT_EQ(net.f().space().ncoeffs(1), 6);
  EXPECT_EQ(net.u().space().ncoeffs(1), 6);

  EXPECT_EQ(net.G().space().ncoeffs(2), 3);
  EXPECT_EQ(net.f().space().ncoeffs(2), 3);
  EXPECT_EQ(net.u().space().ncoeffs(2), 3);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(0), 4);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(1), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(1), 6);
}

TEST(BSpline, IgANet_v1_UniformBSpline_4d) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;

  using GeometryMap = iganet::S<iganet::UniformBSpline<real_t, 4, 3, 5, 1, 4>>;
  using Variable = iganet::S<iganet::UniformBSpline<real_t, 1, 3, 5, 1, 4>>;

  IgANet<Optimizer, GeometryMap, Variable> net( // Number of neurons per layers
      {50, 30, 70},
      // Activation functions
      {{iganet::activation::tanh},
       {iganet::activation::relu},
       {iganet::activation::sigmoid},
       {iganet::activation::none}},
      // Number of B-spline coefficients
      std::tuple(iganet::utils::to_array(4_i64, 6_i64, 3_i64, 5_i64)));

  EXPECT_EQ(net.G().space().parDim(), 4);
  EXPECT_EQ(net.f().space().parDim(), 4);
  EXPECT_EQ(net.u().space().parDim(), 4);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().parDim(), 3);

  EXPECT_EQ(net.G().space().geoDim(), 4);
  EXPECT_EQ(net.f().space().geoDim(), 1);
  EXPECT_EQ(net.u().space().geoDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().geoDim(), 1);

  EXPECT_EQ(net.G().space().degree(0), 3);
  EXPECT_EQ(net.f().space().degree(0), 3);
  EXPECT_EQ(net.u().space().degree(0), 3);

  EXPECT_EQ(net.G().space().degree(1), 5);
  EXPECT_EQ(net.f().space().degree(1), 5);
  EXPECT_EQ(net.u().space().degree(1), 5);

  EXPECT_EQ(net.G().space().degree(2), 1);
  EXPECT_EQ(net.f().space().degree(2), 1);
  EXPECT_EQ(net.u().space().degree(2), 1);

  EXPECT_EQ(net.G().space().degree(3), 4);
  EXPECT_EQ(net.f().space().degree(3), 4);
  EXPECT_EQ(net.u().space().degree(3), 4);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().degree(0), 3);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(1), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(1), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().degree(1), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().degree(1), 5);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().degree(2), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().degree(2), 1);

  EXPECT_EQ(net.G().space().ncoeffs(0), 4);
  EXPECT_EQ(net.f().space().ncoeffs(0), 4);
  EXPECT_EQ(net.u().space().ncoeffs(0), 4);

  EXPECT_EQ(net.G().space().ncoeffs(1), 6);
  EXPECT_EQ(net.f().space().ncoeffs(1), 6);
  EXPECT_EQ(net.u().space().ncoeffs(1), 6);

  EXPECT_EQ(net.G().space().ncoeffs(2), 3);
  EXPECT_EQ(net.f().space().ncoeffs(2), 3);
  EXPECT_EQ(net.u().space().ncoeffs(2), 3);

  EXPECT_EQ(net.G().space().ncoeffs(3), 5);
  EXPECT_EQ(net.f().space().ncoeffs(3), 5);
  EXPECT_EQ(net.u().space().ncoeffs(3), 5);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().ncoeffs(0), 4);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(1), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(1), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().ncoeffs(1), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().ncoeffs(1), 6);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().ncoeffs(2), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().ncoeffs(2), 3);
}

TEST(BSpline, IgANet_v1_NonUniformBSpline_1d) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;

  using GeometryMap = iganet::S<iganet::UniformBSpline<real_t, 1, 5>>;
  using Variable = iganet::S<iganet::NonUniformBSpline<real_t, 1, 5>>;

  IgANet<Optimizer, GeometryMap, Variable> net( // Number of neurons per layers
      {50, 30, 70},
      // Activation functions
      {{iganet::activation::tanh},
       {iganet::activation::relu},
       {iganet::activation::sigmoid},
       {iganet::activation::none}},
      // Number of B-spline coefficients
      std::tuple(iganet::utils::to_array(6_i64)));

  EXPECT_EQ(net.G().space().parDim(), 1);
  EXPECT_EQ(net.f().space().parDim(), 1);
  EXPECT_EQ(net.u().space().parDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::left>().parDim(), 0);
  EXPECT_EQ(net.f().boundary().side<iganet::side::right>().parDim(), 0);

  EXPECT_EQ(net.G().space().geoDim(), 1);
  EXPECT_EQ(net.f().space().geoDim(), 1);
  EXPECT_EQ(net.u().space().geoDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::left>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::right>().geoDim(), 1);

  EXPECT_EQ(net.G().space().degree(0), 5);
  EXPECT_EQ(net.f().space().degree(0), 5);
  EXPECT_EQ(net.u().space().degree(0), 5);

  EXPECT_EQ(net.G().space().ncoeffs(0), 6);
  EXPECT_EQ(net.f().space().ncoeffs(0), 6);
  EXPECT_EQ(net.u().space().ncoeffs(0), 6);
}

TEST(BSpline, IgANet_v1_NonUniformBSpline_2d) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;

  using GeometryMap = iganet::S<iganet::NonUniformBSpline<real_t, 2, 3, 5>>;
  using Variable = iganet::S<iganet::NonUniformBSpline<real_t, 1, 3, 5>>;

  IgANet<Optimizer, GeometryMap, Variable> net( // Number of neurons per layers
      {50, 30, 70},
      // Activation functions
      {{iganet::activation::tanh},
       {iganet::activation::relu},
       {iganet::activation::sigmoid},
       {iganet::activation::none}},
      // Number of B-spline coefficients
      std::tuple(iganet::utils::to_array(4_i64, 6_i64)));

  EXPECT_EQ(net.G().space().parDim(), 2);
  EXPECT_EQ(net.f().space().parDim(), 2);
  EXPECT_EQ(net.u().space().parDim(), 2);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().parDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().parDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().parDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().parDim(), 1);

  EXPECT_EQ(net.G().space().geoDim(), 2);
  EXPECT_EQ(net.f().space().geoDim(), 1);
  EXPECT_EQ(net.u().space().geoDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().geoDim(), 1);

  EXPECT_EQ(net.G().space().degree(0), 3);
  EXPECT_EQ(net.f().space().degree(0), 3);
  EXPECT_EQ(net.u().space().degree(0), 3);

  EXPECT_EQ(net.G().space().degree(1), 5);
  EXPECT_EQ(net.f().space().degree(1), 5);
  EXPECT_EQ(net.u().space().degree(1), 5);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(0), 3);

  EXPECT_EQ(net.G().space().ncoeffs(0), 4);
  EXPECT_EQ(net.f().space().ncoeffs(0), 4);
  EXPECT_EQ(net.u().space().ncoeffs(0), 4);

  EXPECT_EQ(net.G().space().ncoeffs(1), 6);
  EXPECT_EQ(net.f().space().ncoeffs(1), 6);
  EXPECT_EQ(net.u().space().ncoeffs(1), 6);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(0), 4);
}

TEST(BSpline, IgANet_v1_NonUniformBSpline_3d) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;

  using GeometryMap = iganet::S<iganet::NonUniformBSpline<real_t, 3, 3, 5, 1>>;
  using Variable = iganet::S<iganet::NonUniformBSpline<real_t, 1, 3, 5, 1>>;

  IgANet<Optimizer, GeometryMap, Variable> net( // Number of neurons per layers
      {50, 30, 70},
      // Activation functions
      {{iganet::activation::tanh},
       {iganet::activation::relu},
       {iganet::activation::sigmoid},
       {iganet::activation::none}},
      // Number of B-spline coefficients
      std::tuple(iganet::utils::to_array(4_i64, 6_i64, 3_i64)));

  EXPECT_EQ(net.G().space().parDim(), 3);
  EXPECT_EQ(net.f().space().parDim(), 3);
  EXPECT_EQ(net.u().space().parDim(), 3);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().parDim(), 2);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().parDim(), 2);

  EXPECT_EQ(net.G().space().geoDim(), 3);
  EXPECT_EQ(net.f().space().geoDim(), 1);
  EXPECT_EQ(net.u().space().geoDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().geoDim(), 1);

  EXPECT_EQ(net.G().space().degree(0), 3);
  EXPECT_EQ(net.f().space().degree(0), 3);
  EXPECT_EQ(net.u().space().degree(0), 3);

  EXPECT_EQ(net.G().space().degree(1), 5);
  EXPECT_EQ(net.f().space().degree(1), 5);
  EXPECT_EQ(net.u().space().degree(1), 5);

  EXPECT_EQ(net.G().space().degree(2), 1);
  EXPECT_EQ(net.f().space().degree(2), 1);
  EXPECT_EQ(net.u().space().degree(2), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(0), 3);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(1), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(1), 5);

  EXPECT_EQ(net.G().space().ncoeffs(0), 4);
  EXPECT_EQ(net.f().space().ncoeffs(0), 4);
  EXPECT_EQ(net.u().space().ncoeffs(0), 4);

  EXPECT_EQ(net.G().space().ncoeffs(1), 6);
  EXPECT_EQ(net.f().space().ncoeffs(1), 6);
  EXPECT_EQ(net.u().space().ncoeffs(1), 6);

  EXPECT_EQ(net.G().space().ncoeffs(2), 3);
  EXPECT_EQ(net.f().space().ncoeffs(2), 3);
  EXPECT_EQ(net.u().space().ncoeffs(2), 3);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(0), 4);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(1), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(1), 6);
}

TEST(BSpline, IgANet_v1_NonUniformBSpline_4d) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;

  using GeometryMap =
      iganet::S<iganet::NonUniformBSpline<real_t, 4, 3, 5, 1, 4>>;
  using Variable = iganet::S<iganet::NonUniformBSpline<real_t, 1, 3, 5, 1, 4>>;

  IgANet<Optimizer, GeometryMap, Variable> net( // Number of neurons per layers
      {50, 30, 70},
      // Activation functions
      {{iganet::activation::tanh},
       {iganet::activation::relu},
       {iganet::activation::sigmoid},
       {iganet::activation::none}},
      // Number of B-spline coefficients
      std::tuple(iganet::utils::to_array(4_i64, 6_i64, 3_i64, 5_i64)));

  EXPECT_EQ(net.G().space().parDim(), 4);
  EXPECT_EQ(net.f().space().parDim(), 4);
  EXPECT_EQ(net.u().space().parDim(), 4);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().parDim(), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().parDim(), 3);

  EXPECT_EQ(net.G().space().geoDim(), 4);
  EXPECT_EQ(net.f().space().geoDim(), 1);
  EXPECT_EQ(net.u().space().geoDim(), 1);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().geoDim(), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().geoDim(), 1);

  EXPECT_EQ(net.G().space().degree(0), 3);
  EXPECT_EQ(net.f().space().degree(0), 3);
  EXPECT_EQ(net.u().space().degree(0), 3);

  EXPECT_EQ(net.G().space().degree(1), 5);
  EXPECT_EQ(net.f().space().degree(1), 5);
  EXPECT_EQ(net.u().space().degree(1), 5);

  EXPECT_EQ(net.G().space().degree(2), 1);
  EXPECT_EQ(net.f().space().degree(2), 1);
  EXPECT_EQ(net.u().space().degree(2), 1);

  EXPECT_EQ(net.G().space().degree(3), 4);
  EXPECT_EQ(net.f().space().degree(3), 4);
  EXPECT_EQ(net.u().space().degree(3), 4);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(0), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().degree(0), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().degree(0), 3);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(1), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(1), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(1), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().degree(1), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().degree(1), 5);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().degree(2), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().degree(2), 1);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().degree(2), 1);

  EXPECT_EQ(net.G().space().ncoeffs(0), 4);
  EXPECT_EQ(net.f().space().ncoeffs(0), 4);
  EXPECT_EQ(net.u().space().ncoeffs(0), 4);

  EXPECT_EQ(net.G().space().ncoeffs(1), 6);
  EXPECT_EQ(net.f().space().ncoeffs(1), 6);
  EXPECT_EQ(net.u().space().ncoeffs(1), 6);

  EXPECT_EQ(net.G().space().ncoeffs(2), 3);
  EXPECT_EQ(net.f().space().ncoeffs(2), 3);
  EXPECT_EQ(net.u().space().ncoeffs(2), 3);

  EXPECT_EQ(net.G().space().ncoeffs(3), 5);
  EXPECT_EQ(net.f().space().ncoeffs(3), 5);
  EXPECT_EQ(net.u().space().ncoeffs(3), 5);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(0), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().ncoeffs(0), 4);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().ncoeffs(0), 4);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(1), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(1), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(1), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().ncoeffs(1), 6);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().ncoeffs(1), 6);

  EXPECT_EQ(net.f().boundary().side<iganet::side::east>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::west>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::south>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::north>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::front>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::back>().ncoeffs(2), 5);
  EXPECT_EQ(net.f().boundary().side<iganet::side::stime>().ncoeffs(2), 3);
  EXPECT_EQ(net.f().boundary().side<iganet::side::etime>().ncoeffs(2), 3);
}

TEST(BSpline, IgANet_inequality) {
  using namespace iganet::literals;
  using real_t = iganet::unittests::real_t;
  using Optimizer = torch::optim::Adam;
  using GeometryMap = iganet::S<iganet::UniformBSpline<real_t, 1, 5>>;
  using Variable = iganet::S<iganet::UniformBSpline<real_t, 1, 5>>;
  using net_type = IgANet<Optimizer, GeometryMap, Variable>;

  net_type net({50, 30, 70},
               {{iganet::activation::tanh},
                {iganet::activation::relu},
                {iganet::activation::sigmoid},
                {iganet::activation::none}},
               std::tuple(iganet::utils::to_array(6_i64)));
  net_type other({50, 30, 70},
                 {{iganet::activation::tanh},
                  {iganet::activation::relu},
                  {iganet::activation::sigmoid},
                  {iganet::activation::none}},
                 std::tuple(iganet::utils::to_array(6_i64)));
  const net_type &same = net;

  EXPECT_TRUE(net == same);
  EXPECT_FALSE(net != same);

  other.G().space().transform([](const std::array<real_t, 1> xi) {
    return std::array<real_t, 1>{2 * xi[0] + 1};
  });
  EXPECT_FALSE(net == other);
  EXPECT_TRUE(net != other);
}


namespace {
using Spaces = std::tuple<iganet::S<iganet::UniformBSpline<double, 1, 1>>>;
using Network = iganet::IgANet<torch::optim::Adam, Spaces, Spaces>;
struct RegressionNet : Network {
  using Network::Network;
  bool epoch(int64_t) override { return true; }
  torch::Tensor loss(const torch::Tensor &y, int64_t) override {
    return y.square().mean();
  }
};
RegressionNet makeNetwork() {
  return RegressionNet({3},
                       {{iganet::activation::tanh}, {iganet::activation::none}},
                       std::tuple{std::array<int64_t, 1>{2}},
                       std::tuple{std::array<int64_t, 1>{4}});
}
TEST(CurrentIgANet, ParametersAndOptimizer) {
  auto n = makeNetwork();
  const auto &view = n;
  EXPECT_EQ(view.nparameters(), 25);
  EXPECT_EQ(view.named_parameters().size(), 4);
  auto &extra = n.register_parameter("offset", torch::ones({2}), false);
  EXPECT_FALSE(extra.requires_grad());
  EXPECT_TRUE(view.named_parameters()["offset"].is_same(extra));
  EXPECT_EQ(view.nparameters(), 27);
  using Adam = torch::optim::AdamOptions;
  n.optimizerReset(Adam(.03));
  EXPECT_EQ(view.optimizer().param_groups().at(0).params().size(), 5);
  n.optimizerReset(false);
  EXPECT_DOUBLE_EQ(view.optimizerOptions().lr(), .03);
  const Adam opts(.06);
  n.optimizerOptionsReset(opts, 0);
  EXPECT_DOUBLE_EQ(n.optimizerOptions().lr(), .06);
  n.optimizerOptionsReset(Adam(.07), 0);
  EXPECT_DOUBLE_EQ(view.optimizerOptions().lr(), .07);
  EXPECT_THROW(n.optimizerOptions(1), std::runtime_error);
  EXPECT_THROW(view.optimizerOptions(1), std::runtime_error);
  EXPECT_THROW(n.optimizerOptionsReset(opts, 1), std::runtime_error);
}
TEST(CurrentIgANet, ForwardLossAndCheckpoint) {
  auto n = makeNetwork();
  auto input = torch::tensor({.25, .75}, torch::kDouble);
  n.inputs(input);
  EXPECT_TRUE(torch::equal(n.inputs(0), input));
  auto y = n.net()->forward(input);
  n.eval();
  EXPECT_TRUE(torch::equal(n.outputs(0), y));
  EXPECT_NEAR(n.evaluateLoss(), y.square().mean().item<double>(), 1e-12);
  n.optimizerOptionsReset(torch::optim::AdamOptions(.07));
  const auto path =
      std::filesystem::temp_directory_path() / iganet::utils::uuid::create();
  struct Cleanup {
    std::filesystem::path p;
    ~Cleanup() {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } cleanup{path};
  n.save(path.string(), "fit");
  RegressionNet restored;
  restored.load(path.string(), "fit");
  EXPECT_TRUE(n == restored);
  EXPECT_TRUE(torch::equal(restored.outputs(0), y));
  EXPECT_TRUE(torch::equal(restored.net()->forward(input), y));
  EXPECT_DOUBLE_EQ(restored.optimizerOptions().lr(), .07);
  restored.inputs(torch::zeros_like(input));
  EXPECT_TRUE(n != restored);
}
} // namespace


namespace {
struct AffineFit : RegressionNet {
  using RegressionNet::RegressionNet;
  torch::Tensor loss(const torch::Tensor &y, int64_t) override {
    outputs(y);
    auto t = torch::linspace(0, 1, 13, y.options());
    auto f = std::get<0>(outputs()).space().eval(t);
    return (f(0) - (2 * t - 1)).square().mean();
  }
};
void runFit(AffineFit &model, int steps) {
  model.options()
      .max_epoch(steps)
      .min_loss(0)
      .min_loss_change(0)
      .min_loss_rel_change(0);
  model.train();
}
AffineFit seededFit() {
  torch::manual_seed(19);
  return AffineFit({5},
                   {{iganet::activation::tanh}, {iganet::activation::none}},
                   std::tuple{std::array<int64_t, 1>{2}},
                   std::tuple{std::array<int64_t, 1>{4}});
}
TEST(CurrentIgANet, FitAffineSplineAndResumeAdam) {
  auto model = seededFit();
  model.optimizerReset(torch::optim::AdamOptions(.04));
  double initial = model.evaluateLoss();
  runFit(model, 12);
  EXPECT_EQ(model.statistics().steps, 12);
  EXPECT_EQ(model.statistics().evaluations, 12);
  ASSERT_TRUE(model.parameters().front().grad().defined());
  EXPECT_GT(model.parameters().front().grad().norm().item<double>(), 0.);
  auto duplicate = seededFit();
  duplicate.optimizerReset(torch::optim::AdamOptions(.04));
  runFit(duplicate, 12);
  EXPECT_DOUBLE_EQ(duplicate.evaluateLoss(), model.evaluateLoss());
  torch::serialize::OutputArchive out;
  std::stringstream bytes;
  model.write(out).save_to(bytes);
  torch::serialize::InputArchive in;
  in.load_from(bytes);
  AffineFit resumed;
  resumed.read(in);
  runFit(resumed, 50);
  runFit(model, 50);
  EXPECT_LT(model.evaluateLoss(), .01 * initial);
  EXPECT_NEAR(model.evaluateLoss(), resumed.evaluateLoss(), 1e-12);
  auto p = model.parameters(), q = resumed.parameters();
  ASSERT_EQ(p.size(), q.size());
  for (size_t i = 0; i < p.size(); ++i)
    EXPECT_TRUE(torch::allclose(p[i], q[i], 1e-10, 1e-12));
}
TEST(CurrentIgANet, EarlyStoppingAndStatisticsReset) {
  auto model = seededFit();
  model.options().max_epoch(10).min_loss(model.evaluateLoss() + 1.);
  model.train();
  EXPECT_EQ(model.statistics().steps, 1);
  model.resetStatistics();
  EXPECT_EQ(model.statistics().steps, 0);
  EXPECT_EQ(model.statistics().evaluations, 0);
  EXPECT_DOUBLE_EQ(model.statistics().compute_seconds, 0);
  model.options().min_loss(0.).min_loss_change(1e-6);
  model.optimizerReset(torch::optim::AdamOptions(0.));
  model.train();
  EXPECT_EQ(model.statistics().steps, 2);
}
} // namespace

int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  iganet::init();
  int result = RUN_ALL_TESTS();
  iganet::finalize();
  return result;
}
