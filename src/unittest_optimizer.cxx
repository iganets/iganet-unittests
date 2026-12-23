/**
   @file unittests/src/unittest_optimizer.cxx

   @brief Optimizer utility unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <iganet/iganet.h>
#include <gtest/gtest.h>

#include <sstream>
#include <type_traits>

static_assert(iganet::OptimizerType<torch::optim::Adam>);
static_assert(!iganet::OptimizerType<int>);
static_assert(std::is_same_v<iganet::optimizer_options_type<
                                 torch::optim::Adagrad>::type,
                             torch::optim::AdagradOptions>);
static_assert(std::is_same_v<iganet::optimizer_options_type<
                                 torch::optim::Adam>::type,
                             torch::optim::AdamOptions>);
static_assert(std::is_same_v<iganet::optimizer_options_type<
                                 torch::optim::AdamW>::type,
                             torch::optim::AdamWOptions>);
static_assert(std::is_same_v<iganet::optimizer_options_type<
                                 torch::optim::LBFGS>::type,
                             torch::optim::LBFGSOptions>);
static_assert(std::is_same_v<iganet::optimizer_options_type<
                                 torch::optim::RMSprop>::type,
                             torch::optim::RMSpropOptions>);
static_assert(std::is_same_v<iganet::optimizer_options_type<
                                 torch::optim::SGD>::type,
                             torch::optim::SGDOptions>);

TEST(Optimizer, FormatsAllSupportedOptionTypes) {
  std::ostringstream stream;
  stream << torch::optim::AdagradOptions(0.1)
         << torch::optim::AdamOptions(0.2)
         << torch::optim::AdamWOptions(0.3)
         << torch::optim::LBFGSOptions(0.4)
         << torch::optim::RMSpropOptions(0.5)
         << torch::optim::SGDOptions(0.6);
  auto output = stream.str();
  EXPECT_NE(output.find("AdagradOptions"), std::string::npos);
  EXPECT_NE(output.find("AdamOptions"), std::string::npos);
  EXPECT_NE(output.find("AdamWOptions"), std::string::npos);
  EXPECT_NE(output.find("LBFGSOptions"), std::string::npos);
  EXPECT_NE(output.find("RMSpropOptions"), std::string::npos);
  EXPECT_NE(output.find("SGDOptions"), std::string::npos);
  EXPECT_NE(output.find("lr = 0.6"), std::string::npos);
}


namespace {
using namespace torch::optim;
void quadraticStep(Optimizer &opt, const torch::Tensor &x) {
  opt.step([&] {
    opt.zero_grad();
    auto loss = (x - 1).square().sum();
    loss.backward();
    return loss;
  });
}
template <class O> void verifyOptimizer() {
  auto x = torch::tensor({-2., 4.}, torch::kDouble).requires_grad_(true);
  auto opt = iganet::make_optimizer<O>({x});
  ASSERT_EQ(opt->param_groups().size(), 1);
  EXPECT_TRUE(opt->param_groups()[0].params()[0].is_same(x));
  quadraticStep(*opt, x);
  EXPECT_LT((x - 1).square().sum().item<double>(), 18.);
}
TEST(Optimizer, FactoryMinimizesQuadratic) {
  verifyOptimizer<Adam>();
  verifyOptimizer<AdamW>();
  verifyOptimizer<SGD>();
  verifyOptimizer<LBFGS>();
  verifyOptimizer<Adagrad>();
  verifyOptimizer<RMSprop>();
}
TEST(Optimizer, IndependentLearningRatesAndValidation) {
  auto x = torch::ones({1}, torch::kDouble).requires_grad_(true);
  auto y = x.detach().clone().requires_grad_(true);
  auto opt = iganet::make_optimizer<SGD>({x});
  EXPECT_DOUBLE_EQ(opt->param_groups()[0].options().get_lr(), .001);
  opt->param_groups()[0].options().set_lr(.25);
  opt->add_param_group(
      OptimizerParamGroup({y}, std::make_unique<SGDOptions>(.125)));
  (x.square() + y.square()).sum().backward();
  opt->step();
  EXPECT_DOUBLE_EQ(x.item<double>(), .5);
  EXPECT_DOUBLE_EQ(y.item<double>(), .75);
  EXPECT_THROW(opt->add_param_group(OptimizerParamGroup({x * 2})), c10::Error);
  EXPECT_THROW(SGD({x}, SGDOptions(-.1)), c10::Error);
  EXPECT_THROW(Adam({x}, AdamOptions().eps(-1)), c10::Error);
}
TEST(Optimizer, AdamArchivePreservesMomentsAndStep) {
  auto x = torch::tensor({3.}, torch::kDouble).requires_grad_(true);
  auto original = iganet::make_optimizer<Adam>({x});
  original->param_groups()[0].options().set_lr(.2);
  for (int i = 0; i < 4; ++i)
    quadraticStep(*original, x);
  torch::serialize::OutputArchive out;
  original->save(out);
  std::stringstream bytes;
  out.save_to(bytes);
  auto y = x.detach().clone().requires_grad_(true);
  auto restored = iganet::make_optimizer<Adam>({y});
  torch::serialize::InputArchive in;
  in.load_from(bytes);
  restored->load(in);
  ASSERT_EQ(restored->state().size(), 1);
  EXPECT_DOUBLE_EQ(restored->param_groups()[0].options().get_lr(), .2);
  quadraticStep(*original, x);
  quadraticStep(*restored, y);
  EXPECT_TRUE(torch::equal(x, y));
}
} // namespace
