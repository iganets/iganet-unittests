/**
   @file unittests/src/unittest_activation.cxx

   @brief Activation function unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <iganet/iganet.h>
#include <gtest/gtest.h>

#include <filesystem>
#include <sstream>

namespace {

template <typename Activation, typename Expected>
void expect_activation(const Activation &activation, const torch::Tensor &input,
                       Expected expected) {
  EXPECT_TRUE(torch::allclose(activation.apply(input), expected(input)));
  std::ostringstream stream;
  stream << activation;
  EXPECT_FALSE(stream.str().empty());
}

} // namespace

TEST(Activation, ElementwiseWrappersAgreeWithTorch) {
  auto input = torch::tensor({-2., -0.5, 0., 0.5, 2.}, torch::kFloat64);

  expect_activation(iganet::None{}, input,
                    [](const auto &x) { return x; });
  expect_activation(iganet::GELU{}, input,
                    [](const auto &x) { return torch::gelu(x); });
  expect_activation(iganet::Hardsigmoid{}, input,
                    [](const auto &x) { return torch::hardsigmoid(x); });
  expect_activation(iganet::Hardswish{}, input,
                    [](const auto &x) { return torch::hardswish(x); });
  expect_activation(iganet::LogSigmoid{}, input,
                    [](const auto &x) { return torch::log_sigmoid(x); });
  expect_activation(iganet::Mish{}, input,
                    [](const auto &x) { return torch::mish(x); });
  expect_activation(iganet::Sigmoid{}, input,
                    [](const auto &x) { return torch::sigmoid(x); });
  expect_activation(iganet::SiLU{}, input,
                    [](const auto &x) { return torch::silu(x); });
  expect_activation(iganet::Softsign{}, input, [](const auto &x) {
    return torch::nn::functional::softsign(x);
  });
  expect_activation(iganet::Tanh{}, input,
                    [](const auto &x) { return torch::tanh(x); });
  expect_activation(iganet::Tanhshrink{}, input, [](const auto &x) {
    return torch::nn::functional::tanhshrink(x);
  });
}

TEST(Activation, ConfiguredWrappersHonorTheirOptions) {
  auto input = torch::tensor({-2., -0.5, 0., 0.5, 2.}, torch::kFloat64);

  EXPECT_TRUE(torch::allclose(iganet::CELU(2.0).apply(input),
                              torch::nn::functional::celu(
                                  input, torch::nn::functional::CELUFuncOptions()
                                             .alpha(2.0))));
  EXPECT_TRUE(torch::allclose(iganet::ELU(1.5).apply(input),
                              torch::nn::functional::elu(
                                  input, torch::nn::functional::ELUFuncOptions()
                                             .alpha(1.5))));
  EXPECT_TRUE(torch::allclose(iganet::Hardshrink(0.75).apply(input),
                              torch::nn::functional::hardshrink(
                                  input,
                                  torch::nn::functional::HardshrinkFuncOptions()
                                      .lambda(0.75))));
  EXPECT_TRUE(torch::allclose(iganet::Hardtanh(-0.25, 0.75).apply(input),
                              torch::clamp(input, -0.25, 0.75)));
  EXPECT_TRUE(torch::allclose(iganet::LeakyReLU(0.2).apply(input),
                              torch::leaky_relu(input, 0.2)));
  EXPECT_TRUE(torch::equal(iganet::ReLU{}.apply(input), torch::relu(input)));
  EXPECT_TRUE(torch::equal(iganet::ReLU6{}.apply(input),
                           torch::clamp(input, 0., 6.)));
  EXPECT_TRUE(torch::allclose(iganet::SELU{}.apply(input), torch::selu(input)));
  EXPECT_TRUE(torch::allclose(iganet::Softplus(2.0, 10.0).apply(input),
                              torch::softplus(input, 2.0, 10.0)));
  EXPECT_TRUE(torch::equal(iganet::Softshrink(0.75).apply(input),
                           torch::softshrink(input, 0.75)));
  EXPECT_TRUE(torch::equal(iganet::Threshold(0.25, -3.0).apply(input),
                           torch::threshold(input, 0.25, -3.0)));
}

TEST(Activation, DimensionChangingAndNormalizationWrappers) {
  auto matrix = torch::tensor({{1., 2., 3., 4.}, {4., 3., 2., 1.}},
                              torch::kFloat64);
  auto glu = iganet::GLU(1).apply(matrix);
  EXPECT_EQ(glu.sizes(), (torch::IntArrayRef{2, 2}));

  auto softmax = iganet::Softmax(1).apply(matrix);
  auto softmin = iganet::Softmin(1).apply(matrix);
  auto logsoftmax = iganet::LogSoftmax(1).apply(matrix);
  EXPECT_TRUE(torch::allclose(softmax.sum(1), torch::ones(2, torch::kFloat64)));
  EXPECT_TRUE(torch::allclose(softmin.sum(1), torch::ones(2, torch::kFloat64)));
  EXPECT_TRUE(torch::allclose(logsoftmax.exp(), softmax));

  auto normalized = iganet::Normalize(2.0, 1e-12, 1).apply(matrix);
  EXPECT_TRUE(torch::allclose(normalized.norm(2, 1),
                              torch::ones(2, torch::kFloat64)));
  EXPECT_TRUE(torch::allclose(iganet::LayerNorm({4}).apply(matrix),
                              torch::layer_norm(matrix, {4})));
  EXPECT_TRUE(torch::allclose(iganet::PReLU(torch::tensor({0.25}, torch::kFloat64))
                                  .apply(matrix - 2.5),
                              torch::prelu(matrix - 2.5,
                                           torch::tensor({0.25}, torch::kFloat64))));
}

TEST(Activation, BatchAndGroupNormalizationExposeState) {
  auto input = torch::tensor({{{1., 2.}, {3., 4.}},
                              {{2., 4.}, {6., 8.}}}, torch::kFloat64);
  auto mean = torch::zeros(2, torch::kFloat64);
  auto variance = torch::ones(2, torch::kFloat64);
  iganet::BatchNorm batch_norm(mean, variance);
  EXPECT_EQ(batch_norm.apply(input).sizes(), input.sizes());
  EXPECT_TRUE(torch::equal(batch_norm.running_mean(), mean));

  iganet::GroupNorm group_norm(1);
  EXPECT_EQ(group_norm.apply(input).sizes(), input.sizes());
  iganet::InstanceNorm instance_norm;
  EXPECT_EQ(instance_norm.apply(input).sizes(), input.sizes());
  iganet::LocalResponseNorm local_response_norm(2);
  EXPECT_EQ(local_response_norm.apply(input).sizes(), input.sizes());
}

TEST(Activation, CELUArchiveRoundTrip) {
  iganet::CELU source(1e-5, true);

  torch::serialize::OutputArchive output;
  source.write(output);
  const auto archiveFile =
      (std::filesystem::temp_directory_path() / "iganet_celu.pt").string();
  output.save_to(archiveFile);
  torch::serialize::InputArchive input;
  input.load_from(archiveFile);
  std::filesystem::remove(archiveFile);

  iganet::CELU loaded;
  EXPECT_NO_THROW(loaded.read(input));
  EXPECT_DOUBLE_EQ(loaded.options().alpha(), 1e-5);
  EXPECT_TRUE(loaded.options().inplace());
}

TEST(Activation, InstanceNormArchiveRoundTrip) {
  auto mean = torch::tensor({0.5, -1.0}, torch::kFloat64);
  auto variance = torch::tensor({2.0, 3.0}, torch::kFloat64);
  auto weight = torch::tensor({1.5, 0.5}, torch::kFloat64);
  auto bias = torch::tensor({0.25, -0.75}, torch::kFloat64);
  iganet::InstanceNorm source(mean, variance, weight, bias, 0.0009765625, 0.25,
                              false);

  torch::serialize::OutputArchive output;
  source.write(output);
  const auto archiveFile =
      (std::filesystem::temp_directory_path() / "iganet_instance_norm.pt")
          .string();
  output.save_to(archiveFile);
  torch::serialize::InputArchive input;
  input.load_from(archiveFile);
  std::filesystem::remove(archiveFile);

  iganet::InstanceNorm loaded;
  EXPECT_NO_THROW(loaded.read(input));
  EXPECT_TRUE(torch::equal(loaded.options().running_mean(), mean));
  EXPECT_TRUE(torch::equal(loaded.options().running_var(), variance));
  EXPECT_TRUE(torch::equal(loaded.options().weight(), weight));
  EXPECT_TRUE(torch::equal(loaded.options().bias(), bias));
  EXPECT_DOUBLE_EQ(loaded.options().eps(), 0.0009765625);
  EXPECT_DOUBLE_EQ(loaded.options().momentum(), 0.25);
  EXPECT_FALSE(loaded.options().use_input_stats());
}


namespace {
void checkArchive(const iganet::ActivationFunction &source,
                  iganet::ActivationFunction &&loaded) {
  std::ostringstream before, after;
  before << source;
  SCOPED_TRACE(before.str());
  torch::serialize::OutputArchive output;
  std::stringstream bytes;
  source.write(output, "test").save_to(bytes);
  torch::serialize::InputArchive input;
  input.load_from(bytes);
  loaded.read(input, "test");
  after << loaded;
  EXPECT_EQ(before.str(), after.str());
  auto x = torch::linspace(-2., 2., 16, torch::kDouble).reshape({2, 2, 4});
  torch::manual_seed(42);
  auto expected = source.apply(x.clone());
  torch::manual_seed(42);
  EXPECT_TRUE(torch::allclose(loaded.apply(x.clone()), expected));
}
} // namespace
TEST(Activation, RandomizedWrappersMatchTorch) {
  namespace F = torch::nn::functional;
  auto x = torch::linspace(-2, 2, 12, torch::kDouble).view({3, 4});
  for (bool hard : {false, true}) {
    torch::manual_seed(17);
    auto y = iganet::GumbelSoftmax(.7, 1, hard).apply(x);
    torch::manual_seed(17);
    EXPECT_TRUE(torch::equal(
        y, F::gumbel_softmax(
               x, F::GumbelSoftmaxFuncOptions().tau(.7).dim(1).hard(hard))));
    EXPECT_TRUE(torch::allclose(y.sum(1), torch::ones_like(x.select(1, 0))));
  }
  auto options = F::RReLUFuncOptions().lower(.1).upper(.4).training(true);
  torch::manual_seed(12);
  auto y = iganet::RReLU(options).apply(x);
  torch::manual_seed(12);
  EXPECT_TRUE(torch::equal(y, F::rrelu(x, options)));
}
TEST(Activation, StatelessArchives) {
  using namespace iganet;
  checkArchive(None{}, None{});
  checkArchive(GELU{}, GELU{});
  checkArchive(Hardsigmoid{}, Hardsigmoid{});
  checkArchive(Hardswish{}, Hardswish{});
  checkArchive(LogSigmoid{}, LogSigmoid{});
  checkArchive(Mish{}, Mish{});
  checkArchive(Sigmoid{}, Sigmoid{});
  checkArchive(SiLU{}, SiLU{});
  checkArchive(Softsign{}, Softsign{});
  checkArchive(Tanh{}, Tanh{});
  checkArchive(Tanhshrink{}, Tanhshrink{});
}
TEST(Activation, NormalizationArchives) {
  using namespace iganet;
  auto weight = torch::tensor({1.5, .75}, torch::kDouble);
  auto bias = torch::tensor({.25, -.5}, torch::kDouble);
  checkArchive(BatchNorm(bias, weight, weight, bias, .001, .2),
               BatchNorm({}, {}));
  checkArchive(GroupNorm(2, weight, bias, .001), GroupNorm(1));
  checkArchive(LayerNorm({4}, torch::ones({4}, torch::kDouble),
                         torch::ones({4}, torch::kDouble), .001),
               LayerNorm({2}));
  checkArchive(LocalResponseNorm(2, .1, .6, 1.2), LocalResponseNorm(1));
  checkArchive(Normalize(1., .001, 2), Normalize{});
}
TEST(Activation, ConfiguredArchives) {
  using namespace iganet;
  checkArchive(ELU(1.5, true), ELU{});
  checkArchive(GLU(1), GLU{});
  checkArchive(GumbelSoftmax(.7, 1, true), GumbelSoftmax{});
  checkArchive(Hardshrink(.75), Hardshrink{});
  checkArchive(Hardtanh(-.25, .75, true), Hardtanh{});
  checkArchive(LeakyReLU(.25, true), LeakyReLU{});
  checkArchive(LogSoftmax(1), LogSoftmax(0));
  checkArchive(PReLU(torch::tensor({.3}, torch::kDouble)), PReLU({}));
  checkArchive(ReLU(true), ReLU{});
  checkArchive(ReLU6(true), ReLU6{});
  checkArchive(RReLU(.1, .4, true), RReLU{});
  checkArchive(RReLU(torch::nn::functional::RReLUFuncOptions().training(true)), RReLU{});
  checkArchive(SELU(true), SELU{});
  checkArchive(Softmax(1), Softmax(0));
  checkArchive(Softmin(1), Softmin(0));
  checkArchive(Softplus(2., 3.), Softplus{});
  checkArchive(Softshrink(.75), Softshrink{});
  checkArchive(Threshold(.2, -.8, true), Threshold(0., 0.));
}
