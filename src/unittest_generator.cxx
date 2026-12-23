// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>


namespace {
using Generator = iganet::IgANetGeneratorImpl<double>;
using A = iganet::activation;
TEST(Generator, ConfiguredLayersAndArchive) {
  Generator model({2, 2, 1}, {{A::threshold, .25, -2.}, {A::none}});
  auto x = torch::tensor({{.1, .5}, {1., -1.}}, torch::kDouble);
  auto params = model.parameters();
  ASSERT_EQ(params.size(), 4);
  {
    torch::NoGradGuard guard;
    params[0].copy_(torch::eye(2));
    params[1].zero_();
    params[2].fill_(2);
    params[3].fill_(1);
  }
  auto y = torch::tensor({{-2.}, {-1.}}, torch::kDouble);
  EXPECT_TRUE(torch::equal(model.forward(x), y));
  torch::serialize::OutputArchive archive, weights;
  model.write(archive, "generator");
  model.save(weights);
  archive.write("weights", weights);
  std::stringstream bytes;
  archive.save_to(bytes);
  torch::serialize::InputArchive input, state;
  input.load_from(bytes);
  Generator restored;
  restored.read(input, "generator");
  input.read("weights", state);
  restored.load(state);
  EXPECT_TRUE(torch::equal(restored.forward(x), y));
  std::ostringstream description;
  restored.pretty_print(description);
  EXPECT_NE(description.str().find("activation[1]"), std::string::npos);
}
TEST(Generator, InvalidActivationArguments) {
  EXPECT_THROW(Generator({2, 1}, {{A::tanh, 1.}}), std::runtime_error);
  EXPECT_THROW(Generator({2, 1}, {{A::threshold}}), std::runtime_error);
  EXPECT_THROW(Generator({2, 1}, {{A::none, true}}), std::runtime_error);
}
} // namespace
