// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>


#include <sstream>
namespace {
using Curve = iganet::S<iganet::UniformBSpline<double, 1, 1>>;
using Spaces = std::tuple<Curve>;
class LinearSystem : public iganet::IgASolver<Spaces, Spaces> {
public:
  LinearSystem()
      : IgASolver(std::tuple{std::array<int64_t, 1>{3}},
                  std::tuple{std::array<int64_t, 1>{5}}) {}
  std::string calls;
  void init() override { calls = "I"; }
  void assembleLhs() override {
    calls += "L";
    lhs() = torch::tensor({{4., 1.}, {2., 3.}}, torch::kDouble);
  }
  void assembleRhs() override {
    calls += "R";
    rhs() = torch::tensor({1., 2.}, torch::kDouble);
  }
};
TEST(IgASolver, AssemblesInOrderAndSolvesThroughBase) {
  LinearSystem system;
  iganet::IgASolver<Spaces, Spaces> &solver = system;
  solver.init();
  solver.assemble();
  EXPECT_EQ(system.calls, "ILR");
  const auto &view = solver;
  auto x = view.solve();
  EXPECT_TRUE(torch::allclose(x, torch::tensor({0.1, 0.6}, torch::kDouble),
                              1e-10, 1e-10));
  EXPECT_TRUE(torch::allclose(view.lhs().mv(x), view.rhs()));
  solver.rhs().zero_();
  EXPECT_TRUE(torch::equal(view.solve(), torch::zeros_like(x)));
}
TEST(IgASolver, PrintsDistinctInputAndOutputSpaces) {
  LinearSystem solver;
  std::ostringstream printed, output;
  printed << solver;
  output << solver.output<0>();
  auto start = printed.str().find("outputs [1]");
  ASSERT_NE(start, std::string::npos);
  auto end = printed.str().find("collPts", start);
  ASSERT_NE(end, std::string::npos);
  EXPECT_NE(printed.str().substr(start, end - start).find(output.str()),
            std::string::npos);
}
} // namespace
