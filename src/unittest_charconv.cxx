// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>

#include <iganet/utils/charconv.hpp>
namespace {
namespace u = iganet::utils;
TEST(Charconv, SeparatorsAndCompleteTokens) {
  for (char c : std::string(" \t\r\n"))
    EXPECT_TRUE(u::detail::is_number_separator(c));
  for (char c : std::string(",;\v\f"))
    EXPECT_FALSE(u::detail::is_number_separator(c));
  double value = 0;
  std::string s = "+1.25e-2!";
  EXPECT_EQ(u::detail::parse_token(s.data(), s.data() + 8, value), nullptr);
  EXPECT_DOUBLE_EQ(value, .0125);
  EXPECT_NE(u::detail::parse_token(s.data(), s.data() + 9, value), nullptr);
  std::vector<int> numbers;
  EXPECT_EQ(u::parse_numbers<int>(" \t\r\n", std::back_inserter(numbers)), 0);
  EXPECT_EQ(
      u::parse_numbers<int>(" \t+2\r\n-7  42 ", std::back_inserter(numbers)),
      3);
  EXPECT_EQ(numbers, (std::vector<int>{2, -7, 42}));
}
TEST(Charconv, InvalidAndOutOfRangeTokens) {
  std::vector<double> out;
  for (auto token :
       {"1e", "-", "++1", "+-1", "3,2", "1.2junk", "1e9999", "1e-9999"}) {
    SCOPED_TRACE(token);
    EXPECT_THROW(u::parse_numbers<double>(token, std::back_inserter(out)),
                 std::runtime_error);
  }
  EXPECT_THROW(u::parse_numbers<int>("2147483648", std::back_inserter(out)),
               std::runtime_error);
  try {
    u::parse_numbers<double>("3.5  bad", std::back_inserter(out));
    FAIL() << "Expected invalid token";
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find("offset 5"), std::string::npos);
    EXPECT_NE(std::string(e.what()).find("bad"), std::string::npos);
  }
}
template <class T> void roundTrip() {
  using L = std::numeric_limits<T>;
  std::vector<T> values{
      L::lowest(), L::min(), T(-0.), T(1) / 3, std::nextafter(T(1), T(2)),
      L::max()};
  std::string text;
  for (auto value : values) {
    u::append_number(text, value);
    text += " ";
  }
  EXPECT_EQ(text.find(','), std::string::npos);
  std::vector<T> restored;
  ASSERT_EQ(u::parse_numbers<T>(text, std::back_inserter(restored)),
            values.size());
  EXPECT_EQ(values, restored);
  EXPECT_TRUE(std::signbit(restored[2]));
}
TEST(Charconv, PrecisionWithCommaLocale) {
  struct Comma : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
  };
  struct Restore {
    std::locale prior;
    ~Restore() { std::locale::global(prior); }
  } restore;
  std::locale::global(std::locale(restore.prior, new Comma));
  roundTrip<float>();
  roundTrip<double>();
  roundTrip<long double>();
}
} // namespace
