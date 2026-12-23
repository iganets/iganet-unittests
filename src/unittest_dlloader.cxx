// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>

#if defined(__APPLE__) || defined(__unix__) || defined(__linux__)
#include <iganet/utils/dlloader.hpp>
namespace {
static_assert(!std::is_copy_constructible_v<iganet::DLHandler>);
static_assert(!std::is_move_constructible_v<iganet::DLHandler>);
TEST(DLHandler, PathsSymbolsAndScopedLifetime) {
  // Locate the platform math library without assuming its install path.
  Dl_info info{};
  auto symbol = ::dlsym(RTLD_DEFAULT, "cos");
  ASSERT_NE(symbol, nullptr);
  ASSERT_NE(::dladdr(symbol, &info), 0);
  ASSERT_NE(info.dli_fname, nullptr);
  const std::filesystem::path path(info.dli_fname);
  iganet::DLHandler outer(path);
  ASSERT_TRUE(outer);
  using Cos = double (*)(double);
  auto cosine = reinterpret_cast<Cos>(outer.getSymbol("cos"));
  {
    iganet::DLHandler byString(path.string());
    iganet::DLHandler byPointer(path.c_str(), RTLD_LAZY);
    EXPECT_EQ(byString.getSymbol("cos"), byPointer.getSymbol("cos"));
    EXPECT_THROW(byString.getSymbol("iganet_missing_symbol_for_test"),
                 std::runtime_error);
  }
  EXPECT_DOUBLE_EQ(cosine(0.), 1.);
  EXPECT_NEAR(cosine(1.), std::cos(1.), 1e-14);
}
TEST(DLHandler, MissingLibrary) {
  auto missing = std::filesystem::temp_directory_path() /
                 "iganet-no-such-plugin" / "absent.so";
  EXPECT_THROW((void)iganet::DLHandler(missing), std::runtime_error);
}
} // namespace
#endif
