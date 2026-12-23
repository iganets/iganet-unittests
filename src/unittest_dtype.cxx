// SPDX-License-Identifier: MPL-2.0

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <unittest_config.hpp>

#include <iganet/core/dtype.hpp>
namespace {
using namespace iganet;
static_assert(!DType<void> && !DType<long double> && !DType<float &>);
static_assert(!DType<unsigned int> && !DType<std::complex<long double>>);
template <class T> constexpr bool mapsTo(torch::Dtype expected) {
  return DType<T> && dtype_v<T> == expected &&
         dtype_v<const volatile T> == expected;
}
static_assert(mapsTo<bool>(at::kBool));
static_assert(mapsTo<char>(at::kChar));
static_assert(mapsTo<short>(at::kShort));
static_assert(mapsTo<int>(at::kInt));
static_assert(mapsTo<long>(at::kLong));
static_assert(mapsTo<long long>(at::kLong));
static_assert(mapsTo<half>(at::kHalf));
static_assert(mapsTo<float>(at::kFloat));
static_assert(mapsTo<double>(at::kDouble));
static_assert(mapsTo<std::complex<half>>(at::kComplexHalf));
static_assert(mapsTo<std::complex<float>>(at::kComplexFloat));
static_assert(mapsTo<std::complex<double>>(at::kComplexDouble));

TEST(DType, ReadableNamesIgnoreQualifiers) {
  EXPECT_EQ(type_name_v<const bool>, "bool");
  EXPECT_EQ(type_name_v<const char>, "char");
  EXPECT_EQ(type_name_v<const short>, "short");
  EXPECT_EQ(type_name_v<const int>, "int");
  EXPECT_EQ(type_name_v<const long>, "long");
  EXPECT_EQ(type_name_v<const long long>, "long long");
  EXPECT_EQ(type_name_v<const half>, "half");
  EXPECT_EQ(type_name_v<const float>, "float");
  EXPECT_EQ(type_name_v<const double>, "double");
  EXPECT_EQ(type_name_v<const std::complex<half>>, "std::complex<half>");
  EXPECT_EQ(type_name_v<const std::complex<float>>, "std::complex<float>");
  EXPECT_EQ(type_name_v<const std::complex<double>>, "std::complex<double>");
  EXPECT_EQ(type_name_v<const long double>, "long double");
  EXPECT_EQ(type_name_v<const std::complex<long double>>,
            "std::complex<long double>");
  EXPECT_EQ(type_name_v<const std::nullptr_t>, "std::nullptr_t");
  EXPECT_EQ(type_name_v<const void>, "void");
  EXPECT_EQ(type_name_v<const signed char>, "signed char");
  EXPECT_EQ(type_name_v<const unsigned char>, "unsigned char");
  EXPECT_EQ(type_name_v<const wchar_t>, "wchar_t");
  EXPECT_EQ(type_name_v<const char8_t>, "char8_t");
  EXPECT_EQ(type_name_v<const char16_t>, "char16_t");
  EXPECT_EQ(type_name_v<const char32_t>, "char32_t");
  EXPECT_EQ(type_name_v<const unsigned short>, "unsigned short");
  EXPECT_EQ(type_name_v<const unsigned int>, "unsigned int");
  EXPECT_EQ(type_name_v<const unsigned long>, "unsigned long");
  EXPECT_EQ(type_name_v<const unsigned long long>, "unsigned long long");
}
TEST(DType, TensorStorageMatchesScalarWidth) {
  EXPECT_EQ(torch::empty({1}, dtype_v<half>).element_size(), 2);
  EXPECT_EQ(torch::empty({1}, dtype_v<float>).element_size(), sizeof(float));
  EXPECT_EQ(torch::empty({1}, dtype_v<std::complex<double>>).element_size(),
            2 * sizeof(double));
}
} // namespace
