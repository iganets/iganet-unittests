// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct RT1D {
  static constexpr std::array<int64_t, 1> counts{5};
  template <short_t G> using Space = RT<NonUniformBSpline<real_t, G, 2>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{
        NonUniformBSpline<real_t, G, 3>({6}, init::greville, options),
        NonUniformBSpline<real_t, G, 2>({5}, init::greville, options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(RT1D, Interior, RT1D);
} // namespace
} // namespace iganet::unittests
