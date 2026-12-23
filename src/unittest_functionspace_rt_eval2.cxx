// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct RT2D {
  static constexpr std::array<int64_t, 2> counts{5, 6};
  template <short_t G> using Space = RT<NonUniformBSpline<real_t, G, 2, 3>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{
        NonUniformBSpline<real_t, G, 3, 3>({6, 6}, init::greville, options),
        NonUniformBSpline<real_t, G, 2, 4>({5, 7}, init::greville, options),
        NonUniformBSpline<real_t, G, 2, 3>({5, 6}, init::greville, options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(RT2D, Interior, RT2D);
} // namespace
} // namespace iganet::unittests
