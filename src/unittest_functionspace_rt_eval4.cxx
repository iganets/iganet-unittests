// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct RT4D {
  static constexpr std::array<int64_t, 4> counts{5, 6, 7, 4};
  template <short_t G>
  using Space = RT<NonUniformBSpline<real_t, G, 2, 3, 4, 1>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{
        NonUniformBSpline<real_t, G, 3, 3, 4, 1>({6, 6, 7, 4}, init::greville,
                                                 options),
        NonUniformBSpline<real_t, G, 2, 4, 4, 1>({5, 7, 7, 4}, init::greville,
                                                 options),
        NonUniformBSpline<real_t, G, 2, 3, 5, 1>({5, 6, 8, 4}, init::greville,
                                                 options),
        NonUniformBSpline<real_t, G, 2, 3, 4, 2>({5, 6, 7, 5}, init::greville,
                                                 options),
        NonUniformBSpline<real_t, G, 2, 3, 4, 1>({5, 6, 7, 4}, init::greville,
                                                 options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(RT4D, Interior, RT4D);
} // namespace
} // namespace iganet::unittests
