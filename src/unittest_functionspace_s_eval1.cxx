// SPDX-License-Identifier: MPL-2.0

#include "unittest_functionspace_eval.hpp"

namespace iganet::unittests {
namespace {
struct S1D {
  static constexpr std::array<int64_t, 1> counts{5};
  template <short_t G> using Space = S<UniformBSpline<real_t, G, 2>>;

  template <short_t G> static auto references(const Options<real_t> &options) {
    return std::tuple{
        UniformBSpline<real_t, G, 2>({5}, init::greville, options)};
  }
};
INSTANTIATE_TYPED_TEST_SUITE_P(S1D, Interior, S1D);
} // namespace
} // namespace iganet::unittests
