/**
   @file unittests/src/unittest_functionspace.hpp

   @brief Function space unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#pragma once

#include <iganet/iganet.h>

#include <array>
#include <tuple>
#include <utility>

#include <gtest/gtest.h>
#include <unittest_config.hpp>

using namespace iganet::unittests::literals;

class FunctionSpaceTest : public ::testing::Test {
protected:
  using real_t = iganet::unittests::real_t;
  iganet::Options<real_t> options;
};

// Each function space source is built as a separate test executable.
int main(int argc, char **argv) {
  ::testing::InitGoogleTest(&argc, argv);
  iganet::init();
  int result = RUN_ALL_TESTS();
  iganet::finalize();
  return result;
}

namespace iganet::unittests {
template <std::size_t N, class F> void forEachIndex(F f) {
  [&]<std::size_t... I>(std::index_sequence<I...>) {
    (f.template operator()<I>(), ...);
  }(std::make_index_sequence<N>{});
}

// Scalar spaces take one array. Product spaces take one array per component.
template <class Space, class T> auto perComponent(const T &arg) {
  if constexpr (Space::nspaces() == 1)
    return arg;
  else
    return [&]<std::size_t... I>(std::index_sequence<I...>) {
      return std::make_tuple((static_cast<void>(I), arg)...);
    }(std::make_index_sequence<Space::nspaces()>{});
}

template <std::size_t D> auto evaluationPoints(const Options<real_t> &options) {
  using namespace literals;
  utils::TensorArray<D> points;
  points[0] = torch::tensor({0.0_r, 0.1_r, 0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r},
                            options);
  if constexpr (D >= 2)
    points[1] = torch::tensor(
        {1.0_r, 0.2_r, 0.1_r, 0.5_r, 0.9_r, 0.75_r, 0.0_r}, options);
  if constexpr (D >= 3)
    points[2] = torch::tensor(
        {0.2_r, 0.5_r, 0.75_r, 0.9_r, 1.0_r, 0.0_r, 0.1_r}, options);
  if constexpr (D >= 4)
    points[3] = torch::tensor({0.1_r, 0.1_r, 0.2_r, 0.3_r, 0.3_r, 0.0_r, 0.1_r},
                              options);
  return points;
}

constexpr std::array axes{deriv::dx, deriv::dy, deriv::dz, deriv::dt};
} // namespace iganet::unittests
