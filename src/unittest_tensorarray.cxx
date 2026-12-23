/**
   @file unittests/src/unittest_tensorarray.cxx

   @brief Tensor array utility unittests

   @author Matthias Moller

   @copyright This file is part of the IgANet project

   This Source Code Form is subject to the terms of the Mozilla Public
   License, v. 2.0. If a copy of the MPL was not distributed with this
   file, You can obtain one at http://mozilla.org/MPL/2.0/.
*/

#include <iganet/iganet.h>
#include <gtest/gtest.h>
#include <sstream>

TEST(TensorArray, ConstructsWithShapesOptionsAndAccessors) {
  const std::array<int64_t, 2> shape_storage{2, 2};
  const torch::IntArrayRef shape{shape_storage};
  auto tensors = iganet::utils::to_tensorArray(shape, {1., 2., 3., 4.},
                                                {5., 6., 7., 8.});
  ASSERT_EQ(tensors.size(), 2);
  EXPECT_EQ(tensors[0].sizes(), (torch::IntArrayRef{2, 2}));  
  auto [owned_tensors, accessors] =
      iganet::utils::to_tensorAccessor<double, 2>(tensors, torch::kCPU);
  EXPECT_DOUBLE_EQ(accessors[0][1][0], 3.0);
  EXPECT_DOUBLE_EQ(accessors[1][0][1], 6.0);
  auto [owned_tensor, accessor] =
       iganet::utils::to_tensorAccessor<double, 2>(tensors[0], torch::kCPU);
  EXPECT_DOUBLE_EQ(accessor[1][1], 4.0);
  EXPECT_TRUE(torch::equal(owned_tensor, owned_tensors[0]));
}

TEST(TensorArray, AppliesOperationToEveryTensorAndPrints) {
  auto tensors = iganet::utils::to_tensorArray({-1., 2.}, {-3., 4.});
  auto absolute = TENSORARRAY_FORALL(tensors, abs);
  EXPECT_TRUE(torch::equal(
    absolute[0],
    torch::tensor({1., 2.}, absolute[0].options())));
  EXPECT_TRUE(torch::equal(
    absolute[1],
    torch::tensor({3., 4.}, absolute[1].options())));
  std::ostringstream stream;
  stream << tensors;
  EXPECT_FALSE(stream.str().empty());
}

TEST(TensorArray, OptionsAndShapeOptionsOverloads) {
  auto options = iganet::Options<double>{}.requires_grad(true);
  auto tensors = iganet::utils::to_tensorArray(options, {1., 2.}, {3., 4.});
  EXPECT_TRUE(tensors[0].requires_grad());
  EXPECT_EQ(tensors[1].scalar_type(), torch::kFloat64);

  const std::array<int64_t, 2> shape_storage{1, 2};
  auto shaped = iganet::utils::to_tensorArray(
      torch::IntArrayRef{shape_storage}, options, {1., 2.}, {3., 4.});
  EXPECT_EQ(shaped[0].sizes(), (torch::IntArrayRef{1, 2}));
  EXPECT_TRUE(shaped[1].requires_grad());
}

TEST(TensorArray, BlockTensorAndDeviceAwareAccessorOverloads) {
  iganet::utils::BlockTensor<torch::Tensor, 1, 2> blocks(
      torch::tensor({{1., 2.}}, torch::kFloat64),
      torch::tensor({{3., 4.}}, torch::kFloat64));
  auto [owned_blocks, block_accessors] =
      iganet::utils::to_tensorAccessor<double, 2>(blocks, torch::kCPU);
  EXPECT_DOUBLE_EQ(block_accessors[0][0][1], 2.0);
  EXPECT_DOUBLE_EQ(block_accessors[1][0][0], 3.0);

  iganet::utils::TensorArray<2> tensors{
      torch::tensor({{5., 6.}}, torch::kFloat64),
      torch::tensor({{7., 8.}}, torch::kFloat64)};
  auto [owned, accessors] =
      iganet::utils::to_tensorAccessor<double, 2>(tensors, torch::kCPU);
  EXPECT_DOUBLE_EQ(accessors[0][0][0], 5.0);
  EXPECT_DOUBLE_EQ(accessors[1][0][1], 8.0);
}


TEST(TensorArray, StridedAccessorsShareOnlyTheRequestedStorage) {
  auto backing = torch::arange(24, torch::kDouble).reshape({2, 3, 4});
  auto x = backing.transpose(0, 2);
  ASSERT_FALSE(x.is_contiguous());
  iganet::utils::TensorArray2 tensors{x, x.clone()};
  auto access = iganet::utils::to_tensorAccessor<double, 3>(tensors);
  EXPECT_EQ(access[0].stride(0), x.stride(0));
  access[0][3][2][1] = -10;
  EXPECT_DOUBLE_EQ(backing[1][2][3].item<double>(), -10);
  EXPECT_DOUBLE_EQ(access[1][3][2][1], 23);
  auto [owners, views] =
      iganet::utils::to_tensorAccessor<double, 3>(tensors, torch::kCPU);
  EXPECT_TRUE(owners[0].is_same(x));
  tensors[1] = torch::Tensor{};
  views[1][0][1][1] = 99;
  EXPECT_DOUBLE_EQ(owners[1][0][1][1].item<double>(), 99);
  EXPECT_DOUBLE_EQ(views[0][0][1][1], 16);
}
TEST(TensorArray, DeviceConversionKeepsTemporaryStorageAlive) {
  auto [owners, views] = iganet::utils::to_tensorAccessor<float, 4>(
      iganet::utils::TensorArray1{
          torch::arange(12, torch::kFloat).reshape({2, 1, 2, 3})},
      torch::kCPU);
  EXPECT_TRUE(owners[0].is_cpu());
  EXPECT_FLOAT_EQ(views[0][1][0][1][2], 11);
  if (torch::cuda::is_available()) {
    auto gpu = owners[0].cuda();
    auto [cpu, copied] =
        iganet::utils::to_tensorAccessor<float, 4>(gpu, torch::kCPU);
    EXPECT_TRUE(torch::equal(cpu, owners[0]));
    copied[0][0][0][0] = 42;
    EXPECT_FLOAT_EQ(gpu.flatten()[0].item<float>(), 0);
  }
}
TEST(TensorArray, EmptyAndIncompatibleAccessors) {
  namespace u = iganet::utils;
  u::TensorArray<0> none;
  EXPECT_TRUE((u::to_tensorAccessor<float, 2>(none).empty()));
  u::TensorArray1 empty{torch::empty({0, 3}, torch::kFloat)};
  auto a = u::to_tensorAccessor<float, 2>(empty);
  EXPECT_EQ(a[0].size(0), 0);
  EXPECT_EQ(a[0].size(1), 3);
  EXPECT_THROW((u::to_tensorAccessor<float, 1>(empty)), c10::Error);
  u::TensorArray2 mixed{torch::ones({2}, torch::kFloat),
                        torch::ones({2}, torch::kDouble)};
  EXPECT_THROW((u::to_tensorAccessor<float, 1>(mixed)), c10::Error);
}
