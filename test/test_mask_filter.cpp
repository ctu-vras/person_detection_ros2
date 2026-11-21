// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Czech Technical University in Prague

/**
 * \file
 * \brief Tests of the validity mask that rejects detections in masked-out parts of the image.
 */

#include <stdexcept>

#include <gtest/gtest.h>
#include <opencv2/core.hpp>

#include <person_detection/mask_filter.hpp>

using person_detection::MaskFilter;

namespace {

//! \brief Width and height of the masks used in the tests.
constexpr int MASK_SIZE = 100;

/**
 * \brief A mask with the left half black (invalid) and the right half white (valid).
 * \param[in] type Type of the returned image, the used pixel values are either 0 or 255.
 */
cv::Mat halfMask(const int type) {
  cv::Mat mask(cv::Size(MASK_SIZE, MASK_SIZE), type, cv::Scalar::all(0));
  const int channels = mask.channels();
  for (int y = 0; y < MASK_SIZE; ++y) {
    auto* row = mask.ptr<uchar>(y);
    for (int x = MASK_SIZE / 2; x < MASK_SIZE; ++x) {
      for (int c = 0; c < channels; ++c) {
        row[static_cast<size_t>(x) * channels + c] = 255;
      }
    }
  }
  return mask;
}

}  // namespace

TEST(MaskFilter, EmptyMaskAcceptsEverything) {
  const MaskFilter mask;
  EXPECT_TRUE(mask.empty());
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(10, 10, 20, 20)));
  EXPECT_TRUE(mask.accepts(cv::Rect2d(10, 10, 20, 20), 1.0));
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(-100, -100, 1000, 1000)));
}

TEST(MaskFilter, ThrowsOnEmptyImage) {
  const cv::Mat empty;
  EXPECT_THROW(MaskFilter{empty}, std::invalid_argument);
}

TEST(MaskFilter, FullyValidAndFullyInvalidMasks) {
  const cv::Mat valid(cv::Size(MASK_SIZE, MASK_SIZE), CV_8UC1, cv::Scalar(255));
  const cv::Mat invalid(cv::Size(MASK_SIZE, MASK_SIZE), CV_8UC1, cv::Scalar(0));

  const MaskFilter validMask(valid);
  EXPECT_FALSE(validMask.empty());
  EXPECT_EQ(cv::Size(MASK_SIZE, MASK_SIZE), validMask.size());
  EXPECT_DOUBLE_EQ(1.0, validMask.validArea());
  EXPECT_DOUBLE_EQ(1.0, validMask.validFraction(cv::Rect2d(10, 20, 30, 40)));
  EXPECT_TRUE(validMask.accepts(cv::Rect2d(10, 20, 30, 40), 1.0));

  const MaskFilter invalidMask(invalid);
  EXPECT_DOUBLE_EQ(0.0, invalidMask.validArea());
  EXPECT_DOUBLE_EQ(0.0, invalidMask.validFraction(cv::Rect2d(10, 20, 30, 40)));
  EXPECT_FALSE(invalidMask.accepts(cv::Rect2d(10, 20, 30, 40), 0.5));
  // the whole box is invalid, but it still passes when nothing is tolerated
  EXPECT_TRUE(invalidMask.accepts(cv::Rect2d(10, 20, 30, 40), 0.0));
}

TEST(MaskFilter, MaskIsBinarised) {
  // Everything up to the threshold is invalid and everything above it valid, no matter how far from black or white.
  cv::Mat soft(cv::Size(MASK_SIZE, MASK_SIZE), CV_8UC1, cv::Scalar(0));
  soft(cv::Rect(25, 0, 25, MASK_SIZE)) = cv::Scalar(127);  // still black
  soft(cv::Rect(50, 0, 25, MASK_SIZE)) = cv::Scalar(128);  // already white
  soft(cv::Rect(75, 0, 25, MASK_SIZE)) = cv::Scalar(255);

  const MaskFilter mask(soft);
  EXPECT_DOUBLE_EQ(0.0, mask.validFraction(cv::Rect2d(0, 0, 25, MASK_SIZE)));
  EXPECT_DOUBLE_EQ(0.0, mask.validFraction(cv::Rect2d(25, 0, 25, MASK_SIZE)));
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(50, 0, 25, MASK_SIZE)));
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(75, 0, 25, MASK_SIZE)));
  EXPECT_DOUBLE_EQ(0.5, mask.validArea());
}

TEST(MaskFilter, ColorAndAlphaMasksAreConvertedToGrayscale) {
  const MaskFilter gray(halfMask(CV_8UC1));
  const MaskFilter bgr(halfMask(CV_8UC3));
  const MaskFilter bgra(halfMask(CV_8UC4));

  const cv::Rect2d rightHalf(MASK_SIZE / 2, 0, MASK_SIZE / 2, MASK_SIZE);
  const cv::Rect2d leftHalf(0, 0, MASK_SIZE / 2, MASK_SIZE);
  EXPECT_DOUBLE_EQ(1.0, gray.validFraction(rightHalf));
  EXPECT_DOUBLE_EQ(1.0, bgr.validFraction(rightHalf));
  EXPECT_DOUBLE_EQ(1.0, bgra.validFraction(rightHalf));
  EXPECT_DOUBLE_EQ(0.0, gray.validFraction(leftHalf));
  EXPECT_DOUBLE_EQ(0.0, bgr.validFraction(leftHalf));
  EXPECT_DOUBLE_EQ(0.0, bgra.validFraction(leftHalf));
}

TEST(MaskFilter, SixteenBitMaskIsScaledToEightBits) {
  cv::Mat mask(cv::Size(MASK_SIZE, MASK_SIZE), CV_16UC1, cv::Scalar(0));
  mask(cv::Rect(MASK_SIZE / 2, 0, MASK_SIZE / 2, MASK_SIZE)) = cv::Scalar(65535);

  const MaskFilter filter(mask);
  EXPECT_DOUBLE_EQ(1.0, filter.validFraction(cv::Rect2d(MASK_SIZE / 2, 0, MASK_SIZE / 2, MASK_SIZE)));
  EXPECT_DOUBLE_EQ(0.0, filter.validFraction(cv::Rect2d(0, 0, MASK_SIZE / 2, MASK_SIZE)));
}

TEST(MaskFilter, ValidFractionOfPartiallyMaskedBox) {
  const MaskFilter mask(halfMask(CV_8UC1));

  // The box covers 25 columns of the invalid half and 25 columns of the valid half.
  EXPECT_DOUBLE_EQ(0.5, mask.validFraction(cv::Rect2d(MASK_SIZE / 4, 0, MASK_SIZE / 2, MASK_SIZE / 2)));
  EXPECT_TRUE(mask.accepts(cv::Rect2d(MASK_SIZE / 4, 0, MASK_SIZE / 2, MASK_SIZE / 2), 0.5));
  EXPECT_FALSE(mask.accepts(cv::Rect2d(MASK_SIZE / 4, 0, MASK_SIZE / 2, MASK_SIZE / 2), 0.5 + 1e-6));
  // A detection whose major area lies in the invalid half is rejected as soon as more than half is demanded.
  EXPECT_DOUBLE_EQ(25.0 / 75.0, mask.validFraction(cv::Rect2d(0, 0, MASK_SIZE * 3 / 4, MASK_SIZE)));
  EXPECT_FALSE(mask.accepts(cv::Rect2d(0, 0, MASK_SIZE * 3 / 4, MASK_SIZE), 0.5));
  EXPECT_TRUE(mask.accepts(cv::Rect2d(0, 0, MASK_SIZE * 3 / 4, MASK_SIZE), 0.3));
}

TEST(MaskFilter, PartOfBoxOutsideOfTheImageIsIgnored) {
  const MaskFilter mask(halfMask(CV_8UC1));

  // The part of the box that is outside of the image is not counted as invalid.
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(MASK_SIZE / 2, 0, MASK_SIZE, MASK_SIZE)));
  EXPECT_DOUBLE_EQ(0.0, mask.validFraction(cv::Rect2d(-MASK_SIZE, 0, 3 * MASK_SIZE / 2, MASK_SIZE)));
  // A box that does not overlap the image at all cannot be judged by the mask.
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(MASK_SIZE, 0, 10, 10)));
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(-20, -20, 10, 10)));
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(0, 0, 0, 0)));
  // A box with a negative size is not a half-plane spanning the whole image, it is just an empty box.
  EXPECT_DOUBLE_EQ(1.0, mask.validFraction(cv::Rect2d(0, 0, -MASK_SIZE, -MASK_SIZE)));
}

TEST(MaskFilter, ResizingKeepsTheMaskSemantics) {
  const MaskFilter mask(halfMask(CV_8UC1));

  // Halving the resolution maps every second pixel, so the result is exactly the same mask in half the size.
  const MaskFilter smaller = mask.resized(cv::Size(MASK_SIZE / 2, MASK_SIZE / 2));
  EXPECT_EQ(cv::Size(MASK_SIZE / 2, MASK_SIZE / 2), smaller.size());
  EXPECT_DOUBLE_EQ(1.0, smaller.validFraction(cv::Rect2d(MASK_SIZE / 4, 0, MASK_SIZE / 4, MASK_SIZE / 2)));
  EXPECT_DOUBLE_EQ(0.0, smaller.validFraction(cv::Rect2d(0, 0, MASK_SIZE / 4, MASK_SIZE / 2)));
  EXPECT_DOUBLE_EQ(0.5, smaller.validArea());

  // Interpolation makes the mask edge blurry, so it can move by a pixel or two when the mask is made larger.
  const MaskFilter larger = mask.resized(cv::Size(2 * MASK_SIZE, 2 * MASK_SIZE));
  EXPECT_EQ(cv::Size(2 * MASK_SIZE, 2 * MASK_SIZE), larger.size());
  EXPECT_DOUBLE_EQ(1.0, larger.validFraction(cv::Rect2d(MASK_SIZE + 2, 0, MASK_SIZE - 2, MASK_SIZE)));
  EXPECT_DOUBLE_EQ(0.0, larger.validFraction(cv::Rect2d(0, 0, MASK_SIZE - 2, MASK_SIZE)));
  EXPECT_NEAR(0.5, larger.validArea(), 0.01);

  // Resizing to the same resolution is a no-op.
  const MaskFilter same = mask.resized(cv::Size(MASK_SIZE, MASK_SIZE));
  EXPECT_EQ(cv::Size(MASK_SIZE, MASK_SIZE), same.size());
  EXPECT_DOUBLE_EQ(0.5, same.validFraction(cv::Rect2d(MASK_SIZE / 4, 0, MASK_SIZE / 2, MASK_SIZE / 2)));
}
