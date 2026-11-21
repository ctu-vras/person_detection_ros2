// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Czech Technical University in Prague

/**
 * \file
 * \brief Implementation of a helper that rejects detections that are mostly in a masked-out part of the image.
 */

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

#include <person_detection/mask_filter.hpp>

namespace person_detection {

MaskFilter::MaskFilter(const cv::Mat& mask) : binary_(binarize(mask)) {
  size_ = binary_.size();
  cv::Mat valid_pixels;
  // Scale the mask to 0/1 before integrating it, so that the sum over a whole large mask still fits into integers.
  binary_.convertTo(valid_pixels, CV_8U, 1.0 / 255.0);
  cv::integral(valid_pixels, integral_, CV_32S);
}

MaskFilter MaskFilter::resized(const cv::Size& size) const {
  if (size == size_) {
    return *this;
  }
  cv::Mat resized_binary;
  // Interpolate the binarised mask and binarise it again, which keeps the mask edges roughly where they were.
  cv::resize(binary_, resized_binary, size, 0.0, 0.0, cv::INTER_LINEAR);
  return MaskFilter(resized_binary);
}

double MaskFilter::validFraction(const cv::Rect2d& box) const {
  if (binary_.empty()) {
    return 1.0;
  }
  const double x0 = std::max(box.x, 0.0);
  const double y0 = std::max(box.y, 0.0);
  // A box with a negative size would have its right edge behind its left one, so take its size as non-negative.
  const double right = box.x + std::max(box.width, 0.0);
  const double bottom = box.y + std::max(box.height, 0.0);
  const double x1 = std::min(right, static_cast<double>(size_.width));
  const double y1 = std::min(bottom, static_cast<double>(size_.height));
  if (x1 <= x0 || y1 <= y0) {
    return 1.0;  // the box is not in the image at all, so the mask has no opinion on it
  }

  // Round the box to the whole pixels it touches.
  const auto ix0 = static_cast<int>(std::floor(x0));
  const auto iy0 = static_cast<int>(std::floor(y0));
  const auto ix1 = static_cast<int>(std::ceil(x1));
  const auto iy1 = static_cast<int>(std::ceil(y1));

  const int valid =
    validPixelsTo(ix1, iy1) - validPixelsTo(ix0, iy1) - validPixelsTo(ix1, iy0) + validPixelsTo(ix0, iy0);
  const auto area = static_cast<double>(ix1 - ix0) * static_cast<double>(iy1 - iy0);
  return static_cast<double>(valid) / area;
}

bool MaskFilter::accepts(const cv::Rect2d& box, const double min_valid_fraction) const {
  return validFraction(box) >= min_valid_fraction;
}

double MaskFilter::validArea() const {
  return validFraction(cv::Rect2d(0.0, 0.0, static_cast<double>(size_.width), static_cast<double>(size_.height)));
}

cv::Mat MaskFilter::binarize(const cv::Mat& mask) {
  if (mask.empty()) {
    throw std::invalid_argument("The validity mask is empty.");
  }

  cv::Mat gray;
  if (mask.channels() > 1) {
    cv::cvtColor(mask, gray, mask.channels() == 4 ? cv::COLOR_BGRA2GRAY : cv::COLOR_BGR2GRAY);
  } else if (mask.depth() == CV_8U) {
    gray = mask;
  } else {
    // 16-bit PNG masks carry the values scaled to the whole 16-bit range.
    const double scale = mask.depth() == CV_16U ? 255.0 / 65535.0 : 1.0;
    mask.convertTo(gray, CV_8U, scale);
  }

  cv::Mat binary;
  cv::threshold(gray, binary, BINARY_THRESHOLD, 255.0, cv::THRESH_BINARY);
  return binary;
}

int MaskFilter::validPixelsTo(int x, int y) const {
  return integral_.at<int>(y, x);
}

}  // namespace person_detection
