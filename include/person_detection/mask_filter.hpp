// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Czech Technical University in Prague

/**
 * \file
 * \brief Helper that rejects detections that are mostly in a masked-out part of the image.
 */

#pragma once

#include <opencv2/core.hpp>

namespace person_detection {

//! \brief A binary map of the parts of the camera image where a detection can be accepted.
//!
//! The mask is an image in the same resolution as the processed images, where white pixels denote valid areas and
//! black pixels areas where the detector should not report anything (the robot body visible in the camera, a blind
//! spot behind an obstacle, ...). The mask is binarised when created, so its exact pixel values (and e.g. anti-
//! aliased mask edges) do not matter, and an integral image is precomputed, so checking a detection box takes a
//! constant time regardless of the size of the box or of the mask.
class MaskFilter {
public:
  //! \brief Pixel values above this are considered valid when the mask is binarised.
  static constexpr double BINARY_THRESHOLD = 127.0;

  //! \brief Create an empty mask, which accepts every detection.
  MaskFilter() = default;

  //! \brief Binarise the given mask image and precompute the integral image over it.
  //! \param[in] mask The mask, in the same resolution as the images the detector runs on. It can be grayscale,
  //! color or soft-edged; it is always converted to single-channel 8-bit values and thresholded on
  //! \ref BINARY_THRESHOLD (the alpha channel of images with four channels is ignored). 16-bit images are
  //! scaled down to the 8-bit range.
  //! \throw std::invalid_argument if the mask is empty.
  explicit MaskFilter(const cv::Mat& mask);

  //! \brief Whether this is the empty mask accepting everything.
  bool empty() const {
    return binary_.empty();
  }

  //! \brief The resolution the mask is set for.
  const cv::Size& size() const {
    return size_;
  }

  //! \brief The same mask rescaled to a different resolution.
  //! \details The mask is interpolated and binarised again, so that thin structures do not disappear when the mask
  //! is made smaller.
  //! \param[in] size The resolution the returned mask should have.
  //! \return A copy of this mask if it already has the requested resolution.
  MaskFilter resized(const cv::Size& size) const;

  //! \brief Fraction of the given detection box that lies on valid pixels.
  //! \param[in] box The detection box in image coordinates. It may be partially outside of the image.
  //! \return The fraction in range <tt>[0, 1]</tt>. The part of the box outside of the image is ignored, so a
  //! detection sticking out of the image is not penalised for it. A box that lies outside of the image
  //! completely returns 1 because there is nothing saying it should not be there. An empty mask returns 1.
  double validFraction(const cv::Rect2d& box) const;

  //! \brief Whether at least \p min_valid_fraction of the given detection box lies on valid pixels.
  //! \param[in] box The detection box in image coordinates.
  //! \param[in] min_valid_fraction The tolerated fraction of the box area that can lie on invalid pixels.
  bool accepts(const cv::Rect2d& box, double min_valid_fraction) const;

  //! \brief Fraction of the whole mask area that is valid, useful when reporting the mask status.
  double validArea() const;

private:
  //! \brief Binarise the given mask image to a single-channel 8-bit image with valid pixels set to 255.
  static cv::Mat binarize(const cv::Mat& mask);

  //! \brief Number of valid pixels in the rectangle spanning from <tt>(0, 0)</tt> to <tt>(x, y)</tt>.
  int validPixelsTo(int x, int y) const;

  cv::Size size_{0, 0};
  //! \brief The binarised mask, \c CV_8UC1 with the valid pixels set to 255.
  cv::Mat binary_;
  //! \brief The integral image over the binarised mask, counting the valid pixels (the mask scaled to 0/1).
  cv::Mat integral_;
};

}  // namespace person_detection
