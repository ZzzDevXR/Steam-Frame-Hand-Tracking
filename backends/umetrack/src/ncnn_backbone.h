// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: CC-BY-NC-4.0
#pragma once

#include <memory>
#include <string>

#include "onnx_network.h"

namespace fht::umetrack {
std::unique_ptr<Backbone> open_ncnn_backbone(const std::string& description, const std::string& weights_fp32, bool fp16,
                                             int threads, std::string* error);

}
