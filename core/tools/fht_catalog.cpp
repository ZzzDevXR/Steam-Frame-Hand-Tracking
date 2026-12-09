// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <cstdio>
#include <string>

#include "catalog.h"

int main(int argc, char** argv) {
  std::string root = argc > 1 ? argv[1] : ".";
  if (root == "-h" || root == "--help") {
    std::fprintf(stderr, "usage: %s [install root]\n", argv[0]);
    return 2;
  }
  fht::HashCache cache;
  const auto entries = fht::scan_catalog(fht::default_catalog_options(root), cache);
  std::printf("%s\n", fht::catalog_json(entries).dump(2).c_str());
  for (const auto& e : entries)
    if (e.status != fht::ModelStatus::Ok) return 1;
  return 0;
}
