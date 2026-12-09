// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "json.h"

namespace fht {

struct ModelFile {
  std::string path;
  std::string full;
  std::string sha256;
  std::string role;
};

struct Manifest {
  int schema = 0;
  std::string id, display_name, description, backend;
  std::vector<std::string> aliases, roles;
  std::vector<ModelFile> files;
  json::Value license, provenance, runtime;
  std::string dir;
  std::string path;
};

bool load_manifest(const std::string& path, Manifest& out, std::string* error);

enum class ModelStatus { Ok, MissingFiles, HashMismatch, MissingBackend, Invalid };
const char* to_string(ModelStatus status);

struct CatalogEntry {
  Manifest manifest;
  ModelStatus status = ModelStatus::Invalid;
  std::string reason;
  std::string source;
  std::string backend_lib;
};

class HashCache {
 public:
  bool matches(const std::string& path, const std::string& want, std::string* got, std::string* error);

 private:
  struct Entry {
    uint64_t size = 0, inode = 0;
    int64_t mtime_ns = 0;
    std::string hex;
  };
  std::mutex mutex_;
  std::map<std::string, Entry> entries_;
};

struct CatalogOptions {
  std::string install_root;
  std::vector<std::string> extra_roots;
  std::string user_root;
  std::vector<std::string> backend_dirs;
  bool check_hashes = true;
};

CatalogOptions default_catalog_options(const std::string& install_root);

std::vector<CatalogEntry> scan_catalog(const CatalogOptions& options, HashCache& cache);
json::Value catalog_json(const std::vector<CatalogEntry>& entries);
const CatalogEntry* find_model(const std::vector<CatalogEntry>& entries, const std::string& id_or_alias);

std::string find_backend_library(const std::vector<std::string>& dirs, const std::string& backend);

}
