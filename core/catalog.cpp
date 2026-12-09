// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include "catalog.h"

#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <set>

#include "sha256.h"

namespace fht {

namespace fs = std::filesystem;

namespace {

std::vector<std::string> split_paths(const char* value) {
  std::vector<std::string> out;
  if (!value) return out;
  std::string s(value), part;
  for (char c : s) {
    if (c == ':') {
      if (!part.empty()) out.push_back(part);
      part.clear();
    } else {
      part += c;
    }
  }
  if (!part.empty()) out.push_back(part);
  return out;
}

std::string lower(std::string s) {
  for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

bool valid_id(const std::string& id) {
  if (id.empty() || id.size() > 64) return false;
  for (char c : id)
    if (!(std::islower(static_cast<unsigned char>(c)) || std::isdigit(static_cast<unsigned char>(c)) || c == '-' ||
          c == '_' || c == '.'))
      return false;
  return true;
}

}

const char* to_string(ModelStatus status) {
  switch (status) {
    case ModelStatus::Ok: return "ok";
    case ModelStatus::MissingFiles: return "missing_files";
    case ModelStatus::HashMismatch: return "hash_mismatch";
    case ModelStatus::MissingBackend: return "missing_backend";
    case ModelStatus::Invalid: return "invalid";
  }
  return "invalid";
}

bool load_manifest(const std::string& path, Manifest& out, std::string* error) {
  json::Value v;
  if (!json::parse_file(path, v, error)) return false;
  auto fail = [&](const std::string& what) {
    if (error) *error = path + ": " + what;
    return false;
  };
  if (!v.is_object()) return fail("not a JSON object");
  out = Manifest{};
  out.schema = int(v["schema"].as_int(0));
  if (out.schema != 1) return fail("unsupported schema " + std::to_string(out.schema));
  out.id = v["id"].as_string();
  if (!valid_id(out.id)) return fail("bad id \"" + out.id + "\" (lowercase letters, digits, - _ . only)");
  out.display_name = v["display_name"].string_or(out.id);
  out.description = v["description"].as_string();
  out.backend = v["backend"].as_string();
  if (!valid_id(out.backend)) return fail("bad backend \"" + out.backend + "\"");
  for (const auto& a : v["aliases"].items())
    if (a.is_string()) out.aliases.push_back(lower(a.as_string()));
  for (const auto& r : v["roles"].items())
    if (r.is_string()) out.roles.push_back(r.as_string());
  out.path = path;
  out.dir = fs::path(path).parent_path().string();
  if (!v["files"].is_array() || v["files"].size() == 0) return fail("no files");
  for (const auto& f : v["files"].items()) {
    ModelFile m;
    m.path = f["path"].as_string();
    if (m.path.empty()) return fail("a file without a path");
    m.full = (fs::path(out.dir) / m.path).lexically_normal().string();
    m.sha256 = lower(f["sha256"].as_string());
    if (!m.sha256.empty() && m.sha256.size() != 64) return fail(m.path + ": sha256 must be 64 hex digits");
    m.role = f["role"].as_string();
    out.files.push_back(std::move(m));
  }
  out.license = v["license"];
  out.provenance = v["provenance"];
  out.runtime = v["runtime"];
  return true;
}

bool HashCache::matches(const std::string& path, const std::string& want, std::string* got, std::string* error) {
  struct stat st{};
  if (stat(path.c_str(), &st) != 0) {
    if (error) *error = path + ": missing";
    return false;
  }
  const int64_t mtime_ns = int64_t(st.st_mtim.tv_sec) * 1000000000 + st.st_mtim.tv_nsec;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(path);
    if (it != entries_.end() && it->second.size == uint64_t(st.st_size) && it->second.inode == uint64_t(st.st_ino) &&
        it->second.mtime_ns == mtime_ns) {
      if (got) *got = it->second.hex;
      return it->second.hex == want;
    }
  }
  std::string hex;
  if (!sha256_file(path, hex, error)) return false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_[path] = Entry{uint64_t(st.st_size), uint64_t(st.st_ino), mtime_ns, hex};
  }
  if (got) *got = hex;
  return hex == want;
}

CatalogOptions default_catalog_options(const std::string& install_root) {
  CatalogOptions o;
  o.install_root = install_root;
  o.extra_roots = split_paths(std::getenv("FHT_MODEL_PATH"));
  if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg)
    o.user_root = std::string(xdg) + "/frame-hand-tracking/models";
  else if (const char* home = std::getenv("HOME"); home && *home)
    o.user_root = std::string(home) + "/.local/share/frame-hand-tracking/models";
  o.backend_dirs = split_paths(std::getenv("FHT_BACKEND_PATH"));
  if (!install_root.empty()) o.backend_dirs.push_back(install_root + "/build/lib");
  return o;
}

std::string find_backend_library(const std::vector<std::string>& dirs, const std::string& backend) {
  std::vector<std::string> names = {"libfht_backend_" + backend + ".so"};
  if (backend == "mercury") names.push_back("libframehand_mercury_v10.so");
  std::error_code ec;
  for (const auto& dir : dirs)
    for (const auto& name : names) {
      fs::path p = fs::path(dir) / name;
      if (fs::is_regular_file(p, ec)) return p.string();
    }
  return {};
}

std::vector<CatalogEntry> scan_catalog(const CatalogOptions& options, HashCache& cache) {
  struct Root {
    std::string dir, source;
  };
  std::vector<Root> roots;
  for (const auto& r : options.extra_roots) roots.push_back({r, "env"});
  if (!options.install_root.empty()) {
    roots.push_back({options.install_root + "/models", "install"});
    std::error_code ec;
    const fs::path addons = fs::path(options.install_root) / "addons";
    if (fs::is_directory(addons, ec)) {
      std::vector<std::string> found;
      for (const auto& e : fs::directory_iterator(addons, ec))
        if (e.is_directory(ec)) found.push_back((e.path() / "models").string());
      std::sort(found.begin(), found.end());
      for (const auto& f : found) roots.push_back({f, "addon"});
    }
  }
  if (!options.user_root.empty()) roots.push_back({options.user_root, "user"});

  std::vector<CatalogEntry> out;
  std::set<std::string> seen;
  for (const auto& root : roots) {
    std::error_code ec;
    if (!fs::is_directory(root.dir, ec)) continue;
    std::vector<fs::path> manifests;
    for (const auto& e : fs::directory_iterator(root.dir, ec)) {
      fs::path m = e.path() / "manifest.json";
      if (e.is_directory(ec) && fs::is_regular_file(m, ec)) manifests.push_back(m);
    }
    std::sort(manifests.begin(), manifests.end());
    for (const auto& m : manifests) {
      CatalogEntry entry;
      entry.source = root.source;
      std::string error;
      if (!load_manifest(m.string(), entry.manifest, &error)) {
        entry.status = ModelStatus::Invalid;
        entry.reason = error;
        entry.manifest.path = m.string();
        entry.manifest.id = m.parent_path().filename().string();
        out.push_back(std::move(entry));
        continue;
      }
      if (!seen.insert(entry.manifest.id).second) continue;
      entry.status = ModelStatus::Ok;
      for (const auto& f : entry.manifest.files) {
        if (!fs::is_regular_file(f.full, ec)) {
          entry.status = ModelStatus::MissingFiles;
          entry.reason = f.path + " is missing";
          break;
        }
      }
      if (entry.status == ModelStatus::Ok && options.check_hashes) {
        for (const auto& f : entry.manifest.files) {
          if (f.sha256.empty()) continue;
          std::string got, err;
          if (!cache.matches(f.full, f.sha256, &got, &err)) {
            entry.status = got.empty() ? ModelStatus::MissingFiles : ModelStatus::HashMismatch;
            entry.reason = got.empty() ? err : f.path + " is not the expected file (SHA-256 " + got.substr(0, 12) + "...)";
            break;
          }
        }
      }
      entry.backend_lib = find_backend_library(options.backend_dirs, entry.manifest.backend);
      if (entry.status == ModelStatus::Ok && entry.backend_lib.empty()) {
        entry.status = ModelStatus::MissingBackend;
        entry.reason = "the " + entry.manifest.backend + " backend is not installed";
      }
      out.push_back(std::move(entry));
    }
  }
  return out;
}

json::Value catalog_json(const std::vector<CatalogEntry>& entries) {
  json::Value root = json::Value::object();
  root.set("schema", 1);
  json::Value& models = root.set("models", json::Value::array());
  for (const auto& e : entries) {
    json::Value m = json::Value::object();
    m.set("id", e.manifest.id);
    m.set("display_name", e.manifest.display_name.empty() ? e.manifest.id : e.manifest.display_name);
    json::Value aliases = json::Value::array();
    for (const auto& a : e.manifest.aliases) aliases.push(a);
    m.set("aliases", std::move(aliases));
    m.set("backend", e.manifest.backend);
    json::Value roles = json::Value::array();
    for (const auto& r : e.manifest.roles) roles.push(r);
    m.set("roles", std::move(roles));
    m.set("status", to_string(e.status));
    m.set("reason", e.reason);
    m.set("source", e.source);
    m.set("manifest", e.manifest.path);
    m.set("dir", e.manifest.dir);
    m.set("backend_library", e.backend_lib);
    json::Value files = json::Value::array();
    for (const auto& f : e.manifest.files) {
      json::Value o = json::Value::object();
      o.set("path", f.full);
      o.set("role", f.role);
      files.push(std::move(o));
    }
    m.set("files", std::move(files));
    m.set("license", e.manifest.license);
    m.set("description", e.manifest.description);
    models.push(std::move(m));
  }
  return root;
}

const CatalogEntry* find_model(const std::vector<CatalogEntry>& entries, const std::string& id_or_alias) {
  const std::string want = lower(id_or_alias);
  for (const auto& e : entries) {
    if (e.manifest.id == want) return &e;
    for (const auto& a : e.manifest.aliases)
      if (a == want) return &e;
  }
  return nullptr;
}

}
