// SPDX-FileCopyrightText: 2026 ZzzDevXR
// SPDX-License-Identifier: MIT
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <zstd.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "catalog.h"
#include "fht/fht_core.h"
#include "fht/head_pose_packet.h"
#include "head_pose.h"
#include "json.h"
#include "plugin.h"
#include "ports.h"
#include "replay.h"
#include "sha256.h"

namespace fs = std::filesystem;
using namespace fht;

namespace {

int g_checks = 0, g_failures = 0;

#define CHECK(cond)                                                                \
  do {                                                                             \
    ++g_checks;                                                                    \
    if (!(cond)) {                                                                 \
      ++g_failures;                                                                \
      std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
    }                                                                              \
  } while (0)
#define CHECK_NEAR(a, b, eps) CHECK(std::fabs(double(a) - double(b)) <= (eps))

std::string temp_dir() {
  char tmpl[] = "/tmp/fht_test_XXXXXX";
  const char* d = mkdtemp(tmpl);
  return d ? d : "/tmp";
}

void write_text(const std::string& path, const std::string& text) {
  fs::create_directories(fs::path(path).parent_path());
  std::ofstream(path, std::ios::binary) << text;
}

void put16(std::vector<uint8_t>& b, size_t at, uint16_t v) {
  b[at] = uint8_t(v);
  b[at + 1] = uint8_t(v >> 8);
}
void put32(std::vector<uint8_t>& b, size_t at, uint32_t v) {
  for (int i = 0; i < 4; ++i) b[at + i] = uint8_t(v >> (8 * i));
}
void put64(std::vector<uint8_t>& b, size_t at, uint64_t v) {
  for (int i = 0; i < 8; ++i) b[at + i] = uint8_t(v >> (8 * i));
}

void test_json() {
  std::string error;
  json::Value v = json::Value::parse(R"({"a": [1, 2.5, -3e2, true, null], "s": "x\"yé\n", "o": {}})", &error);
  CHECK(error.empty());
  CHECK(v["a"].size() == 5);
  CHECK_NEAR(v["a"][1].as_number(), 2.5, 1e-12);
  CHECK_NEAR(v["a"][2].as_number(), -300, 1e-12);
  CHECK(v["a"][3].as_bool());
  CHECK(v["a"][4].is_null());
  CHECK(v["s"].as_string() == "x\"y\xc3\xa9\n");
  CHECK(v["o"].is_object() && v["o"].size() == 0);
  CHECK(v["missing"]["deeper"].is_null());
  json::Value again = json::Value::parse(v.dump(), &error);
  CHECK(error.empty() && again.dump() == v.dump());
  CHECK(json::Value::parse(v.dump(2), &error).dump() == v.dump());
  json::Value::parse("{\"a\": 1} x", &error);
  CHECK(!error.empty());
  error.clear();
  json::Value::parse("[1, 2", &error);
  CHECK(!error.empty());
  json::Value o = json::Value::object();
  o.set("b", 1);
  o.set("a", "two");
  o.set("b", 3);
  CHECK(o.dump() == "{\"b\":3,\"a\":\"two\"}");
}

void test_hashes() {
  CHECK(sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const char* two_blocks = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  CHECK(sha256_hex(two_blocks, std::strlen(two_blocks)) ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  std::string million(1000000, 'a');
  Sha256 chunked;
  for (size_t at = 0; at < million.size();) {
    const size_t n = std::min<size_t>(million.size() - at, 1 + at % 997);
    chunked.update(million.data() + at, n);
    at += n;
  }
  CHECK(chunked.hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
  CHECK(crc32c("123456789", 9) == 0xE3069283u);
  CHECK(crc32c("", 0) == 0);
  CHECK(crc32c("456789", 6, crc32c("123", 3)) == 0xE3069283u);
}

void test_pavg() {
  std::mt19937 rng(3);
  for (auto [w, h] : {std::pair<uint32_t, uint32_t>{37, 23}, {1, 5}, {9, 1}, {64, 64}}) {
    std::vector<uint8_t> img(size_t(w) * h), res(img.size()), back(img.size());
    for (auto& p : img) p = uint8_t(rng());
    pavg_encode(img.data(), res.data(), w, h);
    pavg_decode(res.data(), back.data(), w, h);
    CHECK(back == img);
  }
}

void test_catalog() {
  const std::string root = temp_dir();
  write_text(root + "/models/weights.bin", "hello weights");
  const std::string good = sha256_hex("hello weights", 13);
  write_text(root + "/models/alpha/manifest.json",
             R"({"schema":1,"id":"alpha","display_name":"Alpha","aliases":["Stock"],"backend":"test",
                 "files":[{"path":"../weights.bin","sha256":")" + good + R"(","role":"keypoints"}],
                 "license":{"spdx":"MIT","asset":"main"}})");
  write_text(root + "/models/beta/manifest.json",
             R"({"schema":1,"id":"beta","backend":"test","files":[{"path":"missing.onnx","sha256":")" + good +
                 R"("}]})");
  write_text(root + "/models/gamma/manifest.json",
             R"({"schema":1,"id":"gamma","backend":"test","files":[{"path":"../weights.bin","sha256":")" +
                 std::string(64, '0') + R"("}]})");
  write_text(root + "/models/delta/manifest.json", R"({"schema":2,"id":"delta"})");
  write_text(root + "/models/epsilon/manifest.json",
             R"({"schema":1,"id":"epsilon","backend":"nothere","files":[{"path":"../weights.bin"}]})");

  CatalogOptions o;
  o.install_root = root;
  o.backend_dirs = {root + "/lib"};
  HashCache cache;
  auto entries = scan_catalog(o, cache);
  auto status = [&](const std::string& id) {
    const CatalogEntry* e = find_model(entries, id);
    return e ? std::string(to_string(e->status)) : std::string("absent");
  };
  CHECK(status("alpha") == "missing_backend");
  write_text(root + "/lib/libfht_backend_test.so", "not really a library");
  entries = scan_catalog(o, cache);
  CHECK(status("alpha") == "ok");
  CHECK(status("stock") == "ok");
  CHECK(status("beta") == "missing_files");
  CHECK(status("gamma") == "hash_mismatch");
  CHECK(status("delta") == "invalid");
  CHECK(status("epsilon") == "missing_backend");
  json::Value j = catalog_json(entries);
  CHECK(j["schema"].as_int() == 1 && j["models"].size() == 5);

  write_text(root + "/models/weights.bin", "other weights");
  entries = scan_catalog(o, cache);
  CHECK(status("alpha") == "hash_mismatch");

  write_text(root + "/env/alpha/manifest.json",
             R"({"schema":1,"id":"alpha","backend":"test","files":[{"path":"../../models/weights.bin"}]})");
  o.extra_roots = {root + "/env"};
  entries = scan_catalog(o, cache);
  const CatalogEntry* a = find_model(entries, "alpha");
  CHECK(a && a->source == "env" && a->status == ModelStatus::Ok);

  CHECK(find_backend_library({root + "/lib"}, "test") == root + "/lib/libfht_backend_test.so");
  CHECK(find_backend_library({root + "/lib"}, "none").empty());
  fs::remove_all(root);
}

void host_log(void* user, int, const char*) { ++*static_cast<int*>(user); }

void test_plugin() {
  std::string error;
  setenv("FHT_FAKE_REFUSE", "1", 1);
  CHECK(load_backend_library(FHT_FAKE_BACKEND, &error) == nullptr);
  CHECK(error.find("does not support backend ABI") != std::string::npos);
  unsetenv("FHT_FAKE_REFUSE");
  const BackendLibrary* lib = load_backend_library(FHT_FAKE_BACKEND, &error);
  CHECK(lib != nullptr);
  if (!lib) return;
  CHECK(std::string(lib->info->id) == "fake");
  CHECK(lib->info->caps & FHT_CAP_DETECT);
  CHECK(load_backend_library(FHT_FAKE_BACKEND, &error) == lib);
  CHECK(load_backend_library("/nonexistent/libfht_backend_x.so", &error) == nullptr);

  int logs = 0;
  fht_host host{sizeof(fht_host), host_log, nullptr, nullptr, &logs};
  fht_rig rig{};
  rig.struct_size = sizeof rig;
  rig.num_cameras = 2;
  auto broken = BackendInstance::create(*lib, host, rig, "/models/broken/manifest.json", &error);
  CHECK(!broken && error.find("the manifest says broken") != std::string::npos);
  auto b = BackendInstance::create(*lib, host, rig, "/models/fake/manifest.json", &error);
  CHECK(b != nullptr);
  if (!b) return;
  CHECK(logs == 1);
  uint8_t px[4] = {};
  fht_image images[2] = {{0, 2, 2, 2, px}, {1, 2, 2, 2, px}};
  fht_frame_in in{};
  in.struct_size = sizeof in;
  in.t_ns = 123;
  in.num_images = 2;
  in.images = images;
  in.paused_mask = 2;
  fht_frame_out out{};
  CHECK(b->process(in, out) == FHT_OK);
  CHECK(out.t_ns == 123 && out.hands[0].state == FHT_HAND_TRACKED && out.hands[0].views_used_mask == 3);
  CHECK_NEAR(out.hands[0].joints[5].head_from_joint.p[2], -0.4, 1e-6);
  CHECK(out.hands[1].state == FHT_HAND_NONE && out.hands[1].reason == FHT_REASON_PAUSED);
  CHECK(out.hands[1].hand_confidence < 0);
  CHECK(b->set_param("gain", 2) == FHT_OK);
  b->process(in, out);
  CHECK_NEAR(out.hands[0].joints[0].head_from_joint.p[2], -0.8, 1e-6);
  CHECK(b->set_param("nope", 1) == FHT_E_UNSUPPORTED && b->last_error().find("nope") != std::string::npos);
  json::Value params = json::Value::parse(b->describe_params(), &error);
  CHECK(params.is_array() && params[0]["name"].as_string() == "gain" && params[0]["live"].as_bool());
  CHECK(json::Value::parse(b->stats_json(), &error)["frames"].as_int() == 2);
  CHECK(b->reset(3) == FHT_OK && json::Value::parse(b->stats_json(), &error)["frames"].as_int() == 0);
}

void test_tracker() {
  const std::string root = temp_dir();
  write_text(root + "/models/weights.bin", "fake weights");
  write_text(root + "/models/fake-model/manifest.json",
             R"({"schema":1,"id":"fake-model","display_name":"Fake","aliases":["fakey"],"backend":"fake",
                 "files":[{"path":"../weights.bin","role":"weights"}]})");
  write_text(root + "/models/broken/manifest.json",
             R"({"schema":1,"id":"broken","backend":"fake","files":[{"path":"../weights.bin"}]})");
  write_text(root + "/models/gone/manifest.json",
             R"({"schema":1,"id":"gone","backend":"fake","files":[{"path":"../nothing.bin"}]})");
  const std::string backend_dir = fs::path(FHT_FAKE_BACKEND).parent_path().string();
  setenv("FHT_BACKEND_PATH", backend_dir.c_str(), 1);
  fht_rig rig{};
  rig.struct_size = sizeof rig;
  rig.num_cameras = 2;
  char error[512] = {};
  fht_tracker* t = fht_tracker_open(root.c_str(), "fakey", &rig, error, sizeof error);
  CHECK(t != nullptr);
  if (!t) {
    std::printf("  open: %s\n", error);
    fs::remove_all(root);
    return;
  }
  auto text = [&](int32_t (*fn)(fht_tracker*, char*, size_t, size_t*)) {
    char buf[2048] = {};
    size_t needed = 0;
    return fn(t, buf, sizeof buf, &needed) == FHT_OK ? json::Value::parse(buf) : json::Value();
  };
  const json::Value info = text(fht_tracker_info_json);
  CHECK(info["model"].as_string() == "fake-model" && info["backend"].as_string() == "fake");
  CHECK(info["display_name"].as_string() == "Fake" && info["license"].as_string() == "MIT");
  uint8_t pixels[16] = {};
  fht_image images[2] = {{0, 4, 4, 4, pixels}, {1, 4, 4, 4, pixels}};
  fht_frame_in in{};
  in.struct_size = sizeof in;
  in.t_ns = 42;
  in.num_images = 2;
  in.images = images;
  fht_frame_out out{};
  out.struct_size = sizeof out;
  CHECK(fht_tracker_process(t, &in, &out) == FHT_OK);
  CHECK(out.t_ns == 42 && out.hands[0].state == FHT_HAND_TRACKED && out.hands[0].views_used_mask == 3);
  CHECK(out.hands[1].state == FHT_HAND_NONE && out.hands[1].joints[3].head_from_joint.q[3] == 1.0f);
  CHECK(fht_tracker_set_param(t, "gain", 2) == FHT_OK && std::string(fht_tracker_last_error(t)).empty());
  CHECK(fht_tracker_process(t, &in, &out) == FHT_OK);
  CHECK_NEAR(out.hands[0].joints[7].head_from_joint.p[2], -0.8, 1e-6);
  CHECK(fht_tracker_set_param(t, "nope", 1) == FHT_E_UNSUPPORTED);
  CHECK(std::string(fht_tracker_last_error(t)).find("nope") != std::string::npos);
  CHECK(text(fht_tracker_params_json)[0]["name"].as_string() == "gain");
  CHECK(text(fht_tracker_stats_json)["frames"].as_int() == 2);
  CHECK(fht_tracker_reset(t, 3) == FHT_OK && text(fht_tracker_stats_json)["frames"].as_int() == 0);
  fht_frame_out small{};
  small.struct_size = 8;
  CHECK(fht_tracker_process(t, &in, &small) == FHT_E_ARG);
  fht_tracker_close(t);
  const std::string manifest = root + "/models/fake-model/manifest.json";
  t = fht_tracker_open(root.c_str(), manifest.c_str(), &rig, error, sizeof error);
  CHECK(t != nullptr);
  fht_tracker_close(t);
  CHECK(!fht_tracker_open(root.c_str(), "nobody", &rig, error, sizeof error));
  CHECK(std::string(error).find("no model") != std::string::npos);
  CHECK(!fht_tracker_open(root.c_str(), "gone", &rig, error, sizeof error));
  CHECK(std::string(error).find("nothing.bin") != std::string::npos);
  CHECK(!fht_tracker_open(root.c_str(), "broken", &rig, error, sizeof error));
  CHECK(std::string(error).find("the manifest says broken") != std::string::npos);
  fht_rig old_rig = rig;
  old_rig.struct_size = 4;
  CHECK(!fht_tracker_open(root.c_str(), "fakey", &old_rig, error, sizeof error));
  unsetenv("FHT_BACKEND_PATH");
  fs::remove_all(root);
}

fht_pose yaw_pose(double deg, float x) {
  fht_pose p{};
  p.p[0] = x;
  p.q[1] = float(std::sin(deg * M_PI / 360));
  p.q[3] = float(std::cos(deg * M_PI / 360));
  return p;
}

void test_head_history() {
  HeadPoseHistory h(4);
  fht_pose out{};
  int64_t age = 0;
  CHECK(!h.at(0, 0, out));
  h.push(1000000000, yaw_pose(0, 0));
  h.push(1010000000, yaw_pose(90, 1));
  CHECK(h.at(1005000000, 50000000, out, &age));
  CHECK_NEAR(out.p[0], 0.5, 1e-6);
  CHECK_NEAR(out.q[1], std::sin(45 * M_PI / 360), 1e-5);
  CHECK_NEAR(out.q[3], std::cos(45 * M_PI / 360), 1e-5);
  CHECK(age == 5000000);
  CHECK(h.at(1010000000, 0, out) && out.p[0] == 1.0f);
  CHECK(h.at(1020000000, 50000000, out, &age) && age == 10000000);
  CHECK(!h.at(1040000000, 50000000, out));
  CHECK(!h.at(900000000, 50000000, out));
  h.push(1005000000, yaw_pose(10, 9));
  CHECK(h.size() == 2);
  h.push(1200000000, yaw_pose(0, 2));
  CHECK(!h.at(1100000000, 50000000, out));
  for (int i = 0; i < 10; ++i) h.push(2000000000 + i, yaw_pose(0, 0));
  CHECK(h.size() == 4);
}

fht_head_packet head_packet(int64_t t, float x) {
  fht_head_packet p{};
  std::memcpy(p.magic, "FHH1", 4);
  p.version = FHT_HEAD_VERSION;
  p.flags = FHT_HEAD_VALID | FHT_HEAD_RUNNING_OK;
  p.t_raw_ns = t;
  p.p[0] = x;
  p.q[3] = 1;
  return p;
}

void test_head_receiver() {
  HeadPoseReceiver r;
  fht_head_packet p = head_packet(5000, 1.5f);
  CHECK(r.accept(&p, sizeof p, true));
  CHECK(!r.accept(&p, sizeof p, false));
  CHECK(!r.accept(&p, sizeof p - 1, true));
  fht_head_packet bad = p;
  bad.magic[3] = '2';
  CHECK(!r.accept(&bad, sizeof bad, true));
  CHECK(r.received() == 1 && r.rejected() == 3 && r.history().size() == 1);

  HeadPoseReceiver live;
  const std::string name = "fht_test_head_" + std::to_string(getpid());
  std::string error;
  CHECK(live.start(name, &error));
  int fd = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path + 1, name.data(), name.size());
  const socklen_t len = socklen_t(offsetof(sockaddr_un, sun_path) + 1 + name.size());
  for (int i = 0; i < 3; ++i) {
    fht_head_packet q = head_packet(1000 + i, float(i));
    sendto(fd, &q, sizeof q, 0, reinterpret_cast<sockaddr*>(&addr), len);
  }
  for (int i = 0; i < 200 && live.received() < 3; ++i) usleep(10000);
  CHECK(live.received() == 3 && live.rejected() == 0);
  fht_pose out{};
  CHECK(live.history().at(1001, 0, out) && out.p[0] == 1.0f);
  close(fd);
  live.stop();
}

struct FakeFrame {
  std::vector<uint8_t> image;
  uint8_t codec;
  int64_t sof;
};

std::vector<int64_t> write_frames(const std::string& path, const std::string& camera, uint16_t w, uint16_t h,
                                  const std::vector<FakeFrame>& frames, const std::vector<uint64_t>& set_index) {
  std::vector<uint8_t> file(64, 0);
  std::memcpy(file.data(), "FSRF", 4);
  put16(file, 4, 1);
  put16(file, 6, 64);
  std::memcpy(file.data() + 8, camera.data(), std::min<size_t>(16, camera.size()));
  put16(file, 24, w);
  put16(file, 26, h);
  put16(file, 28, w);
  file[30] = 1;
  file[31] = 0;
  put32(file, 48, 64);
  put32(file, 60, crc32c(file.data(), 60));
  std::vector<int64_t> offsets;
  for (size_t i = 0; i < frames.size(); ++i) {
    const FakeFrame& f = frames[i];
    std::vector<uint8_t> payload;
    if (f.codec == 0) {
      payload = f.image;
    } else {
      std::vector<uint8_t> src = f.image;
      if (f.codec == 1) pavg_encode(f.image.data(), src.data(), w, h);
      payload.resize(ZSTD_compressBound(src.size()));
      payload.resize(ZSTD_compress(payload.data(), payload.size(), src.data(), src.size(), 1));
    }
    std::vector<uint8_t> hdr(64, 0);
    std::memcpy(hdr.data(), "FRM1", 4);
    put16(hdr, 4, 64);
    hdr[6] = f.codec;
    hdr[7] = 2;
    put64(hdr, 8, 77);
    put64(hdr, 16, set_index[i]);
    put64(hdr, 24, uint64_t(f.sof));
    put64(hdr, 32, uint64_t(f.sof + 5000000));
    put32(hdr, 44, uint32_t(payload.size()));
    put32(hdr, 56, crc32c(payload.data(), payload.size()));
    put32(hdr, 60, crc32c(hdr.data(), 60));
    offsets.push_back(int64_t(file.size()));
    file.insert(file.end(), hdr.begin(), hdr.end());
    file.insert(file.end(), payload.begin(), payload.end());
  }
  std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(file.data()), std::streamsize(file.size()));
  return offsets;
}

std::string zstd_frames(const std::string& a, const std::string& b) {
  std::string out;
  for (const std::string* s : {&a, &b}) {
    std::string buf(ZSTD_compressBound(s->size()), '\0');
    buf.resize(ZSTD_compress(buf.data(), buf.size(), s->data(), s->size(), 1));
    out += buf;
  }
  return out;
}

void test_replay() {
  const std::string dir = temp_dir();
  const uint16_t w = 24, h = 10;
  std::mt19937 rng(9);
  std::vector<FakeFrame> left, right;
  const uint8_t codecs[3] = {0, 2, 1};
  for (int i = 0; i < 3; ++i) {
    FakeFrame l{std::vector<uint8_t>(size_t(w) * h), codecs[i], 1000000000 + i * 30000000};
    FakeFrame r = l;
    for (auto& p : l.image) p = uint8_t(rng() % 64 + i * 50);
    for (auto& p : r.image) p = uint8_t(rng());
    r.sof += 1000;
    left.push_back(l);
    right.push_back(r);
  }
  const std::vector<uint64_t> idx = {1, 3, 5};
  fs::create_directories(dir + "/cameras");
  fs::create_directories(dir + "/calibration");
  auto lo = write_frames(dir + "/cameras/slam_left.frames", "slam_left", w, h, left, idx);
  auto ro = write_frames(dir + "/cameras/slam_right.frames", "slam_right", w, h, right, idx);
  write_text(dir + "/session.json",
             R"({"format":"frame-session","format_version":1,"id":"20261206-120000-abcd","title":"test",
                 "duration_s":0.1,"codecs":{"bright":"pavg-zstd"},
                 "cameras":[{"name":"slam_left","width":24,"height":10,"fca_index":1,
                             "bright_file":"cameras/slam_left.frames"},
                            {"name":"slam_right","width":24,"height":10,"fca_index":0,
                             "bright_file":"cameras/slam_right.frames"}]})");
  write_text(dir + "/calibration/rig.json",
             R"({"schema_version":1,"cameras":[
                 {"name":"slam_left","width":24,"height":10,"model":"kb4","fx":10,"fy":11,"cx":12,"cy":5,
                  "k":[0.1,0.01,0.001,0.0001],"image_circle_deg":180,
                  "T_head_from_camera":[[1,0,0,-0.05],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},
                 {"name":"slam_right","width":24,"height":10,"model":"kb4","fx":10,"fy":10,"cx":12,"cy":5,
                  "k":[0,0,0,0],"T_head_from_camera":[[1,0,0,0.05],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}]})");
  std::string header = "ring_id,set_index,phase,fca_flags,fca_mean_gray,fca_copy_end_ns,read_ns";
  for (const char* c : {"slam_left", "slam_right", "upper_left", "upper_right"})
    header += std::string(",") + c + "_sof_ns," + c + "_eof_ns," + c + "_offset";
  header += ",head_t_ns,head_px_m,head_py_m,head_pz_m,head_qw,head_qx,head_qy,head_qz,head_valid,head_t0_ns,head_t1_ns\n";
  std::string rows;
  for (int i = 0; i < 3; ++i) {
    rows += "77," + std::to_string(idx[i]) + ",bright,0,90.5,0,0";
    rows += "," + std::to_string(left[i].sof) + ",0," + std::to_string(lo[i]);
    rows += "," + std::to_string(right[i].sof) + ",0," + std::to_string(ro[i]);
    rows += ",,,,,,";
    if (i == 0) rows += "," + std::to_string(right[i].sof) + ",0.1,1.6,-0.2,1,0,0,0,1,0,0\n";
    else rows += ",,,,,,,,,0,,\n";
    rows += "77," + std::to_string(idx[i] + 1) + ",dark,1,3.0,0,0,1,0,,1,0,,,,,,,,,,,,,,,,0,,\n";
  }
  write_text(dir + "/sets.csv.zst", zstd_frames(header + rows.substr(0, rows.size() / 2), rows.substr(rows.size() / 2)));

  Replay r;
  std::string error;
  CHECK(r.open(dir, &error));
  if (!error.empty()) std::fprintf(stderr, "replay: %s\n", error.c_str());
  CHECK(r.size() == 3);
  CHECK(r.cameras().size() == 2 && r.cameras()[1].name == "slam_right");
  std::vector<uint8_t> buf(size_t(w) * h);
  for (size_t i = 0; i < r.size() && i < 3; ++i) {
    CHECK(r.set(i).set_index == idx[i]);
    CHECK(r.set(i).sof_ns[1] == right[i].sof);
    CHECK(r.read(i, 0, buf.data(), buf.size(), true, &error) && buf == left[i].image);
    CHECK(r.read(i, 1, buf.data(), buf.size(), true, &error) && buf == right[i].image);
  }
  CHECK(r.set(0).head_valid && !r.set(1).head_valid);
  CHECK_NEAR(r.set(0).world_from_head.p[1], 1.6, 1e-6);
  CHECK_NEAR(r.set(0).world_from_head.q[3], 1.0, 1e-6);
  fht_rig rig{};
  CHECK(r.rig(rig, &error));
  CHECK(rig.num_cameras == 2 && rig.cameras[0].camera_id == 1 && std::string(rig.cameras[0].name) == "slam_left");
  CHECK_NEAR(rig.cameras[0].K[0], 10, 1e-12);
  CHECK_NEAR(rig.cameras[0].K[4], 11, 1e-12);
  CHECK_NEAR(rig.cameras[0].head_from_camera[3], -0.05, 1e-12);
  CHECK(rig.cameras[0].image_circle[2] > 0 && rig.cameras[1].image_circle[2] == 0);

  auto src = make_replay_source(dir, &error);
  CHECK(src != nullptr);
  FrameSet fs1;
  int n = 0;
  while (src && src->next(fs1)) {
    CHECK(fs1.images.size() == 2 && fs1.t_ns == right[size_t(n)].sof);
    ++n;
  }
  CHECK(n == 3);

  {
    std::fstream f(dir + "/cameras/slam_left.frames", std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(lo[1] + 20);
    f.put(char(0x55));
  }
  Replay damaged;
  CHECK(damaged.open(dir, &error));
  CHECK(!damaged.read(1, 0, buf.data(), buf.size(), false, &error) && error.find("CRC") != std::string::npos);
  CHECK(!damaged.read(0, 1, buf.data(), buf.size() - 1, false, &error));
  fs::remove_all(dir);
}

void test_synthetic() {
  auto s = make_synthetic_source(3, 100, 30);
  FrameSet f;
  int n = 0;
  int64_t last = 0;
  while (s->next(f)) {
    CHECK(f.images.size() == 4 && f.images[0].width == 1056 && f.images[2].width == 640);
    CHECK(f.t_ns == 100 + 30 * n);
    last = f.t_ns;
    ++n;
  }
  CHECK(n == 3 && last == 160);
  CHECK(s->rig().num_cameras == 4);
}

void test_real_session() {
  const char* dir = std::getenv("FHT_TEST_SESSION");
  if (!dir || !*dir) {
    std::printf("  (set FHT_TEST_SESSION=<session folder> to also decode a real recording)\n");
    return;
  }
  Replay r;
  std::string error;
  CHECK(r.open(dir, &error));
  if (!error.empty()) std::fprintf(stderr, "real session: %s\n", error.c_str());
  CHECK(r.size() > 0);
  fht_rig rig{};
  CHECK(r.rig(rig, &error));
  for (size_t pos : {size_t(0), r.size() / 2, r.size() - 1}) {
    for (size_t c = 0; c < r.cameras().size(); ++c) {
      if (r.set(pos).offset[c] < 0) continue;
      std::vector<uint8_t> buf(size_t(r.cameras()[c].width) * r.cameras()[c].height);
      CHECK(r.read(pos, c, buf.data(), buf.size(), true, &error));
    }
  }
  std::printf("  real session: %zu bright sets, %u cameras decoded and CRC-checked\n", r.size(), rig.num_cameras);
}

}

int main() {
  struct Test {
    const char* name;
    void (*fn)();
  } tests[] = {{"json", test_json},
               {"hashes", test_hashes},
               {"pavg", test_pavg},
               {"catalog", test_catalog},
               {"plugin", test_plugin},
               {"tracker", test_tracker},
               {"head history", test_head_history},
               {"head receiver", test_head_receiver},
               {"replay", test_replay},
               {"synthetic", test_synthetic},
               {"real session", test_real_session}};
  for (const auto& t : tests) {
    const int before = g_failures;
    t.fn();
    std::printf("%s %s\n", g_failures == before ? "ok  " : "FAIL", t.name);
  }
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
