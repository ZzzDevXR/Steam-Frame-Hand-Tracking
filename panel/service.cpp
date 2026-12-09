#include "service.h"

#include <fcntl.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>

#include "catalog.h"

extern char** environ;

namespace {

std::string json_field(const std::string& json, const std::string& name) {
  const std::string key = "\"" + name + "\":";
  size_t at = json.find(key);
  if (at == std::string::npos) return {};
  at += key.size();
  while (at < json.size() && json[at] == ' ') ++at;
  if (at < json.size() && json[at] == '"') {
    std::string out;
    for (size_t i = at + 1; i < json.size() && json[i] != '"'; ++i) {
      if (json[i] == '\\' && i + 1 < json.size()) {
        ++i;
        out += json[i] == 'n' ? ' ' : json[i];
      } else {
        out += json[i];
      }
    }
    return out;
  }
  const size_t end = json.find_first_of(",}", at);
  return json.substr(at, end == std::string::npos ? std::string::npos : end - at);
}

std::filesystem::path model_config_path() {
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && *xdg)
    return std::filesystem::path(xdg) / "frame-hand-tracking" / "model";
  if (const char* home = std::getenv("HOME"); home && *home)
    return std::filesystem::path(home) / ".config" / "frame-hand-tracking" / "model";
  return {};
}

struct KnownModel {
  const char* id;
  const char* label;
  const char* about;
  bool addon;
};
constexpr KnownModel kKnownModels[] = {
    {"stock", "Stock", "Monado stock", false},
    {"e42b", "E42b", "Fine-tuned (E42b)", false},
    {"umetrack", "UmeTrack", "Meta, non-commercial", true},
};

bool e42b_files_present() {
  std::error_code ec;
  if (const char* env_dir = std::getenv("FHL_MERCURY_MODELS_E42B_DIR"); env_dir && *env_dir) {
    const std::filesystem::path dir(env_dir);
    return std::filesystem::is_regular_file(dir / "grayscale_keypoint_jan18.onnx", ec) &&
           std::filesystem::is_regular_file(dir / "grayscale_detection_160x160.onnx", ec);
  }
  const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec) return false;
  const auto dir = exe.parent_path().parent_path().parent_path() / "models" / "e42b-fp16";
  return std::filesystem::is_regular_file(dir / "grayscale_keypoint_jan18.onnx", ec) &&
         std::filesystem::is_regular_file(dir / "grayscale_detection_160x160.onnx", ec);
}

}  // namespace

bool operator==(const ModelChoice& a, const ModelChoice& b) {
  return a.id == b.id && a.label == b.label && a.about == b.about && a.available == b.available && a.note == b.note;
}

bool valid_model(const std::string& model) {
  for (const KnownModel& k : kKnownModels)
    if (model == k.id) return true;
  return false;
}

bool set_driver_tune(const std::string& key, const std::string& value) {
  const char* runtime = std::getenv("XDG_RUNTIME_DIR");
  if (!runtime) return false;
  const std::string path = std::string(runtime) + "/frame_hand_ray.tune", tmp = path + ".tmp";
  std::string kept;
  {
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line))
      if (line.compare(0, key.size() + 1, key + "=") != 0 && !line.empty()) kept += line + "\n";
  }
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (!out) return false;
    out << kept << key << "=" << value << "\n";
    out.flush();
    if (!out.good()) return false;
  }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

std::string read_model_choice() {
  const auto path = model_config_path();
  if (path.empty()) return {};
  std::ifstream in(path);
  std::string value;
  in >> value;
  return valid_model(value) ? value : std::string();
}

bool save_model_choice(const std::string& model) {
  if (!valid_model(model)) return false;
  const auto path = model_config_path();
  if (path.empty()) return false;
  std::error_code ec;
  std::filesystem::create_directories(path.parent_path(), ec);
  if (ec) return false;
  const auto tmp = path.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (!out) return false;
    out << model << "\n";
    out.flush();
    if (!out.good()) return false;
  }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

std::vector<ModelChoice> model_choices() {
  std::error_code ec;
  const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  const std::string root = ec ? std::string() : exe.parent_path().parent_path().parent_path().string();
  static fht::HashCache cache;
  static std::vector<std::string> logged(std::size(kKnownModels));
  const auto entries = fht::scan_catalog(fht::default_catalog_options(root), cache);
  std::vector<ModelChoice> out;
  for (size_t i = 0; i < std::size(kKnownModels); ++i) {
    const KnownModel& k = kKnownModels[i];
    const std::string id = k.id, label = k.label;
    ModelChoice c{id, label, k.about, false, {}};
    std::string problem;
    const char* env =
        k.addon ? nullptr : std::getenv(id == "e42b" ? "FHL_MERCURY_MODELS_E42B_DIR" : "FHL_MERCURY_MODELS_DIR");
    const fht::CatalogEntry* e = env && *env ? nullptr : fht::find_model(entries, id);
    if (e) {
      c.available = e->status == fht::ModelStatus::Ok;
      switch (e->status) {
        case fht::ModelStatus::Ok: break;
        case fht::ModelStatus::MissingFiles: c.note = label + " not installed"; break;
        case fht::ModelStatus::HashMismatch: c.note = label + " files changed"; break;
        case fht::ModelStatus::MissingBackend:
          c.note = (k.addon ? label : std::string("Mercury")) + " library missing";
          break;
        case fht::ModelStatus::Invalid: c.note = label + " manifest broken"; break;
      }
      if (!c.available) problem = e->reason;
    } else if (k.addon) {
      continue;
    } else {
      c.available = id != "e42b" || e42b_files_present();
    }
    if (!c.available && c.note.empty()) c.note = label + " not installed";
    if (!c.available && problem.empty()) problem = c.note;
    if (problem != logged[i]) {
      if (!problem.empty()) std::fprintf(stderr, "model %s: %s\n", k.id, problem.c_str());
      logged[i] = problem;
    }
    out.push_back(std::move(c));
  }
  return out;
}

const ModelChoice* find_choice(const std::vector<ModelChoice>& models, const std::string& id) {
  for (const ModelChoice& c : models)
    if (c.id == id) return &c;
  return nullptr;
}

std::string default_model(const std::vector<ModelChoice>& models) {
  const ModelChoice* umetrack = find_choice(models, "umetrack");
  return umetrack && umetrack->available ? "umetrack" : "stock";
}

std::string usable_model(const std::vector<ModelChoice>& models, const std::string& wanted) {
  const ModelChoice* c = find_choice(models, wanted);
  return c && c->available ? wanted : default_model(models);
}

Service::Service(std::string unit) : unit_(std::move(unit)) {
  const char* runtime = std::getenv("XDG_RUNTIME_DIR");
  if (runtime) status_path_ = std::string(runtime) + "/frame-hand-tracking/status.json";
  thread_ = std::thread([this] { query_loop(); });
}

Service::~Service() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  cv_.notify_one();
  if (thread_.joinable()) thread_.join();
}

Service::UnitInfo Service::query_unit() const {
  UnitInfo info;
  int pipe_fd[2] = {-1, -1};
  if (pipe2(pipe_fd, O_CLOEXEC) != 0) return info;

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, pipe_fd[1], STDOUT_FILENO);
  posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  posix_spawn_file_actions_addclose(&actions, pipe_fd[0]);
  posix_spawn_file_actions_addclose(&actions, pipe_fd[1]);

  const char* argv[] = {"systemctl",      "--user",         "show", "-p", "LoadState", "-p", "ActiveState", "-p",
                        "UnitFileState",  "--",             unit_.c_str(), nullptr};
  pid_t pid = -1;
  const int spawn_err =
      posix_spawnp(&pid, "systemctl", &actions, nullptr, const_cast<char* const*>(argv), environ);
  posix_spawn_file_actions_destroy(&actions);
  close(pipe_fd[1]);
  if (spawn_err != 0) {
    close(pipe_fd[0]);
    return info;
  }

  std::string output;
  char buf[512];
  for (;;) {
    const ssize_t n = read(pipe_fd[0], buf, sizeof buf);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    output.append(buf, size_t(n));
  }
  close(pipe_fd[0]);
  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

  std::istringstream lines(output);
  std::string s;
  while (std::getline(lines, s)) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    const size_t eq = s.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = s.substr(0, eq), value = s.substr(eq + 1);
    if (key == "LoadState")
      info.installed = value == "loaded";
    else if (key == "ActiveState")
      info.active = value;
    else if (key == "UnitFileState")
      info.enabled = value == "enabled";
  }
  return info;
}

void Service::query_loop() {
  for (;;) {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [this] { return stop_ || pending_query_; });
      if (stop_) return;
      pending_query_ = false;
    }
    const UnitInfo info = query_unit();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cached_ = info;
      have_unit_ = true;
    }
    cv_.notify_all();
  }
}

void Service::refresh(HandState& state) {
  {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!have_unit_) {
      pending_query_ = true;
      cv_.notify_all();
      cv_.wait_for(lock, std::chrono::milliseconds(150), [this] { return have_unit_ || stop_; });
    } else {
      pending_query_ = true;
      cv_.notify_all();
    }
    state.installed = cached_.installed;
    state.active = cached_.active;
    state.enabled = cached_.enabled;
  }

  state.worker = WorkerStatus{};
  std::ifstream in(status_path_);
  if (status_path_.empty() || !in) return;
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string json = ss.str();
  WorkerStatus& w = state.worker;
  w.state = json_field(json, "state");
  w.message = json_field(json, "message");
  w.hands = std::atoi(json_field(json, "hands").c_str());
  w.rate_hz = std::atof(json_field(json, "rate_hz").c_str());
  w.left = json_field(json, "left");
  w.right = json_field(json, "right");
  w.model = json_field(json, "model");
  const double updated = std::atof(json_field(json, "updated_unix").c_str());
  timespec now{};
  clock_gettime(CLOCK_REALTIME, &now);
  const double age = double(now.tv_sec) + now.tv_nsec * 1e-9 - updated;
  w.fresh = age >= -1 && age < 5 && w.state != "stopped";
}

bool Service::start_switch(bool on, HandState& state) {
  if (child_ > 0) return false;
  const char* argv[] = {"systemctl", "--user", on ? "enable" : "disable", "--now", "--", unit_.c_str(), nullptr};
  pid_t pid = -1;
  const int error = posix_spawnp(&pid, "systemctl", nullptr, nullptr, const_cast<char* const*>(argv), environ);
  if (error != 0) {
    state.problem = "cannot run systemctl";
    return false;
  }
  child_ = pid;
  state.switching = on ? "on" : "off";
  state.problem.clear();
  std::fprintf(stderr, "turning hand tracking %s\n", on ? "on" : "off");
  return true;
}

bool Service::finished(HandState& state) {
  if (child_ <= 0) return false;
  int status = 0;
  const pid_t done = waitpid(child_, &status, WNOHANG);
  if (done == 0 || (done < 0 && errno == EINTR)) return false;
  child_ = -1;
  if (done < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
    state.problem = "turning it " + state.switching + " failed (systemctl --user status " + unit_ + ")";
    std::fprintf(stderr, "%s\n", state.problem.c_str());
  }
  state.switching.clear();
  return true;
}
