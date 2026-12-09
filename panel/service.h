#pragma once

#include <sys/types.h>

#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct ModelChoice {
  std::string id;
  std::string label;
  std::string about;
  bool available = false;
  std::string note;
};
bool operator==(const ModelChoice& a, const ModelChoice& b);

struct WorkerStatus {
  bool fresh = false;
  std::string state;
  std::string message;
  int hands = 0;
  double rate_hz = 0;
  std::string left, right;
  std::string model;
};

struct HandState {
  bool installed = false;
  std::string active;
  bool enabled = false;
  WorkerStatus worker;
  std::string switching;
  std::string problem;
  bool outline = false;
  bool mask = false;
  std::string style = "holo";
  std::string cutout_note;
  bool cutout_error = false;
  std::string model = "stock";
  std::vector<ModelChoice> models;
  bool model_switching = false;
  double system_hold_s = 5;
  int wrist_button = 1, wrist_hand = 0;
  double wrist_hold_s = 1.2;

  bool on() const { return enabled || active == "active" || active == "activating"; }
};

bool set_driver_tune(const std::string& key, const std::string& value);
bool valid_model(const std::string& model);
std::string read_model_choice();
bool save_model_choice(const std::string& model);
std::vector<ModelChoice> model_choices();
const ModelChoice* find_choice(const std::vector<ModelChoice>& models, const std::string& id);
std::string default_model(const std::vector<ModelChoice>& models);
std::string usable_model(const std::vector<ModelChoice>& models, const std::string& wanted);

class Service {
 public:
  explicit Service(std::string unit);
  ~Service();
  Service(const Service&) = delete;
  Service& operator=(const Service&) = delete;

  void refresh(HandState& state);
  bool start_switch(bool on, HandState& state);
  bool finished(HandState& state);
  bool switching() const { return child_ > 0; }

 private:
  struct UnitInfo {
    bool installed = false;
    std::string active;
    bool enabled = false;
  };
  void query_loop();
  UnitInfo query_unit() const;

  std::string unit_, status_path_;
  pid_t child_ = -1;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool stop_ = false;
  bool pending_query_ = true;
  bool have_unit_ = false;
  UnitInfo cached_{};
  std::thread thread_;
};
