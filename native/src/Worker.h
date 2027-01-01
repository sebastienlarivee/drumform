#pragma once
#include "Model.h"
#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <thread>

class Download;
namespace studio {
namespace fs = std::filesystem;

struct Reply {
  int id = 0;
  Json result;
  Hit hit;
  std::string error;
};
// No plug-in instance, view pointer or host function ever crosses to the worker.
struct Mailbox {
  std::mutex mutex;
  std::deque<Reply> replies;
  std::atomic<bool> closed{false};
};

struct Paths {
  fs::path studio, model, kits, music;
  static Paths user();
  bool ready() const;
};

// One long-lived worker per loaded binary. Constructed only on opening the editor.
// The final owner stops and joins it before the host can unload the plug-in.
class Worker {
public:
  static std::shared_ptr<Worker> acquire();
  explicit Worker(Paths paths);
  ~Worker();
  void send(const std::shared_ptr<Mailbox>&, int id, std::string op, Json body);
  Json status();
  const Paths paths;
private:
  struct Job {
    std::weak_ptr<Mailbox> to;
    int id;
    std::string op;
    Json body;
  };
  void run();
  Json scanKits();
  Json install(const Json&);
  std::shared_ptr<drumform_adapter> adapter(const Json&);
  std::map<std::string,std::shared_ptr<drumform_adapter>> kits_;
  std::unique_ptr<Download> download_;
  std::atomic<bool> stop_{false};
  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<Job> pending_;
  std::thread thread_;
};
std::string readFile(const fs::path& path, size_t limit);
void writeFile(const fs::path& path, const std::string& data);
} // namespace studio
