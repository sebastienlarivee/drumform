#pragma once
#include "Worker.h"
#include "Sampler.h"
#include <functional>

namespace studio {

// Only the standalone app persists history on disk. Plug-ins keep a local
// session library in memory, and the active selection goes into host state.
class Library {
public:
  explicit Library(bool app) : standalone(app) {}
  const bool standalone;
  Json items = Json::object(), prefs = Json::object();
  void open(const fs::path& folder);
  void put(const Json& item, const Hit& sound);
  void erase(const std::string& id);
  Hit read(const std::string& id);
  void preferences(Json values);
private:
  std::map<std::string,std::string> audio_;
  fs::path root_;
  fs::path prefsFile_;
  bool loaded_ = false;
};

class Session {
public:
  using Send = std::function<void(const std::string&)>;
  using Select = std::function<void(Selection)>;
  using Export = std::function<bool(const std::string&, const std::string&, const std::string&)>;
  Session(std::shared_ptr<Worker> worker, Library& library, Sampler& sampler,
          Send send, Select select, Export save);
  ~Session();
  void message(const std::string& json);
  void poll();
  std::function<void(const std::string&,int,int)> resize;
  void restored(Selection selection);
  void close();
  bool reload = false;
private:
  std::shared_ptr<Worker> worker_;
  std::shared_ptr<Mailbox> mailbox_ = std::make_shared<Mailbox>();
  Library& library_;
  Sampler& sampler_;
  Send send_;
  Select select_;
  Export export_;
  Selection initial_;
  int lastToken_ = 0;
  std::map<int,Hit> cache_;
  std::deque<Json> dialogs_;
  Json share(const Hit&);
  Hit resolve(const Json&);
  void reply(int id, const Json& value, std::string error = "");
};
} // namespace studio
