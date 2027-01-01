#include "Session.h"
#include "Trace.h"
#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace studio {
namespace {
bool validId(const std::string& id) {
  return id.size() == 36 && id.find_first_not_of("0123456789abcdef-") == std::string::npos;
}
constexpr size_t maxState = maxWave + maxMetadata + 8;
} // namespace

void Library::open(const fs::path& root) {
  if (loaded_) return;
  root_ = root / "Takes";
  prefsFile_ = root / (standalone ? "app.json" : "plugin.json");
  if (fs::is_regular_file(prefsFile_)) {
    try {
      auto data = parseBounded(readFile(prefsFile_,maxMetadata));
      if (data.is_object()) prefs = std::move(data);
    } catch (const std::exception&) {}
  }
  loaded_ = true;
  if (!standalone || !fs::is_directory(root_)) return;
  for (const auto& entry : fs::directory_iterator(root_,fs::directory_options::skip_permission_denied)) {
    const auto& file = entry.path();
    if (file.extension() != ".json") continue;
    try {
      auto id = file.stem().string();
      if (!validId(id) || !fs::is_regular_file(root_ / (id + ".take"))) continue;
      Json item = parseBounded(readFile(file,maxMetadata));
      if (item.at("id") == id && item.at("mini").is_array() && item.at("mini").size() == 192)
        items[id] = std::move(item);
    } catch (const std::exception&) { continue; }
  }
}
void Library::preferences(Json values) {
  if (!values.is_object() || values.dump().size() > maxMetadata) return;
  if (!standalone) values.erase("current");
  if (prefs == values) return;
  prefs = std::move(values);
  writeFile(prefsFile_,prefs.dump());
}
void Library::put(const Json& item, const Hit& sound) {
  auto id = item.at("id").get<std::string>();
  if (!validId(id) || item.dump().size() > maxMetadata) throw std::runtime_error("Invalid take");
  if (sound) {
    auto data = pack({sound,item.at("locks")});
    if (standalone) writeFile(root_ / (id + ".take"),data);
    else audio_[id] = std::move(data);
  }
  if (standalone) writeFile(root_ / (id + ".json"),item.dump());
  items[id] = item;
}
void Library::erase(const std::string& id) {
  if (!validId(id) || !items.contains(id)) return;
  if (standalone) {
    fs::remove(root_ / (id + ".json"));
    fs::remove(root_ / (id + ".take"));
  }
  audio_.erase(id);
  items.erase(id);
}
Hit Library::read(const std::string& id) {
  if (!validId(id) || !items.contains(id)) throw std::runtime_error("Take unavailable");
  const auto data = standalone ? readFile(root_ / (id + ".take"),maxState) : audio_.at(id);
  auto saved = unpack(data.data(),data.size());
  if (!saved.hit || saved.hit->digest() != items.at(id).at("digest")) throw std::runtime_error("Take has changed");
  return saved.hit;
}

Session::Session(std::shared_ptr<Worker> worker, Library& library, Sampler& sampler,
    Send send, Select select, Export save)
    : worker_(std::move(worker)), library_(library), sampler_(sampler),
      send_(std::move(send)), select_(std::move(select)), export_(std::move(save)) {}
Session::~Session() { close(); }
void Session::close() {
  mailbox_->closed = true;
  sampler_.preview(nullptr,0);
}
void Session::reply(int id, const Json& value, std::string error) {
  if (mailbox_->closed || (!id && error.empty())) return;
  trace(error.empty() ? "reply" : "request failed");
  Json payload = {{"id",id},{"value",value},{"error",error}};
  auto data = payload.dump(-1,' ',true,Json::error_handler_t::replace);
  send_("globalThis.drumformReply?.(" + data + ")");
}
Json Session::share(const Hit& hit) {
  auto data = hit->info;
  data["audio"] = toBase64(hit->wav);
  data["token"] = ++lastToken_;
  cache_[lastToken_] = hit;
  while (cache_.size() > 8) cache_.erase(cache_.begin());
  return data;
}
Hit Session::resolve(const Json& value) {
  const auto i = cache_.find(value.value("token",0));
  if (i != cache_.end()) return i->second;
  return Sound::restore(value.at("info"),fromBase64(value.at("audio").get<std::string>(),maxWave));
}
void Session::restored(Selection selection) {
  initial_ = std::move(selection);
}

void Session::message(const std::string& text) {
  if (mailbox_->closed || text.size() > 6 * 1024 * 1024) return;
  int id = 0;
  try {
    auto msg = parseBounded(text);
    if (!msg.is_object() || msg.value("channel","") != "drumform-v1") return;
    id = msg.at("id").get<int>();
    auto op = msg.at("op").get<std::string>();
    auto& body = msg.at("value");
    if (op == "resize" && resize) {
      resize(body.at("action").get<std::string>(),std::clamp(body.value("dx",0),-4096,4096),
             std::clamp(body.value("dy",0),-4096,4096));
    } else if (op == "reload") reload = true;
    else if (op == "open") {
      trace("document connected");
      library_.open(worker_->paths.studio);
      auto data = Json{{"standalone",library_.standalone},{"prefs",library_.prefs},{"items",library_.items}};
      if (initial_.hit) {
        data["selection"] = {{"hit",share(initial_.hit)},{"locks",initial_.locks}};
        initial_ = {};
      }
      reply(id,data);
    } else if (op == "status") reply(id,worker_->status());
    else if (op == "volume") sampler_.previewVolume(body.get<float>());
    else if (op == "preview") {
      auto hit = resolve(body.at("hit"));
      sampler_.preview(std::shared_ptr<const Audio>(hit,&hit->pcm),body.at("frame").get<int>());
    } else if (op == "stop") sampler_.preview(nullptr,0);
    else if (op == "select") {
      auto hit = resolve(body.at("hit"));
      select_({hit,body.at("locks")});
    } else if (op == "prefs") library_.preferences(body);
    else if (op == "take") reply(id,share(library_.read(body.at("id").get<std::string>())));
    else if (op == "library") {
      trace("library update");
      if (body.contains("item") && !body.at("item").is_null()) {
        Hit hit;
        if (body.contains("hit") && !body.at("hit").is_null()) hit = resolve(body.at("hit"));
        library_.put(body.at("item"),hit);
      }
      for (const auto& entry : body.at("remove")) library_.erase(entry.get<std::string>());
    } else if (op == "save" || op == "drag" || op == "folder") {
      // WebView2 forbids a modal loop inside its own message callback.
      if (dialogs_.size() < 4) dialogs_.push_back(std::move(msg));
      else throw std::runtime_error("Finish exporting before trying again.");
    } else if (id > 0) {
      worker_->send(mailbox_,id,std::move(op),std::move(body));
    }
  } catch (const std::exception& e) { reply(id,nullptr,e.what()); }
}
void Session::poll() {
  if (mailbox_->closed) return;
  std::deque<Reply> replies;
  {
    std::lock_guard<std::mutex> lock(mailbox_->mutex);
    replies.swap(mailbox_->replies);
  }
  for (auto& r : replies) {
    if (r.hit) reply(r.id,share(r.hit));
    else reply(r.id,r.result,r.error);
  }
  if (dialogs_.empty()) return;
  auto job = std::move(dialogs_.front());
  dialogs_.pop_front();
  auto id = job.at("id").get<int>();
  try {
    auto& data = job.at("value");
    auto op = job.at("op").get<std::string>();
    std::string name = data.value("name","");
    std::string bytes = fromBase64(data.value("audio",""),maxWave);
    if (op != "folder") {
      if (name.size() > 96 || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-.") != std::string::npos ||
          name.find("Drumform-") != 0 || bytes.empty()) throw std::runtime_error("Invalid export");
      const auto extension = fs::path(name).extension();
      if (extension == ".wav") decodeWave(bytes);
      else if (op != "save" || extension != ".json" || bytes.size() > maxMetadata || !parseBounded(bytes).contains("settings"))
        throw std::runtime_error("Choose WAV or a Drumform preset");
    }
    bool saved = export_(op,name,bytes);
    reply(id,{{"saved",saved}});
  } catch (const std::exception& e) { reply(id,nullptr,e.what()); }
}
} // namespace studio
