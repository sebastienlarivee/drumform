#include "Worker.h"
#include "Trace.h"
#include "BackendGuard.h"
#include "adapter.h"
#include "Download.h"
#include "Platform.h"
#include <fstream>
#include <chrono>
#include <algorithm>
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#elif defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

namespace studio {
namespace {
constexpr size_t maxKit = 65536;
constexpr const char* checksum = "ddf2f2ddecc6408287614340207461eea67f7d27ff23c495751c82670ed2bb46";
std::string shaFile(const fs::path& path) {
#if defined(_WIN32) || defined(__APPLE__)
  std::ifstream stream(path,std::ios::binary);
  if (!stream) throw std::runtime_error("Could not read the model");
  std::vector<unsigned char> buffer(1<<20);
  unsigned char digest[32];
#ifdef _WIN32
  struct Hash {
    BCRYPT_HASH_HANDLE value = nullptr;
    ~Hash() { if (value) BCryptDestroyHash(value); }
  } hash;
  if (BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE,&hash.value,nullptr,0,nullptr,0,0))
    throw std::runtime_error("Cannot verify the model");
#else
  CC_SHA256_CTX hash;
  CC_SHA256_Init(&hash);
#endif
  while (stream.read(reinterpret_cast<char*>(buffer.data()),buffer.size()) || stream.gcount()) {
#ifdef _WIN32
    if (BCryptHashData(hash.value,buffer.data(),ULONG(stream.gcount()),0))
      throw std::runtime_error("Could not hash model");
#else
    CC_SHA256_Update(&hash,buffer.data(),CC_LONG(stream.gcount()));
#endif
  }
  if (stream.bad()) throw std::runtime_error("Model read error");
#ifdef _WIN32
  if (BCryptFinishHash(hash.value,digest,sizeof(digest),0)) throw std::runtime_error("Could not verify model");
#else
  CC_SHA256_Final(digest,&hash);
#endif
  constexpr auto digits = "0123456789abcdef";
  std::string result;
  for (auto b : digest) { result += digits[b>>4]; result += digits[b&15]; }
  return result;
#else
  return drumform::sha256(readFile(path,Download::size));
#endif
}
} // namespace

std::string readFile(const fs::path& path, size_t limit) {
  const auto size = fs::file_size(path);
  if (size > limit || fs::is_symlink(path) || !fs::is_regular_file(path)) throw std::runtime_error("Unexpected file");
  std::string result(size_t(size),'\0');
  std::ifstream in(path,std::ios::binary);
  if (!in.read(result.data(),std::streamsize(size))) throw std::runtime_error("Could not read the file");
  return result;
}
void writeFile(const fs::path& path, const std::string& data) {
  fs::create_directories(path.parent_path());
  auto tmp = path;
  tmp += ".tmp-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  try {
    std::ofstream stream(tmp,std::ios::binary);
    stream.write(data.data(),data.size());
    stream.close();
    if (!stream) throw std::runtime_error("Could not save the file. Check available space.");
    fs::rename(tmp,path);
  } catch (...) {
    std::error_code ec;
    fs::remove(tmp,ec);
    throw;
  }
}

Paths Paths::user() {
  auto root = plug::applicationDataDirectory("Drumform");
  auto model = plug::environmentPath("DRUMFORM_GGUF");
  if (model.empty()) model = root / "models" / Download::name;
  auto studio = plug::environmentPath("DRUMFORM_STUDIO_DIR");
  if (studio.empty()) studio = root / "Studio-v1";
  return {studio, model, plug::studioKitDirectory(), plug::musicDirectory() / "Drumform"};
}
bool Paths::ready() const {
  std::error_code ec;
  return fs::is_regular_file(model,ec) && fs::file_size(model,ec) == Download::size;
}

std::shared_ptr<Worker> Worker::acquire() {
  static std::mutex guard;
  static std::weak_ptr<Worker> existing;
  std::lock_guard<std::mutex> lock(guard);
  auto shared = existing.lock();
  if (!shared) {
    shared = std::make_shared<Worker>(Paths::user());
    existing = shared;
  }
  return shared;
}
Worker::Worker(Paths p) : paths(std::move(p)), download_(new Download), thread_([this]{run();}) {}
Worker::~Worker() {
  {
    std::lock_guard<std::mutex> guard(mutex_);
    stop_ = true;
  }
  download_->stop();
  wake_.notify_all();
  thread_.join();
}
void Worker::send(const std::shared_ptr<Mailbox>& to, int id, std::string op, Json value) {
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (pending_.size() >= 128) throw std::runtime_error("The renderer is busy. Try again.");
    pending_.push_back({to,id,std::move(op),std::move(value)});
  }
  wake_.notify_one();
}
Json Worker::status() {
  return {{"ready",paths.ready()},{"progress",download_->progress()},{"running",download_->running()},
          {"failed",download_->failed()},{"message",download_->message()}};
}
Json Worker::scanKits() {
  kits_.clear();
  Json result = Json::array();
  std::error_code ec;
  for (const auto& file : fs::directory_iterator(paths.kits,fs::directory_options::skip_permission_denied,ec)) {
    auto path = file.path();
    try {
      if (path.extension() != ".safetensors" || file.is_symlink() || !file.is_regular_file() || file.file_size() > maxKit) continue;
      auto kit = std::make_shared<drumform_adapter>(drumform::read_adapter(plug::utf8(path)));
      if (kit->base != manifest || !kits_.emplace(kit->id,kit).second) continue;
      auto name = plug::utf8(path.stem());
      auto suffix = "-" + kit->id.substr(0,12);
      if (name.size() >= suffix.size() && name.substr(name.size()-suffix.size()) == suffix)
        name.resize(name.size()-suffix.size());
      result.push_back({{"name",name},{"id",kit->id},{"instrument",drumform_instrument_name(kit->instrument)}});
    } catch (const std::exception&) { continue; }
  }
  std::sort(result.begin(),result.end(),[](const auto& a,const auto& b){return a.at("name")<b.at("name");});
  return result;
}
Json Worker::install(const Json& data) {
  const auto bytes = fromBase64(data.at("file").get<std::string>(),maxKit);
  auto id = drumform::sha256(bytes);
  std::string name;
  for (char c : data.at("name").get<std::string>()) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == ' ') name += c;
    if (name.size() == 48) break;
  }
  if (name.empty()) name = "Kit";
  scanKits();
  if (!kits_.count(id)) {
    auto temp = paths.kits / (id + ".checking");
    writeFile(temp,bytes);
    try {
      auto kit = drumform::read_adapter(plug::utf8(temp));
      if (kit.base != manifest || kit.id != id) throw std::runtime_error("Choose a v1 kit");
      auto path = paths.kits / (name + "-" + id.substr(0,12) + ".safetensors");
      if (fs::exists(path)) throw std::runtime_error("A different kit is already using this file name");
      fs::rename(temp,path);
    } catch (...) {
      std::error_code ec;
      fs::remove(temp,ec);
      throw;
    }
  }
  return {{"kits",scanKits()},{"selected",id}};
}
std::shared_ptr<drumform_adapter> Worker::adapter(const Json& body) {
  if (!body.contains("kit") || body.at("kit").is_null()) return nullptr;
  auto id = body.at("kit").get<std::string>();
  if (!kits_.count(id)) scanKits();
  if (!kits_.count(id)) throw std::runtime_error("Add the matching kit under Settings first");
  return kits_.at(id);
}

void Worker::run() {
  std::unique_ptr<Model> model;
  bool cpu = plug::environmentPath("DRUMFORM_NATIVE_DEVICE") == "cpu";
  while (!stop_) {
    Job job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      if (!wake_.wait_for(lock,std::chrono::minutes(3),[this]{return stop_ || !pending_.empty();})) {
        lock.unlock();
        model.reset();
        continue;
      }
      if (stop_) break;
      job = std::move(pending_.front());
      pending_.pop_front();
    }
    auto dest = job.to.lock();
    if (!dest || dest->closed) continue;
    Reply reply;
    reply.id = job.id;
    try {
      if (job.op == "config") {
        trace("get configuration");
        reply.result = configuration();
        reply.result["kits"] = scanKits();
        reply.result["device"] = cpu ? "cpu" : "auto";
        reply.result["ready"] = paths.ready();
      } else if (job.op == "install") {
        reply.result = install(job.body);
      } else if (job.op == "download") {
        if (paths.model.filename() != Download::name) throw std::runtime_error("Check the DRUMFORM_GGUF path");
        if (!paths.ready()) download_->start(paths.model.parent_path());
        reply.result = status();
      } else if (job.op == "cancel-download") {
        download_->stop();
        reply.result = status();
      } else if (job.op == "render" || job.op == "plan") {
        auto kit = adapter(job.body);
        if (!model) {
          trace("check model");
          if (!paths.ready()) throw std::runtime_error("Get the Drumform v1 model to generate");
          if (shaFile(paths.model) != checksum) throw std::runtime_error("Model checksum mismatch. Replace drumform-v1-f16.gguf.");
          if (dest->closed || stop_) continue;
          model = std::make_unique<Model>(plug::utf8(paths.model),cpu ? "cpu" : "");
          if (model->backend().rfind("CPU",0) == 0) cpu = true;
          trace("model loaded");
        }
        if (job.op == "plan") reply.result = model->plan(job.body.at("settings"),kit.get());
        else {
          trace("render");
          auto cancelled = [&]{return dest->closed || stop_;};
          auto render = [&]{return model->render(job.body.at("settings"),kit.get(),cancelled);};
          try {
            reply.hit = render();
          } catch (const UnsupportedOp& e) {
            if (cpu || cancelled()) throw;
            trace(e.what());
            trace("retry on CPU");
            model.reset();
            cpu = true;
            model = std::make_unique<Model>(plug::utf8(paths.model),"cpu");
            if (cancelled()) continue;
            reply.hit = render();
          }
        }
      } else throw std::runtime_error("Unknown operation");
    } catch (const std::exception& error) { reply.error = error.what(); }
    if (!dest->closed) {
      std::lock_guard<std::mutex> guard(dest->mutex);
      dest->replies.push_back(std::move(reply));
    }
  }
}
} // namespace studio
