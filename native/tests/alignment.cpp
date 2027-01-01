// Optional empirical test of strike timing. Print aggregate results only.
// Compare with the original Lab rule, which searched the 256-sample lead-in.
// The 1% and 10% crossings measure physical level, not perceived onset.
#include "Model.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <vector>

using namespace studio;
using Series = std::vector<double>;
static double quantile(Series values,double p) {
  std::sort(values.begin(), values.end());
  const double i = p * (values.size()-1);
  const auto n = size_t(i);
  return values[n]+(values[std::min(n+1,values.size()-1)]-values[n])*(i-n);
}
struct Group {
  Series oldStart, newStart, oldRise, newRise;
  void add(int old, int now, int first, int strong) {
    oldStart.push_back(1000.*(first-old)/rate);
    newStart.push_back(1000.*(first-now)/rate);
    oldRise.push_back(1000.*(strong-old)/rate);
    newRise.push_back(1000.*(strong-now)/rate);
  }
  void print(const std::string& label) const {
    std::cout << label << " (" << oldStart.size() << ") 1% median "
              << quantile(oldStart,.5) << " -> " << quantile(newStart,.5)
              << " ms, p95 " << quantile(oldStart,.95) << " -> " << quantile(newStart,.95)
              << " ms, 10% p95 " << quantile(oldRise,.95) << " -> " << quantile(newRise,.95) << " ms\n";
  }
};
int main(int argc,char** argv) try {
  if (argc<2) throw std::runtime_error("studio-alignment <GGUF> [device]");
  Model model(argv[1],argc>2?argv[2]:"",4);
  auto start=configuration()["start"];
  std::map<std::string,Group> stats;
  int moved=0, edits=0;
  float skipped=0;
  const std::string phrases[]{"","hard dry trap","pillowy and soft, no click","techno 909","roomy acoustic",
    "boom bap","metallic granular","warm analog","loud electronic punch","dusty","EDM club","tight clean"};
  for (int j=0;j<12;++j) {
    for (const std::string kind : {"kick","snare","hat","cymbal","clap","perc"}) {
      auto q=start[kind];
      if (j) { q["seed"]=19275948+j*37439; q["prompt"]=phrases[j]; }
      int firstOffset=-1;
      auto run=[&]{
        auto hit=model.render(q);
        const auto& audio=hit->pcm;
        const int now=audio.playbackStart;
        auto amplitude=[&](int i){return std::max(std::abs(audio.left[i]),std::abs(audio.right[i]));};
        auto crossing=[&](float level,int until){
          for (int i=0;i<until;++i) if(amplitude(i)>level) return i;
          return until;
        };
        const int old=std::max(0,crossing(.0003f,origin)-8);
        const int first=crossing(.01f,audio.size()), strong=crossing(.1f,audio.size());
        if (now<0 || now>first || now>origin+rate*40/1000)
          throw std::runtime_error("Unsafe offset at "+kind+" "+std::to_string(j));
        for(int i=0;i<now;++i) skipped=std::max(skipped,amplitude(i));
        if (skipped>.008f) throw std::runtime_error("Audible material removed");
        if (firstOffset<0) firstOffset=now;
        else { ++edits; moved+=now!=firstOffset; }
        for (auto* group : {&stats[kind],&stats["all"]}) group->add(old,now,first,strong);
        return hit->info.at("settings");
      };
      auto initial=run();
      if (j%2 && (kind=="cymbal" || kind=="clap")) continue;
      q=initial; q["semitones"]=j%2?-8.3:7.8; q["keep_envelope"]=true; run();
      q=initial; q["timing"]["attack"]=j%2?-48:94; q["tone"]["air"]=j%2?8:-10; run();
      if (kind=="kick" || kind=="snare" || kind=="perc") {
        q=initial; q["knobs"]["attack"]=j%2?-1.9:1.8; run();
      }
    }
    std::cout<<"Set "<<j+1<<"/12 complete"<<std::endl;
  }
  for (const auto& [name,group] : stats) group.print(name);
  std::cout<<moved<<"/"<<edits<<" edits changed the start. Loudest skipped "
           <<20*std::log10(std::max(skipped,1e-10f))<<" dBFS\n";
  return 0;
} catch(const std::exception& error) {
  std::cerr<<error.what()<<std::endl;
  return 1;
}
