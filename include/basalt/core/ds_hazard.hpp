#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <array>
#include <fstream>
#include <cstring>
#include <string>
// Per-expert access likelihood table. Trained only on synthetic route
// histories and used only to choose host cache victims. Smaller values
// indicate a lower chance of reuse in the next few dozen decode steps.
namespace basalt::core {
struct Hazard {
 static constexpr int N=384,A=32,P=16,F=8,S=8,C=3,Cells=A*P*F*S*C;
 struct State {uint64_t last=0;int base=0;float f=0,s=0;};
 std::array<unsigned char,8193> age;
 std::array<float,8193> fast,slow;
 std::array<float,Cells> value{};
 float weight=0;
 bool load(const std::string& name) {
   if(name.empty())return false;
   std::ifstream f(name+".hz",std::ios::in|std::ios::binary);
   char magic[8]{};uint32_t cells=0;
   if(!f.read(magic,sizeof(magic)) || std::memcmp(magic,"BSH1214",8) ||
      !f.read(reinterpret_cast<char*>(&cells),4) || cells!=Cells ||
      !f.read(reinterpret_cast<char*>(&weight),4) || !(weight>=0 && weight<=100.f) ||
      !f.read(reinterpret_cast<char*>(value.data()),Cells*4) || f.get()!=std::char_traits<char>::eof()) return false;
   return std::all_of(value.begin(),value.end(),[](float x){return x>=0.f&&x<=1.f;});
 }
 Hazard(){
  const int bins[31]={0,1,2,3,4,5,6,8,10,12,14,17,20,24,28,34,40,47,55,64,75,88,104,125,156,200,260,342,484,760,1536};
  for(int i=0;i<=8192;i++){
    fast[i]=(float)std::exp2(-i/20.);slow[i]=(float)std::exp2(-i/240.);
    age[i]=(unsigned char)(std::upper_bound(bins,bins+31,i)-bins-1);
  }
 }
 static int group(int l){return l<6?0:l<24?1:2;}
 void seed(State& x,int layer,int rank)const{
    int r=rank/24;
    x.base=(group(layer)*P+r)*F*S*A;
 }
 static int level(float x,const float* b) {
   return (int)(std::upper_bound(b,b+7,x)-b);
 }
 void touch(State& x,uint64_t token)const{
   int n=(int)std::min<uint64_t>(8192,token-x.last);
   static constexpr float f7[]={1.001f,1.04f,1.2f,1.50f,1.95f,2.8f,5.f};
   static constexpr float s7[]={1.05f,1.5f,2.3f,3.6f,6.f,10.f,20.f};
   x.f=1.f+x.f*fast[n];x.s=1.f+x.s*slow[n];x.last=token;
   x.base=x.base/(F*S*A)*(F*S*A)+(level(x.f,f7)*S+level(x.s,s7))*A;
 }
 int address(const State& x,uint64_t token)const{
   return x.base+(x.last?age[(int)std::min<uint64_t>(8192,token-x.last)]:A-1);
 }
 float score(const State& x,uint64_t token)const{
   if(x.last && token<=x.last)return 2.f+weight/40.f;
   return value[(size_t)address(x,token)]+(x.last ? weight/(float)(40+token-x.last) : 0.f);
 }
};
}
