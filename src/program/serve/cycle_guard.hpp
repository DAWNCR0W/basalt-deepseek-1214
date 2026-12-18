// Local 1214 sampler safety. Only generated tokens in this request contribute.
// Hard input separators and special tokens reset the run, including the transition
// out of a reasoning block.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace basalt::program::serve {
struct CycleGuard {
    static bool enabled() {
        static const bool use=[]{
            const char* a=std::getenv("BASALT_DEEPSEEK_DIRECT_EXPERT_SIDECAR");
            const char* d=std::getenv("BASALT_DEEPSEEK_LOOP_GUARD");
            return a && *a && (!d || std::strcmp(d,"0")!=0);
        }();
        return use;
    }
    // UI, space+UI, U + I, and repetitions with separators have different
    // token ids. Quotes and brackets in structured text reset the run.
    static int configured_maximum(){
        static const int k=[](){
            const char* value=std::getenv("BASALT_DEEPSEEK_UI_LIMIT");
            return value && value[0] && !value[1] && value[0]>='2' && value[0]<='4'?value[0]-'0':4;
        }();
        return k;
    }
    // One invariant threshold per request; including in speculative suffixes.
    int maximum=configured_maximum();
    struct Letters {
        int pairs=0;
        bool u=false;
        bool middle=false;
        // With clean set, also require that the complete token belongs to
        // the run. Do not block identifiers ending in "UI" in the cooldown.
        bool add(std::string_view s,bool* clean=nullptr, bool* overflow=nullptr,int bound=4) {
            bool hit=false;
            if(s.empty()){*this={};return false;}
            for(unsigned char ch:s) {
                if(middle){
                    middle=false;
                    if(ch==0xb7)continue; // U+00B7, including a byte split
                    *this={};hit=false;
                    if(clean)*clean=false;
                }
                if (ch=='U'||ch=='u') { if(u)pairs=0;u=true; }
                else if ((ch=='I'||ch=='i') && u) { ++pairs;u=false;hit=true;
                    if(overflow && pairs>bound)*overflow=true;
                 }
                else if (ch==' '||ch=='\t'||ch=='\n'||ch=='\r'||ch=='|'||ch==','||ch==';'||ch=='/'||
                         ch=='-'||ch=='.'||ch==':'||ch=='!'||ch=='_') {}
                else if(ch==0xc2)middle=true;
                else {*this={};hit=false;if(clean)*clean=false;}
            }
            return hit;
        }
    };
    Letters letters;

    // A quoted program or an explicitly requested verbatim payload is
    // allowed to contain repetitive text. Keep protecting the preceding
    // reasoning and return to ordinary prose after the closing fence.
    struct Scope {
        int32_t close=-1,tool_token=-1;
        bool active=false,hidden=false,exact=false,block=false,span=false,tool=false,ordinary=false;
        int ticks=0,tilde=0;
        uint64_t trail=0;
        void enable(int key) {
            const int mode=key/2;
            if(mode<=0)return;
            active=true;
            exact=(key&1)!=0;
            hidden=mode>1;
            close=hidden?mode-2:-1;
        }
        void take(int32_t id,std::string_view s) {
            if(!active || tool)return;
            if(id==tool_token){tool=true;return;}
            if(id==close && hidden){hidden=false;trail=0;return;}
            if(s.empty()){block=span=false;ticks=tilde=0;trail=0;return;}
            for(unsigned char c:s){
                trail=(trail<<8)|c;
                if(trail==0x3c2f7468696e6b3eULL){hidden=false;continue;}
                if(trail==0x3cefbd9c44534d4cULL){tool=true;return;}
                if(hidden || exact)continue;
                if(c==96 && !tilde){++ticks;continue;}
                if(ticks){
                    if(ticks>=3){block=!block;span=false;}
                    else if(!block)span=!span;
                    ticks=0;
                }
                if(c=='~'){++tilde;continue;}
                if(tilde>=3){block=!block;span=false;}
                tilde=0;
                if(c=='\n')span=false;
            }
        }
        bool literal()const{
            if(!active)return false;
            if(tool)return true;
            if(hidden)return false;
            return exact || block || span || ticks || tilde>=3;
        }
    } scope;
    // Power of two. Also keep three complete 320-token paragraphs.
    static constexpr int span=1024;
    static_assert((span & (span-1)) == 0);
    std::array<int32_t,span> recent{};
    int count=0, quiet=0, hold=0, held=-1, changes=0;
    int last(int off) const { return recent[(count-off)&(span-1)]; }
    void commit(int32_t id,std::string_view bytes) {
        if(scope.active){
            bool before=scope.literal(),was_hidden=scope.hidden;
            scope.take(id,bytes);
            if(before || scope.literal() || was_hidden!=scope.hidden){
                letters={};count=quiet=hold=0;held=-1;return;
            }
        }
        if(bytes.empty()){letters={};count=quiet=hold=0;held=-1;return;}
        letters.add(bytes);
        recent[(count++)&(span-1)]=id;
        if(quiet) --quiet;
        if(hold) --hold;
    }
    // The server can start a second native generation in the middle of
    // one answer. Recover only the suffix marked as already generated
    // (reply=N), never the user's prompt or other turns in the cache.
    template<class Ids,class Text>
    void resume(const Ids& ids,int64_t n,int64_t start,int voc,Text text) {
        if(start<=0 || start>=n || n>int64_t(ids.size()) || voc<=0) return;
        for(int64_t i=std::max<int64_t>(start,n-span);i<n;++i) {
            const auto v=ids[(size_t)i];
            if(v<0 || v>=voc) commit(0,{});
            else commit(int32_t(v),text(int32_t(v)));
        }
    }
    // For general short word cycles require a much longer exact match.
    // Repeated numbers, delimiters, JSON arrays and indentation are routine.
    template<class Text>
    int periodic(int32_t next,Text text) const {
        if(hold && next==held)return -1;
        const bool early=scope.active && !scope.literal() && (scope.hidden || scope.ordinary);
        if(count<(early?7:11))return 0;
        const int last_p=std::min(320,(count+1)/3);
        for(int p=1;p<=last_p;++p){
            if(last(p)!=next)continue;
            const int copies=p<=12?std::max(7,(32+p-1)/p):(p<=24?6:p<40?5:p<=96?4:3);
            // Reject exact verbal cycles sooner, keeping the existing literal and layout checks.
            const int reduced=p<=12?std::max(5,(22+p-1)/p):(p<=32?4:3);
            const int n=p==1?(early?8:12):p*(early?reduced:copies);
            if(count+1<n || last(1)!=last(p+1) || (p>=8 && last(p*2)!=next))continue;
            int j=1;
            while(j<n-p && last(j)==last(j+p))++j;
            if(j<n-p)continue;
            // Ordinary Korean prose only. An exact cycle over numeric
            // tokens can stall even though the generic letter test below
            // deliberately ignores all numbers. Keep long literal numbers,
            // lists, changing operands, tables and code on the original path.
            if(scope.active && scope.ordinary && !scope.exact && p<=160){
                int digits=0,alpha=0;
                bool number=true,math=false,markup=false;
                for(int k=1;k<=p;++k){
                    for(unsigned char ch:text(last(k))){
                        if(ch>='0' && ch<='9') {++digits;continue;}
                        if(ch!=' ' && ch!='\t')number=false;
                        math|=ch=='=' || ch=='+' || ch=='%' || ch=='^' || ch=='*';
                        markup|=ch=='"' || ch=='\'' || ch==96 || ch=='|' || ch=='<' || ch=='>' || ch=='#' || ch=='~';
                        alpha+=int((ch>='a' && ch<='z') || (ch>='A' && ch<='Z') || ch>=128);
                    }
                }
                if(number && digits>0 && p<=24){
                    const int target=scope.hidden?84:108;
                    const int need=std::max(n,p*((target+digits-1)/digits));
                    if(need<=span && count+1>=need){
                        int more=n-p;
                        while(more<need-p && last(more)==last(more+p))++more;
                        if(more>=need-p)return -2;
                    }
                }
                if(p>=12 && !markup && math && digits>=6 &&
                   (digits>=12 || alpha>=8))return -3;
            }
            bool structural=false;
            int words=0;
            for(int k=1;k<=p;++k){
                bool word=false;
                for(unsigned char ch:text(last(k))){
                    word|=(ch>='A'&&ch<='Z')||(ch>='a'&&ch<='z')||ch>=128;
                    if(p>12 && (ch=='|' || ch=='#' || ch=='~' || ch==';'))structural=true;
                    structural|=ch=='"'||ch=='\''||ch=='{'||ch=='}'||ch=='['||ch==']'||
                        ch=='('||ch==')'||ch==96||ch=='<'||ch=='>'||ch=='='||ch=='\\';
                }
                if(structural) break;
                words+=word;
            }
            // Long repeated layout, table borders and numeric fixtures are common.
            if(!structural && words>0 && (p<=12 || words*3>=p))return p;
        }
        return 0;
    }
    // One bit per allowed token, the mask format of HeadDraws. Reuse the existing
    // logits, counter, sampling parameters, penalties and user bias.
    // The mask depends on both a partial U and the remaining space
    // for completed pairs. This includes a token like " UI." or " UIkit"
    // extending a run, even if its suffix resets the state.
    std::array<std::vector<uint32_t>,20> ui_masks;
    std::vector<uint32_t> mask;
    template<class Text,class Draw>
    bool window(int32_t* picks,int first,int& end,int& accepted,int voc,Text text,Draw draw) {
        if(end<first)return true;
        if(end==first){
            int32_t y=picks[first];
            auto choose=[&](const std::vector<uint32_t>& mask,int32_t& t){return draw(first,mask,t);};
            if(!correct(y,voc,text,choose))return false;
            if(y!=picks[first]){picks[first]=y;accepted=first;}
            return true;
        }
        // Validate any proposed suffix one token at a time,
        // without letting a rejected draft advance the history.
        // An accepted prefix changes only the history. Leave the large,
        // immutable UI masks in this request instead of copying their buffers.
        CycleGuard draft{};
        draft.scope=scope;
        draft.maximum=maximum;
        draft.letters=letters;
        draft.count=count;
        draft.hold=hold;
        draft.quiet=quiet;
        draft.held=held;
        draft.changes=changes;
        std::copy_n(recent.data(),std::min(span,count),draft.recent.data());
        CycleGuard* state=&draft;
        for(int i=first;i<=end;++i) {
            int32_t y=picks[i];
            auto resample=[&](const std::vector<uint32_t>& mask,int32_t& t){return draw(i,mask,t);};
            if(!state->correct(y,voc,text,resample,this)) return false;
            if(y!=picks[i]) {
                picks[i]=y;accepted=end=i;
                if(state!=this){
                    changes=state->changes;quiet=state->quiet;hold=state->hold;held=state->held;
                }
                break;
            }
            if(state!=this)state->commit(y,text(y));
        }
        return true;
    }
    template<class Text,class Draw>
    bool correct(int32_t& y,int voc,Text text,Draw draw,CycleGuard* cache=nullptr) {
        if(y<0||y>=voc||scope.literal())return true;
        const auto bytes=text(y);
        if(bytes.empty())return true;
        Letters trial=letters;
        bool clean=true,overflow=false;
        const bool hit=trial.add(bytes,&clean,&overflow,maximum);
        const bool repeated=overflow || (hit && quiet && clean);
        const int period=periodic(y,text);
        if(!repeated&&!period)return true;
        const int words=(voc+31)/32;
        if(repeated){
            const int pairs=std::min(letters.pairs,4);
            auto& ui=(cache?cache:this)->ui_masks[10*int(letters.middle)+pairs*2+int(letters.u)];
            if(ui.empty()){
                ui.assign(words,~uint32_t(0));
                for(int t=0;t<voc;t++) {
                    Letters start;
                    start.middle=letters.middle;
                    start.u=letters.u;
                    start.pairs=pairs;
                    bool allowed_part=true,over=false;
                    if((start.add(text(t),&allowed_part,&over,maximum) && allowed_part)||over)
                        ui[t>>5]&=~(1u<<(t&31));
                }
            }
            mask=ui;
        }else mask.assign(words,~uint32_t(0));
        // Redraw the separator rather than changing one digit of a
        // stalled number into a different (but equally unhelpful) digit.
        if(period==-2){
            for(int t=0;t<voc;++t){
                const auto token=text(t);
                size_t k=0;
                while(k<token.size() && (token[k]==' ' || token[k]=='\t'))++k;
                if(k<token.size() && token[k]>='0' && token[k]<='9')
                    mask[t>>5]&=~(1u<<(t&31));
            }
        }
        mask[y>>5]&=~(1u<<(y&31));
        if(hold && held>=0)mask[held>>5]&=~(1u<<(held&31));
        int32_t alternative=-1;
        if(!draw(mask,alternative) || alternative<0 || alternative>=voc ||
           !(mask[alternative>>5]&(1u<<(alternative&31))))return false;
        // In strict mode, space out renewed attempts in the next few
        // sentences. Only a rejected draw arms this, and accepted non-UI
        // words, identifiers, quoted code and scope transitions stay intact.
        if(repeated)quiet=maximum==2?72:24;
        // Do not suppress a common word or space in subsequent sentences.
        // A long cycle has already been broken by this draw.
        if((period==-1 || period>0) && period<=12){held=y;hold=16;}
        y=alternative;
        ++changes;
        return true;
    }
};
} // namespace basalt::program::serve
