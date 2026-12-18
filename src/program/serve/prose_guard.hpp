// Optional, per-request soft preference in ordinary Korean prose.
// No substitutions of text, no vocabulary bans, no changes to the hidden
// calculation, JSON, literal code, explicit quotes or tool arguments.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace basalt::program::serve {
struct ProseGuard {
    bool on=false,waiting=false;
    bool self_contained=false;
    static bool possible_open(std::string_view token) {
        if(token.empty() || token.back()!='<')return false;
        token.remove_suffix(1);
        return token.find_first_not_of(" \t\r\n")==std::string_view::npos;
    }
    bool english=false,link=false,in_word=false,strict=false,drift=false;
    int connectors=0,western=0;
    bool narration=false,narrator=false,proactive=false,coherent=false;
    bool clause=false,unwanted=false;
    // Signal a likely switch only for continuous English connective phrases.
    // Do not discourage single terms, abbreviations, or English proper names.
    static bool prose_word(std::string_view t){
        if(t.empty() || t.size()>14)return false;
        if(t.front()==' ')t.remove_prefix(1);
        for(auto w:{"should","would","shall","could","must","want","wants","need","needs",
                    "have","think","know","check","write","follow","finish","give","using",
                    "also","however","therefore","because","actually","instead","moreover",
                    "first","finally","but","then","when","whether","from","without","please",
                    "answer","output","respond","supposed","request","asked","let","okay"})
            if(t==w)return true;
        return false;
    }
    int hangul=0,tildes=0;
    static bool self_start(std::string_view s){
        if(!s.empty() && s.front()==' ')s.remove_prefix(1);
        if(s.empty() || s.size()>11)return false;
        constexpr std::string_view first[]={
            "We","I","The","This","However","Now","Let","But","Therefore","So","They","He",
            "There","It","Next","Wait","First","Then","Maybe","Perhaps","Alternatively",
            "Also","Since","Thus","Finally","That","Here","If","For","In","Our",
            "we","the","this","now","they","then","because","there","but","so","let"};
        for(auto x:first)if(x==s)return true;
        return false;
    }
    // Avoid encouraging a full switch to English after a technical term.
    // A noun phrase, acronym, filename, code span or quoted text is different
    // from a run of lower-case words containing English grammatical particles.
    static bool lower_word(std::string_view s){
        if(s.size()<3 || s.front()!=' ')return false;
        for(size_t p=1;p<s.size();++p)if(s[p]<'a'||s[p]>'z')return false;
        return true;
    }
    // Optional stronger preferences for writing tasks. The frontend never
    // sets prose_ko for a translation or an explicitly multilingual answer.
    // These remain soft even at level 2. Quoted text and source examples
    // have their own bypass in advance().
    int emphasis=0;
    static bool discourse_start(std::string_view t){
        if(!t.empty() && t.front()==' ')t.remove_prefix(1);
        for(auto x:{"Finally","Maybe","Actually","Perhaps","However","Therefore","Instead",
                    "Okay","Wait","Now","Then","Alright","Also","Indeed","Firstly","Secondly",
                    "Given","Sure","Thus","Based","Assuming","Hence","According","After",
                    "Before","Please","Additionally","Overall","Answer","Note","Summary",
                    "first","wait","so","okay","but","next","well","because","therefore"})
            if(t==x)return true;
        return false;
    }
    bool clause_lead(std::string_view t)const{
        return self_start(t) || (emphasis>=2 && discourse_start(t));
    }
    int latin_words=0;
    // Give the model an opportunity to close a routine reasoning span at a
    // natural sentence boundary. The server supplies a budget only for the
    // current pass. No text is substituted and an ordinary answer never sees it.
    int room=0,progress=0,next_check=0,bridges=0;
    bool boundary=false,code_block=false;
    int backticks=0;
    int bridge_mode=0;
    // Only lexical state is needed to distinguish a completed sentence
    // from a decimal point, a list marker, a code block or a partial equation.
    bool prev_digit=false,number_dot=false;
    int ending_lines=0,math_depth=0,hidden_tildes=0;
    unsigned char last_symbol=0;
    bool inner_span=false,tilde_block=false;

    // A soft preference for the runtime's own EOS, only at a sentence
    // boundary near a user-specified approximate writing length. No hard
    // cutoff. Character counts ignore the preceding reasoning block.
    int32_t eos=-1;
    int goal=0,writing=0,stops=0,strength=0,expanded=0;
    int requested_blocks=0,blocks=0,block_chars=0,newlines=0;
    bool full_stop=false,paragraph=false,was_dot=false,last_ko=false;
    void length(int requested,int token,int level) {
        if(!on || requested<350 || requested>60000 || token<0 || level<1 || level>6)return;
        eos=token;goal=requested;strength=level;
    }
    float finish_vote()const{
        if(!on || waiting || !goal || !full_stop || block || span || ticks || quote || escape)return 0;
        const int ratio=writing*100/goal;
        if(strength>=3){
            if(hangul<140)return 0;
            // A length indication is a preference, not permission to cut
            // a paragraph early. An explicit structure can support an
            // earlier natural stop when its final paragraph is complete.
            const int current=blocks+int(block_chars>=15);
            const bool met=requested_blocks>=2 && current>=requested_blocks;
            if(!met && requested_blocks && ratio<128)return 0;
            if(ratio<(met?80:98))return 0;
            const float v=ratio>=150?15.f:ratio>=128?12.f:ratio>=115?9.f:ratio>=102?6.f:4.f;
            return v+(met?2.f:0.f)+(strength>=4?2.5f:0.f)+(paragraph?1.f:0.f);
        }
        if(ratio<100)return 0;
        const float vote=ratio>=160?11.f:ratio>=135?8.f:ratio>=120?6.f:ratio>=110?4.f:2.2f;
        return vote + (paragraph?1.5f:0.f) + (strength==2?1.8f:0.f);
    }
    void count_letter(uint32_t c,uint8_t first){
        if((first&192u)!=128u)++writing;
        if(c==' ' || c=='\t' || c=='\r')return;
        if(c=='\n'){paragraph=full_stop;++newlines;return;}
        if(newlines>=2 && block_chars>=15){++blocks;block_chars=0;}
        newlines=0;
        last_ko=c>=0xAC00 && c<=0xD7A3;
        if(last_ko)++hangul;
        if((first&192u)!=128u)++block_chars;
        // Neither an ordered list number nor a decimal separator ends a sentence.
        paragraph=false;
        full_stop=!span && !block && !quote && !ticks && !escape &&
           ((c=='.' && !was_dot)||c=='!'||c=='?'||c==0x3002);
        was_dot=(c>='0' && c<='9') || c=='.';
    }

    // Softly favor one more sentence in a short body paragraph, without
    // changing its punctuation or forcing the model to ignore EOS. Applies
    // only to unambiguous requests for both overall size and paragraph count.
    // A short concluding paragraph, quoted text and code are left alone.
    float grow_vote(std::string_view piece)const{
        if(strength<5 || !on || waiting || !last_ko || !goal || goal<840 || goal>18000 ||
           requested_blocks<3 || requested_blocks>16 || blocks>=requested_blocks-1 ||
           block || span || ticks || tildes || quote || escape || newlines || block_chars<36 ||
           (piece!=".\n\n" && piece!=".\r\n\r\n"))return 0;
        const int mean=goal/requested_blocks;
        if(mean<150 || mean>820)return 0;
        // block_chars excludes spaces; writing includes whitespace.
        const bool firm=strength==6;
        if(block_chars*100>=(firm?68:55)*mean ||
           writing*100>=(firm?90:78)*(blocks+1)*mean)return 0;
        return firm?7.5f:4.5f;
    }

    void budget(int tokens,int mode){
        if(!on || !waiting || tokens<128 || tokens>262144 || mode<1 || mode>7)return;
        room=tokens;bridge_mode=mode;
        next_check=std::max(88,room*(mode==1?62:mode==2?42:26)/100);
        if(mode>=6)next_check=std::max(96,room*(room>1800?39:mode==7?18:25)/100);
    }
    float closing_vote()const{
        if(!waiting || !room || progress<next_check || !boundary || code_block || backticks)return 0;
        int ratio=progress*100/room;
        if(bridge_mode>=6){
            if(inner_span || math_depth || hidden_tildes || tilde_block)return 0;
            const bool math=room>1800;
            const bool full=(last_symbol=='.' && (!number_dot || ending_lines>0)) ||
                            last_symbol=='!' || last_symbol=='?';
            if(!full && (ending_lines<2 || last_symbol=='=' || last_symbol==',' ||
                 last_symbol=='+' || last_symbol=='-' || last_symbol==':' || last_symbol=='/' ||
                 last_symbol=='*' || last_symbol==92 || last_symbol=='$'))return 0;
            const float confidence=math?
                (ratio>=97?16.f:ratio>=91?11.f:ratio>=82?8.f:ratio>=65?5.f:ratio>=52?3.5f:2.5f):
                (ratio>=93?17.f:ratio>=82?14.f:ratio>=68?11.f:ratio>=56?9.f:ratio>=42?7.f:5.f);
            return confidence+(bridge_mode==7?(math?1.25f:2.25f):0.f)+(ending_lines>=2?1.f:0.f);
        }
        if(bridge_mode>=4){
            const float pressure=ratio>=93?17.f:ratio>=82?14.f:ratio>=68?11.5f:ratio>=56?9.5f:ratio>=42?7.8f:6.f;
            return pressure+(bridge_mode==5?2.5f:0.f);
        }
        float v=ratio>=96?12.f:ratio>=88?9.f:ratio>=78?7.f:ratio>=64?5.f:ratio>=48?3.8f:2.7f;
        return v+(bridge_mode==3?2.5f:bridge_mode==2?1.f:0.f);
    }
    void inspect_end(std::string_view str){
        if(closing_vote()>0)next_check=progress+(bridge_mode>=6?
            std::clamp(room/34,18,68):std::max(20,room/19));
        ++progress;
        for(unsigned char ch:str){
            if(ch==96){++backticks;boundary=false;continue;}
            if(backticks){
                if(backticks>=3)code_block=!code_block;
                else if(bridge_mode>=6 && !code_block)inner_span=!inner_span;
                backticks=0;
            }
            if(bridge_mode>=6){
                if(ch=='~'){++hidden_tildes;boundary=false;continue;}
                if(hidden_tildes>=3)tilde_block=!tilde_block;
                hidden_tildes=0;
                if(ch=='\n'){++ending_lines;if(!code_block)inner_span=false;}
                else if(ch!=' ' && ch!='\r' && ch!='\t'){
                    if(!code_block && !tilde_block && !inner_span){
                        if(ch=='(' || ch=='[' || ch=='{')++math_depth;
                        if(math_depth && (ch==')' || ch==']' || ch=='}'))--math_depth;
                    }
                    ending_lines=0;
                    last_symbol=ch;
                    number_dot=ch=='.' && prev_digit;
                    prev_digit=ch>='0' && ch<='9';
                }
            }
            if(ch!=' ' && ch!='\t' && ch!='\r')
                boundary=(ch=='\n'||ch=='.'||ch=='?'||ch=='!');
        }
    }
    static bool word(uint32_t c) {
        return (c>='a' && c<='z') || (c>='A' && c<='Z');
    }
    // Only common linking words in continuous running prose. Do not
    // discourage isolated English, model/file names or UI terminology.
    static bool glue(std::string_view piece) {
        if(piece.size()<2 || piece.size()>10 || piece.front()!=' ')return false;
        static constexpr std::string_view words[]={
            " is"," are"," the"," a"," an"," it"," to"," and"," or"," but"," with",
            " that"," this"," will"," would"," should"," must"," has"," have"," had",
            " was"," were"," could"," need"," also"," in"," on"," for"," of"," by"," if",
            " you"," your"," be"," from"," not"," can"," as"," we"," then"," so"," do"};
        for(auto x:words) if(piece==x)return true;
        return false;
    }
    void reset_words(){latin_words=connectors=western=0;in_word=clause=false;}
    int32_t close=-1,resume_close=-1;
    // A capped reasoning pass can naturally close the reasoning span and
    // emit part of its answer before the pass ends. Reconstruct only that
    // answer, using the real turn boundary. A cached earlier turn, a
    // hidden draft and an unrecognized marker never count toward its length.
    template<class Ids,class Text>
    int resume(const Ids& ids,int64_t n,int64_t start,int voc,Text text){
        if(!on || waiting || resume_close<0 || resume_close>=voc ||
           start<=0 || start>=n || n>int64_t(ids.size()))return 0;
        int64_t i=start;
        while(i<n && ids[size_t(i)]!=resume_close)++i;
        if(i>=n-1)return 0;
        for(++i;i<n;++i){
            const auto t=ids[size_t(i)];
            if(t<0 || t>=voc){on=false;break;}
            advance(int32_t(t),text(int32_t(t)));
            if(!on)break;
        }
        return on?writing:0;
    }
    int ticks=0,quote=0;
    bool block=false,span=false,escape=false;
    int changes=0;
    uint64_t suffix=0;
    void enable(int key) {
        *this={};
        if(key<1) return;
        on=true;
        const char* mode=std::getenv("BASALT_DEEPSEEK_LOCALE");
        coherent=mode && std::strcmp(mode,"6")==0;
        if(coherent){
            const char* value=std::getenv("BASALT_DEEPSEEK_KOREAN_BIAS");
            if(value && value[0] && !value[1] && (value[0]=='1'||value[0]=='2'))
                emphasis=value[0]-'0';
        }
        proactive=coherent || (mode && std::strcmp(mode,"5")==0);
        narrator=proactive || (mode && std::strcmp(mode,"4")==0);
        strict=narrator || (mode && std::strcmp(mode,"3")==0);
        english=strict || (mode && std::strcmp(mode,"2")==0);
        waiting=key>1;
        close=key>1?key-2:-1;
    }

    static bool target(uint32_t c){
        return (c>=0x3040 && c<=0x30FF) || (c>=0x3400 && c<=0x9FFF)
            || (c>=0xF900 && c<=0xFAFF) || (c>=0x20000 && c<=0x3134F)
            || (c>=0x400 && c<=0x52F)
            || (c>=0x1F1E6 && c<=0x1FAFF) || (c>=0x1F000 && c<=0x1F1E5) || (c>=0xFF66 && c<=0xFF9F) || (c>=0x2600 && c<=0x27BF &&
                (c==0x2705 || c==0x26a0 || c==0x26d4 || c==0x274c || c==0x2757 || c==0x2764 || c==0x2728));
    }
    // Do not redraw a continuation byte in isolation. A split scalar is left
    // intact so that its prefix cannot become a dangling UTF-8 lead byte.
    static uint32_t scalar(std::string_view str, size_t& i) {
        unsigned char lead=str[i++];
        if(lead<128)return lead;
        int n=lead<0xc2?0:lead<=0xdf?1:lead<=0xef?2:lead<=0xf4?3:0;
        if(!n || i+size_t(n)>str.size())return 0;
        uint32_t c=lead & (0x7f>>(n+1));
        while(n--){
            unsigned char b=str[i];
            if((b&192)!=128)return 0;
            ++i;c=(c<<6)|(b&63);
        }
        return c;
    }
    // A partial scalar that BEGINS in the proposed token can safely
    // receive a soft bias. A continuation byte of an already accepted
    // prefix cannot. Only prefer alternatives where the prefix identifies
    // a non-Hangul range before the split, e.g. F0 9F 99 / 82.
    static bool prefix(std::string_view s,size_t p) {
        const auto n=s.size()-p;
        if(n<1 || n>3)return false;
        const uint8_t a=uint8_t(s[p]);
        if(n==1)return a>=0xe5 && a<=0xe9;
        const uint8_t b=uint8_t(s[p+1]);
        if((b&0xc0)!=0x80)return false;
        if(a==0xf0 && b==0x9f)return n==2 || (uint8_t(s[p+2])&0xc0)==0x80;
        if(n!=2)return false;
        if(a==0xe2 && b==0x9d)return true; // split dingbat, e.g. U+274C
        if(a==0xe3)return b==0x81 || b==0x82 || b==0x83 || b>=0x90;
        if(a>=0xe4 && a<=0xe9)return true;
        if(a==0xef)return b>=0xa4 && b<=0xab;
        return false;
    }
    static bool marked(std::string_view str) {
        for(size_t i=0;i<str.size();){
            size_t at=i;
            const auto cp=scalar(str,i);
            if(target(cp) || (!cp && prefix(str,at)))return true;
        }
        return false;
    }
    void finish_ticks() {
        if(ticks>=3){block=!block;span=false;}
        else if(ticks && !block)span=!span;
        ticks=0;
    }
    bool advance(int32_t id,std::string_view str){
        link=drift=narration=unwanted=false;
        if(!on)return false;
        if(close>=0 && id==close){waiting=false;suffix=0;return false;}
        // Special/control tokens are empty to Runtime::token_bytes.
        // In prose a new control signals the start of a new channel (DSML,
        // a forced call, a new thought, or the end of the reply).
        if(str.empty()){if(!waiting)on=false;return false;}
        if(waiting && room)inspect_end(str);
        bool candidate=false;
        const bool fresh=narrator && !waiting && !block && !span && !quote && !ticks && !escape
                        && (full_stop || writing==0 || newlines>0) && clause_lead(str);
        const bool particle=english && glue(str);
        const bool prose=proactive && !waiting && !span && !block && !quote && !ticks && !escape &&
                          (particle || prose_word(str)) && (latin_words>=2 || (latin_words==1 && (clause || (emphasis>=2 && particle))));
        const bool phrase=particle && latin_words>=(strict?2:3);
        const bool chain=strict && western>=(emphasis>=2?8:12) && latin_words>=(emphasis>=2?3:4) &&
                         (connectors>=1 || (emphasis>=2 && (clause || latin_words>=4))) && lower_word(str);
        for(size_t i=0;i<str.size();){
            const size_t first=i;
            const uint32_t c=scalar(str,i);
            for(size_t j=first;j<i;++j)suffix=(suffix<<8)|uint8_t(str[j]);
            if(suffix==0x3c2f7468696e6b3eULL){waiting=false;continue;}
            if(suffix==0x3cefbd9c44534d4cULL){on=false;return false;}
            if(waiting) continue;
            if(goal>0 || narrator)count_letter(c,uint8_t(str[first]));
            if(c=='~' && !quote && !escape && !span){++tildes;reset_words();continue;}
            if(tildes>=3){block=!block;span=false;}
            tildes=0;
            if(c==96 && !quote && !escape){++ticks;reset_words();continue;}
            if(ticks)finish_ticks();
            if(c=='\n'){quote=0;escape=false;span=false;reset_words();}
            if(escape){escape=false;continue;}
            if(c=='\\'){escape=true;reset_words();continue;}
            if(span || block)continue;
            if(quote){
                if(c==uint32_t(quote))quote=0;
                continue;
            }
            if((c==39 || c==0x2019) && emphasis && in_word){continue;}
            if(c=='"' || c==39 || c==0x201c || c==0x2018 || c==0x300c){
                reset_words();quote=c<128?int(c):int(c+1);
                continue;
            }
            if(english) {
                if(word(c)){
                    if(!in_word){
                        latin_words=std::min(12,latin_words+1);
                        if(particle)++connectors;
                    }
                    ++western;
                    if(fresh)clause=narration=true;
                    if(prose)unwanted=true;
                    if(chain)drift=true;
                    in_word=true;
                    if(phrase)link=true;
                } else if(c==' ' || c=='\t')in_word=false;
                else reset_words();
            }
            candidate|=target(c) || (!c && prefix(str,first));
        }
        return candidate || link || drift || narration || unwanted;
    }
    template<class Text,class Redraw>
    bool review(int32_t* picks,int first,int& end,int& accepted,int voc,Text text,Redraw draw){
        if(!on || end<first)return true;
        ProseGuard draft=*this;
        for(int i=first;i<=end;++i){
            if(!draft.on)break;
            int32_t id=picks[i];
            if(id<0 || id>=voc)return true;
            if(draft.strength>=5 && !draft.waiting){
                const float grow=draft.grow_vote(text(id));
                if(grow>0){
                    // Discover the actual vocabulary entry for a plain stop.
                    // A redraw may change only the presence of the blank line.
                    static thread_local int32_t dot=-1;
                    static thread_local std::vector<float> strength_bias;
                    if(int(strength_bias.size())!=voc){
                        strength_bias.assign(size_t(voc),0.f);
                        dot=-1;
                        for(int j=0;j<voc;++j)if(text(j)=="."){dot=j;break;}
                    }
                    if(dot>=0 && dot<voc && text(dot)=="."){
                        int32_t other=id;
                        strength_bias[dot]=grow;
                        const auto ok=draw(i,strength_bias,other);
                        strength_bias[dot]=0;
                        if(!ok || other<0 || other>=voc)return false;
                        if(other==dot){
                            ++expanded;
                            picks[i]=other;accepted=end=i;
                            break;
                        }
                    }
                }
            }
            const int32_t terminal=draft.waiting ? draft.close : draft.eos;
            if(id!=terminal && terminal>=0 && terminal<voc && !text(id).empty()){
                float score=draft.waiting ? draft.closing_vote() : draft.finish_vote();
                if(score>0 && draft.waiting && draft.bridge_mode>=6 && self_start(text(id)))
                    score+=draft.room>1800?.75f:1.75f;
                if(draft.coherent && !draft.waiting && draft.goal>0 && draft.full_stop && draft.hangul>=140 &&
                    !draft.span && !draft.block && !draft.quote && !draft.ticks && !draft.tildes && !draft.escape &&
                    draft.writing>=draft.goal*7/10 && self_start(text(id))){
                    // A fresh first-person discourse marker after a complete
                    // Korean answer is often the start of unsolicited notes.
                    score=std::max(score,11.f);
                }
                if(score>0){
                    static thread_local std::vector<float> preference;
                    if(int(preference.size())!=voc)preference.assign(size_t(voc),0.f);
                    preference[terminal]=score;
                    int32_t redrawn=id;
                    const bool ok=draw(i,preference,redrawn);
                    preference[terminal]=0.f;
                    if(!ok || redrawn<0 || redrawn>=voc)return false;
                    // Only accept the requested transition. An alternative
                    // ordinary token from the second draw is immaterial.
                    if(redrawn==terminal){
                        if(draft.waiting)++bridges;else ++stops;
                        picks[i]=redrawn;accepted=end=i;
                        break;
                    }
                }
            }
            // Discourage a spontaneous tool preamble only at the start of
            // an ordinary, explicitly source-only writing request. Once a '<'
            // was emitted, DSML and all subsequent tool arguments are inviolate.
            if(draft.self_contained && !draft.waiting && draft.writing==0 &&
               !draft.span && !draft.block && !draft.quote && !draft.ticks &&
               !draft.escape && possible_open(text(id))){
                static thread_local std::vector<float> opening;
                if(int(opening.size())!=voc){
                    opening.assign(size_t(voc),0.f);
                    for(int j=0;j<voc;++j)if(possible_open(text(j)))opening[j]=-9.f;
                }
                int32_t next=id;
                if(!draw(i,opening,next) || next<0 || next>=voc)return false;
                if(next!=id){
                    ++changes;
                    picks[i]=next;
                    accepted=end=i;
                    break;
                }
            }
            if(!draft.advance(id,text(id)))continue;
            // One vocabulary per serving process. Lazily create a shared
            // bias on the decode thread only if an unexpected script occurs.
            static thread_local std::vector<float> bias;
            if(int(bias.size())!=voc){
                bias.assign(size_t(voc),0.f);
                for(int j=0;j<voc;++j)if(marked(text(j)))bias[j]=draft.emphasis==2?-18.f:draft.emphasis?-10.5f:draft.proactive?-7.f:-4.75f;
            }
            static thread_local std::vector<float> mixed;
            if(draft.link && int(mixed.size())!=voc) {
                mixed=bias;
                for(int j=0;j<voc;++j)if(glue(text(j)))mixed[j]=-2.35f;
            }
            static thread_local std::vector<float> switch_penalty;
            if(draft.strict && (draft.link || draft.drift || draft.unwanted) && int(switch_penalty.size())!=voc){
                switch_penalty=bias;
                for(int j=0;j<voc;++j){
                    auto s=text(j);
                    if(draft.proactive && (glue(s) || prose_word(s)))switch_penalty[j]=draft.emphasis==2?-14.f:draft.emphasis?-9.f:-7.5f;
                    else if(glue(s))switch_penalty[j]=-4.6f;
                    else if(lower_word(s))switch_penalty[j]=draft.emphasis==2?-8.5f:draft.emphasis?-5.5f:draft.proactive?-4.25f:-2.4f;
                }
            }
            static thread_local std::vector<float> starters;
            if(draft.narration && int(starters.size())!=voc){
                starters=bias;
                for(int j=0;j<voc;++j)if(draft.clause_lead(text(j)))starters[j]=draft.emphasis?-12.f:draft.proactive?-9.f:-5.5f;
            }
            int32_t alt=id;
            const auto& choices=draft.narration?starters:draft.strict && (draft.link || draft.drift || draft.unwanted)?switch_penalty:draft.link?mixed:bias;
            if(!draw(i,choices,alt) || alt<0 || alt>=voc)return false;
            if(alt!=id){
                ++changes;
                picks[i]=alt;
                accepted=end=i;
                break;
            }
        }
        return true;
    }
};
}  // namespace basalt::program::serve
