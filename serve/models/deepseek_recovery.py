"""Discard only a stalled suffix when conditioning a new answer.

The service has already detected the stall in this request. Never touch a
normal reasoning span, user text, visible content, output token counts,
previous turns, active tool arguments, or a caller's explicit logprobs.
"""
import os
import re

_BOUND = re.compile(r"(?:[.!?。！？]\s+|\n+)")
_UI = re.compile(r"(?i)(?:u[ \t]*i[\s.,;:·\-_|/!]*){5,}\s*$")

def prefix_len(text):
    """Find the earliest repeated segment near a stalled suffix in linear time."""
    base=max(0,len(text)-49152)
    tail=text[base:]
    ui=_UI.search(tail)
    if ui:
        return base+ui.start()
    raw=[i for i,c in enumerate(tail) if c.isalnum()]
    norm="".join(tail[i].lower()[0]for i in raw)
    width=32
    if len(raw)<68:
        return 0
    recent=set()
    evidence=[]
    # Sample every 12th suffix, compare with any disjoint earlier position.
    for j in range(len(raw)-width+1):
        if j%12==0:
            evidence.append((j,j>=width and norm[j:j+width] in recent))
        if j>=width-1:
            recent.add(norm[j-width+1:j+1])
    last=None
    first=None
    count=miss=0
    for j,matched in reversed(evidence):
        if matched:
            if last is None:last=j
            if miss>=20:break
            miss=0
            first=j
            count+=1
        else:
            miss+=1
            if last is None and miss>22:break
    if count>=3 and first is not None:
        hard=raw[first]
    else:
        # The sentence/one-token detector can trip on a short cycle with
        # fewer than 3 matching anchors. Use the last *earlier* sentence.
        hard=max(0,len(tail)-224)
    boundary=0
    for m in _BOUND.finditer(tail,0,hard):
        boundary=m.end()
    cut=base+boundary
    if text[:cut].count("\x60\x60\x60")%2:
        cut=text.rfind("\x60\x60\x60",0,cut)
    return max(0,cut)

def preserved(tok,ids,mode):
    if not ids or mode not in ("1","2","3"):
        return ids
    if mode=="3":
        return []
    text=tok.decode(ids)
    cutoff=prefix_len(text)
    if cutoff<=0:return []
    # Choose an original token boundary, never retokenize or synthesize reasoning.
    # Decoding a partial multi-byte character can yield U+FFFD at the last position.
    lo,hi=0,len(ids)
    if mode=="2":hi=min(hi,768)
    while lo<hi:
        mid=(lo+hi+1)//2
        prefix=tok.decode(ids[:mid])
        if len(prefix)<=cutoff:
            lo=mid
        else:hi=mid-1
    for k in range(lo,max(0,lo-96),-1):
        prefix=tok.decode(ids[:k])
        if not prefix or prefix.endswith("\ufffd") or not text.startswith(prefix):
            continue
        if prefix[-1].isspace() or prefix.endswith((".", "!", "?", "。","！","？")):
            return ids[:k]
    return []

def sentence_edge(tok,ids):
    """A forced (automatic) close may fall between two words of an English
    planning sentence. Only roll back a short, incomplete, non-numeric
    fragment in the current reasoning span. Preserve every actual calculation.
    The caller retains all its token accounting.
    """
    if os.environ.get("BASALT_DEEPSEEK_RECOVER") not in ("4","5") or len(ids)<180:
        return ids
    try:
        text=tok.decode(ids)
        if not text or text.rstrip().endswith(('.','?','!',']',')','}','。','！','？','\x60')):return ids
        ends=[x.end() for x in _BOUND.finditer(text,max(0,len(text)-212)) if x.end()<len(text)]
        if not ends:return ids
        cut=ends[-1];tail=text[cut:]
        if not (2<=len(tail)<=185) or len(re.findall(r'[A-Za-z]',tail))<2:return ids
        if re.search(r'[\d+\-×÷=/*%{}<>\x60\\]',tail) or text[:cut].count("\x60\x60\x60")%2:return ids
        lo=max(len(ids)-140,1);hi=len(ids)-1
        while lo<hi:
            mid=(lo+hi+1)//2
            if len(tok.decode(ids[:mid]))<=cut:lo=mid
            else:hi=mid-1
        for k in range(lo,max(1,lo-6),-1):
            val=tok.decode(ids[:k])
            if not val or not text.startswith(val) or val.endswith("\ufffd"):continue
            if (not text[len(val):cut].strip() and
                    (val[-1].isspace() or val.endswith(('.','?','!','。','！','？')))):
                return ids[:k]
    except (TypeError,UnicodeError,ValueError,AttributeError,IndexError):pass
    return ids

def safe_suffix(tok,ids):
    mode=os.environ.get("BASALT_DEEPSEEK_RECOVER")
    mode={"4":"1","5":"2"}.get(mode,mode)
    if mode not in ("1","2","3"):return ids
    try:
        return preserved(tok,ids,mode)
    except (TypeError,UnicodeError,ValueError,AttributeError,IndexError):
        return ids
