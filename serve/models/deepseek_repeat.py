"""Bounded per-answer repeat evidence. The native sampler already handles exact token cycles.
Observe normalized sentences here too, including suffixes broken up by different token boundaries.
A thought stall requests an early transition to the answer. A sustained final stall is a safety stop.
"""
from __future__ import annotations
import re

_KEEP = re.compile(r"[^\w]+|_+", re.UNICODE)
_BOUNDS = re.compile(r"[.!?。！？…]\s*|\n+")
_CODE = re.compile(r"\x60|[{}\[\]\\=<>|#]|(?:^\s*[-+*]\s)|://")
_COMMON = re.compile(r"[\W\d_]+", re.UNICODE)


class PassageWatch:
    """Bounded, sparse match coverage independent of line and token boundaries."""
    __slots__ = ("history", "pending", "evidence", "hidden")

    def __init__(self, hidden):
        self.history = ""
        self.pending = ""
        self.evidence = []
        self.hidden = hidden

    def add(self, text, minimum=112):
        self.pending += _KEEP.sub("", text).casefold()
        # Every 32 new letters, compare a 56-character anchor with its
        # previous occurrences. Holds up to 32K letters from this span only.
        pos = 0
        while len(self.pending) - pos >= 32:
            self.history = self.history[-32736:] + self.pending[pos:pos+32]
            pos += 32
            if len(self.history) < minimum:
                continue
            gram = self.history[-56:]
            last = self.history.rfind(gram, 0, -56)
            prior = last >= 0 and self.history.rfind(gram, 0, last) >= 0
            # A table of similar equations isn't necessarily repeated prose.
            signal = 1 + int(prior) if last >= 0 and len(_COMMON.sub("",gram)) >= 32 else 0
            e = self.evidence
            e.append(signal)
            del e[:-32]
            if self.hidden:
                if len(e) >= 14 and e[-14:].count(0) <= 2:
                    return "has returned to a previous passage"
                if len(e) >= 26 and e[-26:].count(0) <= 9 and e[-26:].count(2) >= 8:
                    return "has repeatedly restated a passage"
            elif len(e) >= 21 and e[-21:].count(0) <= 4 and e[-21:].count(2) >= 9:
                return "has repeated a passage in the answer"
        self.pending = self.pending[pos:]
        return ""

class LineWatch:
    """Detect copying of equations or prose hidden by Markdown syntax.
    No numeric normalization. A changing quantity or index is meaningful.
    Scope is private reasoning, or ordinary prose that did not request code,
    structured output, a translation, quotes, or an exact reproduction.
    """
    __slots__ = ("partial","history","tail","pending","stalled","hidden","prefix","fence","at_start")
    def __init__(self,hidden):
        self.partial = self.tail = self.pending = self.stalled = ""
        self.history = []
        self.hidden=hidden
        self.fence=self.prefix=""
        self.at_start=True

    def line(self):
        s=re.sub(r"\s+","",self.partial).strip("#*~\x60·")
        self.partial=""
        if len(s)<19 or len(s)>1536:return
        raw=_KEEP.sub("",s)
        if len(raw)<14 or len(set(raw))<5:return
        if (len(_COMMON.sub("",raw))<10 and (not re.search(r"[+=×÷*/^%<>−-]",s) or
                len(re.findall("[0-9]",s))<9)):return
        # repeated titles in different sections shouldn't end the answer.
        self.history.append(s)
        del self.history[:-24]
        n=3 if len(raw)>=48 else (4 if len(raw)>=24 else 6)
        if self.history[-(n+2):].count(s)>=n:
            self.stalled="has repeated a formatted line"
        elif len(self.history)>=9 and self.history.count(s)>=n+2:
            self.stalled="has repeated a formatted refrain"

    def feed(self,text):
        """Leave language-tagged examples alone, including split fences.
        Plain formula displays inside untyped fences can still stall.
        Keep at most the first 48 characters of a possible opener/closer.
        """
        if self.stalled or not text:return self.stalled
        if not self.fence and not self.prefix and not self.at_start and "\n" not in text and "\r" not in text:
            return self._monitor(text)
        for piece in text.splitlines(keepends=True):
            end=piece.endswith(("\n","\r"))
            if self.at_start:
                piece=self.prefix+piece
                self.prefix=""
                lead=piece.lstrip(" \t")
                mark=lead[:1]
                width=len(lead)-len(lead.lstrip(mark)) if mark in ("\x60","~") else 0
                tail=lead[width:].strip()
                if (not end and len(piece)<=48 and (not lead or
                    (width and not tail))):
                    self.prefix=piece
                    continue
                if self.fence and lead.startswith(self.fence) and not tail:
                    self.fence=""
                    self.at_start=end
                    continue
                if not self.fence and width>=3 and tail and (tail[0].isalpha() or tail.startswith(("{","."))):
                    self.fence=lead[:min(width,40)]
                    self.history.clear()
                    self.tail=self.partial=self.pending=""
            self.at_start=end
            if not self.fence and self._monitor(piece):return self.stalled
        return self.stalled

    def _monitor(self,text):
        if self.stalled or not text:return self.stalled
        for piece in text.splitlines(keepends=True):
            if len(self.partial)<=1536:
                self.partial+=piece[:1537]
            if piece.endswith(("\n","\r")):
                self.line()
                if self.stalled:return self.stalled
        # The same display can be rendered as a long single line with
        # different Markdown spacing. Preserve characters including digits.
        self.pending+=re.sub(r"\s+","",text)
        if len(self.pending)<24:return ""
        src=(self.tail+self.pending)[-6144:]
        self.tail=src
        self.pending=""
        if len(src)<112:return ""
        anchor=src[-24:]
        end=len(src)-1
        for _ in range(18):
            hit=src.rfind(anchor,max(0,len(src)-1570),end)
            if hit<0:break
            end=hit+23
            step=len(src)-hit-24
            if step<12:continue
            count=6 if step<32 else 5 if step<56 else 4 if step<128 else 3
            total=step*count
            if len(src)<total:break
            if src[-total:-step]!=src[-total+step:]:continue
            unit=src[-step:]
            raw=_KEEP.sub("",unit)
            if len(raw)<8 or len(set(raw))<5:continue
            if len(_COMMON.sub("",raw))>=9 or (
                len(re.findall('[0-9]',unit))>=8 and re.search(r'[+=×÷*/^%<>−-]',unit)):
                self.stalled="has repeated a formatted passage"
                return self.stalled
        return ""

class PatternWatch:
    """Long number/punctuation cycles can have zero alphabetic tokens.
    Require a contiguous *exact* repeated suffix, not low vocabulary alone.
    This rule runs only on ordinary text, outside code and copy requests.
    """
    __slots__=("tail","last","limit")
    def __init__(self,hidden):
        self.tail=""
        self.last=0
        self.limit=180 if hidden else 240

    def feed(self,s):
        for ch in s:
            if ch.isalpha() or ch in "\x60~|#\"'":
                self.tail=""
                self.last=0
                continue
            if ch.isspace():continue
            self.tail=(self.tail+ch)[-600:]
            self.last+=1
            if self.last<16 or len(self.tail)<self.limit:continue
            self.last=0
            t=self.tail
            for width in range(1,min(len(t)//5,80)+1):
                if t[-1]!=t[-1-width]:continue
                run=max(self.limit,5*width)
                if t[-run:-width]==t[-run+width:]:
                    return "has repeatedly emitted a number or separator pattern"
        return ""

class RepeatWatch:
    __slots__ = ("lines", "suffix", "line", "recent", "count", "in_code", "ticks", "tildes",
                 "skipping", "hidden", "tripped", "sketch", "plain", "advance", "passages", "shadow","patterns","inline")

    def __init__(self, hidden, *, plain=False):
        self.hidden = hidden
        self.lines = LineWatch(hidden) if plain else None
        self.patterns = PatternWatch(hidden) if plain else None
        self.passages = PassageWatch(hidden)
        self.shadow = PassageWatch(True) if hidden else None
        self.in_code = False
        self.inline = False
        self.ticks = 0
        self.tildes = 0
        self.plain = ""
        self.advance = 0
        self.reset()

    def reset(self):
        self.suffix = self.line = self.tripped = ""
        self.skipping = False
        self.recent = []
        self.count = 0
        self.sketch = []

    def sentence(self):
        s = _KEEP.sub("", self.line).casefold()
        self.line = ""
        if len(s) < 17 or len(_COMMON.sub("", s)) < 12:
            return
        # A repeated unresolved check is not progress. Keep changing
        # calculations and identifiers out of this shorter thought window.
        if self.hidden and 20 <= len(s) < 50 and not any(ch.isdigit() for ch in s):
            near = _grams(s)
            if len(near) >= 16 and sum(
                    len(near & _grams(old)) >= .76 * max(len(near), len(old)-3)
                    for old in self.recent[-5:] if 20 <= len(old) < 50) >= 3:
                self.tripped = "has circled back to the same short thought"
        self.recent.append(s)
        del self.recent[:-10]
        count = self.recent.count(s)
        # A few brief repeated checks can legitimately precede a tool call.
        # Longer prose needs less evidence than a short check.
        limit = (3 if len(s) >= 44 else 5) if self.hidden else (3 if len(s) >= 28 else 4)
        if count >= limit and self.recent[-(limit+1):].count(s) >= limit:
            self.tripped = "has repeated a sentence"
        # Reworded loops differ in a few suffixes, punctuation, or spacing.
        # Limit this fuzzy check to thinking, not user-facing prose.
        if self.hidden and 50 <= len(s) <= 1440:
            gram = {s[i:i+8] for i in range(len(s)-7)}
            self.sketch.append(gram)
            del self.sketch[:-6]
            if len(gram) >= 35 and sum(len(p & gram) >= .86 * max(len(p), len(gram))
                                      for p in self.sketch) >= 4:
                self.tripped = "has repeated nearly the same thought"

    def periodic(self):
        # Search for a periodic suffix, regardless of paragraph/sentence boundaries.
        t = self.suffix
        if len(t) < 52:
            return
        anchor = t[-14:]
        end = len(t) - 1
        for _ in range(12):
            k = t.rfind(anchor, max(0,len(t)-1550), end)
            if k < 0:
                break
            end = k + 13
            p = len(t) - k - 14
            n = max(52, p * (10 if p<6 else 7 if p<20 else 5 if p<44 else 3 if self.hidden else 4))
            if n > len(t):
                break
            if t[-n:-p] == t[-n+p:] and len(_COMMON.sub("", t[-n:])) >= n // 2:
                self.tripped = "has repeated the same phrase"
                break

    def diversity(self, part):
        # A repeated line can include punctuation such as an equality sign
        # or a markdown bullet. Measure extended low-diversity runs separately
        # from the shorter strict exact check. Fences and structured data are
        # excluded by the enclosing state machine.
        if "|" in part or "\x60" in part:
            self.plain = ""
            self.advance = 0
            return
        x = _KEEP.sub("",part).casefold()
        self.plain = (self.plain + x)[-880:]
        self.advance += len(x)
        if self.advance < 24 or len(self.plain) < 120:
            return
        self.advance = 0
        t = self.plain
        short = t[-192:]
        if len(_COMMON.sub("", short)) >= .72*len(short):
            # Formatting such as a bullet or equation may have disabled the
            # plain sentence comparison. A long exact suffix still stands out.
            anchor = short[-16:]
            matched = short.rfind(anchor,0,-1)
            if matched>=0:
                period = len(short)-16-matched
                need = max(96,period*(8 if period<18 else 5 if period<34 else 4))
                if period>0 and need<=len(short) and short[-need:-period]==short[-need+period:]:
                    self.tripped = "has repeated a formatted phrase"
                    return
        if len(t)<368 or len(_COMMON.sub("", t)) < len(t)*.62:
            return
        grams = {t[j:j+16] for j in range(len(t)-15)}
        if len(grams) <= .21 * (len(t)-15):
            self.tripped = "has made no progress across repeated passages"

    def text(self, part):
        if self.tripped:
            return
        if self.patterns:
            eligible=part
            if self.inline and "\n" in part:
                self.inline=False
                eligible=part.split("\n",1)[-1]
            if not self.inline:self.tripped=self.patterns.feed(eligible)
            if self.tripped:return
        self.tripped = self.passages.add(part)
        if self.tripped:
            return
        self.diversity(part)
        if self.tripped:
            return
        for bit in part.splitlines(keepends=True):
            if not self.skipping and _CODE.search(bit):
                self.reset()
                self.skipping = True
            if self.skipping:
                if bit.endswith(("\n", "\r")):
                    self.skipping = False
                continue
            p = 0
            for delim in _BOUNDS.finditer(bit):
                self.line = (self.line + bit[p:delim.start()])[-1536:]
                self.sentence()
                p = delim.end()
            self.line = (self.line + bit[p:])[-1536:]
            u = _KEEP.sub("", bit).casefold()
            self.suffix = (self.suffix + u)[-6200:]
            self.count += len(u)
            if self.suffix.endswith("ui" * 6):
                self.tripped = "has repeated UI"
            if self.count >= 12:
                self.count %= 12
                self.periodic()

    def feed(self, s):
        if self.tripped or not s:
            return self.tripped
        if self.lines:
            self.tripped=self.lines.feed(s)
            if self.tripped:return self.tripped
        if self.hidden:
            # A long internal code fence can also trap the calculation.
            # Keep short examples and all visible code outside this test.
            self.tripped = self.shadow.add(s,minimum=2560)
            if self.tripped:
                return self.tripped
        if "\x60" not in s and "~" not in s and not self.ticks and not self.tildes:
            if not self.in_code:
                self.text(s)
            return self.tripped
        for bit in re.findall(r"\x60+|~+|[^~\x60]+", s):
            if self.tripped:
                break
            if bit.startswith("\x60"):
                self.ticks += len(bit)
                continue
            if bit.startswith("~"):
                self.tildes += len(bit)
                continue
            if self.tildes:
                if self.patterns:self.patterns=PatternWatch(self.hidden)
                if self.tildes>=3:
                    self.reset()
                    self.plain = ""
                    self.advance = 0
                    self.in_code = not self.in_code
                self.tildes = 0
            if self.ticks:
                if self.patterns:self.patterns=PatternWatch(self.hidden)
                self.reset()
                self.plain = ""
                self.advance = 0
                if self.ticks >= 3:
                    self.in_code = not self.in_code
                    self.inline=False
                else:
                    self.skipping = True
                    if not self.in_code:self.inline=not self.inline
                self.ticks = 0
            if not self.in_code:
                self.text(bit)
        return self.tripped


# Per-request only. Buffer suspicious spans, never rewind a published delta.
_FOREIGN_RUN = re.compile(r"[ぁ-ヿ㐀-鿿А-Яа-я\U0001f300-\U0001faff]")
_EMOJI = re.compile(r"[\U0001f300-\U0001faff]")
_ENGLISH = re.compile(r"\b(?:the|is|are|that|this|and|to|of|for|with|you|we|should|can|will|in|it|be|as|on)\b",re.I)
_WORD = re.compile(r"[A-Za-z]{2,}")
_UNSAFE = re.compile(r"[\d\x60{}[\]<>|=\\/@#]|://|^\s*[-+*]\s")
_RECUR = re.compile(r"([^\s.,!?:;~\-\u2500-\u257f]{1,10}?)(?:[ \t]*\1){3,}\s*$")
_BOUND = re.compile(r"[.!?。！？\n]")
_QUOTED = re.compile(r'["“”「」『』‘’]')
_START = re.compile(r"[a-zA-Zぁ-ヿ㐀-鿿А-Яа-я\U0001f300-\U0001faff]")


def _grams(s):
    return {s[i:i+4] for i in range(len(s)-3)}


class DraftGuard:
    def __init__(self, korean):
        self.korean = korean
        self.sentences = []
        self.line = self.pending = self.bad = self.reason = ""
        self.skip = self.quoted = False

    def release(self):
        value, self.pending = self.pending, ""
        return value

    def literal(self):
        self.line = ""
        self.skip = True
        return self.release()

    def _similar(self, s):
        if len(s) < 22 or len(s) > 384 or _UNSAFE.search(s):
            return False
        flat = _KEEP.sub("", s).casefold()
        if len(flat) < 18:
            return False
        grams = _grams(flat)
        matches = sum(flat == old or (len(grams) >= 22 and
                      len(grams & prev) >= .78 * max(len(grams),len(prev)))
                      for old, prev in self.sentences)
        self.sentences.append((flat, grams))
        del self.sentences[:-5]
        return matches >= 2

    def feed(self, text):
        if self.reason:
            return ""
        if _QUOTED.search(text):
            for mark in _QUOTED.findall(text):
                self.quoted = not self.quoted if mark == '"' else mark in "“「『‘"
            self.skip = True
        if self.quoted or _UNSAFE.search(text) or (not self.line.strip() and text.strip() in ("*", "+", "-")):
            self.skip = True
        self.line = (self.line + text)[-448:]
        edge = _BOUND.search(text)
        if self.skip:
            if edge and not self.quoted:
                self.line, self.skip = "", False
            return self.release() + text
        self.pending += text
        line = self.line
        # Only compare complete sentences. Distinct numbers, tables, code
        # and labelled list items are not evidence of a redundant answer.
        if edge and self._similar(line) and self.pending == line:
            self.reason = "similar"
        elif len(line) >= 4 and (match := _RECUR.search(line[-68:])):
            if len(match[0].strip()) >= 8 and any(ch.isalnum() for ch in match[1]):
                self.reason = "cycle"
        candidate = self.pending
        if self.korean and _START.search(candidate):
            foreign = _FOREIGN_RUN.findall(candidate)
            if (len(_EMOJI.findall(candidate)) >= 3 or len(foreign) >= 8
                    or (len(foreign) >= 5 and re.search(r"[。！？]", candidate))):
                self.reason = "language"
            elif len(candidate) >= 34 and len(_WORD.findall(candidate)) >= 8 and len(_ENGLISH.findall(candidate)) >= 3:
                self.reason = "language"
        if self.reason:
            self.bad = self.release()
            return ""
        if edge:
            self.line = ""
            return self.release()
        if len(candidate) >= 256:
            return self.release()
        if len(self.sentences) >= 2:
            prefix = _KEEP.sub("",line[:24]).casefold()[:8]
            if sum(old.startswith(prefix) for old, _ in self.sentences) >= 2:
                return ""
        if self.korean and _START.search(candidate):
            if not re.search(r"[가-힣]{2}",candidate) and len(candidate) < 112:
                return ""
            if _START.search(text) and not re.search(r"[가-힣]",text):
                self.pending = text
                return candidate[:-len(text)]
        if len(line) >= 4 and re.search(r"([^\s]{1,8}?)(?:[ \t]*\1){1,}\s*$",line[-32:]):
            return ""
        return self.release()

    def foreign_candidate(self, text):
        # The older appendix detector can withhold a short foreign sentence
        # until EOS. Inspect that pending span without consuming it twice.
        if (len(text) < 8 or len(text) > 144 or self.quoted or _QUOTED.search(text)
                or _UNSAFE.search(text) or re.search(r"[가-힣]", text)):
            return False
        return (len(_FOREIGN_RUN.findall(text)) >= 8 or
                (len(_WORD.findall(text)) >= 8 and len(_ENGLISH.findall(text)) >= 3))

    def correction(self, tokenizer, seg, buf):
        from serve.models.deepseek41 import enc
        # Find the exact token boundary before the withheld span, including
        # parser lookahead. A partial UTF-8 token is never replayed.
        tail = self.bad + buf
        if not tail or len(tail) > 512:
            return None
        size = min(len(seg), len(tail)*4 + 4)
        ids = seg[-size:]
        decoded = tokenizer.decode(ids)
        if not decoded.endswith(tail):
            return None
        good = decoded[:-len(tail)]
        for cut in range(size - 1, -1, -1):
            part = tokenizer.decode(ids[:cut]) if cut else ''
            if len(part) > len(good) or part.endswith("\ufffd"):
                continue
            if not good.startswith(part):
                return None
            keep = seg[:len(seg)-size+cut]
            if len(part) < len(good):
                keep += tokenizer.encode(good[len(part):],parse_special=False)
            break
        else:
            return None
        if self.korean:
            note = ("앞의 답변을 반복하지 말고 이어서 새로운 내용만 자연스러운 한국어로 작성한다. "
                    "불필요한 외국어와 이모지를 피하고 이미 충분히 답했으면 끝낸다.")
        else:
            note = "Continue the answer without restating earlier text. If complete, end now."
        marker = enc.eos_token + enc.SYSTEM_SP_TOKEN + note + enc.ASSISTANT_SP_TOKEN + enc.thinking_end_token
        return keep, tokenizer.encode(marker,parse_special=True)
