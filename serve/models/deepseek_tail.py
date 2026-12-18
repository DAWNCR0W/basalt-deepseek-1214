"""Streaming evidence of a new, unrequested draft after a completed Korean paragraph.

Only used for ordinary Korean writing. Quoted examples, code, literal copies,
foreign-language requests, tool arguments and structured output bypass it.
Do not alter a sentence already emitted. Hold at most a few words of a
possible appendix. An ambiguous language switch is reported as incomplete.
"""
from __future__ import annotations
import re

_HANGUL = re.compile("[가-힣]")
_EAST = re.compile("[ぁ-ヿ㐀-鿿Ѐ-ԯ]")
_LATIN = re.compile("[A-Za-z]+")
_PART = re.compile(r"\b(?:the|we|user|I|for|of|that|should|or|with|it|is|a|from|will|need|and|in|to|an|this|have|be|you|as|if|are|but|would|can|then|let|now|was|their|our|no|not)\b",re.I)
_PRIVATE = re.compile(r"(?:we (?:need to|must now|should now|have to)|I (?:need to|should now|must now)|the user (?:wants|is asking|asked|has requested|asks)|let.s (?:think|analyze|review)|now (?:check|we (?:need|should|can))|(?:用户(?:想要|要求)|使用者(?:要求|想要)))\b",re.I)
_END = re.compile(r"[가-힣][.!?](?:\*{1,2})?$")
_META_BEGIN = re.compile(r"^\s*(?:\*{0,2}(?:(?:간단히\s*)?(?:수치|사실|조건|요청|요구사항|요점|분량|핵심|계산|계산식|제약|검토|확인)(?:\s*(?:확인|사항|정리|결과|검산|및 조건))?[\s:：\-\*]|사용자(?:가|는|의 요청)|요청(?:은|한 것은))|We (?:need|should|can)|The user |I (?:should|must|need)|Let.s (?:think|analyze)|Now (?:I |we |check )|用户(?:需要|想要|要求)|先确认)",re.I)
_FORMAT = re.compile(r"(?:\d[\d,]*\s*(?:글)?자(?:\s|로|를|에|이|안|내|[.,])|문단|글자 수|분량|본문만|이모지|높임말|한국어로|paragraphs?|characters|Korean|段落)",re.I)
_INTENT = re.compile(r"(?:요청[은이]|요청한 (?:형식|내용)|요구사항|요구 조건|작성해야|작성하(?:자|면)|쓰면 된다|지시[는를]|도구는|출력해야|user |I (?:should|must|need)|We (?:should|need)|用户)",re.I)
_BLANK = re.compile(r"\r?\n[ \t]*\r?\n(?:[ \t]*\r?\n)*")

def editorial_prefix(text):
    """A bounded opening check for an unmarked task checklist followed by a fresh answer.

    Return None while undecided. Do not trim a normal status update,
    a numeric summary, a quotation, or a standalone answer.
    """
    if not _META_BEGIN.match(text):
        return 0
    split = _BLANK.search(text,0,850)
    if split is None:
        return None if len(text)<380 else 0
    head,body=text[:split.start()],text[split.end():]
    if not (_FORMAT.search(head) and _INTENT.search(head)):
        return 0
    if len(body)<42:
        return None
    return split.end() if len(_HANGUL.findall(body[:120]))>=13 else 0

_META_WORD = re.compile(r"\b(?:the user|writing the|task|prompt|our answer|my answer|your answer|the answer|we need|I need|we should|I should|I must|we must|Korean|paragraphs?|characters?|requested|word count|deliverable|need to|rewrite|draft|final response)\b", re.I)
_TRAIL = re.compile(r"^[\s\-*#>:()\u2014\u2013]*")
_CODE_LEAD = re.compile(r"^(?:https?://|ftp://|[A-Za-z]:[\\/]|(?:[A-Za-z_]\w*\.){2}|(?:curl|python|npm|(?:git|pip|dotnet) |const |function |import |class |CREATE |SELECT |UPDATE |GET |POST |def |return |New-|Get-|Set-|Invoke-))",re.I)
_EDIT = re.compile(r"^(?:analysis|reasoning|planning|thinking|notes?|let.s|we need|we should|we must|we can now|we have to|I need|I should|I must|the user|user (?:asks|wants|requested)|first (?:we|I)|now (?:we|I|check|review)|wait[,.]|okay[,.]|based on the (?:user|prompt)|check (?:the )?(?:length|count))\b",re.I)

def late_switch(value,expect_end):
    """Only after a Korean sentence, never across a fence or inside JSON.
    None means release; empty string asks for one more fragment.
    A stop without strong evidence of a second draft is incomplete.
    """
    if len(value)>200 or any(c in value for c in "\x60~{}[]|\\@=<>"):return None
    line=_TRAIL.sub("",value,count=1)
    if _CODE_LEAD.match(line) or '://' in line or line.startswith(('"','“',"'",'「')):return None
    if not line:return "" if len(value)<=12 else None
    if _HANGUL.search(line):return None
    n=len(_LATIN.findall(line))
    if n<5 and len(line)<32:return ""
    east=len(_EAST.findall(line))
    if east>=30:return "language_switch"
    if _PRIVATE.match(line) and (n>=6 or east>=14):return "analysis_after_answer"
    if n<8:return ""
    hints=len(_META_WORD.findall(line))
    if (expect_end and hints>=2 and n>=8) or (hints and _EDIT.match(line)):
        return "analysis_after_answer"
    if (n>=12 and len(_PART.findall(line))>=3) or (n>=22 and len(_PART.findall(line))>=2):
        return "language_switch"
    return ""

class Appendix:
    def __init__(self,goal,early=False,broad=False,technical=False,guard=False,parts=0):
        self.technical=technical
        self.guard=guard
        self.parts=parts
        self.inspect=""
        self.memo=self.recall=self.quoted=self.previous=""
        self.column=0
        self.last=self.echo=self.line=""
        self.letters=self.gaps=self.filled=0
        self.digits=0
        self.after_equation=False
        self.broad=broad
        self.early=early
        self.n = self.k = 0
        self.minimum = max(720,int(goal*.80)) if goal else 950
        if early:
            self.minimum=max(500,int(goal*.55)) if goal else 680
        self.goal = goal
        self.candidate = ""
        self.tail = ""
        self.at_end = False
        self.outcome = ""
        self.linebreak = False
        self.seen_break = False
        self.backtick = 0
        self.tilde = 0
        self.start = ""
        self.restart = ""
        self.matching = False
        self.code = self.inline = False

    def _count(self,c):
        if self.guard:
            if c=='\n':
                self.column=0
                self.quoted=""
            else:
                self.column=min(self.column+1,9999)
            if self.quoted:
                if c==self.quoted:self.quoted=""
            elif c in '\"“‘「' or (c=="'" and not self.previous.isalnum()):
                self.quoted={'“':'”','‘':'’','「':'」'}.get(c,c)
            self.previous=c
            if self.code or self.inline or self.quoted or c in "\x60~{}|[]=<>\\\"":
                if self.memo and self.memo[-1]!="\0":self.memo+="\0"
            elif not c.isspace() and c not in "*#":
                self.memo+=c
                if len(self.memo)>6144:self.memo=self.memo[-4608:]
            if c=='\n':
                self.gaps+=1
                if self.gaps==2:
                    if self.letters>=26:self.filled+=1
                    self.letters=0
            elif not c.isspace():
                self.gaps=0
                if _HANGUL.fullmatch(c):self.letters+=1
            if self.inline or self.code or c in "\x60~{}|[]=<>“”\"\\:":
                self.line=self.last=self.echo=""
            elif c in ".!?":
                value=self.line.strip()+c
                self.echo=value if (value==self.last and 35<=len(value)<=340 and
                      len(_HANGUL.findall(value))>=26) else ""
                self.line=""
                self.last=value
            elif c=='\n' and self.line.strip():
                self.echo=self.last=self.line=""
            elif not self.echo or not c.isspace() or self.line:
                if not c.isspace():self.echo=""
                self.line=(self.line+c)[-341:]
        if len(self.start)<124 and c.isalnum():
            self.start+=c
        self.n += 1
        if self.technical and c.isdecimal():self.digits+=1
        self.k += bool(_HANGUL.fullmatch(c))
        if c.isspace():
            if c=='\n':
                self.linebreak = True
                self.inline = False
        else:
            self.tail = (self.tail+c)[-8:]
            self.at_end = c in ".!?*" and bool(_END.search(self.tail))
            self.linebreak = False

    def _update(self,c):
        if c=="\x60":
            self.backtick += 1
        elif self.backtick:
            if self.backtick>=3:
                self.code = not self.code
                self.inline=False
            elif not self.code:
                self.inline = not self.inline
            self.backtick = 0
        if c=="~":
            self.tilde+=1
        elif self.tilde:
            if self.tilde>=3:
                self.code=not self.code
            self.tilde=0
        self._count(c)

    def release(self):
        s,self.candidate=self.candidate,""
        self.matching=self.after_equation=False
        self.inspect=""
        self.recall=""
        self.restart=""
        for c in s:self._update(c)
        return s

    def trial(self, s):
        if not s or self.outcome:
            return ""
        if not self.guard and self.n + len(s) < (105 if self.technical else self.minimum):
            for c in s:self._update(c)
            return s
        out=[]
        for c in s:
            if not self.candidate:
                if self.guard and not self.code and not self.inline and not self.backtick and not self.tilde and not self.quoted:
                    # Preserve two completed sentences verbatim. Confirm the
                    # entire third sentence before stopping a visible stall.
                    # Different numbers or a single changed suffix release it.
                    if self.echo and self.n>=100 and c==self.echo[0]:
                        self.inspect="echo"
                        self.candidate=c
                        continue
                    # Detect the restart of a *middle* paragraph, not just
                    # a full answer starting on the first line. Check all
                    # digits and punctuation. Never compare across a literal.
                    if ((self.at_end or self.linebreak) and self.n>=215 and self.k>=125
                            and _HANGUL.fullmatch(c) and c in self.memo and not self.start.startswith(c)):
                        self.inspect="recall"
                        self.recall=self.candidate=c
                        continue
                    # A bullet, list index, or display equation can come before
                    # the first word of an editorial aside. Require an actual
                    # clause and a meaningful amount of prior Korean context.
                    if (self.broad and _LATIN.fullmatch(c) and self.column<=72 and
                            (self.previous.isspace() or self.previous in ":-*#.·•—") and
                            ((self.technical and self.n>=108 and self.k>=9 and self.digits>=12)
                             or (self.n>=self.minimum and self.k>=310 and self.k>.47*self.n))):
                        self.after_equation=self.technical
                        self.candidate=c
                        continue
                    # When a requested multi-paragraph article has already
                    # ended, some outputs start checking the request in a
                    # second language. Require editing evidence, not length.
                    if (self.parts and self.filled>=self.parts and self.gaps>=2 and
                            self.goal and self.n>=max(500,.43*self.goal) and
                            self.at_end and self.k>=285 and self.k>.44*self.n and
                            (c.isalpha() or c.isdigit() or c in "#*:-—(·•")):
                        self.inspect="note"
                        self.candidate=c
                        continue
                if (self.technical and not self.code and not self.inline and not self.backtick and not self.tilde
                    and self.n>=105 and self.k>=9 and self.digits>=12
                    and (self.at_end or self.linebreak) and (_LATIN.fullmatch(c) or _EAST.fullmatch(c) or c in "*#(-–—:")):
                    # A formula-filled answer can have few Hangul characters.
                    # Require strong evidence of new English drafting notes.
                    self.candidate=c
                    self.seen_break=self.linebreak
                    self.after_equation=True
                    continue
                if (self.broad and not self.code and not self.inline and not self.backtick and not self.tilde
                    and self.n>=self.minimum and (self.at_end or self.linebreak) and self.k>=310
                    and self.k>.47*self.n and (_LATIN.fullmatch(c) or _EAST.fullmatch(c) or c in "*#(-–—:")):
                    # E.g. enumerated editorial text, or a second draft after a rule line.
                    self.candidate=c
                    self.seen_break=self.linebreak
                    continue
                # Some turns start over at the very first line. Require an
                # exact match of 124 letters/digits across sentence breaks,
                # after an already substantive answer, before ending it.
                if (not self.code and not self.inline and not self.backtick and not self.tilde
                    and self.n>=self.minimum and (self.at_end or (self.early and self.linebreak)) and self.k>=(310 if self.early else 420)
                    and self.k>.47*self.n and len(self.start)==124
                    and (c==self.start[0] or c in "*#-(")):
                    self.candidate=c
                    self.matching=True
                    self.restart=c if c.isalnum() else ""
                    continue
                if (not self.code and not self.inline and not self.backtick and not self.tilde
                    and self.n>=self.minimum and (self.at_end or (self.early and self.linebreak)) and self.k>=(310 if self.early else 420)
                    and self.k>.47*self.n and (_LATIN.fullmatch(c) or _EAST.fullmatch(c))):
                    self.candidate=c
                    self.seen_break=self.linebreak
                    continue
                self._update(c)
                out.append(c)
                continue
            value = self.candidate+c
            self.candidate = value
            if self.inspect=="recall":
                if len(value)>360 or c in '\x60~{}|[]=<>“”「」"\\':
                    out.append(self.release())
                    continue
                if c.isspace() or c in "*#":continue
                self.recall+=c
                same=self.recall
                if same not in self.memo:
                    out.append(self.release())
                elif c in ".!?" and self.memo.endswith(same) and len(same)<120:
                    # The existing single-sentence detector owns these.
                    out.append(self.release())
                elif len(same)>=124 and (len(same)>=176 or len(re.findall("[.!?]",same))>=2) and len(_HANGUL.findall(same))>=91:
                    self.candidate=self.recall=""
                    self.outcome="repeat_guard"
                    break
                continue
            if self.inspect=="echo":
                if not self.echo.startswith(value):out.append(self.release())
                elif self.echo==value:
                    self.candidate=""
                    self.outcome="repeat_guard"
                    break
                continue
            if self.inspect=="note":
                if (len(value)>210 or c in "\x60~{}[]|\\@=<>" or "://" in value or
                        _CODE_LEAD.match(_TRAIL.sub("",value,count=1))):
                    out.append(self.release())
                    continue
                if (len(value)>=124 and self.start and "".join(x for x in value if x.isalnum()).startswith(self.start)):
                    self.candidate=""
                    self.outcome="repeated_answer"
                    break
                kind=late_switch(value,True)
                if not kind and len(value)>=21 and len(value)%4==1:
                    english=_LATIN.findall(value)
                    if (_FORMAT.search(value) and _INTENT.search(value) and
                            (_META_BEGIN.match(value) or _PRIVATE.search(value) or len(english)>=5)):
                        kind="analysis_after_answer"
                    elif _PRIVATE.search(value) and len(english)>=7 and _META_WORD.search(value):
                        kind="analysis_after_answer"
                if kind:
                    self.candidate=""
                    self.outcome=kind
                    break
                if "\n\n" in value and len(value)>140:out.append(self.release())
                continue
            if self.matching:
                if c.isalnum():
                    self.restart+=c
                if len(value)>250 or c in "\x60~" or not self.start.startswith(self.restart):
                    out.append(self.release())
                elif self.restart==self.start:
                    self.outcome="repeated_answer"
                    self.candidate=self.restart=""
                    self.matching=False
                    break
                continue
            if self.broad:
                # If this was only a Markdown prefix and it leads into a
                # repetition of the answer, keep the independent restart check.
                if _HANGUL.fullmatch(c) and len(self.start)==124 and c==self.start[0] and not _TRAIL.sub("",value[:-1],count=1):
                    self.matching=True
                    self.restart=c
                    continue
                kind=late_switch(value,self.after_equation or self.n>=max(790,self.goal*.73))
                if self.after_equation and kind=="language_switch" and not _META_WORD.search(value):
                    kind=None
                if kind is None:
                    out.append(self.release())
                elif kind:
                    self.candidate=""
                    self.outcome=kind
                    break
                continue
            if _HANGUL.fullmatch(c) or c in "=\x60~{}[]|<>\\@:/_#\"'“”" or len(value)>145:
                out.append(self.release())
                continue
            if len(value)<14 or (not c.isspace() and c not in ".?!。，" and len(value)%16):
                continue
            count = len(_LATIN.findall(value))
            foreign = len(_EAST.findall(value))
            transition = _PRIVATE.match(value)
            if transition and (count>=6 or foreign>=14):
                self.outcome="analysis_after_answer"
            elif (self.seen_break or self.goal) and ((count>=(11 if self.early else 15) and len(_PART.findall(value))>=(3 if self.early else 5))
                    or foreign>=30):
                self.outcome="language_switch"
            if self.outcome:
                self.candidate=""
                break
        return "".join(out)
