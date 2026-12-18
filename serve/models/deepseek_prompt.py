"""Preserve explicit language choices, literal source and tool protocols."""
from __future__ import annotations
import os
import re

_K = re.compile("[가-힣]")
_EAST = re.compile("[ぁ-ヿ㐀-鿿]")
_PUNCT = re.compile(r"(?:^|\n)(?:#\s*)?(?:My request|User request|요청 사항|사용자 요청)\s*:?",re.I)
_FOREIGN = re.compile(r"(?:일본어|영어|독일어|러시아어|아랍어|프랑스어|스페인어|중국어|이탈리아어|히라가나|영문|한문|라틴어|한자|다국어|번역|이모지|이모티콘|emoji|translate|in (?:English|Chinese|Japanese|Russian|French|German|Spanish))",re.I)
_QUOTE = re.compile(r"(?s)(?:~~~.*?~~~|\x60\x60\x60.*?\x60\x60\x60)")
_KO_STYLE = ("별도 요청이 없으면 설명과 결론은 자연스러운 한국어로 작성한다. "
             "불필요하게 다른 언어나 이모지를 끼워 넣지 않는다. 요청한 언어와 형식, 인용문, 코드, "
             "식별자, 명령, 고유명사와 번역은 원래대로 보존한다.")
_TOOL_STYLE = ("Use only the listed tools. Send a single tool-call block, then end the turn and wait for real results. "
               "Never simulate a tool result or write the next turn. Keep user-visible updates concise and separate from private reasoning.")

def latest(messages, *, raw=False):
    for row in reversed(messages):
        if row.get("role") != "user":
            continue
        s = row.get("content") or row.get("content_blocks") or ""
        if isinstance(s,list):
            s = "\n".join(x.get("text") or "" for x in s if isinstance(x,dict) and x.get("type") in ("text","input_text"))
        if not isinstance(s,str) or not s.strip():
            continue
        s = s[-4096:].strip()
        if s.startswith(("<environment_context>", "<turn_aborted>")) and len(s) < 1600:
            continue
        current = _PUNCT.split(s)[-1]
        return (current if raw else _QUOTE.sub("", current)).strip()
    return ""

def korean(s):
    tail = s[-750:]
    count = len(_K.findall(tail))
    return count >= 2 and (bool(_K.search(tail[-96:])) or count >= 10 and count > len(_EAST.findall(tail)))

_QUOTING = re.compile(r"(?:원문|그대로|따옴표|번역|인용|복사|옮겨|나열|일어로|외국어|다른 언어|각 언어|문자열|유니코드|문자 코드|발음|표기|고유명사|한중일|중문|일문|한자|(?:JSON|CSV|TSV|YAML|XML|UNICODE|emoji|verbatim|preserve|translations?|quoted?|literal|exactly|transcribe)\b|[\u0400-\u052f\u3040-\u30ff\u3400-\u9fff\U0001f000-\U0001faff])", re.I)
# Exclude explicit language requests and literal/structured payloads. A user
# describing unwanted mixed languages has not requested a mixed answer.
_AVOID = re.compile(r"(?:한국어로만|한글로만|섞(?:지|이|여|였)|(?:쓰|사용하|넣|붙이|혼용하)지\s*(?:말|마)|빼고|제외해|혼용하지|금지)")
_MIX_REQUEST = re.compile(r"(?:섞어서|섞어\s*(?:써|쓰|주|줘|달|봐|보|적|서|서술|표|설명|완성|출력|만들|작성|답)|섞어[.!?]?\s*$|섞은\s*(?:글|문장|표현|예시|문구)|혼용해|번갈아|번갈아서|병기|[두세네]\s*언어(?:로|를)|\b(?:bilingual|multilingual|mixed language)\b)",re.I)
_EXPLICIT = re.compile(r"(?:번역|인용|원문|따옴표|외국어로|다른 언어로|(?:일본어|영어|중국어|영문|중문|일문|불어|스페인어|프랑스어|독일어|러시아어|태국어|한자|이모지)(?:로|[을를] 넣|[을를] 포함|[을를] 써|도 |[을를] 추가)|[ぁ-ヿ㐀-鿿\U0001f000-\U0001faff]|translate|in (?:English|Chinese|Japanese))",re.I)
PROSE_KEY = "_local_prose_hint"
_GOAL = re.compile(r"(?<![\d,.~-])([1-9]\d{2,4}|[1-9]\d?,\d{3})\s*(?:글)?자\s*(?:안팎|정도|분량|내외|전후|가량|남짓|쯤|이내|미만)")
_SKIP_GOAL = re.compile(r"(?:최소|이상|각각|하나당|문단당|각\s*(?:항목|단락|부분|문단|절|장)|넘게|넘도록|정확히|제외|공백\s*없이|[~–\-]\s*\d|부터\s*\d|\d\s*자\s*에서|코드|프로그램|명령어|함수|각주|번역|리터럴)")

_MULTI_LENGTH = re.compile(r"(?:하나당|문단당|단락당|각\s*(?:항목|단락|부분|문단|절|장|편|각)[^.!?\n]{0,24}\d{2,}\s*자|공백(?:\s*문자)?\s*(?:제외|없이)|두\s*버전|[조건편부]씩|(?:글)?자\s*(?:씩|정도씩|내외씩)|(?:이상|최소|최대|정확히)\s*\d+\s*(?:글)?자)")
_GOAL_SENTENCE = re.compile(r"[.!?。！？](?=\s|$)|[\n\r]+")
def _restricted(msg, match):
    # Reject a range or per-item goal. Do not treat an unrelated ticket
    # identifier, a fact to reproduce exactly or the subject of the
    # preceding paragraph as a length restriction on the whole response.
    if not _SKIP_GOAL.search(msg):
        return bool(_MULTI_LENGTH.search(msg))
    if _MULTI_LENGTH.search(msg):
        return True
    if re.search(r"(?:각주|번역|리터럴|코드|프로그램|명령어|함수)",msg):
        return True
    clause=_GOAL_SENTENCE.split(msg[:match.start()])[-1]+match[0]+_GOAL_SENTENCE.split(msg[match.end():])[0]
    return bool(_SKIP_GOAL.search(clause))

_BLOCKS = re.compile(r"(?<![\d가-힣])([1-9]\d?|두|세|네|다섯|여섯|일곱|여덟|아홉|열)\s*(?:개(?:의)?\s*)?(?:문단|단락)")
_KNUM = dict(zip("두 세 네 다섯 여섯 일곱 여덟 아홉 열".split(),range(2,11)))
def requested_blocks(msg):
    numbers=list(_BLOCKS.finditer(msg))
    if len(numbers)!=1 or _restricted(msg,numbers[0]):
        return 0
    token=numbers[0][1]
    n = int(token) if token.isdigit() else _KNUM.get(token,0)
    return n if 2<=n<=40 else 0

def requested_length(msg):
    """Only an unambiguous whole-answer approximate character request."""
    found = list(_GOAL.finditer(msg))
    if len(found) != 1 or _restricted(msg,found[0]) or len(re.findall(r"\d\s*(?:글)?자",msg)) > 1:
        return 0
    n = int(found[0][1].replace(",",""))
    return n if 350 <= n <= 60000 else 0

_PROGRAM = re.compile(r"(?:코드(?:[를로가은는]|\s*(?:작성|생성|예시|블록|만|수정))|(?:프로그램|함수|정규식|명령어|쿼리|스크립트)(?:[를을]|\s*(?:예시|구현|작성|수정))|구현해|소스\s*코드|샘플\s*코드|(?:\bprint\s*\(|\b(?:def|function|class)\s+\w+\s*[(:{]|\bSELECT\s+[^\r\n]*?\s+FROM\b)|(?:python|javascript|tsx?|typescript|rust|c\+\+|bash|powershell|sql|파이썬|자바스크립트|셸|쉘)(?:으로|로|\s*(?:예제|코드|함수|문법|문장|파일)))",re.I)
_NO_PROGRAM = re.compile(r"(?:코드\s*(?:없이|금지|말고|생략|붙이지|쓰지|제외)|코드(?:는|를)\s*(?:빼|쓰지|생략|제외|넣지))")
_PATTERN_OUTPUT = re.compile(r"(?:[0-9]\s*(?:\^|의|\*\*)\s*\d{3,}|(?<!\d)[0-9](?:(?:이|을|를|가)\s*|\s+)\d{2,}\s*(?:회|개|번|자리)|\d{2,}\s*개의\s*[0-9]|소수\s*(?:전개|표기)|순환소수|수열을\s*(?:나열|출력)|(?:숫자|수치)\s*패턴|아스키\s*(?:아트|그림)|구분선[을를]?\s*(?:그|그려|만들|출력)|(?:소수점|유효숫자)\s*(?:아래|이하|밑|뒤)?\s*\d{3,}\s*자리|\d{3,}\s*자리(?:의|까지|로|를)?\s*(?:숫자|정수|소수|출력|표시|반복))")
def programming(msg):
    return bool(_PROGRAM.search(_NO_PROGRAM.sub("",msg)))

# A photo or a source file left intact is a state, not verbatim output.
_KEEP_OBJECT = re.compile(r"(?:원본|원본\s*(?:사진|파일)|데이터|기본값|파일\s*구조|기본\s*설정)(?:은|는|을|를)?\s*그대로\s*(?:두고|둔\s*채|놓고|남기고|유지하고|보관하고)")
# Distinguish a quoted message displayed by a machine from text that should
# be reproduced. This affects policy classification only. The whole input
# and all quoted examples pass through to the encoder unchanged.
_SAMPLE = re.compile(r"""(?:“[^”\n]{1,350}”|「[^」\n]{1,350}」|‘[^’\n]{1,350}’|"[^"\n]{1,350}"|'[^'\n]{1,350}')\s*(?:이?라고|으?로|이?라는|이?라며)\s*(?:표시|뜨|나오|나와|보이|출력되|적혀|나타나|기록되)""")
_KOREAN_ANSWER = re.compile(
    r"(?:한국어|한글)(?:로만|로|만)\s*(?:답|설명|정리|요약|작성|알려|출력|보고|해\s*줘|써|말|진행|부탁|[.!?]|$)"
    r"|(?:영어|일본어|중국어|다국어|외국어|이모지)[^.!?\n]{0,32}(?:섞지|쓰지|넣지|혼용하지|제외|빼\s*줘)")
_KEEP_LANGUAGE = re.compile(
    r"번역|병기|인용|그대로\s*(?:복사|출력|써)|원문\s*(?:유지|보존)|"
    r"(?:일본어|영어|중국어|외국어)로\s*(?:답|작성|출력|설명|정리)|translate|verbatim|exactly", re.I)


_FOLLOW = re.compile(r"(?:ok(?:ay)?|yes|go(?: ahead)?|continue|next|ㅇㅇ|ㄱㄱ|네|응|계속|진행)[.!\s]*",re.I)
_LOG = re.compile(r"(?im)^(?:traceback |error[: ]|exception[: ]|at \S+\(|\[\d{2}[:\-]|[A-Z]:\\|PS [A-Z]:|\s*File \"|\s*\x60{3})")


def language_message(rows):
    """Use a previous preference only for neutral confirmations or pasted logs."""
    msg = latest(rows)
    if _KEEP_LANGUAGE.search(msg) or _MIX_REQUEST.search(msg) or _FOREIGN.search(msg):
        return msg
    if msg and not _FOLLOW.fullmatch(msg.strip()) and not _LOG.search(msg) and len(msg)<3900:
        return msg
    seen = 0
    for row in reversed(rows):
        if row.get("role") != "user":
            continue
        raw = row.get("content")
        if not isinstance(raw, str):
            raw = latest([row],raw=True)
        if not raw or raw.startswith(("<environment_context>", "<turn_aborted>")):
            continue
        seen += 1
        head = raw[:1200].strip()
        if seen == 1:
            if _KEEP_LANGUAGE.search(head) or _FOREIGN.search(head):
                return msg
            if korean(head) and not _FOLLOW.fullmatch(head) and (not msg or _LOG.search(raw[:4096])):
                return head
            if not msg and not _LOG.match(head):
                return msg
            if msg and not _FOLLOW.fullmatch(msg.strip()) and not _LOG.match(head):
                return msg
            continue
        if seen > 5:
            break
        prior = latest([row])
        if _FOLLOW.fullmatch(prior.strip()):
            continue
        if korean(prior) and not (_FOREIGN.search(prior) or _KEEP_LANGUAGE.search(prior)
                                  or _MIX_REQUEST.search(prior) or _QUOTING.search(prior)):
            return "한국어로 설명해 주세요."
        break
    return msg


def prose_ok(rows, req, *, native=False):
    if (req.get("script_filter") is not None or req.get("logit_bias") or req.get("response_format")
            or req.get("grammar") or req.get("logprobs") or req.get("top_logprobs")):
        return False
    for name in ("text", "output_config"):
        fmt = (req.get(name) or {}).get("format") if isinstance(req.get(name),dict) else None
        if fmt and not (isinstance(fmt,dict) and fmt.get("type") == "text"):
            return False
    msg = _KEEP_OBJECT.sub("",language_message(rows) if native else latest(rows))
    if _AVOID.search(msg):
        msg = _SAMPLE.sub("표시",msg)
    if not korean(msg) or (not native and programming(msg)) or _MIX_REQUEST.search(msg) or _PATTERN_OUTPUT.search(msg):
        return False
    if native and _KOREAN_ANSWER.search(msg) and not _KEEP_LANGUAGE.search(msg):
        return True
    if _FOREIGN.search(msg) or _QUOTING.search(msg):
        if _AVOID.search(msg):
            msg = re.sub(r"(?:일본어|영어|중국어|영문|중문|일문|독일어|이모지)(?:로|[을를])?\s*(?:절대\s*)?(?:답하지|쓰지|사용하지|넣지|섞지)\s*(?:말|마)", "금지", msg)
        return bool(_AVOID.search(msg) and not _EXPLICIT.search(msg) and
                    not re.search(r"(?:그대로|복사|나열|문자열|유니코드|[{}]|JSON|CSV|YAML|XML|verbatim|exactly|literal|translate|preserve)",msg,re.I))
    return True

_COPY = re.compile(r"(?:그대로|원문|복사|옮겨|인용|번역|바꾸지|보존|verbatim|literal|copy (?:the |this )?(?:exact|text)|return exactly|unchanged|translat(?:e|ion))", re.I)
_PRESERVE_STATE = re.compile(r"(?:설정|상태|크기|환경|버전|서버|경로|폴더|기능|화면|해상도|용량|방식|절차|기준|순서)(?:은|는|을|를|도|만)?\s*(?:그대로|바꾸지\s*(?:말|마)|보존)")

def copy_scope(s):
    # Source material can legitimately contain many adjacent UI strings,
    # e.g. a unit-test input. A bare request for repetition is not a copy.
    # Retaining a server setting is not a request for verbatim output.
    if not _COPY.search(_KEEP_OBJECT.sub("",_PRESERVE_STATE.sub("",s))):
        return bool(programming(s) and re.search(r"(?:UI[\s.,_:/|!\-]*){3}",s,re.I))
    return bool(re.search(r"(?:UI[\s.,_:/|!\-]*){3}",s,re.I) or
                len(s.splitlines())>1 or _QUOTE.search(s) or re.search(r"[\"'“「\x60][^\"'”」\x60]{5,}",s))

def scope_key(parser, sampling, tokenizer, in_thinking, forced):
    if os.environ.get("BASALT_DEEPSEEK_LITERAL") != "1":
        return sampling
    from serve.models.deepseek41 import enc
    close = tokenizer.encode(enc.thinking_end_token, parse_special=True)
    tool = tokenizer.encode(enc.dsml_token, parse_special=True)
    if len(close)!=1 or len(tool)!=1:
        return sampling
    key = 2 + int(close[0]) if in_thinking else 1
    protect = bool(parser.structured or parser.verbatim or forced or parser.state=="call" or
                   (not in_thinking and (parser._fence or parser._string)))
    return {**(sampling or {}), "_local_cycle_scope":2*key+int(protect),
            "_local_cycle_tool":int(tool[0])}

def hint(req, rows, dialect, forced=False):
    _plan(req, rows, dialect, forced)
    for field in ("_local_cycle_scope","_local_cycle_tool","_local_verbatim"):
        req.pop(field,None)
    if dialect.name == "deepseek41" and os.environ.get("BASALT_DEEPSEEK_LITERAL")=="1":
        if copy_scope(latest(rows,raw=True)):
            req["_local_verbatim"] = True
    req.pop("_local_prose_resume", None)
    req.pop("_local_prose_direct", None)
    req.pop("_local_prose_blocks", None)
    req.pop("_local_prose_goal", None)
    req.pop("_local_prose_mode", None)
    req.pop("_local_prose_cap", None)
    req.pop(PROSE_KEY, None)
    req.pop("_local_ko_native", None)
    # Fenced code and DSML turn off the native language preference. Keep
    # programming tasks out of the separate prose length and appendix rules.
    if (dialect.name == "deepseek41" and not forced and not req.get("_local_verbatim")
            and os.environ.get("BASALT_DEEPSEEK_LOCALE") == "6"
            and (programming(latest(rows)) or _KOREAN_ANSWER.search(language_message(rows)) or language_message(rows) != latest(rows))
            and prose_ok(rows, req, native=True)):
        req["_local_ko_native"] = True
    if (not forced and dialect.name == "deepseek41" and os.environ.get("BASALT_DEEPSEEK_LOCALE") in ("1","2","3","4","5","6")
            and not req.get("_local_verbatim") and prose_ok(rows, req)):
        req[PROSE_KEY] = True
        # Suppress an *optional* call only for self-contained writing.
        # Never infer it just because the current question is short.
        if (os.environ.get("BASALT_DEEPSEEK_SUPPLIED")=="2" and req.get("tools")
                and req.get("tool_choice") in (None,"auto") and self_contained(latest(rows))):
            req["_local_prose_direct"] = True
        if os.environ.get("BASALT_DEEPSEEK_LENGTH") in ("1","2","3","4","5","6"):
            goal = requested_length(latest(rows))
            if goal:
                req["_local_prose_goal"] = goal
                number=requested_blocks(latest(rows))
                if (number and (os.environ.get("BASALT_DEEPSEEK_LENGTH") not in ("5","6") or
                        not re.search(r"이내|미만|최대|넘지|넘기지|보다\s*짧|줄이기|줄여|제한|이하",latest(rows)))):
                    req["_local_prose_blocks"]=number

def guide(rows, tools):
    mode = os.environ.get("BASALT_DEEPSEEK_STYLE")
    if mode not in ("1","2","3","4","5","6","7","8","9"):
        return
    msg = language_message(rows)
    stable = mode in ("5","6","7","8","9")
    compact = mode in ("6","8")
    recent = mode in ("7","8","9")
    simple = mode=="9"
    if stable or mode=="4":
        # A Korean writing preference should leave other languages' original
        # model templates intact, including instruction-free code requests.
        if not korean(msg):
            return
        mode="1"
    rules = []
    if korean(msg) and mode in ("1","3"):
        rules.append(_KO_STYLE)
        if tools and not _FOREIGN.search(msg) and not _MIX_REQUEST.search(msg):
            rules.append("도구 결과가 외국어여도 진행 상황과 최종 설명은 한국어로 쓴다. 코드, 경로, 인용문, 도구 인자는 보존한다.")
    tempo = os.environ.get("BASALT_DEEPSEEK_PACE")
    pace = tempo in ("1","2","3","4","5","6","7","8","9")
    if tools and mode in ("1","2"):
        rules.append(_FRESH_TOOL if recent else _KO_TOOL if pace and korean(msg) else _TOOL_STYLE)
    if stable and pace:
        # V4.1 has the effort number at the very first system token.
        # Keep this lead and the tool schema unchanged when the same
        # conversation switches between a short check and a long answer.
        rules.append(_STEADY if compact else _KO_DRAFT)
    elif pace and not _LITERAL.search(msg):
        if tempo in ("4","5","6","7","8","9") and korean(msg) and _PROSE.search(msg) and not _DIFFICULT.search(msg):
            rules.append(_KO_DRAFT)
        else:
            rules.append(_KO_PACE if korean(msg) else _EN_PACE)
    if not rules:
        return
    focus = os.environ.get("BASALT_DEEPSEEK_FOCUS")
    position=None
    if (focus in ("1","2","3","4","5","6","7","8","9","10","11","12","13","14","15","16") and korean(msg) and not _LITERAL.search(msg)
            and prose_ok(rows,{}) and (_PROSE.search(msg) or _DIFFICULT.search(msg))):
        # Only a fixed template line. Do not quote message text, filenames,
        # history or tool results as higher-priority instructions. Keep it
        # at the same position when the next tool result extends this turn.
        pos = next((idx for idx in range(len(rows)-1,-1,-1)
                    if rows[idx].get("role")=="user" and latest([rows[idx]])==msg),None)
        if pos is not None and not rows[pos].get("task"):
            hard = bool(_DIFFICULT.search(msg))
            message = _CHECK if hard else _WRITE
            if focus == "3":
                message = _LIGHT
            if focus in ("4","5","6") and not hard:
                message = _READY if focus == "4" else _COMPACT if focus == "5" else _NEAT
            if focus in ("7","8","9","10","11","12","13","14","15","16") and not hard:
                message = _READY if focus in ("7","10","13") else _NEAT if focus in ("8","12") else _WRITE
                if focus in ("14","15","16"):
                    message = _LOCAL if focus=="14" else _WRITER if focus=="15" else _CONCISE
                goal = requested_length(msg)
                parts = requested_blocks(msg)
                if (goal and parts and 80<=goal//parts<=900 and not
                        re.search(r"이내|미만|최대|넘지|넘기지|보다\s*짧|줄이기|줄여|제한|이하",msg)):
                    # Only validated positive integers cross this boundary.
                    # Never place arbitrary text or a quotation from the user
                    # into a system message.
                    if focus in ("10","11","12","16"):
                        message += (f" 글 전체는 약 {goal}자다. {parts}개 문단을 구분하고 각 문단은 평균 {round(goal/parts)}자에 맞춘다. "
                                    "구체적인 설명을 충분히 담되 이미 다룬 내용이나 글자 수 점검을 덧붙이지 않는다.")
                    else:
                        message += (" 분량은 공백을 포함해 문단당 평균 " + str(round(goal/parts)) +
                                    "자 내외로 맞추되, 유용한 예와 근거를 고르게 나누고 같은 내용을 되풀이하지 않는다.")
            if hard and focus in ("7","8","9","14"):
                message = _PRECISE
            if hard and focus in ("10","11","12","13","15","16"):
                message = _PRECISE
                if _NUMERIC.search(msg):
                    message = _ARITH if focus in ("10","12","15") else _DERIVE
            if focus == "2":
                rows.insert(pos+1, {"role":"system","content":message})
                position=pos+1
            elif pos>0:
                rows.insert(pos,{"role":"system","content":message})
                position=pos
            else:
                rules.append(message)
    precise = (os.environ.get("BASALT_DEEPSEEK_EXACT")=="1" and korean(msg)
               and bool(_SHORT_FORMAT.search(msg)) and not programming(msg))
    self_only = (os.environ.get("BASALT_DEEPSEEK_SUPPLIED") in ("1","2") and
                 recent and tools and korean(msg) and self_contained(msg))
    if precise or self_only or (recent and tools and korean(msg) and (not simple or _WITHOUT.search(msg)) and
                   (_WITHOUT.search(msg) or _LITERAL.search(msg) or _DIRECT.search(msg))):
        direct = _FORMAT_ONLY if precise else _CURRENT
        # Do not remove tools or alter an explicit client tool_choice. A short
        # user turn after a long tool exchange should not replay past actions.
        # Only static text is added; leave source, code and translations alone.
        if position is not None:
            rows[position]["content"] += " " + direct
        else:
            pos = next((i for i in range(len(rows)-1,-1,-1)
                        if rows[i].get("role")=="user" and latest([rows[i]])==msg),None)
            if pos is not None and not rows[pos].get("task"):
                if pos>0:rows.insert(pos,{"role":"system","content":direct})
                else:rules.append(direct)
    typ = rows[0].get("role")if rows else None
    if typ != "system":
        rows.insert(0,{"role":"system","content":""})
    old = rows[0].get("content")or ""
    if isinstance(old,str):
        suffix = "\n".join(rules)
        rows[0]["content"] = old + ("\n\n" if old else "") + suffix


_PLAN = "_local_answer_plan"
_DIFFICULT = re.compile(r"(?:검산|증명|최솟값|최댓값|가장 작은|알고리즘|계산하|수학|점화|방정식|경우의 수|자료구조|분석하|연구|디버깅|정밀|복잡|설계하|최적화|버그|재현|추론해|깊이|심층|고난도|prove|proof|derive|minimum|maximum|arithmetic|combinator|algorithm|complex|debug|diagnos|optimi[zs]|rigorous|security|\d{3,}\s*[\*/×+^%-]\s*\d{3,})",re.I)
_LITERAL = re.compile(r"(?:원문 그대로|복사해|한 글자만|한 단어로만|한 줄만|한 단어만|문구만|번역해|translate|verbatim|return exactly|copy exactly|single word)", re.I)
_PROSE = re.compile(r"(?:안내문|안내 메일|보고서|단락|문단|상세히|자세히|정리해|분량|장문|원고|긴 글|이야기|소설|시나리오|기획서|보도자료|써 줘|써줘|한글로|한국어로|작성해|발표문|자 안팎|explain|summari[sz]e|story|report|paragraph|essay|long.form)",re.I)
_SIMPLE = re.compile(r"(?:만 간단히|한 문장|바로 답|짧게|간결하게|요약만|한 줄로|두 문장|숫자만|quickly|concise|one sentence|short answer)", re.I)
_KO_PACE = ("필요한 계산과 검산을 한 뒤 바로 답한다. 같은 계획이나 근거를 다시 생각하지 않는다. "
            "설명은 요청된 분량을 지키고, 작업 과정의 독백을 답변으로 내보내지 않는다.")
_EN_PACE = ("Once the necessary checks are complete, proceed directly to the answer. "
            "Do not revisit resolved questions or repeat a plan. Respect the requested length.")
_KO_TOOL = ("도구가 필요 없다면 바로 답한다. 필요할 때만 등록된 도구를 한 묶음으로 호출하고 해당 차례를 마친 뒤 실제 결과를 기다린다. "
            "도구의 응답이나 다음 대화를 지어내지 않는다.")
_FRESH_TOOL = ("이전 작업의 도구 호출을 따라 하지 않는다. 지금 맡은 일을 대화 내용만으로 끝낼 수 있으면 직접 답한다. "
               "실제 조회나 작업이 필요할 때만 제공된 도구를 한 묶음으로 호출하고 바로 멈춰 실제 결과를 기다린다. "
               "결과나 다음 차례를 지어내지 않는다.")
_SHORT_FORMAT = re.compile(r"(?:숫자(?:로)?만(?:\s|$)|(?:한|1)\s*줄(?:로)?만|한 단어만|문구만|번역해서\s*한\s*줄|그대로\s*(?:복사|옮겨|출력|적어|보여)|(?:앞뒤|앞에|뒤에)\s*(?:불필요한\s*)?(?:기호|설명)|공백\s*없이|(?:다른|별도의)\s*설명\s*없이)")
_FORMAT_ONLY = ("이번에 주어진 내용으로 답할 수 있으면 직접 답한다. 현재 요청의 형식을 우선하고 요구한 결과만 제시한다. "
                "번역은 지정한 언어로 하고 복사할 부분의 글자와 기호, 줄바꿈은 원본대로 보존한다. "
                "명시된 공백과 구분 기호를 지키고 요청하지 않은 서문, 주석, 인용부호를 붙이지 않는다.")
_CURRENT = ("현재 요청이 주어진 내용만으로 해결되면 별도 작업 없이 요구한 답을 바로 작성한다. "
            "이전의 문구나 도구 사용을 이어 가지 않는다. 출력 형식과 요청된 원문을 지킨다.")
_WITHOUT = re.compile(r"(?:조회|실행|검색|도구\s*(?:사용|호출))\s*[은는을를]?\s*(?:이제|이만|여기서|여기에서|여기까지|더\s*이상)?\s*(?:끝내|마치|그만|중단|하지\s*마|멈추)|(?:도구|툴|함수\s*호출)[는를을가만]?\s*(?:(?:사용|실행|이용|호출|쓸)[은을]?\s*)?(?:쓰지|하지|없|금지|생략|불필요|(?:할\s*)?필요[가는]?\s*없)|(?:실행|저장)(?:하거나\s*저장)?하지\s*말고")
_SUPPLIED = re.compile(r"(?:정보|내용|조건|자료|대화|글|수치|기록|문장|결과|본문|설명|단서|내역|항목|예시|목록|사실|근거)(?:들)?만\s*(?:가지고|으로|보고|읽고|참고|이용|사용|토대로|바탕|활용|근거로|갖고)")
_EXTERNAL = re.compile(r"(?:도구|툴|함수|명령|스크립트|터미널|파일|첨부|디렉터리|폴더|저장소|링크|외부|사이트|문서함|자료실|온라인|검색|조회|브라우저|웹|서버|저장|생성해|보내\s*줘|전송해|실행|수정해|배포|커밋|업로드해|열어|찾아|[a-z]+://|(?:exec|tool|call|search|web|file|http|browse|upload|shell|run|save|send|read)\b)",re.I)

def self_contained(msg):
    # "자료만으로 알 수 없는 ..." requests uncertainty handling.
    if (not _SUPPLIED.search(msg) or _EXTERNAL.search(msg) or programming(msg)
            or re.search(r"만(?:으로|으로는|으로도|\s*가지고)\s*(?:알\s*수\s*없|불충분|부족|어렵|판단할\s*수\s*없|안\s*되)",msg)
            or any(mark in msg for mark in ("<",">"))):
        return False
    return bool(_PROSE.search(msg) or _DIRECT.search(msg) or re.search(r"쓰[는고기]|써\s*[줘주]|요약|작문|정리|작성|설명|답변|안내문|공지문|계산|알려|서술",msg))

_DIRECT = re.compile(r"(?:숫자(?:로)?만|한\s*문장으로|문구만|한\s*줄(?:로)?만|그대로\s*(?:써|적어|옮겨|보여|출력|복사)|데이터만|내용만\s*보고|정답만|번역해|번역하고|이름만|단어만)")

_WRITE = ("제공된 자료는 참고만 하고 현재 요청에 집중한다. 요청한 형식을 우선하며, "
          "설명은 한국어로 쓰고 고유명사와 번호는 정확히 유지한다. 필요한 사실과 계산만 짧게 확인한 다음 "
          "최종 원고를 한 번만 작성하고, 원고가 끝나면 바로 종료한다.")
_STEADY = ("요청에 필요한 사실과 계산을 확인한 다음, 같은 계획을 반복하지 말고 곧바로 답변한다. "
           "초안이나 자체 검토 기록을 붙이지 말고 현재 사용자가 요청한 언어와 형식에 맞춰 한 번에 완성한다.")
_LOCAL = ("현재 요청에 필요한 내용만 자연스러운 한국어 문장으로 완성한다. "
          "자료의 식별 번호는 앞의 문자, 기호, 숫자를 빠뜨리지 않는다. "
          "별도 요청이 없으면 예시와 설명도 쉬운 한국어로 쓰고, 낯선 외국어 병기나 장식은 넣지 않는다. "
          "필요한 계산은 한 번 확인하고, 초안과 검토 과정을 덧붙이지 않는다.")
_WRITER = ("사용자가 정한 독자가 실제로 읽을 완성본만 작성한다. "
           "수치와 이름은 원래 표기를 지키고, 설명과 예시는 다른 요청이 없으면 한국어로 자연스럽게 풀어 쓴다. "
           "한 문단에서 한 가지를 충분히 설명하고 다른 문단에서는 새로운 내용을 다룬다. "
           "글을 마치면 뒤에 다른 문구를 붙이지 않는다.")
_CONCISE = ("현재 요청의 언어와 형식으로 바로 답한다. 번호는 앞뒤 문자까지 보존하고 계산은 한 번 확인한다. "
            "한국어 설명에는 꼭 필요한 용어 외에 외국어나 기호를 덧붙이지 않는다. "
            "검토 기록이나 초안을 붙이지 않는다.")
_READY = ("지금 받은 요청에 맞는 완성본을 한 번만 작성한다. "
          "번호와 이름은 접두어, 기호와 숫자를 포함해 정확히 옮긴다. "
          "필요한 계산은 직접 확인하되, 계획이나 분량 점검 메모와 별도의 초안을 덧붙이지 않는다. "
          "명시한 형식과 예외를 따르고 나머지 설명은 한국어로 쓴다.")
_COMPACT = ("요청한 언어와 형식으로 답한다. 지정한 번호와 수치를 확인한다. "
            "한국어 본문은 첫 문장부터 결론까지 완성된 글만 한 번 쓴다.")
_NEAT = ("필요한 사실을 간단히 확인한다. 제목, 번호와 숫자를 정확히 유지하고, "
         "한 번에 완성된 문장으로 답한다. 별도 요청이 없는 한 설명은 일관된 한국어로 쓴다.")
_PRECISE = ("계산이나 논증은 작은 단계로 나누어 필요한 조건을 확인한다. 오류를 고친 뒤에는 이미 끝난 단계를 다시 검토하지 않는다. "
            "문제가 풀리면 요청한 형식으로 결론과 근거만 명확하게 제시하고 답변을 마친다. 설명은 따로 지정한 경우를 제외하면 자연스러운 한국어로 작성한다.")
_NUMERIC = re.compile(r"(?:검산|수학|증명|점화|방정식|확률|정수|연산|나머지|경우의 수|합동식|정확한 값|곱하기|나눗셈|최솟값|최댓값|\d\s*[\*/×+^%÷-]\s*\d)")
_ARITH = ("숫자와 조건을 정확하게 옮겨 계산한다. 큰 수는 자릿값에 맞게 나누고 중간값의 부호와 자리올림을 확인한다. "
          "풀이가 끝나면 다른 관계식이나 원래 조건으로 결과를 한 번 확인한 뒤 곧바로 답한다. 한국어로 필요한 식과 근거를 적고 최종 수치를 명시한다.")
_DERIVE = ("계산의 출발 조건과 단위를 명확히 잡고, 오차가 적도록 쪼개어 차례로 푼다. "
           "검산에서 맞은 부분을 다시 풀지 않는다. 답변에는 필요한 근거와 결론만 한국어로 제시하고 계산 결과를 한 번에 읽을 수 있게 적는다.")
_CHECK = ("문제의 조건과 계산을 정확히 확인한다. 필요한 경우 검산을 한 뒤 결론을 한국어로 명확하게 제시한다. "
          "이미 확인한 단계를 되풀이하거나 검토 메모를 덧붙이지 않는다.")
_LIGHT = "요청된 언어와 형식을 우선한다. 번호와 수치를 확인한 뒤 한국어로 답변을 한 번만 작성한다."
_KO_DRAFT = ("먼저 필요한 조건과 수치만 짧게 확인한다. 추론에서 초안을 쓰거나 여러 버전을 비교하지 않는다. "
             "확인이 끝나면 추론을 마치고 요청된 분량과 형식에 맞춰 완성된 답변을 한 번만 작성한다. "
             "완성한 뒤 다시 쓰거나 검토 과정을 덧붙이지 않는다.")

def _plan(req, rows, dialect, forced):
    req.pop(_PLAN, None)
    mode = os.environ.get("BASALT_DEEPSEEK_PACE")
    if dialect.name != "deepseek41" or mode not in ("1","2","3","4","5","6","7","8","9"):
        return
    thinking = req.get("thinking")
    if any(req.get(k) is not None for k in ("reasoning_budget_tokens","thinking_budget_tokens","reasoning_budget")) or (
            isinstance(thinking, dict) and thinking.get("budget_tokens") is not None):
        return
    s = latest(rows)
    if _DIFFICULT.search(s) or (programming(s) and not _LITERAL.search(s)) or len(s)>2000:
        key = "difficult"
    elif _LITERAL.search(s):
        key = "literal"
    elif _PROSE.search(s):
        key = "prose"
    elif forced or _SIMPLE.search(s):
        key = "short"
    else:
        key = "normal"
    req[_PLAN] = (key,mode)

def allowance(req, cap, budget):
    # Only shrink the server's default. An explicit client budget, opt-out,
    # and small caps handled by the server are left untouched.
    plan = req.get(_PLAN) if isinstance(req,dict) else None
    if not plan or not budget or cap < 128:
        return budget
    key, mode = plan
    if mode == "3":
        return budget
    if mode in ("4","5","6","7","8","9"):
        prose_cap={"4":1280, "5":1920, "6":896, "7":640, "8":1120, "9":1536}[mode]
        maximum, fraction = {
            "difficult": ({"4":6144,"8":4096,"9":5120}.get(mode,8192), .70 if mode in ("8","9") else .76),
            "literal": (576, .50), "short": (1024,.55),
            "normal": (3072 if mode=="4" else 4096,.6),
            "prose": (prose_cap,.35),
        }[key]
        return min(budget, maximum, max(64,int(fraction*cap)))
    fast = mode=="2"
    maximum, fraction = {
        "difficult": (6144 if fast else 8192, .75),
        "literal": (512 if fast else 1024, .50),
        "prose": (1536 if fast else 2560, .36 if fast else .42),
        "short": (1024 if fast else 1536, .54),
        "normal": (3072 if fast else 4096, .60),
    }[key]
    return min(budget, maximum, max(64,int(fraction*cap)))

def compact_question(rows):
    """Avoid re-encoding a large common prefix just to adjust effort."""
    left=8000
    if len(rows)>16:return False
    for row in rows:
        if row.get("tool_calls") or row.get("role")=="tool":return False
        text=row.get("content") or row.get("content_blocks") or ""
        if isinstance(text,str):left-=len(text)
        elif isinstance(text,list) and len(text)<=32:
            for obj in text:
                if not isinstance(obj,dict) or not isinstance(obj.get("text"),str):return False
                left-=len(obj["text"])
        else:return False
        if left<0:return False
    return True

# The client tier is independent of the calibrated numeric effort in the prompt.
# These limits apply to the whole turn, including a service-generated close.
LEVELS = {"low":1024, "medium":4096, "high":8192, "max":16384, "maximum":16384, "xhigh":16384}
LEVEL_KEY = "_local_level_tokens"

def bind_level(req, options, default, route):
    from serve.frontend import effort_kwargs
    def field(name, key):
        v=req.get(name)
        return v.get(key) if isinstance(v,dict) else None
    level=options.get("reasoning_effort")
    if route=="messages":
        named=field("output_config","effort")
    elif route=="responses":
        named=field("reasoning","effort") or req.get("reasoning_effort")
    else:
        named=field("chat_template_kwargs","reasoning_effort") or req.get("reasoning_effort") or field("reasoning","effort")
    # A token budget alone is not a named effort tier. Do not let the
    # frontend's size-based guess silently replace the profile's level.
    if route and named in (None,""):
        level=default
    elif named not in (None,""):
        level=effort_kwargs(named).get("reasoning_effort","none")
    if level in (None,""):
        level=default or "high"
    tier=str(level).strip().lower()
    upper=LEVELS.get(tier, LEVELS.get(str(default).lower(),16384))
    for v in (req.get("reasoning_budget_tokens"),req.get("thinking_budget_tokens"),
              req.get("reasoning_budget"),field("thinking","budget_tokens")):
        if type(v) in (int,float) and 0<v<upper and int(v)==v:upper=int(v)
    req[LEVEL_KEY]=upper
    cap=req.get("max_output_tokens") if route=="responses" else req.get("max_completion_tokens") or req.get("max_tokens")
    if (options.get("enable_thinking") is False or tier in ("none","off","minimal","disabled","false","no_think")
        or field("reasoning","enabled") is False or req.get("enable_thinking") is False
        or field("thinking","type")=="disabled" or req.get("reasoning_budget")==0
        or upper<=2 or (type(cap) is int and 0<cap<=3)):
        req.pop(_PLAN,None)
        req[LEVEL_KEY]=0
        return {**{k:v for k,v in options.items()if k!="reasoning_effort"},"enable_thinking":False}
    return {**options,**effort_kwargs(level)}

def tune(req, rows, dialect, forced, options, default, route=None):
    """Configure the calibrated maximum effort only for unbudgeted automatic requests.
    Explicit token budgets, numeric levels, other effort tiers and thinking off take precedence.
    """
    from serve.models.deepseek_tool_loop import KEY, blocked_calls
    req.pop(KEY, None)
    hint(req, rows, dialect, forced)
    req.pop(LEVEL_KEY,None)
    if (route and dialect.name=="deepseek41" and os.environ.get("BASALT_DEEPSEEK_TURN")=="1"
            and isinstance(options,dict)):
        options=bind_level(req,options,default,route)
        if not forced and req.get("tools") and req.get("tool_choice") != "none":
            blocked = blocked_calls(rows)
            if blocked:
                ko = korean(language_message(rows))
                req[KEY] = (blocked, ko)
                options = {**options, KEY: (ko, "*" in blocked)}
    dial = os.environ.get("BASALT_DEEPSEEK_DIAL")
    plan = req.get(_PLAN)
    if dial not in ("1","2","3","4","5","6","7","8","9","10","11","12","13","14","15","16","17","18","19","20") or not plan or not isinstance(options,dict):
        return options
    if options.get("enable_thinking") is False:
        req.pop(_PLAN,None)
        return options
    level = options.get("reasoning_effort")
    if level is None:
        if "enable_thinking" in options:
            return options
        level = default
    if level not in ("xhigh", "max", "maximum"):
        if isinstance(level,int) and not isinstance(level,bool):
            req.pop(_PLAN,None)
        return options
    # Numeric override requests are passed through without conversion.
    key = plan[0]
    if dial in ("18","19","20"):
        # The effort token comes before the first system message. Give
        # compact exact tasks more headroom, keep its value stable through
        # a tool session or a large document. Never override numeric effort.
        score=60 if dial=="20" else 50
        if (key=="difficult" and not forced and req.get(PROSE_KEY) and
                _NUMERIC.search(latest(rows)) and compact_question(rows)):
            score=int({"18":85,"19":100,"20":92}[dial])
            req[_PLAN]=(key,"4")
        return {**options,"reasoning_effort":score}
    values = {
        "1": (60, 70, 75, 80, 90),
        "2": (50, 55, 60, 70, 75),
        "3": (75, 75, 75, 75, 75),
        "4": (60, 75, 75, 85, 100),
        "5": (48, 55, 52, 70, 85),
        "6": (45, 50, 40, 68, 80),
        "7": (52, 60, 50, 75, 100),
        "8": (55, 60, 66, 78, 95),
        "9": (50, 60, 25, 75, 75),
        "10": (50, 60, 12, 75, 65),
        "11": (50, 60, 35, 75, 85),
        "12": (50, 60, 5, 75, 50),
        "13": (75,) * 5,
        "14": (50,) * 5,
        "15": (35,) * 5,
        "16": (60,) * 5,
        "17": (65,) * 5,
    }[dial]
    score = dict(zip(("literal", "short", "prose", "normal", "difficult"), values))[key]
    return {**options, "reasoning_effort":score}
