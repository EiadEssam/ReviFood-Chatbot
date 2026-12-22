"""Practical opt-in repairs; E4b remains intact. No generated restaurant facts."""
from dataclasses import replace
import re
from ...contracts import IntentName, ResponseStatus
from .cues import Cues
from .text import tokenize
from .lexicon import BRAND_SPELLINGS, OUT_OF_SCOPE_LOCATIONS
from .matcher import PhraseMatcher

_OUTSIDE = PhraseMatcher(((x, True) for x in OUT_OF_SCOPE_LOCATIONS), fold=False)
_BRANDS = {" ".join(t.norm for t in tokenize(x)) for x in (*BRAND_SPELLINGS, *BRAND_SPELLINGS.values())}
from .semantic_repair_e4b import SemanticRepair as Previous

# General grammatical patterns, not benchmark IDs or complete query lookups.
_ALT = re.compile(r'\b(?:other|different|additional|extra|more|another|alternative[s]?)\b|(?:غير\s+(?:المطاعم|الاماكن|الاختيارات|دول)|اضافي[هة]?|تاني[هة]?|اخر[ىي]?)|\b(?:tanya|tania|tany|ghair|gheir)\b', re.I)
_LIST = re.compile(r'\b(?:restaurants?|places?|options?|spots?|joints?|picks?|recommendations?|mata3em|mataem|mat3am|suggest)\b|مطاعم|اماكن|اختيارات|ترشيحات|اقتراحات', re.I)
_NEG = re.compile(r'\b(?:neither|nor|other than|apart from|besides|except|without|avoid|skip|not|no|balash|msh|mesh)\b|بلاش|مش\s+عاي[ز]|من غير|بدون|غير', re.I)
_DELIVERY = re.compile(r'(?:\b(?:order|get|bring|deliver)\s+(?:me|us)\b|\b(?:order|deliver)\b.{0,45}\b(?:for me|to me|to my|my home|my address|my house)\b|\b(?:can you|could you|please)\s+(?:order|deliver|send)\b.{0,30}\b(?:food|a meal|an order)\b|\bpay\b.{0,35}\bbill\b|اطلب\s*لي|ابعت\s*لي\s*(?:اوردر|طلب|وجبه))',re.I)
_RESET = re.compile(r'^(?:(?:please|لو سمحت)\s+)?(?:ابد[اأ]\s+من\s+الاول|نبد[اأ]\s+من\s+جديد|start over|reset(?: the chat)?|new chat|restart)$',re.I)
_NOT_THIS = re.compile(r'(?:\b(?:غير|بدل)\s+(?:ال)?(?:اكل|نوع)\s+(?:ده|دا|دي)\b|\b(?:other than|different from|instead of|not)\s+(?:this|that)(?:\s+(?:food|cuisine|type|kind))?\s*$|\bdifferent\s+(?:food|cuisine|type of food)\b|\bsomething\s+different\b)',re.I)
_WEB = re.compile(r'موقع.{0,30}(?:النت|انترنت)|\bwebsite\b|ويب\s*سايت',re.I)
_ADDR = re.compile(r'\b(?:3enwan|3nwan|enwan)(?:o|oh|ha|hom)?\b|\bwhere\b.{0,20}\b(?:exactly|is it)\b|فين\s+بالضبط',re.I)
_POS = re.compile(r'مدح|عجب\s+الناس|\b(?:praise|compliments|liked most|like about)\b',re.I)
_REVIEW = re.compile(r'\b(?:diners|customers|people|guests)\b.{0,30}\b(?:think|say|feel|like)\b',re.I)
_COMPARE = re.compile(r'\b(?:meen|min)\s+(?:a7san|ahsan)\b|\bwhich\b.{0,30}\bbetter\b',re.I)
_NUM = {'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,'eight':8,'nine':9,'ten':10}

class SemanticRepair(Previous):
    def repair(self, message, state, memory, raw, cues):
        text=' '.join(t.norm for t in tokenize(message))
        listed=memory.candidates or memory.last_results
        active=bool(listed or memory.focus)
        spans=self.catalog.cuisine_spans(message)
        ids={i for span in spans for i in span.value if self.catalog.has_cuisine(i)}
        locs={s.value for s in self.catalog.location_matcher().find(tokenize(message))}
        def result(intent, **kw):
            return replace(raw,intent=intent,restaurant_name=None,missing_fields=(),ambiguities=(),status=ResponseStatus.SUCCESS,error=None,**kw)
        def done(r,c,reason):
            self.events.append(dict(invoked=False,decision=reason,seconds=0.0));return r,c
        # Explicit standalone reset wins over the ordinal embedded in the phrase.
        if _RESET.fullmatch(text):
            return done(result(IntentName.UNKNOWN,location_id=None,cuisine_id=None,top_k=None),Cues(reset=True),'reset_repair')
        if _DELIVERY.search(text):
            return done(result(IntentName.UNKNOWN,location_id=None,cuisine_id=None,top_k=None),Cues(service=True),'unsupported_service')
        # "Other than this food": drop the cuisine we are on, keep the area.
        if (_NOT_THIS.search(text) and state.current_cuisine_id and state.current_location_id
                and not locs and not ids and not cues.aspects and not cues.compare and not cues.explain):
            return done(result(IntentName.RECOMMEND,cuisine_id=None),replace(cues,rejects=(state.current_cuisine_id,),any_cuisine=True,more=False,ordinals=(),pronoun=False),'exclude_current_cuisine')
        if _OUTSIDE.find(tokenize(message)):
            return super().repair(message,state,memory,raw,cues)
        # Resolve numeric list references, never use a number as a place name.
        ordinals=cues.ordinals
        m=re.search(r'\b(?:number|option|item)\s+(one|two|three|four|five|six|seven|eight|nine|ten)\b',text)
        if m and listed:ordinals=(_NUM[m[1]],)
        aspects=cues.aspects
        if m and not re.search(r'\b(?:phone|telephone|mobile|contact|call)\b|تليفون|تلفون|موبايل',text) and not re.search(r'\bnumber\b.*\bnumber\b',text):
            aspects=tuple(a for a in aspects if a!='phone')
        if _WEB.search(text):aspects=tuple(dict.fromkeys((*aspects,'website')))
        if _ADDR.search(text):aspects=tuple(dict.fromkeys((*aspects,'address')))
        # Only clear leftover names for narrowly scoped contextual questions.
        # Do not override an explicit place name, new area, or named cuisine.
        residue=raw.restaurant_name or ''
        residue_text=' '.join(t.norm for t in tokenize(residue))
        noise=bool(re.fullmatch(r'(?:exactly|بالضبط|بالظبط|هو|هي|ال|el|al|3enwan\w*|3nwan\w*|enwan\w*|one|two|three|four|five|six|seven|eight|nine|ten)',residue_text))
        explicit_name=bool(residue_text in _BRANDS or any(residue_text and residue_text==" ".join(t.norm for t in tokenize(p.title)) for p in listed) or re.search(r'"|«|\b(?:called|named)\b',message,re.I))
        reference=bool(ordinals or cues.pronoun or (memory.focus and (noise or not residue)))
        if active and len(ordinals)>=2 and _COMPARE.search(text) and not locs:
            return done(result(IntentName.DETAILS,cuisine_id=None,top_k=None),replace(cues,ordinals=ordinals,compare=True,more=False),'comparison_repair')
        if active and reference and not explicit_name and not locs and not ids and (not residue or noise or m or ordinals):
            if _POS.search(text) or _REVIEW.search(text):
                return done(result(IntentName.REVIEWS,cuisine_id=None,top_k=None),replace(cues,ordinals=ordinals,pronoun=True,review_filter='positive' if _POS.search(text) else cues.review_filter,more=False),'review_repair')
            if aspects and (noise or m or aspects!=cues.aspects or raw.intent is IntentName.SEARCH):
                return done(result(IntentName.DETAILS,cuisine_id=None,top_k=None),replace(cues,ordinals=ordinals,pronoun=True,aspects=aspects,more=False),'reference_repair')
        # Clear exclusion is deterministic only when all mentioned cuisines are
        # rejected, or the explicit neither/nor construction excludes both.
        reject=set(cues.rejects)
        if ids and re.search(r'\bneither\b.+\bnor\b',text):reject=ids
        if ids and len(ids)==1 and re.search(r'^(?:بلاش|balash|msh\s+3ayez|mesh\s+3ayez|مش\s+عايز)\b',text):reject=ids
        if reject and reject==ids and not locs and raw.status is not ResponseStatus.UNSUPPORTED and state.current_location_id and not cues.aspects and not cues.compare:
            return done(result(IntentName.RECOMMEND,cuisine_id=None),replace(cues,rejects=tuple(sorted(reject)),any_cuisine=True,more=False,ordinals=(),pronoun=False),'deterministic_exclusion')
        # Compositional alternatives: a modifier and list noun can be separated
        # by the cuisine. Preserve an explicit supported area and cuisine.
        if memory.last_results and state.current_location_id and _ALT.search(text) and _LIST.search(text) and not reject and not (ids and _NEG.search(text)) and not cues.aspects and not cues.compare and not cues.explain and not explicit_name and not locs and len(ids)<=1 and (not ids or state.current_cuisine_id in ids):
            # Unsupported location can only be repaired if its extracted mention
            # is a generic list noun, not a real unsupported area.
            mention=str(raw.error.details.get('mention','')) if raw.error else ''
            if raw.status is not ResponseStatus.UNSUPPORTED or _LIST.fullmatch(mention):
                return done(result(IntentName.RECOMMEND,cuisine_id=next(iter(ids),None),location_id=None),replace(cues,more=True,any_cuisine=False,ordinals=(),pronoun=False),'alternative_repair')
        # Numeric count directly preceding an explicit cuisine + generic list noun.
        if raw.intent is IntentName.RECOMMEND and raw.top_k is None and ids and _LIST.search(text):
            tokens=tokenize(message)
            for span in spans:
                if span.start and tokens[span.start-1].norm.isdigit():
                    n=int(tokens[span.start-1].norm)
                    if 1<=n<=10:
                        return done(replace(raw,top_k=n),replace(cues,count=n),'count_repair')
        updated, signals = super().repair(message,state,memory,raw,cues)
        # If the semantic path cannot confirm a clear exclusion, do not return
        # the explicitly rejected cuisine. Preserve the existing context and
        # let the ordinary not-understood response ask for a clearer request.
        if (state.current_location_id and ids and not locs and not cues.aspects
            and not cues.compare and not cues.explain and not explicit_name
            and raw.intent in (IntentName.RECOMMEND, IntentName.UNKNOWN)
            and re.search(r"\b(?:other than|apart from|besides|except|without|avoid|skip|neither|rather not)\b",text)
            and not signals.rejects):
            event=self.events[-1]
            event['decision_before_guard']=event['decision']
            event['decision']='clarification_fallback'
            return result(IntentName.UNKNOWN,location_id=None,cuisine_id=None,top_k=None),Cues()
        return updated, signals
