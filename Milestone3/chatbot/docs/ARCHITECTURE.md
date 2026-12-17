# Architecture and academic defence

```text
message
  -> NLU model, chosen by the router     what does this message say?
  -> conversation context                what does it mean after earlier turns?
  -> dialogue flow                       clarify, recommend, explain, compare, fall back
  -> Eyad's service                      retrieval and ranking
  -> evidence under Yassin's rules       trusted counts, real excerpts
  -> facts -> reply -> grounding guard   nothing that is not in the facts
  -> interface
```

## Key decisions

**Models are replaceable; guarantees are not.** Models may be wrong. Memory, identifiers, validation and grounding are ordinary tested code that every model passes through.

**Rules first.** There is no labelled set of user queries to train on. Rules need no training data, answer in milliseconds and can be explained. Their limit is measured below.

**Identifiers come from the service.** The vocabulary is keyed by the published cuisine IDs, but a cuisine is offered only while `get_supported_cuisines()` lists it. When a user asks for a dish that sits inside a wider cuisine (koshary in Egyptian), the reply says so.

**Unknown restaurants start a flow, not an error.** The chatbot admits the gap, asks only for what is missing, and then recommends real places. A name counts as confirmed only when one restaurant matches.

**Three signals stay separate.** The Google rating, the customer's stars and the model's label are shown as different things. The ranking score is never presented as a rating.

**Excluded is not negative.** Neutral and uncertain predictions leave the statistics. Below three trusted reviews there are no percentages. The minimum of three and the 30% sentiment weight in the ranking are team design choices, not validated values.

**Grounding.** Replies are built from a facts object. A reply containing a number, link or quotation that is not in the facts is rejected and replaced by the template.

## Results

NLU, rule model only. "All slots" means intent, area, cuisine, name and count are all correct.

| Held-out set, first run | Queries | Intent | All slots |
| --- | ---: | ---: | ---: |
| Round 1, first vocabulary | 58 | 70.7% | 65.5% |
| Round 2, wider vocabulary | 53 | 77.4% | 69.8% |
| Round 3, final taxonomy plus opinions, comparisons and "why" | 50 | 70.0% | 60.0% |

After each round the vocabulary was extended, so reruns score higher (round 3: 92% all slots) and no longer measure unseen queries. **Quote round 3.** The rounds are not directly comparable: round 3 adds harder request types. The same person wrote the rules and the queries, so real users may score lower.

On the real database, every available area and cuisine combination was requested. Each reply was grounded and listed the restaurants in the service's order.

The sentiment figures (94.70% accepted accuracy at 85.15% coverage) belong to the sentiment module. They are retrospective and use star-based labels. They are not the accuracy of Revifood.

## Questions you may be asked

**Why not let an LLM answer?** It can invent ratings and phone numbers and is hard to test. If the team approves one, it becomes another `nlu` or `response` entry behind the same checks.

**How do you know it does not hallucinate?** Every fact is copied from a record, and tests compare replies and card values with the service. For a future generative model, the guard checks numbers, links and quotations. It cannot detect an invented opinion without a number, so human evaluation would still be needed.

**Why does a held-out score of 60% not break the demo?** A wrong guess usually leads to a clarifying question, and buttons cover the main paths. It does show that free text needs a learned model.

**How would you improve it?** Collect a few hundred queries from real users, label them, fine-tune a classifier such as MARBERT, and register it below the rules. Messages the rules cannot classify then go to it.

**Why can a 4.9 restaurant rank below a 4.8?** The ranking pulls ratings with few votes towards a cautious prior and adds trusted sentiment. "Explain this pick" shows both parts.

**What about a wrong sentiment label?** It happens, and the interface shows the customer's stars beside the model's label so it can be noticed. A request for complaints also includes one and two star reviews that the model did not mark negative.
