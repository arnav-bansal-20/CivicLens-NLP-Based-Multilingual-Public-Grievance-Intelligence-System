# CivicLens Human Annotation Rubric

## 1. Urgency Level Rubric

| Level | Criteria | Examples |
| :--- | :--- | :--- |
| **Critical** | Immediate life/safety hazard (live wire, fire, structural collapse, open manhole near vulnerable groups), or prolonged (>3 days) total disruption of essential drinking water/medical access affecting many households. | *"Exposed electrical wire fallen near school gate."*; *"Open manhole overflowing outside hospital emergency."* |
| **High** | Significant public health or safety risk, major infrastructure failure, prolonged (>3 days) sanitation/drainage/water issue, or active hazard causing accidents. | *"Main water pipeline leaking for 3 days, road flooded."*; *"Dengue risk from stagnant drain for 2 weeks."* |
| **Medium** | Moderate service disruption without immediate life safety threat, or resolved emergency requiring follow-up repair (negated danger). | *"There is no fire anymore, but burnt transformer needs replacement."*; *"Garbage not collected for 3 days."* |
| **Low** | Routine maintenance, minor inconvenience, single streetlight outage, or administrative inquiry with no safety risk. | *"Streetlight not working for two days."*; *"Property tax receipt address update."* |

### Negation & Context Rules
- **Negation overrides hazard keywords**: Phrases like *"no fire anymore"*, *"aag bujh gayi hai"*, *"wire is not live"* must NOT be labeled Critical solely due to hazard nouns (*fire*, *wire*).
- **Vulnerable populations & landmarks**: Proximity to *school*, *hospital*, *elderly*, *children* elevates urgency by at least one tier when a physical hazard is present.

## 2. Duplicate Pair Annotation Rules
- **Positive (1)**: Both complaints describe the **same physical incident** at the **same or matching location** within a compatible timeframe, regardless of language (English / Hindi / Hinglish).
- **Hard Negative (0)**: Both complaints describe a **similar issue type** (e.g., streetlight outage, water leak) but at **distinct locations** (e.g., *Koramangala* vs *Whitefield*) or clearly different incidents.
- **Missing Location Rule**: If location is missing in one or both complaints, do NOT assume a match unless unique incident identifiers/landmarks confirm it.

## 3. Named Entity Tagging (BIO Scheme)
Supported entity types: `LOCATION`, `LANDMARK`, `INCIDENT`, `ORGANIZATION`, `INFRASTRUCTURE`, `DATE`, `TIME`, `DURATION`, `QUANTITY`, `AFFECTED_POPULATION`, `REQUIRED_ASSISTANCE`.
