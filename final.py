import spacy
from gliner import GLiNER
from glirel import GLiREL
from itertools import islice

# 1. Load specialized models
ner_model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
rel_model = GLiREL.from_pretrained("jackboyla/glirel-large-v0")
nlp = spacy.load('en_core_web_sm')

# 2. Define Entity and Relation Labels
node_labels = ["ipv4_address", "packet_uid", "timestamp", "byte_size", "pdcp_sn"]
rel_labels = ["sent_to", "measured_at", "has_size", "associated_with"]

# Schema constraints to filter out noise
VALID_SCHEMA = {
    "SENT_TO": ("packet_uid", "ipv4_address"),
    "MEASURED_AT": ("packet_uid", "timestamp"),
    "HAS_SIZE": ("packet_uid", "byte_size"),
    "ASSOCIATED_WITH": ("pdcp_sn", "packet_uid") # For cross-line logic later
}

def extract_structured_context(logs):
    extracted_facts = []
    
    for i, line in enumerate(logs, 1):
        doc = nlp(line)
        tokens = [t.text for t in doc]
        
        # Step A: NER
        entities = ner_model.predict_entities(line, node_labels, threshold=0.1)
        ner_data = []
        ner_map = {}
        
        for ent in entities:
            span = doc.char_span(ent['start'], ent['end'], alignment_mode="expand")
            if span:
                # Clean prefix junk (Uid: 8 -> 8)
                clean_text = ent['text'].split(':')[-1].split('=')[-1].strip()
                ner_data.append([span.start, span.end, ent['label'], clean_text])
                for j in range(span.start, span.end):
                    ner_map[j] = ent['label']

        # Step B: Relationship Extraction
        if ner_data:
            relations = rel_model.predict_relations(tokens, rel_labels, threshold=0.1, ner=ner_data)
            for rel in relations:
                label = rel['label'].upper()
                h_type = ner_map.get(rel['head_pos'][0])
                t_type = ner_map.get(rel['tail_pos'][0])
                
                # Filter by 5G Logic
                if label in VALID_SCHEMA and (h_type, t_type) == VALID_SCHEMA[label]:
                    h_val = rel['head_text']
                    t_val = rel['tail_text']
                    extracted_facts.append(f"Fact: (P{h_val}) -[:{label}]-> ({t_val})")

    return "\n".join(list(set(extracted_facts)))

# Your provided logs
sample_logs = [
    "TraceDelay TX 100 bytes to 7.0.0.2 Uid: 8 Time: +0.4s",
    "TraceDelay TX 1252 bytes to 7.0.0.3 Uid: 9 Time: +0.4s",
    "Transmitting PDCP PDU with header: D/C=1 SN=0",
    "Transmitting PDCP PDU with header: D/C=1 SN=0",
    "TraceDelay TX 100 bytes to 7.0.0.2 Uid: 11 Time: +0.4001s",
    "TraceDelay TX 1252 bytes to 7.0.0.3 Uid: 12 Time: +0.4001s",
    "Transmitting PDCP PDU with header: D/C=1 SN=1",
    "Transmitting PDCP PDU with header: D/C=1 SN=1"
]

facts_context = extract_structured_context(sample_logs)
print(facts_context)