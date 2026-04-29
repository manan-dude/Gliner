import spacy
from gliner import GLiNER
from glirel import GLiREL
from itertools import islice

# 1. Load Models
ner_model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")
rel_model = GLiREL.from_pretrained("jackboyla/glirel-large-v0")
nlp = spacy.load('en_core_web_sm')

# 2. Logic Constraints for the "Knowledge Filter"
VALID_CONNECTIONS = {
    "SENT_TO": {"head": "packet_uid", "tail": "ipv4_address"},
    "MEASURED_AT": {"head": "packet_uid", "tail": "timestamp"},
    "PACKET_SIZE": {"head": "packet_uid", "tail": "byte_size"}
}

def get_llm_context(line):
    doc = nlp(line)
    tokens = [t.text for t in doc]
    
    # NER Step
    entities = ner_model.predict_entities(line, ["ipv4_address", "packet_uid", "timestamp", "byte_size"], threshold=0.2)
    
    ner_map = {} # Character index -> Label
    ner_data = []
    for ent in entities:
        span = doc.char_span(ent['start'], ent['end'], alignment_mode="expand")
        if span:
            ner_data.append([span.start, span.end, ent['label'], ent['text']])
            # Map token indices to their entity types for validation
            for i in range(span.start, span.end):
                ner_map[i] = ent['label']

    if not ner_data: return ""

    # Relationship Step
    relations = rel_model.predict_relations(tokens, ["sent_to", "measured_at", "packet_size"], threshold=0.1, ner=ner_data)
    
    final_facts = []
    for rel in relations:
        label = rel['label'].upper()
        head_type = ner_map.get(rel['head_pos'][0])
        tail_type = ner_map.get(rel['tail_pos'][0])
        
        # --- THE FILTER ---
        # Only keep the fact if it matches our 5G Domain Logic
        if label in VALID_CONNECTIONS:
            expected = VALID_CONNECTIONS[label]
            if head_type == expected['head'] and tail_type == expected['tail']:
                
                # Clean text for the LLM
                h_text = " ".join(rel['head_text']).replace("Uid", "").replace(":", "").strip()
                t_text = " ".join(rel['tail_text']).replace("Time", "").replace(":", "").strip()
                
                final_facts.append(f"Fact: Packet {h_text} was {label.replace('_', ' ')} {t_text}")

    return "\n".join(list(set(final_facts))) # Deduplicate and return

# 3. Execution for 50 lines
log_file = "5g_log.txt"
with open(log_file, "r") as f:
    for i, line in enumerate(islice(f, 10), 1):
        line = line.strip()
        if not line: continue
        
        facts = get_llm_context(line)
        if facts:
            print(f"\n--- Structured Context for LLM (Line {i}) ---")
            print(facts)