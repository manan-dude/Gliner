from gliner import GLiNER
from itertools import islice

# 1. Load the Medium model (higher reasoning capability than small)
model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")

# 2. Optimized Labels with "Format Hints"
# This guides the AI to look for specific patterns without using hardcoded regex
labels = [
    "network_event: TX or RX action",
    "ipv4_address: numeric address like 7.0.0.3",
    "packet_uid: the number after Uid:",
    "packet_byte_size: number followed by bytes",
    "transmission_time: value following Time: with + or s",
    "pdcp_sequence_number: the number after SN=",
    "latency_ns: the delay value in nanoseconds (ns)"
]

log_file_path = "5g_log.txt"

print(f"--- Extracting first 50 lines (Enhanced Guidance Mode) ---")

with open(log_file_path, "r") as file:
    # Processing first 50 lines as requested
    for line_num, line in enumerate(islice(file, 5), 1):
        line = line.strip()
        if not line: continue
        
        # We use a 0.3 threshold to keep accuracy high while allowing for symbols
        entities = model.predict_entities(
            line, 
            labels, 
            threshold=0.1, 
            flat_ner=False
        )
        
        # --- IMPROVEMENT: Overlap Filter ---
        # Sort by length (descending) to keep "7.0.0.3" instead of just "3"
        entities = sorted(entities, key=lambda x: len(x['text']), reverse=True)
        final_entities = []
        seen_indices = set()

        for ent in entities:
            # Create a range of character indices
            current_range = set(range(ent['start'], ent['end']))
            # Only add if this text doesn't overlap with a longer text already found
            if not (current_range & seen_indices):
                final_entities.append(ent)
                seen_indices.update(current_range)
        
        if final_entities:
            print(f"\n[Line {line_num}]: {line}")
            for ent in final_entities:
                # Clean label for a tidier output
                clean_label = ent['label'].split(':')[0].upper()
                print(f"  > {clean_label}: {ent['text']}")