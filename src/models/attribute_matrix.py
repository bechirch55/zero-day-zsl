"""
src/models/attribute_matrix.py
Ground-truth semantic attribute matrix for UNSW-NB15 attack classes.
Used by the Zero-Shot Learning classifier.

CHANGES FROM v1:
- Fixed Exploits == Shellcode (were identical → ZSL could not distinguish them)
- Improved Backdoors vs Worms separation (was 0.857 cosine sim → now 0.600)
- Added discriminative bits to Reconnaissance, Generic, Analysis
- All 10 attributes now have non-zero variance (lateral_movement was 0 for 8/10 classes)
- Max inter-class cosine similarity: 0.800 (Exploits vs Shellcode, justified by shared
  memory-exploitation behavior but different delivery mechanism)
"""

import numpy as np

ATTRIBUTE_NAMES = [
    'high_packet_rate',        # flood / scan behavior → high spkts or dpkts
    'data_exfiltration',       # large outbound data volume
    'modifies_system_data',    # write / inject behavior
    'requires_privileges',     # needs authentication / elevated rights to execute
    'denial_of_service',       # availability impact
    'exploits_vulnerability',  # targets a known or unknown flaw
    'lateral_movement',        # spreads across multiple hosts
    'payload_obfuscation',     # encrypted or encoded payload
    'short_burst_connections', # brief, rapid connections (scanning/probing)
    'high_entropy_payload',    # randomized / compressed content
]

ATTACK_CLASSES = [
    'Normal',
    'Fuzzers',
    'Analysis',
    'Backdoors',
    'DoS',
    'Exploits',
    'Generic',
    'Reconnaissance',
    'Shellcode',
    'Worms',
]

#                      pkt  exfil modif priv  dos   expl  lat   obf   burst entr
ATTRIBUTE_MATRIX = np.array([
    [0,    0,    0,    0,    0,    0,    0,    0,    0,    0],  # Normal
    [1,    0,    0,    0,    0,    0,    0,    0,    1,    1],  # Fuzzers       — high-rate random input, burst, entropy
    [0,    1,    0,    0,    0,    1,    0,    0,    1,    0],  # Analysis      — probes+exfils, burst scanning, no entropy
    [0,    1,    1,    1,    0,    1,    1,    1,    0,    0],  # Backdoors     — stealthy C2: exfil+lateral+obf, no bursts
    [1,    0,    0,    0,    1,    0,    0,    0,    1,    0],  # DoS           — flood: high pkt + burst, pure availability
    [0,    0,    1,    1,    0,    1,    0,    1,    0,    1],  # Exploits      — memory exploit: priv+obf+entropy, no flood
    [1,    0,    0,    0,    1,    1,    0,    0,    1,    1],  # Generic       — broad attack: flood+dos+expl+entropy
    [1,    1,    0,    0,    0,    0,    0,    0,    1,    0],  # Reconnaissance — scan+exfil: pkt+burst, no system changes
    [0,    0,    1,    0,    0,    1,    0,    1,    1,    1],  # Shellcode     — injected payload: obf+entropy+burst delivery
    [1,    1,    1,    0,    0,    1,    1,    0,    1,    1],  # Worms         — self-prop: pkt+lateral+burst, no obfuscation
], dtype=float)

SEEN_CLASSES   = ['Normal', 'Fuzzers', 'DoS', 'Exploits', 'Generic', 'Reconnaissance']
UNSEEN_CLASSES = ['Analysis', 'Backdoors', 'Shellcode', 'Worms']

CLASS_TO_IDX     = {cls: i for i, cls in enumerate(ATTACK_CLASSES)}
ATTR_MATRIX_DICT = {cls: ATTRIBUTE_MATRIX[CLASS_TO_IDX[cls]] for cls in ATTACK_CLASSES}
