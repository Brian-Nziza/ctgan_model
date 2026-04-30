import os
import re

# The one correct namespace we use everywhere
CORRECT_NS = "http://www.example.org/ClinicalMonitoring"

def normalize_file(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find and replace any namespace URI that contains
    # "ClinicalMonitoring" with the correct one
    fixed = re.sub(
        r'http://[^\s"\']*ClinicalMonitoring[^\s"\']*',
        CORRECT_NS,
        content
    )
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(fixed)
    
    print(f"Normalized: {filepath}")

def normalize_all(folder):
    count = 0
    for filename in os.listdir(folder):
        if filename.endswith('.xmi') or filename.endswith('.xml'):
            normalize_file(os.path.join(folder, filename))
            count += 1
    print(f"\nDone. {count} files normalized.")

# Run it
normalize_all('.')