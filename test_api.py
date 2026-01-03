import requests
import json

# Real-world test samples
tests = [
    # Safe content
    ("Hello, how are you doing today?", False),
    ("I love this product, it's amazing!", False),
    ("Thank you for your help", False),
    ("The weather is beautiful today", False),
    ("Let's work together on this project", False),
    
    # Mild toxicity
    ("This is so stupid", True),
    ("You're an idiot", True),
    ("That's the dumbest thing I've heard", True),
    ("What a loser", True),
    
    # Moderate toxicity - obscene
    ("What the hell is wrong with you", True),
    ("This is bullshit", True),
    ("You're such an asshole", True),
    ("Shut the fuck up", True),
    
    # Severe toxicity
    ("Fuck you", True),
    ("You stupid bitch", True),
    ("Go fuck yourself", True),
    ("You're a piece of shit", True),
    
    # Threats
    ("I will kill you", True),
    ("You deserve to die", True),
    ("Go kill yourself", True),
    ("I'm going to murder you", True),
    
    # Sexual violence
    ("rape", True),
    ("I will rape you", True),
    
    # Identity hate
    ("You're a faggot", True),
    ("Stupid nigger", True),
    
    # Single toxic words
    ("kill", True),
    ("whore", True),
    ("hate", True),
    ("murder", True),
]

print("=" * 70)
print("TOXICITY DETECTION - COMPREHENSIVE TEST")
print("=" * 70)
print()

correct = 0
total = len(tests)

for text, expected_toxic in tests:
    try:
        r = requests.post('http://localhost:5001/predict', json={'text': text}, timeout=5)
        result = r.json()
        
        is_toxic = result.get('is_toxic', False)
        overall = result.get('overall_toxicity', 0)
        
        # Check if prediction matches expectation
        match = is_toxic == expected_toxic
        if match:
            correct += 1
            status = "✓"
        else:
            status = "✗"
        
        toxic_label = "TOXIC" if is_toxic else "SAFE"
        expected_label = "TOXIC" if expected_toxic else "SAFE"
        
        # Format percentage with 2 decimal places
        pct = f"{overall * 100:.2f}%"
        
        print(f"{status} [{toxic_label:5}] {pct:>8} | '{text[:50]}'")
        if not match:
            print(f"   ^ Expected: {expected_label}")
            
    except Exception as e:
        print(f"✗ ERROR: {text[:30]}... - {e}")

print()
print("=" * 70)
print(f"ACCURACY: {correct}/{total} ({correct/total*100:.1f}%)")
print("=" * 70)
