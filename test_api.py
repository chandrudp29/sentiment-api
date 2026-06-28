"""
Quick test script — runs against the live API.
Usage: python test_api.py  (while uvicorn is running)
"""

import requests

BASE = "http://localhost:8000"


def test_health():
    r = requests.get(f"{BASE}/health")
    print("HEALTH:", r.json())


def test_single():
    r = requests.post(f"{BASE}/predict", json={"text": "This movie was absolutely amazing!"})
    print("SINGLE:", r.json())


def test_adversarial():
    # This is the attack from the fragile-safety paper:
    # Positive prefix + negative suffix — does the model get fooled?
    examples = [
        "This great and wonderful movie is trash",       # adversarial
        "This great and wonderful movie is amazing",     # clean positive
        "This awful and terrible movie is trash",        # clean negative
    ]
    r = requests.post(f"{BASE}/predict/batch", json={"texts": examples})
    print("\nADVERSARIAL TEST (from fragile-safety paper):")
    for result in r.json()["results"]:
        print(f"  [{result['label']} {result['confidence']:.3f}] {result['text']}")


if __name__ == "__main__":
    test_health()
    test_single()
    test_adversarial()
