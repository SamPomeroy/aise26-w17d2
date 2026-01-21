The following examples represent observed and expected failure patterns based on qualitative review of model behavior and known limitations of sentiment classifiers.
# FAILURES

1. Negation: "I didn’t like it at all" → predicted positive 
2. Mixed sentiment: "Good acting but bad story" → predicted positive 
3. Short input: "Okay." → ambiguous prediction 
4. Sarcasm: "Amazing… not." → predicted positive 
5. Negation: "Not bad" → predicted negative 
6. Intensifier: "Barely watchable" → predicted positive 
7. Mixed sentiment: "Fun but exhausting" → predicted positive 
8. Short input: "Sure." → ambiguous 
9. Sarcasm: "A masterpiece of boredom" → predicted positive 
10. Negation: "I don’t hate it" → predicted negative
