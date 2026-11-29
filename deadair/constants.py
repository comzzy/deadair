SAMPLE_RATE = 16000
WINDOW_SECONDS = 30.0
SEED = 2026

# Aggressive post-filter used as the "heuristics" baseline.
# This is stricter than Whisper's built-in rule, which only drops a
# segment when no_speech_prob is high AND avg_logprob is low.
HEUR_NO_SPEECH = 0.6
HEUR_LOGPROB = -1.0
HEUR_COMPRESSION = 2.4
