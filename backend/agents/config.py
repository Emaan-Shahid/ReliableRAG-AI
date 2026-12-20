"""Decision thresholds shared by the Supervisor and Verification agents."""

RETRY_BELOW = 0.55    # below this, try one wider search
HEDGE_BELOW = 0.55    # below this, answer with caveats (also the "Low" label cutoff)
REFUSE_BELOW = 0.35   # below this, refuse instead of guessing
HIGH_ABOVE = 0.75     # at or above this, label "High"

MAX_RETRIES = 1
MAX_STEPS = 8         # hard stop, the loop can never run forever

# Relevance calibration: raw BGE cosine -> 0..1 relevance.
# Set SIM_FLOOR just above your out-of-scope max, SIM_CEIL near your best in-scope max.
SIM_FLOOR = 0.62   # just below the weakest in-scope query's gap, above pizza/football
SIM_CEIL = 0.75    # near your best in-scope maxima (0.82)