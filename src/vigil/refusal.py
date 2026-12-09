"""The answers the model gets when a call that needs approval is refused without a reason: by the engineer's plain
"n" at the question, and by a run that has no terminal to ask at. A refusal with a typed reason is guidance, not one
of these."""

REJECTED = "The engineer did not approve this. Do not try it again unless asked; say what you would need instead."
NO_TERMINAL = "Not approved: this run has no terminal, so nobody can approve commands outside the sandbox."
NO_TERMINAL_CALL = "Not approved: a rule of the engineer asks about this call, and this run has no terminal, so nobody can approve it."
REFUSED_AGAIN = ("This exact call was refused earlier in this request, so it was not asked again and did not run. "
                 "Go on without it, and say in the answer what was left undone.")
