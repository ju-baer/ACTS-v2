class Agent:
    """An agent maps a Batch of scenarios to P(cooperate) per scenario (vectorised)."""
    name = "agent"

    def prob_c(self, b):  # -> ndarray in [0, 1]
        raise NotImplementedError
