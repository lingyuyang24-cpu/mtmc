"""Explain pending IDs without weakening identity matching rules."""


class PublishedIdentityNumbers:
    """Assign a job-wide number once the tracker has confirmed an identity."""

    def __init__(self):
        self.numbers = {}

    def confirm(self, model_ids):
        for model_id in sorted(model_ids):
            self.numbers.setdefault(model_id, len(self.numbers) + 1)

    def get(self, model_id):
        return self.numbers.get(model_id)
